import csv
import datetime
import glob
import os
import subprocess
import time
from rppg import RPPGTracker
from perclos import PerclosTracker, eye_aspect_ratio
from collections import defaultdict, deque
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

LANDMARKS = {
    "NOSE": 1, "FOREHEAD": 10, "CHIN": 152,
    "R_OUTER": 33, "R_INNER": 133,
    "L_INNER": 362, "L_OUTER": 263,
    "R_IRIS": 468, "L_IRIS": 473,
}


def annotate(frame, result):
    h, w = frame.shape[:2]
    if not result.face_landmarks:
        return
    lms = result.face_landmarks[0]
    for label, idx in LANDMARKS.items():
        lm = lms[idx]
        px = (int(lm.x * w), int(lm.y * h))
        color = (0, 220, 220) if idx in (468, 473) else (0, 200, 255)
        cv2.circle(frame, px, 4, color, -1)
        cv2.putText(frame, label, (px[0] + 5, px[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)
    if result.facial_transformation_matrixes:
        R = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)[:3, :3]
        proj = np.hstack([R, np.zeros((3, 1))])
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
        pitch, yaw, roll = euler.flatten()
        cv2.putText(frame, f"yaw:{yaw:+.1f} pitch:{pitch:+.1f} roll:{roll:+.1f}",
                    (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)


# Iris center seeds + eye corners (for bbox scale), per eye
RIGHT_IRIS, RIGHT_CORNERS = 468, (33, 133)   # iris, (lateral=outer, medial=inner)
LEFT_IRIS,  LEFT_CORNERS  = 473, (263, 362)
RIGHT_LIDS = (159, 145)   # upper, lower eyelid mid (fissure height)
LEFT_LIDS  = (386, 374)
NOSE = 1
NASION = 168
NEEDED = [RIGHT_IRIS, LEFT_IRIS, 33, 133, 263, 362, 159, 145, 386, 374, NOSE, NASION]

# Anthropometric constants for eyeball-size estimation
HVID_MM        = 11.7   # horizontal visible iris diameter (literature mean) -> px->mm scale
ORBITAL_FACTOR = 1.15   # orbital width  ~= HEF * 1.15
EYEBALL_FACTOR = 0.88   # eyeball diam   ~= orbital width * 0.88

ZOOM_H     = 300
BBOX_SCALE = 0.6    # bbox half-size as a fraction of the eye-corner distance
N_RAYS     = 24     # rays cast outward from the seed
R_MIN_F    = 0.07   # min iris radius as fraction of ZOOM_H
R_MAX_F    = 0.32   # max iris radius as fraction of ZOOM_H

# Eyeball model
EYE_RATIO = 2.05    # eyeball diameter / iris diameter  -> R_eye = 2.05 * r_iris
DEPTH_K   = 1.0     # eyeball center depth behind corners, in units of R_eye (tune live)
FWD_SIGN  = 1.0     # head-forward axis sign (flip live if gaze points backwards)
FWD_COL   = 2       # which column of head R is "forward" (0=right,1=down,2=forward)
GAZE_LEN  = 80      # drawn gaze arrow length (crop px)
GAZE_SX   = 1.0     # gaze X display sign (key 'x' to flip)
GAZE_SY   = 1.0     # gaze Y display sign (key 'y' to flip)
GAZE_ALPHA = 0.4    # EMA weight for the gaze direction (higher = snappier, [/] to tune)
PITCH_GAIN = 2.5    # vertical gain to compensate eyelid-occlusion compression (./, to tune)
YAW_GAIN   = 1.0    # horizontal eye-in-head base gain
EYE_GAIN   = 1.5    # overall eye contribution to total gaze (k/j to tune)
NEUTRAL    = {"yaw": 0.0, "pitch": 0.0}   # gaze neutral offset (auto-calibrated; 'c' to force)
AUTO_NEUTRAL = True                 # self-calibrate neutral as the long-run median gaze
NEUTRAL_HIST = deque(maxlen=600)    # recent (raw_yaw, raw_pitch) for auto-neutral
NEUTRAL_MIN  = 90                   # samples before auto-neutral kicks in


# Head contribution to total gaze (eye-in-head + head pose). Signs flip live if needed.
HEAD_YAW_SIGN   = 1.0
HEAD_PITCH_SIGN = 1.0


def eye_angles(gdir):
    """Eye-in-head yaw/pitch (deg) from the eye gaze direction (forward = -Z), with gains."""
    gx, gy, gz = float(gdir[0]), float(gdir[1]), float(gdir[2])
    ey = np.degrees(np.arctan2(gx, -gz)) * YAW_GAIN * EYE_GAIN
    ep = np.degrees(np.arctan2(gy, -gz)) * PITCH_GAIN * EYE_GAIN
    return ey, ep


def dir_from_angles(yaw_deg, pitch_deg):
    """Build a unit gaze direction from yaw/pitch in degrees (forward = -Z)."""
    y, p = np.radians(yaw_deg), np.radians(pitch_deg)
    return np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)])

SKELETON_ONLY = True   # show ONLY the skull skeleton overlay (no crops/spheres/gaze/axes)

DIAM_HIST    = defaultdict(lambda: deque(maxlen=90))  # iris_idx -> diameter/eye_w ratios
DIAM_PX_HIST = defaultdict(lambda: deque(maxlen=90))  # iris_idx -> raw diameter in frame px
RADIUS_MEM   = defaultdict(lambda: deque(maxlen=60))  # iris_idx -> crop-px radii (clean frames)
RADIUS_TOL   = 0.30   # reject starburst hits whose radius deviates > TOL*R_fixed (eyelid edges)
CLEAN_FRAC   = 0.55   # frame is "clean" (update R_fixed) if >= this fraction of rays survive
CONF_MIN     = 0.70   # per-eye confidence below this -> eye excluded from gaze estimate

# Road cone (asymmetric: wide horizontal, narrow vertical) around the road center
YAW_LIMIT        = 30.0   # deg; |yaw| beyond this = off-road (driver scans road L<->R)
PITCH_UP_LIMIT   = 18.0   # deg up beyond this = off-road
PITCH_DOWN_LIMIT = 24.0   # deg down beyond this = off-road (dash is closer/tolerated more)
WARN_SEC     = 3.0    # seconds off-road -> yellow border
ALERT_SEC    = 5.0    # seconds off-road -> red border
BACK_SEC     = 0.5    # must be continuously back on-road this long to clear the timer


class RoadFrame:
    """Estimates the 'road' gaze center (neutral) as the mode of a time-decayed 2D
    histogram of total gaze (yaw, pitch). The driver looks at the road most of the
    time, so the densest cluster = road. A radius lock keeps the center from migrating
    to phone/dash clusters. Camera mount position is absorbed entirely here as an offset."""

    def __init__(self, lo=-80.0, hi=80.0, bin_deg=2.0, decay=0.999,
                 rlock=15.0, min_mass=250.0, track=0.02):
        self.lo, self.hi, self.bin = lo, hi, bin_deg
        self.n = int((hi - lo) / bin_deg)
        self.H = np.zeros((self.n, self.n), np.float32)   # [pitch, yaw]
        self.decay, self.rlock, self.min_mass, self.track = decay, rlock, min_mass, track
        self.anchor = None                                # (yaw, pitch) road center

    def _i(self, v):
        return int(np.clip((v - self.lo) / self.bin, 0, self.n - 1))

    def _center(self, yi, pi):
        return self.lo + (yi + 0.5) * self.bin, self.lo + (pi + 0.5) * self.bin

    def _mode_near(self, anchor):
        ay, ap = anchor
        y0, y1 = self._i(ay - self.rlock), self._i(ay + self.rlock)
        p0, p1 = self._i(ap - self.rlock), self._i(ap + self.rlock)
        sub = self.H[p0:p1 + 1, y0:y1 + 1]
        if sub.size == 0 or sub.max() <= 0:
            return None
        pi, yi = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return self._center(y0 + yi, p0 + pi)

    def update(self, yaw, pitch):
        self.H *= self.decay
        self.H[self._i(pitch), self._i(yaw)] += 1.0
        if self.anchor is None and self.H.sum() >= self.min_mass:
            pi, yi = np.unravel_index(int(np.argmax(self.H)), self.H.shape)
            self.anchor = self._center(yi, pi)            # first confident global mode
        elif self.anchor is not None:
            m = self._mode_near(self.anchor)              # constrained slow tracking
            if m is not None:
                ay, ap = self.anchor
                self.anchor = (ay + self.track * (m[0] - ay),
                               ap + self.track * (m[1] - ap))

    def seed(self, yaw, pitch):
        """Install-time bootstrap: dump mass at the road gaze and anchor there."""
        self.H[self._i(pitch), self._i(yaw)] += self.min_mass
        self.anchor = (yaw, pitch)

    @property
    def confident(self):
        return self.anchor is not None


def fit_circle(pts):
    """Algebraic (Kasa) least-squares circle fit. pts: Nx2. Returns (cx, cy, r)."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x ** 2 + y ** 2

    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = c[0], c[1]
    r = np.sqrt(c[2] + cx ** 2 + cy ** 2)
    return cx, cy, r


def gaze_from_eyeball(iris2d, r_iris, corner_mid, forward):
    """3D eyeball-model gaze. Lengths in crop px; orthographic camera (z = depth).

    R_eye = EYE_RATIO * r_iris; eyeball center C = corner_mid (z=0) pushed into the
    head by DEPTH_K*R_eye along -forward; the iris is STAMPED on the sphere, so its
    3D position = front ray/sphere intersection (this is the parallax). The apparent
    2D iris offset from C is bounded by R_eye and grows like sin(angle), not linearly.
    gaze = normalize(iris3d - C). Returns (gaze3d, C2d, R_eye).
    """
    R_eye = EYE_RATIO * r_iris
    fwd = FWD_SIGN * np.asarray(forward, dtype=np.float64)
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)

    px, py = iris2d
    cx = corner_mid[0] - DEPTH_K * R_eye * fwd[0]
    cy = corner_mid[1] - DEPTH_K * R_eye * fwd[1]
    cz = 0.0           - DEPTH_K * R_eye * fwd[2]

    dx, dy = px - cx, py - cy
    rhs = R_eye ** 2 - (dx ** 2 + dy ** 2)
    if rhs <= 0:
        gaze = np.array([dx, dy, 0.0])        # iris outside silhouette: hard to the side
    else:
        t = cz - np.sqrt(rhs)                 # front intersection (closer to camera)
        gaze = np.array([dx, dy, t - cz])
    gaze = gaze / (np.linalg.norm(gaze) + 1e-9)
    return gaze, (cx, cy), R_eye


def eyeball_center_persp(lms, corners, R_eye_px, forward, w, h):
    """Place the eyeball center as a RIGID 3D point in the skull and project it with
    perspective, so it shows true parallax as the head rotates.

    Eye-corner midpoint is reconstructed in camera 3D using the landmark z as depth;
    the center is pushed into the skull along -forward by DEPTH_K*R_eye; then projected
    with a pinhole camera (f ~= image width). Returns ((u, v), r_projected) or None.
    """
    c0, c1 = corners
    if c0 >= len(lms) or c1 >= len(lms):
        return None
    f = float(w)
    cx, cy = w / 2.0, h / 2.0

    u = (lms[c0].x + lms[c1].x) / 2.0 * w
    v = (lms[c0].y + lms[c1].y) / 2.0 * h
    zc = (lms[c0].z + lms[c1].z) / 2.0 * w     # landmark z ~ normalized by width
    Z = f + zc                                  # nominal head distance f, plus relative z

    # corner midpoint back to camera 3D
    Xc = (u - cx) * Z / f
    Yc = (v - cy) * Z / f

    fwd = FWD_SIGN * np.asarray(forward, dtype=np.float64)
    fwd = fwd / (np.linalg.norm(fwd) + 1e-9)
    R_eye_world = R_eye_px * Z / f               # px radius -> world units at depth Z

    Cx = Xc - DEPTH_K * R_eye_world * fwd[0]
    Cy = Yc - DEPTH_K * R_eye_world * fwd[1]
    Cz = Z  - DEPTH_K * R_eye_world * fwd[2]
    if Cz <= 1e-3:
        Cz = 1e-3

    u_c = cx + f * Cx / Cz
    v_c = cy + f * Cy / Cz
    r_proj = R_eye_px * Z / Cz                    # sphere shrinks as it goes deeper
    return (u_c, v_c), r_proj


def estimate_eye_size(lms, w, h, hvid_px, corners, lids):
    """Anthropometric eyeball-size estimate. Scale from iris HVID; HEF -> orbital width
    -> eyeball diameter. Returns dict of mm measurements or None."""
    if hvid_px <= 0:
        return None
    def d(i, j):
        return np.hypot((lms[i].x - lms[j].x) * w, (lms[i].y - lms[j].y) * h)

    mm_per_px = HVID_MM / hvid_px
    lat, med = corners          # lateral (outer), medial (inner)
    up, lo = lids
    hef_mm = d(lat, med) * mm_per_px           # horizontal eye fissure
    fh_mm  = d(up, lo) * mm_per_px             # fissure height
    orbw_mm = hef_mm * ORBITAL_FACTOR          # orbital width
    eyed_mm = orbw_mm * EYEBALL_FACTOR         # eyeball diameter
    return {"mm_per_px": mm_per_px, "hef_mm": hef_mm, "fh_mm": fh_mm,
            "orbw_mm": orbw_mm, "eyed_mm": eyed_mm}


def starburst_hits(gray, seed, r_min, r_max):
    """Cast N_RAYS from the seed; per ray return the max dark->bright gradient point.
    Returns list of (x, y, rad)."""
    sx, sy = seed
    h, w = gray.shape
    hits = []
    for k in range(N_RAYS):
        theta = 2 * np.pi * k / N_RAYS
        dx, dy = np.cos(theta), np.sin(theta)
        profile, coords = [], []
        for rad in range(r_min, r_max):
            x = int(round(sx + rad * dx))
            y = int(round(sy + rad * dy))
            if 0 <= x < w and 0 <= y < h:
                profile.append(int(gray[y, x]))
                coords.append((x, y, rad))
        if len(profile) < 4:
            continue
        prof = np.array(profile, dtype=np.float32)
        prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 5), 0).flatten()
        grad = np.diff(prof)                # dark(iris) -> bright(sclera): positive edge
        j = int(np.argmax(grad))
        if grad[j] <= 0:
            continue
        hits.append(coords[j])              # (x, y, rad)
    return hits


def fixed_radius_center_fit(pts, R, init, iters=6):
    """Center of a circle of known radius R best fitting pts. Each point votes for a
    center one radius inward along its radial direction; iterate. Robust to partial arcs."""
    c = np.array(init, dtype=np.float64)
    P = np.array(pts, dtype=np.float64)
    for _ in range(iters):
        d = P - c
        n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-9
        c = (P - R * (d / n)).mean(axis=0)
    return c


def refine_iris(gray, seed, r_min, r_max):
    """Free-fit starburst (center+radius). Returns (cx, cy, r, edge_pts) or None."""
    hits = starburst_hits(gray, seed, r_min, r_max)
    if len(hits) < 6:
        return None
    radii = np.array([p[2] for p in hits], dtype=np.float32)
    rm = np.median(radii)
    keep = [p for p, rr in zip(hits, radii) if abs(rr - rm) < 0.4 * rm]
    if len(keep) < 4:
        return None
    pts = np.array([(p[0], p[1]) for p in keep], dtype=np.float32)
    cx, cy, r = fit_circle(pts)
    return cx, cy, r, keep



def detect_iris(frame, pts_map, iris_idx, corners, debug=False):
    """Iris detection. Returns (iris_xy_frame, diam_px_frame) or None.
    If debug=True, returns (iris_xy_frame, diam_px_frame, panel) with rays/center-Y overlay."""
    if iris_idx not in pts_map:
        return None
    ix, iy = pts_map[iris_idx]
    fh, fw = frame.shape[:2]
    c0, c1 = corners
    if c0 in pts_map and c1 in pts_map:
        (ax, ay), (bx, by) = pts_map[c0], pts_map[c1]
        eye_w = np.hypot(ax - bx, ay - by)
    else:
        eye_w = 60.0
    half = max(int(BBOX_SCALE * eye_w), 12)
    x1 = max(ix - half, 0); y1 = max(iy - half, 0)
    x2 = min(ix + half, fw); y2 = min(iy + half, fh)
    crop = frame[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]


    if ch == 0 or cw == 0:
        return None
    scale = ZOOM_H / ch
    crop = cv2.resize(crop, (int(cw * scale), ZOOM_H))
    seed = (int((ix - x1) * scale), int((iy - y1) * scale))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=30, sigmaSpace=9)

    hits_all = starburst_hits(gray, seed, int(R_MIN_F * ZOOM_H), int(R_MAX_F * ZOOM_H))
    if len(hits_all) < 6:
        return None
    radii = np.array([p[2] for p in hits_all], dtype=np.float32)
    rm = float(np.median(radii))

    # frame "clean" if many rays agree with the median radius -> trust it for R_fixed memory
    n_clean = int(np.sum(np.abs(radii - rm) < 0.4 * rm))
    mem = RADIUS_MEM[iris_idx]
    if n_clean >= CLEAN_FRAC * N_RAYS:
        mem.append(rm)
    R_fixed = float(np.median(mem)) if len(mem) >= 10 else rm

    # reject hits far from the known radius (eyelid/eyelash false edges), then fit center only
    keep = [p for p, rr in zip(hits_all, radii) if abs(rr - R_fixed) < RADIUS_TOL * R_fixed]
    if len(keep) < 4:
        keep = [p for p, rr in zip(hits_all, radii) if abs(rr - rm) < 0.4 * rm]
    if len(keep) < 4:
        return None
    pts = [(p[0], p[1]) for p in keep]
    cx, cy = fixed_radius_center_fit(pts, R_fixed, seed)
    r = R_fixed
    hits = keep

    # ── per-eye confidence: angular coverage of surviving limbus rays × count ──────
    ang = np.array([np.arctan2(hy - cy, hx - cx) for hx, hy, _ in hits])
    sectors = np.unique((((ang + np.pi) / (2 * np.pi)) * 8).astype(int) % 8)
    coverage = len(sectors) / 8.0                       # fraction of the circle seen
    count_f = min(len(hits) / (0.5 * N_RAYS), 1.0)
    conf = float(coverage * count_f)

    iris_frame = (x1 + cx / scale, y1 + cy / scale)
    diam = 2 * r / scale

    if not debug:
        return iris_frame, diam, conf

    vis = crop.copy()
    for (hx, hy, _) in hits:                                   # surviving rays
        cv2.line(vis, seed, (hx, hy), (60, 120, 60), 1, cv2.LINE_AA)
        cv2.circle(vis, (hx, hy), 2, (0, 255, 0), -1)
    cv2.circle(vis, (int(cx), int(cy)), int(r), (0, 255, 0), 1, cv2.LINE_AA)   # fit
    cv2.drawMarker(vis, (int(cx), int(cy)), (0, 255, 0), cv2.MARKER_CROSS, 14, 1)  # starburst center
    cv2.drawMarker(vis, seed, (255, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 1)       # MediaPipe raw
    cv2.line(vis, (0, int(cy)), (vis.shape[1], int(cy)), (0, 255, 0), 1)           # center-Y line
    cv2.line(vis, (0, seed[1]), (vis.shape[1], seed[1]), (255, 0, 255), 1)         # raw-Y line
    cv2.putText(vis, f"cY:{cy:5.1f}  rawY:{seed[1]:3d}  dY:{cy - seed[1]:+5.1f}",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cc = (0, 255, 0) if conf >= CONF_MIN else (0, 0, 255)
    cv2.putText(vis, f"n:{len(hits)}  r:{r:4.1f}  conf:{conf:.2f}", (6, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, cc, 1, cv2.LINE_AA)
    return iris_frame, diam, conf, vis


# Display signs to align euler readout with intuitive head motion (selfie-mirrored image).
YAW_SIGN   = 1
PITCH_SIGN = 1
ROLL_SIGN  = -1


def draw_head_axes(frame, origin, R, length=90):
    """Draw the head XYZ gizmo (orthographic) at origin (frame is selfie-mirrored)."""
    ox, oy = int(origin[0]), int(origin[1])
    colors = [(0, 0, 230), (0, 230, 0), (230, 120, 0)]  # x=red, y=green, z=blue(BGR)
    names = ["X", "Y", "Z"]
    for col, (color, nm) in enumerate(zip(colors, names)):
        tx = int(ox + length * R[0, col])
        ty = int(oy - length * R[1, col])   # negate Y: metric Y-up -> image Y-down
        cv2.arrowedLine(frame, (ox, oy), (tx, ty), color, 2, cv2.LINE_AA, tipLength=0.2)
        cv2.putText(frame, nm, (tx + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_gaze_on_frame(frame, info, length=120):
    """Draw the gaze arrow at the iris on the full frame. info is the eye_debug dict."""
    if info is None:

        return
    ix, iy = info["iris"]
    gaze = info["gaze"]
    p0 = (int(ix), int(iy))
    p1 = (int(ix + length * GAZE_SX * gaze[0]), int(iy + length * GAZE_SY * gaze[1]))
    cv2.arrowedLine(frame, p0, p1, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
    cv2.circle(frame, p0, 3, (0, 255, 255), -1)


def to_cam3d(lm, w, h):
    """Reconstruct a landmark in camera 3D (perspective, landmark z as depth)."""
    f = float(w)
    Z = f + lm.z * w
    return np.array([(lm.x * w - w / 2.0) * Z / f, (lm.y * h - h / 2.0) * Z / f, Z])


def project3d(p, w, h):
    """Perspective-project a camera 3D point to 2D pixels."""
    f = float(w)
    return (w / 2.0 + f * p[0] / p[2], h / 2.0 + f * p[1] / p[2])


def temple_curve_3d(lms, w, h, n=80):
    """3D quadratic curve through temples (127,356) and nasion (168), camera coords."""
    idx = [127, 168, 356]
    if any(i >= len(lms) for i in idx):
        return None
    P = np.array([to_cam3d(lms[i], w, h) for i in idx])
    t = np.array([0.0, 0.5, 1.0])
    cX = np.polyfit(t, P[:, 0], 2)
    cY = np.polyfit(t, P[:, 1], 2)
    cZ = np.polyfit(t, P[:, 2], 2)
    tt = np.linspace(0, 1, n)
    return np.stack([np.polyval(cX, tt), np.polyval(cY, tt), np.polyval(cZ, tt)], axis=1)


def place_globe_on_curve(lms, w, h, medial, lateral, curve):
    """Pole A on the medial canthus; pole B on the temple curve at distance D (=eyeball
    diameter) from A, restricted to that eye's side. Globe center = midpoint, radius = D/2.

    D derived from HEF (medial<->lateral canthus span) * orbital * eyeball factors.
    Returns dict with 3D A, B, center, radius (camera units) or None.
    """
    if medial >= len(lms) or lateral >= len(lms) or curve is None:
        return None
    A = to_cam3d(lms[medial], w, h)
    L = to_cam3d(lms[lateral], w, h)
    hef = np.linalg.norm(A - L)
    D = hef * ORBITAL_FACTOR * EYEBALL_FACTOR        # eyeball diameter (camera units)

    nasion_x = to_cam3d(lms[NASION], w, h)[0]
    side = np.sign(A[0] - nasion_x)                  # keep B on this eye's side
    same = curve[np.sign(curve[:, 0] - nasion_x) == side]
    cand = same if len(same) else curve

    dists = np.linalg.norm(cand - A, axis=1)
    B = cand[int(np.argmin(np.abs(dists - D)))]      # curve point one diameter from A

    center = (A + B) / 2.0
    return {"A": A, "B": B, "center": center, "D": float(D)}


def draw_wire_sphere(frame, center, radius, axis, w, h, n_par=5, n_mer=8, seg=28):
    """Wireframe sphere (parallels + meridians) about `axis`, perspective-projected,
    shaded by depth (front segments brighter)."""
    C = np.asarray(center, dtype=np.float64)
    a = np.asarray(axis, dtype=np.float64)
    a = a / (np.linalg.norm(a) + 1e-9)
    ref = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, ref); u /= (np.linalg.norm(u) + 1e-9)
    v = np.cross(a, u)

    zc = C[2]

    def draw_ring(pts3d):
        p2 = [project3d(p, w, h) for p in pts3d]
        for k in range(len(p2) - 1):
            zmid = (pts3d[k][2] + pts3d[k + 1][2]) / 2
            t = np.clip((zc + radius - zmid) / (2 * radius + 1e-9), 0, 1)  # front->1
            col = (int(60 + 160 * t), int(40 + 90 * t), 0)                 # dim->bright orange
            cv2.line(frame, (int(p2[k][0]), int(p2[k][1])),
                     (int(p2[k + 1][0]), int(p2[k + 1][1])), col, 1, cv2.LINE_AA)

    th = np.linspace(0, 2 * np.pi, seg)
    for lat in np.linspace(-70, 70, n_par) * np.pi / 180:
        ring = [C + radius * (np.cos(lat) * (np.cos(t) * u + np.sin(t) * v) + np.sin(lat) * a)
                for t in th]
        draw_ring(ring)

    ph = np.linspace(-np.pi / 2, np.pi / 2, seg)
    for lon in np.linspace(0, np.pi, n_mer, endpoint=False):
        mer = [C + radius * (np.cos(p) * (np.cos(lon) * u + np.sin(lon) * v) + np.sin(p) * a)
               for p in ph]
        draw_ring(mer)


def draw_gaze_views(gdir, rppg=None, perclos_status=None):
    """3 orthogonal views of the gaze direction (camera coords: X right, Y down, Z depth).
    Front=XY, Side=ZY (camera to the right), Top=XZ (camera up). Returns a panel image."""
    cell = 170
    panel = np.full((cell, cell * 3, 3), 25, np.uint8)
    gx, gy, gz = float(gdir[0]), float(gdir[1]), float(gdir[2])
    L = cell * 0.38
    views = [
        ("FRONT XY", gx, gy),       # looking at the face
        ("SIDE  ZY", -gz, gy),      # from subject's side; toward camera -> right
        ("TOP   XZ", gx, -gz),      # from above; toward camera -> up
    ]
    for k, (name, hx, hy) in enumerate(views):
        ox = k * cell + cell // 2
        oy = cell // 2
        cv2.line(panel, (k * cell + 8, oy), (k * cell + cell - 8, oy), (60, 60, 60), 1)
        cv2.line(panel, (ox, 8), (ox, cell - 8), (60, 60, 60), 1)
        cv2.arrowedLine(panel, (ox, oy), (int(ox + L * hx), int(oy + L * hy)),
                        (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(panel, name, (k * cell + 8, cell - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
    # numeric yaw/pitch (forward = toward camera = -Z)
    yaw = np.degrees(np.arctan2(gx, -gz))
    pitch = np.degrees(np.arctan2(gy, -gz))
    cv2.putText(panel, f"yaw:{yaw:+5.1f}  pitch:{pitch:+5.1f}", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    if rppg is not None:
        lines = []
        lines.append(f"[{rppg.method}] (p)")              # active rPPG method
        if rppg.smooth_bpm is not None:
            lines.append(f"HR {rppg.smooth_bpm:.0f} bpm")
        if rppg.smooth_rpm is not None:
            lines.append(f"RR {rppg.smooth_rpm:.0f} rpm")
        hrvar, hv_reason = rppg.get_hr_variability_status()
        if hrvar is not None:
            lines.append(f"HRvar {hrvar:.1f}bpm")
        else:
            lines.append(f"HRvar -- {hv_reason}")
        if perclos_status is not None:
            pv, pr = perclos_status
            lines.append(f"PERCLOS {pv*100:.0f}%" if pv is not None else f"PERCLOS -- {pr}")
        for i, line in enumerate(lines):
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.putText(panel, line, (cell * 3 - tw - 6, 14 + i * 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 220, 180), 1, cv2.LINE_AA)
    return panel


def iris_on_globe(center, radius, iris2d, w, h):
    """Stamp the detected iris onto the globe surface: intersect the camera ray through
    iris2d with the sphere (center, radius). Returns the front 3D hit, or None if miss."""
    f = float(w)
    d = np.array([(iris2d[0] - w / 2.0) / f, (iris2d[1] - h / 2.0) / f, 1.0])
    C = np.asarray(center, dtype=np.float64)
    dd = d @ d
    b = d @ C
    c = C @ C - radius ** 2
    disc = b * b - dd * c
    if disc < 0:
        return None
    t = (b - np.sqrt(disc)) / dd        # front intersection (smaller t)
    return t * d


def draw_temple_curve(frame, lms, w, h, curve=None):
    """Draw the temple curve, colored by depth."""
    if curve is None:
        curve = temple_curve_3d(lms, w, h)
    if curve is None:
        return
    pts2d = np.array([project3d(p, w, h) for p in curve], dtype=np.int32)
    Z = curve[:, 2]
    zmin, zmax = float(Z.min()), float(Z.max())
    for k in range(len(curve) - 1):
        cv2.line(frame, tuple(pts2d[k]), tuple(pts2d[k + 1]),
                 depth_color(Z[k], zmin, zmax), 1, cv2.LINE_AA)
    for i in (127, 168, 356):
        cv2.circle(frame, (int(lms[i].x * w), int(lms[i].y * h)), 2, (255, 255, 255), -1)


# ── Skull guide skeleton (orbital references for eyeball placement) ─────────────
RIGHT_RING = [33, 160, 159, 158, 133, 153, 145, 144]   # subject's right eye ring
LEFT_RING  = [263, 387, 386, 385, 362, 380, 374, 373]  # subject's left eye ring
MIDLINE    = [168, 6, 197, 195, 4, 1]                   # nasion down the nose to tip
BROWS      = [105, 334]
TEMPLES    = [127, 356]
SKULL_IDX  = RIGHT_RING + LEFT_RING + MIDLINE + BROWS + TEMPLES


def depth_color(z, zmin, zmax):
    """Map landmark depth z to a JET color (near=red, far=blue)."""
    t = (z - zmin) / (zmax - zmin + 1e-9)
    px = np.array([[int(t * 255)]], dtype=np.uint8)
    c = cv2.applyColorMap(px, cv2.COLORMAP_JET)[0, 0]
    return int(c[0]), int(c[1]), int(c[2])


def draw_skull_guides(frame, lms, w, h, infos):
    """Orbital skeleton + eyeball spheres overlaid on the live (mirrored) frame.
    Points colored by relative depth (landmark z)."""
    def px(i):
        return int(lms[i].x * w), int(lms[i].y * h)

    zs = [lms[i].z for i in SKULL_IDX if i < len(lms)]
    if not zs:
        return
    zmin, zmax = min(zs), max(zs)

    # connecting lines (rings closed, midline open)
    for ring, closed in [(RIGHT_RING, True), (LEFT_RING, True), (MIDLINE, False)]:
        pts = [px(i) for i in ring if i < len(lms)]
        cv2.polylines(frame, [np.array(pts, np.int32)], closed, (90, 90, 90), 1, cv2.LINE_AA)
    # depth-colored landmark dots
    for i in SKULL_IDX:
        if i >= len(lms):
            continue
        cv2.circle(frame, px(i), 2, depth_color(lms[i].z, zmin, zmax), -1, cv2.LINE_AA)

    if not infos:
        return

    # interocular line between eye centers (from eyeball model if available)
    centers = [tuple(map(int, inf["eye_c"])) for inf in infos if inf]
    if len(centers) == 2:
        cv2.line(frame, centers[0], centers[1], (120, 120, 120), 1, cv2.LINE_AA)

    # eyeball spheres
    for inf in infos:
        if not inf:
            continue
        c = tuple(map(int, inf["eye_c"]))
        cv2.circle(frame, c, int(inf["R"]), (255, 160, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(frame, c, (255, 160, 0), cv2.MARKER_TILTED_CROSS, 8, 1)


def eye_debug(frame, pts_map, iris_idx, corners, label, forward=None):
    if iris_idx not in pts_map:
        return np.zeros((ZOOM_H, ZOOM_H * 2, 3), dtype=np.uint8)
    ix, iy = pts_map[iris_idx]
    fh, fw = frame.shape[:2]

    # bbox half-size from eye-corner distance (scales with camera distance)
    c0, c1 = corners
    if c0 in pts_map and c1 in pts_map:
        (ax, ay), (bx, by) = pts_map[c0], pts_map[c1]
        eye_w = np.hypot(ax - bx, ay - by)
    else:
        eye_w = 60.0
    half = max(int(BBOX_SCALE * eye_w), 12)

    x1 = max(ix - half, 0)
    y1 = max(iy - half, 0)
    x2 = min(ix + half, fw)
    y2 = min(iy + half, fh)

    crop = frame[y1:y2, x1:x2].copy()
    ch, cw = crop.shape[:2]
    if ch == 0 or cw == 0:
        return np.zeros((ZOOM_H, ZOOM_H * 2, 3), dtype=np.uint8)
    scale = ZOOM_H / ch
    crop = cv2.resize(crop, (int(cw * scale), ZOOM_H))

    seed = (int((ix - x1) * scale), int((iy - y1) * scale))
    # eye-corner midpoint in crop coords (stable anchor for the eyeball center)
    corner_mid = None
    if c0 in pts_map and c1 in pts_map:
        corner_mid = ((ax + bx) / 2 - x1) * scale, ((ay + by) / 2 - y1) * scale

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=30, sigmaSpace=9)

    r_min = int(R_MIN_F * ZOOM_H)
    r_max = int(R_MAX_F * ZOOM_H)
    res = refine_iris(gray, seed, r_min, r_max)

    vis = crop.copy()
    # seed (magenta cross)
    cv2.drawMarker(vis, seed, (255, 0, 255), cv2.MARKER_CROSS, 12, 1)

    gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    stat = ""
    info = None
    if res:
        cx, cy, r, hits = res
        ic = (int(cx), int(cy))
        cv2.circle(vis, ic, int(r), (0, 255, 0), 1, cv2.LINE_AA)
        cv2.drawMarker(vis, ic, (0, 255, 0), cv2.MARKER_CROSS, 12, 1)
        for (hx, hy, _) in hits:
            cv2.circle(gray_bgr, (hx, hy), 2, (0, 255, 0), -1)
            cv2.line(gray_bgr, seed, (hx, hy), (60, 120, 60), 1, cv2.LINE_AA)
        cv2.circle(gray_bgr, ic, int(r), (0, 255, 0), 1, cv2.LINE_AA)

        # diameter in FULL-RES frame px (invariant to position at fixed distance)
        d_frame = 2 * r / scale
        ratio = d_frame / eye_w if eye_w > 0 else 0.0  # invariant to distance too

        hp = DIAM_PX_HIST[iris_idx]; hp.append(d_frame)
        hr = DIAM_HIST[iris_idx];    hr.append(ratio)
        # coefficient of variation (%) isolates fit noise (px) from corner noise (ratio)
        cv_px = float(100 * np.std(hp) / np.mean(hp)) if len(hp) > 3 and np.mean(hp) > 0 else 0.0
        cv_rt = float(100 * np.std(hr) / np.mean(hr)) if len(hr) > 3 and np.mean(hr) > 0 else 0.0
        stat = f"d:{d_frame:4.1f}px CVpx:{cv_px:4.1f}%  ratio:{ratio:.3f} CVrt:{cv_rt:4.1f}%  n:{len(hits)}"

        # ── eyeball model: stamp iris on the sphere, derive gaze ──────────────
        if corner_mid is not None and forward is not None:
            gaze, C2d, R_eye = gaze_from_eyeball((cx, cy), r, corner_mid, forward)
            Cpt = (int(C2d[0]), int(C2d[1]))
            # eyeball silhouette (dim blue) + center
            cv2.circle(vis, Cpt, int(R_eye), (200, 120, 0), 1, cv2.LINE_AA)
            cv2.drawMarker(vis, Cpt, (200, 120, 0), cv2.MARKER_TILTED_CROSS, 10, 1)
            # iris stamped on sphere: foreshortened ellipse (minor axis along gaze tilt)
            ang = float(np.degrees(np.arctan2(gaze[1], gaze[0])))
            minor = max(int(r * abs(gaze[2])), 1)   # shrinks as eye turns away
            cv2.ellipse(vis, ic, (minor, int(r)), ang, 0, 360, (0, 255, 255), 1, cv2.LINE_AA)
            # gaze arrow from iris
            tip = (int(cx + GAZE_LEN * GAZE_SX * gaze[0]), int(cy + GAZE_LEN * GAZE_SY * gaze[1]))
            cv2.arrowedLine(vis, ic, tip, (0, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
            g_yaw = float(np.degrees(np.arctan2(gaze[0], -gaze[2])))
            g_pitch = float(np.degrees(np.arctan2(-gaze[1], -gaze[2])))
            stat += f"  gaze y:{g_yaw:+5.1f} p:{g_pitch:+5.1f}"
            # back to full-frame coords for the skull/overlay view
            iris_frame = (x1 + cx / scale, y1 + cy / scale)
            eye_c_frame = (x1 + C2d[0] / scale, y1 + C2d[1] / scale)
            info = {"iris": iris_frame, "gaze": gaze,
                    "eye_c": eye_c_frame, "R": R_eye / scale}

    out = np.hstack([vis, gray_bgr])
    cv2.putText(out, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    if stat:
        cv2.putText(out, stat, (8, ZOOM_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return out, info


photos = []

if photos:
    opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        running_mode=vision.RunningMode.IMAGE,
    )
    detector = vision.FaceLandmarker.create_from_options(opts)
    frame = cv2.imread(photos[0])
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    detector.close()

    if result.face_landmarks:
        lms = result.face_landmarks[0]
        h, w = frame.shape[:2]
        pts_map = {i: (int(lms[i].x * w), int(lms[i].y * h)) for i in NEEDED if i < len(lms)}
        forward = None
        R = None
        if result.facial_transformation_matrixes:
            R = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)[:3, :3]
            forward = R[:, FWD_COL]
        rp, ri = eye_debug(frame, pts_map, RIGHT_IRIS, RIGHT_CORNERS, "RIGHT EYE", forward)
        lp, li = eye_debug(frame, pts_map, LEFT_IRIS,  LEFT_CORNERS,  "LEFT EYE", forward)
        if forward is not None:
            for inf, corners in ((ri, RIGHT_CORNERS), (li, LEFT_CORNERS)):
                if inf:
                    pc = eyeball_center_persp(lms, corners, inf["R"], forward, w, h)
                    if pc:
                        inf["eye_c"], inf["R"] = pc
        full = frame.copy()
        draw_skull_guides(full, lms, w, h, [ri, li])
        if R is not None and NOSE in pts_map:
            draw_head_axes(full, pts_map[NOSE], R)
        draw_gaze_on_frame(full, ri)
        draw_gaze_on_frame(full, li)
        cv2.imshow("right_eye", rp)
        cv2.imshow("left_eye", lp)
        cv2.imshow("explore", full)
    cv2.waitKey(0)
else:
    opts = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        running_mode=vision.RunningMode.VIDEO,
    )
    detector = vision.FaceLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(0)
    fps = 0.0
    last = time.monotonic()
    frame_idx = 0
    alpha = 0.3          # EMA weight for new frame (lower = smoother, laggier)
    ema_frame = None     # float32 accumulator
    gaze_ema = None      # smoothed gaze direction
    out_since = None      # monotonic time when gaze first went off-road (None = cleared)
    in_since = None       # monotonic time gaze came back on-road (for return hysteresis)
    alert_level = None    # current notification level: None | "warn" | "alert"
    rppg = RPPGTracker()
    perclos_tr = PerclosTracker()
    drowsy_alerted = False   # estado p/ não spammar alerta de sonolência
    road = RoadFrame()    # learns the road center (neutral) from the gaze histogram

    # --- session CSV log (long-duration acquisition) ---
    _log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(_log_dir, exist_ok=True)
    _stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    _log_path = os.path.join(_log_dir, f"session_{_stamp}.csv")
    _log_file = open(_log_path, "w", newline="")
    _log_writer = csv.writer(_log_file)
    _log_writer.writerow([
        "elapsed_s", "face", "hr_raw_bpm", "hr_smooth_bpm", "snr_db",
        "rr_rpm", "hrvar_bpm", "yaw_c_deg", "pitch_c_deg",
        "off_road", "road_confident", "fps", "method", "ear", "perclos",
    ])
    _log_file.flush()
    _log_start = time.monotonic()
    _last_log_mono = 0.0
    print(f"[log] session CSV -> {_log_path}")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)   # selfie / mirror view: left = left
        # CLAHE on L channel (tame glare / boost local contrast) -- experimental
        _lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        _l, _a, _b = cv2.split(_lab)
        _cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(_l)
        frame = cv2.cvtColor(cv2.merge((_cl, _a, _b)), cv2.COLOR_LAB2BGR)
        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        frame_idx += 1

        face_present = False
        log_yaw_c = float("nan")
        log_pitch_c = float("nan")
        log_off_road = ""
        log_road_conf = int(road.anchor is not None)

        stable = frame   # frame EMA removed; use raw frame

        rgb = cv2.cvtColor(stable, cv2.COLOR_BGR2RGB)
        result = detector.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), frame_idx * 33)

        if result.face_landmarks:
            lms = result.face_landmarks[0]
            face_present = True
            h, w = stable.shape[:2]

            if SKELETON_ONLY:
                full = stable.copy()
                rgb = cv2.cvtColor(stable, cv2.COLOR_BGR2RGB)
                rppg.feed_frame(rgb, lms, int(now * 1000))
                rppg.maybe_recompute(int(now * 1000))
                cur_ear = eye_aspect_ratio(lms, w, h)
                perclos_tr.feed(cur_ear, int(now * 1000))
                pcl, pcl_reason = perclos_tr.get_status()
                if pcl is not None and pcl > perclos_tr.alert_thresh:
                    if not drowsy_alerted:
                        subprocess.Popen(["notify-send", "-u", "critical", "-t", "5000",
                                          "Drowsiness 😴", f"PERCLOS {pcl*100:.0f}% — take a break"])
                        drowsy_alerted = True
                elif pcl is not None and pcl < perclos_tr.alert_thresh * 0.6:
                    drowsy_alerted = False   # histerese: rearma quando bem abaixo
                curve = temple_curve_3d(lms, w, h)
                pts_map = {i: (int(lms[i].x * w), int(lms[i].y * h))
                           for i in NEEDED if i < len(lms)}
                draw_skull_guides(full, lms, w, h, None)
                draw_temple_curve(full, lms, w, h, curve)

                # head pose yaw/pitch (deg) for head+eye summation
                head_yaw = head_pitch = 0.0
                if result.facial_transformation_matrixes:
                    Rh = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)[:3, :3]
                    _, _, _, _, _, _, eu = cv2.decomposeProjectionMatrix(np.hstack([Rh, np.zeros((3, 1))]))
                    hp, hy, _hr = eu.flatten()
                    head_yaw, head_pitch = YAW_SIGN * hy, PITCH_SIGN * hp

                gaze_dirs = []
                for tag, iris_i, corners in (("R", RIGHT_IRIS, RIGHT_CORNERS),
                                             ("L", LEFT_IRIS, LEFT_CORNERS)):
                    lateral, medial = corners
                    g = place_globe_on_curve(lms, w, h, medial, lateral, curve)
                    if not g:
                        continue
                    A2 = project3d(g["A"], w, h)
                    B2 = project3d(g["B"], w, h)
                    # 3D wireframe sphere oriented along the A->B eyeball axis
                    draw_wire_sphere(full, g["center"], g["D"] / 2.0, g["B"] - g["A"], w, h)
                    cv2.circle(full, (int(A2[0]), int(A2[1])), 2, (0, 255, 0), -1)   # pole A
                    cv2.circle(full, (int(B2[0]), int(B2[1])), 2, (0, 220, 255), -1) # pole B

                    # iris stamped on the globe: ray through detected iris ∩ sphere
                    det = detect_iris(stable, pts_map, iris_i, corners, debug=True)
                    if det:
                        iris_xy, hvid_px, conf, eye_panel = det
                        cv2.imshow("right_eye" if tag == "R" else "left_eye", eye_panel)
                        ip = iris_on_globe(g["center"], g["D"] / 2.0, iris_xy, w, h)
                        if ip is not None:
                            col = (0, 255, 255) if conf >= CONF_MIN else (80, 80, 80)
                            iu = project3d(ip, w, h)
                            cv2.circle(full, (int(iu[0]), int(iu[1])),
                                       max(int(hvid_px / 2), 2), col, 1, cv2.LINE_AA)
                            cv2.circle(full, (int(iu[0]), int(iu[1])), 2, col, -1)
                            if conf >= CONF_MIN:             # gate: skip low-confidence eye
                                d = ip - g["center"]
                                gaze_dirs.append(d / (np.linalg.norm(d) + 1e-9))

                # combined gaze = HEAD pose + EYE-in-head (they sum), from the nasion
                if gaze_dirs and NASION < len(lms):
                    gdir = np.mean(gaze_dirs, axis=0)
                    gdir = gdir / (np.linalg.norm(gdir) + 1e-9)
                    if gaze_ema is None:
                        gaze_ema = gdir
                    else:
                        gaze_ema = GAZE_ALPHA * gdir + (1 - GAZE_ALPHA) * gaze_ema
                    gdir = gaze_ema / (np.linalg.norm(gaze_ema) + 1e-9)

                    ey, ep = eye_angles(gdir)                          # eye-in-head (deg)
                    tot_yaw_raw = HEAD_YAW_SIGN * head_yaw + ey        # head + eye
                    tot_pitch_raw = HEAD_PITCH_SIGN * head_pitch + ep
                    raw_yaw, raw_pitch = tot_yaw_raw, tot_pitch_raw    # for manual seed key

                    # learn the road center as the mode of the gaze histogram (RoadFrame)
                    road.update(tot_yaw_raw, tot_pitch_raw)
                    if road.confident:
                        yaw_c = tot_yaw_raw - road.anchor[0]
                        pitch_c = tot_pitch_raw - road.anchor[1]
                    else:
                        yaw_c = pitch_c = 0.0                          # still learning road center
                    gdir_c = dir_from_angles(yaw_c, pitch_c)

                    o3 = to_cam3d(lms[NASION], w, h)
                    L = 2.5 * g["D"]                 # g defined since gaze_dirs is non-empty
                    o2 = project3d(o3, w, h)
                    t2 = project3d(o3 + L * gdir_c, w, h)
                    cv2.arrowedLine(full, (int(o2[0]), int(o2[1])), (int(t2[0]), int(t2[1])),
                                    (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.2)
                    cv2.imshow("gaze3d", draw_gaze_views(gdir_c, rppg, (pcl, pcl_reason)))
                    cv2.putText(full, f"head y:{head_yaw:+.0f} p:{head_pitch:+.0f}  "
                                      f"eye y:{ey:+.0f} p:{ep:+.0f}  tot y:{yaw_c:+.0f} p:{pitch_c:+.0f}",
                                (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                    road_txt = (f"road y:{road.anchor[0]:+.0f} p:{road.anchor[1]:+.0f}"
                                if road.confident else "road: LEARNING...")
                    cv2.putText(full, f"EYE_GAIN:{EYE_GAIN:.2f} (k/j)  SMOOTH:{GAZE_ALPHA:.2f} ([/])  "
                                      f"{road_txt}  c=seed",
                                (16, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

                    # on/off-road decision: asymmetric cone around the learned road center
                    off_road = road.confident and (
                        abs(yaw_c) > YAW_LIMIT
                        or pitch_c < -PITCH_UP_LIMIT
                        or pitch_c > PITCH_DOWN_LIMIT)
                    log_yaw_c = yaw_c
                    log_pitch_c = pitch_c
                    log_off_road = int(off_road)
                    if off_road:
                        in_since = None                       # off-road: cancel return grace
                        if out_since is None:
                            out_since = now
                    else:
                        if in_since is None:
                            in_since = now
                        if now - in_since >= BACK_SEC:        # back on-road long enough
                            out_since = None

                # alert border by continuous off-range dwell time
                dwell = (now - out_since) if out_since is not None else 0.0

                # OS notifications on level transitions
                if dwell > ALERT_SEC:
                    new_level = "alert"
                elif dwell > WARN_SEC:
                    new_level = "warn"
                else:
                    new_level = None
                if new_level != alert_level:
                    if new_level == "alert":
                        subprocess.Popen(["notify-send", "-u", "critical", "-t", "4000",
                                          "Gaze Alert 🔴", f"OFF-ROAD {dwell:.0f}s — eyes on road"])
                    elif new_level == "warn":
                        subprocess.Popen(["notify-send", "-u", "normal", "-t", "3000",
                                          "Gaze Warning 🟡", "Eyes drifting off road"])
                    alert_level = new_level

                if dwell > ALERT_SEC:
                    bc, bt = (0, 0, 255), 24
                elif dwell > WARN_SEC:
                    bc, bt = (0, 220, 255), 16
                else:
                    bc, bt = None, 0
                if bc is not None:
                    cv2.rectangle(full, (0, 0), (w - 1, h - 1), bc, bt)
                    cv2.putText(full, f"OFF {dwell:.1f}s", (16, h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, bc, 2, cv2.LINE_AA)

                # throttled CSV row (~1 Hz) for the long acquisition
                if now - _last_log_mono >= 1.0:
                    _last_log_mono = now
                    _hr_raw = rppg.last_heart["bpm"] if rppg.last_heart else ""
                    _snr = rppg.last_heart["snr_db"] if rppg.last_heart else ""
                    _hr_sm = rppg.smooth_bpm if rppg.smooth_bpm is not None else ""
                    _rr = rppg.smooth_rpm if rppg.smooth_rpm is not None else ""
                    _hrvar = rppg.get_hr_variability()
                    _log_writer.writerow([
                        f"{now - _log_start:.2f}", int(face_present),
                        f"{_hr_raw:.1f}" if _hr_raw != "" else "",
                        f"{_hr_sm:.1f}" if _hr_sm != "" else "",
                        f"{_snr:.1f}" if _snr != "" else "",
                        f"{_rr:.1f}" if _rr != "" else "",
                        f"{_hrvar:.2f}" if _hrvar is not None else "",
                        f"{log_yaw_c:.1f}", f"{log_pitch_c:.1f}",
                        log_off_road, log_road_conf, f"{fps:.1f}", rppg.method,
                        f"{cur_ear:.3f}" if cur_ear is not None else "",
                        f"{pcl:.3f}" if pcl is not None else "",
                    ])
                    _log_file.flush()

                cv2.imshow("explore", full)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("d"):                        # dump rPPG/HRV diagnostic
                    import json
                    _dump = "/tmp/claude-1002/-home-joaobornelli-Documents-Project-gaze-fatigue/9f404eb9-7a40-497d-9a6e-6d91dcfa40c4/scratchpad/rppg_dump.txt"
                    with open(_dump, "a") as _f:
                        _f.write(json.dumps(rppg.debug_snapshot(), default=str) + "\n")
                    print(f"[rppg] snapshot dumped to {_dump}")
                elif key == ord("p"):                        # toggle POS <-> CHROM
                    rppg.method = "CHROM" if rppg.method == "POS" else "POS"
                    print(f"[rppg] method -> {rppg.method}")
                elif key == ord("c") and gaze_dirs:
                    road.seed(raw_yaw, raw_pitch)            # install bootstrap: look at road, press c
                elif key == ord("."):
                    PITCH_GAIN += 0.5
                elif key == ord(","):
                    PITCH_GAIN = max(PITCH_GAIN - 0.5, 1.0)
                elif key == ord("h"):
                    HEAD_YAW_SIGN = -HEAD_YAW_SIGN
                    road.H[:] = 0; road.anchor = None         # frame changed -> relearn road
                elif key == ord("b"):
                    HEAD_PITCH_SIGN = -HEAD_PITCH_SIGN
                    road.H[:] = 0; road.anchor = None
                elif key == ord("k"):
                    EYE_GAIN += 0.25
                    road.H[:] = 0; road.anchor = None
                elif key == ord("j"):
                    EYE_GAIN = max(EYE_GAIN - 0.25, 0.25)
                    road.H[:] = 0; road.anchor = None
                elif key == ord("]"):
                    GAZE_ALPHA = min(GAZE_ALPHA + 0.05, 1.0)
                elif key == ord("["):
                    GAZE_ALPHA = max(GAZE_ALPHA - 0.05, 0.05)
                continue

            pts_map = {i: (int(lms[i].x * w), int(lms[i].y * h))
                       for i in NEEDED if i < len(lms)}

            yaw = pitch = roll = 0.0
            forward = None
            R = None
            if result.facial_transformation_matrixes:
                R = np.array(result.facial_transformation_matrixes[0]).reshape(4, 4)[:3, :3]
                forward = R[:, FWD_COL]
                proj = np.hstack([R, np.zeros((3, 1))])
                _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj)
                pitch, yaw, roll = euler.flatten()

            rp, ri = eye_debug(stable, pts_map, RIGHT_IRIS, RIGHT_CORNERS, f"R DEPTH_K:{DEPTH_K:.2f} fwd:{FWD_SIGN:+.0f}", forward)
            lp, li = eye_debug(stable, pts_map, LEFT_IRIS,  LEFT_CORNERS,  f"L alpha:{alpha:.2f} [/]=depth f=flip", forward)
            if forward is not None:
                for inf, corners in ((ri, RIGHT_CORNERS), (li, LEFT_CORNERS)):
                    if inf:
                        pc = eyeball_center_persp(lms, corners, inf["R"], forward, w, h)
                        if pc:
                            inf["eye_c"], inf["R"] = pc
            full = stable.copy()
            draw_skull_guides(full, lms, w, h, [ri, li])
            if R is not None and NOSE in pts_map:
                draw_head_axes(full, pts_map[NOSE], R)
            draw_gaze_on_frame(full, ri)
            draw_gaze_on_frame(full, li)
            cv2.putText(full, f"yaw:{YAW_SIGN*yaw:+6.1f} pitch:{PITCH_SIGN*pitch:+6.1f} roll:{ROLL_SIGN*roll:+6.1f}  FPS:{fps:.1f}",
                        (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow("right_eye", rp)
            cv2.imshow("left_eye", lp)
            cv2.imshow("explore", full)
        else:
            # no face this frame: log a face=0 row so coverage gaps are explicit
            if now - _last_log_mono >= 1.0:
                _last_log_mono = now
                _hrvar = rppg.get_hr_variability()
                _log_writer.writerow([
                    f"{now - _log_start:.2f}", 0, "", "", "", "",
                    f"{_hrvar:.2f}" if _hrvar is not None else "",
                    "", "", "", log_road_conf, f"{fps:.1f}", rppg.method, "", "",
                ])
                _log_file.flush()

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("+") or key == ord("="):
            alpha = min(alpha + 0.05, 1.0)
            ema_frame = None  # reset accumulator on change
        elif key == ord("-"):
            alpha = max(alpha - 0.05, 0.05)
            ema_frame = None
        elif key == ord("]"):
            DEPTH_K += 0.1
        elif key == ord("["):
            DEPTH_K = max(DEPTH_K - 0.1, 0.0)
        elif key == ord("f"):
            FWD_SIGN = -FWD_SIGN
        elif key == ord("x"):
            GAZE_SX = -GAZE_SX
        elif key == ord("y"):
            GAZE_SY = -GAZE_SY
    cap.release()
    _log_file.close()
    detector.close()

cv2.destroyAllWindows()
