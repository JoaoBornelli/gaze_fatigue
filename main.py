"""
Gaze estimation experiment — restart, step by step.

STEP 1: head construction lines from facial landmarks.        [validated]
        - vertical midline (forehead → chin)
        - horizontal eye line (right outer corner → left outer corner)
        - 3D axes gizmo at the nose: right (red), down (green), forward (blue)
        Head axes come from the facial transformation matrix (true 3D head
        rotation) — landmark z is too compressed to derive them.

STEP 2: 3D eyeball spheres anchored to the head frame.
        - center = bony eye-corner midpoint pushed INTO the head along
          -forward by the eyeball radius
        - gaze ray = center → iris, extended outward
"""
import json
import os

import cv2 as cv
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
FRAME_MS = 33  # ~30 fps

# ── landmark indices ──────────────────────────────────────────────────────────
FOREHEAD        = 10    # top of the face midline
CHIN            = 152   # bottom of the face midline
NOSE_TIP        = 1
RIGHT_EYE_OUTER = 33    # subject's right eye (image-left when mirrored)
RIGHT_EYE_INNER = 133
LEFT_EYE_OUTER  = 263   # subject's left eye
LEFT_EYE_INNER  = 362
RIGHT_IRIS      = 468   # iris center, subject's right eye
LEFT_IRIS       = 473   # iris center, subject's left eye

AXIS_LEN = 90  # gizmo axis length in pixels

# ── eyeball tuning ────────────────────────────────────────────────────────────
# Sphere radius in multiples of the eye half-width.
# Anatomy: globe radius ~12mm vs palpebral fissure half-width ~15mm → ~0.8.
EYEBALL_RADIUS = 0.8

# How deep the sphere center sits BEHIND the eye-corner line, in multiples
# of the sphere radius. The corners are forward of the equator, so < 1.
# Split per axis: the vertical measurement behaves differently (eyelid
# occlusion damps iris y; MediaPipe pitch scale differs from yaw), so the
# parallax correction needs an independent vertical depth.
# CALIBRATION (border test, always looking at the camera lens):
#   - yaw side to side  → tune CENTER_DEPTH_H until border stays green
#   - nod up and down   → tune CENTER_DEPTH_V until border stays green
# Escapes toward where the nose points → increase; opposite → decrease.
# Mutable so auto-calibration can update them at runtime.
# depth_v converged to ~0.18 via V auto-calibration (iris y is damped by
# the eyelids, so the effective vertical parallax is much shallower).
TUNE = {"depth_h": 0.7, "depth_v": 0.18}

# Auto-calibration recorder: press V, nod up/down for ~5s looking at the
# camera lens. Fits residual_y = a + b·sin(pitch); b is exactly the depth
# error, so depth_v += b. (Same math would apply to H with yaw.)
REC = {"active": False, "data": []}
REC_FRAMES = 150  # ~5s at 30fps

CALIB_FILE = "calibration.json"


def load_calibration():
    if os.path.exists(CALIB_FILE):
        with open(CALIB_FILE) as f:
            data = json.load(f)
        TUNE.update(data.get("tune", {}))
        CAL["offsets"] = data.get("offsets")
        if data.get("screen_map") is not None:
            SCREEN_CAL["map"] = np.array(data["screen_map"])
        print(f"calibracao carregada de {CALIB_FILE}")


def save_calibration():
    screen_map = SCREEN_CAL["map"]
    with open(CALIB_FILE, "w") as f:
        json.dump({
            "tune": TUNE,
            "offsets": CAL["offsets"],
            "screen_map": screen_map.tolist() if screen_map is not None else None,
        }, f, indent=2)
    print(f"\ncalibracao salva em {CALIB_FILE}")

GAZE_LEN = 120  # drawn length of the gaze ray beyond the iris, in pixels

# ── gaze point on screen ──────────────────────────────────────────────────────
# Angular gaze → screen offset: point = center + tan(angle) * w * POINT_GAIN.
# Larger gain → small eye movements sweep more of the screen.
# (Fallback only — superseded by the 9-point screen calibration when present.)
POINT_GAIN = 1.0
# EMA smoothing for the on-screen point (0 = frozen, 1 = raw/jittery).
POINT_ALPHA = 0.35
_point_ema = {"xy": None}

# ── screen calibration (press P) ──────────────────────────────────────────────
# Shows 9 targets in a 3x3 grid; user looks at each one. Collects the gaze
# tangents per target and fits an affine map (tan_x, tan_y) → normalized
# screen position by least squares. Replaces the POINT_GAIN heuristic.
SCREEN_CAL = {
    "active": False,
    "idx": 0,          # current target
    "frames": 0,       # frames at current target (settle + collect)
    "samples": [],     # gaze tangents collected at current target
    "data": [],        # (target_norm, mean_tangent) pairs
    "map": None,       # 3x2 affine matrix, fitted
}
CAL_POINTS = [(x, y) for y in (0.12, 0.50, 0.88) for x in (0.08, 0.50, 0.92)]
CAL_SETTLE = 25    # frames to let the eye land on the target (~0.8s)
CAL_COLLECT = 35   # frames of samples per target (~1.2s)

# Approximate webcam focal length in image-width units (~60° horizontal FOV).
FOCAL = 0.9


def gaze_features(origin_xy, gaze_dir, w):
    """
    Ray ∩ screen-plane feature, normalized by frame width.

    Mapping only the gaze DIRECTION breaks under head translation: the ray
    origin moves but the map can't see it. The screen intersection point
    s = origin + f·tan(angle) compensates translation geometrically
    (screen offset in mm ∝ head offset + distance·tan; in pixels the
    common Z/f scale is absorbed by the affine fit).
    Returns None when the gaze doesn't point toward the camera.
    """
    if gaze_dir[2] >= -1e-3:
        return None
    tan_x = gaze_dir[0] / -gaze_dir[2]
    tan_y = gaze_dir[1] / -gaze_dir[2]
    return np.array([(origin_xy[0] + FOCAL * w * tan_x) / w,
                     (origin_xy[1] + FOCAL * w * tan_y) / w])

# Per-eye neutral-gaze calibration (angle kappa): each person's iris rest
# position is offset from the eye-corner midpoint, horizontally AND
# vertically, differently per eye — which makes the raw rays diverge.
# Press C while facing the camera frontally and looking at the lens:
# the per-eye offset is stored in HEAD-frame units (so it rotates with
# the head) and subtracted every frame after that.
CAL = {"offsets": None}   # [(nx, ny) per eye] in sphere-radius units


# ── detector ──────────────────────────────────────────────────────────────────

def setup_detector():
    base = python.BaseOptions(model_asset_path=MODEL_PATH)
    opts = vision.FaceLandmarkerOptions(
        base_options=base,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_facial_transformation_matrixes=True,  # real 3D head rotation
    )
    return vision.FaceLandmarker.create_from_options(opts)


# ── landmark helpers ──────────────────────────────────────────────────────────

def lm_3d(lm_list, idx, w, h):
    """
    Normalized landmark → 3D point in pixel scale.
    MediaPipe z is normalized like x (z * w keeps proportions);
    larger z = deeper into the head (away from the camera).
    """
    p = lm_list[idx]
    return np.array([p.x * w, p.y * h, p.z * w])


def head_axes(transform_matrix):
    """
    Orthonormal head frame from the facial transformation matrix.

    The top-left 3x3 block is the head's TRUE 3D rotation (computed by
    MediaPipe against a canonical face model). Its columns are the head
    axes in camera space — far more reliable than landmark z, which is
    compressed and makes axes never leave the image plane.

    Camera space is OpenGL-style (+x right, +y up, +z toward camera).
    Image space has y down and z into the scene, so convert each axis
    vector (vx, vy, vz) → (vx, -vy, -vz).

    Returns (right, down, forward) — forward points OUT of the face,
    toward the camera (negative image z when facing it).
    """
    r = np.array(transform_matrix)[:3, :3]

    def to_image(v):
        return np.array([v[0], -v[1], -v[2]])

    right   = to_image(r[:, 0])          # canonical +x = subject's left → image right
    down    = to_image(-r[:, 1])         # canonical +y = up → negate for down
    forward = to_image(r[:, 2])          # canonical +z = out of the face
    return right, down, forward


# ── drawing ───────────────────────────────────────────────────────────────────

def draw_construction_lines(frame, lm_list, w, h):
    """Vertical midline + horizontal eye line, drawn through the landmarks."""
    forehead = lm_3d(lm_list, FOREHEAD, w, h)[:2].astype(int)
    chin     = lm_3d(lm_list, CHIN,     w, h)[:2].astype(int)
    eye_r    = lm_3d(lm_list, RIGHT_EYE_OUTER, w, h)[:2].astype(int)
    eye_l    = lm_3d(lm_list, LEFT_EYE_OUTER,  w, h)[:2].astype(int)

    cv.line(frame, tuple(forehead), tuple(chin), (255, 255, 255), 1, cv.LINE_AA)
    cv.line(frame, tuple(eye_r), tuple(eye_l), (255, 255, 255), 1, cv.LINE_AA)


def draw_axes_gizmo(frame, lm_list, transform_matrix, w, h):
    """3D axes at the nose tip: right=red, down=green, forward=blue."""
    origin = lm_3d(lm_list, NOSE_TIP, w, h)
    right, down, forward = head_axes(transform_matrix)

    o = origin[:2].astype(int)
    for axis, color in ((right, (0, 0, 255)),      # red   (BGR)
                        (down, (0, 255, 0)),       # green
                        (forward, (255, 80, 0))):  # blue
        tip = (origin + axis * AXIS_LEN)[:2].astype(int)
        cv.arrowedLine(frame, tuple(o), tuple(tip), color, 2,
                       tipLength=0.18, line_type=cv.LINE_AA)


def draw_wire_sphere(frame, center, radius, axes):
    """
    Wireframe 3D sphere, orthographic projection:
      - silhouette (image-plane circle, always visible)
      - equator   in the (right, forward) plane  → rotates with head yaw
      - meridian  in the (down,  forward) plane  → rotates with head pitch
    Front-facing half (z toward camera) is drawn bright; back half dim.
    """
    right, down, forward = axes

    def ring(u, v, color_front, color_back):
        pts = []
        for t in np.linspace(0, 2 * np.pi, 48, endpoint=False):
            p = center + radius * (np.cos(t) * u + np.sin(t) * v)
            pts.append(p)
        for a, b in zip(pts, pts[1:] + pts[:1]):
            # closer to camera = smaller z
            front = (a[2] + b[2]) / 2.0 < center[2]
            cv.line(frame,
                    tuple(a[:2].astype(int)), tuple(b[:2].astype(int)),
                    color_front if front else color_back, 1, cv.LINE_AA)

    # silhouette: circle in the image plane
    cv.circle(frame, tuple(center[:2].astype(int)), int(radius),
              (200, 200, 200), 1, cv.LINE_AA)
    ring(right, forward, (255, 255, 255), (90, 90, 90))   # equator
    ring(down,  forward, (255, 255, 255), (90, 90, 90))   # meridian


def calibration_feedback(frame, errors_px, radius_px):
    """
    Peripheral-vision feedback for the look-at-the-camera calibration test:
    a thick window border that lerps green → red with the iris↔center
    distance (averaged over both eyes, normalized by the sphere radius).
    Also prints the error to the terminal for later review.
    """
    h, w = frame.shape[:2]
    err = float(np.mean(errors_px) / (radius_px + 1e-9))  # 0 = perfect
    t = min(err / 0.6, 1.0)                               # saturate at 60% of radius
    color = (0, int(255 * (1 - t)), int(255 * t))          # green → red (BGR)
    cv.rectangle(frame, (0, 0), (w - 1, h - 1), color, 16)
    print(f"erro iris-centro: {err:.2f} (0=perfeito)", end="\r")


def draw_eyeballs(frame, lm_list, axes, w, h):
    """
    3D eyeball spheres + gaze rays, projected onto the image.

    Per eye:
      - surface anchor = midpoint of the bony eye corners (stable: not
        affected by blinks/eyelids). x,y from landmarks are accurate.
      - eyeball center = anchor pushed INTO the head along -forward by
        the sphere radius. `forward` comes from the transformation matrix,
        so the parallax under head rotation is geometrically correct.
      - iris z is NOT taken from landmarks (too unreliable): the iris lies
        on the sphere by definition, so z is recovered from the sphere
        equation using the accurate iris x,y.
      - gaze ray = center → iris, extended outward by GAZE_LEN.

      wire sphere → eyeball (rotates with the head)
      gray dot    → projected center   cyan dot → iris
      green ray   → gaze direction
    """
    right, down, forward = axes
    into_head = -forward
    errors = []          # per-eye |iris - center| in the image plane
    raw_offsets = []     # per-eye uncalibrated offset, head-frame units
    residuals_y = []     # per-eye post-calibration vertical residual
    gaze_dirs = []       # per-eye unit gaze vector
    centers = []         # per-eye eyeball center (ray origins)
    last_radius = 1.0

    for eye_i, (iris_idx, outer_idx, inner_idx) in enumerate((
        (RIGHT_IRIS, RIGHT_EYE_OUTER, RIGHT_EYE_INNER),
        (LEFT_IRIS,  LEFT_EYE_OUTER,  LEFT_EYE_INNER),
    )):
        outer = lm_3d(lm_list, outer_idx, w, h)
        inner = lm_3d(lm_list, inner_idx, w, h)
        anchor = (outer + inner) / 2.0
        radius = np.linalg.norm((outer - inner)[:2]) / 2.0 * EYEBALL_RADIUS

        # Per-axis parallax depth, applied in image space: x-shift (yaw
        # parallax) scaled by H, y-shift (pitch parallax) by V.
        d_h, d_v = TUNE["depth_h"], TUNE["depth_v"]
        shift = into_head * radius
        shift = np.array([shift[0] * d_h,
                          shift[1] * d_v,
                          shift[2] * (d_h + d_v) / 2.0])
        center = anchor + shift

        # Raw iris offset (before calibration), expressed in the head frame
        # so the stored correction rotates with the head.
        iris_xy = lm_3d(lm_list, iris_idx, w, h)[:2]
        raw = iris_xy - center[:2]
        raw_offsets.append((float(np.dot(raw, right[:2])) / radius,
                            float(np.dot(raw, down[:2]))  / radius))

        # Apply per-eye neutral-gaze calibration: shift the model center
        # to where this eye's iris actually rests when looking straight.
        if CAL["offsets"] is not None:
            nx, ny = CAL["offsets"][eye_i]
            center = center + (nx * right + ny * down) * radius

        # The iris lies ON the sphere surface by definition, so we don't
        # trust the (compressed, unreliable) landmark z. Take the accurate
        # iris x,y and recover z from the sphere equation, choosing the
        # camera-side root: z = center_z - sqrt(r² - dx² - dy²).
        dxy = iris_xy - center[:2]
        d2 = float(dxy @ dxy)
        if d2 >= radius * radius:           # numeric safety: clamp onto sphere
            dxy *= (radius - 1e-3) / np.sqrt(d2)
            d2 = float(dxy @ dxy)
        dz = -np.sqrt(radius * radius - d2)  # toward the camera
        iris = center + np.array([dxy[0], dxy[1], dz])
        errors.append(np.sqrt(d2))
        residuals_y.append(float(np.dot(dxy, down[:2])) / radius)
        last_radius = radius

        gaze_dir = (iris - center) / radius   # exact unit vector by construction
        gaze_dirs.append(gaze_dir)
        centers.append(center)
        gaze_end = iris + gaze_dir * GAZE_LEN

        c = center[:2].astype(int)
        i = iris[:2].astype(int)
        e = gaze_end[:2].astype(int)

        draw_wire_sphere(frame, center, radius, axes)
        cv.arrowedLine(frame, tuple(c), tuple(e), (0, 255, 80), 2,
                       tipLength=0.12, line_type=cv.LINE_AA)
        cv.circle(frame, tuple(c), 2, (160, 160, 160), -1, cv.LINE_AA)
        cv.circle(frame, tuple(i), 3, (255, 200, 0), -1, cv.LINE_AA)

    calibration_feedback(frame, errors, last_radius)

    avg_gaze = np.mean(gaze_dirs, axis=0)
    avg_gaze /= np.linalg.norm(avg_gaze) + 1e-9
    avg_origin = np.mean(centers, axis=0)[:2]   # gaze ray origin (image px)
    return raw_offsets, float(np.mean(residuals_y)), avg_gaze, avg_origin


def draw_gaze_point(frame, gaze_dir, origin_xy, w, h):
    """
    Map the gaze ray (origin + direction) to a screen point and draw it.
    Uses the calibrated affine map when present; EMA-smoothed.
    """
    feat = gaze_features(origin_xy, gaze_dir, w)
    if feat is None:                # gaze not toward the camera — skip
        return

    if SCREEN_CAL["map"] is not None:
        # Calibrated affine map: [sx, sy, 1] @ M → normalized screen pos
        nx, ny = np.array([feat[0], feat[1], 1.0]) @ SCREEN_CAL["map"]
        target = np.array([nx * w, ny * h])
    else:
        target = np.array([feat[0] * w * POINT_GAIN,
                           feat[1] * w * POINT_GAIN])

    if _point_ema["xy"] is None:
        _point_ema["xy"] = target
    else:
        _point_ema["xy"] = (1 - POINT_ALPHA) * _point_ema["xy"] + POINT_ALPHA * target
    p = _point_ema["xy"]

    px = int(np.clip(p[0], 12, w - 12))
    py = int(np.clip(p[1], 12, h - 12))
    cv.circle(frame, (px, py), 12, (0, 60, 255), -1, cv.LINE_AA)
    cv.circle(frame, (px, py), 14, (255, 255, 255), 2, cv.LINE_AA)


def run_screen_calibration(frame, gaze_dir, origin_xy, w, h):
    """
    One frame of the 9-point screen calibration state machine.

    Per target: CAL_SETTLE frames to land the eye, then CAL_COLLECT frames
    collecting gaze tangents. After the last target, fit the affine map by
    least squares and save it.
    """
    sc = SCREEN_CAL
    tx_norm, ty_norm = CAL_POINTS[sc["idx"]]
    target_px = (int(tx_norm * w), int(ty_norm * h))

    # Draw the target: pulsing ring + center dot
    cv.circle(frame, target_px, 18, (0, 200, 255), 2, cv.LINE_AA)
    cv.circle(frame, target_px, 4, (0, 200, 255), -1, cv.LINE_AA)
    cv.putText(frame, f"olhe para o alvo  ({sc['idx'] + 1}/9)", (20, h - 24),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv.LINE_AA)

    sc["frames"] += 1
    if sc["frames"] > CAL_SETTLE and gaze_dir is not None:
        feat = gaze_features(origin_xy, gaze_dir, w)
        if feat is not None:
            sc["samples"].append(feat)

    if sc["frames"] >= CAL_SETTLE + CAL_COLLECT:
        if sc["samples"]:
            mean_tan = np.median(np.array(sc["samples"]), axis=0)  # robust to blinks
            sc["data"].append(((tx_norm, ty_norm), mean_tan))
        sc["idx"] += 1
        sc["frames"] = 0
        sc["samples"] = []

        if sc["idx"] >= len(CAL_POINTS):
            sc["active"] = False
            sc["idx"] = 0
            if len(sc["data"]) >= 6:   # need enough points for a stable fit
                X = np.array([[t[0], t[1], 1.0] for _, t in sc["data"]])
                Y = np.array([p for p, _ in sc["data"]])
                sc["map"], *_ = np.linalg.lstsq(X, Y, rcond=None)
                save_calibration()
                print("mapa de tela ajustado e salvo")
            else:
                print("\namostras insuficientes — repita a calibracao (P)")
            sc["data"] = []


def draw_status(frame, text):
    cv.putText(frame, text, (20, 40), cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (0, 255, 0), 2, cv.LINE_AA)


def draw_yaw_debug(frame, forward):
    """
    Show the yaw implied by the forward axis.
    forward x > 0 → face pointing image-right.
    """
    yaw_deg = np.degrees(np.arctan2(forward[0], -forward[2]))
    cv.putText(frame, f"yaw: {yaw_deg:+.1f} (azul p/ {'direita' if forward[0] > 0 else 'esquerda'})",
               (20, 75), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2, cv.LINE_AA)


# ── main loop ─────────────────────────────────────────────────────────────────

def main():
    load_calibration()
    detector = setup_detector()
    cap = cv.VideoCapture(0)
    ts = 0

    cv.namedWindow("gaze", cv.WND_PROP_FULLSCREEN)
    cv.setWindowProperty("gaze", cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

    print("Running — Q sai | C neutro | V vertical | P calibra tela")

    while True:
        ret, bgr = cap.read()
        if not ret:
            break

        bgr = cv.flip(bgr, 1)
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_img, ts)
        ts += FRAME_MS

        frame = bgr  # draw directly over the camera view
        h, w = frame.shape[:2]

        raw_offsets = None
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            draw_construction_lines(frame, lm, w, h)
            if result.facial_transformation_matrixes:
                matrix = result.facial_transformation_matrixes[0]
                axes = head_axes(matrix)
                raw_offsets, residual_y, avg_gaze, avg_origin = draw_eyeballs(frame, lm, axes, w, h)
                if SCREEN_CAL["active"]:
                    run_screen_calibration(frame, avg_gaze, avg_origin, w, h)
                else:
                    draw_gaze_point(frame, avg_gaze, avg_origin, w, h)
                draw_yaw_debug(frame, axes[2])

                # V auto-calibration: collect (sin_pitch, residual) pairs
                if REC["active"]:
                    forward = axes[2]
                    sin_pitch = -forward[1]  # image y is down; up = negative
                    REC["data"].append((sin_pitch, residual_y))
                    cv.putText(frame, f"REC {len(REC['data'])}/{REC_FRAMES} — acene SIM olhando p/ lente",
                               (20, 110), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv.LINE_AA)
                    if len(REC["data"]) >= REC_FRAMES:
                        REC["active"] = False
                        xs, ys = np.array(REC["data"]).T
                        if np.var(xs) < 1e-4:
                            print("\npouca variacao de pitch — acene mais, tente de novo (V)")
                        else:
                            b = float(np.cov(xs, ys)[0, 1] / np.var(xs))
                            TUNE["depth_v"] += b
                            save_calibration()
                            print(f"slope={b:+.3f} → depth_v ajustado para {TUNE['depth_v']:.2f}")
            status = "face detected"
            status += "  [calibrado]" if CAL["offsets"] else "  [C = calibrar olhando p/ camera]"
            draw_status(frame, status)
        else:
            draw_status(frame, "no face")

        cv.imshow("gaze", frame)
        key = cv.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c") and raw_offsets is not None:
            CAL["offsets"] = raw_offsets
            save_calibration()
            print(f"calibrado: {raw_offsets}")
        if key == ord("v"):
            REC["active"] = True
            REC["data"] = []
            print("\ngravando — acene a cabeca (sim-sim) olhando para a LENTE...")
        if key == ord("p"):
            SCREEN_CAL.update(active=True, idx=0, frames=0, samples=[], data=[])
            print("\ncalibracao de tela: olhe para cada alvo ate ele avancar")

    cap.release()
    detector.close()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
