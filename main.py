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
import csv
import json
import os
import textwrap
import time

import cv2 as cv
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "face_landmarker.task"
FRAME_MS = 33  # ~30 fps

CAPTURE_SIZE = (1920, 1080)   # largest MJPG mode of the webcam
SCREEN_MM = (345.0, 215.0)    # lit area of the 16" 16:10 screen (width, height)
CAM_ABOVE_MM = 4.0            # camera at the center, 4 mm above the lit area's top edge
SCALE_DIST_MM = 500.0         # eye-to-camera distance in the scale step
N_PER_BLOCK = 30              # random targets per G block
ARROW_FRAMES = 45             # max time to answer the arrow (~1.5 s)
SESSIONS_DIR = "sessions"
# screen resolution in logical pixels (xrandr). With FREERATIO Qt stretches the canvas
# over the whole window; the mm rule uses normalized positions, so it stays exact.
CANVAS_SIZE = (1536, 960)
LINE_H = 36                   # height of one on-screen text line, in canvas pixels
# result message of the last action, shown in the live-mode panel until `until`
MSG = {"text": None, "until": 0.0}

# ── landmark indices ──────────────────────────────────────────────────────────
FOREHEAD        = 10    # top of the face midline
CHIN            = 152   # bottom of the face midline
NOSE_TIP        = 1
# RIGHT_* is the image-left eye of the mirrored frame, which is the user's LEFT eye.
# MediaPipe calls it "right" because its indices refer to the unmirrored image. LEFT_* is the inverse.
RIGHT_EYE_OUTER = 33    # user's left eye
RIGHT_EYE_INNER = 133
LEFT_EYE_OUTER  = 263   # user's right eye
LEFT_EYE_INNER  = 362
RIGHT_IRIS      = 468   # iris center, user's left eye
LEFT_IRIS       = 473   # iris center, user's right eye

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

# ── screen calibration (press P) and data collection (press G) ────────────────
# P shows 9 targets in a 3x3 grid; user looks at each one. Collects the gaze
# tangents per target and fits an affine map (tan_x, tan_y) → normalized
# canvas position by least squares. Replaces the POINT_GAIN heuristic.
# G runs the same calib block, then 3 blocks of random targets, and records
# every frame with the target position in mm (see write_session).
SCREEN_CAL = {
    "active": False,
    "idx": 0,          # current target
    "frames": 0,       # frames at current target (settle + collect + arrow)
    "samples": [],     # gaze tangents collected at current target
    "data": [],        # (target_norm, mean_tangent) pairs
    "map": None,       # 3x2 affine matrix, fitted
    "points": [],      # (x_norm, y_norm, block) per target
    "session": None,   # G session state (None during P and live mode)
    "wait": None,      # instruction lines while waiting for SPACE (G only)
    "scale": None,     # landmarks of the scale step (None outside it)
}
CAL_POINTS = [(x, y) for y in (0.12, 0.50, 0.88) for x in (0.08, 0.50, 0.92)]
CAL_SETTLE = 25    # frames to let the eye land on the target (~0.8s)
CAL_COLLECT = 35   # frames of samples per target (~1.2s)
_ARROW_LINES = [
    "No fim de cada alvo aparece uma seta pequena no centro:",
    "seta para a ESQUERDA: aperte F    seta para a DIREITA: aperte J",
    "Aperte ESPACO para comecar.",
]
G_TEXT = {
    "escala": [
        "Etapa 1/5 - Escala",
        "1. Sente com os OLHOS a 50 cm da camera. Meca com uma trena.",
        "2. Olhe para a LENTE da camera.",
        "3. Aperte ESPACO e fique parado por 1 segundo.",
        "Q sai e grava o que ja foi coletado.",
    ],
    "calib": ["Etapa 2/5 - Calibracao (9 alvos)",
              "Olhe para o CENTRO de cada alvo. Cabeca parada."] + _ARROW_LINES,
    "parada": ["Etapa 3/5 - Cabeca parada (30 alvos)",
               "Cabeca PARADA. Olhe para o CENTRO de cada alvo."] + _ARROW_LINES,
    "movimento": ["Etapa 4/5 - Cabeca em movimento (30 alvos)",
                  "Mova a cabeca DEVAGAR: lados, cima, baixo, inclinar.",
                  "Mantenha o olho no CENTRO do alvo."] + _ARROW_LINES,
    "distancia": ["Etapa 5/5 - Distancia (30 alvos)",
                  "Aproxime e afaste o rosto da tela DEVAGAR.",
                  "Mantenha o olho no CENTRO do alvo."] + _ARROW_LINES,
}
G_STEP = {"calib": "Etapa 2/5 Calibracao", "parada": "Etapa 3/5 Cabeca parada",
          "movimento": "Etapa 4/5 Cabeca em movimento", "distancia": "Etapa 5/5 Distancia"}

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

def iris_diameters(lms, w, h):
    """
    Horizontal iris diameter in capture pixels, shape (..., 2) = [right, left].
    `lms` is (..., 478, 3), normalized as MediaPipe delivers it.
    """
    a = lms[..., [469, 474], :2] * (w, h)
    b = lms[..., [471, 476], :2] * (w, h)
    return np.linalg.norm(a - b, axis=-1)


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


def draw_gaze_point(canvas, gaze_dir, origin_xy, w):
    """
    Map the gaze ray (origin + direction) to a canvas point and draw it.
    Uses the calibrated affine map when present; EMA-smoothed.
    `w` is the camera frame width (feature scale); the canvas has its own size.
    """
    h_c, w_c = canvas.shape[:2]
    feat = gaze_features(origin_xy, gaze_dir, w)
    if feat is None:                # gaze not toward the camera — skip
        return

    if SCREEN_CAL["map"] is not None:
        # Calibrated affine map: [sx, sy, 1] @ M → normalized canvas pos
        nx, ny = np.array([feat[0], feat[1], 1.0]) @ SCREEN_CAL["map"]
        target = np.array([nx * w_c, ny * h_c])
    else:
        target = np.array([feat[0] * w_c * POINT_GAIN,
                           feat[1] * w_c * POINT_GAIN])

    if _point_ema["xy"] is None:
        _point_ema["xy"] = target
    else:
        _point_ema["xy"] = (1 - POINT_ALPHA) * _point_ema["xy"] + POINT_ALPHA * target
    p = _point_ema["xy"]

    px = int(np.clip(p[0], 12, w_c - 12))
    py = int(np.clip(p[1], 12, h_c - 12))
    cv.circle(canvas, (px, py), 12, (0, 60, 255), -1, cv.LINE_AA)
    cv.circle(canvas, (px, py), 14, (255, 255, 255), 2, cv.LINE_AA)


def write_session(complete):
    """
    Write the G session folder (meta, targets, frames, .npy) and, when the
    map was fitted in this session, the error report of the current model
    (returned; None without a map).
    """
    s = SCREEN_CAL["session"]
    d = s["dir"]
    i = SCREEN_CAL["idx"]
    # an interrupted session can stop inside a target: its frames are in frames.csv,
    # so it needs its line in targets.csv too (valid 0, no answer)
    if not complete and s["rows"] and s["rows"][-1][2] == i and all(t[0] != i for t in s["targets"]):
        x, y, block = SCREEN_CAL["points"][i]
        s["targets"].append((i, block, x, y, s["arrows"][i], "", 0))
    lms = np.array(s["lms"], np.float32).reshape(-1, 478, 3)
    # shortcut: uma queda do processo perde os .npy, gravar em partes se isso acontecer
    np.save(f"{d}/landmarks.npy", lms)
    np.save(f"{d}/head_matrix.npy", np.array(s["mats"], np.float32).reshape(-1, 4, 4))

    with open(f"{d}/frames.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame_id", "t_ms", "target_id", "phase", "crop_x", "crop_y",
                     "crop_w", "crop_h", "feat_x", "feat_y"])
        wr.writerows(s["rows"])
    with open(f"{d}/targets.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["target_id", "block", "x_norm", "y_norm", "x_mm", "y_mm",
                     "arrow", "key", "valid"])
        for tid, block, x, y, arrow, key, valid in s["targets"]:
            wr.writerow([tid, block, x, y, (x - 0.5) * SCREEN_MM[0],
                         CAM_ABOVE_MM + y * SCREEN_MM[1], arrow, key, valid])

    cal = s["cal"]
    with open(f"{d}/meta.json", "w") as f:
        json.dump({
            "session": os.path.basename(d), "seed": s["seed"], "complete": complete,
            "capture_w": s["capture_w"], "capture_h": s["capture_h"],
            "fps_mean": float(np.mean(s["fps"])) if s["fps"] else None,
            "flipped": True,    # frames and landmarks come from the mirrored image
            "canvas_w": s["canvas"][0], "canvas_h": s["canvas"][1],
            "screen_mm": list(SCREEN_MM), "cam_above_mm": CAM_ABOVE_MM,
            "scale_dist_mm": SCALE_DIST_MM,
            "iris_ref_px": None if s["iris_ref"] is None else s["iris_ref"].tolist(),
            "settle": CAL_SETTLE, "collect": CAL_COLLECT, "arrow_frames": ARROW_FRAMES,
            "tune": cal["tune"], "offsets": cal["offsets"], "screen_map": cal["screen_map"],
            "frames_no_face": s["no_face"],
        }, f, indent=2)

    if cal["screen_map"] is None:      # no map fitted in this session: nothing to score
        return None

    # Error of the current model: prediction vs target, frames with a valid
    # answer in the collect and arrow phases.
    M = np.array(cal["screen_map"])
    iris_ref = float(np.mean(s["iris_ref"]))
    iris_px = iris_diameters(lms, s["capture_w"], s["capture_h"]).mean(axis=1)
    tgt = {t[0]: t for t in s["targets"]}
    err = {}
    for r, ipx in zip(s["rows"], iris_px):
        t = tgt.get(r[2])
        if t is None or not t[6] or r[3] == "settle" or r[8] == "":
            continue
        nx, ny = np.array([r[8], r[9], 1.0]) @ M
        # the mm origin (lens) cancels in the difference
        err_mm = float(np.hypot((nx - t[2]) * SCREEN_MM[0], (ny - t[3]) * SCREEN_MM[1]))
        dist_mm = SCALE_DIST_MM * iris_ref / ipx
        # shortcut: ignora a inclinação da linha de visada sobre a tela, a medida certa vem com o rótulo por olho do treino
        e = err.setdefault(t[1], {"mm": [], "deg": []})
        e["mm"].append(err_mm)
        e["deg"].append(float(np.degrees(np.arctan(err_mm / dist_mm))))

    report = {}
    for b in dict.fromkeys(t[1] for t in s["targets"]):
        e = err.get(b, {"mm": [], "deg": []})
        st = {"n_targets_valid": sum(1 for t in s["targets"] if t[1] == b and t[6]),
              "n_targets": sum(1 for t in s["targets"] if t[1] == b),
              "n_frames": len(e["mm"])}
        for unit, v in e.items():
            st[f"median_{unit}"] = float(np.median(v)) if v else None
            st[f"p90_{unit}"] = float(np.percentile(v, 90)) if v else None
        if b == "calib":
            st["in_sample"] = True     # the map was fitted on this block
        report[b] = st
    with open(f"{d}/report.json", "w") as f:
        json.dump(report, f, indent=2)

    fmt = lambda v: "    -" if v is None else f"{v:5.1f}"
    print(f"\n{'bloco':10s} {'alvos':>7s} {'quadros':>8s} {'mm med':>7s} {'mm p90':>7s} "
          f"{'gr med':>7s} {'gr p90':>7s}")
    for b, st in report.items():
        print(f"{b:10s} {st['n_targets_valid']:>3d}/{st['n_targets']:<3d} {st['n_frames']:>8d} "
              f"{fmt(st['median_mm']):>7s} {fmt(st['p90_mm']):>7s} "
              f"{fmt(st['median_deg']):>7s} {fmt(st['p90_deg']):>7s}"
              + ("  (in_sample)" if st.get("in_sample") else ""))
    print(f"relatorio em {d}/report.json")
    return report


def run_screen_calibration(canvas, gaze_dir, origin_xy, w, obs, key):
    """
    One frame of the screen calibration state machine, drawn on the canvas.

    P: per target, CAL_SETTLE frames to land the eye, then CAL_COLLECT frames
    collecting gaze features. After the calib block, fit the affine map by
    least squares and save it.
    G (session is not None): scale step, the same calib block plus an arrow
    phase (answer with F = left, J = right), then 3 blocks of random targets,
    each one behind an instruction screen. Every frame with face and matrix
    (`obs`) is recorded. `key` is the key pressed after the previous frame.
    """
    sc = SCREEN_CAL
    s = sc["session"]
    ch, cw = canvas.shape[:2]
    if s is not None:
        s["canvas"] = (cw, ch)

    if sc["wait"] is not None:                    # instruction screen, G only
        draw_status(canvas, sc["wait"], (60, (ch - LINE_H * len(sc["wait"])) // 2))
        if key == 32:
            sc["wait"] = None
            if s["iris_ref"] is None:             # the first screen precedes the scale step
                sc["scale"] = []
        return

    if sc["scale"] is not None:                   # scale step: iris size at SCALE_DIST_MM
        draw_status(canvas, [f"Etapa 1/5 - Medindo... fique parado olhando a LENTE ({len(sc['scale'])}/30)"],
                    (60, (ch - LINE_H) // 2))
        if obs is not None:
            sc["scale"].append(obs["lm"])
        if len(sc["scale"]) >= 30:
            diam = iris_diameters(np.array(sc["scale"]), s["capture_w"], s["capture_h"])
            s["iris_ref"] = np.median(diam, axis=0)
            sc["scale"] = None
            sc["wait"] = G_TEXT["calib"]
        return

    x, y, block = sc["points"][sc["idx"]]
    tx, ty = int(x * cw), int(y * ch)

    # Arrow answer: only a key pressed while the arrow was on screen; the first decides.
    answer = None
    if s is not None and sc["frames"] > CAL_SETTLE + CAL_COLLECT and key in (ord("f"), ord("j")):
        answer = "L" if key == ord("f") else "R"
    sc["frames"] += 1
    f = sc["frames"]
    phase = ("settle" if f <= CAL_SETTLE
             else "collect" if f <= CAL_SETTLE + CAL_COLLECT else "arrow")

    cv.circle(canvas, (tx, ty), 18, (0, 200, 255), 2, cv.LINE_AA)
    if phase == "arrow":
        side = -1 if s["arrows"][sc["idx"]] == "L" else 1
        # white arrow in place of the center dot, ~20 px tall head
        cv.arrowedLine(canvas, (tx - 20 * side, ty), (tx + 20 * side, ty), (255, 255, 255),
                       thickness=3, line_type=cv.LINE_AA, tipLength=0.35)
    else:
        cv.circle(canvas, (tx, ty), 4, (0, 200, 255), -1, cv.LINE_AA)
    in_block = [i for i, p in enumerate(sc["points"]) if p[2] == block]
    i_in = sc["idx"] - in_block[0] + 1
    if s is None:
        lines = ["P - Calibracao de tela: olhe para o CENTRO do alvo ate ele pular.",
                 f"Mantenha a cabeca parada.   Alvo {i_in}/{len(in_block)}   Q sai"]
    else:
        lines = [f"{G_STEP[block]} - alvo {i_in}/{len(in_block)}   seta: F esquerda, J direita   Q sai"]
        if obs is None:
            draw_status(canvas, ["ROSTO NAO DETECTADO - volte para a frente da camera"], (20, 20), (0, 0, 255))
    draw_status(canvas, lines, (20, ch - 20 - LINE_H * len(lines)))

    feat = gaze_features(origin_xy, gaze_dir, w) if gaze_dir is not None else None
    if phase == "collect" and feat is not None:
        sc["samples"].append(feat)

    if s is not None:
        if obs is None:
            s["no_face"] += 1
        else:
            # face crop from the clean mirrored frame: landmark box + 20% per side
            H, W = obs["clean"].shape[:2]
            px = obs["lm"][:, :2] * (W, H)
            lo, hi = px.min(axis=0), px.max(axis=0)
            pad = 0.2 * (hi - lo)
            x0, y0 = np.maximum(lo - pad, 0).astype(int)
            x1, y1 = np.minimum(hi + pad, (W, H)).astype(int)
            if x1 <= x0 or y1 <= y0:   # empty crop: cv.imwrite would raise, so count it as no face
                s["no_face"] += 1
            else:
                fid = len(s["rows"])
                cv.imwrite(f"{s['dir']}/faces/{fid:06d}.jpg", obs["clean"][y0:y1, x0:x1],
                           [cv.IMWRITE_JPEG_QUALITY, 95])
                s["rows"].append((fid, int((obs["t"] - s["t0"]) * 1000), sc["idx"], phase,
                                  x0, y0, x1 - x0, y1 - y0,
                                  "" if feat is None else feat[0], "" if feat is None else feat[1]))
                s["lms"].append(obs["lm"])
                s["mats"].append(obs["matrix"])

    if answer or f >= CAL_SETTLE + CAL_COLLECT + (ARROW_FRAMES if s is not None else 0):
        if block == "calib" and sc["samples"]:
            mean_tan = np.median(np.array(sc["samples"]), axis=0)  # robust to blinks
            sc["data"].append(((x, y), mean_tan))
        if s is not None:
            arrow = s["arrows"][sc["idx"]]
            s["targets"].append((sc["idx"], block, x, y, arrow, answer or "", int(answer == arrow)))
        sc["idx"] += 1
        sc["frames"] = 0
        sc["samples"] = []
        nxt = sc["points"][sc["idx"]][2] if sc["idx"] < len(sc["points"]) else None
        ended = nxt != block

        # The map is fitted at the end of the calib block, not at the end of the list.
        if ended and block == "calib":
            if len(sc["data"]) >= 6:   # need enough points for a stable fit
                X = np.array([[t[0], t[1], 1.0] for _, t in sc["data"]])
                Y = np.array([p for p, _ in sc["data"]])
                sc["map"], *_ = np.linalg.lstsq(X, Y, rcond=None)
                save_calibration()
                print("mapa de tela ajustado e salvo")
                MSG.update(text="Mapa de tela ajustado.", until=time.monotonic() + 5)
                if s is not None:
                    s["cal"] = {"tune": dict(TUNE), "offsets": CAL["offsets"],
                                "screen_map": sc["map"].tolist()}
            else:
                print("\namostras insuficientes — repita a calibracao (P/G)")
                MSG.update(text="Poucos alvos com amostra: aperte P (ou G) de novo.",
                           until=time.monotonic() + 5)
                nxt = None             # ends the session

        if nxt is None:
            if s is not None:
                report = write_session(sc["idx"] >= len(sc["points"]))
                if report is not None:
                    med = [report.get(b, {}).get("median_mm") for b in ("parada", "movimento", "distancia")]
                    med = ["-" if v is None else f"{v:.1f}" for v in med]
                    MSG.update(text=f"Sessao gravada em {s['dir']}. Erro mediano: parada {med[0]} mm, "
                                    f"movimento {med[1]} mm, distancia {med[2]} mm.",
                               until=time.monotonic() + 5)
            sc.update(active=False, idx=0, data=[], session=None)
        elif ended:
            sc["wait"] = G_TEXT[nxt]


def draw_status(img, lines, pos, color=(255, 255, 255)):
    """Draw text lines one under the other, each on a dark box to read over the camera image."""
    x, y = pos
    for i, line in enumerate(lines):
        (tw, _), _ = cv.getTextSize(line, cv.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        top = y + i * LINE_H
        cv.rectangle(img, (x - 8, top), (x + tw + 8, top + LINE_H - 2), (30, 30, 30), -1)
        cv.putText(img, line, (x, top + LINE_H - 10), cv.FONT_HERSHEY_SIMPLEX, 0.8,
                   color, 2, cv.LINE_AA)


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
    cap.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    # the webcam may refuse the request: keep the real size
    cap_w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    cap_h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    print(f"captura: {cap_w}x{cap_h}")
    ts = 0
    fps, t_prev, key = 0.0, time.monotonic(), 255

    # FREERATIO: the image fills the window, no bars. GUI_NORMAL: no Qt toolbar.
    cv.namedWindow("gaze", cv.WINDOW_NORMAL | cv.WINDOW_FREERATIO | cv.WINDOW_GUI_NORMAL)
    cw, ch = CANVAS_SIZE
    # Qt ignores the full-screen request made before the window is shown
    cv.imshow("gaze", np.zeros((ch, cw, 3), np.uint8))
    cv.waitKey(30)
    cv.setWindowProperty("gaze", cv.WND_PROP_FULLSCREEN, cv.WINDOW_FULLSCREEN)

    print("Running — Q sai | C neutro | V vertical | P calibra tela | G coleta")

    while True:
        ret, bgr = cap.read()
        if not ret:
            break

        now = time.monotonic()
        fps_now = 1.0 / max(now - t_prev, 1e-6)
        fps = fps_now if fps == 0 else 0.95 * fps + 0.05 * fps_now
        t_prev = now

        bgr = cv.flip(bgr, 1)
        in_g = SCREEN_CAL["session"] is not None
        clean = bgr.copy() if in_g else None   # the drawing below paints over bgr
        rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = detector.detect_for_video(mp_img, ts)
        ts += FRAME_MS

        frame = bgr  # draw directly over the camera view
        h, w = frame.shape[:2]

        raw_offsets = avg_gaze = avg_origin = obs = None
        if result.face_landmarks:
            lm = result.face_landmarks[0]
            draw_construction_lines(frame, lm, w, h)
            if result.facial_transformation_matrixes:
                matrix = result.facial_transformation_matrixes[0]
                axes = head_axes(matrix)
                raw_offsets, residual_y, avg_gaze, avg_origin = draw_eyeballs(frame, lm, axes, w, h)
                draw_yaw_debug(frame, axes[2])
                if in_g:
                    obs = {"clean": clean, "t": now,
                           "lm": np.array([[p.x, p.y, p.z] for p in lm], np.float32),
                           "matrix": np.asarray(matrix, np.float32)}

                # V auto-calibration: collect (sin_pitch, residual) pairs
                if REC["active"]:
                    forward = axes[2]
                    sin_pitch = -forward[1]  # image y is down; up = negative
                    REC["data"].append((sin_pitch, residual_y))
                    if len(REC["data"]) >= REC_FRAMES:
                        REC["active"] = False
                        xs, ys = np.array(REC["data"]).T
                        if np.var(xs) < 1e-4:
                            print("\npouca variacao de pitch — acene mais, tente de novo (V)")
                            MSG.update(text="Pouca variacao: acene mais e aperte V de novo.",
                                       until=time.monotonic() + 5)
                        else:
                            b = float(np.cov(xs, ys)[0, 1] / np.var(xs))
                            TUNE["depth_v"] += b
                            save_calibration()
                            print(f"slope={b:+.3f} → depth_v ajustado para {TUNE['depth_v']:.2f}")
                            MSG.update(text=f"Vertical ajustado: depth_v = {TUNE['depth_v']:.2f}.",
                                       until=time.monotonic() + 5)

        # Canvas: black background of fixed size, stretched by Qt over the window.
        canvas = np.zeros((ch, cw, 3), np.uint8)
        if not in_g:                           # G shows no camera image
            scale = min(cw / w, ch / h)
            nw, nh = int(w * scale), int(h * scale)
            x0, y0 = (cw - nw) // 2, (ch - nh) // 2
            canvas[y0:y0 + nh, x0:x0 + nw] = cv.resize(frame, (nw, nh))
        cv.rectangle(canvas, (0, 0), (cw - 1, ch - 1), (128, 128, 128), 1)

        # Live-mode panel (drawn on the canvas, after the camera image); hidden during P and G.
        if not SCREEN_CAL["active"]:
            if REC["active"]:
                draw_status(canvas, ["V - Calibracao vertical",
                                     "Olhe para a LENTE da camera e acene SIM devagar",
                                     "(cabeca para cima e para baixo) ate o contador chegar ao fim.",
                                     f"Gravando {len(REC['data'])}/{REC_FRAMES}"], (20, 20))
            else:
                face = bool(result.face_landmarks)
                if not face:
                    nxt_step = "Posicione o rosto na frente da camera."
                elif CAL["offsets"] is None:
                    nxt_step = "Aperte C de frente, olhando para a LENTE."
                elif SCREEN_CAL["map"] is None:
                    nxt_step = "Aperte P para calibrar a tela."
                else:
                    nxt_step = "Aperte G para gravar uma sessao de coleta."
                panel = [f"Status: {'rosto OK' if face else 'SEM ROSTO'}"
                         f" | neutro (C): {'falta' if CAL['offsets'] is None else 'feito'}"
                         f" | tela (P): {'falta' if SCREEN_CAL['map'] is None else 'feito'}"
                         f" | {cap_w}x{cap_h} {fps:.0f} fps",
                         f"Proximo passo: {nxt_step}",
                         "C  neutro: de frente, olhe para a LENTE e aperte C",
                         "V  vertical (opcional): aperte V e acene SIM olhando a LENTE",
                         "P  tela: 9 alvos, olhe o centro de cada um ate ele pular",
                         "G  coleta guiada com alvos (cerca de 5 min)",
                         "Q  sair"]
                draw_status(canvas, panel, (20, 20))
                if MSG["text"] is not None and time.monotonic() < MSG["until"]:
                    draw_status(canvas, textwrap.wrap(MSG["text"], 70),
                                (20, 20 + LINE_H * len(panel)), (0, 255, 255))

        if in_g:
            SCREEN_CAL["session"]["fps"].append(fps)
        # G runs on every frame (face or not); P only advances with a face.
        if SCREEN_CAL["active"] and (in_g or avg_gaze is not None):
            run_screen_calibration(canvas, avg_gaze, avg_origin, w, obs, key)
        elif avg_gaze is not None:
            draw_gaze_point(canvas, avg_gaze, avg_origin, w)

        cv.imshow("gaze", canvas)
        key = cv.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if SCREEN_CAL["session"] is not None:
            continue                           # c, v, p and g do nothing during G
        if key == ord("c"):
            if raw_offsets is not None:
                CAL["offsets"] = raw_offsets
                save_calibration()
                print(f"calibrado: {raw_offsets}")
                MSG.update(text="Neutro calibrado.", until=time.monotonic() + 5)
            else:
                MSG.update(text="Sem rosto: posicione o rosto e aperte C de novo.",
                           until=time.monotonic() + 5)
        if key == ord("v"):
            REC["active"] = True
            REC["data"] = []
            print("\ngravando — acene a cabeca (sim-sim) olhando para a LENTE...")
        if key == ord("p"):
            SCREEN_CAL.update(active=True, idx=0, frames=0, samples=[], data=[],
                              points=[(x, y, "calib") for x, y in CAL_POINTS],
                              session=None, wait=None, scale=None)
            print("\ncalibracao de tela: olhe para cada alvo ate ele avancar")
        if key == ord("g"):
            t = time.time()
            seed = int(t)                      # session start, in seconds
            rng = np.random.default_rng(seed)
            points = [(x, y, "calib") for x, y in CAL_POINTS]
            for block in ("parada", "movimento", "distancia"):
                points += [(float(x), float(y), block)
                           for x, y in rng.uniform(0.05, 0.95, (N_PER_BLOCK, 2))]
            d = f"{SESSIONS_DIR}/{time.strftime('%Y%m%d-%H%M%S', time.localtime(t))}"
            os.makedirs(f"{d}/faces", exist_ok=True)
            SCREEN_CAL.update(
                active=True, idx=0, frames=0, samples=[], data=[], points=points,
                wait=G_TEXT["escala"], scale=None,
                session={"dir": d, "seed": seed, "t0": time.monotonic(),
                         "arrows": [("L", "R")[a] for a in rng.integers(0, 2, len(points))],
                         "capture_w": cap_w, "capture_h": cap_h, "canvas": (cw, ch),
                         "rows": [], "lms": [], "mats": [], "targets": [], "no_face": 0,
                         "iris_ref": None, "fps": [],
                         "cal": {"tune": None, "offsets": None, "screen_map": None}})
            print(f"\nsessao G em {d}")

    # any exit from the loop (q, or the camera stopping) saves an open session;
    # a finished session already set session to None in run_screen_calibration
    if SCREEN_CAL["session"] is not None:
        write_session(False)
    cap.release()
    detector.close()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
