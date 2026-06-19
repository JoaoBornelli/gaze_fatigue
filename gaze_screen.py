# gaze_screen.py — protótipo descartável: olhando-pra-tela vs fora-da-tela
import time
import json
import math
import statistics

import cv2
import numpy as np

# Heavy imports (ptgaze, torch) are done lazily inside estimate_gaze() so that
# `from gaze_screen import classify, Debouncer` works without loading torch or
# the model (useful for tests, CI, and any environment without the weights).
#
# NOTE: the gaze engine is ptgaze ETH-XGaze, which currently runs only in the
# .venv310 env (torch + py3.10). Launch with: .venv310/bin/python gaze_screen.py

TH_YAW = 10.0          # degrees of horizontal tolerance from neutral
TH_PITCH = 10.0        # decqgrees of vertical tolerance from neutral
DEBOUNCE_FRAMES = 3    # consecutive *processed* frames before flipping the label
CALIB_PATH = "gaze_screen_calib.json"

CAPTURE_FPS = 30       # requested webcam capture rate (try 60 if your cam supports)
PROCESS_EVERY_N = 4    # run the gaze model on 1 of every N captured frames


# ── Overlay helper ──────────────────────────────────────────────────────────────

def draw_overlay(frame, lines, color):
    """Draw a stack of text lines in the top-left corner of the frame."""
    y = 40
    for i, text in enumerate(lines):
        scale = 1.4 if i == 0 else 0.6
        thick = 3 if i == 0 else 1
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thick, cv2.LINE_AA)
        y += 50 if i == 0 else 26
    return frame


# ── Gaze backend: ptgaze ETH-XGaze (lazy-initialised singleton) ────────────────
#
# Wraps ptgaze's GazeEstimator end-to-end: MediaPipe landmarks → solvePnP head
# pose → head-pose normalization warp → ResNet-18 (ETH-XGaze) → 3D gaze vector.
# This is the engine validated to "respond very well" and decouple head/eye.

_ESTIMATOR = None


def _build_ethxgaze_config():
    """Replicate ptgaze's `--mode eth-xgaze --device cpu` config (the validated one)."""
    import pathlib
    from omegaconf import OmegaConf
    import ptgaze
    from ptgaze.utils import expanduser_all, download_ethxgaze_model

    package_root = pathlib.Path(ptgaze.__file__).parent.resolve()
    config = OmegaConf.load(package_root / "data/configs/eth-xgaze.yaml")
    config.PACKAGE_ROOT = package_root.as_posix()
    config.device = "cpu"
    expanduser_all(config)
    download_ethxgaze_model()  # no-op once cached in ~/.ptgaze/models/
    return config


def _init_backend():
    """Lazily construct the module-level ptgaze GazeEstimator singleton."""
    global _ESTIMATOR
    if _ESTIMATOR is None:
        from ptgaze.gaze_estimator import GazeEstimator
        _ESTIMATOR = GazeEstimator(_build_ethxgaze_config())


def _bbox_area(face):
    (x1, y1), (x2, y2) = face.bbox
    return (x2 - x1) * (y2 - y1)


def estimate_gaze_full(frame):
    """BGR frame -> (yaw_deg, pitch_deg, bbox) or None if no face.
    bbox is (x1, y1, x2, y2) of the largest detected face."""
    _init_backend()
    faces = _ESTIMATOR.detect_faces(frame)
    if not faces:
        return None
    face = max(faces, key=_bbox_area)
    _ESTIMATOR.estimate_gaze(frame, face)
    # ptgaze's vector_to_angle returns (pitch, yaw) in RADIANS; we expose
    # (yaw_deg, pitch_deg) to match classify() and draw_gaze_arrow().
    pitch_rad, yaw_rad = face.vector_to_angle(face.gaze_vector)
    (x1, y1), (x2, y2) = face.bbox.astype(int)
    return math.degrees(float(yaw_rad)), math.degrees(float(pitch_rad)), (x1, y1, x2, y2)


def estimate_gaze(frame):
    """BGR frame -> (yaw_deg, pitch_deg) in DEGREES, or None if no face."""
    r = estimate_gaze_full(frame)
    return None if r is None else (r[0], r[1])


def draw_gaze_arrow(frame, bbox, yaw_deg, pitch_deg, color):
    """Draw the face box + a single arrow from the face center pointing where
    the gaze is directed (yakhyo convention: pitch>0 up, yaw>0 toward image-left)."""
    x1, y1, x2, y2 = bbox
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    length = (x2 - x1)  # arrow length scales with face size
    yaw, pitch = math.radians(yaw_deg), math.radians(pitch_deg)
    dx = -length * math.sin(yaw) * math.cos(pitch)
    dy = -length * math.sin(pitch)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1)
    cv2.arrowedLine(frame, (cx, cy), (int(cx + dx), int(cy + dy)),
                    color, 2, cv2.LINE_AA, tipLength=0.2)


# ── Calibration ────────────────────────────────────────────────────────────────

def load_calib():
    try:
        with open(CALIB_PATH) as f:
            d = json.load(f)
        return float(d["yaw0"]), float(d["pitch0"])
    except (FileNotFoundError, KeyError, ValueError):
        return None


def save_calib(yaw0, pitch0):
    with open(CALIB_PATH, "w") as f:
        json.dump({"yaw0": yaw0, "pitch0": pitch0}, f)


def calibrate(cap, duration=1.0):
    """Collect gaze for `duration` seconds; return median (yaw0, pitch0) or None."""
    yaws, pitches = [], []
    t_end = time.monotonic() + duration
    while time.monotonic() < t_end:
        ok, frame = cap.read()
        if not ok:
            continue
        g = estimate_gaze(frame)
        if g is not None:
            yaws.append(g[0])
            pitches.append(g[1])
        cv2.putText(frame, "CALIBRANDO... olhe pro centro da tela", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow("gaze_screen", frame)
        cv2.waitKey(1)
    if not yaws:
        return None
    return statistics.median(yaws), statistics.median(pitches)


# ── Decision logic ─────────────────────────────────────────────────────────────

def classify(gaze, calib, th_yaw, th_pitch):
    """Return 'ON', 'OFF', or 'NO_FACE'."""
    if gaze is None or calib is None:
        return "NO_FACE"
    yaw, pitch = gaze
    yaw0, pitch0 = calib
    on = abs(yaw - yaw0) <= th_yaw and abs(pitch - pitch0) <= th_pitch
    return "ON" if on else "OFF"


class Debouncer:
    """Only flip the displayed label after `n` consecutive frames with the new value.
    NO_FACE does not count toward the transition — it freezes the last stable label."""

    def __init__(self, n=3):
        self.n = n
        self.stable = None
        self._cand = None
        self._count = 0

    def update(self, label):
        if label == "NO_FACE":
            return self.stable if self.stable is not None else "NO_FACE"
        if self.stable is None:
            self.stable = label
            self._cand, self._count = label, 0
            return self.stable
        if label == self.stable:
            self._cand, self._count = label, 0
            return self.stable
        if label == self._cand:
            self._count += 1
        else:
            self._cand, self._count = label, 1
        if self._count >= self.n:
            self.stable = label
            self._count = 0
        return self.stable


# ── Main loop ──────────────────────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Não consegui abrir a webcam (índice 0).")
    cap.set(cv2.CAP_PROP_FPS, CAPTURE_FPS)

    calib = load_calib()
    deb = Debouncer(DEBOUNCE_FRAMES)

    last = time.monotonic()
    fps = 0.0
    frame_idx = 0
    gaze = None              # last gaze result, reused on skipped frames
    bbox = None              # last face box, reused on skipped frames
    label = "NO_FACE"        # last displayed label, reused on skipped frames
    infer_ms = 0.0           # last measured inference cost

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.monotonic()
        dt = now - last
        last = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # Run the heavy detect+gaze pipeline on 1 of every N frames; the
        # display loop keeps running at the full capture rate in between.
        frame_idx += 1
        if frame_idx % PROCESS_EVERY_N == 0:
            t0 = time.monotonic()
            result = estimate_gaze_full(frame)
            infer_ms = (time.monotonic() - t0) * 1000.0
            if result is None:
                gaze, bbox = None, None
            else:
                gaze, bbox = (result[0], result[1]), result[2]
            label = deb.update(classify(gaze, calib, TH_YAW, TH_PITCH))

        if label == "ON":
            color, head = (0, 220, 0), "ON SCREEN"
        elif label == "OFF":
            color, head = (0, 0, 230), "OFF SCREEN"
        else:
            color, head = (160, 160, 160), "NO FACE"

        if bbox is not None and gaze is not None:
            draw_gaze_arrow(frame, bbox, gaze[0], gaze[1], color)

        g_txt = "yaw/pitch: --" if gaze is None else f"yaw:{gaze[0]:+6.1f}  pitch:{gaze[1]:+6.1f}"
        cal_txt = "CALIBRADO" if calib else "aperte C p/ calibrar"
        draw_overlay(frame, [head, g_txt, cal_txt,
                             f"FPS: {fps:4.1f}  infer: {infer_ms:4.0f}ms (1/{PROCESS_EVERY_N})"], color)

        cv2.imshow("gaze_screen", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            new = calibrate(cap)
            if new is not None:
                calib = new
                save_calib(*calib)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()