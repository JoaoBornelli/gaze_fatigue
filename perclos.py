"""PERCLOS (P80) drowsiness metric from MediaPipe eyelid landmarks."""
import numpy as np
from collections import deque

R_LID, R_CORNER = (159, 145), (33, 133)
L_LID, L_CORNER = (386, 374), (263, 362)


def eye_aspect_ratio(lms, w, h):
    """EAR média dos dois olhos = abertura vertical / largura horizontal."""
    def _ear(lid, corner):
        (uy, ly), (c0, c1) = lid, corner
        up = np.array([lms[uy].x * w, lms[uy].y * h])
        lo = np.array([lms[ly].x * w, lms[ly].y * h])
        a = np.array([lms[c0].x * w, lms[c0].y * h])
        b = np.array([lms[c1].x * w, lms[c1].y * h])
        width = np.linalg.norm(a - b)
        return np.linalg.norm(up - lo) / width if width > 1e-6 else None
    er = _ear(R_LID, R_CORNER); el = _ear(L_LID, L_CORNER)
    vals = [v for v in (er, el) if v is not None]
    return float(np.mean(vals)) if vals else None


class PerclosTracker:
    """Auto-calibra EAR aberto/fechado e mede PERCLOS-P80 numa janela móvel."""
    def __init__(self, window_sec=60.0, calib_sec=30.0,
                 closed_level=0.2, alert_thresh=0.15, min_cover_sec=20.0):
        self.window_sec = window_sec
        self.calib_sec = calib_sec
        self.closed_level = closed_level      # abertura < isto => "fechado" (P80 = 0.2)
        self.alert_thresh = alert_thresh
        self.min_cover_sec = min_cover_sec
        self.recent = deque()                 # (ts_ms, ear) p/ calibração (calib_sec)
        self.win = deque()                    # (ts_ms, is_closed) p/ PERCLOS (window_sec)

    def feed(self, ear, ts_ms):
        if ear is None:
            return
        self.recent.append((ts_ms, ear))
        while self.recent and ts_ms - self.recent[0][0] > self.calib_sec * 1000:
            self.recent.popleft()
        ears = np.array([e for _, e in self.recent])
        if len(ears) < 10:
            return
        open_ref = np.percentile(ears, 90)
        closed_ref = np.percentile(ears, 10)
        rng = open_ref - closed_ref
        opening = (ear - closed_ref) / rng if rng > 1e-6 else 1.0
        is_closed = opening < self.closed_level
        self.win.append((ts_ms, is_closed))
        while self.win and ts_ms - self.win[0][0] > self.window_sec * 1000:
            self.win.popleft()

    def get_status(self):
        """(perclos_0a1_ou_None, reason)."""
        if not self.win:
            return None, "no-data"
        span = (self.win[-1][0] - self.win[0][0]) / 1000.0
        if span < self.min_cover_sec:
            return None, f"calib {span:.0f}s<{self.min_cover_sec:.0f}"
        return float(np.mean([c for _, c in self.win])), "OK"

    def perclos(self):
        return self.get_status()[0]
