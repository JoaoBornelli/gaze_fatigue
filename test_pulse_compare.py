
"""
Teste rápido: input de vídeo -> CHROM e POS -> curva de pulso derivada de cada.
Janela única com as duas curvas empilhadas (CHROM em cima, POS embaixo).
'q' sai.
"""
import time
import cv2
import numpy as np
import os
import csv
import datetime
import warnings
import pywt
import scipy.special as _sp
if not hasattr(_sp, "sph_harm"):        # kymatio 0.3 vs scipy nova
    _sp.sph_harm = _sp.sph_harm_y
from scipy.signal import butter, filtfilt, find_peaks
from kymatio.numpy import Scattering1D
import mediapipe as mp

warnings.filterwarnings("ignore")
_SCAT = {}   # cache de Scattering1D por tamanho de janela


def _scattering(seg, fs):
    """Energia por frequência (1ª ordem ST, pooling ~janela) -> (freqs_hz, energias)."""
    n = len(seg)
    if n not in _SCAT:
        S = Scattering1D(J=int(np.log2(n)), shape=n, Q=16)
        meta = S.meta()
        o1 = meta["order"] == 1
        _SCAT[n] = (S, o1, np.asarray(meta["xi"])[o1][:, 0] * fs)
    S, o1, fhz = _SCAT[n]
    Sx = S(seg.astype(np.float32))
    sel = Sx[o1]                         # eixo 0 = coeficientes
    en = sel if sel.ndim == 1 else sel.mean(axis=-1)
    return fhz, en
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from rppg import (extract_combined_roi, chrom_signal, pos_signal,
                  detrend_linear, bandpass_fft, HEART_BAND_HZ,
                  _parabolic_offset)

WIN_SEC = 20.0          # janela de sinal (paper exige >16s)
PLOT_W, PLOT_H = 900, 200

opts = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    output_facial_transformation_matrixes=False,
    num_faces=1,
    running_mode=vision.RunningMode.VIDEO,
)
detector = vision.FaceLandmarker.create_from_options(opts)
cap = cv2.VideoCapture(0)

r_buf, g_buf, b_buf, ts_buf = [], [], [], []
frame_idx = 0
last_calc = 0.0
res_c = res_p = (None, None, None, None)   # (rmssd, peaks, signal, ibi_valid)

# log CSV (wall-clock p/ alinhar com occurred_at do parquet do relógio)
_logdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(_logdir, exist_ok=True)
_logpath = os.path.join(_logdir, "pulse_compare_" +
                        datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".csv")
_logf = open(_logpath, "w", newline="")
_logw = csv.writer(_logf)
_logw.writerow(["wall_iso", "elapsed_s",
                "hr_chrom", "rmssd_chrom", "sdnn_chrom", "n_chrom",
                "hr_pos", "rmssd_pos", "sdnn_pos", "n_pos"])
_logf.flush()
_t0 = time.monotonic()
print(f"[log] {_logpath}")


def _hrv(ibi):
    """(hr_bpm, sdnn_ms) de uma série de IBI válidos, ou (None, None)."""
    if ibi is None or len(ibi) < 3:
        return None, None
    return 60000.0 / np.mean(ibi), float(np.std(ibi))


def wavelet_denoise(sig, wavelet="db4", level=5):
    """Denoising por wavelet discreta: threshold soft universal nos detalhes."""
    if len(sig) < 2 ** level:
        return sig
    coeffs = pywt.wavedec(sig, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-1])) / 0.6745
    thr = sigma * np.sqrt(2 * np.log(len(sig)))
    coeffs[1:] = [pywt.threshold(c, thr, mode="soft") for c in coeffs[1:]]
    out = pywt.waverec(coeffs, wavelet)
    return out[:len(sig)]


def filt(sig, fs):
    sig = detrend_linear(sig)
    sig = bandpass_fft(sig, fs, HEART_BAND_HZ[0], HEART_BAND_HZ[1])
    sig = wavelet_denoise(sig)
    s = np.std(sig)
    return (sig - np.mean(sig)) / s if s > 1e-8 else sig


def ampd(sig):
    """Automatic Multiscale-based Peak Detection (Scholkmann 2012)."""
    n = len(sig)
    L = n // 2
    if L < 2:
        return np.array([], dtype=int)
    lms = np.ones((L, n))
    for k in range(1, L + 1):
        for i in range(k, n - k):
            if sig[i] > sig[i - k] and sig[i] > sig[i + k]:
                lms[k - 1, i] = 0
    lam = int(np.argmin(lms.sum(axis=1)))
    sigma = lms[:lam + 1].std(axis=0)
    return np.where(sigma == 0)[0]


def reject_ibi(ibi):
    """Rejeição multi-critério estilo WaveHRV: faixa fisiológica + desvio da
    média global + janela local de 10 IBIs. Retorna máscara bool."""
    ibi = np.asarray(ibi, float)
    valid = (ibi >= 400) & (ibi <= 1300)
    if valid.sum() >= 2:
        m = np.mean(ibi[valid])
        valid &= np.abs(ibi - m) <= 0.4 * m
    for i in range(len(ibi)):
        if not valid[i]:
            continue
        lo, hi = max(0, i - 5), min(len(ibi), i + 5)
        loc = ibi[lo:hi][valid[lo:hi]]
        if len(loc) >= 2 and abs(ibi[i] - np.mean(loc)) > 0.2 * np.mean(loc):
            valid[i] = False
    return valid


def _kmeans2d(X, k=3, iters=30):
    """K-means 2D (freq_norm, energy_norm). Retorna centroides (em escala orig
    de X) e labels."""
    idx = np.linspace(0, len(X) - 1, k).astype(int)
    c = X[idx].copy()
    lab = np.zeros(len(X), int)
    for _ in range(iters):
        d = np.linalg.norm(X[:, None, :] - c[None, :, :], axis=2)
        lab = np.argmin(d, axis=1)
        for j in range(k):
            m = lab == j
            if m.any():
                c[j] = X[m].mean(axis=0)
    return c, lab


def kmeans_band(seg, fs):
    """Banda estreita via K-means(3) sobre (freq, energia) do scattering
    transform da janela, como WaveHRV Fig.4. Banda = [menor, maior centroide]."""
    f, en = _scattering(seg, fs)
    m = (f >= HEART_BAND_HZ[0]) & (f <= HEART_BAND_HZ[1])
    if m.sum() < 3:
        return HEART_BAND_HZ
    bf, be = f[m], en[m]
    X = np.stack([(bf - bf.min()) / (np.ptp(bf) + 1e-9),
                  be / (be.max() + 1e-9)], axis=1)
    c, _ = _kmeans2d(X, 3)
    cf = sorted(c[:, 0] * (np.ptp(bf) + 1e-9) + bf.min())
    return max(cf[0], 0.5), min(cf[-1], 5.0)


def butter_band(sig, fs, lo, hi):
    lo = max(lo, 0.4); hi = min(hi, fs / 2 - 0.1)
    if hi <= lo:
        return sig
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def wavehrv(candidate, ts, fs, w_sec=14.5, s_sec=2.0):
    """Pipeline WaveHRV (documentado): Butterworth 0.7-5 -> janelas com banda
    K-means -> overlap-add -> Algorithm 1 -> AMPD -> IBI 3-critérios.
    Retorna (rmssd_ms_ou_None, peaks, sinal_reconstruido)."""
    n = len(candidate)
    bb, ba = butter(7, [0.7 / (fs / 2), min(5.0, fs / 2 - 0.1) / (fs / 2)], btype="band")
    clean = filtfilt(bb, ba, candidate)
    w = int(w_sec * fs); s = max(1, int(s_sec * fs))
    if n < w:
        w = n
    R = np.zeros(n); cnt = np.zeros(n)
    for st in range(0, max(1, n - w + 1), s):
        seg = clean[st:st + w]
        lo, hi = kmeans_band(seg, fs)
        seg = butter_band(seg, fs, lo, hi)
        seg = seg - np.mean(seg)
        R[st:st + len(seg)] += seg; cnt[st:st + len(seg)] += 1
    R = R / np.maximum(cnt, 1)
    R = R / (np.std(R) + 1e-9)
    # frequência dominante de R -> distância mínima entre picos (~0.6 do período)
    spec = np.abs(np.fft.rfft(R)); fr = np.fft.rfftfreq(n, d=1.0 / fs)
    bm = (fr >= 0.7) & (fr <= 3.2)
    f0 = fr[bm][np.argmax(spec[bm])] if bm.any() else 1.0
    dist = max(1, int(0.6 / f0 * fs))
    pk, _ = find_peaks(R, distance=dist, prominence=0.3)
    edge = int(fs)
    pk = pk[(pk >= edge) & (pk < n - edge)]
    if len(pk) < 4:
        return None, pk, R, np.array([])
    # refino parabólico sub-frame do tempo de cada pico (tira jitter de 33ms)
    ts = np.asarray(ts, float)
    dt_ms = np.median(np.diff(ts))
    pk_ms = np.array([ts[p] + _parabolic_offset(R, p) * dt_ms for p in pk])
    ibi = np.diff(pk_ms)
    valid = reject_ibi(ibi)
    sq = [(ibi[i] - ibi[i - 1]) ** 2 for i in range(1, len(ibi))
          if valid[i] and valid[i - 1]]
    rm = float(np.sqrt(np.mean(sq))) if len(sq) >= 5 else None
    return rm, pk, R, ibi[valid]


def plot(sig, label, color, peaks=None, rmssd=None):
    panel = np.full((PLOT_H, PLOT_W, 3), 25, np.uint8)
    txt = label + (f"   RMSSD {rmssd:.0f}ms" if rmssd is not None else "")
    cv2.putText(panel, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
    if sig is not None and len(sig) > 2 and np.all(np.isfinite(sig)):
        s = sig - np.mean(sig)
        rng = np.max(np.abs(s)) + 1e-9
        ys = np.clip(PLOT_H / 2 - s / rng * (PLOT_H / 2 - 20), 0, PLOT_H - 1).astype(np.int32)
        xs = np.linspace(0, PLOT_W - 1, len(s)).astype(np.int32)
        cv2.polylines(panel, [np.stack([xs, ys], axis=1).astype(np.int32)],
                      False, color, 1, cv2.LINE_AA)
        if peaks is not None:
            for p in peaks:
                if 0 <= p < len(xs):
                    cv2.circle(panel, (int(xs[p]), int(ys[p])), 3, (255, 255, 255), -1)
    return panel


while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    now = time.monotonic()
    frame_idx += 1
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = detector.detect_for_video(
        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), frame_idx * 33)

    chrom = pos = None
    if res.face_landmarks:
        roi = extract_combined_roi(rgb, res.face_landmarks[0])
        if roi is not None:
            r_buf.append(roi[0]); g_buf.append(roi[1]); b_buf.append(roi[2])
            ts_buf.append(now * 1000)
            while len(ts_buf) > 1 and (ts_buf[-1] - ts_buf[0]) > WIN_SEC * 1000:
                r_buf.pop(0); g_buf.pop(0); b_buf.pop(0); ts_buf.pop(0)

    # recomputa só a cada ~1s e segura o último resultado (evita flicker)
    if len(ts_buf) > int(16 * 30) and now - last_calc >= 0.3:
        last_calc = now
        dt = np.mean(np.diff(ts_buf)) / 1000.0
        fs = 1.0 / dt if dt > 0 else 30.0
        r = np.array(r_buf); g = np.array(g_buf); b = np.array(b_buf)
        res_c = wavehrv(chrom_signal(r, g, b, fs), ts_buf, fs)
        res_p = wavehrv(pos_signal(r, g, b, fs), ts_buf, fs)
        hr_c, sd_c = _hrv(res_c[3]); hr_p, sd_p = _hrv(res_p[3])
        _logw.writerow([
            datetime.datetime.now().isoformat(timespec="milliseconds"),
            f"{now - _t0:.2f}",
            f"{hr_c:.1f}" if hr_c else "", f"{res_c[0]:.1f}" if res_c[0] else "",
            f"{sd_c:.1f}" if sd_c else "", len(res_c[3]) if res_c[3] is not None else 0,
            f"{hr_p:.1f}" if hr_p else "", f"{res_p[0]:.1f}" if res_p[0] else "",
            f"{sd_p:.1f}" if sd_p else "", len(res_p[3]) if res_p[3] is not None else 0,
        ])
        _logf.flush()

    cv2.imshow("video", frame)
    rm_c, pk_c, cv = res_c[0], res_c[1], res_c[2]
    rm_p, pk_p, pv = res_p[0], res_p[1], res_p[2]
    stack = np.vstack([plot(cv, "CHROM", (0, 200, 255), pk_c, rm_c),
                       plot(pv, "POS", (0, 255, 120), pk_p, rm_p)])
    cv2.imshow("pulse", stack)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
_logf.close()
