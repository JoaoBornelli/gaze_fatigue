"""
Analysis B: replay the geometric gaze model of main.py over a recorded G session
and test which term lets the head pose leak into the gaze estimate.

Usage (from the repo root):  python analysis/replay_pose.py sessions/<session>

Every variant refits the affine screen map on the calib block (median of the
collect-phase features per target), as the live app does, and scores the
collect + arrow frames of valid targets per block.
"""
import csv
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import main as m

IRIS_MM = 11.7   # human iris diameter, the same constant MediaPipe Iris uses

d = sys.argv[1]
meta = json.load(open(f"{d}/meta.json"))
W, H = meta["capture_w"], meta["capture_h"]
SW, SH = meta["screen_mm"]
UP = meta["cam_above_mm"]
iris_ref = float(np.mean(meta["iris_ref_px"]))
F_IRIS = iris_ref * meta["scale_dist_mm"] / IRIS_MM / W   # focal from the scale step, width units

tg = {int(r["target_id"]): r for r in csv.DictReader(open(f"{d}/targets.csv"))}
fr = list(csv.DictReader(open(f"{d}/frames.csv")))
lms = np.load(f"{d}/landmarks.npy")
mats = np.load(f"{d}/head_matrix.npy")
rec = lms.view([("x", "f4"), ("y", "f4"), ("z", "f4")]).reshape(len(lms), 478).view(np.recarray)

tid = np.array([int(r["target_id"]) for r in fr])
blk = np.array([tg[t]["block"] for t in tid])
phase = np.array([r["phase"] for r in fr])
valid = np.array([tg[t]["valid"] == "1" for t in tid])
targ = np.array([[float(tg[t]["x_mm"]), float(tg[t]["y_mm"])] for t in tid])
score = np.isin(phase, ("collect", "arrow")) & valid & (blk != "calib")
even = (tid % 2 == 0)
use = score | ((blk == "calib") & (phase == "collect"))

R = mats[:, :3, :3]
yaw = np.degrees(np.arctan2(R[:, 0, 2], R[:, 2, 2]))
pitch = np.degrees(np.arcsin(np.clip(R[:, 1, 2], -1, 1)))
diam = m.iris_diameters(lms, W, H).mean(axis=1)
Z = meta["scale_dist_mm"] * iris_ref / diam          # eye-to-camera distance per frame, mm

# The replay calls the real draw_eyeballs; drawing and printing are switched off.
m.draw_wire_sphere = lambda *a, **k: None
m.calibration_feedback = lambda *a, **k: None
m.CAL["offsets"] = meta["offsets"]
dummy = np.zeros((2, 2, 3), np.uint8)


def replay(depth_h, depth_v):
    """Gaze direction and ray origin (image px) per frame, for the frames in `use`."""
    m.TUNE.update(depth_h=depth_h, depth_v=depth_v)
    g = np.full((len(fr), 3), np.nan)
    o = np.full((len(fr), 2), np.nan)
    for i in np.flatnonzero(use):
        _, _, g[i], o[i] = m.draw_eyeballs(dummy, rec[i], m.head_axes(mats[i]), W, H)
    return g, o


def features(g, o, kind, focal):
    """
    pixel: the live feature, (origin + f·tan) / w.
    metric: ray ∩ screen plane in mm. The eye sits at depth Z (iris size) and
            at (o - principal point)·Z/f; the screen is the camera plane z = 0.
    los:    metric, with the gaze first rotated from the orthographic view axis
            to the camera ray through the eye (the image only shows the eye
            rotation relative to that ray).
    """
    if kind == "los":
        u = np.c_[(o[:, 0] - W / 2) / (focal * W), (o[:, 1] - H / 2) / (focal * W), np.ones(len(o))]
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        # Rotation taking +z to u, applied to -g (g points toward the camera, -z).
        k = np.cross([0.0, 0.0, 1.0], u)
        s = np.linalg.norm(k, axis=1, keepdims=True)
        c = u[:, 2:3]
        k = k / np.maximum(s, 1e-12)
        v = -g
        v = v * c + np.cross(k, v) * s + k * np.sum(k * v, axis=1, keepdims=True) * (1 - c)
        g = -v
    tan = g[:, :2] / -g[:, 2:3]
    if kind == "pixel":
        return (o + focal * W * tan) / W
    eye = (o - (W / 2, H / 2)) * Z[:, None] / (focal * W)
    return eye + Z[:, None] * tan


def evaluate(feat, with_motion=False):
    """
    Fit the affine map on calib (median per target), score per block in mm.
    with_motion: the even targets of the movement block also enter the fit.
    """
    fit = (blk == "calib") | (with_motion & (blk == "movimento") & even & valid)
    cal = [t for t in np.unique(tid[fit])]
    X = np.array([np.r_[np.nanmedian(feat[(tid == t) & use], axis=0), 1.0] for t in cal])
    Y = np.array([[float(tg[t]["x_norm"]), float(tg[t]["y_norm"])] for t in cal])
    M, *_ = np.linalg.lstsq(X, Y, rcond=None)
    n = np.c_[feat, np.ones(len(feat))] @ M
    pred = np.c_[(n[:, 0] - 0.5) * SW, UP + n[:, 1] * SH]
    err = pred - targ
    out = {}
    for b in ("parada", "movimento", "distancia"):
        k = score & (blk == b) & np.isfinite(err[:, 0])
        e = np.linalg.norm(err[k], axis=1)
        out[b] = (np.median(e), np.percentile(e, 90))
    k = score & np.isin(blk, ("movimento", "distancia")) & np.isfinite(err[:, 0])
    out["r_yaw"] = np.corrcoef(yaw[k], err[k, 0])[0, 1]
    out["r_pitch"] = np.corrcoef(pitch[k], err[k, 1])[0, 1]
    return out, err


def row(name, res):
    print(f"{name:34s}" + "".join(f"{res[b][0]:7.1f} ({res[b][1]:5.1f})" for b in ("parada", "movimento", "distancia"))
          + f"   {res['r_yaw']:+.2f}  {res['r_pitch']:+.2f}")


print(f"focal: live {m.FOCAL:.2f} w, from the scale step {F_IRIS:.2f} w;  distance p5..p95 "
      f"{np.percentile(Z[score], 5):.0f}..{np.percentile(Z[score], 95):.0f} mm")
print(f"{'variant':34s}{'parada':>15s}{'movimento':>15s}{'distancia':>15s}   r_yaw  r_pitch")

dh0, dv0 = meta["tune"]["depth_h"], meta["tune"]["depth_v"]
g, o = replay(dh0, dv0)
rec_feat = np.array([[float(r["feat_x"] or "nan"), float(r["feat_y"] or "nan")] for r in fr])
live = features(g, o, "pixel", m.FOCAL)
print(f"replay check: max |feature - recorded| = {np.nanmax(np.abs(live[use] - rec_feat[use])):.2e}")

row("V0 live feature", evaluate(live)[0])
row("V1 metric, live focal", evaluate(features(g, o, "metric", m.FOCAL))[0])
row("V2 metric, focal from iris", evaluate(features(g, o, "metric", F_IRIS))[0])
row("V3 metric + line of sight", evaluate(features(g, o, "los", F_IRIS))[0])

# V4/V5: eyeball-center depth, then also the sphere radius. The radius sets the
# gain of the eye-in-head rotation; a head-still calibration cannot see a wrong
# gain (the affine map absorbs it), but head rotation enters with gain 1, so a
# wrong eye gain leaks the head pose into the gaze. Tuned on the even targets of
# the movement block; the odd movement targets and the distance block are unseen.
def tune(radii, dhs, dvs, kind):
    best = None
    for r in radii:
        m.EYEBALL_RADIUS = r
        for dh in dhs:
            for dv in dvs:
                g, o = replay(dh, dv)
                _, err = evaluate(features(g, o, kind, F_IRIS))
                k = score & (blk == "movimento") & even & np.isfinite(err[:, 0])
                med = np.median(np.linalg.norm(err[k], axis=1))
                if best is None or med < best[0]:
                    best = (med, r, dh, dv)
    _, r, dh, dv = best
    m.EYEBALL_RADIUS = r
    g, o = replay(dh, dv)
    res, err = evaluate(features(g, o, kind, F_IRIS))
    row(f"{kind}: r={r} h={dh} v={dv}", res)
    k = score & (blk == "movimento") & ~even & np.isfinite(err[:, 0])
    e = np.linalg.norm(err[k], axis=1)
    print(f"   odd movement targets only (unseen by the tuning): {np.median(e):.1f} ({np.percentile(e, 90):.1f})")


print("V4 depth only (radius 0.8):")
tune((0.8,), (0.0, 0.2, 0.4, 0.7, 1.0, 1.5), (0.0, 0.21, 0.5, 1.0), "los")
print("V5 radius + depth:")
tune((0.4, 0.5, 0.6, 0.7, 0.8, 1.0), (0.0, 0.2, 0.4, 0.7, 1.0, 1.5), (0.0, 0.21, 0.5, 1.0), "los")


# V6: suspect "the map only sees a still head": the even movement targets also
# enter the affine fit; the odd movement targets and the distance block stay unseen.
m.EYEBALL_RADIUS = 0.8
g, o = replay(dh0, dv0)
for name, kind, f in (("V6 live feature, map with motion", "pixel", m.FOCAL),
                      ("V6 V3 feature, map with motion", "los", F_IRIS)):
    res, err = evaluate(features(g, o, kind, f), with_motion=True)
    row(name, res)
    k = score & (blk == "movimento") & ~even & np.isfinite(err[:, 0])
    e = np.linalg.norm(err[k], axis=1)
    print(f"   odd movement targets only (unseen by the fit): {np.median(e):.1f} ({np.percentile(e, 90):.1f})")

# V7: suspect "the far eye": with yaw, the eye away from the camera is
# foreshortened. One eye at a time (both loop entries point to the same eye),
# then per frame the eye that looks wider in the image.
off = meta["offsets"]
eyes = {}
for side in ("R", "L"):
    keep = {k: getattr(m, k) for k in ("RIGHT_IRIS", "RIGHT_EYE_OUTER", "RIGHT_EYE_INNER",
                                       "LEFT_IRIS", "LEFT_EYE_OUTER", "LEFT_EYE_INNER")}
    src = "RIGHT" if side == "R" else "LEFT"
    for part in ("IRIS", "EYE_OUTER", "EYE_INNER"):
        setattr(m, f"RIGHT_{part}", keep[f"{src}_{part}"])
        setattr(m, f"LEFT_{part}", keep[f"{src}_{part}"])
    m.CAL["offsets"] = [off[0], off[0]] if side == "R" else [off[1], off[1]]
    eyes[side] = replay(dh0, dv0)
    for k, v in keep.items():
        setattr(m, k, v)
m.CAL["offsets"] = off
px = lms[:, :, :2] * (W, H)
wide_r = np.linalg.norm(px[:, 33] - px[:, 133], axis=1) >= np.linalg.norm(px[:, 263] - px[:, 362], axis=1)
for name, kind, f in (("V7 wider eye, live feature", "pixel", m.FOCAL), ("V7 wider eye, V3 feature", "los", F_IRIS)):
    fr_ = features(*eyes["R"], kind, f)
    fl_ = features(*eyes["L"], kind, f)
    row(name, evaluate(np.where(wide_r[:, None], fr_, fl_))[0])
    row(name.replace("wider", "image-left") , evaluate(fr_)[0])
    row(name.replace("wider", "image-right"), evaluate(fl_)[0])

# V8: the palliative for reference - a linear correction of the error by the head
# pose (yaw, pitch, roll, translation), 5-fold by target over the three test
# blocks (frames of one target never in train and test).
Rm = mats[:, :3, :3]
roll = np.degrees(np.arctan2(-Rm[:, 1, 0], Rm[:, 0, 0]))
P = np.c_[yaw, pitch, roll, mats[:, :3, 3], np.ones(len(fr))]
ids = np.unique(tid[score]); rng = np.random.default_rng(0); rng.shuffle(ids)
fold = np.full(len(fr), -1); fold[np.isin(tid, ids)] = [dict(zip(ids, np.arange(len(ids)) % 5))[t] for t in tid[np.isin(tid, ids)]]
for name, kind, f in (("V8 live feature + pose correction", "pixel", m.FOCAL), ("V8 V3 feature + pose correction", "los", F_IRIS)):
    _, err = evaluate(features(g, o, kind, f))
    ok = score & np.isfinite(err[:, 0])
    cor = np.full_like(err, np.nan)
    for k in range(5):
        tr, te = ok & (fold != k), ok & (fold == k)
        B, *_ = np.linalg.lstsq(P[tr], err[tr], rcond=None)
        cor[te] = err[te] - P[te] @ B
    print(f"{name:34s}" + "".join(
        f"{np.median(np.linalg.norm(cor[ok & (blk == b)], axis=1)):7.1f} ({np.percentile(np.linalg.norm(cor[ok & (blk == b)], axis=1), 90):5.1f})"
        for b in ("parada", "movimento", "distancia")))
