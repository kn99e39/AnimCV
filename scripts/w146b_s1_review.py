"""W146B Phase 6: frozen S1 review of WHAM vs S0 over the mandatory Action windows.

Inputs are frozen and read-only: the W146A authentic-S1 WHAM human state (SMPL root pelvis in the W98 canonical
camera frame, W98 thorax from WHAM joints) and the frozen historical S0 S1 joint predictions.  S1 has no
independent anatomical reference, so this is a qualitative review: per-frame camera-frame facing azimuth of pelvis
and thorax, frame-to-frame steps, and WHAM-S0 disagreement.  The S0 pelvis is the W93 joint-defined hips frame
(cross-definition with the WHAM SMPL root); the thorax uses one definition (torso_frames(j17)[0]) for both.
Source frame = Action frame + 78.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion.torso_frame import geodesic_degrees, torso_frames  # noqa: E402

WINDOWS = ((11, 22), (21, 27), (135, 146), (168, 180), (176, 177), (196, 203), (206, 217), (229, 240))
OFFSET = 78


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def azimuth(R):
    """Camera-frame facing azimuth (deg) of the body forward axis (column 1) in the canonical x/depth plane; 0 = facing the camera."""
    if R is None or not np.isfinite(R).all():
        return np.nan
    f = R[:, 1]
    return float(np.degrees(np.arctan2(f[0], -f[1])))


def steps(Rs):
    out = [np.nan]
    for a, b in zip(Rs[:-1], Rs[1:]):
        out.append(geodesic_degrees(a, b) if (a is not None and b is not None and np.isfinite(a).all() and np.isfinite(b).all()) else np.nan)
    return np.asarray(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wham-state", type=Path, required=True, help="W146A human-state-review/track-0.npz")
    parser.add_argument("--s0", type=Path, required=True, help="historical-S1/perception/m1s0/observations_predictions.npz")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    w = np.load(args.wham_state)
    s = np.load(args.s0)
    s_index = {int(f): k for k, f in enumerate(s["frame_index"])}
    actions = np.asarray(w["action_frame"], int)
    if not np.array_equal(np.asarray(w["source_frame"], int), actions + OFFSET):
        raise SystemExit("STOP: WHAM S1 state does not follow source = action + 78")
    per = []
    for k, a in enumerate(actions):
        src = int(a + OFFSET)
        j = s_index.get(src)
        S0p = S0t = None
        if j is not None:
            js = np.asarray(s["predictions"][j], float)
            S0t, S0p = torso_frames(js)
            if not bool(s["input_valid"][j][[1, 4, 11, 14]].all()):
                S0p = None
        Wp, Wt = w["pelvis"][k], (w["thorax"][k] if w["thorax_valid"][k] else None)
        per.append({"action": int(a), "source": src, "W_p": Wp, "W_t": Wt, "S_p": S0p, "S_t": S0t})
    series = {}
    for key in ("W_p", "W_t", "S_p", "S_t"):
        series[key + "_az"] = np.unwrap(np.radians([azimuth(r[key]) for r in per]))
        series[key + "_az"] = np.degrees(series[key + "_az"])
        series[key + "_step"] = steps([r[key] for r in per])
    dis_p = np.array([geodesic_degrees(r["W_p"], r["S_p"]) if r["S_p"] is not None else np.nan for r in per])
    dis_t = np.array([geodesic_degrees(r["W_t"], r["S_t"]) if (r["W_t"] is not None and r["S_t"] is not None) else np.nan for r in per])

    def stat(v):
        v = v[np.isfinite(v)]
        return {"n": int(v.size), **({"median": float(np.median(v)), "max": float(v.max())} if v.size else {})}

    report = {"schema": "animcv_w146b_s1_review_v1", "inputs": {"wham_state_sha256": sha(args.wham_state), "s0_sha256": sha(args.s0)},
              "regime": "authentic S1 RGB, no independent anatomical reference: qualitative only",
              "definitions": {"azimuth": azimuth.__doc__, "S0_pelvis": "W93 joint-defined hips frame (cross-definition)",
                              "thorax": "torso_frames(j17)[0] for both"},
              "windows": {}}
    for lo, hi in WINDOWS:
        idx = [k for k, r in enumerate(per) if lo <= r["action"] <= hi]
        if not idx:
            report["windows"][f"{lo}-{hi}"] = {"frames": 0, "status": "NOT AVAILABLE"}
            continue
        win = {"frames": len(idx), "source_frames": [per[idx[0]]["source"], per[idx[-1]]["source"]]}
        for key, label in (("W_p", "WHAM_pelvis"), ("W_t", "WHAM_thorax"), ("S_p", "S0_pelvis"), ("S_t", "S0_thorax")):
            az = series[key + "_az"][idx]
            st = series[key + "_step"][idx[1:]] if len(idx) > 1 else np.array([])
            fin = az[np.isfinite(az)]
            win[label] = {"azimuth_start_deg": float(az[0]) if np.isfinite(az[0]) else None,
                          "azimuth_end_deg": float(az[-1]) if np.isfinite(az[-1]) else None,
                          "azimuth_range_deg": float(fin.max() - fin.min()) if fin.size else None,
                          "max_step_deg": float(np.nanmax(st)) if np.isfinite(st).any() else None,
                          "per_frame_azimuth_deg": [None if not np.isfinite(x) else round(float(x), 2) for x in az],
                          "per_frame_step_deg": [None if not np.isfinite(x) else round(float(x), 3) for x in series[key + "_step"][idx]]}
        win["WHAM_S0_pelvis_disagreement_cross_definition"] = stat(dis_p[idx])
        win["WHAM_S0_thorax_disagreement"] = stat(dis_t[idx])
        report["windows"][f"{lo}-{hi}"] = win
    report["whole_interval"] = {"frames": len(per), "WHAM_S0_pelvis_disagreement_cross_definition": stat(dis_p),
                                "WHAM_S0_thorax_disagreement": stat(dis_t),
                                **{k: stat(series[k]) for k in ("W_p_step", "W_t_step", "S_p_step", "S_t_step")}}
    (args.out / "s1_review.json").write_text(json.dumps(report, indent=1) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = actions
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for ax, (wk, sk, title) in zip(axes[:2], (("W_p", "S_p", "pelvis"), ("W_t", "S_t", "thorax"))):
        ax.plot(x, series[wk + "_az"], label=f"WHAM {title}", color="#1f77b4")
        ax.plot(x, series[sk + "_az"], label=f"S0 {title}" + (" (W93 hips frame)" if title == "pelvis" else ""), color="#d62728", alpha=0.8)
        ax.set_ylabel(f"{title} azimuth (deg)\n0 = facing camera")
        ax.legend(loc="upper right")
    axes[2].plot(x, series["W_p_step"], label="WHAM pelvis step", color="#1f77b4")
    axes[2].plot(x, series["S_p_step"], label="S0 pelvis step", color="#d62728", alpha=0.8)
    axes[2].plot(x, series["W_t_step"], label="WHAM thorax step", color="#2ca02c", alpha=0.8)
    axes[2].set_ylabel("frame-to-frame step (deg)")
    axes[2].set_xlabel("Action frame (source = Action + 78)")
    axes[2].legend(loc="upper right")
    for ax in axes:
        for lo, hi in WINDOWS:
            ax.axvspan(lo - 0.5, hi + 0.5, color="#999999", alpha=0.15)
        ax.grid(alpha=0.3)
    fig.suptitle("W146B S1 review: frozen WHAM (W146A) vs frozen S0, mandatory windows shaded; no anatomical reference")
    fig.tight_layout()
    fig.savefig(args.out / "s1_review.png", dpi=110)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)} for k, v in report["windows"].items()}))


if __name__ == "__main__":
    main()
