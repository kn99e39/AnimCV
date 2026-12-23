"""W159 server instruments (vislab70, WHAM env python 3.9).  The licensed SMPL model and 3DPW stay on the server; the
derived states are copied to the local machine for Blender (private, gitignored ``result/w159``).

  plan     declared clip selection -> plan.json + wham_plan.json (W146B plan format, unchanged runner)
  states   per clip: A (HMR 2.0b native), B (A + W158-B by swing_on_native), D (A + W158 A1 by swing_on_native),
           C (WHAM native 30 fps, fresh frozen-condition inference), C6 (C at the HMR rows), G (3DPW reference,
           diagnostic only); 6 fps keyed states + declared slerp-interpolated 30 fps display states; state-level
           diagnostics.  CPU only.
WHAM inference runs through the unchanged ``w152_data.py wham`` (W146A/W152 frozen condition) via run_gpu.sh.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

from hmr_native import state as S  # noqa: E402
from hmr_native.backends.wham import WhamBackend, smpl_rest_joints  # noqa: E402
from hmr_native.skeleton import SMPL24  # noqa: E402

import w159_core as K  # noqa: E402

W = Path("/ssd/nd/animcv-w159")
W158 = Path("/ssd/nd/animcv-w158")
RAW = Path("/ssd/nd/animcv-data/datasets/3dpw")
HALF = 150            # clip = centre +- 150 native frames (10 s)
MARGIN = 30           # WHAM input margin on each side (tracker warm-up); states use the clip interval only
MAX_GAP = 15          # slerp across key gaps <= 0.5 s; longer gaps are held and flagged
A1_SIGMA = 0.1        # W158 selected A1 sigma (a1_select.json)
FPS = 30.0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tracks():
    tr = pickle.load(open(W158 / "data/real_tracks.pkl", "rb"))
    tr = tr[0] if isinstance(tr, tuple) else tr
    return tr, [i for i, d in enumerate(tr) if d["pop"] == "P_H" and d["role"] == "TEST"]


def seq_len(seq):
    raw = pickle.load(open(RAW / "sequenceFiles/test" / f"{seq}.pkl", "rb"), encoding="latin1")
    return int(len(raw["poses"][0]))


# ------------------------------------------------------------------------------------------------------- plan ---
def cmd_plan(a):
    import w158_core as C
    tr, ids = tracks()
    rev = json.loads((W158 / "review/index.json").read_text())
    by_track = {tr[i]["track"]: i for i in ids}
    clips, taken = [], {}

    def add(kind, ti, lo, hi, cases):
        d = tr[ti]
        clips.append({"clip_id": f"k{len(clips):02d}_{d['seq']}_{d['track'].split('__')[-1]}", "kind": kind, "track": d["track"],
                      "sequence": d["seq"], "actor": int(d["track"][-1]), "interval": [int(lo), int(hi)], "w158_review_cases": cases})
        taken.setdefault(d["seq"], []).append((lo, hi))

    # 1) the longest review-case track as a whole (long continuous playback); its cases are covered by it
    case_tracks = sorted({c["track"] for c in rev["cases"]}, key=lambda t: (-(tr[by_track[t]]["frames"][-1] - tr[by_track[t]]["frames"][0]), t))
    long_t = case_tracks[0]
    dl = tr[by_track[long_t]]
    add("long_continuous", by_track[long_t], dl["frames"][0], dl["frames"][-1], [c["n"] for c in rev["cases"] if c["track"] == long_t])
    # 2) every other W158 review case: centre +- HALF on its track, merged when windows of the same track overlap
    win = {}
    for c in rev["cases"]:
        if c["track"] == long_t:
            continue
        d = tr[by_track[c["track"]]]
        f = int(d["frames"][c["centre_row"]])
        lo, hi = max(int(d["frames"][0]), f - HALF), min(int(d["frames"][-1]), f + HALF)
        win.setdefault(c["track"], []).append([lo, hi, [c["n"]], c["kind"]])
    for t in sorted(win, key=lambda t: min(x[2][0] for x in win[t])):
        ws = sorted(win[t])
        merged = [ws[0]]
        for w in ws[1:]:
            if w[0] <= merged[-1][1]:
                merged[-1] = [merged[-1][0], max(merged[-1][1], w[1]), merged[-1][2] + w[2], merged[-1][3]]
            else:
                merged.append(w)
        for lo, hi, cases, kind in merged:
            add(f"w158_{kind}", by_track[t], lo, hi, cases)

    def overlaps(seq, lo, hi):
        return any(lo <= h and l <= hi for l, h in taken.get(seq, []))

    def windows():
        for i in ids:
            d = tr[i]
            for r, f in enumerate(d["frames"]):
                lo, hi = max(int(d["frames"][0]), int(f) - HALF), min(int(d["frames"][-1]), int(f) + HALF)
                m = (d["frames"] >= lo) & (d["frames"] <= hi)
                if m.sum() >= 40 and not overlaps(d["seq"], lo, hi):
                    yield i, lo, hi, m
    # 3) whole-body direction change: largest unwrapped GT body-yaw range in a window
    best = None
    for i, lo, hi, m in windows():
        G = tr[i]["G"][m]
        hip = G[:, 4] - G[:, 1]                         # R hip - L hip (camera x-z plane)
        yaw = np.unwrap(np.arctan2(hip[:, 2], hip[:, 0]))
        rng = float(np.degrees(yaw.max() - yaw.min()))
        if best is None or rng > best[0]:
            best = (rng, i, lo, hi)
    add("turning", best[1], best[2], best[3], [])
    clips[-1]["selection_value"] = {"gt_yaw_range_deg": best[0]}
    # 4) already-good reconstruction: lowest A0 MPJPE among windows whose GT end-effector speed >= the median window
    cand = []
    for i, lo, hi, m in windows():
        d = tr[i]
        cand.append((float(1000 * C.mpjpe(d["X"][m], d["G"][m]).mean()), float(np.nanmean(C.gt_speed(d["G"][m], d["t"][m]))), i, lo, hi))
    med = float(np.median([c[1] for c in cand]))
    good = min((c for c in cand if c[1] >= med), key=lambda c: (c[0], c[2], c[3]))
    add("already_good", good[2], good[3], good[4], [])
    clips[-1]["selection_value"] = {"a0_mpjpe_mm": good[0], "gt_speed_m_s": good[1], "median_speed_m_s": med}
    plan = {"schema": "animcv_w159_plan_v1", "half_window_frames": HALF, "wham_margin_frames": MARGIN, "clips": clips}
    out = W / "plan"
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    wp = {"schema": "animcv_w146b_wham_plan_v1", "fps": 30.0, "clips": []}
    for c in clips:
        n = seq_len(c["sequence"])
        wp["clips"].append({"clip_id": c["clip_id"], "sequence": c["sequence"],
                            "input_frames": [max(0, c["interval"][0] - MARGIN), min(n - 1, c["interval"][1] + MARGIN)]})
    (out / "wham_plan.json").write_text(json.dumps(wp, indent=1) + "\n")
    print(json.dumps([(c["clip_id"], c["kind"], c["interval"], c["w158_review_cases"]) for c in clips], indent=0))
    print("wham frames", sum(c["input_frames"][1] - c["input_frames"][0] + 1 for c in wp["clips"]), "plan sha", sha(out / "wham_plan.json"))


# ----------------------------------------------------------------------------------------------------- states ---
def hmr_index():
    import w157_census as CEN
    z, pop = CEN.hmr_rows()
    samples, _ = CEN.bank()
    key = {}
    for i, r in enumerate(pop):
        if r["population"] == "3dpw_test":
            seq, ai = CEN.bank_actor(samples[r["bank_position"]])
            key[(f"3dpw__{seq}__a{ai}", int(r["frame_index"]))] = (i, r["box"])
    return z, key


def save_state(st, d):
    d.mkdir(parents=True, exist_ok=True)
    return S.save(st, d)


def build_like(st, root, local, frames=None, rest=None, extra_status=None, provenance=None):
    """New state with the same skeleton / coordinates as ``st`` and replaced rotations (joints re-derived by FK)."""
    frames = st.arrays["source_frame"] if frames is None else frames
    rest = st.arrays["rest_offsets"] if rest is None else rest
    P, _ = K.fk_rr(root, local, rest)
    fs = dict(st.meta["field_status"])
    fs.update(extra_status or {})
    return S.build(skeleton=SMPL24, source=st.meta["source"], subject=st.meta["subject"], fps=FPS, frames=frames, root=root,
                   local=local, joints=P, rest_offsets=rest, translation=np.zeros((len(frames), 3)), coordinates=st.meta["coordinates"],
                   field_status_=fs, provenance=provenance or st.meta["provenance"])


def interpolate(st, label):
    """Declared display interpolation: slerp of root + locals at 30 fps between keys (gap <= MAX_GAP), else hold."""
    fr = st.arrays["source_frame"]
    out = np.arange(fr[0], fr[-1] + 1)
    root, f1 = K.slerp_resample(fr, st.arrays["root_orientation"], out, MAX_GAP)
    loc, _ = K.slerp_resample(fr, st.arrays["local_rotation"], out, MAX_GAP)
    near = np.clip(np.searchsorted(fr, out, side="right") - 1, 0, len(fr) - 1)
    rest = st.arrays["rest_offsets"][near]
    st2 = build_like(st, root, loc, frames=out, rest=rest,
                     extra_status={"interpolation": S.field_status(True, "DERIVED", "DISPLAY ONLY",
                                                                   note=f"slerp between {label} keys; gap > {MAX_GAP} frames held")},
                     provenance=dict(st.meta["provenance"], interpolated_from=st.meta.get("arrays_sha256")))
    return st2, f1


def cmd_states(a):
    import joblib
    import w146b_core as core
    import w146b_evaluate as EV
    import w150_remote as R150
    import w157_census as CEN
    import w157_semantics as SEM
    import w158_core as C
    plan = json.loads((W / "plan/plan.json").read_text())
    wplan = {c["clip_id"]: c for c in json.loads((W / "plan/wham_plan.json").read_text())["clips"]}
    tr, ids = tracks()
    by_track = {tr[i]["track"]: i for i in ids}
    predB = pickle.load(open(W158 / "preds/B.pkl", "rb"))["outputs"]["normal"]
    z, key = hmr_index()
    smpl = R150.model()
    out_root = W / "states"
    out_root.mkdir(exist_ok=False)
    rep = {"schema": "animcv_w159_states_v1", "contract": "w159_swing_on_native_v1", "not_observable_kept_native": list(K.NOT_OBSERVABLE),
           "interpolation": {"method": "slerp of root + locals", "max_gap_frames": MAX_GAP, "use": "display only"},
           "B_predictions_sha256": sha(W158 / "preds/B.pkl"), "clips": {}}
    for c in plan["clips"]:
        cid, ti = c["clip_id"], by_track[c["track"]]
        d = tr[ti]
        lo, hi = c["interval"]
        m = (d["frames"] >= lo) & (d["frames"] <= hi)
        fr = d["frames"][m].astype(int)
        trk = CEN.load_track(d["track"])
        rows = [key[(d["track"], int(f))] for f in fr]
        hi_ = np.array([r[0] for r in rows])
        Rray = np.stack([SEM.rot_to_ray(np.linalg.solve(trk["K"], np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, 1.0]))) for _, b in rows])
        root = Rray @ z["global_orient"][hi_].astype(float)
        local = z["body_pose"][hi_].astype(float)
        from hmr_native.rotation import orthonormal_error, polar_so3
        root, local = polar_so3(root), polar_so3(local)      # float32 storage -> nearest SO(3) (reported)
        rest_j = smpl_rest_joints(smpl, z["betas"][hi_])
        rest = np.zeros_like(rest_j)
        rest[:, 1:] = rest_j[:, 1:] - rest_j[:, list(SMPL24.parents[1:])]
        P, _ = K.fk_rr(root, local, rest)
        coords = {"root": "3DPW camera, OpenCV axes (HMR 2.0b crop camera rotated onto the box-centre ray, W157 est_hmr)",
                  "joints": "same, root-relative", "translation": "not produced"}
        fs = {"source_frame": S.field_status(True, "IDENTITY", "3DPW TEST native frame of the W97 HMR 2.0b row"),
              "root_orientation": S.field_status(True, "INFERRED_BY_MODEL", note="HMR 2.0b global_orient, ray-rotated"),
              "local_rotation": S.field_status(True, "INFERRED_BY_MODEL", note="HMR 2.0b body_pose (SMPL parent-relative)"),
              "global_rotation": S.field_status(True, "DERIVED"), "joints": S.field_status(True, "DERIVED", "native SMPL FK"),
              "rest_offsets": S.field_status(True, "DERIVED", "SMPL neutral J_regressor on the HMR 2.0b betas"),
              "translation": S.unavailable("root translation is not part of the W158 / hmr_native animation contract")}
        prov = {"backend": "hmr2.0b W97 frozen predictions (no new inference)", "rows": "every 5th native frame (6 fps)"}
        stA = S.build(skeleton=SMPL24, source={"dataset": "3DPW TEST", "sequence": d["seq"], "clip": cid}, subject={"actor": c["actor"]},
                      fps=FPS, frames=fr, root=root, local=local, joints=P, rest_offsets=rest, translation=np.zeros((len(fr), 3)),
                      coordinates=coords, field_status_=fs, provenance=prov)
        X = d["X"][m]
        cr = {"rows": int(len(fr)), "frames": [int(fr[0]), int(fr[-1])], "key_gaps": {str(g): int(n) for g, n in zip(*np.unique(np.diff(fr), return_counts=True))},
              "a0_fk_vs_w158_X_max_m": float(np.abs(P[:, list(K.SMPL24_TO_17)] - X).max())}
        Y = {"B": np.asarray(predB[ti])[m], "D": C.gauss_smooth(d["X"], d["t"], A1_SIGMA)[m], "A_noop": X}
        states = {"A6": stA}
        for g, Yg in Y.items():
            r2, l2, srep = K.swing_on_native(root, local, rest, Yg)
            cr[f"{g}_swing"] = srep
            if g == "A_noop":
                cr["A_noop_max_abs_rotation_change"] = float(max(np.abs(r2 - root).max(), np.abs(l2 - local).max()))
                continue
            Pg, _ = K.fk_rr(r2, l2, rest)
            st = build_like(stA, r2, l2, extra_status={
                "local_rotation": S.field_status(True, "DERIVED", note=f"HMR 2.0b native + w159_swing_on_native_v1 toward W158 {g} positions")},
                provenance=dict(prov, correction=f"W158 {'B (selected step 1500)' if g == 'B' else 'A1 sigma 0.1 s'} positions",
                                contract="w159_swing_on_native_v1"))
            states[f"{g}6"] = st
            cr[f"{g}_target_bone_len_temporal_std_mm"] = float(1000 * np.mean([np.std(np.linalg.norm(Yg[:, K.J17[c_]] - Yg[:, K.J17[k_]], axis=-1))
                                                                               for k_, c_ in K.SWING.items()]))
            cr[f"{g}_rig_state_bone_len_temporal_std_mm"] = float(1000 * np.mean([np.std(np.linalg.norm(Pg[:, c_] - Pg[:, k_], axis=-1))
                                                                                 for k_, c_ in K.SWING.items()]))
        # reference (diagnostic only) and WHAM
        pkl = RAW / "sequenceFiles/test" / f"{d['seq']}.pkl"
        raw = pickle.load(open(pkl, "rb"), encoding="latin1")
        ref = core.Reference3DPW(pkl)
        vg = np.array([f < ref.frames(c["actor"]) and bool(ref.actors[c["actor"]]["valid"][f]) for f in range(lo, hi + 1)])
        gfr = np.arange(lo, hi + 1)[vg]
        states["G30"] = R150.reference_state(raw, ref, c["actor"], gfr)
        states["G6"] = states["G30"].subset(fr)
        wdir = W / "wham" / cid / cid
        if (wdir / "wham_output.pkl").exists():
            wout = joblib.load(wdir / "wham_output.pkl")
            trkr = joblib.load(wdir / "tracking_results.pth")
            first = wplan[cid]["input_frames"][0]
            kps = {int(t): dict(zip((np.asarray(v["frame_id"], int) + first).tolist(), np.asarray(v["keypoints"], float))) for t, v in trkr.items()}
            assoc = EV.associate(ref, {"scored_interval": [lo, hi], "rows": [{"actor": c["actor"]}]}, kps)[c["actor"]]
            counts = {}
            for f, t in assoc.items():
                if t is not None:
                    counts[t] = counts.get(t, 0) + 1
            if counts:
                tid = max(counts, key=lambda t: (counts[t], -t))
                wf = sorted(f for f, t in assoc.items() if t == tid)
                stC = WhamBackend.track_to_state(wout[tid], smpl, frames=wf, frame_offset=first, fps=FPS,
                                                 source={"dataset": "3DPW TEST", "sequence": d["seq"], "clip": cid},
                                                 subject={"upstream_track_id": int(tid), "evaluation_actor": c["actor"]},
                                                 provenance={"backend": "wham", "condition": "W146A frozen (w152_data.py wham)",
                                                             "pkl_sha256": sha(wdir / "wham_output.pkl")})
                states["C30"] = stC
                common = np.intersect1d(fr, stC.arrays["source_frame"])
                states["C6"] = stC.subset(common)
                cr["wham"] = {"track": int(tid), "associated_frames": int(len(wf)), "clip_frames": int(hi - lo + 1),
                              "other_tracks": {str(t): n for t, n in counts.items() if t != tid}, "C6_rows": int(len(common)),
                              "wham_frames_contiguous": bool(np.all(np.diff(wf) == 1))}
            else:
                cr["wham"] = {"status": "NO_ASSOCIATED_TRACK"}
        else:
            cr["wham"] = {"status": "NOT_RUN"}
        for g in ("A6", "B6", "D6", "C6"):
            if g in states:
                states[g.replace("6", "i")], flags = interpolate(states[g], g)
                cr[f"{g}_interp_flags"] = {str(k_): int(n) for k_, n in zip(*np.unique(flags, return_counts=True))}
        cr["state_sha256"] = {}
        for g, st in states.items():
            st.validate()
            cr["state_sha256"][g] = save_state(st, out_root / cid / g)
        cr["state_level_vs_reference"] = state_diag(states, Y, fr)
        rep["clips"][cid] = cr
        print(cid, json.dumps({k_: cr[k_] for k_ in ("rows", "a0_fk_vs_w158_X_max_m", "A_noop_max_abs_rotation_change")}),
              json.dumps(cr["state_level_vs_reference"]["mpjpe17_mm"]), flush=True)
    (W / "states.json").write_text(json.dumps(rep, indent=1, default=float) + "\n")


def state_diag(states, Y, fr):
    """Tertiary, GT-based: root-relative 17-joint MPJPE at the HMR rows, and the W158 position target vs the rig-ready
    rotation state (conversion loss)."""
    G = states["G6"]
    gfr = G.arrays["source_frame"]
    Pg = (G.arrays["joints"] - G.arrays["joints"][:, :1])[:, list(K.SMPL24_TO_17)]
    out = {"rows_with_reference": int(len(gfr)), "mpjpe17_mm": {}, "limb_dir_err_deg": {}}

    def at(st):
        f = st.arrays["source_frame"]
        idx = {int(x): i for i, x in enumerate(f)}
        sel = [idx.get(int(x)) for x in gfr]
        ok = np.array([s is not None for s in sel])
        J = st.arrays["joints"] - st.arrays["joints"][:, :1]
        return J[[s for s in sel if s is not None]], ok

    for g in ("A6", "B6", "D6", "C6"):
        if g not in states:
            continue
        J, ok = at(states[g])
        P17 = J[:, list(K.SMPL24_TO_17)]
        out["mpjpe17_mm"][g] = float(1000 * np.linalg.norm(P17 - Pg[ok], axis=-1).mean())
        out["limb_dir_err_deg"][g] = float(np.mean([K.direction_error(J, Pg[ok], k, c).mean() for k, c in K.SWING.items()]))
        out[f"{g}_rows"] = int(ok.sum())
    idx = {int(x): i for i, x in enumerate(fr)}
    sel = [idx[int(x)] for x in gfr if int(x) in idx]
    okp = np.array([int(x) in idx for x in gfr])
    for g in ("B", "D"):
        out["mpjpe17_mm"][f"{g}_positions_w158"] = float(1000 * np.linalg.norm(Y[g][sel] - Pg[okp], axis=-1).mean())
    return out


def cmd_crops(a):
    """Source-video panel: square crop around the actor from the 3DPW-shipped OpenPose detections (benchmark detector,
    conf >= 0.3; NOT the GT), centre / size median-filtered over +-15 frames, 480 px JPEG per native frame."""
    import cv2
    import w157_census as CEN
    plan = json.loads((W / "plan/plan.json").read_text())
    for c in plan["clips"]:
        out = W / "crops" / c["clip_id"]
        out.mkdir(parents=True, exist_ok=False)
        trk = CEN.load_track(c["track"])
        lo, hi = c["interval"]
        fr = np.arange(lo, hi + 1)
        det = trk["det"][fr]
        ok = det[..., 2] >= 0.3
        cen = np.full((len(fr), 2), np.nan)
        size = np.full(len(fr), np.nan)
        for i in range(len(fr)):
            if ok[i].sum() >= 4:
                p = det[i, ok[i], :2]
                cen[i] = (p.min(0) + p.max(0)) / 2
                size[i] = 1.5 * (p.max(0) - p.min(0)).max()
        good = np.isfinite(size)
        idx = np.arange(len(fr))
        for k in range(2):
            cen[:, k] = np.interp(idx, idx[good], cen[good, k])
        size = np.interp(idx, idx[good], size[good])
        med = lambda x: np.array([np.median(x[max(0, i - 15):i + 16]) for i in range(len(x))])
        cen = np.stack([med(cen[:, 0]), med(cen[:, 1])], 1)
        size = np.maximum(med(size), 200)
        for i, f in enumerate(fr):
            img = cv2.imread(str(RAW / "imageFiles" / c["sequence"] / f"image_{int(f):05d}.jpg"))
            h = size[i] / 2
            x0, y0 = int(round(cen[i, 0] - h)), int(round(cen[i, 1] - h))
            side = int(round(size[i]))
            canvas = np.zeros((side, side, 3), np.uint8)
            xs, ys = max(0, x0), max(0, y0)
            xe, ye = min(img.shape[1], x0 + side), min(img.shape[0], y0 + side)
            if xe > xs and ye > ys:
                canvas[ys - y0:ye - y0, xs - x0:xe - x0] = img[ys:ye, xs:xe]
            cv2.imwrite(str(out / f"f{int(f):05d}.jpg"), cv2.resize(canvas, (480, 480), interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(c["clip_id"], len(fr), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "states", "crops"))
    a = ap.parse_args()
    {"plan": cmd_plan, "states": cmd_states, "crops": cmd_crops}[a.cmd](a)


if __name__ == "__main__":
    main()
