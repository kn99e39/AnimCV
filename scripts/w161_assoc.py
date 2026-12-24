"""W161 subject association (declaration "association_deployable") and WHAM comparators (CPU, wham-env).

    python w161_assoc.py run   --split validation|test   -> W/assoc/<split>/<seq>__a<k>.npz, <seq>__tracks.npz
    python w161_assoc.py gate                            -> W/gates/G0.2_association.json   (VAL only)

Per actor and frame:
  deployable  : each WHAM track with ViTPose keypoints at the frame scores the fraction of its keypoints with score
                >= 0.3 that fall inside the actor's SAM 2.1 subject mask; best track assigned if fraction >= 0.6
                (ties: more inside keypoints, then lower track id).  WHAM_stitched = WHAM output of that track.
  longest     : hmr_native.backends.base.select_subject('longest') - the track with most frames (ties: lowest id).
  oracle      : GT association (W146B rule: mean COCO-to-SMPL keypoint distance / GT box diagonal, >= 4 confident
                keypoints, one-to-one minimum cost, cost <= 0.2).  Evaluation only.
  subject box : square box of the assigned track (WHAM bbox, already 1.2 x keypoint extent), else the subject-mask
                box squared with the detector factor 1.05, else none.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
from w161_perceive import P, load_mask4, seqs_of, actors_of, square_box  # noqa: E402

A = C.W / "assoc"
KP_THR, FRAC_THR, ORACLE_THR = 0.3, 0.6, 0.2
COCO_TO_SMPL = {5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21, 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}


def clip_id(split, seq):
    return ("v_" if split == "validation" else "t_") + seq


def load_tracks(split, seq):
    import joblib
    cid = clip_id(split, seq)
    base = C.W / "wham" / cid / cid
    ex = json.loads((C.W / "wham" / cid / "execution.json").read_text())
    if ex["status"] != "PASS":
        return None, ex
    out, trk = joblib.load(base / "wham_output.pkl"), joblib.load(base / "tracking_results.pth")
    tracks = {}
    for tid in sorted(out):
        o, t = out[tid], trk[tid]
        tracks[int(tid)] = {"frames": np.asarray(o["frame_ids"], int), "pose": np.asarray(o["pose"], np.float32),
                            "trans": np.asarray(o["trans"], np.float32), "betas": np.asarray(o["betas"], np.float32),
                            "kf": np.asarray(t["frame_id"], int), "kp": np.asarray(t["keypoints"], np.float32),
                            "bbox": np.asarray(t["bbox"], np.float32)}
    return tracks, ex


def oracle_cost(ref_uv, ref_ok, kp):
    pts = [(c, s) for c, s in COCO_TO_SMPL.items() if kp[c, 2] >= KP_THR and ref_ok[s]]
    if len(pts) < 4:
        return math.inf
    box = ref_uv[list(COCO_TO_SMPL.values())]
    diag = float(np.linalg.norm(np.nanmax(box, 0) - np.nanmin(box, 0)))
    if not np.isfinite(diag) or diag < 1.0:
        return math.inf
    return float(np.mean([np.linalg.norm(kp[c, :2] - ref_uv[s]) for c, s in pts]) / diag)


def assign(cost, thr=ORACLE_THR):
    cost = np.asarray(cost, float)
    n_a, n_t = cost.shape
    best, best_total = {}, math.inf
    if n_t >= n_a:
        for perm in itertools.permutations(range(n_t), n_a):
            pairs = {i: t for i, t in enumerate(perm) if cost[i, t] <= thr}
            tot = sum(cost[i, t] for i, t in pairs.items()) + thr * (n_a - len(pairs))
            if tot < best_total - 1e-12:
                best, best_total = pairs, tot
    else:
        for perm in itertools.permutations(range(n_a), n_t):
            pairs = {i: t for t, i in enumerate(perm) if cost[i, t] <= thr}
            tot = sum(cost[i, t] for i, t in pairs.items()) + thr * (n_a - len(pairs))
            if tot < best_total - 1e-12:
                best, best_total = pairs, tot
    return best


def kp_at(tracks):
    """{frame: [(tid, kp(17,3), bbox(3))]}"""
    out = {}
    for tid, t in tracks.items():
        for i, f in enumerate(t["kf"]):
            out.setdefault(int(f), []).append((tid, t["kp"][i], t["bbox"][i]))
    return out


def cmd_run(a):
    out = A / a.split
    out.mkdir(parents=True, exist_ok=True)
    rep = []
    for seq in a.seqs or seqs_of(a.split):
        tracks, ex = load_tracks(a.split, seq)
        if tracks is None:
            rep.append({"seq": seq, "status": ex["status"]})
            continue
        np.savez_compressed(out / f"{seq}__tracks.npz", ids=np.array(sorted(tracks)),
                            **{f"t{tid}_{k}": v for tid, t in tracks.items() for k, v in t.items()})
        longest = sorted(tracks, key=lambda t: (-len(tracks[t]["frames"]), t))[0]
        kpf = kp_at(tracks)
        actors = actors_of(a.split, seq)
        G = {k: np.load(P / "gt" / a.split / f"{seq}__a{k}.npz") for k in actors}
        T = len(G[actors[0]]["valid"])
        # oracle (GT) association, jointly over live actors
        oracle = {k: np.full(T, -1, np.int32) for k in actors}
        for f in range(T):
            cands = kpf.get(f, [])
            live = [k for k in actors if G[k]["valid"][f]]
            if not cands or not live:
                continue
            cost = np.full((len(live), len(cands)), np.inf)
            for i, k in enumerate(live):
                uv = G[k]["joints_uv"][f].astype(float)
                ok = np.isfinite(uv).all(1) & (G[k]["joints_z"][f] > 0)
                for j, (_, kp, _) in enumerate(cands):
                    cost[i, j] = oracle_cost(uv, ok, kp)
            for i, j in assign(cost).items():
                oracle[live[i]][f] = cands[j][0]
        for k in actors:
            m4, z = load_mask4(P / "sam2" / a.split / f"{seq}__a{k}.npz")
            h, w = m4.shape[1:]
            assigned = np.full(T, -1, np.int32)
            score = np.full(T, np.nan, np.float32)
            sbox = np.full((T, 4), np.nan)
            ssrc = np.zeros(T, np.int8)
            for f in range(T):
                best = None
                for tid, kp, bb in kpf.get(f, []):
                    conf = kp[:, 2] >= KP_THR
                    if not conf.any():
                        continue
                    u = np.floor(kp[conf, 0] / 4).astype(int)
                    v = np.floor(kp[conf, 1] / 4).astype(int)
                    inb = (u >= 0) & (v >= 0) & (u < w) & (v < h)
                    ins = np.zeros(len(u), bool)
                    ins[inb] = m4[f, v[inb], u[inb]]
                    key = (ins.mean(), int(ins.sum()), -tid)
                    if best is None or key > best[0]:
                        best = (key, tid, bb)
                if best is not None:
                    score[f] = best[0][0]
                    if best[0][0] >= FRAC_THR:
                        assigned[f] = best[1]
                        cx, cy, s = best[2]
                        sbox[f] = [cx - s * 100, cy - s * 100, cx + s * 100, cy + s * 100]
                        ssrc[f] = 2
                if ssrc[f] == 0 and z["present"][f]:
                    sbox[f] = square_box(z["box"][f], 1.05)
                    ssrc[f] = 3
            # WHAM_stitched / WHAM_longest / WHAM_oracle per-frame SMPL parameters (camera frame)
            def gather(sel):
                pose, trans, betas = np.full((T, 72), np.nan, np.float32), np.full((T, 3), np.nan, np.float32), np.full((T, 10), np.nan, np.float32)
                for f in range(T):
                    tid = sel[f]
                    if tid < 0:
                        continue
                    t = tracks[int(tid)]
                    i = np.searchsorted(t["frames"], f)
                    if i < len(t["frames"]) and t["frames"][i] == f:
                        pose[f], trans[f], betas[f] = t["pose"][i], t["trans"][i], t["betas"][i]
                return pose, trans, betas
            lsel = np.where(np.isin(np.arange(T), tracks[longest]["frames"]), longest, -1).astype(np.int32)
            arrs = {}
            for name, sel in (("stitched", assigned), ("longest", lsel), ("oracle", oracle[k])):
                p_, t_, b_ = gather(sel)
                arrs[f"{name}_pose"], arrs[f"{name}_trans"], arrs[f"{name}_betas"] = p_, t_, b_
                arrs[f"{name}_track"] = sel
            np.savez_compressed(out / f"{seq}__a{k}.npz", assigned=assigned, score=score, oracle=oracle[k], longest=longest,
                                subject_box=sbox, subject_box_src=ssrc, valid=G[k]["valid"], **arrs)
            v = G[k]["valid"]
            both = v & (oracle[k] >= 0) & (assigned >= 0)
            r = {"seq": seq, "actor": k, "frames": T, "valid": int(v.sum()), "tracks": len(tracks), "longest": int(longest),
                 "oracle_frames": int((v & (oracle[k] >= 0)).sum()),
                 "assigned_valid": int((v & (assigned >= 0)).sum()),
                 "assigned_correct": int((both & (assigned == oracle[k])).sum()),
                 "assigned_and_oracle": int(both.sum()),
                 "longest_valid": int((v & (lsel >= 0)).sum()),
                 "longest_correct": int((v & (lsel >= 0) & (lsel == oracle[k])).sum()),
                 "box_src_counts": {int(c): int((ssrc == c).sum()) for c in (0, 2, 3)}}
            rep.append(r)
            print(json.dumps(r), flush=True)
    (A / f"report_{a.split}.json").write_text(json.dumps(rep, indent=1))


def cmd_gate(a):
    rep = json.loads((A / "report_validation.json").read_text())
    two = {r["seq"] for r in rep if r.get("actor") == 1}
    res = {}
    for name, rows in (("two_actor", [r for r in rep if r.get("seq") in two]), ("all_val", [r for r in rep if "actor" in r])):
        s = lambda k: sum(r[k] for r in rows)  # noqa: E731
        res[name] = {"sequences": sorted({r["seq"] for r in rows}), "actors": len(rows),
                     "identity_accuracy": s("assigned_correct") / max(s("assigned_and_oracle"), 1),
                     "coverage_deployable": s("assigned_valid") / max(s("valid"), 1),
                     "coverage_longest": s("longest_valid") / max(s("valid"), 1),
                     "identity_correct_coverage_deployable": s("assigned_correct") / max(s("valid"), 1),
                     "identity_correct_coverage_longest": s("longest_correct") / max(s("valid"), 1)}
    t = res["two_actor"]
    res["G0.2_pass"] = bool(t["identity_accuracy"] >= 0.95 and t["coverage_deployable"] >= t["coverage_longest"]
                            and t["identity_correct_coverage_deployable"] >= t["identity_correct_coverage_longest"])
    res["rule"] = ("identity accuracy (assigned == GT association on frames where both exist) >= 0.95 on VAL two-actor sequences, "
                   "and deployable GT-valid coverage >= longest-track coverage (raw and identity-correct)")
    (C.W / "gates").mkdir(parents=True, exist_ok=True)
    (C.W / "gates/G0.2_association.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--split", required=True, choices=("validation", "test"))
    p.add_argument("--seqs", nargs="*")
    sub.add_parser("gate")
    a = ap.parse_args()
    {"run": cmd_run, "gate": cmd_gate}[a.cmd](a)


if __name__ == "__main__":
    main()
