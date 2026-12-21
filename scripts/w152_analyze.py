"""W152 analysis (CPU, numpy only): predictions of B / C / D (+ A = frozen WHAM identity, + reference-correction
headroom) -> aggregate metrics with sequence-level cluster-bootstrap uncertainty and the declared gates.

Private inputs (vislab70): paired arrays (``w152_data``), predictions (``w152_model eval``).  Output: one aggregate JSON
(no per-frame arrays, no images, no reference values).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import w152_geometry as GEO

SUP = np.array(GEO.SUPERVISED)
BONES = [(k, p) for k, p in enumerate(GEO.PARENTS) if p >= 0]
PAIRS_IJ = [(i, j) for i in range(GEO.J) for j in range(i + 1, GEO.J)]
N_BOOT = 2000


class Data:
    def __init__(self, root, roles):
        idx = json.loads((Path(root) / "index.json").read_text())
        self.meta = [p for p in idx["pairs"] if p["role"] in roles and p["samples"] > 0]
        self.names = [p["pair"] for p in self.meta]
        keys = ("wham_local", "wham_rest", "ref_local", "ref_rest", "ref_rr", "sample_valid", "crop_inside", "kp2d")
        self.arr = []
        for p in self.meta:
            z = np.load(Path(root) / f"{p['pair']}.npz")
            self.arr.append({k: z[k] for k in keys})


def boot(x, seq, rng, n=N_BOOT):
    """Sample-weighted mean of x with a 95% CI from resampling sequences (clusters) with replacement."""
    x, seq = np.asarray(x, float), np.asarray(seq)
    ok = np.isfinite(x)
    x, seq = x[ok], seq[ok]
    if len(x) == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "sequences": 0}
    u = sorted(set(seq.tolist()))
    sums = np.array([x[seq == s].sum() for s in u])
    cnts = np.array([(seq == s).sum() for s in u])
    pick = rng.integers(len(u), size=(n, len(u)))
    m = sums[pick].sum(1) / cnts[pick].sum(1)
    return {"mean": float(x.mean()), "lo": float(np.percentile(m, 2.5)), "hi": float(np.percentile(m, 97.5)), "n": int(len(x)),
            "sequences": len(u)}


def per_sample(D, pred, delta=None, oracle=False):
    """Metric rows for one prediction file (or the identity / oracle when ``pred`` carries no delta)."""
    pi, t = pred["pair"].astype(int), pred["t"].astype(int)
    R_in = pred["R_in"]
    n = len(pi)
    R_ref = np.stack([D.arr[i]["ref_local"][k] for i, k in zip(pi, t)])
    rest_ref = np.stack([D.arr[i]["ref_rest"][k] for i, k in zip(pi, t)])
    rest_own = np.stack([D.arr[i]["wham_rest"][k] for i, k in zip(pi, t)])
    rr_ref = np.stack([D.arr[i]["ref_rr"][k] for i, k in zip(pi, t)])
    if oracle:
        Dl = GEO.delta(R_in, R_ref)
    elif delta is None:
        Dl = np.tile(np.eye(3), (n, GEO.J, 1, 1))
    else:
        Dl = GEO.from6d(delta)
    Rc = GEO.apply_delta(R_in, Dl)
    e_in = GEO.rel_deg(R_in, R_ref)
    e_c = GEO.rel_deg(Rc, R_ref)
    P_own = GEO.fk_rr(Rc, rest_own)
    P_pose, P_ref_pose = GEO.fk_rr(Rc, rest_ref), GEO.fk_rr(R_ref, rest_ref)
    mpjpe = np.linalg.norm(P_own - rr_ref, axis=-1).mean(1) * 1000
    mpjpe_pose = np.linalg.norm(P_pose - P_ref_pose, axis=-1).mean(1) * 1000
    dirs = lambda P: np.stack([GEO_unit(P[:, k] - P[:, p]) for k, p in BONES], 1)  # noqa: E731
    bone = np.rad2deg(np.arccos(np.clip((dirs(P_pose) * dirs(P_ref_pose)).sum(-1), -1, 1))).mean(1)
    zi, zr = P_own[..., 2], rr_ref[..., 2]
    dz_r = np.stack([zr[:, i] - zr[:, j] for i, j in PAIRS_IJ], 1)
    dz_c = np.stack([zi[:, i] - zi[:, j] for i, j in PAIRS_IJ], 1)
    m = np.abs(dz_r) > 0.05
    depth = np.where(m.any(1), ((np.sign(dz_r) == np.sign(dz_c)) & m).sum(1) / np.maximum(m.sum(1), 1), np.nan)
    rows = {"pair": pi, "t": t, "rot_in": e_in[:, SUP].mean(1), "rot": e_c[:, SUP].mean(1), "rot_joint": e_c, "rot_joint_in": e_in,
            "mpjpe_mm": mpjpe, "mpjpe_pose_mm": mpjpe_pose, "bone_dir_deg": bone, "depth_order_acc": depth,
            "delta_deg": GEO.angle_deg(Dl)[:, SUP].mean(1), "Rc": Rc, "P_own": P_own, "fk_consistency_m": np.zeros(n)}
    # FK consistency of the corrected state: positions recomputed from the corrected tree equal the stored ones
    rows["fk_consistency_m"] = np.abs(GEO.fk_rr(Rc, rest_own) - P_own).max((1, 2))
    for r, js in GEO.REGIONS.items():
        rows[f"rot_{r}"] = e_c[:, list(js)].mean(1)
        rows[f"rot_in_{r}"] = e_in[:, list(js)].mean(1)
    return rows


def GEO_unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def temporal(D, rows):
    """Angular-velocity error (deg/frame, supervised joints) and root-relative jitter (mm/frame^2) on consecutive frames."""
    out = {"vel_err": [], "vel_err_in": [], "acc": [], "acc_in": [], "acc_ref": [], "seq": []}
    key = {(int(p), int(t)): n for n, (p, t) in enumerate(zip(rows["pair"], rows["t"]))}
    for (p, t), n in key.items():
        if (p, t + 1) not in key:
            continue
        m = key[(p, t + 1)]
        a = D.arr[p]
        v_ref = GEO.rel_deg(a["ref_local"][t], a["ref_local"][t + 1])[SUP]
        v_c = GEO.rel_deg(rows["Rc"][n], rows["Rc"][m])[SUP]
        v_in = GEO.rel_deg(a["wham_local"][t], a["wham_local"][t + 1])[SUP]
        out["vel_err"].append(np.abs(v_c - v_ref).mean())
        out["vel_err_in"].append(np.abs(v_in - v_ref).mean())
        out["seq"].append(D.meta[p]["sequence"])
        if (p, t - 1) in key:
            l = key[(p, t - 1)]
            acc = lambda P0, P1, P2: np.linalg.norm(P2 - 2 * P1 + P0, axis=-1).mean() * 1000  # noqa: E731
            out["acc"].append(acc(rows["P_own"][l], rows["P_own"][n], rows["P_own"][m]))
            Pin = [GEO.fk_rr(a["wham_local"][k], a["wham_rest"][k]) for k in (t - 1, t, t + 1)]
            out["acc_in"].append(acc(*Pin))
            out["acc_ref"].append(acc(a["ref_rr"][t - 1], a["ref_rr"][t], a["ref_rr"][t + 1]))
        else:
            for k in ("acc", "acc_in", "acc_ref"):
                out[k].append(np.nan)
    return {k: np.asarray(v) for k, v in out.items()}


def seqs(D, pairs):
    return np.array([D.meta[int(p)]["sequence"] for p in pairs])


def summarize(D, rows, rng, keys=("rot", "rot_in", "mpjpe_mm", "mpjpe_pose_mm", "bone_dir_deg", "depth_order_acc", "delta_deg")):
    s = seqs(D, rows["pair"])
    out = {k: boot(rows[k], s, rng) for k in keys}
    for r in GEO.REGIONS:
        out[f"rot_{r}"] = boot(rows[f"rot_{r}"], s, rng)
        out[f"rot_in_{r}"] = boot(rows[f"rot_in_{r}"], s, rng)
    out["rot_per_joint"] = {int(j): float(rows["rot_joint"][:, j].mean()) for j in SUP}
    out["rot_per_joint_in"] = {int(j): float(rows["rot_joint_in"][:, j].mean()) for j in SUP}
    out["rot_median"] = float(np.median(rows["rot_joint"][:, SUP]))
    out["rot_p90"] = float(np.percentile(rows["rot_joint"][:, SUP], 90))
    out["rot_p99"] = float(np.percentile(rows["rot_joint"][:, SUP], 99))
    out["fk_consistency_max_m"] = float(rows["fk_consistency_m"].max())
    near = rows["rot_joint_in"][:, SUP] < 10.0
    out["regression_rate_joint_lt10deg"] = float(((rows["rot_joint"][:, SUP] > rows["rot_joint_in"][:, SUP] + 5.0) & near).sum() / max(near.sum(), 1))
    return out


def paired(D, a, b, key, rng, mask=None):
    """Paired difference b - a over the samples present in both (joined on (pair, t))."""
    ka = {(int(p), int(t)): n for n, (p, t) in enumerate(zip(a["pair"], a["t"]))}
    idx = [(ka[(int(p), int(t))], n) for n, (p, t) in enumerate(zip(b["pair"], b["t"])) if (int(p), int(t)) in ka]
    ia, ib = np.array([i for i, _ in idx]), np.array([j for _, j in idx])
    d = b[key][ib] - a[key][ia]
    if mask is not None:
        d = np.where(mask[ia], d, np.nan)
    return boot(d, seqs(D, b["pair"][ib]), rng)


def load_pred(path):
    z = np.load(path, allow_pickle=True)
    return {k: z[k] for k in z.files}


def strata(D, rows, train_poses):
    """Evaluation-only strata of the authentic matched samples."""
    n = len(rows["pair"])
    cut = np.percentile(rows["rot_in"], 100 / 3)
    near = rows["rot_in"] <= cut
    amb = np.array([(D.arr[p]["crop_inside"][t] < 0.9) or (D.arr[p]["kp2d"][t][:, 2].mean() < 0.6) for p, t in zip(rows["pair"], rows["t"])])
    q = np.stack([D.arr[p]["ref_local"][t][SUP].reshape(-1) for p, t in zip(rows["pair"], rows["t"])])
    d = np.sqrt(np.maximum((q ** 2).sum(1)[:, None] + (train_poses ** 2).sum(1)[None] - 2 * q @ train_poses.T, 0)).min(1)
    unusual = d >= np.percentile(d, 80)
    return {"near_correct": near, "ambiguous": amb, "unusual": unusual, "all": np.ones(n, bool),
            "_rules": {"near_correct": f"frozen-WHAM mean supervised error <= lower-tercile cut ({cut:.2f} deg)",
                       "ambiguous": "crop inside image < 0.9 or mean ViTPose score < 0.6",
                       "unusual": "reference pose chordal distance to nearest TRAIN_ADAPT reference pose in the top 20%"}}


def sub(rows, m):
    return {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v) for k, v in rows.items()}


def cmd_run(a):
    rng = np.random.default_rng(152)
    data = Path(a.data)
    E = Data(data, {"EVAL_FRESH"})
    T = Data(data, {"TRAIN_ADAPT"})
    train_poses = np.concatenate([x["ref_local"][x["sample_valid"]][:, SUP].reshape(-1, len(SUP) * 9) for x in T.arr])
    P = {k: Path(a.pred) / k for k in ("B", "C", "D")}
    rep = {"schema": "animcv_w152_analysis_v1", "eval_pairs": E.names, "eval_sequences": sorted({m["sequence"] for m in E.meta}),
           "train_poses": int(len(train_poses))}
    base = load_pred(P["D"] / "EVAL_FRESH__matched.npz")
    A = per_sample(E, base)
    O = per_sample(E, base, oracle=True)
    M = {k: per_sample(E, load_pred(P[k] / "EVAL_FRESH__matched.npz"), load_pred(P[k] / "EVAL_FRESH__matched.npz")["delta6"]) for k in P}
    st = strata(E, A, train_poses)
    rep["strata_rules"] = st.pop("_rules")
    rep["authentic"] = {}
    for sname, m in st.items():
        if m.sum() < 2:
            rep["authentic"][sname] = {"n": int(m.sum())}
            continue
        r = {"A_frozen_wham": summarize(E, sub(A, m), rng), "headroom_reference_correction": summarize(E, sub(O, m), rng)}
        for k in P:
            r[k] = summarize(E, sub(M[k], m), rng)
            r[f"{k}_minus_A"] = {key: paired(E, sub(A, m), sub(M[k], m), key, rng) for key in ("rot", "mpjpe_mm", "mpjpe_pose_mm", "bone_dir_deg", "depth_order_acc")}
        for x, y in (("D", "B"), ("D", "C"), ("C", "B")):
            r[f"{x}_minus_{y}"] = {key: paired(E, sub(M[y], m), sub(M[x], m), key, rng) for key in ("rot", "mpjpe_mm", "mpjpe_pose_mm")}
        r["n"] = int(m.sum())
        rep["authentic"][sname] = r
    # temporal
    tmp = {"A": None}
    rep["temporal"] = {}
    for k in ("B", "C", "D"):
        tt = temporal(E, M[k])
        s = tt["seq"]
        rep["temporal"][k] = {"vel_err_deg_per_frame": boot(tt["vel_err"], s, rng), "vel_err_A": boot(tt["vel_err_in"], s, rng),
                              "vel_err_minus_A": boot(tt["vel_err"] - tt["vel_err_in"], s, rng),
                              "acc_mm_per_frame2": boot(tt["acc"], s, rng), "acc_A": boot(tt["acc_in"], s, rng), "acc_reference": boot(tt["acc_ref"], s, rng),
                              "acc_minus_A": boot(tt["acc"] - tt["acc_in"], s, rng)}
    del tmp
    # aux grounding readouts (matched)
    rep["grounding"] = {}
    for k in P:
        pr = load_pred(P[k] / "EVAL_FRESH__matched.npz")
        pos_in = np.stack([GEO.fk_rr(R, E.arr[p]["wham_rest"][t]) for R, p, t in zip(pr["R_in"], pr["pair"], pr["t"])])
        err = np.linalg.norm(pr["pos"] - pos_in, axis=-1) * 1000
        msk = np.abs(pos_in[..., 2]) > 0.05
        acc = ((pr["depth"] > 0) == (pos_in[..., 2] > 0))[msk].mean()
        mean_pred = np.linalg.norm(pos_in - pos_in.mean(0, keepdims=True), axis=-1) * 1000
        rep["grounding"][k] = {"input_position_err_mm_median": float(np.median(err[:, 1:])), "input_position_err_mm_mean": float(err[:, 1:].mean()),
                               "mean_pose_baseline_err_mm_median": float(np.median(mean_pred[:, 1:])),
                               "depth_sign_acc_abs_z_gt_5cm": float(acc),
                               "per_sequence_position_err_mm": boot(err[:, 1:].mean(1), seqs(E, pr["pair"]), rng)}
    # synthetic population + counterfactuals
    rep["synthetic"], rep["counterfactual"] = {}, {}
    for k in P:
        syn = load_pred(P[k] / "EVAL_FRESH__synthetic.npz")
        rs = per_sample(E, syn, syn["delta6"])
        pm = syn["perturbed"]
        e_in_p = np.where(pm, rs["rot_joint_in"], np.nan)
        e_c_p = np.where(pm, rs["rot_joint"], np.nan)
        un = (~pm) & GEO.SUP_MASK[None]
        s = seqs(E, syn["pair"])
        rep["synthetic"][k] = {"perturbed_err_in": boot(np.nanmean(e_in_p, 1), s, rng), "perturbed_err_corr": boot(np.nanmean(e_c_p, 1), s, rng),
                               "perturbed_reduction": boot(np.nanmean(e_in_p - e_c_p, 1), s, rng),
                               "unperturbed_err_corr": boot(np.where(un, rs["rot_joint"], 0.0).sum(1) / np.maximum(un.sum(1), 1), s, rng),
                               "unperturbed_err_in": boot(np.where(un, rs["rot_joint_in"], 0.0).sum(1) / np.maximum(un.sum(1), 1), s, rng),
                               "correct_samples_delta_deg": boot(np.where(pm.any(1), np.nan, rs["delta_deg"]), s, rng)}
        rep["synthetic"][k]["_rows"] = {"pair": syn["pair"], "t": syn["t"], "pert": np.nanmean(e_c_p, 1)}
        cf = {}
        for name in ("swap_geometry", "correct_hypothesis", "no_temporal", "swap_source_same_seq", "swap_source_other_seq", "blank_source",
                     "synthetic_swap_source"):
            f = P[k] / f"EVAL_FRESH__{name}.npz"
            if not f.exists():
                continue
            pr = load_pred(f)
            rc = per_sample(E, pr, pr["delta6"])
            s = seqs(E, pr["pair"])
            c = {"n": int(len(pr["pair"])), "rot": boot(rc["rot"], s, rng), "rot_in": boot(rc["rot_in"], s, rng),
                 "reduction_vs_input": boot(rc["rot_in"] - rc["rot"], s, rng), "delta_deg": boot(rc["delta_deg"], s, rng)}
            if name in ("no_temporal", "swap_source_same_seq", "swap_source_other_seq", "blank_source"):
                c["minus_matched"] = paired(E, M[k], rc, "rot", rng)
            if name == "synthetic_swap_source":
                pm2 = pr["perturbed"]
                ref = rep["synthetic"][k]["_rows"]
                cur = {"pair": pr["pair"], "t": pr["t"], "pert": np.nanmean(np.where(pm2, rc["rot_joint"], np.nan), 1)}
                c["perturbed_minus_matched_source"] = paired(E, ref, cur, "pert", rng)
            cf[name] = c
        rep["counterfactual"][k] = cf
    for k in P:
        rep["synthetic"][k].pop("_rows")
    # synthetic paired D - B / D - C on perturbed joints
    syn_rows = {}
    for k in P:
        syn = load_pred(P[k] / "EVAL_FRESH__synthetic.npz")
        rs = per_sample(E, syn, syn["delta6"])
        syn_rows[k] = {"pair": syn["pair"], "t": syn["t"], "pert": np.nanmean(np.where(syn["perturbed"], rs["rot_joint"], np.nan), 1)}
    rep["synthetic_paired"] = {f"{x}_minus_{y}": paired(E, syn_rows[y], syn_rows[x], "pert", rng) for x, y in (("D", "B"), ("D", "C"), ("C", "B"))}
    # HIST_DEV
    if a.hist:
        H = Data(Path(a.hist), {"HIST_DEV"})
        hb = load_pred(P["D"] / "HIST_DEV__matched.npz")
        HA = per_sample(H, hb)
        rep["hist_dev"] = {"sequences": sorted({m["sequence"] for m in H.meta}), "A_frozen_wham": summarize(H, HA, rng),
                           "headroom_reference_correction": summarize(H, per_sample(H, hb, oracle=True), rng)}
        for k in P:
            pr = load_pred(P[k] / "HIST_DEV__matched.npz")
            rk = per_sample(H, pr, pr["delta6"])
            rep["hist_dev"][k] = summarize(H, rk, rng)
            rep["hist_dev"][f"{k}_minus_A"] = {key: paired(H, HA, rk, key, rng) for key in ("rot", "mpjpe_mm")}
    rep["gates"] = gates(rep, json.loads(Path(a.integrity).read_text()))
    Path(a.out).write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps(rep["gates"], indent=1))


def gates(rep, integ):
    """Prospective gates (thresholds identical to w152_declaration.json)."""
    au = rep["authentic"]["all"]
    g = {}
    g["G1_representation_integrity"] = {"pass": bool(integ["all_pass"]), "checks": integ["checks"]}
    gr = rep["grounding"]["D"]
    g["G2_learned_grounding"] = {"pass": bool(gr["input_position_err_mm_median"] <= 30.0 and gr["depth_sign_acc_abs_z_gt_5cm"] >= 0.90),
                                 "position_mm_median": gr["input_position_err_mm_median"], "depth_sign_acc": gr["depth_sign_acc_abs_z_gt_5cm"]}
    db = rep["synthetic_paired"]["D_minus_B"]
    ss = rep["counterfactual"]["D"].get("synthetic_swap_source", {}).get("perturbed_minus_matched_source", {})
    g["G3_cross_modal_grounding"] = {"pass": bool(db["hi"] is not None and db["hi"] < -2.0 and ss.get("lo") is not None and ss["lo"] > 2.0),
                                     "synthetic_perturbed_D_minus_B": db, "synthetic_swap_source_minus_matched": ss}
    da = au["D_minus_A"]
    near = rep["authentic"]["near_correct"]["D_minus_A"]["rot"]
    tv = rep["temporal"]["D"]["vel_err_minus_A"]
    g["G4_reconstruction_benefit"] = {
        "pass": bool(da["rot"]["hi"] < 0 and da["rot"]["mean"] <= -1.0 and da["mpjpe_mm"]["hi"] < 0 and near["mean"] <= 1.0 and tv["mean"] <= 0.2),
        "rot_D_minus_A": da["rot"], "mpjpe_D_minus_A": da["mpjpe_mm"], "near_correct_rot_D_minus_A": near, "vel_err_D_minus_A": tv}
    g["G5_vlm_additional_value"] = {"pass": bool(au["D_minus_B"]["rot"]["hi"] < 0 and au["D_minus_C"]["rot"]["hi"] < 0),
                                    "rot_D_minus_B": au["D_minus_B"]["rot"], "rot_D_minus_C": au["D_minus_C"]["rot"]}
    cfd = rep["counterfactual"]["D"]
    sw = cfd.get("swap_source_same_seq", {}).get("minus_matched", {})
    bl = cfd.get("blank_source", {}).get("minus_matched", {})
    h3 = bool(sw.get("lo") is not None and sw["lo"] > 0 and bl.get("lo") is not None and bl["lo"] > 0 and da["rot"]["hi"] < 0)
    g["hypotheses"] = {"H1_geometry_grounding": g["G1_representation_integrity"]["pass"] and g["G2_learned_grounding"]["pass"],
                       "H2_cross_modal_correspondence": g["G3_cross_modal_grounding"]["pass"],
                       "H3_source_conditioned_adaptation": h3,
                       "H3_evidence": {"authentic_swap_source_minus_matched": sw, "authentic_blank_source_minus_matched": bl},
                       "H4_reconstruction_utility": g["G4_reconstruction_benefit"]["pass"] and g["G5_vlm_additional_value"]["pass"]}
    return g


def cmd_integrity(a):
    """G1 checks from Stage 0, D training and the data-build contract residuals (+ token contract on real samples)."""
    s0 = json.loads(Path(a.stage0).read_text())
    trD = json.loads(Path(a.train_d).read_text())
    tok, dep = s0["tokens"], s0["dependence"]
    pairs = [p for d in a.indexes.split(",") for p in json.loads(Path(d).read_text())["pairs"] if p["samples"] > 0]
    ref_fk = max(p["ref_fk_max_m"] for p in pairs)
    w_fk = max(p["wham_fk_vs_smpl_joints_max_m"] for p in pairs)
    # token contract on real WHAM windows (first sample-valid frame of every EVAL_FRESH pair)
    root = Path(a.indexes.split(",")[0]).parent
    worst = {"rotation_max_abs": 0.0, "fk_position_max_m": 0.0, "rest_max_m": 0.0}
    allpass = True
    for p in pairs:
        if p["role"] != "EVAL_FRESH":
            continue
        z = np.load(root / f"{p['pair']}.npz")
        valid = z["wham_present"] & z["assoc"]
        for t in np.where(z["sample_valid"])[0][::10]:
            idx, ok = GEO.window_index(int(t), valid)
            r = GEO.contract_check(z["wham_local"][idx], z["wham_rest"][t], ok)
            allpass &= r["pass"]
            for k in worst:
                worst[k] = max(worst[k], r[k])
    checks = {
        "geometry_placeholders_25": tok["geometry_tokens"] == 25 and tok["geometry_positions_contiguous"],
        "query_placeholders_25_after_geometry": tok["query_tokens"] == 25 and tok["query_positions_contiguous"] and tok["queries_after_geometry"],
        "image_grid_1x16x16_64_tokens": tok["image_grid_thw"] == [1, 16, 16] and tok["image_tokens"] == 64,
        "frozen_digest_unchanged_stage0": bool(s0["frozen_unchanged"]),
        "frozen_digest_unchanged_D_training": bool(trD.get("frozen_unchanged")),
        "no_frozen_param_requires_or_has_grad": s0["frozen_params_requiring_grad"] == 0 and s0["frozen_params_with_grad"] == 0,
        "gradient_reaches_encoder_projector_readout": all(v > 0 for v in s0["gradient_norms"].values()),
        "query_hidden_depends_on_geometry": dep["query_hidden_change_when_geometry_changes"] > 0,
        "query_hidden_depends_on_source": dep["query_hidden_change_when_source_blank"] > 0,
        "query_hidden_depends_on_joint_order": dep["query_hidden_change_when_joint_order_permuted"] > 0,
        "reference_fk_contract_le_1e-4_m": ref_fk <= 1e-4,
        "wham_fk_contract_le_1e-4_m": w_fk <= 1e-4,
        "token_contract_real_windows": bool(allpass)}
    rep = {"checks": checks, "all_pass": all(checks.values()), "reference_fk_max_m": ref_fk, "wham_fk_max_m": w_fk,
           "token_contract_worst": worst, "pairs": len(pairs)}
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("--data", required=True)
    p.add_argument("--hist", default=None)
    p.add_argument("--pred", required=True)
    p.add_argument("--integrity", required=True)
    p.add_argument("--out", required=True)
    p = sp.add_parser("integrity")
    p.add_argument("--stage0", required=True)
    p.add_argument("--train-d", required=True)
    p.add_argument("--indexes", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "integrity": cmd_integrity}[a.cmd](a)


if __name__ == "__main__":
    main()
