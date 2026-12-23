#!/usr/bin/env python3
"""W160 local driver (Windows; CPU for all solving / metrics; local Blender 5.1 only after the GPU idle check).

  select     GT-only case selection (G30 source relations; before any A0/A1 relation metric) -> result/w160/cases.json
  realize    Populations A + B: every clip x {G30, Ai, Bi, C30}: A1 (relation realization) and A1c (own-root control)
             from the unchanged W159 A0 channel values; per-frame + aggregate metrics -> result/w160/runs/, metrics.json
  variants   Population C: G30 source on synthetic BaseRig variants (V1 long arms, V2 short arms + long neck, V3 3-bone
             spine) + the identical-structure control S on real motion -> result/w160/variants.json
  evidence   aggregate + clip-cluster bootstrap + declared acceptance -> examples/experimental_body_frame/w160_result.json
  build / render / compose / check   Blender actions, renders (actual skinned mesh), review videos, rig/skin validation
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import action as AC  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.chain import CHAIN_SCOPES, ChainProfile, ChainSpec, chain_transfer  # noqa: E402
from hmr_native.rotation import quat_xyzw, xyzw_to_matrix  # noqa: E402

import w159_core as K9  # noqa: E402
import w159_local as L9  # noqa: E402
import w160_core as C  # noqa: E402

W159 = ROOT / "result/w159"
OUT = ROOT / "result/w160"
DECL = ROOT / "examples/experimental_body_frame/w160_declaration.json"
RESULT = ROOT / "examples/experimental_body_frame/w160_result.json"
PROFILE = CHAIN_SCOPES["full_chain"]
GROUPS = ("G30", "Ai", "Bi", "C30")
PATHS = ("Ai", "Bi", "C30")
LABEL = {"G30": "3DPW reference (oracle input)", "Ai": "HMR 2.0b", "Bi": "HMR 2.0b + W158-B", "C30": "WHAM native"}
LIMB_BONES = ("upperarm_l", "lowerarm_l", "upperarm_r", "lowerarm_r", "thigh_l", "calf_l", "thigh_r", "calf_r")
HAND_PAIRS = (("wrist_l", "head_c", "wrist_l"), ("wrist_r", "head_c", "wrist_r"), ("wrist_l", "face", "wrist_l"),
              ("wrist_r", "face", "wrist_r"), ("wrist_l", "shoulder_l", "wrist_l"), ("wrist_r", "shoulder_r", "wrist_r"),
              ("wrist_l", "shoulder_r", "wrist_l"), ("wrist_r", "shoulder_l", "wrist_r"), ("wrist_l", "wrist_r", "wrist_l"))
OWN_ROOT = {e: (spec["refs"][0],) for e, spec in C.EFFECTORS.items()}
DISC_DEG_S = 1000.0
EVENT_HALF = 45
VARIANTS = {"V1_long_arms": {"id": "V1_long_arms", "scale": {"upperarm_l": 1.25, "lowerarm_l": 1.25, "upperarm_r": 1.25, "lowerarm_r": 1.25}},
            "V2_short_arms_long_neck": {"id": "V2_short_arms_long_neck", "scale": {"upperarm_l": .8, "lowerarm_l": .8, "upperarm_r": .8,
                                        "lowerarm_r": .8, "neck_01": 2.0, "neck_02": 2.0, "clavicle_l": .75, "clavicle_r": .75}},
            "V3_spine3": {"id": "V3_spine3", "merge": [["spine_01", "spine_02"], ["spine_03", "spine_04"]]}}


def clips():
    return L9.clips()


def load(cid, g):
    d = W159 / "states" / cid / g
    return S.load(d) if (d / "state.json").exists() else None


def surface(cid, g, st):
    z = np.load(OUT / "landmarks" / cid / f"{g}.npz")
    assert np.array_equal(z["source_frame"], st.arrays["source_frame"])
    return {str(n): z["landmarks"][:, i] for i, n in enumerate(z["names"])}


_CACHE = {}


def rig_target():
    if "tgt" not in _CACHE:
        rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
        surf, prov = C.baserig_surface(rig, OUT / "rig/riginfo.json", OUT / "rig/riginfo.npz")
        _CACHE["tgt"] = C.Target(rig, surf)
        _CACHE["surf_prov"] = prov
        _CACHE["A"] = TR.rig_alignment()[1]
    return _CACHE["tgt"], _CACHE["A"]


def source(cid, g):
    st = load(cid, g)
    if st is None:
        return None, None
    _, A = rig_target()
    return st, C.source_from_state(st, A, surface(cid, g, st))


def a0_values(cid, g):
    v = np.load(W159 / "states" / cid / g / "rig_values.npz")
    return {("__object__" if k == "OBJobjectOBJ" else k): v[k] for k in v.files}


def basis_of(values):
    return {k: xyzw_to_matrix(np.asarray(v)) for k, v in values.items() if k != "__object__"}


def subset(src, idx):
    return C.Source(src.frames[idx], {k: v[idx] for k, v in src.points.items()}, {k: v[idx] for k, v in src.scale.items()},
                    src.frac[idx], src.provenance)


# ------------------------------------------------------------------------------------------------- select -------
def cmd_select(a):
    """GT-only: per clip and side, the frame of minimum GT normalised distance for hand-to-head (head_c | face) and
    hand-to-shoulder (own | other shoulder); an event when < ACTIVE_NORM; window +-45 frames within the clip."""
    out = {"schema": "animcv_w160_cases_v1", "rule": json.loads(DECL.read_text())["case_selection"]["rule"],
           "computed_from": "G30 source relations only (no A0 / A1 realization exists at this point)", "clips": {}}
    for c in clips():
        cid = c["clip_id"]
        st, src = source(cid, "G30")
        fr = src.frames
        ev = []
        for side in ("l", "r"):
            e = f"wrist_{side}"
            for typ, refs in (("hand_head", ("head_c", "face")), ("hand_shoulder", ("shoulder_l", "shoulder_r"))):
                d = np.stack([np.linalg.norm(src.points[e] - src.points[r], axis=-1) / src.scale[e] for r in refs], 1)
                dm = d.min(1)
                i = int(dm.argmin())
                rec = {"type": typ, "side": side, "frame": int(fr[i]), "min_norm_dist": float(dm[i]),
                       "ref": refs[int(d[i].argmin())], "active_frames": int((dm < C.ACTIVE_NORM).sum()), "event": bool(dm[i] < C.ACTIVE_NORM)}
                lo, hi = c["interval"]
                rec["window"] = [int(max(lo, fr[i] - EVENT_HALF)), int(min(hi, fr[i] + EVENT_HALF))]
                ev.append(rec)
        out["clips"][cid] = {"kind": c["kind"], "interval": c["interval"], "g30_rows": int(st.frames), "events": ev}
        print(cid, [(r["type"], r["side"], round(r["min_norm_dist"], 3), r["event"]) for r in ev], flush=True)
    (OUT / "cases.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------- metrics ------
def fk(rig, basis, T):
    return TR.armature_fk(rig, basis, T)


def ang_speed(P, frames):
    """Per-frame angular speed (deg/s) of an armature rotation sequence with real frame gaps (30 fps)."""
    R = np.swapaxes(P[:-1], -1, -2) @ P[1:]
    a = np.degrees(np.arccos(np.clip((np.einsum("tii->t", R) - 1) / 2, -1, 1)))
    return a / (np.diff(frames) / 30.0)


def path_len(x):
    return float(np.linalg.norm(np.diff(x, axis=0), axis=-1).sum())


def run_metrics(src, tgt, basis, frames, base_basis=None, rep=None):
    rig = tgt.rig
    T = len(frames)
    P, H, Tl = fk(rig, basis, T)
    L = tgt.landmarks(P, H, src.frac)
    rel = C.relation_metrics(src, L, tgt, C.EVAL_PAIRS + C.SURFACE_PAIRS)
    m = {"relations": {}, "arrays": {}}
    for k, v in rel.items():
        act = v["active"]
        m["relations"][k] = {"offset_dev_mean": float(v["offset_dev"].mean()), "dist_dev_mean": float(v["dist_dev"].mean()),
                             "active_frames": int(act.sum()),
                             "active_offset_dev_mean": float(v["offset_dev"][act].mean()) if act.any() else None,
                             "active_dist_dev_mean": float(v["dist_dev"][act].mean()) if act.any() else None}
        m["arrays"][k] = np.stack([v["offset_dev"], v["dist_dev"], v["src_norm_dist"], v["tgt_norm_dist"]], 1)
    hp = [f"{a}|{b}" for a, b, _ in HAND_PAIRS if f"{a}|{b}" in rel]
    vals = np.concatenate([rel[k]["offset_dev"][rel[k]["active"]] for k in hp])
    m["hand_active_offset_dev"] = {"mean": float(vals.mean()) if len(vals) else None, "n": int(len(vals))}
    m["hand_all_offset_dev_mean"] = float(np.mean([rel[k]["offset_dev"].mean() for k in hp]))
    # preservation
    sp = {b: ang_speed(P[b], frames) for b in LIMB_BONES}
    m["limb_speed_p95_deg_s"] = float(np.percentile(np.concatenate(list(sp.values())), 95)) if T > 1 else None
    m["limb_steps_gt_1000"] = int(sum((v > DISC_DEG_S).sum() for v in sp.values()))
    pr = {}
    for e in C.EFFECTORS:
        ps = path_len(src.points[e] / src.scale[e][:, None])
        pt = path_len(L[e] / tgt.limb_len(e))
        pr[e] = pt / ps if ps > 0 else None
    m["effector_path_ratio_vs_source"] = pr
    hinge = {}
    for e, spec in C.EFFECTORS.items():
        a_, b_, c_ = spec["chain"]
        ang_t = C.angle_deg(H[a_] - H[b_], H[c_] - H[b_])
        mid = ("elbow_" if e.startswith("wrist") else "knee_") + e[-1]
        root = ("shoulder_" if e.startswith("wrist") else "hip_") + e[-1]
        ang_s = C.angle_deg(src.points[root] - src.points[mid], src.points[e] - src.points[mid])
        hinge[e] = {"interior_vs_source_abs_mean_deg": float(np.abs(ang_t - ang_s).mean()),
                    "rows_beyond_flex_limit": int((180 - ang_t > C.FLEX_LIMIT_DEG + 1e-6).sum())}
        # limb segment direction vs the source segments
        hinge[e]["upper_dir_vs_source_deg"] = float(C.angle_deg(H[b_] - H[a_], src.points[mid] - src.points[root]).mean())
        hinge[e]["lower_dir_vs_source_deg"] = float(C.angle_deg(H[c_] - H[b_], src.points[e] - src.points[mid]).mean())
    m["hinges"] = hinge
    # validity
    m["V1_bone_length_max_rel"] = float(max(np.abs(np.linalg.norm(Tl[n] - H[n], axis=-1) / b["len"] - 1).max() for n, b in rig.bones.items() if b["len"] > 0))
    m["V3_rotation_orthonormal_max"] = float(max(np.abs(R @ np.swapaxes(R, -1, -2) - np.eye(3)).max() for R in basis.values()))
    if base_basis is not None:
        changed = {b for e in C.EFFECTORS for b in C.EFFECTORS[e]["chain"]}
        m["V2_unchanged_channels_exact"] = bool(all(np.array_equal(basis[k], base_basis[k]) for k in base_basis if k not in changed))
        P0, H0, Tl0 = fk(rig, base_basis, T)
        m["limb_dir_change_vs_A0_deg"] = {b: float(C.angle_deg(Tl[b] - H[b], Tl0[b] - H0[b]).mean()) for b in LIMB_BONES}
    if rep is not None:
        m["status_share"] = {e: {k: float(((s & v) > 0).mean()) if v else float((s == 0).mean()) for k, v in C.STATUS.items()}
                             for e, s in rep["status"].items()}
        ok = {e: rep["status"][e] == 0 for e in rep["status"]}
        m["V4_solved_residual_max"] = float(max(rep["effector_residual"][e][ok[e]].max() if ok[e].any() else 0.0 for e in ok))
        m["arrays"]["status"] = np.stack([rep["status"][e] for e in C.EFFECTORS], 1)
    m["arrays"]["landmarks"] = np.stack([L[k] for k in ("wrist_l", "wrist_r", "ankle_l", "ankle_r", "head_c", "face", "shoulder_l", "shoulder_r", "thorax", "pelvis_mid", "hand_c_l", "hand_c_r")], 1)
    m["_L"], m["_P"], m["_H"], m["_Tl"] = L, P, H, Tl
    return m


def strip(m):
    return {k: v for k, v in m.items() if not k.startswith("_") and k != "arrays"}


def save_values(path, values):
    np.savez_compressed(path, **{("OBJobjectOBJ" if k == "__object__" else k): np.asarray(v) for k, v in values.items()})


def to_values(basis, a0vals):
    out = {"__object__": np.asarray(a0vals["__object__"])}
    for k in a0vals:
        if k != "__object__":
            out[k] = quat_xyzw(basis[k], True)
    return out


def cmd_realize(a):
    tgt, A = rig_target()
    rig = tgt.rig
    res = {"schema": "animcv_w160_metrics_v1", "surface_provenance": _CACHE["surf_prov"], "clips": {}}
    t0 = time.time()
    for c in clips():
        cid = c["clip_id"]
        cr = {}
        gsrc = source(cid, "G30")[1]
        gidx = {int(f): i for i, f in enumerate(gsrc.frames)}
        gm = {}
        for g in GROUPS:
            st, src = source(cid, g)
            if st is None:
                cr[g] = "NOT_RUN"
                continue
            d = OUT / "runs" / cid / g
            d.mkdir(parents=True, exist_ok=True)
            vals0 = a0_values(cid, g)
            b0 = basis_of(vals0)
            frames = src.frames
            runs = {"A0": (b0, None)}
            for name, refs in (("A1", None), ("A1c", OWN_ROOT)):
                b, rep = C.realize(tgt, b0, C.source_relations(src, tgt, refs_override=refs), src.frac)
                runs[name] = (b, rep)
                save_values(d / f"{name}_rig_values.npz", to_values(b, vals0))
            gr = {"rows": int(st.frames), "frames": [int(frames[0]), int(frames[-1])]}
            arrays = {}
            for name, (b, rep) in runs.items():
                m = run_metrics(src, tgt, b, frames, None if name == "A0" else b0, rep)
                for k, v in m["arrays"].items():
                    arrays[f"{name}/{k}"] = v
                # Population B diagnostic: relations of the realization vs the GT source at common frames
                if g != "G30":
                    sel = [(i, gidx[int(f)]) for i, f in enumerate(frames) if int(f) in gidx]
                    if sel:
                        ii, gi = map(list, zip(*sel))
                        sub = {k: v[ii] for k, v in m["_L"].items()}
                        rel = C.relation_metrics(subset(gsrc, gi), sub, tgt, HAND_PAIRS)
                        vv = np.concatenate([r["offset_dev"][r["active"]] for r in rel.values()])
                        m["vs_gt_hand_active_offset_dev"] = {"mean": float(vv.mean()) if len(vv) else None, "n": int(len(vv)), "common_rows": len(ii)}
                        m["vs_gt_hand_all_offset_dev_mean"] = float(np.mean([r["offset_dev"].mean() for r in rel.values()]))
                        if name in gm:
                            Hg, Tg = gm[name]
                            m["limb_dir_vs_gt_same_method_deg"] = float(np.mean([C.angle_deg(m["_Tl"][b][ii] - m["_H"][b][ii], Tg[b][gi] - Hg[b][gi]).mean() for b in LIMB_BONES]))
                        Hg0, Tg0 = gm["A0"]
                        m["limb_dir_vs_gt_A0_deg"] = float(np.mean([C.angle_deg(m["_Tl"][b][ii] - m["_H"][b][ii], Tg0[b][gi] - Hg0[b][gi]).mean() for b in LIMB_BONES]))
                        arrays[f"{name}/common_rows"] = np.asarray(ii)
                else:
                    gm[name] = (m["_H"], m["_Tl"])
                gr[name] = strip(m)
            np.savez_compressed(d / "metrics_arrays.npz", frames=frames, **arrays)
            cr[g] = gr
            print(cid, g, {n: round(gr[n]["hand_active_offset_dev"]["mean"] or -1, 4) for n in runs},
                  "V4", round(gr["A1"]["V4_solved_residual_max"], 9), "V2", gr["A1"]["V2_unchanged_channels_exact"], flush=True)
        res["clips"][cid] = cr
    res["seconds"] = time.time() - t0
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1, default=float))


# ------------------------------------------------------------------------------------------------- variants -----
def variant_rig(name):
    import tempfile
    d = C.make_variant(TR.BASERIG_REST_JSON, VARIANTS[name])
    p = OUT / "variants" / f"{name}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d))
    return TR.load_rig(p, "polar")


def variant_profile(name):
    if name != "V3_spine3":
        return PROFILE, ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05")
    spec = ChainSpec("smpl_spine4seg_to_spine3_variant", ("pelvis", "spine1", "spine2", "spine3", "neck"),
                     ("spine_01", "spine_03", "spine_05"), "neck_01", "spine_05")
    return ChainProfile("w160_variant_spine3", PROFILE.base, spec, PROFILE.unsupported), ("spine_01", "spine_03", "spine_05")


def cmd_variants(a):
    tgt0, A = rig_target()
    out = {"schema": "animcv_w160_variants_v1", "note": "synthetic controlled variants of the BaseRig rest (NOT real assets); "
           "BaseRig surface offsets kept rigid with their anchor bones", "rigs": {}, "clips": {}}
    rigs = {n: variant_rig(n) for n in VARIANTS}
    for n, r in rigs.items():
        out["rigs"][n] = {"bones": len(r.bones), "limb_len": {e: C.Target(r, tgt0.surface).limb_len(e) for e in C.EFFECTORS},
                          "spec": VARIANTS[n]}
    for c in clips():
        cid = c["clip_id"]
        st, src = source(cid, "G30")
        cr = {}
        # S: identical-structure control on real motion (source landmarks = BaseRig A0 of G30 itself)
        b0 = basis_of(a0_values(cid, "G30"))
        P, H, _ = fk(tgt0.rig, b0, st.frames)
        Ls = tgt0.landmarks(P, H, src.frac)
        ssrc = C.Source(src.frames, Ls, {e: np.full(st.frames, tgt0.limb_len(e)) for e in C.EFFECTORS}, src.frac)
        b1, rep = C.realize(tgt0, b0, C.source_relations(ssrc, tgt0), src.frac)
        P1, H1, _ = fk(tgt0.rig, b1, st.frames)
        ok = np.all([rep["status"][e] == 0 for e in C.EFFECTORS], 0)
        cr["S_identical_structure"] = {"solved_rows_share": float(ok.mean()),
                                       "max_bone_head_dev_cm_solved": float(max(np.abs(H1[n] - H[n])[ok].max() for n in tgt0.rig.bones)) if ok.any() else None,
                                       "max_bone_head_dev_cm_all": float(max(np.abs(H1[n] - H[n]).max() for n in tgt0.rig.bones)),
                                       "status_share": {e: float((rep["status"][e] == 0).mean()) for e in C.EFFECTORS}}
        for n, rig in rigs.items():
            prof, spine = variant_profile(n)
            tgt = C.Target(rig, tgt0.surface, spine=spine)
            res = chain_transfer(st, rig, A, prof)
            bb = {k: xyzw_to_matrix(np.asarray(res.values[k])) for k in prof.channels if k != "__object__"}
            vr = {}
            for name, refs in (("A0", "base"), ("A1", None), ("A1c", OWN_ROOT)):
                if refs == "base":
                    b, rp = bb, None
                else:
                    b, rp = C.realize(tgt, bb, C.source_relations(src, tgt, refs_override=refs), src.frac)
                m = run_metrics(src, tgt, b, src.frames, None if refs == "base" else bb, rp)
                vr[name] = {k: m[k] for k in ("hand_active_offset_dev", "hand_all_offset_dev_mean", "limb_steps_gt_1000", "V1_bone_length_max_rel",
                                              "V3_rotation_orthonormal_max", "effector_path_ratio_vs_source")}
                vr[name]["relations"] = {k: v for k, v in m["relations"].items() if k in ("wrist_l|head_c", "wrist_r|head_c", "wrist_l|face", "wrist_r|face",
                                                                                         "wrist_l|shoulder_l", "wrist_r|shoulder_r")}
                if rp is not None:
                    vr[name]["V2_unchanged_channels_exact"] = m["V2_unchanged_channels_exact"]
                    vr[name]["V4_solved_residual_max"] = m["V4_solved_residual_max"]
                    vr[name]["status_share"] = m["status_share"]
            cr[n] = vr
        out["clips"][cid] = cr
        print(cid, {n: (round(cr[n]["A0"]["hand_active_offset_dev"]["mean"] or -1, 4), round(cr[n]["A1"]["hand_active_offset_dev"]["mean"] or -1, 4))
                    for n in rigs}, "S", cr["S_identical_structure"]["max_bone_head_dev_cm_solved"], flush=True)
    (OUT / "variants.json").write_text(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------------------------------------- evidence -----
def boot(per_clip, n=2000, seed=160):
    rng = np.random.default_rng(seed)
    x = np.asarray(per_clip, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return {"mean": float(x.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "clusters": int(len(x))}


def cmd_evidence(a):
    import hashlib
    M = json.loads((OUT / "metrics.json").read_text())
    V = json.loads((OUT / "variants.json").read_text())
    cases = json.loads((OUT / "cases.json").read_text())
    ev = {"schema": "animcv_w160_result_v1",
          "declaration": {"path": str(DECL.relative_to(ROOT)).replace("\\", "/"), "sha256": hashlib.sha256(DECL.read_bytes()).hexdigest()},
          "populations": {}, "variants": {}, "cases": {}, "validity": {}}
    for g in GROUPS:
        per = {"A1_minus_A0": [], "A1c_minus_A0": [], "clips_used": [], "clips_without_active_rows": []}
        pres = {"A0_steps": 0, "A1_steps": 0, "A1c_steps": 0, "clip_steps_A1_gt_A0": [], "path_dev": {"A0": [], "A1": [], "A1c": []},
                "rows_beyond_flex": 0, "V2_all": True, "V1_max": 0.0, "V3_max": 0.0, "V4_max": 0.0}
        stat = {"UNREACHABLE": [], "FLEX_LIMIT": [], "POLE_FALLBACK": [], "DEGENERATE_PAIR": []}
        clip_rows = {}
        gtd = {"A0": [], "A1": [], "A1c": []}
        for cid, cr in M["clips"].items():
            r = cr.get(g)
            if not isinstance(r, dict):
                continue
            h = {n: r[n]["hand_active_offset_dev"] for n in ("A0", "A1", "A1c")}
            clip_rows[cid] = {n: {"hand_active_offset_dev_pct": None if h[n]["mean"] is None else 100 * h[n]["mean"], "active_values": h[n]["n"],
                                  "hand_all_offset_dev_pct": 100 * r[n]["hand_all_offset_dev_mean"],
                                  "limb_steps_gt_1000": r[n]["limb_steps_gt_1000"],
                                  "relations_pct": {k: {kk: (None if vv is None else (100 * vv if "dev" in kk else vv)) for kk, vv in v.items()}
                                                    for k, v in r[n]["relations"].items()}}
                              for n in ("A0", "A1", "A1c")}
            if g != "G30":
                for n in ("A0", "A1", "A1c"):
                    clip_rows[cid][n]["vs_gt_hand_active_offset_dev_pct"] = None if r[n].get("vs_gt_hand_active_offset_dev", {}).get("mean") is None else 100 * r[n]["vs_gt_hand_active_offset_dev"]["mean"]
                    clip_rows[cid][n]["limb_dir_vs_gt_A0_deg"] = r[n].get("limb_dir_vs_gt_A0_deg")
                    clip_rows[cid][n]["limb_dir_vs_gt_same_method_deg"] = r[n].get("limb_dir_vs_gt_same_method_deg")
                    if r[n].get("vs_gt_hand_active_offset_dev", {}).get("mean") is not None:
                        gtd[n].append(r[n]["vs_gt_hand_active_offset_dev"]["mean"])
            if h["A0"]["mean"] is None:
                per["clips_without_active_rows"].append(cid)
            else:
                per["A1_minus_A0"].append(h["A1"]["mean"] - h["A0"]["mean"])
                per["A1c_minus_A0"].append(h["A1c"]["mean"] - h["A0"]["mean"])
                per["clips_used"].append(cid)
            for n in ("A0", "A1", "A1c"):
                pres[f"{n}_steps"] += r[n]["limb_steps_gt_1000"]
                pres["path_dev"][n] += [abs(x - 1) for x in r[n]["effector_path_ratio_vs_source"].values() if x is not None]
            if r["A1"]["limb_steps_gt_1000"] > r["A0"]["limb_steps_gt_1000"]:
                pres["clip_steps_A1_gt_A0"].append(cid)
            for n in ("A1", "A1c"):
                pres["rows_beyond_flex"] += sum(v["rows_beyond_flex_limit"] for v in r[n]["hinges"].values())
                pres["V2_all"] &= r[n]["V2_unchanged_channels_exact"]
                pres["V1_max"] = max(pres["V1_max"], r[n]["V1_bone_length_max_rel"])
                pres["V3_max"] = max(pres["V3_max"], r[n]["V3_rotation_orthonormal_max"])
                pres["V4_max"] = max(pres["V4_max"], r[n]["V4_solved_residual_max"])
            for k in stat:
                stat[k].append(np.mean([r["A1"]["status_share"][e][k] for e in C.EFFECTORS if e.startswith("wrist")]))
        pd = {n: float(np.mean(v)) for n, v in pres["path_dev"].items()}
        gain = boot(per["A1_minus_A0"]) if per["A1_minus_A0"] else None
        attr = boot(per["A1c_minus_A0"]) if per["A1c_minus_A0"] else None
        pop = {"clips": clip_rows, "hand_active_offset_dev_A1_minus_A0_pct": None if gain is None else {k: (100 * v if k == "mean" else ([100 * x for x in v] if k == "ci95" else v)) for k, v in gain.items()},
               "hand_active_offset_dev_A1c_minus_A0_pct": None if attr is None else {k: (100 * v if k == "mean" else ([100 * x for x in v] if k == "ci95" else v)) for k, v in attr.items()},
               "clips_used": per["clips_used"], "clips_without_active_rows": per["clips_without_active_rows"],
               "limb_steps_gt_1000": {n: pres[f"{n}_steps"] for n in ("A0", "A1", "A1c")}, "clips_with_more_A1_steps": pres["clip_steps_A1_gt_A0"],
               "effector_path_ratio_abs_dev_pooled": pd, "rows_beyond_flex_limit": pres["rows_beyond_flex"],
               "wrist_status_share_mean": {k: float(np.mean(v)) for k, v in stat.items()},
               "validity": {"V1_bone_length_max_rel": pres["V1_max"], "V2_unchanged_channels_exact": bool(pres["V2_all"]),
                            "V3_rotation_orthonormal_max": pres["V3_max"], "V4_solved_residual_max_cm": pres["V4_max"]}}
        if g != "G30":
            pop["vs_gt_hand_active_offset_dev_pct_mean_over_clips"] = {n: (100 * float(np.mean(v)) if v else None) for n, v in gtd.items()}
        if gain is not None:
            acc = {"relation_gain": gain["ci95"][1] < 0,
                   "attribution": abs(attr["mean"]) <= 0.2 * abs(gain["mean"]),
                   "preservation_steps": not pres["clip_steps_A1_gt_A0"],
                   "preservation_path": pd["A1"] <= pd["A0"] + 0.10,
                   "preservation_flex": pres["rows_beyond_flex"] == 0,
                   "preservation_unchanged": bool(pres["V2_all"])}
            pop["declared_checks"] = acc
            if g == "G30":
                pres_ok = acc["preservation_steps"] and acc["preservation_path"] and acc["preservation_flex"] and acc["preservation_unchanged"]
                pop["verdict"] = ("SUPPORTED" if acc["relation_gain"] and acc["attribution"] and pres_ok else
                                  "PARTIAL" if acc["relation_gain"] else "NOT SUPPORTED")
        ev["populations"][g] = pop
    # variants
    for n in VARIANTS:
        d = {"A1_minus_A0": [], "A1c_minus_A0": [], "steps": {"A0": 0, "A1": 0}, "V1": 0.0, "V4": 0.0, "V2": True}
        for cid, cr in V["clips"].items():
            r = cr[n]
            if r["A0"]["hand_active_offset_dev"]["mean"] is not None:
                d["A1_minus_A0"].append(r["A1"]["hand_active_offset_dev"]["mean"] - r["A0"]["hand_active_offset_dev"]["mean"])
                d["A1c_minus_A0"].append(r["A1c"]["hand_active_offset_dev"]["mean"] - r["A0"]["hand_active_offset_dev"]["mean"])
            d["steps"]["A0"] += r["A0"]["limb_steps_gt_1000"]
            d["steps"]["A1"] += r["A1"]["limb_steps_gt_1000"]
            d["V1"] = max(d["V1"], r["A1"]["V1_bone_length_max_rel"])
            d["V4"] = max(d["V4"], r["A1"]["V4_solved_residual_max"])
            d["V2"] &= r["A1"]["V2_unchanged_channels_exact"]
        ev["variants"][n] = {"rig": V["rigs"][n], "A1_minus_A0_pct": {k: (100 * v if k == "mean" else ([100 * x for x in v] if k == "ci95" else v)) for k, v in boot(d["A1_minus_A0"]).items()},
                             "A1c_minus_A0_pct": {k: (100 * v if k == "mean" else ([100 * x for x in v] if k == "ci95" else v)) for k, v in boot(d["A1c_minus_A0"]).items()},
                             "limb_steps_gt_1000": d["steps"], "V1_bone_length_max_rel": d["V1"], "V4_solved_residual_max_cm": d["V4"],
                             "V2_unchanged_channels_exact": bool(d["V2"]),
                             "per_clip_pct": {cid: {k: (None if cr[n][k]["hand_active_offset_dev"]["mean"] is None else 100 * cr[n][k]["hand_active_offset_dev"]["mean"])
                                                    for k in ("A0", "A1", "A1c")} for cid, cr in V["clips"].items()}}
    ev["variants"]["S_identical_structure"] = {cid: cr["S_identical_structure"] for cid, cr in V["clips"].items()}
    ev["cases"] = cases
    if (OUT / "events.json").exists():           # per-event closest approach / deviation (scripts/w160_events.py)
        ev["events"] = json.loads((OUT / "events.json").read_text())
    for p in ("check.json", "blender_jobs_vislab70.jsonl", "videos.json"):
        if (OUT / p).exists():
            if p.endswith(".jsonl"):
                jobs = [json.loads(x) for x in (OUT / p).read_text().splitlines() if x.strip()]
                ev["blender"] = {"jobs": len(jobs), "seconds": float(sum(j["seconds"] for j in jobs)),
                                 "by_mode": {m: {"jobs": sum(j["mode"] == m for j in jobs), "seconds": float(sum(j["seconds"] for j in jobs if j["mode"] == m))}
                                             for m in sorted({j["mode"] for j in jobs})}}
            else:
                ev[p[:-5]] = json.loads((OUT / p).read_text())
    ev["compute"] = {"realize_seconds_cpu": M["seconds"],
                     "blender": "Blender 5.1.0 linux-x64 (sha256 7f247599...) in Docker on vislab70, RTX 3080 Ti (index 1) only, headless "
                                "NVIDIA EGL; server renders vs local Windows W159 renders of the same blend/frames: max 3/255 per channel",
                     "local_blender_calls": "1 build (k00 G30 A0) on the local RTX 5080 before the ReST-GI hand-over; its blend was discarded and rebuilt on vislab70"}
    if "check" in ev:
        c = ev["check"]
        ev["validity"]["V6_blender_vs_python_bone_vector_max_m"] = max(r["blender_vs_python_bone_vector_max_m"] for r in c.values())
        ev["validity"]["V6_pass_all"] = all(r["V6_pass"] for r in c.values())
        ev["validity"]["reimport_simplify0_bone_head_max_m"] = max(r[k]["bone_head_max_dev_m"] for r in c.values() for k in ("re_skinned_s0", "re_bound_s0") if k in r)
        ev["validity"]["reimport_simplify0_vertex_max_m"] = max(r[k].get("vertex_max_dev_m") or 0 for r in c.values() for k in ("re_skinned_s0", "re_bound_s0") if k in r)
        pairs = [(r["A1"]["edge_strain_p99_max"], r["A0_w159"]["edge_strain_p99_max"]) for r in c.values() if r.get("A0_w159")]
        ev["validity"]["mesh_edge_strain_p99_max_A1_minus_A0"] = {"mean": float(np.mean([a - b for a, b in pairs])), "min": float(min(a - b for a, b in pairs)),
                                                                   "max": float(max(a - b for a, b in pairs)), "groups": len(pairs)}
        ev["validity"]["mesh_edge_strain_p99_max_A1_range"] = [float(min(r["A1"]["edge_strain_p99_max"] for r in c.values())), float(max(r["A1"]["edge_strain_p99_max"] for r in c.values()))]
    RESULT.write_text(json.dumps(ev, indent=1, default=float) + "\n")
    g = ev["populations"]["G30"]
    print(json.dumps({k: g[k] for k in ("hand_active_offset_dev_A1_minus_A0_pct", "hand_active_offset_dev_A1c_minus_A0_pct", "declared_checks", "verdict")}, indent=1))
    for p in PATHS:
        print(p, json.dumps(ev["populations"][p]["hand_active_offset_dev_A1_minus_A0_pct"]), ev["populations"][p].get("vs_gt_hand_active_offset_dev_pct_mean_over_clips"))


# ------------------------------------------------------------------------------------------------- Blender ------
SIZE = 480
VIEWS_FULL = ("src", "side", "q34", "cu")
LONG_CLIP_VIEWS = ("src", "cu")


def blender(mode, log, **kw):
    """Local Blender after the idle check (ReST-GI priority; no concurrent use)."""
    idle, rd = L9.gpu_idle()
    if not idle:
        raise SystemExit(f"STOP: local GPU not idle {rd}; ReST-GI has priority (agree a slot before using Blender)")
    argv = [L9.BLENDER, "-b", "-t", "4", "--python-exit-code", "1", "-P", str(L9.BL), "--", mode]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    import subprocess
    t0 = time.time()
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(log).write_text(" ".join(argv) + "\n" + r.stdout[-20000:] + "\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"Blender {mode} exited {r.returncode}; see {log}")
    with open(OUT / "blender_jobs.jsonl", "a") as f:
        f.write(json.dumps({"mode": mode, "seconds": time.time() - t0, "gpu_before": rd, "log": str(log)}) + "\n")


def views(cid, rq_wxyz):
    """W159 views (same cameras as the W159 renders: src / side / q34, full body) + an upper-body close-up 'cu' from the
    3/4 direction (centre 1.30 m, distance 1.9 m)."""
    from hmr_native.rotation import xyzw_to_matrix as q2m
    _, A = TR.rig_alignment()
    w, x, y, z = rq_wxyz
    Rq = q2m(np.array([[x, y, z, w]]))[0]
    fwd = Rq @ A @ np.array([0.0, 1.0, 0.0])
    up = Rq @ A @ np.array([0.0, 0.0, 1.0])
    fwd, up = fwd / np.linalg.norm(fwd), up / np.linalg.norm(up)

    def rot(v, ang):
        a_ = np.radians(ang)
        return v * np.cos(a_) + np.cross(up, v) * np.sin(a_) + up * (up @ v) * (1 - np.cos(a_))
    q34 = rot(fwd, 45.0)
    q34 = q34 * np.cos(np.radians(20)) - up * np.sin(np.radians(20))
    q34 = q34 / np.linalg.norm(q34)
    centre = [0.0, 0.0, 0.95]
    v = {"src": {"name": "src", "direction": fwd.tolist(), "up": up.tolist(), "centre": centre, "distance": 5.2},
         "side": {"name": "side", "direction": rot(fwd, 90.0).tolist(), "up": up.tolist(), "centre": centre, "distance": 5.2},
         "q34": {"name": "q34", "direction": q34.tolist(), "up": up.tolist(), "centre": centre, "distance": 5.2},
         "cu": {"name": "cu", "direction": q34.tolist(), "up": up.tolist(), "centre": [0.0, 0.0, 1.30], "distance": 1.9}}
    return v


def clip_views(ci):
    return LONG_CLIP_VIEWS if ci == 0 else VIEWS_FULL


def needed(ci, g, var):
    """Views rendered per clip x group x variant (A0 / A1).  G30 (oracle) only src + cu."""
    vs = clip_views(ci)
    if g == "G30":
        vs = ("src", "cu")
    return vs


def w159_png(cid, g, view, i):
    p = W159 / "render" / cid / g / f"{view}_{i:05d}.png"
    return p if p.exists() else None


def png(cid, g, var, view, i):
    """W160 render (PNG local, or JPEG q92 converted on vislab70) else, for A0, the W159 render of the same blend/view."""
    for ext in (".png", ".jpg"):
        p = OUT / "render" / cid / f"{g}_{var}" / f"{view}_{i:05d}{ext}"
        if p.exists():
            return p
    return w159_png(cid, g, view, i) if var == "A0" else None


def action_files(cid, g, var):
    d = OUT / "actions" / cid
    d.mkdir(parents=True, exist_ok=True)
    st = load(cid, g)
    vp = (W159 / "states" / cid / g / "rig_values.npz") if var == "A0" else (OUT / "runs" / cid / g / f"{var}_rig_values.npz")
    v = np.load(vp)
    values = {("__object__" if k == "OBJobjectOBJ" else k): v[k] for k in v.files}
    src = {"kind": "W160", "group": g, "variant": var, "clip": cid, "state_arrays_sha256": st.meta["arrays_sha256"],
           "profile": PROFILE.profile_id, "translation": "not keyed (contract)",
           "realization": "W159 A0 (unchanged full_chain transfer)" if var == "A0" else f"W160 {var} (w160_core.realize)"}
    anim = AC.animation_state(st.arrays["source_frame"], PROFILE.channels, values, "BaseRig", src, {"kind": "W160_REALIZATION"})
    name = f"{g}_{var}"
    sj = d / f"{name}_state_for_blender.json"
    if not sj.exists():
        AC.write_states_file(sj, name, anim)
    pv = d / f"{name}_provenance.json"
    pv.write_text(json.dumps({"w160": src, "frame_rule": "Blender frame = native frame - first + 1",
                              "first_native_frame": int(st.arrays["source_frame"][0]), "keys": st.frames}, indent=1))
    return sj, pv


def blend_of(cid, g, var):
    if var == "A0" and (W159 / "actions" / cid / f"{g}.blend").exists():
        return W159 / "actions" / cid / f"{g}.blend", W159 / "actions" / cid / f"{g}_build.json"
    d = OUT / "actions" / cid
    return d / f"{g}_{var}.blend", d / f"{g}_{var}_build.json"


def build_one(cid, g, var):
    blend, rep = blend_of(cid, g, var)
    if blend.exists():
        return blend
    sj, pv = action_files(cid, g, var)
    blender("build", blend.with_suffix(".build.log"), rig=TR.BASERIG_FBX, rest=TR.BASERIG_REST_JSON, states=sj, state_name=f"{g}_{var}",
            action_name=f"W160 {cid} {g} {var}", out_blend=blend, provenance=pv, report=rep, fps=30)
    return blend


def cmd_build(a):
    for ci, c in enumerate(clips()):
        for g in GROUPS:
            if load(c["clip_id"], g) is None:
                continue
            for var in ("A0", "A1"):
                build_one(c["clip_id"], g, var)
        print("built", c["clip_id"], flush=True)


def cmd_render(a):
    only = set(a.clips.split(",")) if a.clips else None
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        if only and cid not in only:
            continue
        for g in GROUPS:
            st = load(cid, g)
            if st is None:
                continue
            for var in ("A0", "A1"):
                fr = st.arrays["source_frame"]
                frames = [int(f - fr[0] + 1) for f in range(int(fr[0]), int(fr[-1]) + 1)]
                todo = [v for v in needed(ci, g, var) if not all(png(cid, g, var, v, i) for i in (frames[0], frames[-1]))]
                if not todo:
                    continue
                d = OUT / "render" / cid / f"{g}_{var}"
                if (d / "render_report.json").exists():
                    import shutil
                    shutil.rmtree(d)
                elif d.exists():
                    import shutil
                    shutil.rmtree(d)
                blend, rep = blend_of(cid, g, var)
                b = json.loads(rep.read_text())
                vv = views(cid, b["rig"]["rest_rotation_wxyz"])
                jobs = {"size": SIZE, "lens": 50, "grid_location": [0.0, 0.0, 0.0], "views": [vv[v] for v in todo], "frames": frames}
                jp = OUT / "actions" / cid / f"{g}_{var}_render_jobs.json"
                jp.parent.mkdir(parents=True, exist_ok=True)
                jp.write_text(json.dumps(jobs))
                blender("render", OUT / "actions" / cid / f"{g}_{var}_render.log", blend=blend, jobs=jp, out_dir=d)
                print("rendered", cid, g, var, todo, flush=True)


# ------------------------------------------------------------------------------------------------- videos -------
STATUS_TXT = {1: "UNREACHABLE (clamped at full reach)", 2: "FLEX LIMIT (clamped)", 4: "POLE FALLBACK", 8: "DEGENERATE PAIR"}


def _display_info(cid, g):
    st = load(cid, g)
    fr = st.arrays["source_frame"]
    present = set(int(f) for f in fr)
    held = set()
    if g.endswith("i"):
        kf = load(cid, g[0] + "6").arrays["source_frame"]
        out = np.arange(int(fr[0]), int(fr[-1]) + 1)
        _, fl = K9.slerp_resample(kf, np.broadcast_to(np.eye(3), (len(kf), 3, 3)), out, 15)
        held = set(int(f) for f, x in zip(out, fl) if x == 2)
    status = {}
    z = OUT / "runs" / cid / g / "metrics_arrays.npz"
    if z.exists():
        Z = np.load(z)
        for f, row in zip(Z["frames"], Z["A1/status"]):
            if row[:2].any():
                status[int(f)] = " / ".join(sorted({STATUS_TXT[b] for s in row[:2] for b in STATUS_TXT if s & b}))
    return (int(fr[0]), int(fr[-1])), present, held, status


RATE = {"C30": "WHAM 30 fps keys (tracked frames)", "G30": "3DPW reference 30 fps", "Ai": "6 fps keys, slerp display", "Bi": "6 fps keys, slerp display"}


def _compose(cid, lo, hi, view, rows, path, title, events=()):
    """rows: list of lists of (g, var, label) tiles; tile (None) = source crop; tile ('gt_plot') = GT relation plot."""
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 17)
    small = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 13)
    info = {}
    for row in rows:
        for t in row:
            if t and t[0] not in ("src", "gt_plot") and t[0] not in info:
                info[t[0]] = _display_info(cid, t[0])
    ncol = max(len(r) for r in rows)
    TH = SIZE + 52
    W_, H_ = SIZE * ncol, TH * len(rows) + 30
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), 30.0, (W_, H_))
    if not vw.isOpened():
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W_, H_))
    gt = None
    if any(t and t[0] == "gt_plot" for r in rows for t in r):
        gt = _gt_signal(cid)
    missing = 0
    for f in range(lo, hi + 1):
        canvas = Image.new("RGB", (W_, H_), (24, 24, 26))
        dr = ImageDraw.Draw(canvas)
        for ri, row in enumerate(rows):
            y0 = ri * TH
            for k, t in enumerate(row):
                x0 = SIZE * k
                if t is None:
                    continue
                g, var, label = t
                dr.text((x0 + 8, y0 + 4), label, font=font, fill=(255, 255, 255))
                if g == "src":
                    crop = W159 / "crops" / cid / f"f{f:05d}.jpg"
                    if crop.exists():
                        canvas.paste(Image.open(crop).resize((SIZE, SIZE)), (x0, y0 + 48))
                    dr.text((x0 + 8, y0 + 26), "3DPW video, 30 fps", font=small, fill=(180, 180, 180))
                    continue
                if g == "gt_plot":
                    _draw_plot(dr, x0, y0 + 48, gt, f, lo, hi, events, small)
                    continue
                cov, present, held, status = info[g]
                dr.text((x0 + 8, y0 + 26), RATE[g], font=small, fill=(180, 180, 180))
                if f not in present and not (g.endswith("i") and cov[0] <= f <= cov[1]):
                    msg = "NO DATA (track gap)" if cov[0] <= f <= cov[1] else "NO DATA"
                    if g == "G30" and cov[0] <= f <= cov[1]:
                        msg = "NO DATA (3DPW invalid frame)"
                    dr.text((x0 + SIZE // 2 - 90, y0 + SIZE // 2 + 40), msg, font=font, fill=(200, 120, 120))
                    continue
                p = png(cid, g, var, view, f - cov[0] + 1)
                if p is None:
                    missing += 1
                    continue
                canvas.paste(Image.open(p).convert("RGB"), (x0, y0 + 48))
                if f in held:
                    dr.text((x0 + SIZE - 175, y0 + 26), "HELD (key gap > 0.5 s)", font=small, fill=(230, 170, 90))
                if var == "A1" and f in status:
                    dr.text((x0 + 8, y0 + SIZE + 28), "wrist: " + status[f], font=small, fill=(240, 120, 120))
        inev = [e for e in events if e["window"][0] <= f <= e["window"][1]]
        evtxt = ("   GT event: " + ", ".join(f"{e['type']}_{e['side']} @ {e['frame']}" for e in inev)) if inev else ""
        dr.text((8, H_ - 24), f"{title}   {cid}  view={view}  native frame {f}  t={f / 30:.2f}s  (30 fps = real time){evtxt}",
                font=small, fill=(230, 230, 230))
        vw.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
    vw.release()
    if missing:
        raise RuntimeError(f"{path.name}: {missing} expected renders missing")
    print("video", path.name, flush=True)


def _gt_signal(cid):
    _, src = source(cid, "G30")
    out = {"frames": src.frames}
    for side in ("l", "r"):
        e = f"wrist_{side}"
        out[f"head_{side}"] = np.minimum(*(np.linalg.norm(src.points[e] - src.points[r], axis=-1) / src.scale[e] for r in ("head_c", "face")))
        out[f"shoulder_{side}"] = np.minimum(*(np.linalg.norm(src.points[e] - src.points[r], axis=-1) / src.scale[e] for r in ("shoulder_l", "shoulder_r")))
    return out


def _draw_plot(dr, x0, y0, gt, f, lo, hi, events, font):
    W, H = SIZE - 20, SIZE - 60
    ox, oy = x0 + 10, y0 + 20
    dr.rectangle([ox, oy, ox + W, oy + H], outline=(90, 90, 90))
    ymax = 1.2

    def X(t):
        return ox + (t - lo) / max(1, hi - lo) * W

    def Y(v):
        return oy + H - min(v, ymax) / ymax * H
    for e in events:
        dr.rectangle([X(e["window"][0]), oy, X(e["window"][1]), oy + H], fill=(45, 45, 60))
    dr.line([ox, Y(C.ACTIVE_NORM), ox + W, Y(C.ACTIVE_NORM)], fill=(120, 120, 60))
    cols = {"head_l": (120, 200, 255), "head_r": (60, 120, 255), "shoulder_l": (255, 190, 120), "shoulder_r": (255, 120, 60)}
    fr = gt["frames"]
    for k, col in cols.items():
        pts = [(X(t), Y(v)) for t, v in zip(fr, gt[k])]
        for p, q, t0, t1 in zip(pts[:-1], pts[1:], fr[:-1], fr[1:]):
            if t1 - t0 == 1:
                dr.line([p, q], fill=col, width=2)
    dr.line([X(f), oy, X(f), oy + H], fill=(255, 255, 255))
    dr.text((ox, y0), "GT wrist-to-head / -shoulder distance (/ arm length)", font=font, fill=(200, 200, 200))
    yy = oy + H + 4
    for i, (k, col) in enumerate(cols.items()):
        dr.text((ox + i * 110, yy), k.replace("_", " "), font=font, fill=col)
    dr.text((ox + W - 120, Y(C.ACTIVE_NORM) - 16), f"active < {C.ACTIVE_NORM}", font=font, fill=(160, 160, 90))


def cmd_compose(a):
    cases = json.loads((OUT / "cases.json").read_text())["clips"]
    vdir = OUT / "videos"
    (vdir / "events").mkdir(parents=True, exist_ok=True)
    (vdir / "oracle").mkdir(parents=True, exist_ok=True)
    listing = []
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        lo, hi = c["interval"]
        evs = [e for e in cases[cid]["events"] if e["event"]]
        rows = [[("src", None, "Source"), ("Ai", "A0", "HMR 2.0b · W159 (A0)"), ("Bi", "A0", "+W158-B · W159 (A0)"), ("C30", "A0", "WHAM · W159 (A0)")],
                [("gt_plot", None, "Relation signal (GT, selection only)"), ("Ai", "A1", "HMR 2.0b · W160 (A1)"), ("Bi", "A1", "+W158-B · W160 (A1)"), ("C30", "A1", "WHAM · W160 (A1)")]]
        for view in clip_views(ci):
            p = vdir / f"{cid}_{view}.mp4"
            if not p.exists():
                _compose(cid, lo, hi, view, rows, p, "W160 PRIMARY  top: W159 baseline  bottom: W160 candidate", evs)
            listing.append({"file": str(p.relative_to(OUT)), "clip": cid, "view": view, "kind": "primary"})
        orows = [[("src", None, "Source"), ("G30", "A0", "3DPW ref · W159 (A0)"), ("G30", "A1", "3DPW ref · W160 (A1)")]]
        for view in ("src", "cu"):
            p = vdir / "oracle" / f"{cid}_{view}_ORACLE.mp4"
            if not p.exists():
                _compose(cid, lo, hi, view, orows, p, "W160 ORACLE INPUT (Population A, 3DPW reference motion)", evs)
            listing.append({"file": str(p.relative_to(OUT)), "clip": cid, "view": view, "kind": "oracle"})
        for e in evs:
            for view in ("cu", "src"):
                p = vdir / "events" / f"{cid}_{e['type']}_{e['side']}_f{e['frame']}_{view}.mp4"
                if not p.exists():
                    _compose(cid, e["window"][0], e["window"][1], view, rows, p, f"W160 EVENT {e['type']} ({e['side']})", [e])
                listing.append({"file": str(p.relative_to(OUT)), "clip": cid, "view": view, "kind": "event", "event": e})
    (OUT / "videos.json").write_text(json.dumps({"videos": listing}, indent=1))


# ------------------------------------------------------------------------------------------------- check --------
REVIEW_SET = (0, 1, 4, 8, 10)     # same review-set clips as W159


def cmd_check(a):
    """A1 on the real Skeletal Mesh: Blender readback vs Python FK (bone vectors), evaluated-skin strain vs A0 (W159
    inspect of the same group) for every keyed frame; review set: simplify-0 export -> stock re-import (skinned) and
    engine-equivalent bind (animation-only)."""
    res_p = OUT / "check.json"
    res = json.loads(res_p.read_text()) if res_p.exists() else {}
    tgt, _ = rig_target()
    from hmr_native.rotation import xyzw_to_matrix as q2m
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        for g in GROUPS:
            key = f"{cid}/{g}"
            st = load(cid, g)
            if key in res or st is None:
                continue
            d = OUT / "check" / cid / g
            d.mkdir(parents=True, exist_ok=True)
            fr = st.arrays["source_frame"]
            frames = [int(f - fr[0] + 1) for f in fr]
            (d / "frames.json").write_text(json.dumps(frames))
            blend, brep = blend_of(cid, g, "A1")
            want_v = "1" if ci in REVIEW_SET and g != "G30" else "0"
            blender("inspect", d / "inspect.log", blend=blend, frames=d / "frames.json", out_npz=d / "inspect.npz", report=d / "inspect.json", vertices=want_v)
            ins = json.loads((d / "inspect.json").read_text())
            I = np.load(d / "inspect.npz")
            v = np.load(OUT / "runs" / cid / g / "A1_rig_values.npz")
            basis = {k: xyzw_to_matrix(v[k]) for k in v.files if k != "OBJobjectOBJ"}
            P, H, Tl = TR.armature_fk(tgt.rig, basis, st.frames)
            obj = xyzw_to_matrix(v["OBJobjectOBJ"])
            b = json.loads(brep.read_text())["rig"]
            rq = np.asarray(b["rest_rotation_wxyz"])
            Rq = q2m(np.array([rq[1], rq[2], rq[3], rq[0]])[None])[0]
            sc = float(b["scale"][0])
            dev = 0.0
            for j, bn in enumerate(ins["bones"]):
                if bn in H:
                    vb = I["tail"][:, j] - I["head"][:, j]
                    vp = np.einsum("ij,tjk,tk->ti", Rq, obj, Tl[bn] - H[bn]) * sc
                    dev = max(dev, float(np.abs(vb - vp).max()))
            m = ins["mesh"]
            r = {"frames": len(frames), "blender_vs_python_bone_vector_max_m": dev, "V6_pass": dev <= 1e-4,
                 "rest_bone_length_m_max_rel_dev": float(max(abs(ins["rest_bone_length_m"][n] / (tgt.rig.bones[n]["len"] * sc) - 1)
                                                             for n in ins["bones"] if n in tgt.rig.bones and tgt.rig.bones[n]["len"] > 0)),
                 "action": ins["action"], "meshes": ins["meshes"],
                 "A1": {"edge_strain_p99_max": float(max(x["edge_strain_p99"] for x in m)), "edge_strain_max": float(max(x["edge_strain_max"] for x in m)),
                        "frames_with_edges_strain_gt_0.3": int(sum(x["edges_strain_gt_0.3"] > 0 for x in m)),
                        "frames_with_tri_area_ratio_lt_0.25": int(sum(x["tri_area_ratio_lt_0.25"] > 0 for x in m)),
                        "frames_with_tri_area_ratio_gt_4": int(sum(x["tri_area_ratio_gt_4"] > 0 for x in m))}}
            a0 = json.loads((W159 / "check.json").read_text()).get(key) if (W159 / "check.json").exists() else None
            r["A0_w159"] = {k: a0[k] for k in ("edge_strain_p99_max", "edge_strain_max", "frames_with_edges_strain_gt_0.3",
                                               "frames_with_tri_area_ratio_lt_0.25", "frames_with_tri_area_ratio_gt_4")} if a0 else None
            if ci in REVIEW_SET and g != "G30":
                adir = OUT / "assets" / cid
                adir.mkdir(parents=True, exist_ok=True)
                fa0, fs0 = adir / f"{g}_A1_anim_only_simplify0.fbx", adir / f"{g}_A1_skinned_simplify0.fbx"
                if not fs0.exists():
                    blender("export", d / "export_s0.log", blend=blend, fbx_anim=fa0, fbx_skinned=fs0, report=d / "export_s0.json", simplify="0")
                blender("reimport", d / "re_skinned_s0.log", fbx=fs0, frames=d / "frames.json", out_npz=d / "re_skinned_s0.npz",
                        report=d / "re_skinned_s0.json", vertices="1")
                blender("reimport", d / "re_bound_s0.log", fbx=fa0, bind_to=TR.BASERIG_FBX, frames=d / "frames.json",
                        out_npz=d / "re_bound_s0.npz", report=d / "re_bound_s0.json", vertices="1")
                for name in ("re_skinned_s0", "re_bound_s0"):
                    rj = json.loads((d / f"{name}.json").read_text())
                    r[name] = dict(L9._cmp_npz(d / "inspect.npz", d / f"{name}.npz", ins["bones"], rj["bones"]),
                                   fps=rj["fps"], frame_range=rj["frame_range"], meshes=rj["meshes"], action=rj["action"])
                r["export_s0"] = json.loads((d / "export_s0.json").read_text())
            res[key] = r
            res_p.write_text(json.dumps(res, indent=1))
            print("checked", key, {k: v for k, v in r.items() if not isinstance(v, dict)}, flush=True)


# ------------------------------------------------------------------------------------------------- vislab70 ----
# Human choice (2026-12-24): Blender 5.1.0 (official linux-x64, sha256 7f247599...) in a Docker container on vislab70,
# RTX 3080 Ti only (nvidia index 1, PCI 02:00.0, /dev/dri/card0 + renderD128), headless NVIDIA EGL.  Same scripts
# (w159_blender.py), same asset, same job files; server renders are converted to JPEG q92 before transfer.
SRV = "/work/srv"
REMOTE = OUT / "remote"


def _srv(p):
    return SRV + "/" + str(Path(p).relative_to(OUT)).replace("\\", "/")


def _bl(mode, log, **kw):
    a = ["/work/docker/drun.sh", "-t", "4", "-P", "/work/repo/scripts/w159_blender.py", "--", mode]
    for k, v in kw.items():
        a += ["--" + k.replace("_", "-"), str(v)]
    return {"mode": mode, "log": _srv(log), "argv": a}


def cmd_remote_prep(a):
    """Write every Blender job (build / render / inspect / export / re-import) with server paths + the input files."""
    rig, rest = "/work/repo/examples/skinned_mannequin/BaseRig_Skinned.fbx", "/work/repo/examples/e2e_demo/baserig_blender_rest.json"
    rq = [1.0, -1.410649872468639e-07, 0.0, 0.0]          # BaseRig rest rotation (identical in every W159 build report)
    builds, renders, inspects, exports = [], [], [], []
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        for g in GROUPS:
            st = load(cid, g)
            if st is None:
                continue
            fr = st.arrays["source_frame"]
            frames = [int(f - fr[0] + 1) for f in range(int(fr[0]), int(fr[-1]) + 1)]
            for var in ("A0", "A1"):
                todo = [v for v in needed(ci, g, var) if not all(png(cid, g, var, v, i) for i in (frames[0], frames[-1]))]
                need_blend = bool(todo) or var == "A1"
                if not need_blend:
                    continue
                sj, pv = action_files(cid, g, var)
                d = OUT / "actions" / cid
                blend, rep = d / f"{g}_{var}.blend", d / f"{g}_{var}_build.json"
                builds.append(_bl("build", d / f"{g}_{var}.build.log", rig=rig, rest=rest, states=_srv(sj), state_name=f"{g}_{var}",
                                  action_name=f"W160 {cid} {g} {var}", out_blend=_srv(blend), provenance=_srv(pv), report=_srv(rep), fps=30))
                if todo:
                    vv = views(cid, rq)
                    jp = d / f"{g}_{var}_render_jobs.json"
                    jp.write_text(json.dumps({"size": SIZE, "lens": 50, "grid_location": [0.0, 0.0, 0.0], "views": [vv[v] for v in todo], "frames": frames}))
                    rd = OUT / "render" / cid / f"{g}_{var}"
                    renders.append(dict(_bl("render", d / f"{g}_{var}_render.log", blend=_srv(blend), jobs=_srv(jp), out_dir=_srv(rd)),
                                        jpeg_dir=_srv(rd), frames=len(frames) * len(todo)))
            # rig / skin validation of A1 (every keyed frame) + review-set export / re-import (simplify 0)
            dd = OUT / "check" / cid / g
            dd.mkdir(parents=True, exist_ok=True)
            (dd / "frames.json").write_text(json.dumps([int(f - fr[0] + 1) for f in fr]))
            blend = OUT / "actions" / cid / f"{g}_A1.blend"
            want_v = "1" if ci in REVIEW_SET and g != "G30" else "0"
            inspects.append(_bl("inspect", dd / "inspect.log", blend=_srv(blend), frames=_srv(dd / "frames.json"), out_npz=_srv(dd / "inspect.npz"),
                                report=_srv(dd / "inspect.json"), vertices=want_v))
            if ci in REVIEW_SET and g != "G30":
                ad = OUT / "assets" / cid
                ad.mkdir(parents=True, exist_ok=True)
                fa0, fs0 = ad / f"{g}_A1_anim_only_simplify0.fbx", ad / f"{g}_A1_skinned_simplify0.fbx"
                exports.append([_bl("export", dd / "export_s0.log", blend=_srv(blend), fbx_anim=_srv(fa0), fbx_skinned=_srv(fs0), report=_srv(dd / "export_s0.json"), simplify="0"),
                                _bl("reimport", dd / "re_skinned_s0.log", fbx=_srv(fs0), frames=_srv(dd / "frames.json"), out_npz=_srv(dd / "re_skinned_s0.npz"),
                                    report=_srv(dd / "re_skinned_s0.json"), vertices="1"),
                                _bl("reimport", dd / "re_bound_s0.log", fbx=_srv(fa0), bind_to=rig, frames=_srv(dd / "frames.json"),
                                    out_npz=_srv(dd / "re_bound_s0.npz"), report=_srv(dd / "re_bound_s0.json"), vertices="1")])
    REMOTE.mkdir(exist_ok=True)
    jobs = {"builds": builds, "renders": renders, "inspects": inspects, "exports": exports}
    (REMOTE / "jobs.json").write_text(json.dumps(jobs, indent=0))
    print({k: len(v) for k, v in jobs.items()}, "render frames", sum(r["frames"] for r in renders))


def cmd_remote_eval(a):
    """Rig / skin validation from the collected server outputs (same comparisons as the W159 check)."""
    from hmr_native.rotation import xyzw_to_matrix as q2m
    tgt, _ = rig_target()
    a0chk = json.loads((W159 / "check.json").read_text()) if (W159 / "check.json").exists() else {}
    res = {}
    for ci, c in enumerate(clips()):
        cid = c["clip_id"]
        for g in GROUPS:
            st = load(cid, g)
            if st is None:
                continue
            d = OUT / "check" / cid / g
            ins = json.loads((d / "inspect.json").read_text())
            I = np.load(d / "inspect.npz")
            v = np.load(OUT / "runs" / cid / g / "A1_rig_values.npz")
            basis = {k: xyzw_to_matrix(v[k]) for k in v.files if k != "OBJobjectOBJ"}
            P, H, Tl = TR.armature_fk(tgt.rig, basis, st.frames)
            obj = xyzw_to_matrix(v["OBJobjectOBJ"])
            b = json.loads((OUT / "actions" / cid / f"{g}_A1_build.json").read_text())["rig"]
            rq = np.asarray(b["rest_rotation_wxyz"])
            Rq = q2m(np.array([rq[1], rq[2], rq[3], rq[0]])[None])[0]
            sc = float(b["scale"][0])
            dev = 0.0
            for j, bn in enumerate(ins["bones"]):
                if bn in H:
                    vb = I["tail"][:, j] - I["head"][:, j]
                    vp = np.einsum("ij,tjk,tk->ti", Rq, obj, Tl[bn] - H[bn]) * sc
                    dev = max(dev, float(np.abs(vb - vp).max()))
            m = ins["mesh"]
            r = {"frames": len(I["frames"]), "blender_vs_python_bone_vector_max_m": dev, "V6_pass": dev <= 1e-4,
                 "rest_bone_length_max_rel_dev": float(max(abs(ins["rest_bone_length_m"][n] / (tgt.rig.bones[n]["len"] * sc) - 1)
                                                           for n in ins["bones"] if n in tgt.rig.bones and tgt.rig.bones[n]["len"] > 0)),
                 "action": ins["action"], "meshes": ins["meshes"], "fps": ins["fps"], "frame_range": ins["frame_range"],
                 "A1": {"edge_strain_p99_max": float(max(x["edge_strain_p99"] for x in m)), "edge_strain_max": float(max(x["edge_strain_max"] for x in m)),
                        "frames_with_edges_strain_gt_0.3": int(sum(x["edges_strain_gt_0.3"] > 0 for x in m)),
                        "frames_with_tri_area_ratio_lt_0.25": int(sum(x["tri_area_ratio_lt_0.25"] > 0 for x in m)),
                        "frames_with_tri_area_ratio_gt_4": int(sum(x["tri_area_ratio_gt_4"] > 0 for x in m))}}
            a0 = a0chk.get(f"{cid}/{g}")
            r["A0_w159"] = {k: a0[k] for k in ("edge_strain_p99_max", "edge_strain_max", "frames_with_edges_strain_gt_0.3",
                                               "frames_with_tri_area_ratio_lt_0.25", "frames_with_tri_area_ratio_gt_4")} if a0 else None
            for name in ("re_skinned_s0", "re_bound_s0"):
                if (d / f"{name}.json").exists():
                    rj = json.loads((d / f"{name}.json").read_text())
                    r[name] = dict(L9._cmp_npz(d / "inspect.npz", d / f"{name}.npz", ins["bones"], rj["bones"]),
                                   fps=rj["fps"], frame_range=rj["frame_range"], meshes=rj["meshes"], action=rj["action"])
            if (d / "export_s0.json").exists():
                r["export_s0"] = json.loads((d / "export_s0.json").read_text())
            res[f"{cid}/{g}"] = r
            print(cid, g, round(dev, 7), r["A1"]["edge_strain_p99_max"], (r["A0_w159"] or {}).get("edge_strain_p99_max"),
                  {k: r[k]["bone_head_max_dev_m"] for k in ("re_skinned_s0", "re_bound_s0") if k in r}, flush=True)
    (OUT / "check.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("select", "realize", "variants", "evidence", "build", "render", "compose", "check", "remote_prep", "remote_eval"))
    ap.add_argument("--clips", default="")
    a = ap.parse_args()
    {"select": cmd_select, "realize": cmd_realize, "variants": cmd_variants, "evidence": cmd_evidence, "build": cmd_build,
     "render": cmd_render, "compose": cmd_compose, "check": cmd_check, "remote_prep": cmd_remote_prep, "remote_eval": cmd_remote_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
