"""W151 server instrument (vislab70 CPU only; licensed SMPL model and 3DPW never leave the server).

  referenced   A = W150 full (polar) vs B = W151 full_chain on frozen WHAM states (no inference) and on the 3DPW
               reference states of the same rows:
                 groupB    W150 Group B rows (c02, c03, c05, c06; same selection as w150_remote.cmd_groupb)
                 fresh     W150 fresh rows (the evaluated frames of result/w150 fresh_eval)
                 heldout   W146B clips c00, c01, c04, c07, c08 (never used by W150/W151 development): scored-interval
                           frames f % 3 == 1 whose (clip, actor, frame) is NOT a W146B phase-4 row, reference valid,
                           associated to a WHAM track by w146b_evaluate.associate (evaluation-only)
               Per input (WHAM / reference): source-transfer error (rig chain vs the SAME input's SMPL chain).
               Final reference-relative error: rig chain driven by WHAM vs the reference SMPL chain, both in the
               camera frame (v_cam = G0 . M^T . v_arm).  Aggregate JSON only leaves the server.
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
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.backends.wham import WhamBackend  # noqa: E402
from hmr_native.chain import SMPL24_BASERIG_FULL_CHAIN, chain_transfer  # noqa: E402
from hmr_native.profiles import SMPL24_BASERIG_FULL  # noqa: E402
from hmr_native.rotation import vector_angle_deg  # noqa: E402
from hmr_native.skeleton import SMPL24  # noqa: E402
import w150_remote as R5  # noqa: E402
import w151_metrics as MX  # noqa: E402

W146B = R5.W146B
RAW = R5.RAW
HELDOUT = ["c00_downtown_arguing_00", "c01_downtown_cafe_00", "c04_downtown_runForBus_01", "c07_downtown_windowShopping_00", "c08_flat_packBags_00"]
W150_FRESH_ROWS = Path("/ssd/nd/animcv-w150/fresh_eval/rows.npz")
W150_FRESH_STATE = Path("/ssd/nd/animcv-w150/fresh/run/state")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cam(st, A, v_arm):
    """Armature-axes pelvis-relative vectors (T,K,3) -> camera frame: G0 . M^T . v."""
    M = A @ TR.BODY_AXES[st.skeleton.skeleton_id].T
    G = st.arrays["global_rotation"][:, 0] @ M.T[None]
    return np.einsum("tij,tkj->tki", G, v_arm)


def chain_pair(st, rig, A):
    base = TR.transfer(st, rig, A, SMPL24_BASERIG_FULL)
    cand = chain_transfer(st, rig, A, SMPL24_BASERIG_FULL_CHAIN)
    src = MX.source_positions(st, A, base.Q)
    mb = MX.evaluate(st, rig, A, base.values, ref_W=base.W, src_pos=src)
    mc = MX.evaluate(st, rig, A, cand.values, ref_W=base.W, src_pos=src)
    return mb, mc, src, cand


def final_error(st_w, st_g, A, m_w, src_g):
    """Rig chain from WHAM-driven transfer vs reference SMPL chain, camera frame."""
    sidx = [SMPL24.index(j) for j in MX.SRC_CHAIN]
    rp = cam(st_w, A, m_w["_pts"] - m_w["_pts"][:, :1])
    sp = cam(st_g, A, src_g[:, sidx])
    e_pn = vector_angle_deg(rp[:, -1] - rp[:, 0], sp[:, -1] - sp[:, 0])
    rr, _ = MX.resample(rp)
    sr, _ = MX.resample(sp)
    return e_pn, np.sqrt(np.mean(np.sum((rr - sr) ** 2, axis=-1), axis=1))


def evaluate_rows(st_w, st_g, rig, A):
    mbw, mcw, srcw, candw = chain_pair(st_w, rig, A)
    mbg, mcg, srcg, candg = chain_pair(st_g, rig, A)
    out = {}
    for tag, mb, mc in (("wham", mbw, mcw), ("reference", mbg, mcg)):
        for k in ("E_pn", "E_shape", "E_land_spine1", "E_land_spine2", "E_land_spine3", *MX.RELATIONS):
            out[f"{tag}/A/{k}"] = mb[k]
            out[f"{tag}/B/{k}"] = mc[k]
        for b in ("spine_05", "neck_01", "neck_02"):
            out[f"{tag}/B/anchor_{b}_deg"] = mc[f"anchor_{b}_deg"]
        out[f"{tag}/B/thorax_inside"] = (candw if tag == "wham" else candg).chain["thorax_interval_inside_last_segment"].astype(float)
    for tag, m in (("A", mbw), ("B", mcw)):
        e, s = final_error(st_w, st_g, A, m, srcg)
        out[f"final/{tag}/E_pn"] = e
        out[f"final/{tag}/E_shape"] = s
    # reference of the final error: WHAM's own SMPL chain vs the reference chain (no retargeting)
    sidx = [SMPL24.index(j) for j in MX.SRC_CHAIN]
    sw, sg = cam(st_w, A, srcw[:, sidx]), cam(st_g, A, srcg[:, sidx])
    out["final/wham_smpl/E_pn"] = vector_angle_deg(sw[:, -1] - sw[:, 0], sg[:, -1] - sg[:, 0])
    rr, _ = MX.resample(sw)
    gg, _ = MX.resample(sg)
    out["final/wham_smpl/E_shape"] = np.sqrt(np.mean(np.sum((rr - gg) ** 2, axis=-1), axis=1))
    return out


def summarise(arrs):
    return {k: MX.summary(v) for k, v in arrs.items()}


def cmd_referenced(a):
    import joblib
    import w146b_core as core
    import w146b_evaluate as EV
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    smpl = R5.model()
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    _, A = TR.rig_alignment()
    rows = json.loads((W146B / "phase4/rows.json").read_text())
    pop = {c["clip_id"]: c for c in json.loads((W146B / "phase2/w146b_population.json").read_text())["clips"]}
    used = {(r["clip_id"], int(r["sequence_id"].split("actor")[-1]), int(r["frame"])) for r in rows}
    rep = {"schema": "animcv_w151_referenced_v1", "declaration_sha256": a.declaration_sha256, "populations": {}}
    pooled = {}

    def add(pop_name, key, ev):
        rep["populations"].setdefault(pop_name, {"tracks": {}})["tracks"][key] = {"rows": int(len(ev["wham/A/E_pn"])), "metrics": summarise(ev)}
        for k, v in ev.items():
            pooled.setdefault(pop_name, {}).setdefault(k, []).append(v)

    def load_clip(cid):
        clip = pop[cid]
        raw = pickle.load(open(RAW / "sequenceFiles/test" / f"{clip['sequence']}.pkl", "rb"), encoding="latin1")
        ref = core.Reference3DPW(RAW / "sequenceFiles/test" / f"{clip['sequence']}.pkl")
        wout = joblib.load(W146B / "phase3/run" / cid / cid / "wham_output.pkl")
        return clip, raw, ref, wout

    # ---- Group B (W150 rows) ----
    for cid in R5.GROUP_B:
        clip, raw, ref, wout = load_clip(cid)
        sel = [r for r in rows if r["clip_id"] == cid and r["reference_valid"] and r.get("wham_track") is not None]
        by = {}
        for r in sel:
            by.setdefault((int(r["sequence_id"].split("actor")[-1]), int(r["wham_track"])), []).append(int(r["frame"]))
        for (actor, tid), frames in sorted(by.items()):
            st_w = WhamBackend.track_to_state(wout[tid], smpl, frames=sorted(frames), frame_offset=clip["input_frames"][0], source={"clip": cid},
                                              subject={"upstream_track_id": tid}, provenance={"backend": "wham", "frozen": "W146B phase3"})
            st_w.validate()
            st_g = R5.reference_state(raw, ref, actor, st_w.arrays["source_frame"])
            add("groupB", f"{cid}/actor{actor}_track{tid}", evaluate_rows(st_w, st_g, rig, A))
        print(cid, len(sel), flush=True)

    # ---- fresh (W150 fresh rows) ----
    keep = np.load(W150_FRESH_ROWS)["frames"]
    st = S.load(W150_FRESH_STATE)
    seq = "outdoors_fencing_01"
    raw = pickle.load(open(RAW / "sequenceFiles/test" / f"{seq}.pkl", "rb"), encoding="latin1")
    ref = core.Reference3DPW(RAW / "sequenceFiles/test" / f"{seq}.pkl")
    st_w = st.subset(keep)
    st_g = R5.reference_state(raw, ref, 0, keep)
    add("fresh", "fresh/actor0", evaluate_rows(st_w, st_g, rig, A))
    rep["populations"]["fresh"]["state_arrays_sha256"] = json.loads((W150_FRESH_STATE / "state.json").read_text())["arrays_sha256"]
    print("fresh", len(keep), flush=True)

    # ---- held-out (W146B clips unused by W150/W151; frames not in W146B phase-4 rows) ----
    ho = {}
    for cid in HELDOUT:
        clip, raw, ref, wout = load_clip(cid)
        trk = joblib.load(W146B / "phase3/run" / cid / cid / "tracking_results.pth")
        first = clip["input_frames"][0]
        keypoints = {int(t): dict(zip((np.asarray(v["frame_id"], int) + first).tolist(), np.asarray(v["keypoints"], float))) for t, v in trk.items()}
        actors = sorted({int(r["sequence_id"].split("actor")[-1]) for r in rows if r["clip_id"] == cid})
        cl = {"scored_interval": clip["scored_interval"], "rows": [{"actor": x} for x in actors]}
        assoc = EV.associate(ref, cl, keypoints)
        lo, hi = clip["scored_interval"]
        by, overlap = {}, 0
        for actor in actors:
            for f in range(lo, hi + 1):
                if f % 3 != 1:
                    continue
                if (cid, actor, f) in used:
                    overlap += 1
                    continue
                tid = assoc[actor].get(f)
                if tid is None or not bool(ref.actors[actor]["valid"][f]) or tid not in wout:
                    continue
                by.setdefault((actor, int(tid)), []).append(f)
        n = 0
        for (actor, tid), frames in sorted(by.items()):
            st_w = WhamBackend.track_to_state(wout[tid], smpl, frames=sorted(frames), frame_offset=first, source={"clip": cid},
                                              subject={"upstream_track_id": tid}, provenance={"backend": "wham", "frozen": "W146B phase3"})
            st_w.validate()
            fr = st_w.arrays["source_frame"]
            assert not any((cid, actor, int(f)) in used for f in fr)
            st_g = R5.reference_state(raw, ref, actor, fr)
            add("heldout", f"{cid}/actor{actor}_track{tid}", evaluate_rows(st_w, st_g, rig, A))
            n += len(fr)
        ho[cid] = {"actors": actors, "rows": n, "skipped_as_phase4_rows": overlap}
        print(cid, n, flush=True)
    rep["heldout_selection"] = ho
    rep["pooled"] = {p: {k: MX.summary(np.concatenate(v)) for k, v in d.items()} for p, d in pooled.items()}
    allp = {}
    for d in pooled.values():
        for k, v in d.items():
            allp.setdefault(k, []).extend(v)
    rep["pooled"]["all"] = {k: MX.summary(np.concatenate(v)) for k, v in allp.items()}
    rep["inputs"] = {"rows_json_sha256": sha(W146B / "phase4/rows.json"), "population_sha256": sha(W146B / "phase2/w146b_population.json"),
                     "fresh_rows_sha256": sha(W150_FRESH_ROWS)}
    (out / "referenced.json").write_text(json.dumps(rep, indent=1, default=float))
    show = {p: {k: round(v["median"], 3) for k, v in d.items() if k.split("/")[-1] in ("E_pn", "E_shape")} for p, d in rep["pooled"].items()}
    print(json.dumps(show, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("referenced",))
    ap.add_argument("--out", required=True)
    ap.add_argument("--declaration-sha256", required=True)
    a = ap.parse_args()
    cmd_referenced(a)


if __name__ == "__main__":
    main()
