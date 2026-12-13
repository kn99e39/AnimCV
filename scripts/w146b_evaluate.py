"""W146B Phase 4: independent anatomical orientation validation of frozen S0, HMR 2.0b and WHAM.

Order of operations (enforced):
  1. the WHAM freeze manifest and every frozen output must match their recorded SHA-256 before anything is scored;
  2. WHAM tracks are associated with 3DPW actors only now (evaluation-only reference projection, after freezing);
  3. all three sources are scored on identical declared rows against the 3DPW SMPL reference.
Historical S0 (W93 joint frames, `A_S0` decoder pelvis) and HMR 2.0b (W97 single-frame crop prediction) are read
from their pinned frozen files; nothing is re-inferred.  Gates come from the frozen W146B declaration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w146b_core as core  # noqa: E402
from motion.torso_frame import geodesic_degrees, torso_frames  # noqa: E402

PINS = {"hmr": "fc5d330565205f4792cd3641671633decbab4e24d70522d4dd85f045d87a7003",
        "s0_test": "4357c7bdb46d81e7712269b08c45f39452d7a46e697a0c26fdb70d65fe1f4996",
        "bank_json": "6fe13cdc91e1fdec8defd647b230cf688fa514a2799956ed40e7f805b13e0fe5",
        "bank_npz": "909090f7aa78f3c25f56fbd335eb5b2521f87c06e92d59a28010b0b28ba6b79e",
        "smpl": "98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42"}
MODELS = ("S0", "HMR", "WHAM")
PRIMARY = ("pelvis_geo", "thorax_geo", "relative_thorax_geo")
SECONDARY = ("pelvis_up", "pelvis_fwd", "joint_pelvis_frame_geo", "mpjpe_mm", "pa_mpjpe_mm") + tuple(f"limb_{k}" for k in core.LIMBS17)
PELVIS_DEF = {"S0": "W93 hips-around-trunk-axis decoder frame of S0 joints (A_S0); NOT an SMPL pelvis: cross-definition vs the SMPL reference",
              "HMR": "SMPL global_orient in the HMR 2.0b crop camera (W98 P), no crop-ray correction",
              "WHAM": "SMPL root rotation in WHAM's camera-local frame (nominal intrinsics)"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_freeze(run_dir, freeze_sha):
    manifest = run_dir / "freeze_manifest.json"
    if sha(manifest) != freeze_sha:
        raise SystemExit("STOP: the WHAM freeze manifest differs from the identity recorded before scoring")
    freeze = json.loads(manifest.read_text())
    for clip, entry in freeze["clips"].items():
        for name in ("wham_output.pkl", "tracking_results.pth"):
            if name in entry and sha(run_dir / clip / clip / name) != entry[name]:
                raise SystemExit(f"STOP: frozen WHAM output changed after freezing: {clip}/{name}")
    return freeze


class Smpl:
    def __init__(self, path):
        import torch
        from smplx import SMPL
        if sha(path) != PINS["smpl"]:
            raise SystemExit("STOP: SMPL neutral model identity")
        self.torch, self.model = torch, SMPL(str(path), gender="neutral", create_transl=False).eval()

    def joints24(self, pose, betas):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(pose), 128):
                p, b = pose[i:i + 128], betas[i:i + 128]
                r = self.model(global_orient=self.torch.as_tensor(p[:, :3], dtype=self.torch.float32),
                               body_pose=self.torch.as_tensor(p[:, 3:], dtype=self.torch.float32),
                               betas=self.torch.as_tensor(b, dtype=self.torch.float32))
                out.append(r.joints[:, :24].numpy())
        return np.concatenate(out) if out else np.zeros((0, 24, 3))


def wham_tracks(run_dir, clip, smpl):
    """Frozen WHAM tracks of one clip -> {track: {native_frame: state}} plus raw COCO keypoints for association."""
    base = run_dir / clip["clip_id"] / clip["clip_id"]
    if not (base / "wham_output.pkl").exists():
        return None, None
    out, trk = joblib.load(base / "wham_output.pkl"), joblib.load(base / "tracking_results.pth")
    first = clip["input_frames"][0]
    states, keypoints = {}, {}
    for tid, track in out.items():
        frames = np.asarray(track["frame_ids"], int) + first
        pose, betas = np.asarray(track["pose"], float), np.asarray(track["betas"], float)
        j24 = smpl.joints24(pose, betas)
        R_root = core.rotvec_to_matrix(pose[:, :3])
        st = {}
        for k, f in enumerate(frames):
            j17 = core.smpl24_to_canonical17(j24[k])
            st[int(f)] = {"R_p": core.pelvis_from_root(R_root[k]), "R_t": torso_frames(j17)[0], "j17": j17}
        states[int(tid)] = st
        kf = np.asarray(trk[tid]["frame_id"], int) + first
        keypoints[int(tid)] = dict(zip(kf.tolist(), np.asarray(trk[tid]["keypoints"], float)))
    return states, keypoints


def associate(ref, clip, keypoints):
    """Per native frame of the scored interval: actor -> WHAM track (evaluation-only, after freezing)."""
    a0, a1 = clip["scored_interval"]
    actors = sorted({r["actor"] for r in clip["rows"]})
    out = {a: {} for a in actors}
    for f in range(a0, a1 + 1):
        tracks = sorted(t for t, kp in keypoints.items() if f in kp)
        live = [a for a in actors if f < ref.frames(a) and ref.actors[a]["valid"][f]]
        if not tracks or not live:
            for a in actors:
                out[a][f] = None
            continue
        cost = np.full((len(live), len(tracks)), np.inf)
        for i, a in enumerate(live):
            uv, z = ref.project(a, f)
            okj = np.isfinite(uv).all(axis=1) & (z > 0)
            for j, t in enumerate(tracks):
                cost[i, j] = core.association_cost(uv, okj, keypoints[t][f])
        pairs = core.assign(cost)
        for a in actors:
            out[a][f] = None
        for i, j in pairs.items():
            out[live[i]][f] = tracks[j]
    return out


def unwrap_rows(yaws, frames, max_gap=10):
    """Continuous yaw across consecutive available rows (NaN breaks continuity)."""
    out, prev = np.full(len(yaws), np.nan), None
    for k, (y, f) in enumerate(zip(yaws, frames)):
        if y is None or not np.isfinite(y):
            prev = None
            continue
        if prev is None or f - prev[1] > max_gap:
            out[k] = y
        else:
            out[k] = prev[0] + ((y - prev[2] + 180.0) % 360.0 - 180.0)
        prev = (out[k], f, y)
    return out


def summarize(rows, model, keys):
    return {k: core.describe([r["m"][model].get(k) for r in rows if r["m"].get(model)]) for k in keys}


def paired(rows, a, b, keys):
    out = {}
    for k in keys:
        pr = [(r["sequence_id"], r["m"][b][k] - r["m"][a][k]) for r in rows
              if r["m"].get(a) and r["m"].get(b) and r["m"][a].get(k) is not None and r["m"][b].get(k) is not None]
        if pr:
            res = core.cluster_bootstrap([p[0] for p in pr], [p[1] for p in pr])
            res[a] = float(np.mean([r["m"][a][k] for r in rows if r["m"].get(a) and r["m"][a].get(k) is not None and r["m"].get(b) and r["m"][b].get(k) is not None]))
            res[b] = res[a] + res["mean"]
            out[k] = res
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("population", "declaration", "run_dir", "raw", "hmr", "s0_test", "bank_json", "bank_npz", "smpl", "out"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    declaration = json.loads(args.declaration.read_text())
    if sha(args.population) != declaration["population"]["sha256"]:
        raise SystemExit("STOP: population differs from the declaration")
    for key, path in (("hmr", args.hmr), ("s0_test", args.s0_test), ("bank_json", args.bank_json), ("bank_npz", args.bank_npz)):
        if sha(path) != PINS[key]:
            raise SystemExit(f"STOP: frozen historical input changed: {path}")
    freeze = verify_freeze(args.run_dir, args.freeze_sha256)
    population = json.loads(args.population.read_text())
    bank = json.loads(args.bank_json.read_text())["samples"]
    test_positions = [i for i, s in enumerate(bank) if s["split"] == "test"]
    s0_row = {p: k for k, p in enumerate(test_positions)}
    s0 = np.load(args.s0_test)
    input_valid = np.load(args.bank_npz)["input_valid"]
    hmr = np.load(args.hmr)
    hmr_index = {(str(pp), int(bp)): i for i, (pp, bp) in enumerate(zip(hmr["population"], hmr["index"][0]))}
    smpl = Smpl(args.smpl)
    refs, rows, identity, clip_status = {}, [], {}, {}
    for clip in population["clips"]:
        seq = clip["sequence"]
        refs.setdefault(seq, core.Reference3DPW(args.raw / "sequenceFiles" / "test" / f"{seq}.pkl"))
        ref = refs[seq]
        exe = args.run_dir / clip["clip_id"] / "execution.json"
        clip_status[clip["clip_id"]] = json.loads(exe.read_text())["status"] if exe.exists() else "NOT_RUN"
        states, keypoints = wham_tracks(args.run_dir, clip, smpl)
        assoc = associate(ref, clip, keypoints) if keypoints else {}
        for a in sorted({r["actor"] for r in clip["rows"]}):
            a0, a1 = clip["scored_interval"]
            native = [(f, assoc.get(a, {}).get(f)) for f in range(a0, a1 + 1) if f < ref.frames(a) and ref.actors[a]["valid"][f]]
            identity[f"{clip['clip_id']}:actor{a}"] = {"native_rate": core.identity_accounting(native)}
        for r in clip["rows"]:
            p, a, f = r["bank_position"], r["actor"], r["frame_index"]
            s = bank[p]
            if (s["sequence_id"], s["frame_index"], s["split"]) != (r["sequence_id"], f, "test"):
                raise SystemExit(f"STOP: population row {p} does not pair with the bank sample")
            A = ref.actors[a]
            row = {"clip_id": clip["clip_id"], "sequence_id": r["sequence_id"], "bank_position": p, "frame": f,
                   "cohorts": r["cohorts"], "reference_valid": bool(r["reference_valid"]), "m": {}, "state": {}}
            if row["reference_valid"]:
                G17 = A["g17"][f]
                ref_state = {"R_p": A["pelvis"][f], "R_t": torso_frames(G17)[0], "j17": G17}
                row["ref"] = ref_state
                # S0: W93 joint frames of the frozen S0 joints (A_S0); W93 validity rule; yaw-only fallback not reproduced
                js = np.asarray(s0[s0_row[p]], float)
                Rts, Rps = torso_frames(js)
                if Rts is not None and Rps is not None and bool(input_valid[p][[1, 4, 11, 14]].all()):
                    row["state"]["S0"] = {"R_p": Rps, "R_t": Rts, "j17": js - js[0]}
                i = hmr_index.get(("3dpw_test", p))
                if i is not None and hmr["valid"][i]:
                    j17 = core.smpl24_to_canonical17(hmr["joints24"][i])
                    row["state"]["HMR"] = {"R_p": core.pelvis_from_root(hmr["global_orient"][i]), "R_t": torso_frames(j17)[0], "j17": j17}
                t = assoc.get(a, {}).get(f) if states else None
                row["wham_track"] = t
                if t is not None and f in states[t]:
                    row["state"]["WHAM"] = states[t][f]
                for m, st in row["state"].items():
                    row["m"][m] = core.row_metrics(st["R_p"], st["R_t"], st["j17"], ref_state["R_p"], ref_state["R_t"], G17, PELVIS_DEF[m])
                    row["state"][m]["R_world"] = ref.world_from_camera_pelvis(a, f, st["R_p"])
                    row["m"][m]["facing_error_world"] = core.facing_error_world(row["state"][m]["R_world"], A["Rgo"][f])
                row["ref"]["R_world"] = A["Rgo"][f]
            rows.append(row)
    valid_rows = [r for r in rows if r["reference_valid"]]
    common = [r for r in valid_rows if all(r["m"].get(m) and all(r["m"][m].get(k) is not None for k in PRIMARY) for m in MODELS)]
    report = {"schema": "animcv_w146b_evaluation_v1", "regime": "benchmark_detector_observation (S0, HMR 2.0b crop) / "
              "candidate RGB detector+ViTPose (WHAM); 3DPW TEST SMPL fitted reference",
              "freeze_manifest_sha256": args.freeze_sha256, "population_sha256": declaration["population"]["sha256"],
              "pelvis_definitions": PELVIS_DEF, "clip_status": clip_status,
              "coverage": {"scored_rows": len(rows), "reference_valid_rows": len(valid_rows),
                           **{m: sum(1 for r in valid_rows if r["m"].get(m)) for m in MODELS},
                           "all_model_common_rows": len(common),
                           "wham_unassociated_rows": sum(1 for r in valid_rows if r.get("wham_track") is None)},
              "identity": identity}
    report["own_valid"] = {m: summarize(valid_rows, m, PRIMARY + SECONDARY + ("facing_error_world",)) for m in MODELS}
    report["common_valid"] = {m: summarize(common, m, PRIMARY + SECONDARY + ("facing_error_world",)) for m in MODELS}
    report["paired_common"] = {f"{b}_minus_{a}": paired(common, a, b, PRIMARY + SECONDARY + ("facing_error_world",))
                               for a, b in (("S0", "WHAM"), ("HMR", "WHAM"), ("S0", "HMR"))}
    report["per_sequence_actor"] = {}
    for sid in sorted({r["sequence_id"] for r in common}):
        sr = [r for r in common if r["sequence_id"] == sid]
        report["per_sequence_actor"][sid] = {"rows": len(sr), **{m: {k: float(np.mean([r["m"][m][k] for r in sr])) for k in PRIMARY} for m in MODELS}}
    report["cohorts"] = {}
    for c in core.COHORTS:
        cr = [r for r in common if c in r["cohorts"]]
        report["cohorts"][c] = {"rows": len(cr), "sequence_actors": len({r["sequence_id"] for r in cr}),
                                "descriptive_only": bool(len(cr) < 30 or len({r["sequence_id"] for r in cr}) < 2),
                                **({m: summarize(cr, m, PRIMARY) for m in MODELS} if cr else {}),
                                **({"WHAM_minus_S0": paired(cr, "S0", "WHAM", PRIMARY), "WHAM_minus_HMR": paired(cr, "HMR", "WHAM", PRIMARY)} if len(cr) >= 20 else {})}
    # temporal / branch / turn / occlusion-recovery accounting per sequence-actor, on each model's own rows
    temporal = {m: defaultdict(list) for m in MODELS}
    turns = {m: [] for m in MODELS}
    by_actor = defaultdict(list)
    for r in valid_rows:
        by_actor[(r["clip_id"], r["sequence_id"])].append(r)
    occl_tags = {m: defaultdict(list) for m in MODELS}
    for key, rs in by_actor.items():
        rs.sort(key=lambda r: r["frame"])
        frames = [r["frame"] for r in rs]
        ref_p = [r["ref"]["R_p"] for r in rs]
        ref_t = [r["ref"]["R_t"] for r in rs]
        ref_yaw = unwrap_rows([float(core.world_yaw(r["ref"]["R_world"])) for r in rs], frames)
        occluded = [("partial_occlusion" in r["cohorts"]) for r in rs]
        after = [False] * len(rs)
        for k in range(len(rs)):
            if not occluded[k] and any(occluded[q] and 0 < frames[k] - frames[q] <= 30 for q in range(k)):
                after[k] = True
        for m in MODELS:
            cp = [r["state"].get(m, {}).get("R_p") for r in rs]
            ct = [r["state"].get(m, {}).get("R_t") for r in rs]
            temporal[m]["false_pelvis_rotations"] += core.false_large_rotations(cp, ref_p, frames)
            temporal[m]["false_thorax_rotations"] += core.false_large_rotations(ct, ref_t, frames)
            temporal[m]["pelvis_increment_error"] += core.increment_errors(cp, ref_p, frames)
            temporal[m]["thorax_increment_error"] += core.increment_errors(ct, ref_t, frames)
            fe = [r["m"][m]["facing_error_world"] if r["m"].get(m) else np.nan for r in rs]
            br = core.persistent_branches(fe, frames)
            temporal[m]["persistent_branch_events"] += [{"actor": key[1], **e} for e in br["events"]]
            temporal[m]["persistent_branch_rows"].append(br["rows"])
            cy = unwrap_rows([float(core.world_yaw(r["state"][m]["R_world"])) if m in r["state"] else None for r in rs], frames)
            for ev in core.turn_events(ref_yaw, frames):
                res = core.turn_recovery(cy, ref_yaw, frames, ev)
                turns[m].append({"actor": key[1], "frames": [frames[ev[0]], frames[ev[1]]], **(res or {"unavailable": True})})
            for r, o, af in zip(rs, occluded, after):
                if r["m"].get(m) and r["m"][m].get("pelvis_geo") is not None:
                    grp = "occluded" if o else ("after_occlusion_30f" if af else "other")
                    occl_tags[m][grp].append((r["m"][m]["pelvis_geo"], r["m"][m].get("thorax_geo")))
    report["temporal"] = {}
    for m in MODELS:
        t = temporal[m]
        tm = [x for x in turns[m] if not x.get("unavailable")]
        report["temporal"][m] = {
            "false_pelvis_rotation_events": len(t["false_pelvis_rotations"]), "false_thorax_rotation_events": len(t["false_thorax_rotations"]),
            "false_pelvis_rotation_examples": t["false_pelvis_rotations"][:20],
            "pelvis_increment_error": core.describe(t["pelvis_increment_error"]), "thorax_increment_error": core.describe(t["thorax_increment_error"]),
            "persistent_wrong_facing_events": len(t["persistent_branch_events"]), "persistent_wrong_facing_rows": int(sum(t["persistent_branch_rows"])),
            "persistent_wrong_facing_examples": t["persistent_branch_events"][:20],
            "reference_turn_events": len(turns[m]), "turn_events_evaluable": len(tm),
            "turns_preserved": sum(x["preserved"] for x in tm),
            "turn_recovered_fraction": core.describe([x["recovered_fraction"] for x in tm]),
            "turn_end_facing_error": core.describe([x["end_facing_error_deg"] for x in tm]),
            "turn_lag_native_frames": core.describe([x["lag_native_frames"] for x in tm]),
            "turns_half_change_not_reached": sum(x["lag_native_frames"] is None for x in tm), "turns": turns[m],
            "occlusion": {g: {"rows": len(v), "pelvis_geo": core.describe([x[0] for x in v]), "thorax_geo": core.describe([x[1] for x in v])}
                          for g, v in occl_tags[m].items()}}
    report["gates"] = evaluate_gates(report, declaration)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    per_row = [{k: r[k] for k in ("clip_id", "sequence_id", "bank_position", "frame", "cohorts", "reference_valid")} |
               {"wham_track": r.get("wham_track"), "m": r["m"]} for r in rows]
    (args.out / "rows.json").write_text(json.dumps(per_row, default=float) + "\n")
    print(json.dumps(report["coverage"]), json.dumps(report["gates"]["summary"]))


def evaluate_gates(report, declaration):
    g = declaration["gates"]
    cov = report["coverage"]
    out = {}
    wham_cov = cov["WHAM"] / max(cov["reference_valid_rows"], 1)
    for x in ("S0", "HMR"):
        pc = report["paired_common"][f"WHAM_minus_{x}"]
        tw, tx = report["temporal"]["WHAM"], report["temporal"][x]
        res = {"coverage_fraction": wham_cov, "common_rows": cov["all_model_common_rows"]}
        if cov["all_model_common_rows"] < g["min_common_rows"] or wham_cov < g["not_evaluable_below_coverage"]:
            out[x] = {**res, "verdict": "NOT EVALUABLE"}
            continue
        ci = lambda k: pc.get(k, {}).get("ci95", [np.inf, np.inf])  # noqa: E731
        res["G1_pelvis_improves"] = ci("pelvis_geo")[1] < 0 and (x != "S0" or ci("joint_pelvis_frame_geo")[1] < 0)
        res["G2_thorax_improves"] = ci("thorax_geo")[1] < 0
        res["G3_relative_thorax"] = "IMPROVES" if ci("relative_thorax_geo")[1] < 0 else (
            "NON_INFERIOR" if ci("relative_thorax_geo")[1] < g["relative_thorax_non_inferiority_deg"] else "WORSE_OR_UNRESOLVED")
        cw, cx = report["common_valid"]["WHAM"]["pelvis_geo"], report["common_valid"][x]["pelvis_geo"]
        res["G4_tails"] = bool(cw["p95"] <= cx["p95"] and tw["persistent_wrong_facing_rows"] <= tx["persistent_wrong_facing_rows"]
                               and tw["false_pelvis_rotation_events"] <= tx["false_pelvis_rotation_events"])
        fw = tw["turns_preserved"] / max(tw["turn_events_evaluable"], 1)
        fx = tx["turns_preserved"] / max(tx["turn_events_evaluable"], 1)
        res["turn_preserved_fraction"] = {"WHAM": fw, x: fx, "events": tw["reference_turn_events"]}
        res["G5_turns"] = bool(tw["turn_events_evaluable"] > 0 and fw >= g["turn_preserved_min_fraction"] and fw >= fx)
        res["G6_coverage"] = wham_cov >= g["coverage_min_fraction"]
        core_pass = res["G1_pelvis_improves"] and res["G2_thorax_improves"] and res["G4_tails"] and res["G5_turns"] and res["G6_coverage"] \
            and res["G3_relative_thorax"] != "WORSE_OR_UNRESOLVED"
        worse = pc.get("pelvis_geo", {}).get("ci95", [0, 0])[0] > 0
        res["verdict"] = "PASS" if core_pass else ("FAIL" if (worse or not res["G1_pelvis_improves"]) else "PARTIAL")
        out[x] = res
    s0v, hv = out["S0"]["verdict"], out["HMR"]["verdict"]
    h1 = "PASS" if (s0v, hv) == ("PASS", "PASS") else ("NOT EVALUABLE" if "NOT EVALUABLE" in (s0v, hv) else
                                                       ("FAIL" if (s0v, hv) == ("FAIL", "FAIL") else "PARTIAL"))
    pel_hmr = report["paired_common"]["WHAM_minus_HMR"].get("pelvis_geo", {}).get("ci95", [np.inf, np.inf])[1]
    eligible = s0v == "PASS" and pel_hmr < g["action_b_hmr_pelvis_non_inferiority_deg"]
    out["summary"] = {"H1_vs_S0": s0v, "H1_vs_HMR": hv, "H1": h1, "action_b_eligible": bool(eligible)}
    return out


if __name__ == "__main__":
    main()
