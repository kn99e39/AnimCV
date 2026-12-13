"""W146B Phase 5: bounded H2 attribution by replaying the frozen WHAM network on frozen tracking results.

No detector, tracker or candidate change: every condition feeds a modified copy of the frozen per-clip
``tracking_results.pth`` (plus the frozen zero-camera ``slam_results.pth``) through the unchanged upstream
``demo.run`` path (demo.yaml, FLIP_EVAL as shipped, no Temporal SMPLify, run_global=False).  ``demo.run`` only reads
the video for fps / size metadata when preprocessed results exist, so a one-frame lossless video holding the clip's
first native frame is supplied as that metadata carrier.

Conditions (target segment = second half of each clip's scored interval):
  full_context       identical replay; must reproduce the frozen output (difference reported)
  truncated_context  each track is cut to start 30 native frames before the target segment; the per-track initial
                     pose is recomputed exactly as upstream does for a track's first frame (HMR2a on the frozen bbox
                     crop of that native frame)
  feature_zero_ood   image features (normal and flipped) zeroed over the target segment: OUT-OF-DISTRIBUTION stress,
                     not an in-distribution input
Scoring of the conditions happens afterwards in ``--score`` mode against the frozen evaluation association.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

CONDITIONS = ("full_context", "truncated_context", "feature_zero_ood")
CONTEXT = 30


def target_segment(clip):
    a0, a1 = clip["scored_interval"]
    mid = a0 + (a1 - a0 + 1) // 2
    first = clip["input_frames"][0]
    return mid - first, a1 - first  # clip-video frame indices (inclusive)


def per_frame_keys(track):
    n = len(track["frame_id"])
    return [k for k, v in track.items() if "init_" not in k and hasattr(v, "__len__") and len(v) == n]


def slice_track(track, keep):
    import torch
    out = {}
    idx = np.flatnonzero(keep)
    for k, v in track.items():
        if k in per_frame_keys(track):
            out[k] = v[torch.as_tensor(idx)] if isinstance(v, torch.Tensor) else np.asarray(v)[idx]
        else:
            out[k] = v
    return out


def replay(args):
    import cv2
    import joblib
    import torch
    import w146a_wham_smoke as w146a
    import w146b_wham_infer as infer

    population = json.loads(args.population.read_text())
    wham, run_dir, out_root = args.wham.resolve(), args.run_dir.resolve(), args.out.resolve()
    freeze = infer_freeze(run_dir, args.freeze_sha256)
    os.chdir(wham)
    sys.path[:0] = [str(wham), str(wham / "third-party/ViTPose")]
    from configs.config import get_cfg_defaults
    import demo
    from lib.models import build_body_model, build_network
    from lib.models.preproc.backbone.utils import process_image
    from lib.models.preproc.extractor import FeatureExtractor

    for name, digest in infer.WEIGHT_SHA.items():
        if infer.sha_file(wham / "checkpoints" / name) != digest:
            raise SystemExit("STOP: WHAM payload identity")
    cfg = get_cfg_defaults()
    cfg.merge_from_file("configs/yamls/demo.yaml")
    cfg.DEVICE = args.device
    demo.args = argparse.Namespace(run_smplify=False)
    smpl = build_body_model(args.device, cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN)
    network = build_network(cfg, smpl).eval()
    extractor = FeatureExtractor(args.device, cfg.FLIP_EVAL)
    log = {"schema": "animcv_w146b_attribution_replay_v1", "flip_eval": bool(cfg.FLIP_EVAL), "clips": {}}
    for clip in population["clips"]:
        cid = clip["clip_id"]
        frozen_dir = run_dir / cid / cid
        if "wham_output.pkl" not in freeze["clips"].get(cid, {}):
            log["clips"][cid] = {"status": "NOT_EVALUABLE_NO_FROZEN_OUTPUT"}
            continue
        tracking = joblib.load(frozen_dir / "tracking_results.pth")
        slam = joblib.load(frozen_dir / "slam_results.pth")
        frozen = joblib.load(frozen_dir / "wham_output.pkl")
        t0, t1 = target_segment(clip)
        first = clip["input_frames"][0]
        seq_images = args.images / clip["sequence"]
        entry = {"target_clip_frames": [t0, t1], "target_native_frames": [first + t0, first + t1], "conditions": {}}
        for cond in CONDITIONS:
            trk = copy.deepcopy(tracking)
            notes = {}
            if cond == "truncated_context":
                for tid in list(trk):
                    f = np.asarray(trk[tid]["frame_id"], int)
                    keep = f >= t0 - CONTEXT
                    if keep.all():
                        notes[str(tid)] = "track starts inside the context window: unchanged"
                        continue
                    if not keep.any():
                        del trk[tid]
                        notes[str(tid)] = "track ends before the context window: removed"
                        continue
                    trk[tid] = slice_track(trk[tid], keep)
                    start = int(trk[tid]["frame_id"][0])
                    img = cv2.imread(str(seq_images / f"image_{first + start:05d}.jpg"))
                    cx, cy, scale = np.asarray(trk[tid]["bbox"][0], float)
                    norm_img, _ = process_image(img[..., ::-1], [cx, cy], scale, 256, 256)
                    norm_img = torch.from_numpy(norm_img).unsqueeze(0).to(args.device)
                    with torch.no_grad():
                        trk = extractor.predict_init(norm_img, trk, tid, flip_eval=False)
                        if cfg.FLIP_EVAL:
                            trk = extractor.predict_init(torch.flip(norm_img, (3,)), trk, tid, flip_eval=True)
                    notes[str(tid)] = f"cut to clip frames >= {start}; init recomputed from native frame {first + start}"
            elif cond == "feature_zero_ood":
                for tid in trk:
                    f = np.asarray(trk[tid]["frame_id"], int)
                    sel = torch.as_tensor(np.flatnonzero((f >= t0) & (f <= t1)))
                    for key in ("features", "flipped_features"):
                        if key in trk[tid] and len(sel):
                            trk[tid][key] = trk[tid][key].clone()
                            trk[tid][key][sel] = 0
                    notes[str(tid)] = f"{len(sel)} target frames with zero features"
            cond_dir = out_root / cond / cid / cid
            cond_dir.mkdir(parents=True, exist_ok=False)
            joblib.dump(trk, cond_dir / "tracking_results.pth")
            joblib.dump(slam, cond_dir / "slam_results.pth")
            carrier = cond_dir.parent / f"{cid}_metadata.mkv"
            frame = cv2.imread(str(seq_images / f"image_{first:05d}.jpg"))
            writer = cv2.VideoWriter(str(carrier), cv2.VideoWriter_fourcc(*"FFV1"), 30.0, (frame.shape[1], frame.shape[0]))
            writer.write(frame)
            writer.release()
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            start_t = time.monotonic()
            demo.run(cfg, str(carrier), str(cond_dir), network, run_global=False, save_pkl=True)
            seconds = time.monotonic() - start_t
            carrier.unlink()
            res = joblib.load(cond_dir / "wham_output.pkl")
            for t in res:  # scratch budget: mesh vertices are not used by any W146B metric
                res[t].pop("verts", None)
            joblib.dump(res, cond_dir / "wham_output.pkl")
            rec = {"seconds": seconds, "notes": notes, "tracks": sorted(int(t) for t in res), "verts_dropped": True}
            if cond == "full_context":
                diffs = [float(np.abs(np.asarray(res[t]["pose"]) - np.asarray(frozen[t]["pose"])).max()) for t in frozen if t in res]
                rec["reproduces_frozen"] = {"tracks_compared": len(diffs), "frozen_tracks": len(frozen),
                                            "max_abs_pose_difference_rad": max(diffs) if diffs else None}
            entry["conditions"][cond] = rec
            print(cid, cond, f"{seconds:.1f}s", flush=True)
        log["clips"][cid] = entry
    (out_root / "attribution_replay.json").write_text(json.dumps(log, indent=1, default=float) + "\n")


def infer_freeze(run_dir, freeze_sha):
    import w146b_evaluate as ev
    return ev.verify_freeze(run_dir, freeze_sha)


def score(args):
    import w146b_core as core
    import w146b_evaluate as ev

    population = json.loads(args.population.read_text())
    ev.verify_freeze(args.run_dir, args.freeze_sha256)
    smpl = ev.Smpl(args.smpl)
    replay_log = json.loads((args.out / "attribution_replay.json").read_text())
    rows_out, report = [], {"schema": "animcv_w146b_attribution_v1", "conditions": list(CONDITIONS),
                            "association": "frozen full-context evaluation association (keypoints unchanged by every condition)",
                            "ood_label": {"feature_zero_ood": "OUT-OF-DISTRIBUTION stress input"}}
    for clip in population["clips"]:
        cid = clip["clip_id"]
        if replay_log["clips"].get(cid, {}).get("status"):
            continue
        ref = core.Reference3DPW(args.raw / "sequenceFiles" / "test" / f"{clip['sequence']}.pkl")
        frozen_states, keypoints = ev.wham_tracks(args.run_dir, clip, smpl)
        assoc = ev.associate(ref, clip, keypoints)
        cond_states = {"frozen": frozen_states}
        for cond in CONDITIONS:
            cond_states[cond], _ = ev.wham_tracks(args.out / cond, clip, smpl)
        lo, hi = replay_log["clips"][cid]["target_native_frames"]
        for r in clip["rows"]:
            f, a = r["frame_index"], r["actor"]
            if not (lo <= f <= hi) or not r["reference_valid"]:
                continue
            A = ref.actors[a]
            G17 = A["g17"][f]
            t = assoc.get(a, {}).get(f)
            row = {"clip_id": cid, "sequence_id": r["sequence_id"], "frame": f, "track": t}
            for name, states in cond_states.items():
                st = states.get(t, {}).get(f) if (t is not None and states) else None
                if st is None:
                    row[name] = None
                    continue
                m = core.row_metrics(st["R_p"], st["R_t"], st["j17"], A["pelvis"][f], core.torso_frames(G17)[0], G17, "WHAM")
                R_world = ref.world_from_camera_pelvis(a, f, st["R_p"])
                row[name] = {k: m[k] for k in ("pelvis_geo", "thorax_geo", "relative_thorax_geo", "mpjpe_mm")}
                row[name]["facing_error_world"] = core.facing_error_world(R_world, A["Rgo"][f])
            rows_out.append(row)
    keys = ("pelvis_geo", "thorax_geo", "relative_thorax_geo", "facing_error_world", "mpjpe_mm")
    report["target_rows"] = len(rows_out)
    report["summary"] = {}
    for name in ("frozen",) + CONDITIONS:
        report["summary"][name] = {k: core.describe([r[name][k] for r in rows_out if r.get(name)]) for k in keys}
    report["paired_vs_frozen"] = {}
    for cond in CONDITIONS:
        report["paired_vs_frozen"][cond] = {}
        for k in keys:
            pr = [(r["sequence_id"], r[cond][k] - r["frozen"][k]) for r in rows_out if r.get(cond) and r.get("frozen")]
            report["paired_vs_frozen"][cond][k] = core.cluster_bootstrap([p[0] for p in pr], [p[1] for p in pr]) if pr else {"n": 0}
    (args.out / "attribution.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    (args.out / "attribution_rows.json").write_text(json.dumps(rows_out, default=float) + "\n")
    print(json.dumps(report["summary"], default=float)[:2000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("replay", "score"), required=True)
    parser.add_argument("--population", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--wham", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--smpl", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    (replay if args.mode == "replay" else score)(args)


if __name__ == "__main__":
    main()
