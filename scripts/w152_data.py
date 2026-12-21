"""W152 Phases 0-2 on vislab70 (WHAM env, python 3.9).  Licensed SMPL, 3DPW and every derived array stay on the server.

  plan    deterministic populations + inference windows (metadata only: sequence names, lengths, official splits).
  wham    frozen WHAM (W146A condition, ``w146b_wham_infer`` per-clip procedure unchanged) on the planned windows,
          EVAL first, then VAL_SELECT, then TRAIN_ADAPT, under a cumulative-seconds cap (clips not started when the
          cap is reached are recorded NOT_RUN; no other selection).
  build   paired arrays per (clip, reference actor, WHAM track): WHAM hypothesis (camera-frame root + SMPL locals,
          shaped rest offsets), 3DPW reference (camera-frame root + locals, reference rest offsets, root-relative
          joints), person crop (WHAM bbox), WHAM HMR2 image feature, ViTPose keypoints, validity masks.
  hist    the same arrays for HIST_DEV from EXISTING frozen WHAM outputs (W146B Group B, W150 fresh); no inference.

Association of reference actors to WHAM tracks is evaluation-side bookkeeping (``w146b_evaluate.associate``); it is
also what pairs a training hypothesis with its supervision.  It never feeds a model input.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import w152_geometry as GEO  # noqa: E402

RAW = Path("/ssd/nd/animcv-data/datasets/3dpw")
W146B = Path("/ssd/nd/animcv-w146b.BUyoeMHV")
W148_POP = Path("/ssd/nd/animcv-w148/dataset/population.json")
W150_FRESH = Path("/ssd/nd/animcv-w150/fresh/run/native/outdoors_fencing_01_f0000-0449")
SEED = 152
LEN_ADAPT, LEN_EVAL = 100, 150
CROP = 256
GROUP_B = ["c02_downtown_rampAndStairs_00", "c03_downtown_runForBus_00", "c05_downtown_sitOnStairs_00", "c06_downtown_walking_00"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seq_meta(split):
    out = {}
    for f in sorted(os.listdir(RAW / "sequenceFiles" / split)):
        r = pickle.load(open(RAW / "sequenceFiles" / split / f, "rb"), encoding="latin1")
        out[r["sequence"]] = {"split": split, "frames": int(len(r["poses"][0])), "actors": int(len(r["poses"]))}
    return out


def centred(n, length):
    first = max(0, n // 2 - length // 2)
    return [first, min(n, first + length) - 1]


# ------------------------------------------------------------------------------------------------------- plan ---
def cmd_plan(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    meta = {**seq_meta("train"), **seq_meta("validation"), **seq_meta("test")}
    rng = np.random.default_rng(SEED)
    val = sorted(k for k, v in meta.items() if v["split"] == "validation")
    perm = [val[i] for i in rng.permutation(len(val))]
    adapt_val, select = sorted(perm[:6]), sorted(perm[6:])
    w148 = json.loads(W148_POP.read_text())
    new = sorted(s for s in w148["new_sequences"] if s != "outdoors_fencing_01")
    fresh = sorted(new[i] for i in rng.choice(len(new), size=6, replace=False))
    train = sorted(k for k, v in meta.items() if v["split"] == "train")
    order_train = [train[i] for i in rng.permutation(len(train))] + [adapt_val[i] for i in rng.permutation(len(adapt_val))]
    clips = []
    for role, seqs, length in (("EVAL_FRESH", fresh, LEN_EVAL), ("VAL_SELECT", select, LEN_ADAPT), ("TRAIN_ADAPT", order_train, LEN_ADAPT)):
        for s in seqs:
            clips.append({"clip_id": f"{role[:2].lower()}_{s}", "sequence": s, "input_frames": centred(meta[s]["frames"], length), "role": role,
                          "official_split": meta[s]["split"]})
    plan = {"schema": "animcv_w146b_wham_plan_v1", "fps": 30.0, "clips": [{k: c[k] for k in ("clip_id", "sequence", "input_frames")} for c in clips]}
    (out / "wham_plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    pop = {"schema": "animcv_w152_population_v1", "seed": SEED, "rule": {
        "TRAIN_ADAPT": "all 24 official 3DPW TRAIN sequences + 6 of 12 VALIDATION sequences (seeded permutation, first 6)",
        "VAL_SELECT": "the other 6 VALIDATION sequences; checkpoint selection only",
        "EVAL_FRESH": "6 of the 14 W148-NEW TEST sequences other than outdoors_fencing_01 (seeded choice); official evaluation",
        "HIST_DEV": "existing frozen WHAM outputs: W146B Group B clips + W150 fresh outdoors_fencing_01; reported separately",
        "windows": f"one centred window per sequence: {LEN_ADAPT} frames (TRAIN_ADAPT, VAL_SELECT), {LEN_EVAL} frames (EVAL_FRESH)",
        "wham_order": "EVAL_FRESH, VAL_SELECT, TRAIN_ADAPT (seeded order); cumulative WHAM-seconds cap; clips not started are NOT_RUN"},
        "clips": clips, "hist_dev": {"w146b_group_b": GROUP_B, "w150_fresh": "outdoors_fencing_01 [0, 449]"},
        "disclosure": {
            "wham_training": "the frozen WHAM release (wham_vit_bedlam_w_3dpw.pth.tar) was trained with 3DPW TRAIN; WHAM errors on TRAIN sequences are not authentic held-out errors",
            "eval_fresh_history": "EVAL_FRESH sequences were probed by the frozen VLM in W148 (~7 targets each, no WHAM reconstruction outcome); no 3DPW TEST sequence is completely untouched",
            "hist_dev_history": "HIST_DEV WHAM outcomes were examined in W146B/W150"},
        "sequence_meta": meta}
    (out / "population.json").write_text(json.dumps(pop, indent=1) + "\n")
    print(json.dumps({"fresh": fresh, "select": select, "adapt_val": adapt_val, "clips": len(clips),
                      "plan_sha256": sha(out / "wham_plan.json"), "population_sha256": sha(out / "population.json")}, indent=1))


# ------------------------------------------------------------------------------------------------------- wham ---
def cmd_wham(a):
    import joblib
    import torch
    import w146a_wham_smoke as w146a
    import w146b_wham_infer as INF
    plan_path, output, wham, images = (Path(p).resolve() for p in (a.plan, a.out, a.wham, RAW / "imageFiles"))
    if sha(plan_path) != a.plan_sha256:
        raise SystemExit("STOP: plan identity")
    plan = INF.load_plan(plan_path)
    for n, s in INF.WEIGHT_SHA.items():
        if sha(wham / "checkpoints" / n) != s:
            raise SystemExit("STOP: WHAM payload identity")
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(wham)
    sys.path[:0] = [str(wham), str(wham / "third-party/ViTPose")]
    loads, records = [], []
    w146a.audit_loaders({(wham / "checkpoints" / n).resolve(): n for n in INF.WEIGHT_SHA}, records, loads)
    used, log = 0.0, []
    t_job = time.monotonic()
    for clip in plan["clips"]:
        out = output / clip["clip_id"]
        if (out / "execution.json").exists():
            used += json.loads((out / "execution.json").read_text())["seconds"]
            continue
        if used >= a.cap_s:
            log.append({"clip_id": clip["clip_id"], "status": "NOT_RUN", "reason": f"cumulative WHAM seconds {used:.0f} >= cap {a.cap_s}"})
            continue
        out.mkdir()
        first, last = clip["input_frames"]
        video = out / f"{clip['clip_id']}.mkv"
        identity = INF.build_clip_video(images / clip["sequence"], first, last, video)
        n_loads, n_records = len(loads), len(records)
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        status, error, tracks = "RUN", None, []
        try:
            result_dir = w146a.run_upstream(video, out, "cuda")
            elapsed = time.monotonic() - start
            if not set(INF.WEIGHT_SHA).issubset(loads[n_loads:]):
                raise RuntimeError("pretrained load audit incomplete")
            try:
                tracks = w146a.summarize_tracks(joblib.load(result_dir / "wham_output.pkl"), joblib.load(result_dir / "tracking_results.pth"))
                status = "PASS"
            except RuntimeError as exc:
                status, error = "NO_VALID_TRACK", str(exc)
        except Exception as exc:
            elapsed, status, error = time.monotonic() - start, "FAILED", f"{type(exc).__name__}: {exc}"
        for track in tracks:
            track["native_frames"] = [first + f for f in track.pop("frames")]
        rec = {"clip_id": clip["clip_id"], "sequence": clip["sequence"], "input_frames": [first, last], "status": status, "error": error,
               "device": torch.cuda.get_device_name(0), "seconds": elapsed, "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
               "loaded": loads[n_loads:], "tracks": tracks, "input_identity": {k: v for k, v in identity.items() if not k.endswith("sha256")},
               "jpeg_sha256_digest": hashlib.sha256("".join(identity["jpeg_sha256"]).encode()).hexdigest()}
        video.unlink()
        (out / "execution.json").write_text(json.dumps(rec, indent=1) + "\n")
        used += elapsed
        print(clip["clip_id"], status, f"{elapsed:.1f}s", len(tracks), "tracks", f"cum {used:.0f}s", flush=True)
    manifest = {"schema": "animcv_w152_wham_freeze_v1", "plan_sha256": a.plan_sha256, "cap_s": a.cap_s, "cumulative_wham_s": used,
                "job_wall_s": time.monotonic() - t_job, "not_run": log, "clips": {}}
    for clip in plan["clips"]:
        out = output / clip["clip_id"]
        e = {"status": "NOT_RUN"}
        if (out / "execution.json").exists():
            e = {"execution_sha256": sha(out / "execution.json"), "status": json.loads((out / "execution.json").read_text())["status"]}
            for n in ("wham_output.pkl", "tracking_results.pth"):
                if (out / clip["clip_id"] / n).exists():
                    e[n] = sha(out / clip["clip_id"] / n)
        manifest["clips"][clip["clip_id"]] = e
    (output / "freeze_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"cumulative_wham_s": used, "not_run": len(log)}))


# ------------------------------------------------------------------------------------------------------ build ---
def crop_image(img, bbox, size=CROP):
    """Square crop (side = 200 * scale, WHAM bbox convention) resampled to size x size; outside-image pixels = 0."""
    import cv2
    cx, cy, s = [float(v) for v in bbox]
    side = 200.0 * s
    x0, y0 = cx - side / 2, cy - side / 2
    M = np.array([[size / side, 0, -x0 * size / side], [0, size / side, -y0 * size / side]], np.float32)
    out = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_AREA if side > size else cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    h, w = img.shape[:2]
    inside = max(0.0, min(cx + side / 2, w) - max(x0, 0)) * max(0.0, min(cy + side / 2, h) - max(y0, 0)) / (side * side)
    return out, inside


def pair_arrays(raw, ref, actor, track, trk, first, T, smpl, seq_dir):
    """All per-frame arrays of one (reference actor, WHAM track) pair over the clip [first, first + T)."""
    import cv2
    from hmr_native.backends.wham import WhamBackend
    import w150_remote as W150
    fr_w = np.asarray(track["frame_ids"], int) + first
    native = np.arange(first, first + T)
    st_w = WhamBackend.track_to_state(track, smpl, frames=fr_w, frame_offset=first)
    st_w.validate()
    pos = {int(f): i for i, f in enumerate(st_w.arrays["source_frame"])}
    tpos = {int(f) + first: i for i, f in enumerate(np.asarray(trk["frame_id"], int))}
    nref = ref.frames(actor)
    ref_ok = np.array([f < nref and bool(ref.actors[actor]["valid"][f]) for f in native])
    rf = native[ref_ok]
    st_g = W150.reference_state(raw, ref, actor, rf)
    gpos = {int(f): i for i, f in enumerate(rf)}
    A = {"native_frame": native, "wham_local": np.tile(np.eye(3), (T, 24, 1, 1)), "wham_rest": np.zeros((T, 24, 3)),
         "ref_local": np.tile(np.eye(3), (T, 24, 1, 1)), "ref_rest": np.zeros((T, 24, 3)), "ref_rr": np.zeros((T, 24, 3)),
         "wham_present": np.zeros(T, bool), "ref_valid": ref_ok, "crop": np.zeros((T, CROP, CROP, 3), np.uint8),
         "crop_inside": np.zeros(T), "hmr_feat": np.zeros((T, 1024), np.float16), "kp2d": np.zeros((T, 17, 3), np.float32),
         "bbox": np.zeros((T, 3))}
    for i, f in enumerate(native):
        if f in pos:
            k = pos[f]
            A["wham_present"][i] = True
            A["wham_local"][i, 0] = st_w.arrays["root_orientation"][k]
            A["wham_local"][i, 1:] = st_w.arrays["local_rotation"][k]
            A["wham_rest"][i] = st_w.arrays["rest_offsets"][k]
        if f in gpos:
            k = gpos[f]
            A["ref_local"][i, 0] = st_g.arrays["root_orientation"][k]
            A["ref_local"][i, 1:] = st_g.arrays["local_rotation"][k]
            A["ref_rest"][i] = st_g.arrays["rest_offsets"][k]
            A["ref_rr"][i] = st_g.arrays["joints"][k] - st_g.arrays["joints"][k, :1]
        if f in tpos:
            k = tpos[f]
            bb = np.asarray(trk["bbox"][k], float)
            img = cv2.imread(str(seq_dir / f"image_{f:05d}.jpg"))[:, :, ::-1]
            A["crop"][i], A["crop_inside"][i] = crop_image(img, bb)
            A["bbox"][i] = bb
            A["hmr_feat"][i] = np.asarray(trk["features"][k], np.float16)
            kp = np.asarray(trk["keypoints"][k], np.float32).copy()
            side = 200.0 * bb[2]
            kp[:, :2] = (kp[:, :2] - bb[:2]) / (side / 2)
            A["kp2d"][i] = kp
    return A, st_w, st_g


def build_clip(clip_id, sequence, first, T, wham_dir, out_dir, smpl, split_dir):
    import joblib
    import w146b_core as core
    import w146b_evaluate as EV
    pkl = RAW / "sequenceFiles" / split_dir / f"{sequence}.pkl"
    raw = pickle.load(open(pkl, "rb"), encoding="latin1")
    ref = core.Reference3DPW(pkl)
    wout = joblib.load(wham_dir / "wham_output.pkl")
    trk = joblib.load(wham_dir / "tracking_results.pth")
    keypoints = {int(t): dict(zip((np.asarray(v["frame_id"], int) + first).tolist(), np.asarray(v["keypoints"], float))) for t, v in trk.items()}
    clip = {"scored_interval": [first, first + T - 1], "rows": [{"actor": a} for a in range(len(raw["poses"]))]}
    assoc = EV.associate(ref, clip, keypoints)
    rows = []
    for actor, m in assoc.items():
        counts = {}
        for f, t in m.items():
            if t is not None:
                counts[t] = counts.get(t, 0) + 1
        for tid, n in sorted(counts.items()):
            if n < 20:
                continue
            A, st_w, st_g = pair_arrays(raw, ref, actor, wout[tid], trk[tid], first, T, smpl, RAW / "imageFiles" / sequence)
            A["assoc"] = np.array([m.get(int(f)) == tid for f in A["native_frame"]])
            A["sample_valid"] = A["assoc"] & A["wham_present"] & A["ref_valid"]
            # contract verification (G1): reference FK with reference rest offsets reproduces 3DPW joints
            v = A["sample_valid"]
            fk_ref = GEO.fk_rr(A["ref_local"][v], A["ref_rest"][v])
            fk_w = GEO.fk_rr(A["wham_local"][v], A["wham_rest"][v])
            jw = (st_w.arrays["joints"] - st_w.arrays["joints"][:, :1])
            wpos = {int(f): i for i, f in enumerate(st_w.arrays["source_frame"])}
            jw_v = np.stack([jw[wpos[int(f)]] for f in A["native_frame"][v]]) if v.any() else np.zeros((0, 24, 3))
            name = f"{clip_id}__a{actor}_t{tid}"
            np.savez(out_dir / f"{name}.npz", **A)
            rows.append({"pair": name, "clip_id": clip_id, "sequence": sequence, "actor": int(actor), "track": int(tid), "frames": T,
                         "first": first, "associated": int(A["assoc"].sum()), "samples": int(v.sum()),
                         "ref_fk_max_m": float(np.abs(fk_ref - A["ref_rr"][v]).max()) if v.any() else None,
                         "wham_fk_vs_smpl_joints_max_m": float(np.abs(fk_w - jw_v).max()) if v.any() else None})
    return rows


def cmd_build(a):
    import w150_remote as W150
    pop = json.loads(Path(a.population).read_text())
    run = Path(a.wham_run)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    smpl = W150.model()
    rows, skipped = [], []
    for c in pop["clips"]:
        ex = run / c["clip_id"] / "execution.json"
        if not ex.exists() or json.loads(ex.read_text())["status"] != "PASS":
            skipped.append({"clip_id": c["clip_id"], "reason": "WHAM NOT_RUN or not PASS"})
            continue
        first, last = c["input_frames"]
        r = build_clip(c["clip_id"], c["sequence"], first, last - first + 1, run / c["clip_id"] / c["clip_id"], out, smpl, c["official_split"])
        for x in r:
            x["role"] = c["role"]
        rows += r
        print(c["clip_id"], [(x["pair"], x["samples"]) for x in r], flush=True)
    (out / "index.json").write_text(json.dumps({"schema": "animcv_w152_pairs_v1", "pairs": rows, "skipped": skipped}, indent=1) + "\n")


def cmd_hist(a):
    import w150_remote as W150
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    smpl = W150.model()
    pop = {c["clip_id"]: c for c in json.loads((W146B / "phase2/w146b_population.json").read_text())["clips"]}
    rows = []
    for cid in GROUP_B:
        first, last = pop[cid]["input_frames"]
        rows += build_clip("hd_" + cid, pop[cid]["sequence"], first, last - first + 1, W146B / "phase3/run" / cid / cid, out, smpl, "test")
        print(cid, flush=True)
    rows += build_clip("hd_w150_outdoors_fencing_01", "outdoors_fencing_01", 0, 450, W150_FRESH, out, smpl, "test")
    for x in rows:
        x["role"] = "HIST_DEV"
    (out / "index.json").write_text(json.dumps({"schema": "animcv_w152_pairs_v1", "pairs": rows}, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--out", required=True)
    p = sub.add_parser("wham")
    p.add_argument("--plan", required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--wham", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap-s", type=float, required=True)
    p = sub.add_parser("build")
    p.add_argument("--population", required=True)
    p.add_argument("--wham-run", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("hist")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"plan": cmd_plan, "wham": cmd_wham, "build": cmd_build, "hist": cmd_hist}[a.cmd](a)


if __name__ == "__main__":
    main()
