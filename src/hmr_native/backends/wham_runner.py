"""Runs inside the isolated WHAM runtime (cwd = WHAM source tree).  Same upstream call, loader audit and track checks
as W146A ``run_upstream`` / ``audit_loaders`` / ``summarize_tracks``; only the source identity is generic.

    python -m hmr_native.backends.wham_runner --wham <src> --video <file> --out <new dir> --device cuda|cpu
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

MAIN_CHECKPOINT = "wham_vit_bedlam_w_3dpw.pth.tar"
WEIGHTS = (MAIN_CHECKPOINT, "hmr2a.ckpt", "vitpose-h-multi-coco.pth", "yolov8x.pt")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_loaders(checkpoints, records, loads):
    import torch
    original_torch_load = torch.load
    original_torch_state = torch.nn.Module.load_state_dict
    mmcv_checkpoint = importlib.import_module("mmcv.runner.checkpoint")
    original_mmcv_state = mmcv_checkpoint.load_state_dict

    def checked_load(file, *args, **kwargs):
        path = Path(os.fsdecode(file)).resolve() if isinstance(file, (str, bytes, Path)) else None
        if path in checkpoints:
            loads.append(checkpoints[path])
            if not args and kwargs.get("map_location") is None:
                kwargs["map_location"] = "cpu"
        return original_torch_load(file, *args, **kwargs)

    def check_state(module, missing, unexpected):
        name = type(module).__name__
        required = {key for key, _ in module.named_parameters() if not key.startswith("smpl.")}
        missing_required = sorted(required.intersection(missing))
        records.append({"name": name, "required": len(required), "missing_required": missing_required,
                        "missing": sorted(missing), "unexpected_count": len(unexpected)})
        if not required or missing_required:
            raise RuntimeError(f"Incomplete learned parameters for {name}: {missing_required}")

    def checked_torch_state(module, state, *args, **kwargs):
        result = original_torch_state(module, state, *args, **kwargs)
        if type(module).__name__ in {"Network", "HMR2"}:
            check_state(module, result.missing_keys, result.unexpected_keys)
        return result

    def checked_mmcv_state(module, state, *args, **kwargs):
        model_keys = set(module.state_dict())
        check_state(module, model_keys.difference(state), set(state).difference(model_keys))
        return original_mmcv_state(module, state, *args, **kwargs)

    torch.load = checked_load
    torch.nn.Module.load_state_dict = checked_torch_state
    mmcv_checkpoint.load_state_dict = checked_mmcv_state


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wham", type=Path, required=True)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), required=True)
    a = ap.parse_args()
    wham, video, out = a.wham.resolve(), a.video.resolve(), a.out.resolve()
    out.mkdir(parents=True)
    import cv2
    import joblib
    import numpy as np
    import torch
    cap = cv2.VideoCapture(str(video))
    n_frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    paths = {(wham / "checkpoints" / n).resolve(): n for n in WEIGHTS}
    os.chdir(wham)
    sys.path[:0] = [str(wham), str(wham / "third-party/ViTPose")]
    loads, records = [], []
    audit_loaders(paths, records, loads)
    from configs.config import get_cfg_defaults
    import demo
    from lib.models import build_body_model, build_network
    cfg = get_cfg_defaults()
    cfg.merge_from_file("configs/yamls/demo.yaml")
    cfg.DEVICE = a.device
    if Path(cfg.TRAIN.CHECKPOINT).name != MAIN_CHECKPOINT:
        raise RuntimeError("the demo configuration does not pin the selected release")
    demo.args = SimpleNamespace(run_smplify=False)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    smpl = build_body_model(a.device, cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN)
    network = build_network(cfg, smpl).eval()
    result_dir = out / video.stem
    result_dir.mkdir()
    demo.run(cfg, str(video), str(result_dir), network, run_global=False, save_pkl=True)
    elapsed = time.monotonic() - start
    if not set(WEIGHTS).issubset(loads) or not {"Network", "HMR2", "TopDown"}.issubset(r["name"] for r in records):
        raise RuntimeError(f"pretrained load audit incomplete: {loads}")
    result = joblib.load(result_dir / "wham_output.pkl")
    tracking = joblib.load(result_dir / "tracking_results.pth")
    tracks = []
    for tid, tr in result.items():
        frames = np.asarray(tr["frame_ids"], int)
        if len(frames) <= 1 or np.any(np.diff(frames) <= 0) or min(frames) < 0 or max(frames) >= n_frames:
            raise RuntimeError("temporal track has invalid frame ids")
        if not np.array_equal(frames, tracking[tid]["frame_id"]) or len(tracking[tid]["features"]) != len(frames):
            raise RuntimeError("track and RGB feature identities disagree")
        if np.asarray(tr["pose"]).shape != (len(frames), 72) or not all(np.isfinite(np.asarray(tr[k])).all() for k in ("pose", "trans", "betas")):
            raise RuntimeError("camera-local SMPL output missing or invalid")
        tracks.append({"track_id": int(tid), "first": int(frames[0]), "last": int(frames[-1]), "count": int(len(frames)),
                       "keys": sorted(tr.keys())})
    exe = {"schema": "animcv_hmr_native_wham_execution_v1", "video_sha256": sha256(video), "video_frames": n_frames, "video_fps": fps,
           "device": torch.cuda.get_device_name(0) if a.device == "cuda" else "cpu", "seconds": elapsed,
           "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if a.device == "cuda" else None,
           "weights": {n: sha256(wham / "checkpoints" / n) for n in WEIGHTS}, "demo_yaml_sha256": sha256(wham / "configs/yamls/demo.yaml"),
           "demo_py_sha256": sha256(wham / "demo.py"), "loaded": loads, "learned_state_audits": records, "tracks": tracks,
           "pkl": f"{video.stem}/wham_output.pkl", "tracking": f"{video.stem}/tracking_results.pth",
           "condition": "run_global=False, run_smplify=False, configs/yamls/demo.yaml"}
    (out / "execution.json").write_text(json.dumps(exe, indent=1))
    print(json.dumps({k: exe[k] for k in ("video_frames", "seconds", "device")}), len(tracks), "tracks")


if __name__ == "__main__":
    main()
