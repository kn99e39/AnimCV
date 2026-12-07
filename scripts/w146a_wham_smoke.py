"""Audit official WHAM camera-local inference without changing its weights or inputs."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import cv2
import joblib
import numpy as np
from scipy.spatial.transform import Rotation
import torch


MAIN_CHECKPOINT = "wham_vit_bedlam_w_3dpw.pth.tar"
WEIGHTS = (MAIN_CHECKPOINT, "hmr2a.ckpt", "vitpose-h-multi-coco.pth", "yolov8x.pt")
SOURCE_SHA = "de8feb9d515daa2bfaeed7167fdcc62028dd3f6450872c4fd81f8fb03dd6359c"


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_smoke_prefix(source, target):
    capture = cv2.VideoCapture(str(source))
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"FFV1"), 30., (640, 480))
    if not capture.isOpened() or not writer.isOpened():
        raise RuntimeError("S1 could not be opened or the lossless prefix could not be written")
    digests = []
    try:
        for _ in range(120):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("S1 ended before the end of the smoke prefix")
            writer.write(frame)
            digests.append(hashlib.sha256(frame.tobytes()).digest())
    finally:
        capture.release()
        writer.release()

    capture = cv2.VideoCapture(str(target))
    try:
        if capture.get(cv2.CAP_PROP_FPS) != 30.0:
            raise RuntimeError("The smoke prefix does not have the original frame rate")
        for digest in digests:
            ok, frame = capture.read()
            if not ok or hashlib.sha256(frame.tobytes()).digest() != digest:
                raise RuntimeError("The lossless smoke prefix differs from the S1 source")
        if capture.read()[0]:
            raise RuntimeError("The smoke prefix contains extra frames")
    finally:
        capture.release()


def audit_loaders(checkpoints, records, loads):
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
                        "missing": sorted(missing), "unexpected": sorted(unexpected)})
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


def summarize_tracks(result, tracking):
    summary = []
    for subject, track in result.items():
        frames = np.asarray(track["frame_ids"], dtype=int)
        source_track = tracking[subject]
        pose = np.asarray(track["pose"])
        if len(frames) <= 1 or np.any(np.diff(frames) <= 0):
            raise RuntimeError("Temporal track has invalid frame IDs")
        if not np.array_equal(frames, source_track["frame_id"]) or len(source_track["features"]) != len(frames):
            raise RuntimeError("Track and RGB feature identities disagree")
        if pose.shape != (len(frames), 72) or any(
            not np.isfinite(np.asarray(track[key])).all() for key in ("pose", "trans", "betas", "verts")
        ):
            raise RuntimeError("Camera-local SMPL output is missing or invalid")
        vertices = np.asarray(track["verts"])
        if vertices.shape != (len(frames), 6890, 3):
            raise RuntimeError("SMPL vertex coverage does not match the tracked frames")
        rotations = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix()
        if not np.allclose(np.linalg.det(rotations), 1., atol=1e-6):
            raise RuntimeError("Invalid anatomical rotations")
        summary.append({"track_id": int(subject), "frames": frames.tolist(), "rgb_features": len(frames),
                        "finite_camera_rotations": True, "finite_smpl_vertices": True})
    if not summary:
        raise RuntimeError("The official demo produced no temporal track")
    return summary


def run_upstream(source, output, device):
    from configs.config import get_cfg_defaults
    import demo
    from lib.models import build_body_model, build_network

    cfg = get_cfg_defaults()
    cfg.merge_from_file("configs/yamls/demo.yaml")
    cfg.DEVICE = device
    if Path(cfg.TRAIN.CHECKPOINT).name != MAIN_CHECKPOINT:
        raise RuntimeError("The demo configuration does not pin the selected release")
    demo.args = SimpleNamespace(run_smplify=False)
    smpl = build_body_model(device, cfg.TRAIN.BATCH_SIZE * cfg.DATASET.SEQLEN)
    network = build_network(cfg, smpl).eval()
    result_dir = output / source.stem
    result_dir.mkdir()
    demo.run(cfg, str(source), str(result_dir), network, run_global=False, save_pkl=True)
    return result_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wham", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--full-s1", action="store_true")
    args = parser.parse_args()
    source, output, wham = (path.resolve() for path in (args.source, args.output, args.wham))
    if sha256(source) != SOURCE_SHA:
        raise RuntimeError("Source does not match the authenticated S1 video")
    paths = {wham / "checkpoints" / name: name for name in WEIGHTS}
    payloads = {name: {"sha256": sha256(path), "bytes": path.stat().st_size} for path, name in paths.items()}
    output.mkdir()
    os.chdir(wham)
    sys.path[:0] = [str(wham), str(wham / "third-party/ViTPose")]

    loads, records = [], []
    audit_loaders({path.resolve(): name for path, name in paths.items()}, records, loads)
    if not args.full_s1:
        prefix = output / "S1-prefix.mkv"
        write_smoke_prefix(source, prefix)
        source = prefix

    use_cuda = args.device == "cuda"
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result_dir = run_upstream(source, output, args.device)
    elapsed = time.monotonic() - start
    if not set(WEIGHTS).issubset(loads) or not {"Network", "HMR2", "TopDown"}.issubset(
        record["name"] for record in records
    ):
        raise RuntimeError(f"Pretrained load audit did not observe all required components: {loads}, {records}")
    tracks = summarize_tracks(joblib.load(result_dir / "wham_output.pkl"), joblib.load(result_dir / "tracking_results.pth"))
    frame_limit = 1631 if args.full_s1 else 120
    if any(min(track["frames"]) < 0 or max(track["frames"]) >= frame_limit for track in tracks):
        raise RuntimeError("Track contains an out-of-source frame")
    report = {"source_sha256": SOURCE_SHA, "full_s1": args.full_s1, "input_frames": frame_limit, "device": args.device,
              "camera": "camera-local; nominal zero camera angular velocity", "files": payloads,
              "loaded": loads, "learned_state_audits": records, "tracks": tracks,
              "seconds": elapsed, "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if use_cuda else None,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if use_cuda else None}
    (output / "execution.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
