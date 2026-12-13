"""W146B Phase 3: frozen WHAM benchmark inference on native-rate 3DPW TEST clips.

Reuses the verified W146A condition unchanged (``w146a_wham_smoke.run_upstream``): released
``wham_vit_bedlam_w_3dpw.pth.tar``, official camera-local demo path, default flip evaluation, no Temporal
SMPLify, nominal image-derived intrinsics and zero camera angular velocity.  The only input is the inference
plan (sequence name + native input interval); no 3DPW reference, camera pose, population cohort or historical
prediction is read here.  Each clip's native JPEG frames are decoded with OpenCV and written losslessly (FFV1,
30 fps); every decoded frame is checked against the JPEG decode before WHAM runs, then the temporary video is
deleted.  Outputs are hashed into a freeze manifest before any scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import joblib
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w146a_wham_smoke as w146a  # noqa: E402  (identical upstream call, loader audit and track checks)

WEIGHT_SHA = {
    "wham_vit_bedlam_w_3dpw.pth.tar": "91d250d2d298b00f200aa39df36253b55ca434188c2934d8e91e5e0777fb67fd",
    "hmr2a.ckpt": "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e",
    "vitpose-h-multi-coco.pth": "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc",
    "yolov8x.pt": "c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b",
}
PLAN_KEYS, CLIP_KEYS = {"schema", "fps", "clips"}, {"clip_id", "sequence", "input_frames"}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return w146a.sha256(Path(path))


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if set(plan) != PLAN_KEYS or plan["fps"] != 30.0 or any(set(c) != CLIP_KEYS for c in plan["clips"]):
        raise SystemExit("STOP: the inference plan carries fields beyond sequence and native input interval")
    return plan


def build_clip_video(images_dir, first, last, target):
    """Lossless 30 fps FFV1 copy of native frames [first, last]; every decoded frame must equal the JPEG decode."""
    paths = [images_dir / f"image_{i:05d}.jpg" for i in range(first, last + 1)]
    jpeg_sha, frame_sha, size = [], [], None
    writer = None
    try:
        for path in paths:
            data = path.read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"undecodable native frame {path}")
            if writer is None:
                size = (image.shape[1], image.shape[0])
                writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"FFV1"), 30.0, size)
                if not writer.isOpened():
                    raise RuntimeError("the lossless clip video could not be written")
            if (image.shape[1], image.shape[0]) != size:
                raise RuntimeError(f"frame size changes inside the clip at {path}")
            writer.write(image)
            jpeg_sha.append(sha_bytes(data))
            frame_sha.append(sha_bytes(image.tobytes()))
    finally:
        if writer is not None:
            writer.release()
    capture = cv2.VideoCapture(str(target))
    try:
        if capture.get(cv2.CAP_PROP_FPS) != 30.0:
            raise RuntimeError("the clip video does not carry the native 30 fps")
        for index, digest in enumerate(frame_sha):
            ok, frame = capture.read()
            if not ok or sha_bytes(frame.tobytes()) != digest:
                raise RuntimeError(f"decoded clip frame {first + index} differs from the native JPEG decode")
        if capture.read()[0]:
            raise RuntimeError("the clip video contains extra frames")
    finally:
        capture.release()
    return {"native_first": first, "native_last": last, "frames": len(paths), "width": size[0], "height": size[1],
            "codec": "FFV1 (lossless), 30 fps, OpenCV/FFmpeg", "decoded_equals_jpeg_decode": True,
            "jpeg_sha256": jpeg_sha, "decoded_bgr_sha256": frame_sha, "video_bytes": target.stat().st_size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wham", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True, help="identity of the frozen plan recorded in the declaration")
    parser.add_argument("--images", type=Path, required=True, help="official 3DPW imageFiles/")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--clips", nargs="*", help="optional subset of clip IDs (default: every clip)")
    args = parser.parse_args()
    plan_path, output, wham, images = (p.resolve() for p in (args.plan, args.output, args.wham, args.images))
    if sha_file(plan_path) != args.plan_sha256:
        raise SystemExit("STOP: the inference plan differs from the declared identity")
    plan = load_plan(plan_path)
    clips = [c for c in plan["clips"] if not args.clips or c["clip_id"] in args.clips]
    weights = {name: {"sha256": sha_file(wham / "checkpoints" / name), "bytes": (wham / "checkpoints" / name).stat().st_size}
               for name in WEIGHT_SHA}
    if any(weights[n]["sha256"] != s for n, s in WEIGHT_SHA.items()):
        raise SystemExit("STOP: a released WHAM payload differs from the W146A identity")
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(wham)
    sys.path[:0] = [str(wham), str(wham / "third-party/ViTPose")]
    loads, records = [], []
    w146a.audit_loaders({(wham / "checkpoints" / n).resolve(): n for n in WEIGHT_SHA}, records, loads)
    device_name = torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
    for clip in clips:
        out = output / clip["clip_id"]
        out.mkdir()
        first, last = clip["input_frames"]
        video = out / f"{clip['clip_id']}.mkv"
        identity = build_clip_video(images / clip["sequence"], first, last, video)
        n_loads, n_records = len(loads), len(records)
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        status, error, tracks = "RUN", None, []
        try:
            result_dir = w146a.run_upstream(video, out, args.device)
            elapsed = time.monotonic() - start
            new_loads, new_records = loads[n_loads:], records[n_records:]
            if not set(WEIGHT_SHA).issubset(new_loads) or not {"Network", "HMR2", "TopDown"}.issubset(r["name"] for r in new_records):
                raise RuntimeError(f"pretrained load audit incomplete for {clip['clip_id']}: {new_loads}")
            try:
                tracks = w146a.summarize_tracks(joblib.load(result_dir / "wham_output.pkl"),
                                                joblib.load(result_dir / "tracking_results.pth"))
                status = "PASS"
            except RuntimeError as exc:  # ordinary prediction failure is recorded, not a STOP
                status, error = "NO_VALID_TRACK", str(exc)
        except Exception as exc:  # recorded per clip; the clip is NOT EVALUABLE
            elapsed, status, error = time.monotonic() - start, "FAILED", f"{type(exc).__name__}: {exc}"
        for track in tracks:
            if min(track["frames"]) < 0 or max(track["frames"]) >= identity["frames"]:
                raise SystemExit("STOP: a WHAM track refers to a frame outside the clip input")
            track["native_frames"] = [first + f for f in track.pop("frames")]
        record = {"clip_id": clip["clip_id"], "sequence": clip["sequence"], "input_frames": [first, last],
                  "status": status, "error": error, "device": device_name, "seconds": elapsed,
                  "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else None,
                  "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if args.device == "cuda" else None,
                  "loaded": loads[n_loads:], "learned_state_audits": records[n_records:], "tracks": tracks,
                  "input_identity": identity,
                  "camera": "camera-local; nominal image-derived intrinsics; zero camera angular velocity (W146A condition)"}
        video.unlink()
        record["temporary_video_deleted"] = True
        (out / "execution.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
        print(clip["clip_id"], status, f"{elapsed:.1f}s", len(tracks), "tracks", flush=True)
    freeze = {"schema": "animcv_w146b_wham_freeze_v1", "plan_sha256": args.plan_sha256, "weights": weights, "clips": {}}
    for clip in plan["clips"]:
        out = output / clip["clip_id"]
        entry = {"execution_sha256": sha_file(out / "execution.json")} if (out / "execution.json").exists() else {"status": "NOT_RUN"}
        for name in ("wham_output.pkl", "tracking_results.pth"):
            path = out / clip["clip_id"] / name
            if path.exists():
                entry[name] = sha_file(path)
        freeze["clips"][clip["clip_id"]] = entry
    (output / "freeze_manifest.json").write_text(json.dumps(freeze, indent=1) + "\n")


if __name__ == "__main__":
    main()
