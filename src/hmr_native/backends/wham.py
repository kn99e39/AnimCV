"""Frozen WHAM reference backend (W146A/B condition, unchanged).

Inference runs the official WHAM camera-local demo path (released ``wham_vit_bedlam_w_3dpw.pth.tar``, default flip
evaluation, no Temporal SMPLify, ``run_global=False``, nominal image-derived intrinsics, zero camera angular velocity) in
the isolated WHAM runtime through ``hmr_native.backends.wham_runner``.  The released payloads and the licensed SMPL body
model are referenced by path and verified against their W146A SHA-256 pins; nothing restricted is bundled.

Conversion to the common state is 1:1 for rotations (axis-angle -> matrix; nothing is re-estimated from joints).  SMPL
shape (betas) and the shaped rest joints stay in the backend payload; vertices, ``pose_world`` and ``trans_world`` are
omitted with a stated reason.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from ..rotation import rotvec_to_matrix
from ..skeleton import SMPL24
from .. import state as S
from .base import BackendError, BackendUnavailable, NativeOutput, ReconstructionBackend, sha256_file

WEIGHT_SHA = {
    "wham_vit_bedlam_w_3dpw.pth.tar": "91d250d2d298b00f200aa39df36253b55ca434188c2934d8e91e5e0777fb67fd",
    "hmr2a.ckpt": "2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e",
    "vitpose-h-multi-coco.pth": "50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc",
    "yolov8x.pt": "c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b",
}
SMPL_MODEL_SHA256 = "98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42"
CONDITION = ("official WHAM demo, camera-local (run_global=False), no Temporal SMPLify, default flip evaluation, "
             "nominal image-derived intrinsics, zero camera angular velocity (W146A/B condition)")
NATIVE_FIELD_PLAN = {
    "frame_ids": "PRESERVED as source_frame (+ time)",
    "pose": "PRESERVED 1:1 as root_orientation + local_rotation (axis-angle -> matrix)",
    "betas": "PRESERVED in the backend payload (shape_betas) and used for the per-frame rest skeleton",
    "trans": "PRESERVED as translation (NOMINAL camera-relative; not world root motion)",
    "verts": "OMITTED (deterministic from pose + betas + the licensed body model)",
    "pose_world": "OMITTED (WHAM global branch; run_global=False, unverified)",
    "trans_world": "OMITTED (WHAM global branch; run_global=False, unverified)",
}
CAMERA_CV = "WHAM nominal camera, OpenCV axes (x right, y down, z forward), metres"


def native_inventory(track_keys):
    return {k: NATIVE_FIELD_PLAN.get(k, "UNACCOUNTED") for k in sorted(track_keys)}


class WhamBackend(ReconstructionBackend):
    name = "wham"
    skeleton = SMPL24

    def __init__(self, wham_root=None, python=None, smpl_model=None, device="cuda"):
        self.wham_root = Path(wham_root) if wham_root else None
        self.python = python or sys.executable
        self.smpl_model = Path(smpl_model) if smpl_model else None
        self.device = device

    # -------------------------------------------------------------------------------------------- availability ---
    def check_available(self, need_inference=True, need_body_model=True):
        missing, pins = [], {}
        if need_inference:
            if not self.wham_root or not (self.wham_root / "demo.py").exists():
                missing.append(f"WHAM source tree (demo.py) at {self.wham_root}")
            else:
                for name, digest in WEIGHT_SHA.items():
                    p = self.wham_root / "checkpoints" / name
                    if not p.exists():
                        missing.append(f"released payload {p}")
                    elif sha256_file(p) != digest:
                        missing.append(f"released payload {name} differs from the W146A pin")
                    else:
                        pins[name] = digest
        if need_body_model:
            if not self.smpl_model or not self.smpl_model.exists():
                missing.append(f"licensed SMPL neutral model at {self.smpl_model}")
            elif sha256_file(self.smpl_model) != SMPL_MODEL_SHA256:
                missing.append("SMPL model differs from the W146A pin")
            else:
                pins["smpl_model"] = SMPL_MODEL_SHA256
        if missing:
            raise BackendUnavailable("; ".join(missing))
        return pins

    # -------------------------------------------------------------------------------------------- inference ------
    def infer(self, video, out_dir):
        video, out_dir = Path(video).resolve(), Path(out_dir).resolve()
        pins = self.check_available(need_inference=True, need_body_model=False)
        if out_dir.exists():
            raise BackendError(f"refusing to reuse an existing inference directory {out_dir}")
        env = dict(os.environ)
        src = str(Path(__file__).resolve().parents[2])
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        argv = [self.python, "-m", "hmr_native.backends.wham_runner", "--wham", str(self.wham_root), "--video", str(video),
                "--out", str(out_dir), "--device", self.device]
        r = subprocess.run(argv, env=env, capture_output=True, text=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "runner.log").write_text(" ".join(argv) + "\n" + r.stdout[-20000:] + "\n" + r.stderr[-20000:])
        if r.returncode != 0:
            raise BackendError(f"WHAM inference failed (exit {r.returncode}); see {out_dir / 'runner.log'}")
        exe = json.loads((out_dir / "execution.json").read_text())
        files = {n: sha256_file(out_dir / n) for n in ("execution.json", exe["pkl"], exe["tracking"])}
        native = NativeOutput("wham", str(out_dir), files,
                              {"condition": CONDITION, "weights": pins, "video_sha256": exe["video_sha256"],
                               "video_frames": exe["video_frames"], "video_fps": exe["video_fps"], "device": exe["device"],
                               "seconds": exe["seconds"], "peak_cuda_allocated_bytes": exe["peak_cuda_allocated_bytes"],
                               "pkl": exe["pkl"], "loader_audit": exe["learned_state_audits"], "loaded": exe["loaded"]},
                              [{"track_id": t["track_id"], "first": t["first"], "last": t["last"], "count": t["count"]} for t in exe["tracks"]])
        native.write(out_dir / "native_output.json")
        return native

    # -------------------------------------------------------------------------------------------- conversion -----
    def load_tracks(self, native):
        import joblib
        native.verify()
        return joblib.load(Path(native.directory) / native.provenance["pkl"])

    def _model(self):
        self.check_available(need_inference=False, need_body_model=True)
        from smplx import SMPL
        return SMPL(str(self.smpl_model), gender="neutral", create_transl=False).eval()

    def to_state(self, native, subject="longest", frames=None, out_dir=None, source=None):
        """Native WHAM track -> HumanMotionState (+ SMPL payload written beside the state when ``out_dir`` is given)."""
        tracks = self.load_tracks(native)
        tid = self.select_subject(native.tracks, subject)
        track = tracks[tid]
        fps = float(native.provenance.get("video_fps") or 30.0)
        return self.track_to_state(track, self._model(), frames=frames, fps=fps, out_dir=out_dir,
                                   source=source or {"video_sha256": native.provenance["video_sha256"]},
                                   subject={"upstream_track_id": int(tid), "selection": str(subject),
                                            "identity": "TRACK_CONTINUITY_UNVERIFIED"},
                                   provenance={"backend": "wham", "condition": CONDITION, "native_files": native.files,
                                               "native_directory_name": Path(native.directory).name,
                                               "weights": native.provenance.get("weights"), "smpl_model_sha256": SMPL_MODEL_SHA256,
                                               "inventory": native_inventory(track.keys())})

    @staticmethod
    def track_to_state(track, model, *, frames=None, fps=30.0, out_dir=None, source=None, subject=None, provenance=None,
                       frame_offset=0):
        """Shared by fresh inference and frozen-output replay.  ``frame_offset`` maps WHAM frame ids to native source
        frames (clip input that does not start at source frame 0)."""
        fid = np.asarray(track["frame_ids"], int) + int(frame_offset)
        keep = np.ones(len(fid), bool) if frames is None else np.isin(fid, frames)
        if not keep.any():
            raise BackendError("no selected frame in the subject track")
        pose = np.asarray(track["pose"], float)[keep]
        betas = np.asarray(track["betas"], float)[keep]
        trans = np.asarray(track["trans"], float)[keep]
        if pose.shape[1] != 72 or not (np.isfinite(pose).all() and np.isfinite(betas).all() and np.isfinite(trans).all()):
            raise BackendError("WHAM track is not a finite SMPL-24 axis-angle sequence")
        mats = rotvec_to_matrix(pose.reshape(-1, 24, 3))
        rest = smpl_rest_joints(model, betas)
        rest_off = np.zeros_like(rest)
        rest_off[:, 1:] = rest[:, 1:] - rest[:, list(SMPL24.parents[1:])]
        joints = smpl_fk_joints(model, pose, betas) + trans[:, None]
        payload = None
        if out_dir is not None:
            payload = S.save_payload(out_dir, "backend_payload_smpl.npz", {"shape_betas": betas, "rest_joints_m": rest},
                                     "SMPL v1.0.0 neutral shape coefficients and shaped rest joints (licensed-model derived; private)")
        fs = {
            "source_frame": S.field_status(True, "IDENTITY", "source video SHA-256 + native frame index"),
            "root_orientation": S.field_status(True, "INFERRED_BY_MODEL", frame="camera_cv"),
            "local_rotation": S.field_status(True, "INFERRED_BY_MODEL", note="SMPL parent-relative, rest = identity"),
            "global_rotation": S.field_status(True, "DERIVED", "skeleton tree of root + locals", frame="camera_cv"),
            "joints": S.field_status(True, "DERIVED", "native SMPL FK of pose + betas", frame="camera_cv"),
            "rest_offsets": S.field_status(True, "DERIVED", "SMPL J_regressor on the shaped template", frame="parent rest frame"),
            "translation": S.field_status(True, "NOMINAL", "NOMINAL_INTRINSICS_UNVERIFIED; NOT world root motion", frame="camera_cv"),
            "shape": S.field_status(True, "INFERRED_BY_MODEL", note="backend payload only; target rig proportions are not changed"),
            "per_joint_confidence": S.unavailable("WHAM outputs none; not fabricated"),
            "per_frame_confidence": S.unavailable("WHAM outputs none; a constant validity flag is not confidence"),
            "visibility": S.unavailable("no per-joint visibility in WHAM output"),
            "observability": S.unavailable("no occlusion / truncation estimate in WHAM output"),
            "world_root_motion": S.unavailable("run_global=False; camera-relative only"),
            "calibrated_reliability": S.unavailable("no calibrated reliability exists for this backend"),
            "subject_identity": S.field_status(True, "IDENTITY", "TRACK_CONTINUITY_UNVERIFIED", note="upstream tracker id"),
        }
        coords = {"root": CAMERA_CV, "joints": CAMERA_CV, "translation": CAMERA_CV + " (NOMINAL)", "camera_cv": CAMERA_CV,
                  "camera_semantics": "camera-local; WHAM assumes zero camera angular velocity; camera motion is not removed"}
        return S.build(skeleton=SMPL24, source=source or {}, subject=subject or {}, fps=fps, frames=fid[keep], root=mats[:, 0],
                       local=mats[:, 1:], joints=joints, rest_offsets=rest_off, translation=trans, coordinates=coords,
                       field_status_=fs, provenance=provenance or {}, backend_payload=payload)


def smpl_rest_joints(model, betas):
    import torch
    out = []
    with torch.no_grad():
        for chunk in np.array_split(np.asarray(betas, np.float32), max(1, int(np.ceil(len(betas) / 64)))):
            r = model(global_orient=torch.zeros(len(chunk), 3), body_pose=torch.zeros(len(chunk), 69), betas=torch.as_tensor(chunk))
            j = r.joints[:, :24].numpy().astype(float)
            out.append(j - j[:, :1])
    return np.concatenate(out)


def smpl_fk_joints(model, pose72, betas):
    import torch
    out = []
    with torch.no_grad():
        for ii in np.array_split(np.arange(len(pose72)), max(1, int(np.ceil(len(pose72) / 64)))):
            r = model(global_orient=torch.as_tensor(pose72[ii, :3], dtype=torch.float32),
                      body_pose=torch.as_tensor(pose72[ii, 3:], dtype=torch.float32),
                      betas=torch.as_tensor(np.asarray(betas)[ii], dtype=torch.float32))
            out.append(r.joints[:, :24].numpy().astype(float))
    return np.concatenate(out)
