"""Human Motion State contract (``animcv_human_motion_state_v1``; experimental, NOT the Production MotionGraph).

Common, backend-independent arrays (float64 unless noted; T frames, J joints of ``skeleton``):

  source_frame        (T,) int     native source frame index (identity of each sample)
  source_time_s       (T,)         source_frame / fps
  root_orientation    (T,3,3)      root joint global rotation, in ``coordinates.root``
  local_rotation      (T,J-1,3,3)  parent-relative rotations of joints 1..J-1 (skeleton rest frame = identity)
  global_rotation     (T,J,3,3)    derived from root + locals by the skeleton tree
  joints              (T,J,3)      joint positions (m) in ``coordinates.joints`` (native FK of the backend)
  rest_offsets        (T,J,3)      child-minus-parent rest offsets (m) in the parent's rest frame; row 0 = 0
  translation         (T,3)        root translation (m) in ``coordinates.translation`` (see its field status)

Metadata: source + subject identity, time (fps, frame rule), skeleton (``SkeletonSpec``), coordinate frames and units,
per-field status, numerical validity, provenance, and the identity (path + SHA-256) of the separately stored native
backend payload.  Field status separates AVAILABILITY, KIND (OBSERVED / INFERRED_BY_MODEL / DERIVED / NOMINAL),
VERIFICATION, OBSERVABILITY and CALIBRATED reliability; nothing is ever filled in for an unavailable field.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import SCHEMA
from .rotation import orthonormal_error
from .skeleton import SkeletonSpec, fk_positions, globals_from_locals

COMMON_ARRAYS = ("source_frame", "source_time_s", "root_orientation", "local_rotation", "global_rotation", "joints",
                 "rest_offsets", "translation")
KINDS = ("OBSERVED", "INFERRED_BY_MODEL", "DERIVED", "NOMINAL", "IDENTITY", "UNAVAILABLE")
# Always-declared optional fields: a backend that cannot provide them MUST leave them UNAVAILABLE.
OPTIONAL_FIELDS = ("per_joint_confidence", "per_frame_confidence", "visibility", "world_root_motion",
                   "calibrated_reliability", "observability")


class StateContractError(ValueError):
    pass


def field_status(available, kind, verified="NOT_INDEPENDENTLY_VERIFIED", frame=None, note=None):
    if kind not in KINDS:
        raise StateContractError(f"unknown field kind {kind}")
    if not available and kind != "UNAVAILABLE":
        raise StateContractError("an unavailable field must have kind UNAVAILABLE")
    d = {"available": bool(available), "kind": kind, "verified": verified, "calibrated": False}
    if frame:
        d["frame"] = frame
    if note:
        d["note"] = note
    return d


def unavailable(note):
    return field_status(False, "UNAVAILABLE", "N/A", note=note)


@dataclass
class HumanMotionState:
    meta: dict
    arrays: dict
    skeleton: SkeletonSpec = field(init=False)

    def __post_init__(self):
        self.skeleton = SkeletonSpec.from_dict(self.meta["skeleton"])

    @property
    def frames(self):
        return int(len(self.arrays["source_frame"]))

    def validate(self, rot_tol=1e-9, tree_tol=1e-9):
        """Contract checks: shapes, finiteness, SO(3), tree consistency, time identity and declared optional fields."""
        a, J, T = self.arrays, self.skeleton.n_joints, self.frames
        if self.meta.get("schema") != SCHEMA:
            raise StateContractError("schema")
        shapes = {"source_frame": (T,), "source_time_s": (T,), "root_orientation": (T, 3, 3), "local_rotation": (T, J - 1, 3, 3),
                  "global_rotation": (T, J, 3, 3), "joints": (T, J, 3), "rest_offsets": (T, J, 3), "translation": (T, 3)}
        for k, s in shapes.items():
            if k not in a or tuple(np.shape(a[k])) != s:
                raise StateContractError(f"array {k} missing or shape {np.shape(a.get(k))} != {s}")
        if not all(np.isfinite(a[k]).all() for k in COMMON_ARRAYS):
            raise StateContractError("non-finite values (a sample that is not numerically valid must be excluded, not filled)")
        if np.any(np.diff(a["source_frame"]) <= 0):
            raise StateContractError("source frames must be strictly increasing")
        if np.abs(a["source_time_s"] - a["source_frame"] / float(self.meta["time"]["fps"])).max() > 1e-9:
            raise StateContractError("time != frame / fps")
        oe, de = orthonormal_error(np.concatenate([a["local_rotation"].reshape(-1, 3, 3), a["root_orientation"]]))
        if oe > rot_tol or de > rot_tol:
            raise StateContractError(f"rotations not in SO(3): {oe}, {de}")
        G = globals_from_locals(self.skeleton.parents, a["root_orientation"], a["local_rotation"])
        if np.abs(G - a["global_rotation"]).max() > tree_tol:
            raise StateContractError("global rotations inconsistent with the skeleton tree")
        fs = self.meta["field_status"]
        for k in OPTIONAL_FIELDS:
            if k not in fs:
                raise StateContractError(f"field status for {k} must be declared (UNAVAILABLE if not provided)")
            if fs[k]["available"] and fs[k].get("kind") == "UNAVAILABLE":
                raise StateContractError(f"{k}: inconsistent status")
        for k, v in fs.items():
            if v.get("calibrated") and k != "calibrated_reliability":
                raise StateContractError(f"{k}: calibration may only be claimed by an explicit calibrated_reliability field")
        return True

    def fk(self):
        """Native skeleton FK from the state's own rotations and rest offsets (root at ``joints[:, 0]``)."""
        return fk_positions(self.skeleton.parents, self.arrays["global_rotation"], self.arrays["rest_offsets"], self.arrays["joints"][:, 0])

    def subset(self, source_frames):
        keep = np.isin(self.arrays["source_frame"], source_frames)
        meta = json.loads(json.dumps(self.meta))
        meta["time"]["subset_of"] = self.meta.get("arrays_sha256")
        return HumanMotionState(meta, {k: v[keep] for k, v in self.arrays.items()})


def build(*, skeleton, source, subject, fps, frames, root, local, joints, rest_offsets, translation, coordinates, field_status_,
          provenance, backend_payload=None):
    frames = np.asarray(frames, int)
    arrays = {"source_frame": frames, "source_time_s": frames / float(fps), "root_orientation": np.asarray(root, float),
              "local_rotation": np.asarray(local, float),
              "global_rotation": globals_from_locals(skeleton.parents, np.asarray(root, float), np.asarray(local, float)),
              "joints": np.asarray(joints, float), "rest_offsets": np.asarray(rest_offsets, float),
              "translation": np.asarray(translation, float)}
    fs = dict(field_status_)
    for k in OPTIONAL_FIELDS:
        fs.setdefault(k, unavailable("not provided by the backend; not fabricated"))
    meta = {"schema": SCHEMA, "source": source, "subject": subject,
            "time": {"fps": float(fps), "rule": "source_time_s = source_frame / fps", "first": int(frames[0]), "last": int(frames[-1]),
                     "count": int(len(frames)), "contiguous": bool(np.all(np.diff(frames) == 1))},
            "skeleton": skeleton.to_dict(), "coordinates": coordinates, "units": {"length": "m", "time": "s", "rotation": "matrix SO(3)"},
            "field_status": fs, "provenance": provenance, "backend_payload": backend_payload}
    st = HumanMotionState(meta, arrays)
    meta["numerical_validity"] = numerical_validity(st)
    return st


def numerical_validity(st):
    a = st.arrays
    oe, de = orthonormal_error(np.concatenate([a["local_rotation"].reshape(-1, 3, 3), a["global_rotation"].reshape(-1, 3, 3)]))
    fk = st.fk()
    return {"all_finite": bool(all(np.isfinite(a[k]).all() for k in COMMON_ARRAYS)), "rotation_orthonormal_max_abs": oe,
            "rotation_det_minus_1_max_abs": de, "native_fk_reproduces_joints_max_m": float(np.abs(fk - a["joints"]).max()),
            "frames_numerically_valid": int(np.isfinite(a["global_rotation"]).all(axis=(1, 2, 3)).sum()),
            "meaning": "numerical validity only; NOT reliability, observability or calibrated confidence"}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(st, directory):
    """Write ``state.npz`` + ``state.json`` (with the arrays' SHA-256).  Refuses to overwrite."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "state.npz").exists() or (d / "state.json").exists():
        raise FileExistsError(f"refusing to overwrite a state in {d}")
    st.validate()
    np.savez(d / "state.npz", **{k: st.arrays[k] for k in COMMON_ARRAYS})
    st.meta["arrays_sha256"] = _sha(d / "state.npz")
    (d / "state.json").write_text(json.dumps(st.meta, indent=1))
    return st.meta["arrays_sha256"]


def load(directory, validate=True):
    d = Path(directory)
    meta = json.loads((d / "state.json").read_text())
    if _sha(d / "state.npz") != meta["arrays_sha256"]:
        raise StateContractError("state arrays do not match the recorded SHA-256")
    with np.load(d / "state.npz") as z:
        arrays = {k: z[k] for k in z.files}
    st = HumanMotionState(meta, arrays)
    if validate:
        st.validate()
    pl = meta.get("backend_payload")
    if pl and pl.get("file") and (d / pl["file"]).exists() and _sha(d / pl["file"]) != pl["sha256"]:
        raise StateContractError("backend payload does not match the recorded SHA-256")
    return st


def save_payload(directory, name, arrays, description):
    """Backend-specific native payload (e.g. SMPL shape), stored beside the state and referenced by SHA-256."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    if p.exists():
        raise FileExistsError(p)
    np.savez(p, **arrays)
    return {"file": name, "sha256": _sha(p), "arrays": sorted(arrays), "description": description}
