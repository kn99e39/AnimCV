"""Editable Animation Base output: a W116-compatible Animation State file (``w116_animation_state_v1`` values: quaternion
xyzw per channel and source frame) and a real Blender Action built and read back in fresh Blender processes by the
existing ``src/blender/experimental_action_stage.py`` (unchanged: Object ``rotation_quaternion = rest (x) q``, pose-bone
quaternions, CONSTANT keys, Blender frame = source frame - first + 1, refuses to overwrite, provenance on Object+Action).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "src/blender/experimental_action_stage.py"
DEFAULT_BLENDER = os.environ.get("ANIMCV_BLENDER", "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe")


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def animation_state(frames, channels, values, rig_id, source, op):
    """Same structure and ``state_id`` digest rule as W116 ``make_state``."""
    st = {"schema": "w116_animation_state_v1", "parent_id": None, "rig_id": rig_id, "frames": [int(f) for f in frames],
          "channels": list(channels), "values": {c: [[float(x) for x in q] for q in np.asarray(values[c])] for c in channels},
          "op": op, "source": source}
    st["state_id"] = hashlib.sha256(_canon({k: v for k, v in st.items() if k != "state_id"})).hexdigest()
    return st


def write_states_file(path, name, st, rig="w105"):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    body = {"rig": rig, "states": {name: {k: st[k] for k in ("state_id", "frames", "channels", "values")}}}
    path.write_text(json.dumps(body, indent=1, sort_keys=True, allow_nan=False))
    return path


def run_blender(mode, log, blender=None, **kw):
    argv = [blender or DEFAULT_BLENDER, "-b", "-t", "2", "--python-exit-code", "1", "-P", str(STAGE), "--", mode]
    for k, v in kw.items():
        argv += ["--" + k.replace("_", "-"), str(v)]
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    Path(log).write_text(" ".join(argv) + "\n" + r.stdout[-20000:] + "\n" + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"Blender {mode} exited {r.returncode}; see {log}")
    return argv


def build_action(out_dir, name, st, provenance, rig_fbx, rest_json, blender=None, fps=30):
    """Build ``<name>.blend`` (one Action on the armature) and read it back in a fresh process."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    states = write_states_file(out / f"{name}_state_for_blender.json", name, st)
    (out / f"{name}_provenance.json").write_text(json.dumps(provenance, indent=1, sort_keys=True))
    blend = out / f"{name}.blend"
    argv = [run_blender("build_blend", out / f"{name}_build.log", blender, rig=rig_fbx, rest=rest_json, states=states, state_name=name,
                        action_name=f"AnimCV_HMR {name} {st['state_id'][:12]}", out_blend=blend,
                        provenance=out / f"{name}_provenance.json", report=out / f"{name}_build.json", fps=fps),
            run_blender("readback", out / f"{name}_readback.log", blender, blend=blend, report=out / f"{name}_readback.json",
                        subframes="0.25,0.5,0.75")]
    build = json.loads((out / f"{name}_build.json").read_text())
    rb = json.loads((out / f"{name}_readback.json").read_text())
    return {"blend": str(blend), "blend_sha256": rb["blend_sha256"], "build_equals_readback":
            build["blend_sha256"] == rb["blend_sha256"] and build["value_digest"] == rb["value_digest"],
            "value_digest": rb["value_digest"], "action": rb["action_name"], "frames": len([f for f in rb["frames"] if f["subframe"] == 0.0]),
            "argv": argv}


def readback_frames(readback_json):
    rb = json.loads(Path(readback_json).read_text())
    return rb, [f for f in rb["frames"] if float(f.get("subframe", 0.0)) == 0.0]


def blender_vs_python(readback_json, rig, values):
    """Max distance (m) between Blender world head/tail and the Python armature FK of the KEYED channel values
    (the quaternions Blender receives), placed by Blender's matrix_world."""
    from .rotation import xyzw_to_matrix
    from .transfer import armature_fk
    basis = {c: xyzw_to_matrix(np.asarray(v, float)) for c, v in values.items() if c != "__object__"}
    _, fr = readback_frames(readback_json)
    _, H, Tl = armature_fk(rig, basis, T=len(fr))
    worst = 0.0
    for i, f in enumerate(fr):
        M = np.asarray(f["matrix_world"], float)
        for b, hp in f["world"].items():
            if b in H:
                worst = max(worst, float(np.linalg.norm(M[:3, :3] @ H[b][i] + M[:3, 3] - hp["head"])),
                            float(np.linalg.norm(M[:3, :3] @ Tl[b][i] + M[:3, 3] - hp["tail"])))
    return worst
