"""Opt-in HMR-native entrypoint (``python -m hmr_native``).  Not reachable from the default motion-tool CLI/GUI.

  reconstruct  --video V --backend wham --subject longest|<track id> --out DIR [--frames A:B]
               genuine frozen inference -> native output (preserved, hashed) -> Human Motion State (DIR/state)
  animate      --state DIR/state --rig baserig --scope matched|full|full_chain --out DIR [--rest-projection none|polar]
               (full_chain = EXPERIMENTAL W151 chain-aware spine candidate, explicit opt-in; default stays full)
               rotation-aware transfer -> W116-compatible Animation State -> Blender Action (.blend) + fresh readback
  run          both, on a host that has the backend runtime, the body model AND Blender

Every output directory must be new.  The backend runtime and licensed body model are referenced by path only
(``--wham-root``/``--wham-python``/``--smpl-model`` or ANIMCV_WHAM_ROOT / ANIMCV_WHAM_PYTHON / ANIMCV_SMPL_MODEL).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _backend(a):
    from .backends import get_backend
    return get_backend(a.backend, wham_root=a.wham_root or os.environ.get("ANIMCV_WHAM_ROOT"),
                       python=a.wham_python or os.environ.get("ANIMCV_WHAM_PYTHON") or sys.executable,
                       smpl_model=a.smpl_model or os.environ.get("ANIMCV_SMPL_MODEL"), device=a.device)


def _frames(spec):
    if not spec:
        return None
    lo, hi = (int(x) for x in spec.split(":"))
    return list(range(lo, hi + 1))


def reconstruct(a):
    from . import state as S
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to reuse {out}")
    be = _backend(a)
    native = be.infer(a.video, out / "native")
    st = be.to_state(native, subject=a.subject if a.subject == "longest" else int(a.subject), frames=_frames(a.frames),
                     out_dir=out / "state", source={"video_sha256": native.provenance["video_sha256"], "video_name": Path(a.video).name,
                                                    "fps": native.provenance["video_fps"], "frames": native.provenance["video_frames"]})
    sha = S.save(st, out / "state")
    rec = {"schema": "animcv_hmr_native_reconstruct_v1", "backend": a.backend, "native_output": str(out / "native/native_output.json"),
           "state": str(out / "state"), "state_arrays_sha256": sha, "subject": st.meta["subject"], "frames": st.frames,
           "unsupported_or_unavailable_fields": {k: v["note"] for k, v in st.meta["field_status"].items() if not v["available"]},
           "numerical_validity": st.meta["numerical_validity"]}
    (out / "reconstruct.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("state_arrays_sha256", "subject", "frames")}))
    return rec


def animate(a):
    from . import action as AC
    from . import state as S
    from . import transfer as TR
    from .chain import CHAIN_SCOPES, chain_transfer
    from .profiles import SCOPES
    if a.rig != "baserig":
        raise SystemExit("supported target rigs: baserig (W126 BaseRig)")
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to reuse {out}")
    st = S.load(a.state)
    profile = SCOPES[a.scope] if a.scope in SCOPES else CHAIN_SCOPES[a.scope]
    rig = TR.load_rig(TR.BASERIG_REST_JSON, a.rest_projection)
    al, A = TR.rig_alignment()
    res = chain_transfer(st, rig, A, profile) if a.scope in CHAIN_SCOPES else TR.transfer(st, rig, A, profile)
    res.provenance["alignment_xyzw"] = al.tolist()
    name = a.name or f"hmr_{a.scope}"
    source = {"kind": "HMR_NATIVE_ROTATION_AWARE", "state_arrays_sha256": st.meta["arrays_sha256"], "profile": profile.profile_id,
              "backend": st.meta["provenance"].get("backend"), "source": st.meta["source"], "subject": st.meta["subject"],
              "translation": "not keyed (camera-relative translation is not verified world motion)"}
    anim = AC.animation_state(st.arrays["source_frame"], profile.channels, res.values, "BaseRig",
                              source, {"kind": "HMR_NATIVE_ISOLATED_CANDIDATE_NOT_A_HISTORICAL_EDIT"})
    prov = {"slice": "animcv_hmr_native_action", "status": "EXPERIMENTAL", "state_id": anim["state_id"],
            "source_frames": [int(st.arrays["source_frame"][0]), int(st.arrays["source_frame"][-1])],
            "frame_rule": "Blender frame = source frame - first + 1", "scene_fps": st.meta["time"]["fps"],
            "transfer": {k: v for k, v in res.provenance.items() if k != "profile"}, "profile": profile.profile_id,
            "unsupported": dict(profile.unsupported),
            "unavailable_state_fields": sorted(k for k, v in st.meta["field_status"].items() if not v["available"])}
    built = AC.build_action(out, name, anim, prov, TR.BASERIG_FBX, TR.BASERIG_REST_JSON, a.blender, fps=int(round(st.meta["time"]["fps"])))
    fk = AC.blender_vs_python(out / f"{name}_readback.json", rig, res.values)
    rec = {"schema": "animcv_hmr_native_animate_v1", "state": str(a.state), "profile": profile.profile_id, "rest_projection": a.rest_projection,
           "animation_state_id": anim["state_id"], "action": built, "blender_vs_python_fk_max_m": fk, "provenance": prov}
    (out / "animate.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({"blend": built["blend"], "frames": built["frames"], "blender_vs_python_fk_max_m": fk}))
    return rec


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m hmr_native", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("reconstruct", "run"):
        s = sub.add_parser(name)
        s.add_argument("--video", required=True)
        s.add_argument("--backend", default="wham", choices=("wham",))
        s.add_argument("--subject", default="longest")
        s.add_argument("--frames", help="native source frame range A:B (inclusive)")
        s.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
        s.add_argument("--wham-root")
        s.add_argument("--wham-python")
        s.add_argument("--smpl-model")
        s.add_argument("--out", required=True)
    for name in ("animate", "run"):
        s = sub.choices[name] if name in sub.choices else sub.add_parser(name)
        if name == "animate":
            s.add_argument("--state", required=True)
            s.add_argument("--out", required=True)
        s.add_argument("--rig", default="baserig")
        s.add_argument("--scope", default="full", choices=("matched", "full", "full_chain"))  # full_chain: W151 opt-in
        s.add_argument("--rest-projection", default="polar", choices=("none", "polar"))  # W150 control: adopted
        s.add_argument("--name")
        s.add_argument("--blender")
    a = p.parse_args(argv)
    if a.cmd == "reconstruct":
        reconstruct(a)
    elif a.cmd == "animate":
        animate(a)
    else:
        base = Path(a.out)
        reconstruct(a)
        a.state, a.out = str(base / "state"), str(base / "animation")
        animate(a)


if __name__ == "__main__":
    main()
