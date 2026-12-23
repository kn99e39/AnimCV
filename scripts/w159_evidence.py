#!/usr/bin/env python3
"""W159 evidence: aggregate the private run outputs (result/w159, gitignored) into the committed
``examples/experimental_body_frame/w159_result.json``.  Aggregates only: no per-frame poses, joints, rotations,
predictions or 3DPW-derived arrays are written.

  PYTHONPATH="src;scripts" .venv_build_full/Scripts/python.exe scripts/w159_evidence.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "result/w159"
DST = ROOT / "examples/experimental_body_frame/w159_result.json"
DECL = ROOT / "examples/experimental_body_frame/w159_declaration.json"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _strip(o):
    """Drop private per-row arrays (keys starting with '_') and keep scalars / small dicts."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list):
        return [_strip(v) for v in o] if len(o) <= 64 else {"len": len(o)}
    return o


def _jsonl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    states = json.loads((OUT / "states.json").read_text())
    rig = json.loads((OUT / "rig_metrics.json").read_text())
    ev = {"schema": "animcv_w159_result_v1", "batch": "W159 Rigged Animation Readiness",
          "declaration": {"path": str(DECL.relative_to(ROOT)).replace("\\", "/"), "sha256": _sha(DECL),
                          "freeze_log": (OUT / "declaration_freeze.txt").read_text() if (OUT / "declaration_freeze.txt").exists() else None},
          "clips": [{k: c[k] for k in ("clip_id", "kind", "sequence", "actor", "interval", "w158_review_cases")} for c in plan["clips"]],
          "state_level": {"contract": states["contract"], "not_observable_kept_native": states["not_observable_kept_native"],
                          "interpolation": states["interpolation"],
                          "clips": {cid: {k: v for k, v in c.items() if k != "state_sha256"} for cid, c in states["clips"].items()}},
          "rig_level": {"profile": rig["profile"], "rest_projection": rig["rest_projection"], "pooled": rig["pooled"],
                        "retained_fraction": rig["retained_fraction"], "clips": _strip(rig["clips"]),
                        "post_hoc_diagnostics": ["vs_reference.root_orientation_err_deg_mean", "vs_reference.root_orientation_rows_err_gt_45",
                                                 "vs_reference.thorax_orientation_err_deg_mean", "pooled.B_minus_A_root", "pooled.C6_minus_A_root"]}}
    if (OUT / "stage0" / "stage0.json").exists():
        s0 = json.loads((OUT / "stage0" / "stage0.json").read_text())
        ev["stage0"] = _strip({k: s0[k] for k in s0 if k not in ("inspect",)})
    if (OUT / "check.json").exists():
        ev["rig_integrity_blender"] = json.loads((OUT / "check.json").read_text())
    jobs = _jsonl(OUT / "blender_jobs.jsonl")
    by = {}
    for j in jobs:
        by.setdefault(j["mode"], [0, 0.0])
        by[j["mode"]][0] += 1
        by[j["mode"]][1] += j["seconds"]
    ev["resources"] = {"blender_local_rtx5080": {m: {"calls": n, "seconds": round(t, 1)} for m, (n, t) in by.items()},
                       "blender_total_seconds": round(sum(t for _, t in by.values()), 1),
                       "gpu_idle_checks_before_every_call": True}
    if (OUT / "gpu_jobs.jsonl").exists():
        ev["resources"]["vislab70_gpu1_jobs"] = _jsonl(OUT / "gpu_jobs.jsonl")
    rr = sorted((OUT / "render").glob("*/*/render_report.json")) if (OUT / "render").exists() else []
    ev["renders"] = {"reports": len(rr), "frames_rendered": sum(json.loads(p.read_text())["rendered"] for p in rr)}
    vids = sorted((OUT / "videos").glob("*.mp4")) if (OUT / "videos").exists() else []
    ev["videos"] = [{"name": v.name, "bytes": v.stat().st_size} for v in vids]
    dv = sorted((OUT / "videos" / "diagnostics").glob("*.mp4")) if (OUT / "videos" / "diagnostics").exists() else []
    ev["diagnostic_videos"] = [{"name": v.name, "bytes": v.stat().st_size} for v in dv]
    assets = sorted((OUT / "assets").glob("*/*.fbx")) if (OUT / "assets").exists() else []
    ev["assets"] = [{"name": f"{a.parent.name}/{a.name}", "bytes": a.stat().st_size, "sha256": _sha(a)} for a in assets]
    DST.write_text(json.dumps(ev, indent=1, default=float))
    print(DST, DST.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
