"""W154 committed evidence: aggregate-only result JSON from the private run summaries (local, no per-item data).

Inputs (copied from vislab70 into the gitignored result/w154/): analysis.json (or analysis_frozen.json), stage0.json,
gate.json, items_summary.json, gpu_jobs.jsonl, eval_frozen.json, optional eval_ft.json / train report.
Output: examples/experimental_body_frame/w154_result.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / "examples/experimental_body_frame/w154_declaration.json"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def r4(x):
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, list):
        return [r4(v) for v in x]
    return x


def J(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=str(ROOT / "result/w154"))
    ap.add_argument("--out", default=str(ROOT / "examples/experimental_body_frame/w154_result.json"))
    a = ap.parse_args()
    s = Path(a.src)
    an = J(s / "analysis.json") or J(s / "analysis_frozen.json")
    jobs = [json.loads(l) for l in (s / "gpu_jobs.jsonl").read_text().splitlines() if l.strip()]
    for pop in ("EVAL_FRESH", "EVAL_UNUSED", "VAL_SELECT"):
        for m, f in an[pop].get("format", {}).items():
            f["examples"] = f["examples"][:4]
    st0 = J(s / "stage0.json") or {}
    out = {
        "schema": "animcv.w154.result.v1",
        "batch": "W154 targeted VLM fine-tuning for temporal spatial understanding (native Qwen3-VL-8B answers)",
        "branch": "Dual_Stage_Generator",
        "declaration": {"path": str(DECL.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(DECL),
                        "frozen_sha256": (s / "declaration_freeze.txt").read_text().split()[2] if (s / "declaration_freeze.txt").exists() else None},
        "gpu": {"device": "vislab70 RTX 3080 Ti (device 1)", "jobs": [{k: j[k] for k in ("label", "seconds", "rc")} for j in jobs],
                "total_seconds": sum(j["seconds"] for j in jobs), "ceiling_seconds": 7200},
        "populations": J(s / "items_summary.json"),
        "stage0": {k: v for k, v in st0.items() if k not in ("native_generation",)} | (
            {"native_generation": {"parsed_frac": st0["native_generation"]["parsed_frac"]}} if "native_generation" in st0 else {}),
        "eval_runs": {"frozen": J(s / "eval_frozen.json"), "fine_tuned": J(s / "eval_ft.json")},
        "stage2_gate": J(s / "gate.json"),
        "training": J(s / "train_report.json"),
        "analysis": an,
        "verdict": an.get("verdict"),
        "privacy": "aggregate metrics only; items, answers, crops, scores, generations, LoRA weights stay private on vislab70",
    }
    Path(a.out).write_text(json.dumps(r4(out), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", a.out, "verdict", out["verdict"])


if __name__ == "__main__":
    main()
