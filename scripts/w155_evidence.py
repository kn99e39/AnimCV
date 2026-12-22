"""W155 committed evidence: aggregate-only result JSON from the private run summaries (local, no per-item data).

Inputs (copied from vislab70 into the gitignored result/w155/): analysis.json, stage0.json, stage0_w153_reproduction.json,
extract.json, train_*.json, native.json, gpu_jobs.jsonl, declaration_freeze.txt.
Output: examples/experimental_body_frame/w155_result.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECL = ROOT / "examples/experimental_body_frame/w155_declaration.json"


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
    ap.add_argument("--src", default=str(ROOT / "result/w155"))
    ap.add_argument("--out", default=str(ROOT / "examples/experimental_body_frame/w155_result.json"))
    a = ap.parse_args()
    s = Path(a.src)
    an = J(s / "analysis.json")
    jobs = [json.loads(l) for l in (s / "gpu_jobs.jsonl").read_text().splitlines() if l.strip()]
    trains = sorted(s.glob("train_*.json"))
    train = J(trains[-1]) if trains else None
    if train:
        train = {k: v for k, v in train.items() if k != "log"}
    freeze = s / "declaration_freeze.txt"
    out = {
        "schema": "animcv.w155.result.v1",
        "batch": "W155 latent semantic decoding and temporal information attribution (Qwen3-VL-8B latents, W154 LoRA frozen)",
        "branch": "Dual_Stage_Generator",
        "declaration": {"path": str(DECL.relative_to(ROOT)).replace("\\", "/"), "sha256": sha(DECL),
                        "frozen_sha256": freeze.read_text().split()[2] if freeze.exists() else None},
        "gpu": {"device": "vislab70 RTX 3080 Ti (device 1)", "jobs": [{k: j[k] for k in ("label", "seconds", "rc")} for j in jobs],
                "total_seconds": sum(j["seconds"] for j in jobs), "ceiling_seconds": 7200},
        "stage0": J(s / "stage0.json"),
        "stage0_w153_reproduction": J(s / "stage0_w153_reproduction.json"),
        "extraction": J(s / "extract.json"),
        "training": train,
        "native_scoring": J(s / "native.json"),
        "analysis": an,
        "verdicts": {k: v["verdict"] for k, v in an["verdicts"].items()},
        "privacy": "aggregate metrics only; latents, items, crops, predictions, decoder and LoRA weights stay private on vislab70",
    }
    Path(a.out).write_text(json.dumps(r4(out), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", a.out, out["verdicts"])


if __name__ == "__main__":
    main()
