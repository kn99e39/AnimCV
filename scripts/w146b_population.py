"""W146B Phase 2: prospectively declared native-rate 3DPW TEST population (before any WHAM benchmark inference).

Reads only the frozen W97 population rows, the official 3DPW reference pickles (population metadata) and the
native image counts.  No S0, HMR 2.0b or WHAM prediction is read.  Writes:
  w146b_population.json      clips, scored rows, context-only frames and cohort labels (evaluation side)
  w146b_inference_plan.json  sequence names and native input intervals only (the sole input of candidate inference)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w146b_core as core  # noqa: E402

W97_POPULATION_SHA = "533895c980a080985444b703f43e0f64046391c76909dea5a2f305a26b34cdb9"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def candidate_windows(n_frames, length, stride):
    starts = list(range(0, max(n_frames - length, 0) + 1, stride))
    if n_frames > length and starts[-1] != n_frames - length:
        starts.append(n_frames - length)
    return [(s, min(s + length, n_frames) - 1) for s in starts]


def select(windows, rule):
    """Deterministic two-pass selection over window dicts {sequence, start, end, rows, counts}."""
    chosen, trace, used = [], [], set()
    totals = defaultdict(int)

    def take(w, why):
        chosen.append(w)
        used.add(w["sequence"])
        for c, k in w["counts"].items():
            totals[c] += k
        trace.append({"sequence": w["sequence"], "start": w["start"], "reason": why, "rows": len(w["rows"])})

    unavailable = []
    for cohort in core.COHORTS:
        pool = [w for w in windows if w["sequence"] not in used and w["counts"][cohort] > 0]
        if not pool:
            if totals[cohort] == 0:
                unavailable.append(cohort)
            continue
        if totals[cohort] >= 60:
            trace.append({"cohort": cohort, "reason": "already covered by earlier clips", "rows": totals[cohort]})
            continue
        best = sorted(pool, key=lambda w: (-w["counts"][cohort], -len(w["rows"]), w["sequence"], w["start"]))[0]
        take(best, f"cohort:{cohort}")
    while sum(len(w["rows"]) for w in chosen) < 1200 and len(chosen) < 12:
        total = sum(len(w["rows"]) for w in chosen)
        pool = [w for w in windows if w["sequence"] not in used and total + len(w["rows"]) <= 2000]
        if not pool:
            break
        need = lambda w: sum(1 for c in core.COHORTS if w["counts"][c] > 0 and totals[c] < 60)  # noqa: E731
        best = sorted(pool, key=lambda w: (-need(w), -len(w["rows"]), w["sequence"], w["start"]))[0]
        take(best, "fill")
    return chosen, trace, unavailable, dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, required=True, help="frozen W97 population.json")
    parser.add_argument("--raw", type=Path, required=True, help="official 3DPW root with sequenceFiles/")
    parser.add_argument("--images", type=Path, required=True, help="official 3DPW imageFiles/")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.population) != W97_POPULATION_SHA:
        raise SystemExit("STOP: the W97 population differs from its pinned identity")
    rule = core.SELECTION_RULE
    L, stride, lead = rule["clip_length_native_frames"], rule["candidate_start_stride"], rule["context_lead_in_native_frames"]
    rows = [r for r in json.loads(args.population.read_text())["rows"] if r["population"] == "3dpw_test"]
    by_seq = defaultdict(list)
    for r in rows:
        by_seq[r["sequence_id"].split(":")[1]].append(r)
    windows, labels_by_seq, seq_meta = [], {}, {}
    for name in sorted(by_seq):
        ref = core.Reference3DPW(args.raw / "sequenceFiles" / "test" / f"{name}.pkl")
        images = sorted((args.images / name).glob("image_*.jpg"))
        n_frames = min(len(images), len(ref.cam))
        if [p.name for p in images[:n_frames]] != [f"image_{i:05d}.jpg" for i in range(n_frames)]:
            raise SystemExit(f"STOP: {name} native image numbering is not contiguous")
        labels = {a: core.cohort_labels(ref, a)[0] for a in range(len(ref.actors))}
        labels_by_seq[name] = labels
        seq_meta[name] = {"native_frames": n_frames, "actors": len(ref.actors), "image_size": list(ref.size)}
        for s, e in candidate_windows(n_frames, L, stride):
            wr = []
            counts = dict.fromkeys(core.COHORTS, 0)
            for r in by_seq[name]:
                f = r["frame_index"]
                if not s <= f <= e:
                    continue
                actor = int(r["sequence_id"].split(":actor")[1])
                A = ref.actors[actor]
                valid = bool(f < len(A["valid"]) and A["valid"][f])
                tags = [c for c in core.COHORTS if valid and labels[actor][c][f]]
                for c in tags:
                    counts[c] += 1
                wr.append({"bank_position": r["bank_position"], "sequence_id": r["sequence_id"], "actor": actor,
                           "frame_index": f, "reference_valid": valid, "cohorts": tags})
            if wr:
                windows.append({"sequence": name, "start": s, "end": e, "rows": wr, "counts": counts})
    chosen, trace, unavailable, totals = select(windows, rule)
    clips = []
    for k, w in enumerate(sorted(chosen, key=lambda w: (w["sequence"], w["start"]))):
        a = max(0, w["start"] - lead)
        scored = sorted({r["frame_index"] for r in w["rows"]})
        clips.append({"clip_id": f"c{k:02d}_{w['sequence']}", "sequence": w["sequence"], "input_frames": [a, w["end"]],
                      "scored_interval": [w["start"], w["end"]], "native_input_frames": w["end"] - a + 1,
                      "scored_native_frames": len(scored),
                      "context_only_native_frames": w["end"] - a + 1 - len(scored),
                      "rows": sorted(w["rows"], key=lambda r: (r["actor"], r["frame_index"])), "cohort_counts": w["counts"]})
    all_rows = [r for c in clips for r in c["rows"]]
    population = {"schema": "animcv_w146b_population_v1", "w97_population_sha256": W97_POPULATION_SHA,
                  "selection_rule": rule, "cohort_rules": core.COHORT_RULES, "cohort_order": list(core.COHORTS),
                  "sequences": seq_meta, "clips": clips, "selection_trace": trace,
                  "unavailable_cohorts": unavailable, "cohort_rows_selected": totals,
                  "totals": {"clips": len(clips), "scored_rows": len(all_rows),
                             "reference_valid_rows": sum(r["reference_valid"] for r in all_rows),
                             "native_input_frames": sum(c["native_input_frames"] for c in clips),
                             "sequence_actors": len({r["sequence_id"] for r in all_rows})}}
    plan = {"schema": "animcv_w146b_inference_plan_v1", "fps": core.FPS,
            "clips": [{"clip_id": c["clip_id"], "sequence": c["sequence"], "input_frames": c["input_frames"]} for c in clips]}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "w146b_population.json").write_text(json.dumps(population, indent=1) + "\n")
    (args.out_dir / "w146b_inference_plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(json.dumps(population["totals"]), json.dumps(totals), "unavailable:", unavailable)
    for c in clips:
        print(c["clip_id"], c["input_frames"], len(c["rows"]), {k: v for k, v in c["cohort_counts"].items() if v})


if __name__ == "__main__":
    main()
