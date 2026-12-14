"""W148: model-facing item lists (labels stripped) and the Stage-0 feasibility set (PROBE split only).

items_eval.json  : every generation item of NEW / HDHP / DEV with only {item, tid, readout, images, prompt,
                   max_new_tokens, n_queries}; no label, reference, population tag or source identity.
items_feat.json  : single-image prefill items for frozen-feature capture: every PROBE crop plus the A-condition crop
                   of every evaluation target (prompt = the SK2D prompt).
items_stage0.json: parse / latency feasibility items built ONLY from PROBE-split (3DPW train/validation) crops and
                   PROBE reference geometry; never an evaluation target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import w148_contract as C

KEEP = ("item", "tid", "readout", "images", "prompt", "max_new_tokens")
# Preflight correction (Stage 0, PROBE split only, before any evaluation item was run): 7/8 SK2D and 4/8 SK3D answers
# were cut at the 300/330 new-token cap while still emitting valid JSON; caps raised.  No other change.
# In-run measurement correction (after 185 of 3,365 evaluation responses, 302 s, before any response was scored against a
# label): text-only Condition D answers were emitted as indented multi-line JSON and every D REL answer stopped exactly at
# the 110-token cap (truncated, unparseable).  Caps raised for every readout; prompts, items and labels unchanged.  Only
# responses that reached their cap are discarded and re-run (greedy decoding: an answer that ended before its cap is
# unchanged by a larger cap).
MAX_NEW_OVERRIDE = {"SK2D": 450, "SK3D": 520, "REL": 200, "ORI": 220, "TEMP": 220, "MATCH": 64, "REGION": 40}


def strip(it):
    out = {k: it[k] for k in KEEP}
    out["max_new_tokens"] = MAX_NEW_OVERRIDE.get(it["readout"], it["max_new_tokens"])
    if it["readout"] == "REL":
        out["n_queries"] = it["prompt"].count(", B = ")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    args = ap.parse_args()
    man = json.loads((args.dataset / "manifest.json").read_text())
    refs = json.loads((args.dataset / "references.json").read_text())
    ev = [strip(i) for i in man["items"] if i["readout"] != "FEAT"]
    for it in ev:
        assert "UNAVAILABLE" not in it["prompt"]
    feat = [strip(i) for i in man["items"] if i["readout"] == "FEAT"]
    feat += [{**strip(i), "item": "f" + i["item"]} for i in man["items"] if i["condition"] == "A" and i["readout"] == "SK2D"]
    probe = [r for r in refs.values() if r["pop"] == "PROBE"]
    rng = np.random.default_rng(1480)
    pick = [probe[i] for i in rng.choice(len(probe), 8, replace=False)]
    plans = C.query_plan(len(pick), 1481)
    s0 = []

    def add(r, readout, images, prompt, mx):
        it = {"item": f"s{len(s0):03d}", "tid": r["tid"], "readout": readout, "images": images, "prompt": prompt,
              "max_new_tokens": mx}
        if readout == "REL":
            it["n_queries"] = prompt.count(", B = ")
        s0.append(it)
    for r, plan in zip(pick, plans):
        im = r["image_A"]
        j = np.asarray(r["j_cam"])
        view = C.canon_to_view(j - j[0]) * 1000.0
        av = np.ones(17, bool)
        blk = C.numeric3d_block(view, av)
        add(r, "SK2D", [im], C.prompt_sk2d(), 300)
        add(r, "SK3D", [im], C.prompt_sk3d(), 330)
        add(r, "REL", [im], C.prompt_rel(plan["queries"]), 110)
        add(r, "ORI", [im], C.prompt_ori(), 160)
        add(r, "TEMP", [im] * 5, C.prompt_temp(5, 0.2), 150)
        add(r, "MATCH", [im], C.prompt_match(blk), 40)
        add(r, "REGION", [im], C.prompt_region(blk), 24)
        add(r, "REL", [im], C.prompt_rel(plan["queries"], C.numeric2d_block(np.asarray(r["uv1000"]), av)), 110)
        add(r, "ORI", [], C.prompt_ori(blk).replace(C._TARGET, "No image is given. The target person is described by the 3D data below."), 160)
    for name, obj in (("items_eval.json", ev), ("items_feat.json", feat), ("items_stage0.json", s0)):
        (args.dataset / name).write_text(json.dumps(obj))
        print(name, len(obj))


if __name__ == "__main__":
    main()
