"""Markdown tables for worklog 162 from the stored result files.

    python w162_tables.py part1  --split test --stratum ALL --cols "Qwen3.5=qwen35|correct;WHAM=WHAM|native" [--diff "qwen35|correct - qwen35|none"]
    python w162_tables.py strata --split test --cols ...                                  category scores by observability stratum
    python w162_tables.py part2  --split test --stratum ALL --cols "Qwen3.5=qwen35|correct;P0=P0_s0_train|correct"
    python w162_tables.py arms   --file table_val_seed0.json --stratum VAL --rows "P0|wham;V|ev" [--subs all,active,wham_gt15,wham_lt5]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

RES = Path(os.environ.get("W162_RESULTS", Path(os.environ.get("W162_ROOT", "/ssd/nd/animcv-w162")) / "results"))
QN = {"A1_identity": "A1 which person at the end", "A1_hard": "A1 only when the people change places", "B1_activity": "B1 activity", "B2_gait": "B2 gait", "B3_person_contact": "B3 touches other person",
      "C1_facing": "C1 facing", "C2_higher_hand": "C2 higher hand", "C3_closer_hand": "C3 closer hand", "C4_hand_height": "C4 hand height", "C5_elbow": "C5 elbow", "C6_hand_place": "C6 hand place",
      "C7_front_foot": "C7 front foot", "C8_legs": "C8 legs", "D1_turn": "D1 turn", "D2_hand_vertical": "D2 hand up / down", "D3_playback": "D3 forward / reversed", "D4_move_state": "D4 starts / stops",
      "D5_more_active_hand": "D5 more active hand", "D6_peak_time": "D6 time of highest hand", "E5_visibility": "E5 hand visible",
      "X2_higher_hand": "C2 with picture sides", "X3_closer_hand": "C3 with picture sides", "X4_hand_height": "C4 with picture sides", "X5_elbow": "C5 with picture sides", "X7_front_foot": "C7 with picture sides"}
CATN = {"A": "A subject", "B": "B semantic", "C": "C spatial", "D": "D temporal", "E": "E visibility"}


def clean(s):
    return s.strip().replace("|", " / ")


def cols(s):
    return [tuple(x.split("=", 1)) for x in s.split(";") if x]


def f(v, c, d=2, sign=False):
    if v is None or v != v:
        return "–"
    p = "+" if sign else ""
    return f"{v:{p}.{d}f}" + (f" [{c[0]:.{d}f}, {c[1]:.{d}f}]" if c and c[0] is not None else "")


def head(names):
    print("| | " + " | ".join(names) + " |")
    print("|---" * (len(names) + 1) + "|")


def cmd_part1(a):
    s = json.loads((RES / f"score_part1_{a.split}.json").read_text())[a.stratum]
    C = cols(a.cols)
    head(["n"] + [c[0] for c in C])
    for q in QN:
        r = s["questions"].get(q)
        if not r or not any(c[1] in r for c in C):
            continue
        n = max(r[c[1]]["n"] for c in C if c[1] in r)
        print(f"| {QN[q]} | {n} | " + " | ".join(("**" if r[c[1]]["level"] == "present" else "") + f(r[c[1]]["k"], r[c[1]]["ci"]) + ("**" if r[c[1]]["level"] == "present" else "") if c[1] in r else "–" for c in C) + " |")
    for c0, nm in CATN.items():
        r = s["categories"].get(c0, {})
        if any(c[1] in r for c in C):
            print(f"| **{nm}** | | " + " | ".join(f(r[c[1]]["k"], r[c[1]]["ci"]) if c[1] in r else "–" for c in C) + " |")
    if a.diff:
        D = [x.strip() for x in a.diff.split(";")]
        print()
        head(D)
        for q in list(QN) + list(CATN):
            v = [s["differences"].get(d, {}).get(q) for d in D]
            if any(v):
                print(f"| {QN.get(q, CATN.get(q))} | " + " | ".join(f(x["d"], x["ci"], sign=True) if x else "–" for x in v) + " |")


def cmd_strata(a):
    S = json.loads((RES / f"score_part1_{a.split}.json").read_text())
    C = cols(a.cols)
    st = [k for k in S if isinstance(S[k], dict) and "categories" in S[k]]
    for c in C:
        print(f"\n{c[0]}")
        head(st)
        for q, nm in CATN.items():
            v = [S[k]["categories"].get(q, {}).get(c[1]) for k in st]
            if any(v):
                print(f"| {nm} | " + " | ".join(f(x["k"], x["ci"]) if x else "–" for x in v) + " |")


def cmd_part2(a):
    s = json.loads((RES / f"score_part2_{a.split}.json").read_text())[a.stratum]
    C = cols(a.cols)
    keys = []
    for c in C:
        keys += [k for k in s.get(c[1], {}) if k not in keys]
    head(["n"] + [c[0] for c in C])
    for k in sorted(keys):
        r = [s.get(c[1], {}).get(k) for c in C]
        m = lambda x: x.get("acc") if "k" not in x and "acc" in x else x.get("auroc", x.get("k"))         # noqa: E731
        print(f"| {clean(k)} | {max(x['n'] for x in r if x)} | " + " | ".join(f(m(x), x["ci"]) if x else "–" for x in r) + " |")


def cmd_arms(a):
    s = json.loads((RES / a.file).read_text())["strata"][a.stratum][a.group]
    subs = a.subs.split(",")
    if a.diffs:
        head([f"{q} {u}" for u in subs for q in (("hand", "mpjpe", "root") if u == "all" else ("hand",))])
        for r in a.diffs.split(";"):
            d = s["differences"].get(r.strip())
            if d:
                print(f"| {clean(r)} | " + " | ".join(f(d[u][q]["mean"], d[u][q]["ci"], sign=True) if u in d and q in d[u] else "–" for u in subs for q in (("hand", "mpjpe", "root") if u == "all" else ("hand",))) + " |")
        return
    head([f"{q} {u}" for u in subs for q in (("hand", "mpjpe", "root") if u == "all" else ("hand",))])
    for r in (a.rows.split(";") if a.rows else list(s["means"])):
        d = s["means"].get(r.strip())
        if d:
            print(f"| {clean(r)} | " + " | ".join(f(d[u][q]["mean"], d[u][q]["ci"] if a.ci else None) if u in d and q in d[u] else "–" for u in subs for q in (("hand", "mpjpe", "root") if u == "all" else ("hand",))) + " |")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("part1", "strata", "part2"):
        p = sub.add_parser(n)
        p.add_argument("--split", required=True)
        p.add_argument("--stratum", default="ALL")
        p.add_argument("--cols", required=True)
        p.add_argument("--diff", default="")
    p = sub.add_parser("arms")
    p.add_argument("--file", required=True)
    p.add_argument("--stratum", required=True)
    p.add_argument("--group", default="main")
    p.add_argument("--rows", default="")
    p.add_argument("--diffs", default="")
    p.add_argument("--subs", default="all,active,wham_gt15,wham_lt5")
    p.add_argument("--ci", action="store_true")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
