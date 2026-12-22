"""W155 data (vislab70 WHAM env, CPU): decoder training labels, decoder queries, the second-frame swap set and the
clarified-flexion native diagnostic.  Labels come from reference joints only; model jobs read queries / items, never
labels (except the declared VALIDATION labels for checkpoint selection).

  labels   TRAIN_ADAPT: presented pairs (t, t + d), d in +-[4..16], both frames cached; VAL_SELECT: d = +-8.
           -> <out>/labels_<ROLE>.npz  (pair index, t, u, one int8 label vector per family; AMBIG = -1)
  queries  decoder queries for every W154 temporal item (EVAL_FRESH, EVAL_UNUSED, VAL_SELECT) and every swap item:
           qid, pop, pair, root, frames, family, subject  -> <out>/queries.json  (no labels)
  swap     first frame and joint query fixed; a second frame u from the same actor window (|u - t| in [4, 16],
           u != t + 8) whose label differs from the matched (t, t + 8) label; contrast priority declared
           -> <out>/swap.items.json (native: same text / option order as the matched W154 item),
              <out>/swap.answers.json (labels; analysis only)
  flexc    clarified-flexion native items for the W154 C_flex fwd / rev groups (explicit angle semantics; same
           option order / labels as the matched item) -> <out>/flexc.items.json, <out>/flexc.answers.json
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import w153_relations as REL  # noqa: E402
import w154_data as W154D  # noqa: E402
import w154_qa as QA  # noqa: E402
import w155_decode as DEC  # noqa: E402

W153 = Path("/ssd/nd/animcv-w153")
W154 = Path("/ssd/nd/animcv-w154")
TRAIN_OFFSETS = [d for d in range(-16, 17) if abs(d) >= 4]
SEED = 155


def plan():
    return json.loads((W153 / "samples.json").read_text())["pairs"]


def unused_pairs():
    out = []
    for x in json.loads((W154 / "fresh" / "index.json").read_text())["pairs"]:
        z = np.load(Path(x["root"]) / f"{x['pair']}.npz")
        out.append(dict(x, static=[int(t) for t in np.where(z["sample_valid"])[0]]))
    return out


# ------------------------------------------------------------------------------------------------- labels ---
def _labels_one(args):
    x, offsets = args
    S = W154D.Src(x)
    fr = set(x["static"])
    rows = []
    for t in x["static"]:
        for d in offsets:
            u = t + d
            if u in fr:
                rows.append((t, u, DEC.label_vectors(S.P[t], S.P[u], S.uv[t], S.uv[u])))
    return x["pair"], rows


def cmd_labels(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    P = plan()
    for role, offs in (("TRAIN_ADAPT", TRAIN_OFFSETS), ("VAL_SELECT", [-8, 8])):
        xs = [x for x in P if x["role"] == role]
        with Pool(a.workers) as pool:
            res = pool.map(_labels_one, [(x, offs) for x in xs])
        names = [p for p, _ in res]
        pi, T, U, L = [], [], [], {f: [] for f in DEC.TEMPORAL_FAMS}
        for k, (_, rows) in enumerate(res):
            for t, u, lv in rows:
                pi.append(k)
                T.append(t)
                U.append(u)
                for f in DEC.TEMPORAL_FAMS:
                    L[f].append(lv[f])
        np.savez(out / f"labels_{role}.npz", pairs=np.array(names), pair_idx=np.array(pi, np.int16), t=np.array(T, np.int16),
                 u=np.array(U, np.int16), **{f: np.stack(v) for f, v in L.items()})
        print(role, len(T), {f: np.bincount(np.stack(v).ravel() + 1).tolist() for f, v in L.items()}, flush=True)


# ------------------------------------------------------------------------------------------------- swap ---
def _contrast(c0, c1, fam):
    none = QA.NONE_CLASS[fam]
    if c0 == c1 or c1 == QA.AMBIG:
        return None
    if c0 != none and c1 != none:
        return "opposite" if QA.REVERSE[fam][c0] == c1 else "other_direction"
    return "moving_vs_still"


PRIORITY = {"opposite": 0, "moving_vs_still": 1, "other_direction": 2}


def cmd_swap(a):
    out = Path(a.out)
    rng = np.random.default_rng(SEED)
    frames = {x["pair"]: set(x["static"]) for x in plan() if x["role"] == "EVAL_FRESH"}
    frames.update({x["pair"]: set(x["static"]) for x in unused_pairs()})
    srcs = {}
    items, answers = [], []
    for pop in ("EVAL_FRESH", "EVAL_UNUSED"):
        its = {x["id"]: x for x in json.loads((W154 / "items" / f"{pop}.items.json").read_text())}
        for an in json.loads((W154 / "items" / f"{pop}.answers.json").read_text()):
            if an["kind"] != "fwd" or an["family"] not in QA.PRIMARY:
                continue
            it = its[an["id"]]
            t, b = an["frames"]
            if it["pair"] not in srcs:
                srcs[it["pair"]] = W154D.Src({"root": it["root"], "pair": it["pair"]})
            S = srcs[it["pair"]]
            sub = tuple(an["subject"]) if isinstance(an["subject"], list) else an["subject"]
            cands = []
            for u in range(t - 16, t + 17):
                if abs(u - t) < 4 or u == b or u not in frames[it["pair"]]:
                    continue
                c1 = QA.temporal_labels(S.P[t], S.P[u], S.uv[t], S.uv[u])[an["family"]][sub]
                k = _contrast(an["label"], c1, an["family"])
                if k is not None:
                    cands.append((PRIORITY[k], u, c1, k))
            if not cands:
                continue
            best = min(c[0] for c in cands)
            cands = [c for c in cands if c[0] == best]
            _, u, c1, kind = cands[int(rng.integers(len(cands)))]
            sid = len(items)
            items.append({"id": sid, "pop": pop, "root": it["root"], "pair": it["pair"], "frames": [t, u], "text": it["text"], "letters": it["letters"]})
            answers.append({"id": sid, "pop": pop, "pair": it["pair"], "sequence": an["sequence"], "frames": [t, u], "family": an["family"],
                            "subject": an["subject"], "order": an["order"], "label": int(c1), "contrast": kind, "matched_id": an["id"],
                            "matched_label": an["label"], "group": an["group"], "offset": int(u - t)})
    (out / "swap.items.json").write_text(json.dumps(items) + "\n")
    (out / "swap.answers.json").write_text(json.dumps(answers) + "\n")
    from collections import Counter
    print(len(items), Counter((x["pop"], x["family"], x["contrast"]) for x in answers))


# ------------------------------------------------------------------------------------------------- flexc ---
FLEXC_Q = "From the first to the second image, how did the angle at the person's {X} change?"
FLEXC_OPTS = {
    "knee": ("the {X} bent more: the angle at the {X} became smaller", "the {X} straightened: the angle at the {X} became larger"),
    "elbow": ("the {X} bent more: the angle at the {X} became smaller", "the {X} straightened: the angle at the {X} became larger"),
    "hip": ("the thigh moved closer to the torso: the angle between the thigh and the torso became smaller",
            "the thigh moved away from the torso: the angle between the thigh and the torso became larger"),
    "shoulder": ("the upper arm moved further away from the side of the torso (the arm was raised)",
                 "the upper arm moved closer to the side of the torso (the arm was lowered)"),
    "trunk": ("the neck and head bent further away from the line of the lower back",
              "the neck and head came more in line with the lower back"),
}


def flexc_prompt(subject, order):
    kind = [k for k in FLEXC_OPTS if k in subject][0]
    opts = [o.format(X=subject) for o in FLEXC_OPTS[kind]] + ["no clear change"]
    text = QA.TEMPORAL_PREFIX["train"] + " " + FLEXC_Q.format(X=subject)
    lines = [f"{QA.LETTERS[k]}. {opts[c]}" for k, c in enumerate(order)]
    return text + "\n" + "\n".join(lines) + "\n" + QA.INSTRUCTION, QA.LETTERS[:len(order)]


def cmd_flexc(a):
    out = Path(a.out)
    items, answers = [], []
    for pop in ("EVAL_FRESH", "EVAL_UNUSED"):
        its = {x["id"]: x for x in json.loads((W154 / "items" / f"{pop}.items.json").read_text())}
        for an in json.loads((W154 / "items" / f"{pop}.answers.json").read_text()):
            if an["family"] != "C_flex" or an["kind"] not in ("fwd", "rev"):
                continue
            it = its[an["id"]]
            text, letters = flexc_prompt(an["subject"], an["order"])
            k = len(items)
            items.append({"id": k, "pop": pop, "root": it["root"], "pair": it["pair"], "frames": it["frames"], "text": text, "letters": letters})
            answers.append(dict(an, id=k, pop=pop, matched_id=an["id"]))
    (out / "flexc.items.json").write_text(json.dumps(items) + "\n")
    (out / "flexc.answers.json").write_text(json.dumps(answers) + "\n")
    print(len(items))


# ------------------------------------------------------------------------------------------------- queries ---
def cmd_queries(a):
    out = Path(a.out)
    q = []
    for pop in ("VAL_SELECT", "EVAL_FRESH", "EVAL_UNUSED"):
        its = {x["id"]: x for x in json.loads((W154 / "items" / f"{pop}.items.json").read_text())}
        for an in json.loads((W154 / "items" / f"{pop}.answers.json").read_text()):
            if an["family"] not in DEC.TEMPORAL_FAMS:
                continue
            it = its[an["id"]]
            q.append({"qid": f"{pop}:{an['id']}", "pop": pop, "pair": it["pair"], "root": it["root"], "frames": it["frames"],
                      "family": an["family"], "subject": an["subject"]})
    for an, it in zip(json.loads((out / "swap.answers.json").read_text()), json.loads((out / "swap.items.json").read_text())):
        q.append({"qid": f"SWAP:{an['id']}", "pop": "SWAP_" + an["pop"], "pair": it["pair"], "root": it["root"], "frames": it["frames"],
                  "family": an["family"], "subject": an["subject"]})
    (out / "queries.json").write_text(json.dumps(q) + "\n")
    from collections import Counter
    print(len(q), Counter(x["pop"] for x in q))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("labels", "swap", "flexc", "queries"):
        p = sp.add_parser(n)
        p.add_argument("--out", required=True)
        if n == "labels":
            p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"labels": cmd_labels, "swap": cmd_swap, "flexc": cmd_flexc, "queries": cmd_queries}[a.cmd](a)


if __name__ == "__main__":
    main()
