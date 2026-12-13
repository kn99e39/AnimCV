"""W147 analysis: capability metrics, source/geometry dependence, probe recoverability, selection utility and gates.

Reads the frozen dataset manifest/geometry, the declaration and the VLM response caches.  Reference labels and window
errors are used ONLY here (scoring); the oracle is computed here and never fed back into any selector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import w147_core as wc

N_BOOT, BOOT_SEED = 2000, 147
PREFERENCE = {"WHAM": 2, "HMR": 1, "S0": 0}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ bootstrap ----------------------------------------
def boot(clusters, rows, stat, n_boot=N_BOOT, seed=BOOT_SEED):
    """Cluster bootstrap (resample sequences) of an arbitrary statistic over row lists."""
    if not rows:
        return {"n": 0}
    keys = sorted(set(clusters))
    groups = {k: [r for c, r in zip(clusters, rows) if c == k] for k in keys}
    point = stat(rows)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sample = [r for k in rng.choice(keys, len(keys)) for r in groups[k]]
        v = stat(sample)
        if v is not None and np.isfinite(v):
            vals.append(v)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan))
    return {"n": len(rows), "clusters": len(keys), "value": None if point is None else float(point), "ci95": [float(lo), float(hi)]}


def mean_stat(rows):
    return float(np.mean(rows)) if rows else None


# ------------------------------------------------------------------ responses ----------------------------------------
def load_responses(d):
    out = {}
    p = Path(d) / "responses.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            out[r["item"]] = r["parsed"]
    return out


def chosen(item, parsed):
    """Map a pair answer to the underlying candidate ('a'/'b'), 'abstain' or 'invalid' -- position-free."""
    if parsed == "X":
        return item["x_is"]
    if parsed == "Y":
        return "b" if item["x_is"] == "a" else "a"
    return "abstain" if parsed == wc.UNDET else "invalid"


def correct_candidate(item):
    t = item["target"]
    if t == wc.UNDET:
        return wc.UNDET
    return item["x_is"] if t == "X" else ("b" if item["x_is"] == "a" else "a")


def family_key(it):
    return (it["segment"], it["kind"], it["condition"], it.get("swap_of"), it.get("donor"), tuple(it.get("pair_sources") or ()))


def families(items, resp):
    fam = defaultdict(dict)
    for it in items:
        if it["task"] == "pair" and it["item"] in resp:
            fam[family_key(it)][it["order"]] = it
    out = []
    for key, f in fam.items():
        if set(f) != {"primary", "reversed"}:
            continue
        p, r = f["primary"], f["reversed"]
        cp, cr = chosen(p, resp[p["item"]]), chosen(r, resp[r["item"]])
        if cp == cr and cp in ("a", "b", "abstain"):
            dec = cp
        else:
            dec = "inconsistent"
        cc = correct_candidate(p)
        assert cc == correct_candidate(r), "order reversal changed the correct candidate"
        out.append({"key": key, "segment": p["segment"], "sequence": p["sequence"], "kind": p["kind"], "condition": p["condition"],
                    "swap_of": p.get("swap_of"), "donor": p.get("donor"), "pair_sources": p.get("pair_sources"),
                    "part_labels": p.get("part_labels"), "correct": cc, "decision": dec,
                    "items": [(p["item"], resp[p["item"]]), (r["item"], resp[r["item"]])],
                    "item_correct": [resp[p["item"]] == p["target"], resp[r["item"]] == r["target"]],
                    "x_answers": [resp[p["item"]] == "X", resp[r["item"]] == "X"]})
    return out


def pair_summary(fams):
    det = [f for f in fams if f["correct"] != wc.UNDET]
    und = [f for f in fams if f["correct"] == wc.UNDET]
    cl = [f["sequence"] for f in det]
    res = {"families": len(fams), "determined": len(det), "undetermined": len(und)}
    if det:
        res["order_consistent_accuracy"] = boot(cl, [float(f["decision"] == f["correct"]) for f in det], mean_stat)
        res["item_accuracy"] = float(np.mean([x for f in det for x in f["item_correct"]]))
        res["decisions"] = dict(Counter("correct" if f["decision"] == f["correct"] else f["decision"] if f["decision"] in ("abstain", "inconsistent", "invalid") else "wrong" for f in det))
    allx = [x for f in fams for x in f["x_answers"]]
    res["answer_X_rate"] = float(np.mean(allx)) if allx else None
    res["order_inconsistent_rate"] = float(np.mean([f["decision"] == "inconsistent" for f in fams])) if fams else None
    if und:
        res["undetermined_abstention_rate"] = float(np.mean([f["decision"] == "abstain" for f in und]))
        res["undetermined_decisions"] = dict(Counter(f["decision"] for f in und))
    return res


# ------------------------------------------------------------------ fields --------------------------------------------
def balanced_accuracy(rows, field):
    classes = sorted({r[0] for r in rows})
    if not classes:
        return None
    return float(np.mean([np.mean([p == t for t, p in rows if t == c]) for c in classes]))


def field_summary(items, resp):
    out = {}
    for f in wc.FIELDS:
        det = [(it["target"][f], resp[it["item"]][f], it["sequence"]) for it in items if it["item"] in resp and it["target"][f] != wc.UNDET]
        und = [resp[it["item"]][f] for it in items if it["item"] in resp and it["target"][f] == wc.UNDET]
        k = len({t for t, _, _ in det})
        rows = [(t, p) for t, p, _ in det]
        res = {"determined": len(det), "classes": k, "chance_balanced": 1.0 / k if k else None,
               "label_distribution": dict(Counter(t for t, _, _ in det)),
               "prediction_distribution": dict(Counter(p for _, p, _ in det)),
               "accuracy": float(np.mean([t == p for t, p in rows])) if rows else None,
               "balanced_accuracy": boot([s for _, _, s in det], rows, lambda rr: balanced_accuracy(rr, f)),
               "coverage": float(np.mean([p not in (wc.UNDET, "INVALID") for _, p in rows])) if rows else None,
               "majority_accuracy": (max(Counter(t for t, _ in rows).values()) / len(rows)) if rows else None,
               "undetermined_items": len(und), "undetermined_abstention": float(np.mean([p == wc.UNDET for p in und])) if und else None}
        b = res["balanced_accuracy"]
        res["grounded"] = bool(k and b.get("ci95") and b["ci95"][0] > 1.0 / k + 0.10)
        out[f] = res
    out["invalid_rate"] = float(np.mean([any(v == "INVALID" for v in resp[it["item"]].values()) for it in items if it["item"] in resp])) if items else None
    return out


# ------------------------------------------------------------------ probe ---------------------------------------------
def ridge_probe(X, y, groups, lam=100.0):
    """Leave-one-group-out ridge classifier (dual form).  y in {-1,+1}.  Returns accuracy and per-fold count."""
    X, y, groups = np.asarray(X, np.float64), np.asarray(y, float), np.asarray(groups)
    pred = np.zeros(len(y))
    for g in sorted(set(groups.tolist())):
        tr, te = groups != g, groups == g
        if tr.sum() < 10 or len(set(y[tr].tolist())) < 2:
            pred[te] = np.sign(np.mean(y[tr]) or 1.0)
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        A, B = (X[tr] - mu) / sd, (X[te] - mu) / sd
        yc = y[tr] - y[tr].mean()
        alpha = np.linalg.solve(A @ A.T + lam * np.eye(len(A)), yc)
        pred[te] = np.sign(B @ (A.T @ alpha) + y[tr].mean())
    pred[pred == 0] = 1
    return {"n": int(len(y)), "accuracy": float(np.mean(pred == y)), "majority": float(max(np.mean(y == 1), np.mean(y == -1)))}


def probe_report(items_by_id, probe_npz, seg_clip):
    if probe_npz is None or not Path(probe_npz).exists():
        return None
    z = np.load(probe_npz)
    keys = set(z.files)
    out = {}
    tasks = {"C_pair_X_correct": lambda it: it["task"] == "pair" and it["condition"] == "C_source_candidates" and it["target"] in ("X", "Y"),
             "B_pair_X_correct": lambda it: it["task"] == "pair" and it["condition"] == "B_candidate_only" and it["target"] in ("X", "Y"),
             "A_left_hand_side": lambda it: it["condition"] == "A_source" and it["target"]["left_hand_side"] != wc.UNDET,
             "A_closer_hand": lambda it: it["condition"] == "A_source" and it["target"]["closer_hand"] != wc.UNDET}
    label = {"C_pair_X_correct": lambda it: 1 if it["target"] == "X" else -1,
             "B_pair_X_correct": lambda it: 1 if it["target"] == "X" else -1,
             "A_left_hand_side": lambda it: 1 if it["target"]["left_hand_side"] == "IMAGE_RIGHT" else -1,
             "A_closer_hand": lambda it: 1 if it["target"]["closer_hand"] == "RIGHT" else -1}
    for name, sel in tasks.items():
        its = [it for it in items_by_id.values() if it["split"] == "TEST" and sel(it) and f"{it['item']}/L35" in keys]
        if len(its) < 20:
            continue
        out[name] = {}
        for L in (12, 24, 35):
            X = np.stack([z[f"{it['item']}/L{L}"].astype(np.float32) for it in its])
            y = [label[name](it) for it in its]
            out[name][f"L{L}"] = ridge_probe(X, y, [seg_clip[it["segment"]] for it in its])
    return out


# ------------------------------------------------------------------ selection -----------------------------------------
def copeland(fams_seg, names):
    score = {m: 0.0 for m in names}
    for f in fams_seg:
        a, b = f["pair_sources"]
        if f["decision"] == "a":
            score[a] += 1
        elif f["decision"] == "b":
            score[b] += 1
        else:
            score[a] += 0.5
            score[b] += 0.5
    top = max(score.values())
    best = [m for m in names if score[m] == top]
    return (best[0], False) if len(best) == 1 else ("WHAM", True)


def selection(segments, fam_sets):
    """fam_sets: {selector_name: families list (real pairs)}.  Segments with S0, HMR and WHAM all available."""
    segs = [s for s in segments if s["split"] == "TEST" and set(s["window_metrics"]) == {"S0", "HMR", "WHAM"}
            and all(s["window_metrics"][m].get("pelvis_geo") is not None for m in ("S0", "HMR", "WHAM"))]
    rng = np.random.default_rng(BOOT_SEED)
    names = ("S0", "HMR", "WHAM")
    choice = defaultdict(dict)
    abst = defaultdict(int)
    for s in segs:
        wm = s["window_metrics"]
        choice["fixed_wham"][s["segment"]] = "WHAM"
        sm = {m: wm[m]["smoothness"] for m in names if wm[m].get("smoothness") is not None}
        choice["geometry_only"][s["segment"]] = min(sm, key=sm.get) if sm else "WHAM"
        choice["random_draw"][s["segment"]] = names[int(rng.integers(3))]
        choice["oracle_pelvis"][s["segment"]] = min(names, key=lambda m: wm[m]["pelvis_geo"])
        choice["oracle_mpjpe"][s["segment"]] = min(names, key=lambda m: wm[m]["mpjpe_mm"])
        for sel, fams in fam_sets.items():
            fs = [f for f in fams if f["segment"] == s["segment"]]
            if len({tuple(f["pair_sources"]) for f in fs}) < 3:
                choice[sel][s["segment"]] = "WHAM"
                abst[sel] += 1
                continue
            c, tie = copeland(fs, names)
            choice[sel][s["segment"]] = c
            abst[sel] += int(tie)
    metrics = ("pelvis_geo", "thorax_geo", "relative_thorax_geo", "mpjpe_mm", "pa_mpjpe_mm")
    cl = [s["sequence"] for s in segs]
    out = {"segments": len(segs), "sequences": len(set(cl)), "selectors": {}}
    rand_exp = {k: [float(np.mean([s["window_metrics"][m][k] for m in names])) for s in segs] for k in metrics}
    wham = {k: [s["window_metrics"]["WHAM"][k] for s in segs] for k in metrics}
    for sel, ch in choice.items():
        vals = {k: [s["window_metrics"][ch[s["segment"]]][k] for s in segs] for k in metrics}
        r = {"choices": dict(Counter(ch.values())), "abstentions": abst.get(sel, 0)}
        for k in metrics:
            r[k] = float(np.mean(vals[k]))
            r[f"{k}_minus_fixed_wham"] = boot(cl, [a - b for a, b in zip(vals[k], wham[k])], mean_stat)
            r[f"{k}_minus_random_expectation"] = boot(cl, [a - b for a, b in zip(vals[k], rand_exp[k])], mean_stat)
        d = [a - b for a, b in zip(vals["pelvis_geo"], wham["pelvis_geo"])]
        r["vs_wham_pelvis"] = {"improved_segments": int(sum(x < -1e-9 for x in d)), "regressed_segments": int(sum(x > 1e-9 for x in d)),
                               "mean_improvement_when_improved": float(np.mean([-x for x in d if x < -1e-9])) if any(x < -1e-9 for x in d) else 0.0,
                               "mean_regression_when_regressed": float(np.mean([x for x in d if x > 1e-9])) if any(x > 1e-9 for x in d) else 0.0}
        out["selectors"][sel] = r
    out["random_expectation"] = {k: float(np.mean(v)) for k, v in rand_exp.items()}
    # candidate-set recoverability: is a better-than-WHAM candidate available (by the declared real-pair margins)?
    better = [s for s in segs if any(s["window_metrics"][m]["pelvis_geo"] + 5 <= s["window_metrics"]["WHAM"]["pelvis_geo"] for m in ("S0", "HMR"))]
    better_both = [s for s in segs if any(s["window_metrics"][m]["pelvis_geo"] + 5 <= s["window_metrics"]["WHAM"]["pelvis_geo"] and
                                          s["window_metrics"][m]["mpjpe_mm"] + 15 <= s["window_metrics"]["WHAM"]["mpjpe_mm"] for m in ("S0", "HMR"))]
    out["recoverability"] = {"segments_with_candidate_better_than_wham_pelvis_5deg": len(better),
                             "segments_with_candidate_better_than_wham_pelvis_5deg_and_mpjpe_15mm": len(better_both),
                             "oracle_pelvis_gain_over_wham_deg": float(np.mean(wham["pelvis_geo"]) - out["selectors"]["oracle_pelvis"]["pelvis_geo"]),
                             "oracle_mpjpe_gain_over_wham_mm": float(np.mean(wham["mpjpe_mm"]) - out["selectors"]["oracle_mpjpe"]["mpjpe_mm"])}
    for sel in fam_sets:
        hits = [choice[sel][s["segment"]] == choice["oracle_pelvis"][s["segment"]] for s in segs]
        out["selectors"][sel]["oracle_pelvis_agreement"] = float(np.mean(hits))
        rec = [choice[sel][s["segment"]] != "WHAM" for s in better]
        out["selectors"][sel]["picks_non_wham_when_better_available"] = float(np.mean(rec)) if rec else None
    return out


# ------------------------------------------------------------------ real pairs ----------------------------------------
def real_pair_report(fams):
    det = [f for f in fams if f["correct"] != wc.UNDET]
    res = pair_summary(fams)
    if det:
        pref = [float((f["pair_sources"][0] if PREFERENCE[f["pair_sources"][0]] > PREFERENCE[f["pair_sources"][1]] else f["pair_sources"][1])
                      == (f["pair_sources"][0] if f["correct"] == "a" else f["pair_sources"][1])) for f in det]
        res["source_preference_baseline_accuracy"] = float(np.mean(pref))
        winner = Counter((f["pair_sources"][0] if f["correct"] == "a" else f["pair_sources"][1]) for f in det)
        res["determined_winner_sources"] = dict(winner)
        res["per_source_pair"] = {}
        for sp in sorted({tuple(f["pair_sources"]) for f in fams}):
            sub = [f for f in fams if tuple(f["pair_sources"]) == sp]
            res["per_source_pair"]["-".join(sp)] = pair_summary(sub)
        # localized: agreement of the decision with per-part better candidate
        for part in ("pelvis", "articulation"):
            rows = [f for f in fams if f["part_labels"] and f["part_labels"][part] != wc.UNDET and f["decision"] in ("a", "b")]
            res[f"decision_agrees_with_better_{part}"] = {"n": len(rows), "rate": float(np.mean([f["decision"] == f["part_labels"][part] for f in rows])) if rows else None}
    return res


# ------------------------------------------------------------------ main ----------------------------------------------
def evaluate_run(items, segments, resp, probe_npz):
    by_id = {it["item"]: it for it in items}
    fams = families(items, resp)
    test_fams = [f for f in fams if by_id[f["items"][0][0]]["split"] == "TEST"]
    rep = {"responses": len(resp)}
    for split in ("TEST", "VAL_CHECK"):
        its = [it for it in items if it["split"] == split and it["item"] in resp]
        if not its:
            continue
        fs = [f for f in fams if by_id[f["items"][0][0]]["split"] == split]
        r = {"fields": {c: field_summary([it for it in its if it["condition"] == c], resp) for c in ("A_source", "F_render", "F_numeric")
                        if any(it["condition"] == c for it in its)}, "pairs": {}}
        for cond in ("C_source_candidates", "B_candidate_only", "D_source_swap"):
            sub = [f for f in fs if f["condition"] == cond]
            if not sub:
                continue
            r["pairs"][cond] = {"synthetic_all": pair_summary([f for f in sub if f["kind"] not in ("real",)]),
                                **{k: pair_summary([f for f in sub if f["kind"] == k]) for k in sorted({f["kind"] for f in sub}) if k != "real"}}
            if any(f["kind"] == "real" for f in sub):
                r["pairs"][cond]["real"] = real_pair_report([f for f in sub if f["kind"] == "real"])
        # H2 population: perturbation + alt_motion families
        main = [f for f in fs if f["kind"] != "real"]
        C = [f for f in main if f["condition"] == "C_source_candidates" and f["correct"] != wc.UNDET]
        def nocond(f):
            return f["key"][:2] + f["key"][3:]
        B = {nocond(f): f for f in main if f["condition"] == "B_candidate_only"}
        r["h2_population"] = {"C": pair_summary([f for f in main if f["condition"] == "C_source_candidates"]),
                              "B": pair_summary([f for f in main if f["condition"] == "B_candidate_only"])}
        paired = [(float(f["decision"] == f["correct"]), float(B[nocond(f)]["decision"] == B[nocond(f)]["correct"]), f["sequence"])
                  for f in C if nocond(f) in B]
        if paired:
            r["h2_population"]["C_minus_B_paired"] = boot([p[2] for p in paired], [p[0] - p[1] for p in paired], mean_stat)
        swaps = {(f["segment"], f["kind"], f.get("donor"), f.get("swap_of")): f for f in fs if f["condition"] == "D_source_swap"}
        sw = []
        for f in C:
            if f["kind"] == "alt_motion" and f["decision"] == f["correct"]:
                d = swaps.get((f["segment"], "alt_motion", f["donor"], "donor_source"))
                if d is not None:
                    sw.append(float(d["decision"] == d["correct"]))
        r["h2_population"]["swap_consistency"] = {"n": len(sw), "rate": float(np.mean(sw)) if sw else None}
        # cross-tabulation of the SAME candidate pair under its own source (C) and the donor source (D):
        # tracks_source = own under C and donor under D; ignores_source = same candidate under both sources
        ctab = Counter()
        Cd = {(f["segment"], f["donor"]): f for f in main if f["condition"] == "C_source_candidates" and f["kind"] == "alt_motion"}
        for f in fs:
            if f["condition"] == "D_source_swap" and f["kind"] == "alt_motion":
                c = Cd.get((f["segment"], f["donor"]))
                if c is None:
                    continue
                cdec, ddec = c["decision"], f["decision"]
                if cdec in ("a", "b") and ddec in ("a", "b"):
                    ctab["tracks_source" if (cdec == "a" and ddec == "b") else ("anti_source" if (cdec == "b" and ddec == "a") else
                         ("ignores_source_own" if cdec == "a" else "ignores_source_donor"))] += 1
                else:
                    ctab["not_decided_in_both"] += 1
        r["h2_population"]["swap_crosstab_alt_motion"] = dict(ctab)
        alt_sw = [f for f in fs if f["condition"] == "D_source_swap" and f["kind"] == "alt_motion"]
        r["h2_population"]["swap_decisions_all"] = dict(Counter(("donor" if f["decision"] == f["correct"] else ("own" if f["decision"] in ("a", "b") else f["decision"])) for f in alt_sw))
        # per-sequence (C synthetic)
        r["per_sequence_C"] = {s: pair_summary([f for f in main if f["condition"] == "C_source_candidates" and f["sequence"] == s])
                               for s in sorted({f["sequence"] for f in main})}
        # genuine unusual motion (type E)
        segE = {s["segment"] for s in segments if s["type_E_genuine_turn"]}
        r["type_E"] = {"C_turn_freeze": pair_summary([f for f in main if f["condition"] == "C_source_candidates" and f["kind"] == "turn_freeze"]),
                       "C_alt_motion_on_E_segments": pair_summary([f for f in main if f["condition"] == "C_source_candidates" and f["kind"] == "alt_motion" and f["segment"] in segE])}
        rep[split] = r
    rep["probe"] = probe_report(by_id, probe_npz, {s["segment"]: s.get("clip_id") or s["sequence"] for s in segments})
    return rep, test_fams


def gates(frozen, adapted, sel_f, sel_a):
    g = {}
    F = frozen["TEST"]
    grounded = [f for f in wc.FIELDS if F["fields"]["A_source"][f]["grounded"]]
    g["H1"] = {"grounded_fields": grounded, "verdict": "SUPPORTED" if len(grounded) >= 4 else ("PARTIAL" if grounded else "NOT_SUPPORTED")}
    h = F["h2_population"]
    c = h["C"]["order_consistent_accuracy"]
    b = h["B"].get("order_consistent_accuracy", {"value": 0})
    sw = h["swap_consistency"]["rate"] or 0.0
    cond = {"C_ci_lower_gt_0.50": c["ci95"][0] > 0.5, "C_minus_B_ge_0.15": (c["value"] - b["value"]) >= 0.15, "swap_ge_0.50": sw >= 0.5}
    g["H2"] = {"C": c, "B": b, "swap_consistency": sw, "conditions": cond,
               "verdict": "SUPPORTED" if all(cond.values()) else ("PARTIAL" if c["ci95"][0] > 0.25 else "NOT_SUPPORTED")}
    if adapted is not None:
        A = adapted["TEST"]
        ca = A["h2_population"]["C"]["order_consistent_accuracy"]
        ba = A["h2_population"]["B"].get("order_consistent_accuracy", {"value": 0})
        g["H3"] = {"frozen_C": c["value"], "adapted_C": ca["value"], "gain": g.get("_gain")}
        g["H3"]["adapted_C_minus_B"] = ca["value"] - ba["value"]
        g["H3"]["adapted_swap_consistency"] = A["h2_population"]["swap_consistency"]["rate"]
        drops = {f: F["fields"]["A_source"][f]["balanced_accuracy"]["value"] - A["fields"]["A_source"][f]["balanced_accuracy"]["value"] for f in wc.FIELDS}
        g["H3"]["field_balanced_accuracy_drop"] = drops
    for name, sel in (("frozen", sel_f), ("adapted", sel_a)):
        if sel is None:
            continue
        key = "vlm_frozen" if name == "frozen" else "vlm_adapted"
        s = sel["selectors"][key]
        pw, pr = s["pelvis_geo_minus_fixed_wham"], s["pelvis_geo_minus_random_expectation"]
        sup = pw["ci95"][1] < 0 and s["mpjpe_mm_minus_fixed_wham"]["value"] <= 0
        g[f"H4_{name}"] = {"pelvis_minus_wham": pw, "pelvis_minus_random": pr, "mpjpe_minus_wham": s["mpjpe_mm_minus_fixed_wham"],
                           "verdict": "SUPPORTED" if sup else ("PARTIAL" if pr["ci95"][1] < 0 else "NOT_SUPPORTED")}
    return g


def paired_gain(frozen_fams, adapted_fams):
    """Paired family-level accuracy gain (adapted - frozen) on the identical H2 population."""
    fa = {f["key"]: f for f in adapted_fams}
    rows = [(float(fa[f["key"]]["decision"] == f["correct"]) - float(f["decision"] == f["correct"]), f["sequence"])
            for f in frozen_fams if f["key"] in fa and f["kind"] != "real" and f["condition"] == "C_source_candidates" and f["correct"] != wc.UNDET]
    return boot([r[1] for r in rows], [r[0] for r in rows], mean_stat)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--declaration", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, nargs="+", required=True)
    ap.add_argument("--adapted", type=Path, nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    decl = json.loads(args.declaration.read_text())
    if sha(args.dataset / "manifest.json") != decl["dataset"]["manifest_sha256"]:
        raise SystemExit("STOP: dataset manifest differs from the declaration")
    m = json.loads((args.dataset / "manifest.json").read_text())
    items, segments = m["items"], m["segments"]

    def merged(dirs):
        resp, probe = {}, None
        for d in dirs:
            resp.update(load_responses(d))
            if (d / "probe.npz").exists() and probe is None and "test" in d.name:
                probe = d / "probe.npz"
        return resp, probe

    rf, pf = merged(args.frozen)
    frozen, ff = evaluate_run(items, segments, rf, pf)
    adapted, af = (None, None)
    if args.adapted:
        ra, pa = merged(args.adapted)
        adapted, af = evaluate_run(items, segments, ra, pa)
    sel_sets = {"vlm_frozen": [f for f in ff if f["kind"] == "real" and f["condition"] == "C_source_candidates"],
                "vlm_frozen_candidate_only": [f for f in ff if f["kind"] == "real" and f["condition"] == "B_candidate_only"]}
    if af is not None:
        sel_sets["vlm_adapted"] = [f for f in af if f["kind"] == "real" and f["condition"] == "C_source_candidates"]
        sel_sets["vlm_adapted_candidate_only"] = [f for f in af if f["kind"] == "real" and f["condition"] == "B_candidate_only"]
    sel = selection(segments, sel_sets)
    g = gates(frozen, adapted, sel, sel if af is not None else None)
    if af is not None:
        gain = paired_gain(ff, af)
        h3 = g["H3"]
        h3["gain"] = gain
        cond = {"gain_ge_0.10_and_ci_lower_gt_0": gain["value"] >= 0.10 and gain["ci95"][0] > 0,
                "adapted_C_minus_B_ge_0.15": h3["adapted_C_minus_B"] >= 0.15,
                "adapted_swap_ge_frozen": (h3["adapted_swap_consistency"] or 0) >= (g["H2"]["swap_consistency"] or 0),
                "no_field_drop_gt_0.10": all(v is None or v <= 0.10 for v in h3["field_balanced_accuracy_drop"].values())}
        h3["conditions"] = cond
        h3["verdict"] = "SUPPORTED" if all(cond.values()) else ("PARTIAL" if gain["ci95"][0] > 0 else "NOT_SUPPORTED")
    report = {"schema": "animcv_w147_result_v1", "declaration_sha256": sha(args.declaration),
              "manifest_sha256": decl["dataset"]["manifest_sha256"], "frozen": frozen, "adapted": adapted,
              "selection": sel, "gates": g}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(report, indent=1, default=float) + "\n")
    fam_rows = [{"run": run, "segment": f["segment"], "sequence": f["sequence"], "kind": f["kind"], "condition": f["condition"],
                 "pair_sources": f["pair_sources"], "correct": f["correct"], "decision": f["decision"], "items": f["items"]}
                for run, fs in (("frozen", ff), ("adapted", af or [])) for f in fs]
    (args.out / "families.json").write_text(json.dumps(fam_rows) + "\n")
    print(json.dumps({k: v.get("verdict") for k, v in g.items()}, indent=1))


if __name__ == "__main__":
    main()
