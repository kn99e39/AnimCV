"""W148 Phases 5, 7, 8, 9: whole-body capability analysis of the frozen VLM responses (aggregate evidence only).

Reads the private dataset (manifest, labels, references), responses.jsonl and probe_results.json; writes one aggregate
JSON.  Nothing here is fed back into any model.  Joints, pairs and frames are never treated as independent samples:
every interval is a sequence-cluster bootstrap.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import w148_contract as C

SEED = 148
NBOOT = 2000
INV_AX = {"H": {"L": "R", "R": "L"}, "V": {"U": "D", "D": "U"}, "Z": {"N": "F", "F": "N"}}


# ------------------------------------------------------------------ statistics ---------------------------------------
def boot(rows, stat, key="seq"):
    """Sequence-cluster bootstrap 95% interval of ``stat(rows)``."""
    if not rows:
        return None
    by = defaultdict(list)
    for r in rows:
        by[r[key]].append(r)
    seqs = sorted(by)
    rng = np.random.default_rng(SEED)
    vals = []
    for _ in range(NBOOT):
        pick = [r for s in rng.choice(seqs, len(seqs)) for r in by[s]]
        v = stat(pick)
        if v is not None:
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def bal(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["ref"]].append(r["out"] == "correct")
    return float(np.mean([np.mean(v) for v in by.values()])) if by else None


def acc(rows):
    return float(np.mean([r["out"] == "correct" for r in rows])) if rows else None


def summary(rows, ci=True):
    if not rows:
        return {"n": 0}
    o = Counter(r["out"] for r in rows)
    n = len(rows)
    answered = o["correct"] + o["wrong"]
    out = {"n": n, "sequences": len({r["seq"] for r in rows}), "accuracy": o["correct"] / n,
           "balanced_accuracy": bal(rows), "coverage": answered / n,
           "selective_accuracy": o["correct"] / answered if answered else None,
           "abstain_rate": o["abstain"] / n, "invalid_rate": o["invalid"] / n}
    if ci:
        out["balanced_accuracy_ci95"] = boot(rows, bal)
    return out


# ------------------------------------------------------------------ loading ------------------------------------------
def load(dataset, responses):
    man = json.loads((dataset / "manifest.json").read_text())
    labels = json.loads((dataset / "labels.json").read_text())
    refs = json.loads((dataset / "references.json").read_text())
    resp = {}
    for line in Path(responses).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            resp[r["item"]] = r
    return man, labels, refs, resp


def item_index(man):
    by = {}
    for it in man["items"]:
        by[(it["tid"], it["condition"], it["readout"], it.get("variant"))] = it
    return by


# ------------------------------------------------------------------ parse validity ------------------------------------
def validity(man, resp):
    out = defaultdict(Counter)
    for it in man["items"]:
        if it["readout"] == "FEAT":
            continue
        k = f"{it['pop']}:{it['condition']}:{it['readout']}"
        r = resp.get(it["item"])
        if r is None:
            out[k]["MISSING"] += 1
            continue
        p = r["parsed"]
        if "status" in p:
            out[k][p["status"]] += 1
        else:
            out[k]["INVALID" if C.INVALID in json.dumps(p) else "VALID"] += 1
    return {k: dict(v) for k, v in out.items()}


# ------------------------------------------------------------------ SK2D -----------------------------------------------
def sk2d_rows(man, labels, refs, resp, cond="A"):
    rows, swaps, ident, vis = [], [], [], []
    for it in man["items"]:
        if it["condition"] != cond or it["readout"] != "SK2D" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        p = resp[it["item"]]["parsed"]["joints"]
        uv, ok, ext = np.asarray(R["uv1000"]), np.asarray(R["in_crop"]), R["extent1000"]
        pred = {k: (np.asarray(p[C.NAMES[k]][:2]) if p[C.NAMES[k]] is not None else None) for k in range(17)}
        for k in range(17):
            if not R["available"][k]:
                continue
            base = {"seq": R["sequence"], "pop": R["pop"], "tid": R["tid"], "joint": k}
            if ok[k]:
                rows.append({**base, "err": float(np.linalg.norm(pred[k] - uv[k]) / ext) if pred[k] is not None else None})
            if p[C.NAMES[k]] is not None:
                vis.append({**base, "in_crop": bool(ok[k]), "pred_visible": float(p[C.NAMES[k]][2]) >= 0.5})
        for k in sorted(C.LEFT):
            s = C.SWAP[k]
            for a, b in ((k, s), (s, k)):
                if ok[a] and ok[b] and pred[a] is not None and np.linalg.norm(uv[a] - uv[b]) >= C.TOL["lr_swap_min_sep"] * ext:
                    swaps.append({"seq": R["sequence"], "pop": R["pop"], "joint": a,
                                  "swap": bool(np.linalg.norm(pred[a] - uv[b]) + C.TOL["lr_swap_margin"] * ext < np.linalg.norm(pred[a] - uv[a]))})
        others = [np.asarray(o) for o in R.get("others_uv1000", [])]
        if others:
            ks = [k for k in range(17) if pred[k] is not None and R["valid"][k]]
            dt = np.mean([np.linalg.norm(pred[k] - uv[k]) for k in ks]) if ks else np.inf
            close = []
            for o in others:
                ko = [k for k in ks if np.isfinite(o[k]).all()]
                if ko and np.mean([(0 <= o[k][0] <= 1000) and (0 <= o[k][1] <= 1000) for k in ko]) >= 0.5:
                    close.append(np.mean([np.linalg.norm(pred[k] - o[k]) for k in ko]))
            if close:
                ident.append({"seq": R["sequence"], "pop": R["pop"], "correct": bool(dt < min(close))})
    return rows, swaps, ident, vis


def pck(rows, thr=0.10):
    v = [r for r in rows]
    return float(np.mean([(r["err"] is not None) and r["err"] < thr for r in v])) if v else None


def sk2d_summary(rows, swaps, ident, vis):
    out = {}
    for pop in ("NEW", "HDHP", "DEV"):
        rr = [r for r in rows if r["pop"] == pop]
        if not rr:
            continue
        o = {f"pck@{a:.2f}": pck(rr, a) for a in C.TOL["pck"]}
        o["pck@0.10_ci95"] = boot(rr, pck)
        o["missing_joint_rate"] = float(np.mean([r["err"] is None for r in rr]))
        o["median_err_extent"] = float(np.median([r["err"] for r in rr if r["err"] is not None])) if any(r["err"] is not None for r in rr) else None
        o["by_region"] = {g: pck([r for r in rr if C.REGION[r["joint"]] == g]) for g in C.REGIONS}
        o["by_joint"] = {C.NAMES[k]: pck([r for r in rr if r["joint"] == k]) for k in range(17) if any(r["joint"] == k for r in rr)}
        sw = [s for s in swaps if s["pop"] == pop]
        o["lr_swap_rate"] = float(np.mean([s["swap"] for s in sw])) if sw else None
        o["lr_swap_by_joint"] = {C.NAMES[k]: float(np.mean([s["swap"] for s in sw if s["joint"] == k])) for k in sorted(C.LEFT | C.RIGHT) if any(s["joint"] == k for s in sw)}
        idn = [i for i in ident if i["pop"] == pop]
        o["target_identity"] = {"n": len(idn), "correct_rate": float(np.mean([i["correct"] for i in idn])) if idn else None}
        vv = [v for v in vis if v["pop"] == pop]
        o["visibility_flag"] = {"pred_visible_when_in_crop": float(np.mean([v["pred_visible"] for v in vv if v["in_crop"]])) if vv else None,
                                "pred_visible_when_out_of_crop": float(np.mean([v["pred_visible"] for v in vv if not v["in_crop"]])) if any(not v["in_crop"] for v in vv) else None,
                                "out_of_crop_joints": sum(not v["in_crop"] for v in vv)}
        out[pop] = o
    return out


def mean_pose_baseline(refs, rows):
    tr = [r for r in refs.values() if r["pop"] == "PROBE"]
    mean_uv = np.nanmean(np.array([[u if ok else [np.nan, np.nan] for u, ok in zip(r["uv1000"], r["in_crop"])] for r in tr]), 0)
    out = {}
    for pop in ("NEW", "HDHP", "DEV"):
        rr = []
        for r in refs.values():
            if r["pop"] != pop:
                continue
            uv, ext = np.asarray(r["uv1000"]), r["extent1000"]
            for k in range(17):
                if r["in_crop"][k] and r["available"][k]:
                    rr.append({"err": float(np.linalg.norm(mean_uv[k] - uv[k]) / ext), "joint": k})
        out[pop] = {"pck@0.10": pck(rr), "by_region": {g: pck([x for x in rr if C.REGION[x["joint"]] == g]) for g in C.REGIONS}}
    return out


# ------------------------------------------------------------------ SK3D -----------------------------------------------
def sk3d(man, labels, refs, resp, cond):
    out = defaultdict(list)
    derived = []
    for it in man["items"]:
        if it["condition"] != cond or it["readout"] != "SK3D" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        p = resp[it["item"]]["parsed"]["joints"]
        if any(p[n] is None for n in C.NAMES):
            out[R["pop"]].append({"seq": R["sequence"], "valid": False})
            continue
        v = np.array([p[n] for n in C.NAMES], float) / 100.0
        pc = C.view_to_canon(v)
        pc = pc - pc[0]
        g = np.asarray(R["j_cam"]) - np.asarray(R["j_cam"])[0]
        av = np.asarray(R["available"]) & np.isfinite(g).all(1)
        e = np.linalg.norm(pc[av] - g[av], axis=1)
        s = C.scale_fit(pc[av], g[av])
        es = np.linalg.norm(s * pc[av] - g[av], axis=1)
        reg = defaultdict(list)
        for k, ee in zip(np.flatnonzero(av), es):
            reg[C.REGION[k]].append(ee)
        out[R["pop"]].append({"seq": R["sequence"], "valid": True, "mpjpe_mm": 1000 * float(e.mean()),
                              "scaled_mpjpe_mm": 1000 * float(es.mean()), "scale": s,
                              "symmetry_error": C.symmetry_error(pc), "by_region": {k: 1000 * float(np.mean(x)) for k, x in reg.items()}})
        # all 136 depth relations derived from the whole-body output vs reference (by construction self-consistent)
        for a, b in C.PAIRS:
            r = R["rel"].get(f"{a}-{b}")
            if not isinstance(r, dict) or r["Z"] is None:
                continue
            d = pc[a][1] - pc[b][1]
            lab = None if abs(d) < C.TOL["depth_m"] else ("N" if d < 0 else "F")
            derived.append({"seq": R["sequence"], "pop": R["pop"], "a": a, "b": b, "ref": r["Z"],
                            "out": "abstain" if lab is None else ("correct" if lab == r["Z"] else "wrong")})
    res = {}
    for pop, rows in out.items():
        ok = [r for r in rows if r["valid"]]
        res[pop] = {"n": len(rows), "complete_rate": len(ok) / len(rows) if rows else None,
                    "mpjpe_mm_median": float(np.median([r["mpjpe_mm"] for r in ok])) if ok else None,
                    "scaled_mpjpe_mm_median": float(np.median([r["scaled_mpjpe_mm"] for r in ok])) if ok else None,
                    "scale_median": float(np.median([r["scale"] for r in ok])) if ok else None,
                    "symmetry_error_median": float(np.median([r["symmetry_error"] for r in ok])) if ok else None,
                    "scaled_mpjpe_by_region_mm": {g: float(np.median([r["by_region"][g] for r in ok if g in r["by_region"]])) for g in C.REGIONS if any(g in r["by_region"] for r in ok)},
                    "derived_depth_relations": summary([d for d in derived if d["pop"] == pop])}
    return res, derived


# ------------------------------------------------------------------ REL -----------------------------------------------
def rel_rows(man, labels, refs, resp, cond):
    rows, undet, consist, clique = [], [], [], []
    for it in man["items"]:
        if it["condition"] != cond or it["readout"] != "REL" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        L = labels[it["item"]]
        ans = resp[it["item"]]["parsed"]["answers"]
        qs = L["queries"]
        for q, ref, a in zip(qs, L["rel"], ans):
            if ref == "UNAVAILABLE":
                continue
            for ax in ("H", "V", "Z"):
                o = C.score_letter(a[ax], ref[ax])
                base = {"seq": R["sequence"], "pop": R["pop"], "tid": R["tid"], "a": q["a"], "b": q["b"], "axis": ax,
                        "role": q["role"], "pred": a[ax]}
                if o is None:
                    undet.append({**base, "abstained": a[ax] == "?", "invalid": a[ax] == C.INVALID})
                else:
                    rows.append({**base, "ref": ref[ax], "out": o,
                                 "category": C.pair_category(min(q["a"], q["b"]), max(q["a"], q["b"])),
                                 "regions": "|".join(sorted((C.REGION[q["a"]], C.REGION[q["b"]])))})
        # antisymmetry: the duplicated reversed pair
        dup = [k for k, q in enumerate(qs) if q["role"] == "antisymmetry"]
        for k in dup:
            q = qs[k]
            m = [j for j, x in enumerate(qs) if x["a"] == q["b"] and x["b"] == q["a"] and x["role"] != "antisymmetry"]
            if not m:
                continue
            a1, a2 = ans[m[0]], ans[k]
            for ax in ("H", "V", "Z"):
                if a1[ax] in INV_AX[ax] and a2[ax] in INV_AX[ax]:
                    consist.append({"seq": R["sequence"], "pop": R["pop"], "axis": ax, "consistent": INV_AX[ax][a1[ax]] == a2[ax]})
        nodes = R["plan"]["clique"]
        for ax in ("H", "V", "Z"):
            trip = [(q["a"], q["b"], a) for q, a in zip(qs, ans) if q["role"] == "clique"]
            ev_, cyc = C.cyclic_triangles(nodes, C.ordered_edges(trip, ax))
            clique.append({"seq": R["sequence"], "pop": R["pop"], "axis": ax, "evaluable": ev_, "cyclic": cyc})
    return rows, undet, consist, clique


def rel_summary(rows, undet, consist, clique):
    out = {}
    for pop in sorted({r["pop"] for r in rows}):
        o = {}
        for ax in ("H", "V", "Z"):
            rr = [r for r in rows if r["pop"] == pop and r["axis"] == ax]
            u = [r for r in undet if r["pop"] == pop and r["axis"] == ax]
            a = {"all": summary(rr), "by_category": {c: summary([r for r in rr if r["category"] == c], ci=False) for c in C.CATEGORIES},
                 "undetermined": {"n": len(u), "abstain_rate": float(np.mean([x["abstained"] for x in u])) if u else None}}
            cs = [c for c in consist if c["pop"] == pop and c["axis"] == ax]
            cl = [c for c in clique if c["pop"] == pop and c["axis"] == ax]
            a["antisymmetry"] = {"n": len(cs), "consistent_rate": float(np.mean([c["consistent"] for c in cs])) if cs else None}
            ev_ = sum(c["evaluable"] for c in cl)
            a["cycle_closure"] = {"evaluable_triangles": ev_, "cyclic_rate": sum(c["cyclic"] for c in cl) / ev_ if ev_ else None}
            o[ax] = a
        out[pop] = o
    return out


def joint_matrix(rows, pop, ax):
    M = np.full((17, 17), np.nan)
    N = np.zeros((17, 17), int)
    acc_ = defaultdict(list)
    for r in rows:
        if r["pop"] == pop and r["axis"] == ax:
            i, j = min(r["a"], r["b"]), max(r["a"], r["b"])
            acc_[(i, j)].append(r["out"] == "correct")
    for (i, j), v in acc_.items():
        M[i, j] = M[j, i] = float(np.mean(v))
        N[i, j] = N[j, i] = len(v)
    return {"accuracy": [[None if not np.isfinite(x) else round(float(x), 3) for x in row] for row in M], "n": N.tolist()}


def region_matrix(rows, pop, ax):
    acc_ = defaultdict(list)
    for r in rows:
        if r["pop"] == pop and r["axis"] == ax:
            acc_[r["regions"]].append(r)
    return {k: {"n": len(v), "balanced_accuracy": bal(v), "accuracy": acc(v)} for k, v in sorted(acc_.items())}


def blind_prior(refs, rows):
    """Source-blind prior: per unordered pair and axis, the PROBE-split majority label (no evaluation reference)."""
    cnt = defaultdict(Counter)
    for R in refs.values():
        if R["pop"] != "PROBE":
            continue
        for k, r in R["rel"].items():
            if isinstance(r, dict):
                for ax in ("H", "V", "Z"):
                    if r[ax] is not None:
                        cnt[(k, ax)][r[ax]] += 1
    out = []
    for r in rows:
        a, b = r["a"], r["b"]
        key = (f"{min(a, b)}-{max(a, b)}", r["axis"])
        if not cnt[key]:
            continue
        m = cnt[key].most_common(1)[0][0]
        if a > b:
            m = INV_AX[r["axis"]][m]
        out.append({**r, "out": "correct" if m == r["ref"] else "wrong"})
    return out


# ------------------------------------------------------------------ ORI ---------------------------------------------
def ori_rows(man, labels, refs, resp, cond):
    rows = []
    for it in man["items"]:
        if it["condition"] != cond or it["readout"] != "ORI" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        f = resp[it["item"]]["parsed"]["fields"]
        for k, ref in labels[it["item"]]["ori"].items():
            if ref in (None, "UNAVAILABLE"):
                continue
            pred = f.get(k)
            out = "invalid" if pred == C.INVALID else ("abstain" if pred == "?" else ("correct" if pred == ref else "wrong"))
            rows.append({"seq": R["sequence"], "pop": R["pop"], "tid": R["tid"], "field": k, "ref": ref, "pred": pred, "out": out})
    return rows


def ori_summary(rows):
    out = {}
    for pop in sorted({r["pop"] for r in rows}):
        out[pop] = {k: summary([r for r in rows if r["pop"] == pop and r["field"] == k], ci=False) for k in C.ORI_FIELDS}
        for k in ("hips_facing", "chest_facing", "twist", "lean"):
            rr = [r for r in rows if r["pop"] == pop and r["field"] == k]
            if rr:
                out[pop][k]["balanced_accuracy_ci95"] = boot(rr, bal)
                out[pop][k]["prediction_distribution"] = dict(Counter(r["pred"] for r in rr))
    return out


def ori_majority(refs, pops=("NEW", "HDHP", "DEV")):
    cnt = defaultdict(Counter)
    for R in refs.values():
        if R["pop"] == "PROBE":
            for k, v in R["ori"].items():
                if v not in (None, "UNAVAILABLE"):
                    cnt[k][v] += 1
    out = {}
    for pop in pops:
        o = {}
        for k in C.ORI_FIELDS:
            if not cnt[k]:
                continue
            m = cnt[k].most_common(1)[0][0]
            rr = [{"ref": R["ori"][k], "out": "correct" if R["ori"][k] == m else "wrong"} for R in refs.values()
                  if R["pop"] == pop and R["ori"].get(k) not in (None, "UNAVAILABLE")]
            o[k] = {"majority": m, "accuracy": acc(rr), "balanced_accuracy": bal(rr)}
        out[pop] = o
    return out


def native_vs_joint(refs):
    """Group D (analytic): agreement of joint-derived orientation labels with native SMPL labels (3DPW)."""
    out = {}
    for k in ("hips_facing", "chest_facing", "twist"):
        v = [(R["ori"][k], R["ori_joint"][k]) for R in refs.values() if R["dataset"] == "3dpw" and R["pop"] != "PROBE"
             and R["ori"][k] is not None]
        out[k] = {"n_native_determined": len(v), "joint_label_equal": float(np.mean([a == b for a, b in v])) if v else None,
                  "joint_label_undetermined": float(np.mean([b is None for a, b in v])) if v else None}
    return out


# ------------------------------------------------------------------ TEMP --------------------------------------------
def temp_rows(man, labels, refs, resp, cond):
    rows = []
    for it in man["items"]:
        if it["condition"] != cond or it["readout"] != "TEMP" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        f = resp[it["item"]]["parsed"]["fields"]
        for k, ref in C.flat_temporal(labels[it["item"]]["temp"]).items():
            if ref is None:
                continue
            pred = f.get(k)
            out = "invalid" if pred == C.INVALID else ("abstain" if pred == "?" else ("correct" if pred == ref else "wrong"))
            rows.append({"seq": R["sequence"], "pop": R["pop"], "tid": R["tid"], "field": k, "ref": ref, "pred": pred, "out": out,
                         "kind": k.split(".")[-1] if "." in k else k})
    return rows


def temp_summary(B, Grev, Gst):
    def grp(rows):
        kinds = sorted({r["kind"] for r in rows})
        return {"all_fields_mean_balanced_accuracy": float(np.mean([bal([r for r in rows if r["field"] == f]) for f in sorted({r["field"] for r in rows})])) if rows else None,
                "by_kind": {k: summary([r for r in rows if r["kind"] == k], ci=False) for k in kinds}}
    out = {"B": grp(B), "G_reversed": grp(Grev), "G_static": {"correct_rate": acc(Gst), "n": len(Gst),
                                                             "by_kind": {k: acc([r for r in Gst if r["kind"] == k]) for k in sorted({r["kind"] for r in Gst})}}}
    # reversal response on direction fields whose B label is a direction (not '0'/still/none)
    bmap = {(r["tid"], r["field"]): r for r in B}
    res = Counter()
    for r in Grev:
        b = bmap.get((r["tid"], r["field"]))
        if b is None or b["ref"] in ("0", "none", "still") or r["kind"].endswith("pattern"):
            continue
        if b["out"] in ("abstain", "invalid") or r["out"] in ("abstain", "invalid"):
            res["invalid_or_uncertain"] += 1
        elif b["out"] == "correct" and r["out"] == "correct":
            res["correct_change"] += 1
        elif b["pred"] == r["pred"]:
            res["source_invariant"] += 1
        elif b["out"] == "wrong" and r["out"] == "wrong":
            res["anti_or_other_change"] += 1
        else:
            res["one_correct"] += 1
    n = sum(res.values())
    out["reversal_response"] = {**dict(res), "n": n, "correct_change_rate": res["correct_change"] / n if n else None}
    out["sampling_audit"] = None
    return out


def sampling_audit(refs):
    agree = defaultdict(list)
    for R in refs.values():
        if "temporal" not in R:
            continue
        a, b = C.flat_temporal(R["temporal"]), C.flat_temporal(R["temporal_native"])
        for k in a:
            if a[k] is not None or b[k] is not None:
                agree[k.split(".")[-1] if "." in k else k].append(a[k] == b[k])
    return {k: {"n": len(v), "sampled_equals_native": float(np.mean(v))} for k, v in agree.items()}


# ------------------------------------------------------------------ counterfactual -----------------------------------
def mirror_counterfactual(orig_rows, mir_rows, key_fields):
    """Pair each original scored unit with its mirrored counterpart (same tid and query/field)."""
    m = {tuple(r[k] for k in key_fields): r for r in mir_rows}
    res = Counter()
    by_axis = defaultdict(Counter)
    for o in orig_rows:
        k = tuple(o[f] for f in key_fields)
        c = m.get(k)
        if c is None:
            continue
        ax = o.get("axis", o.get("field"))
        if o["out"] in ("abstain", "invalid") or c["out"] in ("abstain", "invalid"):
            cat = "invalid_or_uncertain"
        elif o["ref"] == c["ref"]:
            cat = "label_unchanged_both_correct" if (o["out"] == "correct" and c["out"] == "correct") else "label_unchanged_other"
        elif o["out"] == "correct" and c["out"] == "correct":
            cat = "correct_change"
        elif o["pred"] == c["pred"]:
            cat = "source_invariant"
        elif o["out"] == "wrong" and c["out"] == "wrong":
            cat = "anti_source"
        elif o["out"] == "correct":
            cat = "correct_original_only"
        else:
            cat = "correct_counterfactual_only"
        res[cat] += 1
        by_axis[ax][cat] += 1
    changed = sum(v for k, v in res.items() if not k.startswith("label_unchanged") and k != "invalid_or_uncertain")
    return {"counts": dict(res), "by_axis_or_field": {k: dict(v) for k, v in by_axis.items()},
            "correct_change_rate_among_changed_labels": res["correct_change"] / changed if changed else None}


def within_actor(rows, field_key="field"):
    """Targets of the same sequence-actor whose determined labels differ: does the answer change correctly?"""
    by = defaultdict(list)
    for r in rows:
        by[(r["seq"], r["tid"][:0], r[field_key])].append(r)
    res = Counter()
    for (_s, _a, _f), rr in by.items():
        for i in range(len(rr)):
            for j in range(i + 1, len(rr)):
                x, y = rr[i], rr[j]
                if x["ref"] == y["ref"]:
                    continue
                if x["out"] in ("abstain", "invalid") or y["out"] in ("abstain", "invalid"):
                    res["invalid_or_uncertain"] += 1
                elif x["out"] == "correct" and y["out"] == "correct":
                    res["correct_change"] += 1
                elif x["pred"] == y["pred"]:
                    res["source_invariant"] += 1
                else:
                    res["other"] += 1
    n = sum(res.values())
    return {**dict(res), "n": n, "correct_change_rate": res["correct_change"] / n if n else None}


# ------------------------------------------------------------------ MATCH / E -------------------------------------
def match_summary(man, labels, refs, resp):
    by = defaultdict(list)
    for it in man["items"]:
        if it["readout"] != "MATCH" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        p = resp[it["item"]]["parsed"]
        L = labels[it["item"]]
        by[(R["pop"], it["variant"])].append({"seq": R["sequence"], "tid": R["tid"], "match_ok": p["match"] == L["match"],
                                              "problem_ok": p["problem"] == L["problem"], "match": p["match"], "problem": p["problem"]})
    out = defaultdict(dict)
    for (pop, v), rr in by.items():
        out[pop][v] = {"n": len(rr), "match_correct": float(np.mean([r["match_ok"] for r in rr])),
                       "problem_correct": float(np.mean([r["problem_ok"] for r in rr])),
                       "match_distribution": dict(Counter(r["match"] for r in rr)),
                       "problem_distribution": dict(Counter(r["problem"] for r in rr))}
    # grounding: per target, correct accepted AND each wrong variant rejected
    for pop in out:
        tids = {r["tid"] for (p, v), rr in by.items() if p == pop for r in rr}
        g = []
        for t in tids:
            res = {v: [r for r in by[(pop, v)] if r["tid"] == t] for (p, v) in by if p == pop}
            if res.get("correct") and all(res.get(v) for v in ("left_right_swapped", "front_back_reversed")):
                g.append(res["correct"][0]["match_ok"] and res["left_right_swapped"][0]["match_ok"] and res["front_back_reversed"][0]["match_ok"])
        out[pop]["accept_correct_and_reject_both_mirrors"] = float(np.mean(g)) if g else None
    return dict(out)


# ------------------------------------------------------------------ H4 complementarity -------------------------------
def pred_relations(j_root_rel):
    j = np.asarray(j_root_rel, float)
    rel = {}
    for a, b in C.PAIRS:
        d = j[a] - j[b]
        rel[(a, b)] = {"Z": None if abs(d[1]) < C.TOL["depth_m"] else ("N" if d[1] < 0 else "F"),
                       "H": None if abs(d[0]) < C.TOL["view3d_m"] else ("L" if d[0] < 0 else "R"),
                       "V": None if abs(d[2]) < C.TOL["view3d_m"] else ("U" if d[2] > 0 else "D")}
    return rel


def hmr_ori(R, model):
    P = R["predictions"]
    if model not in P:
        return None
    j = np.asarray(P[model])
    Rp = np.asarray(P[f"{model}_Rp"]) if P.get(f"{model}_Rp") is not None else None
    Rt = np.asarray(P[f"{model}_Rt"]) if P.get(f"{model}_Rt") is not None else None
    from motion.torso_frame import torso_frames
    if Rt is None:
        Rt = torso_frames(j)[0]
    up = np.asarray(R["up"]) if R["up"] is not None else np.array([0, 0, 1.0])
    return C.orientation_labels(j, Rp, Rt, up)


def complementarity(rel_rows_src, ori_rows_src, refs, model, pop, rel_rows_f=None, ori_rows_f=None):
    cells = []
    for r in rel_rows_src:
        if r["pop"] != pop:
            continue
        R = refs[r["tid"]]
        if model not in R.get("predictions", {}):
            continue
        a, b = r["a"], r["b"]
        pr = pred_relations(R["predictions"][model])[(min(a, b), max(a, b))][r["axis"]]
        if pr is not None and a > b:
            pr = INV_AX[r["axis"]][pr]
        hm = None if pr is None else (pr == r["ref"])
        cells.append({"seq": r["seq"], "kind": f"rel_{r['axis']}", "region": r["regions"], "hmr_correct": hm,
                      "vlm": r["out"], "key": (r["tid"], r["a"], r["b"], r["axis"]), "ref": r["ref"]})
    for r in ori_rows_src:
        if r["pop"] != pop:
            continue
        R = refs[r["tid"]]
        lab = hmr_ori(R, model)
        if lab is None:
            continue
        h = lab.get(r["field"])
        cells.append({"seq": r["seq"], "kind": f"ori_{r['field']}", "region": "orientation", "hmr_correct": None if h is None else h == r["ref"],
                      "vlm": r["out"], "key": (r["tid"], r["field"]), "ref": r["ref"]})

    def part(cs):
        c = Counter()
        for x in cs:
            if x["hmr_correct"] is None:
                c["hmr_undetermined"] += 1
            elif x["vlm"] in ("abstain", "invalid"):
                c[("hmr_correct" if x["hmr_correct"] else "hmr_wrong") + "/vlm_abstain_or_invalid"] += 1
            else:
                c[("hmr_correct" if x["hmr_correct"] else "hmr_wrong") + "/" + ("vlm_correct" if x["vlm"] == "correct" else "vlm_wrong")] += 1
        hw = c["hmr_wrong/vlm_correct"] + c["hmr_wrong/vlm_wrong"] + c["hmr_wrong/vlm_abstain_or_invalid"]
        hc = c["hmr_correct/vlm_correct"] + c["hmr_correct/vlm_wrong"] + c["hmr_correct/vlm_abstain_or_invalid"]
        det = hw + hc
        return {**dict(c), "hmr_wrong": hw, "hmr_correct": hc,
                "p_vlm_correct_given_hmr_wrong": c["hmr_wrong/vlm_correct"] / hw if hw else None,
                "p_vlm_correct_given_hmr_wrong_answered": c["hmr_wrong/vlm_correct"] / (c["hmr_wrong/vlm_correct"] + c["hmr_wrong/vlm_wrong"]) if (c["hmr_wrong/vlm_correct"] + c["hmr_wrong/vlm_wrong"]) else None,
                "p_vlm_wrong_given_hmr_correct": c["hmr_correct/vlm_wrong"] / hc if hc else None,
                "complementary_coverage": c["hmr_wrong/vlm_correct"] / det if det else None,
                "hmr_accuracy": hc / det if det else None}
    primary = [x for x in cells if x["kind"] == "rel_Z" or x["kind"].startswith("ori_")]   # declared H4 relations
    res = {"all": part(primary), "secondary_including_image_plane": part(cells)}
    hw_rows = [{"seq": x["seq"], "out": "correct" if x["vlm"] == "correct" else "wrong", "ref": x["ref"]} for x in primary if x["hmr_correct"] is False]
    res["all"]["p_vlm_correct_given_hmr_wrong_ci95"] = boot(hw_rows, acc)
    res["all"]["hmr_wrong_sequences"] = len({x["seq"] for x in primary if x["hmr_correct"] is False})
    res["by_kind"] = {k: part([x for x in cells if x["kind"] == k]) for k in sorted({x["kind"] for x in cells})}
    res["by_region"] = {k: part([x for x in cells if x["region"] == k]) for k in sorted({x["region"] for x in cells}) if k != "orientation"}
    if rel_rows_f is not None:
        fmap = {(r["tid"], r["a"], r["b"], r["axis"]): r for r in rel_rows_f}
        fmap.update({(r["tid"], r["field"]): r for r in (ori_rows_f or [])})
        ov = Counter()
        for x in primary:
            f = fmap.get(x["key"])
            if f is None or x["hmr_correct"] is None:
                continue
            ov[("hmr_wrong" if not x["hmr_correct"] else "hmr_correct") + "/F_" + f["out"]] += 1
        hw = sum(v for k, v in ov.items() if k.startswith("hmr_wrong"))
        hc = sum(v for k, v in ov.items() if k.startswith("hmr_correct"))
        res["F_with_runtime_geometry"] = {**dict(ov), "p_F_correct_given_hmr_wrong": ov["hmr_wrong/F_correct"] / hw if hw else None,
                                          "p_F_wrong_given_hmr_correct": ov["hmr_correct/F_wrong"] / hc if hc else None}
    return res


def f_alt_summary(man, labels, refs, resp):
    rows = []
    for it in man["items"]:
        if it["condition"] != "F_alt" or it["item"] not in resp:
            continue
        R = refs[it["tid"]]
        ans = resp[it["item"]]["parsed"]["region"]
        v = it["variant"]
        rows.append({"seq": R["sequence"], "tid": R["tid"], "variant": v, "answer": ans,
                     "hit": (ans == v) if v != "unchanged" else None})
    out = {"by_variant": {}}
    for v in sorted({r["variant"] for r in rows}):
        rr = [r for r in rows if r["variant"] == v]
        out["by_variant"][v] = {"n": len(rr), "answers": dict(Counter(r["answer"] for r in rr)),
                                "hit_rate": float(np.mean([r["hit"] for r in rr])) if v != "unchanged" else None}
    alt = [r for r in rows if r["variant"] != "unchanged"]
    un = [r for r in rows if r["variant"] == "unchanged"]
    out["hit_rate_alternatives"] = float(np.mean([r["hit"] for r in alt])) if alt else None
    out["unchanged_answered_none"] = float(np.mean([r["answer"] == "none" for r in un])) if un else None
    out["chance_region"] = 1.0 / 6.0
    # oracle relation-compatibility upper bound
    comp = []
    for R in refs.values():
        if R["pop"] != "DEV" or "f_alternatives" not in R:
            continue
        base = np.asarray(R["f_alternatives"]["unchanged"]) / 1000.0
        rb = pred_relations(C.view_to_canon(base))
        for name, v in R["f_alternatives"].items():
            if name == "unchanged":
                continue
            ra = pred_relations(C.view_to_canon(np.asarray(v) / 1000.0))
            changed = [(p, ax) for p in C.PAIRS for ax in ("Z",) if ra[p][ax] != rb[p][ax]]
            refuting = [(p, ax) for p, ax in changed if isinstance(R["rel"].get(f"{p[0]}-{p[1]}"), dict)
                        and R["rel"][f"{p[0]}-{p[1]}"][ax] is not None and R["rel"][f"{p[0]}-{p[1]}"][ax] == rb[p][ax]]
            comp.append({"variant": name, "changed_depth_relations": len(changed), "refutable_by_oracle": len(refuting) > 0})
    out["oracle_relation_compatibility"] = {"n": len(comp), "refutable_rate": float(np.mean([c["refutable_by_oracle"] for c in comp])) if comp else None,
                                            "median_changed_depth_relations": float(np.median([c["changed_depth_relations"] for c in comp])) if comp else None}
    return out


# ------------------------------------------------------------------ direct vs derived ---------------------------------
def direct_vs_derived(rel_rows_all, man, refs, resp, cond):
    """Agreement of direct REL letters with relations derived from the same condition's own SK2D (H,V) and SK3D (Z)."""
    sk = {}
    for it in man["items"]:
        if it["condition"] == cond and it["readout"] in ("SK2D", "SK3D") and it["item"] in resp:
            sk[(it["tid"], it["readout"])] = resp[it["item"]]["parsed"]["joints"]
    agree = defaultdict(list)
    for r in rel_rows_all:
        a, b, ax = r["a"], r["b"], r["axis"]
        if r["pred"] not in INV_AX[ax]:
            continue
        if ax in ("H", "V"):
            j = sk.get((r["tid"], "SK2D"))
            if not j or j[C.NAMES[a]] is None or j[C.NAMES[b]] is None:
                continue
            pa, pb = np.asarray(j[C.NAMES[a]][:2]), np.asarray(j[C.NAMES[b]][:2])
            pts = np.array([v[:2] for v in j.values() if v is not None])
            tol = C.TOL["image_rel"] * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
            d = (pa - pb)[0 if ax == "H" else 1]
            der = None if abs(d) < tol else ((("L" if d < 0 else "R")) if ax == "H" else ("U" if d < 0 else "D"))
        else:
            j = sk.get((r["tid"], "SK3D"))
            if not j or j[C.NAMES[a]] is None or j[C.NAMES[b]] is None:
                continue
            dz = (j[C.NAMES[a]][2] - j[C.NAMES[b]][2]) / 100.0      # view z toward camera
            der = None if abs(dz) < C.TOL["depth_m"] else ("N" if dz > 0 else "F")
        if der is not None:
            agree[(r["pop"], ax)].append(der == r["pred"])
    return {f"{p}:{ax}": {"n": len(v), "agreement": float(np.mean(v))} for (p, ax), v in agree.items()}


# ------------------------------------------------------------------ Phase 8 capability matrix ------------------------
def capability_matrix(rel_all, ori_all, res, refs, pop="NEW"):
    """Per anatomical region (a pair counts for every region it touches): source-only, oracle-2D, explicit-3D, temporal
    and mirror-counterfactual relation performance, 2D localisation, probe recoverability and observability."""
    def touch(r, g):
        return C.REGION[r["a"]] == g or C.REGION[r["b"]] == g

    def b(rows):
        return bal(rows) if rows else None
    mirror_m = {(r["tid"], r["a"], r["b"], r["axis"]): r for r in rel_all.get("A_mirror", [])}
    out = {}
    probes = res.get("probes") or {}
    loc = (((probes.get("localization") or {}).get("T24") or {}).get("eval") or {}).get(pop, {})
    for g in C.REGIONS:
        row = {"sk2d_pck@0.10_A": res["sk2d"]["A"].get(pop, {}).get("by_region", {}).get(g),
               "probe_T24_pck@0.10": (loc.get("by_region") or {}).get(g)}
        for ax in ("H", "V", "Z"):
            for cond in ("A", "B", "C", "D"):
                rr = [r for r in rel_all.get(cond, []) if r["pop"] == pop and r["axis"] == ax and touch(r, g)]
                row[f"rel_{ax}_{cond}"] = b(rr)
            pairs = [(r, mirror_m.get((r["tid"], r["a"], r["b"], ax))) for r in rel_all["A"] if r["pop"] == pop and r["axis"] == ax and touch(r, g)]
            ch = [(o, m) for o, m in pairs if m is not None and o["ref"] != m["ref"]]
            row[f"mirror_{ax}_correct_change"] = float(np.mean([o["out"] == "correct" and m["out"] == "correct" for o, m in ch])) if ch else None
        det = [v["Z"] is not None for R in refs.values() if R["pop"] == pop for k, v in R["rel"].items()
               if isinstance(v, dict) and g in (C.REGION[int(k.split("-")[0])], C.REGION[int(k.split("-")[1])])]
        row["Z_determinate_fraction"] = float(np.mean(det)) if det else None
        out[g] = row
    cross = {}
    for cond in ("A", "C", "D"):
        rr = [r for r in rel_all.get(cond, []) if r["pop"] == pop and r["category"] == "cross_body"]
        cross[cond] = {ax: b([r for r in rr if r["axis"] == ax]) for ax in ("H", "V", "Z")}
    out["cross_body_pairs"] = cross
    return out


# ------------------------------------------------------------------ judgments -----------------------------------------
def judgments(res, probes):
    J = {}
    new, hd = res["sk2d"]["A"].get("NEW", {}), res["sk2d"]["A"].get("HDHP", {})
    val = res["validity"]

    def valid_rate(k):
        v = val.get(k, {})
        n = sum(v.values())
        return v.get("VALID", 0) / n if n else 0.0
    h1_strict = all([valid_rate("NEW:A:SK2D") >= 0.9, valid_rate("HDHP:A:SK2D") >= 0.9]) and all(
        (d.get("by_region", {}).get(g) or 0) >= 0.70 for d in (new, hd) for g in C.REGIONS if d.get("by_region", {}).get(g) is not None) and all(
        (v or 0) <= 0.10 for d in (new, hd) for v in d.get("lr_swap_by_joint", {}).values()) and (new.get("target_identity", {}).get("correct_rate") or 0) >= 0.90
    h1_part = (new.get("pck@0.10") or 0) >= 0.50
    J["H1"] = "SUPPORTED" if h1_strict else ("PARTIAL" if h1_part else "NOT_SUPPORTED")
    rel = res["rel"]
    A, D = rel.get("A", {}).get("NEW", {}), rel.get("D", {}).get("NEW", {})

    def cat_ok(blk, ax, thr):
        return all((blk[ax]["by_category"][c].get("balanced_accuracy") or 0) >= thr for c in C.CATEGORIES if blk[ax]["by_category"][c]["n"])
    comp = {"image_plane": bool(A) and cat_ok(A, "H", 0.80) and cat_ok(A, "V", 0.80),
            "monocular_depth": bool(A) and cat_ok(A, "Z", 0.70),
            "explicit_3D": bool(D) and all((D[ax]["all"].get("balanced_accuracy") or 0) >= 0.90 for ax in ("H", "V", "Z")) and all(
                (res["ori"]["D"]["NEW"][k].get("accuracy") or 0) >= 0.70 for k in ("hips_facing", "chest_facing", "twist")),
            "consistency": bool(A) and all((A[ax]["antisymmetry"]["consistent_rate"] or 0) >= 0.90 and (A[ax]["cycle_closure"]["cyclic_rate"] if A[ax]["cycle_closure"]["cyclic_rate"] is not None else 1) <= 0.05 for ax in ("H", "V", "Z")),
            "temporal": (res["temp"]["B"]["all_fields_mean_balanced_accuracy"] or 0) >= 0.70 and (res["temp"]["reversal_response"]["correct_change_rate"] or 0) >= 0.60 and (res["temp"]["G_static"]["correct_rate"] or 0) >= 0.70}
    J["H2_components"] = comp
    J["H2"] = "SUPPORTED" if all(comp.values()) else ("PARTIAL" if any(comp.values()) else "NOT_SUPPORTED")
    if probes:
        loc = probes["localization"]
        fam = {"localization": (loc["T24"]["eval"]["NEW"]["pck@0.10"] >= 0.70) and (loc["T24"]["eval"]["NEW"]["pck@0.10"] - loc["token_pixels"]["eval"]["NEW"]["pck@0.10"] >= 0.10),
               "depth_relations": ((probes["global"]["pool_L24"]["rel_Z"]["eval"]["NEW"]["balanced_accuracy"] or 0) >= 0.70) and ((probes["global"]["pool_L24"]["rel_Z"]["eval"]["NEW"]["balanced_accuracy"] or 0) - (probes["global"]["pixel_24x24"]["rel_Z"]["eval"]["NEW"]["balanced_accuracy"] or 0) >= 0.10),
               "facing": ((probes["global"]["pool_L24"]["facing"]["eval"]["NEW"]["sector_accuracy"] or 0) >= 0.50) and ((probes["global"]["pool_L24"]["facing"]["eval"]["NEW"]["sector_accuracy"] or 0) - (probes["global"]["pixel_24x24"]["facing"]["eval"]["NEW"]["sector_accuracy"] or 0) >= 0.10)}
        J["H3_families"] = fam
        n = sum(fam.values())
        J["H3"] = "SUPPORTED" if n >= 2 else ("PARTIAL" if n == 1 else "NOT_SUPPORTED")
    else:
        J["H3"] = "NOT_EVALUATED"
    c = res["complementarity"]["DEV_WHAM"]["all"]
    f = res["complementarity"]["DEV_WHAM"].get("F_with_runtime_geometry", {})
    lo = (c.get("p_vlm_correct_given_hmr_wrong_ci95") or [0, 0])[0]
    src = (c.get("p_vlm_correct_given_hmr_wrong") or 0) >= 0.60 and lo > 0.50 and c.get("hmr_wrong", 0) >= 30
    fok = (f.get("p_F_correct_given_hmr_wrong") or 0) >= 0.30 and (f.get("p_F_wrong_given_hmr_correct") if f.get("p_F_wrong_given_hmr_correct") is not None else 1) <= 0.10
    J["H4_components"] = {"source_only_conditional": src, "F_override": fok}
    J["H4"] = "SUPPORTED" if (src and fok) else ("PARTIAL" if (src or fok) else "NOT_SUPPORTED")
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--responses", type=Path, required=True)
    ap.add_argument("--probes", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    man, labels, refs, resp = load(args.dataset, args.responses)
    res = {"validity": validity(man, resp)}
    s = sk2d_rows(man, labels, refs, resp, "A")
    res["sk2d"] = {"A": sk2d_summary(*s), "mean_pose_baseline": mean_pose_baseline(refs, s[0])}
    res["sk3d"], derived = {}, {}
    for cond in ("A", "C"):
        res["sk3d"][cond], derived[cond] = sk3d(man, labels, refs, resp, cond)
    rel_all, ori_all = {}, {}
    res["rel"], res["rel_matrices"], res["ori"] = {}, {}, {}
    for cond in ("A", "A_mirror", "B", "C", "D", "F"):
        rows, undet, cons, cl = rel_rows(man, labels, refs, resp, cond)
        rel_all[cond] = rows
        res["rel"][cond] = rel_summary(rows, undet, cons, cl)
        res["rel_matrices"][cond] = {p: {ax: {"joint": joint_matrix(rows, p, ax), "region": region_matrix(rows, p, ax)}
                                         for ax in ("H", "V", "Z")} for p in sorted({r["pop"] for r in rows})}
        ori_all[cond] = ori_rows(man, labels, refs, resp, cond)
        res["ori"][cond] = ori_summary(ori_all[cond])
    res["rel_blind_prior"] = {p: {ax: summary([r for r in blind_prior(refs, rel_all["A"]) if r["pop"] == p and r["axis"] == ax], ci=False)
                                  for ax in ("H", "V", "Z")} for p in ("NEW", "HDHP", "DEV")}
    res["ori_majority_prior"] = ori_majority(refs)
    res["ori_native_vs_joint"] = native_vs_joint(refs)
    res["direct_vs_derived"] = {c: direct_vs_derived(rel_all[c], man, refs, resp, c) for c in ("A", "C")}
    tB = temp_rows(man, labels, refs, resp, "B")
    tR = temp_rows(man, labels, refs, resp, "G_reversed")
    tS = temp_rows(man, labels, refs, resp, "G_static")
    res["temp"] = temp_summary(tB, tR, tS)
    res["temp"]["sampling_audit"] = sampling_audit(refs)
    res["counterfactual"] = {"mirror_rel": mirror_counterfactual(rel_all["A"], rel_all["A_mirror"], ("tid", "a", "b", "axis")),
                             "mirror_ori": mirror_counterfactual(ori_all["A"], ori_all["A_mirror"], ("tid", "field")),
                             "within_actor_ori": within_actor([{**r, "seq": r["seq"] + ":" + str(refs[r["tid"]]["actor"])} for r in ori_all["A"]])}
    res["match"] = match_summary(man, labels, refs, resp)
    res["complementarity"] = {"DEV_WHAM": complementarity(rel_all["A"], ori_all["A"], refs, "WHAM", "DEV", rel_all["F"], ori_all["F"]),
                              "NEW_HMR2": complementarity(rel_all["A"], ori_all["A"], refs, "HMR", "NEW"),
                              "DEV_HMR2": complementarity(rel_all["A"], ori_all["A"], refs, "HMR", "DEV")}
    res["f_alt"] = f_alt_summary(man, labels, refs, resp)
    probes = json.loads(args.probes.read_text()) if args.probes and args.probes.exists() else None
    res["probes"] = probes
    res["judgments"] = judgments(res, probes)
    res["capability_matrix"] = {p: capability_matrix(rel_all, ori_all, res, refs, p) for p in ("NEW", "HDHP")}
    res["accounting"] = {"items": len(man["items"]), "responses": len(resp), "targets": dict(Counter(r["pop"] for r in refs.values())),
                         "sequences": {p: len({r["sequence"] for r in refs.values() if r["pop"] == p}) for p in ("NEW", "HDHP", "DEV", "PROBE")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=lambda o: o if not isinstance(o, (np.integer, np.floating)) else o.item()))
    print(json.dumps(res["judgments"], indent=1))


if __name__ == "__main__":
    main()
