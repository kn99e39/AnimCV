"""W154 analysis (vislab70, CPU, numpy only): native-answer scores of the frozen (B) and fine-tuned (D) Qwen3-VL, the
order-blind prior (A), the W153 temporal readout (C) and the W153 static-difference diagnostic -> aggregate metrics,
sequence-cluster bootstrap and the declared verdicts (``examples/experimental_body_frame/w154_declaration.json``).

  gate      Stage 2 decision from VAL_SELECT (frozen VAL metric vs the pilot marks).
  analyze   full aggregate report.
Output: aggregate JSON only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import w153_relations as REL
import w154_qa as QA

N_BOOT = 2000
SEED = 154
REGION = {j: r for r, js in {"head": (15,), "arm": (16, 17, 18, 19, 20, 21), "leg": (1, 2, 4, 5, 7, 8)}.items() for j in js}


def J(p):
    return json.loads(Path(p).read_text())


def subj_key(s):
    return str(tuple(s)) if isinstance(s, list) else str(s)


# ------------------------------------------------------------------------------------------------------ table ---
class Table:
    """One row per item of one population, with predictions of every available model."""

    def __init__(self, items_dir, pop, evals, prior):
        self.ans = J(Path(items_dir) / f"{pop}.answers.json")
        n = len(self.ans)
        self.pop = pop
        g = lambda k: np.array([a.get(k) for a in self.ans], dtype=object)  # noqa: E731
        self.family, self.kind, self.seq = g("family").astype(str), g("kind").astype(str), g("sequence").astype(str)
        self.label = np.array([-9 if a["label"] is None else a["label"] for a in self.ans])
        self.fwd_label = np.array([a.get("fwd_label", -9) for a in self.ans])
        self.group = g("group").astype(str)
        self.linked = np.array([bool(a.get("linked")) for a in self.ans])
        self.subject = [subj_key(a["subject"]) for a in self.ans]
        self.order = [a["order"] for a in self.ans]
        self.pred, self.forced, self.lp, self.top_letter, self.gen = {}, {}, {}, {}, {}
        for m, d in evals.items():
            p = Path(d) / f"{pop}.scores.json"
            if not p.exists():
                continue
            sc = {s["id"]: s for s in J(p)}
            self.lp[m] = [np.array(sc[a["id"]]["lp"]) for a in self.ans]
            self.pred[m] = np.array([self.order[i][int(np.argmax(self.lp[m][i]))] for i in range(n)])
            self.forced[m] = np.array([self._forced(i, self.lp[m][i]) for i in range(n)])
            self.top_letter[m] = np.array([sc[a["id"]]["top_is_letter"] for a in self.ans])
            gp = Path(d) / f"{pop}.generation.json"
            if gp.exists():
                self.gen[m] = J(gp)
        # prior
        pp, pf = [], []
        for i, a in enumerate(self.ans):
            c = np.array(prior.get(a["family"], {}).get(self.subject[i], [1] * QA.n_classes(a["family"])), float)
            pp.append(int(np.argmax(c)))
            nc = QA.NONE_CLASS.get(a["family"])
            if nc is not None:
                c = c.copy()
                c[nc] = -1
            pf.append(int(np.argmax(c)))
        self.pred["A"] = np.array(pp)
        self.forced["A"] = np.array(pf)
        self.seq_names = sorted(set(self.seq.tolist()))
        self.si = np.array([self.seq_names.index(s) for s in self.seq])

    def _forced(self, i, lp):
        nc = QA.NONE_CLASS.get(self.family[i])
        order = self.order[i]
        best = max((k for k in range(len(order)) if order[k] != nc), key=lambda k: lp[k])
        return order[best]

    def idx(self, families=None, kinds=None, extra=None):
        m = np.ones(len(self.ans), bool)
        if families is not None:
            m &= np.isin(self.family, list(families))
        if kinds is not None:
            m &= np.isin(self.kind, list(kinds))
        if extra is not None:
            m &= extra
        return np.where(m)[0]

    def pairs(self, families, kinds=("fwd", "rev")):
        """(fwd_row, rev_row) for the same group / family / template set."""
        key = {}
        for i in self.idx(families, kinds):
            key.setdefault((self.group[i], self.family[i]), {})[self.kind[i]] = i
        out = [(d[kinds[0]], d[kinds[1]]) for d in key.values() if kinds[0] in d and kinds[1] in d]
        return np.array(out, int).reshape(-1, 2)


# -------------------------------------------------------------------------------------------------- bootstrap ---
class Boot:
    def __init__(self, seqs, rng):
        self.names = sorted(set(seqs))
        self.S = len(self.names)
        self.pick = rng.integers(self.S, size=(N_BOOT, self.S))

    def run(self, stat, groups):
        """stat(index arrays per sequence selection) for the full data and each resample.  groups: list (per seq) of
        row-index arrays (any indexing unit)."""
        full = stat(np.concatenate(groups) if groups else np.array([], int))
        d = np.array([stat(np.concatenate([groups[s] for s in p])) for p in self.pick])
        return full, d


def ci(full, d):
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    return {"value": None if full is None or not np.isfinite(full) else float(full),
            "lo": float(np.percentile(d[ok], 2.5)) if ok.any() else None, "hi": float(np.percentile(d[ok], 97.5)) if ok.any() else None}


def ba(y, p):
    cls = np.unique(y)
    if len(cls) == 0:
        return np.nan
    return float(np.mean([(p[y == c] == c).mean() for c in cls]))


def by_seq(T, rows):
    return [rows[T.si[rows] == s] for s in range(len(T.seq_names))]


def by_seq_pairs(T, prs):
    return [np.where(T.si[prs[:, 0]] == s)[0] for s in range(len(T.seq_names))]


# --------------------------------------------------------------------------------------------- family metrics ---
def family_block(T, B, fam, models, kinds=("fwd", "rev"), pair_kinds=("fwd", "rev")):
    rows = T.idx([fam], kinds)
    prs = T.pairs([fam], pair_kinds)
    out = {"items": int(len(rows)), "pairs": int(len(prs)), "label_dist": np.bincount(T.label[rows], minlength=QA.n_classes(fam)).tolist()}
    g_rows, g_prs = by_seq(T, rows), by_seq_pairs(T, prs)
    for m in models:
        if m not in T.pred:
            continue
        p = T.pred[m]
        r = {}
        r["ba"] = ci(*B.run(lambda ix: ba(T.label[ix], p[ix]), g_rows))
        r["acc"] = float((p[rows] == T.label[rows]).mean())
        both = (p[prs[:, 0]] == T.label[prs[:, 0]]) & (p[prs[:, 1]] == T.label[prs[:, 1]])
        r["paired"] = ci(*B.run(lambda ix: both[ix].mean() if len(ix) else np.nan, g_prs))
        nonep = T.label[prs[:, 0]] == QA.NONE_CLASS.get(fam, -5)
        r["paired_directional"] = float(both[~nonep].mean()) if (~nonep).any() else None
        r["paired_none"] = float(both[nonep].mean()) if nonep.any() else None
        if fam in QA.NONE_CLASS:
            dr = rows[T.label[rows] != QA.NONE_CLASS[fam]]
            r["forced_directional_acc"] = float((T.forced[m][dr] == T.label[dr]).mean()) if len(dr) else None
            dp = prs[~nonep]
            fb = (T.forced[m][dp[:, 0]] == T.label[dp[:, 0]]) & (T.forced[m][dp[:, 1]] == T.label[dp[:, 1]])
            r["forced_directional_paired"] = float(fb.mean()) if len(dp) else None
            r["pred_none_rate"] = float((p[rows] == QA.NONE_CLASS[fam]).mean())
            r["same_answer_fwd_rev"] = float((p[prs[:, 0]] == p[prs[:, 1]]).mean())
        r["pred_dist"] = np.bincount(p[rows], minlength=QA.n_classes(fam)).tolist()
        r["per_sequence"] = {T.seq_names[s]: {"ba": ba(T.label[g_rows[s]], p[g_rows[s]]) if len(g_rows[s]) else None,
                                              "paired": float(both[g_prs[s]].mean()) if len(g_prs[s]) else None} for s in range(len(T.seq_names))}
        out[m] = r
    if "D" in out and "B" in out:
        pD, pB = T.pred["D"], T.pred["B"]
        bD = (pD[prs[:, 0]] == T.label[prs[:, 0]]) & (pD[prs[:, 1]] == T.label[prs[:, 1]])
        bB = (pB[prs[:, 0]] == T.label[prs[:, 0]]) & (pB[prs[:, 1]] == T.label[prs[:, 1]])
        out["D_minus_B"] = {"ba": ci(*B.run(lambda ix: ba(T.label[ix], pD[ix]) - ba(T.label[ix], pB[ix]), g_rows)),
                            "paired": ci(*B.run(lambda ix: (bD[ix].mean() - bB[ix].mean()) if len(ix) else np.nan, g_prs))}
    return out


def macro_paired(T, B, fams, m_a, m_b=None, pair_kinds=("fwd", "rev")):
    """Macro (over families) paired correctness of model m_a (minus m_b), bootstrap over sequences."""
    per = []
    for fam in fams:
        prs = T.pairs([fam], pair_kinds)
        if len(prs) == 0:
            continue
        ok = {}
        for m in (m_a, m_b):
            if m is None:
                continue
            p = T.pred[m]
            ok[m] = (p[prs[:, 0]] == T.label[prs[:, 0]]) & (p[prs[:, 1]] == T.label[prs[:, 1]])
        per.append((prs, ok))
    seq_rows = [[np.where(T.si[prs[:, 0]] == s)[0] for s in range(len(T.seq_names))] for prs, _ in per]

    def val(pick_seqs):
        vals = []
        for (prs, ok), sr in zip(per, seq_rows):
            ix = np.concatenate([sr[s] for s in pick_seqs])
            if len(ix) == 0:
                return np.nan
            v = ok[m_a][ix].mean() - (ok[m_b][ix].mean() if m_b else 0.0)
            vals.append(v)
        return float(np.mean(vals))
    full = val(range(len(T.seq_names)))
    d = np.array([val(p) for p in B.pick])
    return ci(full, d)


def macro_ba(T, B, fams, kinds, m_a, m_b=None):
    per = []
    for fam in fams:
        rows = T.idx([fam], kinds)
        per.append((rows, [rows[T.si[rows] == s] for s in range(len(T.seq_names))]))

    def val(pick_seqs):
        vals = []
        for rows, sr in per:
            ix = np.concatenate([sr[s] for s in pick_seqs])
            if len(ix) == 0:
                return np.nan
            v = ba(T.label[ix], T.pred[m_a][ix]) - (ba(T.label[ix], T.pred[m_b][ix]) if m_b else 0.0)
            vals.append(v)
        return float(np.mean(vals))
    return ci(val(range(len(T.seq_names))), np.array([val(p) for p in B.pick]))


# ----------------------------------------------------------------------------------------------- merge pops ---
class Merged(Table):
    """Concatenation of two tables (same models) for the pooled primary population."""

    def __init__(self, tabs):
        self.ans = sum((t.ans for t in tabs), [])
        self.pop = "+".join(t.pop for t in tabs)
        cat = lambda k: np.concatenate([getattr(t, k) for t in tabs])  # noqa: E731
        for k in ("family", "kind", "seq", "label", "fwd_label", "group", "linked"):
            setattr(self, k, cat(k))
        self.group = np.array([f"{t.pop}:{g}" for t in tabs for g in t.group])
        self.subject = sum((t.subject for t in tabs), [])
        self.order = sum((t.order for t in tabs), [])
        ms = set.intersection(*[set(t.pred) for t in tabs])
        self.pred = {m: np.concatenate([t.pred[m] for t in tabs]) for m in ms}
        self.forced = {m: np.concatenate([t.forced[m] for t in tabs]) for m in ms}
        self.seq_names = sorted(set(self.seq.tolist()))
        self.si = np.array([self.seq_names.index(s) for s in self.seq])


# ---------------------------------------------------------------------------------------------- EVAL controls ---
def controls(T, B, models):
    out = {}
    for m in models:
        if m not in T.pred:
            continue
        p = T.pred[m]
        r = {}
        # duplicated frames
        for fams, name in ((QA.PRIMARY, "primary"), (("B_mot2", "B_dist2"), "2d")):
            rows = T.idx(fams, ["dup"])
            if len(rows):
                r[f"dup_none_rate_{name}"] = ci(*B.run(lambda ix: (p[ix] == T.label[ix]).mean() if len(ix) else np.nan, by_seq(T, rows)))
        # blank second image vs matched forward
        rows = T.idx(QA.PRIMARY, ["blank"])
        if len(rows):
            fwd = {(T.group[i], T.family[i]): i for i in T.idx(QA.PRIMARY, ["fwd"])}
            fr = np.array([fwd[(T.group[i], T.family[i])] for i in rows])
            agree = (p[rows] == T.fwd_label[rows]).astype(float)
            matched = (p[fr] == T.label[fr]).astype(float)
            r["blank_agree_fwd_label"] = float(agree.mean())
            r["blank_none_rate"] = float(np.mean([p[i] == QA.NONE_CLASS[T.family[i]] for i in rows]))
            r["matched_minus_blank"] = ci(*B.run(lambda ix: matched[ix].mean() - agree[ix].mean() if len(ix) else np.nan,
                                                 [np.where(T.si[rows] == s)[0] for s in range(len(T.seq_names))]))
        # far pair
        rows = T.idx(QA.PRIMARY, ["far"])
        if len(rows):
            r["far_macro_ba"] = macro_ba(T, B, QA.PRIMARY, ["far"], m)
            r["far_per_family_ba"] = {f: ba(T.label[T.idx([f], ["far"])], p[T.idx([f], ["far"])]) for f in QA.PRIMARY}
        # held-out phrasing
        if len(T.idx(QA.PRIMARY, ["fwd_heldout"])):
            r["heldout_macro_paired"] = macro_paired(T, B, QA.PRIMARY, m, pair_kinds=("fwd_heldout", "rev_heldout"))
            r["heldout_macro_ba"] = macro_ba(T, B, QA.PRIMARY, ["fwd_heldout", "rev_heldout"], m)
            r["seen_macro_paired_same_groups"] = macro_paired(T, B, QA.PRIMARY, m)
        # static anchors
        st = {}
        for f in QA.STATIC:
            rows = T.idx([f], ["static_ind", "static_a", "static_b"])
            if len(rows):
                st[f] = {"items": int(len(rows)), "ba": ci(*B.run(lambda ix: ba(T.label[ix], p[ix]), by_seq(T, rows))),
                         "acc": float((p[rows] == T.label[rows]).mean())}
        r["static"] = st
        # whole body
        prs = T.pairs(["D_limb"])
        if len(prs):
            r["D_limb"] = {"acc_fwd": float((p[prs[:, 0]] == T.label[prs[:, 0]]).mean()), "acc_rev": float((p[prs[:, 1]] == T.label[prs[:, 1]]).mean()),
                           "same_answer_fwd_rev": float((p[prs[:, 0]] == p[prs[:, 1]]).mean()),
                           "both_correct": float(((p[prs[:, 0]] == T.label[prs[:, 0]]) & (p[prs[:, 1]] == T.label[prs[:, 1]])).mean()), "pairs": int(len(prs))}
        out[m] = r
    if "D" in T.pred and "B" in T.pred:
        out["D_minus_B"] = {"far_macro_ba": macro_ba(T, B, QA.PRIMARY, ["far"], "D", "B") if len(T.idx(QA.PRIMARY, ["far"])) else None}
        if len(T.idx(QA.PRIMARY, ["fwd_heldout"])):
            out["D_minus_B"]["heldout_macro_paired"] = macro_paired(T, B, QA.PRIMARY, "D", "B", ("fwd_heldout", "rev_heldout"))
            out["D_minus_B"]["seen_macro_paired"] = macro_paired(T, B, QA.PRIMARY, "D", "B")
        sd = {}
        for f in QA.STATIC:
            rows = T.idx([f], ["static_ind", "static_a", "static_b"])
            if len(rows):
                sd[f] = ci(*B.run(lambda ix: ba(T.label[ix], T.pred["D"][ix]) - ba(T.label[ix], T.pred["B"][ix]), by_seq(T, rows)))
        out["D_minus_B"]["static_ba"] = sd
    return out


def linked(T, models):
    """Static-vs-change and 2D-vs-3D on the same subjects (EVAL_FRESH)."""
    out = {}
    for m in models:
        if m not in T.pred:
            continue
        p = T.pred[m]
        ok = p == T.label
        r = {}
        for cf, sf in (("C_depth", "A_depth"), ("C_flex", "A_flex")):
            st = {}
            for i in T.idx([sf], ["static_a", "static_b"]):
                st.setdefault(T.group[i], {})[T.kind[i]] = ok[i]
            rows = [i for i in T.idx([cf], ["fwd"]) if T.group[i] in st and len(st[T.group[i]]) == 2]
            both = np.array([st[T.group[i]]["static_a"] and st[T.group[i]]["static_b"] for i in rows], bool)
            ch = ok[np.array(rows, int)] if rows else np.array([], bool)
            r[cf] = {"items": len(rows), "static_both_correct": float(both.mean()) if rows else None,
                     "change_correct_given_static_both": float(ch[both].mean()) if both.any() else None,
                     "change_correct_given_static_not": float(ch[~both].mean()) if (~both).any() else None,
                     "static_right_change_wrong": float((both & ~ch).mean()) if rows else None}
        for f2, f3 in (("B_dist2", "C_dist"), ("B_mot2", "C_motion")):
            d2 = {T.group[i]: ok[i] for i in T.idx([f2], ["fwd"], T.linked)}
            rows = [i for i in T.idx([f3], ["fwd"]) if T.group[i] in d2]
            a2 = np.array([d2[T.group[i]] for i in rows], bool)
            a3 = ok[np.array(rows, int)] if rows else np.array([], bool)
            r[f"{f2}_vs_{f3}"] = {"items": len(rows), "2d_correct": float(a2.mean()) if rows else None, "3d_correct": float(a3.mean()) if rows else None,
                                  "3d_given_2d_right": float(a3[a2].mean()) if a2.any() else None, "3d_given_2d_wrong": float(a3[~a2].mean()) if (~a2).any() else None,
                                  "2d_right_3d_wrong": float((a2 & ~a3).mean()) if rows else None}
        rows = T.idx(["C_motion"], ["fwd", "rev"])
        mv = rows[T.label[rows] != QA.NONE_CLASS["C_motion"]]
        r["C_motion_pred_equals_prior_axis"] = float((p[mv] == T.pred["A"][mv]).mean()) if len(mv) else None
        r["C_motion_label_equals_prior_axis"] = float((T.label[mv] == T.pred["A"][mv]).mean()) if len(mv) else None
        out[m] = r
    return out


def fmt(T, models):
    out = {}
    for m in models:
        if m not in T.gen:
            continue
        g = T.gen[m]
        idmap = {a["id"]: i for i, a in enumerate(T.ans)}
        parsed = [x for x in g if x["parsed"] is not None]
        agree = [QA.LETTERS.index(x["parsed"]) == int(np.argmax(T.lp[m][idmap[x["id"]]])) for x in parsed]
        out[m] = {"generated": len(g), "parse_success": len(parsed) / max(len(g), 1), "parsed_agrees_with_score": float(np.mean(agree)) if agree else None,
                  "top_token_is_letter": float(T.top_letter[m].mean()),
                  "letter_mass_mean": float(np.mean([np.exp(v).sum() for v in T.lp[m]])), "examples": [x["text"] for x in g[:8]]}
    return out


# --------------------------------------------------------------------------------------------- W153 controls ---
def w153_controls(T, B, w153_dir, samples):
    """Forced directional accuracy on EVAL_FRESH directional C_dist / C_flex / C_motion fwd/rev items for the W153
    temporal readout, the W153 static-difference diagnostic, and B / D / A on the same items."""
    d = Path(w153_dir)
    tf = dict(np.load(d / "pred__C_temporal__EVAL_FRESH__tfwd.npz"))
    tr = dict(np.load(d / "pred__C_temporal__EVAL_FRESH__trev.npz"))
    st = dict(np.load(d / "pred__C_static__EVAL_FRESH__static.npz"))
    ti = {(str(p), int(t)): i for i, (p, t) in enumerate(zip(tf["pair"], tf["t"]))}
    si = {(str(p), int(t)): i for i, (p, t) in enumerate(zip(st["pair"], st["t"]))}
    out = {}
    for fam in ("C_dist", "C_flex", "C_motion"):
        prs = T.pairs([fam])
        keep, preds_r, preds_s = [], [], []
        for f_row, r_row in prs:
            if T.label[f_row] == QA.NONE_CLASS[fam]:
                continue
            a_ = T.ans[f_row]
            t = min(a_["frames"])
            key = (a_["pair"], t)
            if key not in ti:
                continue
            sub = a_["subject"]
            rp, sp = [], []
            for row, src, (fa, fb) in ((f_row, tf, (t, t + REL.DELTA_T)), (r_row, tr, (t + REL.DELTA_T, t))):
                k = ti[key]
                if fam == "C_dist":
                    pk = REL.PAIRS.index(tuple(sorted(sub)))
                    rp.append(0 if src["dchange"][k, pk] > 0 else 1)
                    sv = st["dist"][si[(a_["pair"], fb)], pk] - st["dist"][si[(a_["pair"], fa)], pk] if (a_["pair"], fb) in si and (a_["pair"], fa) in si else np.nan
                    sp.append(0 if sv > 0 else 1 if sv <= 0 else -1)
                elif fam == "C_flex":
                    fi = REL.FLEX_NAMES.index(sub)
                    rp.append(0 if src["flexchange"][k, fi] * QA.FLEX_MORE[sub] > 0 else 1)
                    sv = (st["flex"][si[(a_["pair"], fb)], fi] - st["flex"][si[(a_["pair"], fa)], fi]) * QA.FLEX_MORE[sub] if (a_["pair"], fb) in si and (a_["pair"], fa) in si else np.nan
                    sp.append(0 if sv > 0 else 1 if sv <= 0 else -1)
                else:
                    rp.append(int(np.argmax(src["motion"][k, int(sub) - 1])))
                    sp.append(-1)
            keep.append((f_row, r_row))
            preds_r.append(rp)
            preds_s.append(sp)
        keep = np.array(keep, int).reshape(-1, 2)
        if len(keep) == 0:
            continue
        lab = T.label[keep]
        res = {"pairs": int(len(keep))}
        cands = {"W153_readout": np.array(preds_r)}
        if fam != "C_motion":
            cands["W153_static_difference"] = np.array(preds_s)
        for m in ("A", "B", "D"):
            if m in T.forced:
                cands[m] = T.forced[m][keep]
        g = [np.where(T.si[keep[:, 0]] == s)[0] for s in range(len(T.seq_names))]
        for name, pr in cands.items():
            okk = pr == lab
            res[name] = {"forced_acc": float(okk.mean()), "forced_paired": ci(*B.run(lambda ix: okk[ix].all(1).mean() if len(ix) else np.nan, g))}
        out[fam] = res
    return out


def region_of(fam, subj):
    if fam in ("C_flex", "A_flex"):
        return subj.split()[-1] if subj != "trunk" else "trunk"
    js = [int(x) for x in subj.strip("()").split(",")] if subj.startswith("(") else [int(subj)]
    rs = sorted(REGION.get(j, "other") for j in js)
    return "-".join(rs)


def by_region(M, models):
    """Declared breakdown: accuracy / BA per body region (pairs: region pair; flexion: joint type), fwd + rev pooled."""
    out = {}
    for fam in QA.PRIMARY + ("B_mot2", "B_dist2"):
        rows = M.idx([fam], ["fwd", "rev"])
        reg = np.array([region_of(fam, M.subject[i]) for i in rows])
        r = {}
        for g in sorted(set(reg.tolist())):
            ix = rows[reg == g]
            r[g] = {"items": int(len(ix)), **{m: {"acc": float((M.pred[m][ix] == M.label[ix]).mean()), "ba": ba(M.label[ix], M.pred[m][ix])}
                                              for m in models if m in M.pred}}
        out[fam] = r
    return out


# --------------------------------------------------------------------------------------------- post-hoc diagnostics ---
def post_hoc(M, B, Tf):
    """Diagnostics added after the results (do not enter any verdict): where the D gain comes from (none-class vs
    direction), agreement with the order-blind prior, directional-only paired correctness, blank breakdown."""
    out = {"note": "post hoc; computed after the fine-tuned results; not part of any declared criterion"}
    rows = M.idx(QA.PRIMARY, ["fwd", "rev"])
    nonecls = np.array([QA.NONE_CLASS.get(f, -5) for f in M.family])
    is_none = M.label == nonecls
    for m in ("A", "B", "D"):
        if m not in M.pred:
            continue
        p = M.pred[m]
        r = {"agree_with_prior_A": float((p[rows] == M.pred["A"][rows]).mean()),
             "acc_when_prior_wrong": float((p[rows] == M.label[rows])[M.pred["A"][rows] != M.label[rows]].mean()),
             "acc_when_prior_right": float((p[rows] == M.label[rows])[M.pred["A"][rows] == M.label[rows]].mean()),
             "none_recall": float((p[rows] == nonecls[rows])[is_none[rows]].mean()),
             "false_none_on_directional": float((p[rows] == nonecls[rows])[~is_none[rows]].mean()),
             "directional_acc_on_directional_labels": float((p[rows] == M.label[rows])[~is_none[rows]].mean())}
        per = {}
        for f in QA.PRIMARY:
            prs = M.pairs([f])
            dp = prs[M.label[prs[:, 0]] != QA.NONE_CLASS[f]]
            per[f] = {"directional_pairs": int(len(dp)),
                      "paired_correct": float(((p[dp[:, 0]] == M.label[dp[:, 0]]) & (p[dp[:, 1]] == M.label[dp[:, 1]])).mean()),
                      "forced_paired_correct": float(((M.forced[m][dp[:, 0]] == M.label[dp[:, 0]]) & (M.forced[m][dp[:, 1]] == M.label[dp[:, 1]])).mean()),
                      "forced_same_answer_fwd_rev": float((M.forced[m][dp[:, 0]] == M.forced[m][dp[:, 1]]).mean())}
        r["directional_pairs"] = per
        out[m] = r
    if "D" in M.pred:
        dps = {f: (lambda prs: prs[M.label[prs[:, 0]] != QA.NONE_CLASS[f]])(M.pairs([f])) for f in QA.PRIMARY}

        def stat_dir(pick):
            v = []
            for f, dp in dps.items():
                sr = [np.where(M.si[dp[:, 0]] == s)[0] for s in range(len(M.seq_names))]
                ix = np.concatenate([sr[s] for s in pick])
                if len(ix) == 0:
                    return np.nan
                d = dp[ix]
                okD = (M.forced["D"][d[:, 0]] == M.label[d[:, 0]]) & (M.forced["D"][d[:, 1]] == M.label[d[:, 1]])
                okB = (M.forced["B"][d[:, 0]] == M.label[d[:, 0]]) & (M.forced["B"][d[:, 1]] == M.label[d[:, 1]])
                v.append(okD.mean() - okB.mean())
            return float(np.mean(v))
        out["macro_forced_directional_paired_D_minus_B"] = ci(stat_dir(range(len(M.seq_names))), np.array([stat_dir(p) for p in B.pick]))
    # blank breakdown (EVAL_FRESH)
    bl = {}
    rows = Tf.idx(QA.PRIMARY, ["blank"])
    fwd = {(Tf.group[i], Tf.family[i]): i for i in Tf.idx(QA.PRIMARY, ["fwd"])}
    fr = np.array([fwd[(Tf.group[i], Tf.family[i])] for i in rows])
    fl_none = np.array([Tf.fwd_label[i] == QA.NONE_CLASS[Tf.family[i]] for i in rows])
    for m in ("B", "D"):
        if m not in Tf.pred:
            continue
        p = Tf.pred[m]
        bl[m] = {sub: {"items": int(msk.sum()), "blank_agree_fwd_label": float((p[rows] == Tf.fwd_label[rows])[msk].mean()),
                       "matched_fwd_correct": float((p[fr] == Tf.label[fr])[msk].mean()),
                       "blank_answer_equals_matched_answer": float((p[rows] == p[fr])[msk].mean())}
                 for sub, msk in (("fwd_label_none", fl_none), ("fwd_label_directional", ~fl_none))}
    out["blank_breakdown_EVAL_FRESH"] = bl
    return out


# ------------------------------------------------------------------------------------------------------ verdict ---
def verdict(R):
    P = R["pooled_primary"]
    s1d = P["macro_paired_D_minus_B"]
    s1p = P["macro_paired_D_minus_A"]
    S1 = bool(s1d["value"] is not None and s1d["value"] >= 0.10 and s1d["lo"] > 0 and s1p["value"] >= 0.05 and s1p["lo"] > 0)
    fam_ok = {f: bool(P[f]["D_minus_B"]["ba"]["value"] >= 0.05 and P[f]["D_minus_B"]["ba"]["lo"] > 0) for f in ("C_dist", "C_flex", "C_motion")}
    S2 = sum(fam_ok.values()) >= 2
    c = R["EVAL_FRESH"]["controls"]
    far = c["D_minus_B"]["far_macro_ba"]
    S3a = bool(far["value"] >= 0.05 and far["lo"] > 0)
    mb = c["D"]["matched_minus_blank"]
    S3b = bool(mb["value"] >= 0.10 and mb["lo"] > 0)
    if S1 and S2 and S3a and S3b:
        v = "SUCCESS"
    elif S1 or S2:
        v = "PARTIAL"
    else:
        near = s1d["value"] >= 0.10 or sum(P[f]["D_minus_B"]["ba"]["value"] >= 0.05 for f in fam_ok) >= 2
        half = s1d["value"] < 0.05 and sum(P[f]["D_minus_B"]["ba"]["value"] >= 0.025 for f in fam_ok) < 2
        v = "INCONCLUSIVE" if near else "FAILURE" if half else "INCONCLUSIVE"
    return {"S1": S1, "S2": S2, "S2_families": fam_ok, "S3a": S3a, "S3b": S3b, "verdict": v}


# ----------------------------------------------------------------------------------------------------- commands ---
def val_metric_from(items_dir, scores_path):
    ans = J(Path(items_dir) / "VAL_SELECT.answers.json")
    sc = {s["id"]: s for s in J(scores_path)}
    fam = {}
    for an in ans:
        p = an["order"][int(np.argmax(sc[an["id"]]["lp"]))]
        fam.setdefault(an["family"], []).append((an["label"], p))
    out = {f: ba(np.array([x for x, _ in v]), np.array([y for _, y in v])) for f, v in fam.items()}
    out["mean"] = float(np.mean([out[f] for f in QA.PRIMARY]))
    return out


def cmd_gate_(a):
    frozen = val_metric_from(a.items, Path(a.frozen) / "VAL_SELECT.scores.json")
    marks = [json.loads(l) for l in Path(a.val).read_text().splitlines() if l.strip()]
    best = max(marks, key=lambda r: r["mean"])
    used = sum(json.loads(l)["seconds"] for l in Path(a.jobs).read_text().splitlines() if l.strip())
    signal = best["mean"] - frozen["mean"] >= 0.03
    total = int(min(1300, 400 + math.floor((7200 - used - 1300 - 300 - 60) / 2.02)))
    dec = {"frozen_val": frozen, "marks": marks, "best_mark": best["step"], "gain": best["mean"] - frozen["mean"], "learning_signal": bool(signal),
           "gpu_used_s": used, "extend_to_steps": total if signal else None}
    Path(a.out).write_text(json.dumps(dec, indent=1) + "\n")
    print(json.dumps(dec, indent=1))


def cmd_analyze(a):
    prior = J(a.prior)
    evals = {"B": a.frozen}
    if a.ft:
        evals["D"] = a.ft
    models = ["A", "B", "D"]
    R = {}
    tabs = {}
    for pop in ("EVAL_FRESH", "EVAL_UNUSED", "VAL_SELECT"):
        T = Table(a.items, pop, evals, prior)
        tabs[pop] = T
        B = Boot(T.seq.tolist(), np.random.default_rng(SEED))
        r = {"sequences": T.seq_names, "items": len(T.ans), "format": fmt(T, models)}
        fams = [f for f in QA.TEMPORAL if len(T.idx([f], ["fwd"]))]
        r["families"] = {f: family_block(T, B, f, models) for f in fams}
        if pop == "EVAL_FRESH":
            r["controls"] = controls(T, B, models)
            r["linked"] = linked(T, models)
            r["w153"] = w153_controls(T, B, a.w153, None)
        elif pop == "EVAL_UNUSED":
            r["controls"] = {m: {"dup_none_rate_primary": ci(*B.run(lambda ix: (T.pred[m][ix] == T.label[ix]).mean() if len(ix) else np.nan, by_seq(T, T.idx(QA.PRIMARY, ["dup"]))))}
                             for m in ("B", "D") if m in T.pred}
            if "D" in T.pred:
                r["S1_statistic"] = macro_paired(T, B, QA.PRIMARY, "D", "B")
        R[pop] = r
    M = Merged([tabs["EVAL_FRESH"], tabs["EVAL_UNUSED"]])
    B = Boot(M.seq.tolist(), np.random.default_rng(SEED))
    P = {"sequences": M.seq_names}
    for f in QA.PRIMARY + ("B_mot2", "B_dist2"):
        P[f] = family_block(M, B, f, models)
    for m in models:
        if m in M.pred:
            P[f"macro_paired_{m}"] = macro_paired(M, B, QA.PRIMARY, m)
            P[f"macro_ba_{m}"] = macro_ba(M, B, QA.PRIMARY, ["fwd", "rev"], m)
            P[f"macro_paired_2d_{m}"] = macro_paired(M, B, ("B_mot2", "B_dist2"), m)
            P[f"dup_none_rate_primary_{m}"] = ci(*B.run(lambda ix: (M.pred[m][ix] == M.label[ix]).mean() if len(ix) else np.nan, by_seq(M, M.idx(QA.PRIMARY, ["dup"])))) if m != "A" else None
    if "D" in M.pred:
        P["macro_paired_D_minus_B"] = macro_paired(M, B, QA.PRIMARY, "D", "B")
        P["macro_paired_D_minus_A"] = macro_paired(M, B, QA.PRIMARY, "D", "A")
        P["macro_paired_2d_D_minus_B"] = macro_paired(M, B, ("B_mot2", "B_dist2"), "D", "B")
    P["by_region"] = by_region(M, models)
    R["pooled_primary"] = P
    if "D" in M.pred:
        R["post_hoc"] = post_hoc(M, B, tabs["EVAL_FRESH"])
    R["prior_note"] = "A = per (family, subject) TRAIN majority over forward + reversed (order-blind)"
    if a.val:
        R["val_curve"] = [json.loads(l) for l in Path(a.val).read_text().splitlines() if l.strip()]
        R["val_frozen"] = val_metric_from(a.items, Path(a.frozen) / "VAL_SELECT.scores.json")
    if a.trainlog:
        R["train_curve"] = [json.loads(l) for l in Path(a.trainlog).read_text().splitlines() if l.strip()]
    if "D" in M.pred:
        R["verdict"] = verdict(R)
    Path(a.out).write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps(R.get("verdict"), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("gate")
    for k in ("items", "frozen", "val", "jobs", "out"):
        p.add_argument(f"--{k}", required=True)
    p = sp.add_parser("analyze")
    for k in ("items", "frozen", "prior", "w153", "out"):
        p.add_argument(f"--{k}", required=True)
    for k in ("ft", "val", "trainlog"):
        p.add_argument(f"--{k}")
    a = ap.parse_args()
    {"gate": cmd_gate_, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
