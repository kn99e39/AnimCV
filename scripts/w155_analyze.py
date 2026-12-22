"""W155 analysis (vislab70 WHAM env, CPU, numpy): spatial readouts, T0 explicit difference, T1 ordered decoder, joint-
input diagnostic, native W154 answers and the order-blind prior on the same W154 items + the swap set -> aggregate
metrics, sequence-cluster bootstrap and the declared verdicts (examples/experimental_body_frame/w155_declaration.json).

  stage0   W153 static-difference reproduction (EVAL_FRESH forced paired C_dist / C_flex) from the W153 predictions
  analyze  full report (aggregate JSON only)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import w153_relations as REL  # noqa: E402
import w154_data as W154D  # noqa: E402
import w154_qa as QA  # noqa: E402
import w155_decode as DEC  # noqa: E402

N_BOOT, SEED = 2000, 155
W153 = Path("/ssd/nd/animcv-w153")
W154 = Path("/ssd/nd/animcv-w154")
W155 = Path("/ssd/nd/animcv-w155")
EVAL_POPS = ("EVAL_FRESH", "EVAL_UNUSED")
FAMS = DEC.TEMPORAL_FAMS
PRIM = DEC.PRIMARY
REGION = {j: r for r, js in {"head": (15,), "arm": (16, 17, 18, 19, 20, 21), "leg": (1, 2, 4, 5, 7, 8)}.items() for j in js}


def J(p):
    return json.loads(Path(p).read_text())


def skey(s):
    return tuple(s) if isinstance(s, list) else s


# ---------------------------------------------------------------------------------------------- rows ---
class Rows:
    """Every W154 temporal item of the evaluation populations + the swap items, one row each."""

    def __init__(self):
        R = []
        for pop in EVAL_POPS:
            for an in J(W154 / "items" / f"{pop}.answers.json"):
                if an["family"] in FAMS:
                    R.append(dict(an, pop=pop, qid=f"{pop}:{an['id']}", seq=an["sequence"]))
        for an, it in zip(J(W155 / "data" / "swap.answers.json"), J(W155 / "data" / "swap.items.json")):
            R.append(dict(an, kind="swap", qid=f"SWAP:{an['id']}", seq=an["sequence"], root=it["root"],
                          matched_qid=f"{an['pop']}:{an['matched_id']}"))
        roots = {}
        for pop in EVAL_POPS:
            for it in J(W154 / "items" / f"{pop}.items.json"):
                roots[it["pair"]] = it["root"]
        self.r = R
        self.n = len(R)
        g = lambda k, d=None: np.array([x.get(k, d) for x in R], dtype=object)  # noqa: E731
        self.family, self.kind, self.pop = g("family").astype(str), g("kind").astype(str), g("pop").astype(str)
        self.seq = g("seq").astype(str)
        self.label = np.array([-9 if x.get("label") is None else x["label"] for x in R])
        self.fwd_label = np.array([x.get("fwd_label", -9) for x in R])
        self.subject = [skey(x["subject"]) for x in R]
        self.frames = [x["frames"] for x in R]
        self.pair = [x["pair"] for x in R]
        self.root = [roots.get(x["pair"], x.get("root")) for x in R]
        self.qid = [x["qid"] for x in R]
        self.qindex = {q: i for i, q in enumerate(self.qid)}
        self.group = np.array([f"{x['pop']}:{x.get('group')}" for x in R])
        self.seq_names = sorted(set(self.seq.tolist()))
        self.si = np.array([self.seq_names.index(s) for s in self.seq])
        self.none = np.array([QA.NONE_CLASS[f] for f in self.family])
        self.order = [x.get("order") for x in R]
        self.true_v = None

    def idx(self, fams=None, kinds=None, pops=None):
        m = np.ones(self.n, bool)
        if fams is not None:
            m &= np.isin(self.family, list(fams))
        if kinds is not None:
            m &= np.isin(self.kind, list(kinds))
        if pops is not None:
            m &= np.isin(self.pop, list(pops))
        return np.where(m)[0]

    def pairs(self, fam, pops=EVAL_POPS):
        key = {}
        for i in self.idx([fam], ["fwd", "rev"], pops):
            key.setdefault(self.group[i], {})[self.kind[i]] = i
        return np.array([(d["fwd"], d["rev"]) for d in key.values() if "fwd" in d and "rev" in d], int).reshape(-1, 2)

    def swaps(self, fam):
        rows = self.idx([fam], ["swap"])
        return np.array([(self.qindex[self.r[i]["matched_qid"]], i) for i in rows], int).reshape(-1, 2)


def truth(Rw):
    """Reference change value for each row (same definition as T0 on reference readouts)."""
    srcs, out = {}, [None] * Rw.n
    for i in range(Rw.n):
        a, b = Rw.frames[i]
        if b is None:
            continue
        p = Rw.pair[i]
        if p not in srcs:
            S = W154D.Src({"root": Rw.root[i], "pair": p})
            srcs[p] = S
        S = srcs[p]
        Ra = DEC.reference_readout(S.P[a], S.uv[a])
        Rb = DEC.reference_readout(S.P[b], S.uv[b])
        out[i] = DEC.t0_value(Ra, Rb, Rw.family[i], Rw.subject[i])
    return out


# ----------------------------------------------------------------------------------------- predictions ---
class Spatial:
    def __init__(self, path):
        z = np.load(path)
        self.z = {k: z[k] for k in z.files}
        self.pos = {(str(p), int(t)): i for i, (p, t) in enumerate(zip(self.z["pair"], self.z["t"]))}

    def stack(self, keys):
        """keys: list of (pair, t or None) -> dict of stacked readouts."""
        out = {}
        for k in ("uv", "dist", "flex", "zcam", "body"):
            rows = []
            for p, t in keys:
                rows.append(self.z[f"blank_{k}"][0] if t is None else self.z[k][self.pos[(p, int(t))]])
            out[k] = np.stack(rows)
        return out


def choose_tau(sp, labels):
    """Per family: tau multiplier (x directional band) maximising VAL BA (declared grid)."""
    L = dict(np.load(labels))
    keys_a = [(str(L["pairs"][pi]), int(t)) for pi, t in zip(L["pair_idx"], L["t"])]
    keys_b = [(str(L["pairs"][pi]), int(u)) for pi, u in zip(L["pair_idx"], L["u"])]
    V = DEC.t0_all(sp.stack(keys_a), sp.stack(keys_b))
    out = {}
    for f in FAMS:
        y = L[f]
        m = y >= 0
        best = None
        for g in DEC.TAU_GRID:
            c, _ = DEC.t0_classes(f, V[f], g * DEC.DIRECTIONAL_BAND[f])
            b = DEC.ba(y[m], c[m])
            out.setdefault(f, {})[str(g)] = b
            if best is None or b > best[1]:
                best = (g, b)
        out[f]["selected"] = best[0]
    return out


def t0_preds(Rw, sp, taus):
    cls = np.full(Rw.n, -9)
    forced = np.full(Rw.n, -9)
    val = [None] * Rw.n
    for f in FAMS:
        rows = Rw.idx([f])
        rows = np.array([i for i in rows if Rw.frames[i][0] is not None])
        ka = [(Rw.pair[i], Rw.frames[i][0]) for i in rows]
        kb = [(Rw.pair[i], Rw.frames[i][1]) for i in rows]
        V = DEC.t0_all(sp.stack(ka), sp.stack(kb))[f]
        si = np.array([DEC.subject_index(f, Rw.subject[i]) for i in rows])
        v = V[np.arange(len(rows)), si]
        c, fo = DEC.t0_classes(f, v, taus[f]["selected"] * DEC.DIRECTIONAL_BAND[f])
        cls[rows], forced[rows] = c, fo
        for k, i in enumerate(rows):
            val[i] = v[k]
    return cls, forced, val


def score_preds(Rw, scores):
    """scores: qid -> class log-probabilities (decoders)."""
    cls = np.full(Rw.n, -9)
    forced = np.full(Rw.n, -9)
    for q, lp in scores.items():
        i = Rw.qindex.get(q)
        if i is None:
            continue
        cls[i] = int(np.argmax(lp))
        forced[i] = DEC.forced_from_scores(Rw.family[i], lp)
    return cls, forced


def native_preds(Rw, w154_dir, w155_native, tag):
    cls = np.full(Rw.n, -9)
    forced = np.full(Rw.n, -9)

    def put(i, lp):
        order = Rw.order[i]
        lp = np.asarray(lp)
        cls[i] = order[int(np.argmax(lp))]
        nc = QA.NONE_CLASS[Rw.family[i]]
        forced[i] = order[max((k for k in range(len(order)) if order[k] != nc), key=lambda k: lp[k])]
    for pop in EVAL_POPS:
        for s in J(Path(w154_dir) / f"{pop}.scores.json"):
            i = Rw.qindex.get(f"{pop}:{s['id']}")
            if i is not None:
                put(i, s["lp"])
    p = Path(w155_native) / f"swap__{tag}.scores.json"
    if p.exists():
        for s in J(p):
            put(Rw.qindex[f"SWAP:{s['id']}"], s["lp"])
    return cls, forced


def prior_preds(Rw):
    pr = J(W154 / "prior.json")
    cls = np.full(Rw.n, -9)
    forced = np.full(Rw.n, -9)
    for i in range(Rw.n):
        f = Rw.family[i]
        c = np.array(pr.get(f, {}).get(str(Rw.subject[i]), [1] * QA.n_classes(f)), float)
        cls[i] = int(np.argmax(c))
        c[QA.NONE_CLASS[f]] = -1
        forced[i] = int(np.argmax(c))
    return cls, forced


# ------------------------------------------------------------------------------------------- bootstrap ---
class Boot:
    def __init__(self, S, n=N_BOOT, seed=SEED):
        pick = np.random.default_rng(seed).integers(S, size=(n, S))
        self.W = np.stack([np.bincount(p, minlength=S) for p in pick]).astype(float)
        self.S = S

    def agg(self, X):
        """X (S, ...) per-sequence counts -> full (1, ...) and bootstrap (n, ...) totals."""
        X = np.asarray(X, float)
        return X.sum(0)[None], np.tensordot(self.W, X, axes=(1, 0))


def ci(full, d):
    d = np.asarray(d, float)
    ok = np.isfinite(d)
    return {"value": None if not np.isfinite(full) else float(full), "lo": float(np.percentile(d[ok], 2.5)) if ok.any() else None,
            "hi": float(np.percentile(d[ok], 97.5)) if ok.any() else None}


def rate(T):
    with np.errstate(invalid="ignore", divide="ignore"):
        return T[..., 0] / T[..., 1]


def ba_from(T):
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(T[..., 1] > 0, T[..., 0] / np.maximum(T[..., 1], 1), np.nan)
    return np.nanmean(r, -1)


class Metrics:
    """Per-sequence count tensors for one model; every metric = function of sequence weights."""

    def __init__(self, Rw, cls, forced, pops=EVAL_POPS, kinds=("fwd", "rev")):
        self.Rw, self.c, self.f = Rw, cls, forced
        S = len(Rw.seq_names)
        self.X = {}
        for fam in FAMS:
            rows = Rw.idx([fam], kinds, pops)
            rows = rows[(cls[rows] >= 0) & (Rw.label[rows] >= 0)]
            nc = QA.n_classes(fam)
            T = np.zeros((S, nc, 2))
            np.add.at(T, (Rw.si[rows], Rw.label[rows], 0), (cls[rows] == Rw.label[rows]))
            np.add.at(T, (Rw.si[rows], Rw.label[rows], 1), 1)
            self.X[(fam, "ba")] = T
            d = rows[Rw.label[rows] != QA.NONE_CLASS[fam]]
            self.X[(fam, "fdir")] = self._cnt(Rw.si[d], forced[d] == Rw.label[d])
            self.X[(fam, "dironly")] = self._cnt(Rw.si[d], cls[d] == Rw.label[d])
            prs = Rw.pairs(fam, pops)
            prs = prs[(cls[prs[:, 0]] >= 0) & (cls[prs[:, 1]] >= 0)] if len(prs) else prs
            both = (cls[prs[:, 0]] == Rw.label[prs[:, 0]]) & (cls[prs[:, 1]] == Rw.label[prs[:, 1]])
            self.X[(fam, "paired")] = self._cnt(Rw.si[prs[:, 0]], both)
            dp = prs[Rw.label[prs[:, 0]] != QA.NONE_CLASS[fam]]
            fb = (forced[dp[:, 0]] == Rw.label[dp[:, 0]]) & (forced[dp[:, 1]] == Rw.label[dp[:, 1]])
            self.X[(fam, "fpair")] = self._cnt(Rw.si[dp[:, 0]], fb)
            self.X[(fam, "same_fr")] = self._cnt(Rw.si[prs[:, 0]], cls[prs[:, 0]] == cls[prs[:, 1]])
            nn = QA.NONE_CLASS[fam]
            self.X[(fam, "none_prec")] = self._cnt(Rw.si[rows[cls[rows] == nn]], Rw.label[rows[cls[rows] == nn]] == nn)
            self.X[(fam, "none_rec")] = self._cnt(Rw.si[rows[Rw.label[rows] == nn]], cls[rows[Rw.label[rows] == nn]] == nn)
            sw = Rw.swaps(fam)
            sw = sw[(cls[sw[:, 0]] >= 0) & (cls[sw[:, 1]] >= 0) & np.isin(Rw.pop[sw[:, 0]], list(pops))] if len(sw) else sw
            ok = (cls[sw[:, 0]] == Rw.label[sw[:, 0]]) & (cls[sw[:, 1]] == Rw.label[sw[:, 1]])
            self.X[(fam, "swap")] = self._cnt(Rw.si[sw[:, 0]], ok)
            self.X[(fam, "swap_changed")] = self._cnt(Rw.si[sw[:, 0]], cls[sw[:, 0]] != cls[sw[:, 1]])
            for k in ("dup", "far", "blank"):
                rr = Rw.idx([fam], [k], pops)
                rr = rr[cls[rr] >= 0]
                if k == "dup":
                    self.X[(fam, "dup_none")] = self._cnt(Rw.si[rr], cls[rr] == QA.NONE_CLASS[fam])
                elif k == "far":
                    rr = rr[Rw.label[rr] >= 0]
                    T = np.zeros((S, nc, 2))
                    np.add.at(T, (Rw.si[rr], Rw.label[rr], 0), (cls[rr] == Rw.label[rr]))
                    np.add.at(T, (Rw.si[rr], Rw.label[rr], 1), 1)
                    self.X[(fam, "far_ba")] = T
                else:
                    self.X[(fam, "blank_none")] = self._cnt(Rw.si[rr], cls[rr] == QA.NONE_CLASS[fam])
                    self.X[(fam, "blank_agree")] = self._cnt(Rw.si[rr], cls[rr] == Rw.fwd_label[rr])

    def _cnt(self, si, ok):
        S = len(self.Rw.seq_names)
        T = np.zeros((S, 2))
        np.add.at(T, (si, 0), ok.astype(float))
        np.add.at(T, (si, 1), 1)
        return T

    def has(self, fam, key):
        return (fam, key) in self.X and self.X[(fam, key)][..., 1].sum() > 0

    def value(self, B, fam, key):
        full, bs = B.agg(self.X[(fam, key)])
        f = ba_from if key in ("ba", "far_ba") else rate
        v = f(full)[0], f(bs)
        if key == "fdir":
            v = v[0] - DEC.CHANCE_FORCED[fam], v[1] - DEC.CHANCE_FORCED[fam]
        return v

    def macro(self, B, key, fams=PRIM):
        vals = [self.value(B, f, key) for f in fams if self.has(f, key)]
        if not vals:
            return np.nan, np.full(len(B.W), np.nan)
        return float(np.mean([v[0] for v in vals])), np.nanmean(np.stack([v[1] for v in vals]), 0)


def ci_of(v):
    return ci(v[0], v[1])


def diff(a, b):
    return ci(a[0] - b[0], a[1] - b[1])


# ------------------------------------------------------------------------------------------- static ---
def static_eval(paths):
    """Per-frame spatial readouts vs reference on EVAL_FRESH + EVAL_UNUSED frames."""
    plan = J(W153 / "samples.json")["pairs"]
    roots = {x["pair"]: x for x in plan if x["role"] == "EVAL_FRESH"}
    for x in J(W154 / "fresh" / "index.json")["pairs"]:
        roots[x["pair"]] = x
    out, store = {}, {}
    ref = {}
    for src, p in paths.items():
        sp = np.load(p)
        keep = np.array([str(q) in roots for q in sp["pair"]])
        pairs, ts = sp["pair"][keep], sp["t"][keep]
        if not ref:
            for q in sorted(set(pairs.tolist())):
                S = W154D.Src(roots[q])
                ref[q] = S
        P = np.stack([ref[str(q)].P[int(t)] for q, t in zip(pairs, ts)])
        uv = np.stack([ref[str(q)].uv[int(t)] for q, t in zip(pairs, ts)])
        seq = np.array([roots[str(q)]["sequence"] for q in pairs])
        st = REL.static(P)
        bt = REL.binary_targets(st)
        aux = DEC.aux_targets(P)
        r = {"frames": int(len(P))}
        per = {}
        for k in ("depth", "h", "v", "front"):
            y, m = bt[k]
            pr = sp[k][keep] > 0
            per[k] = (y, m, pr)
        per_seq_names = sorted(set(seq.tolist()))
        si = np.array([per_seq_names.index(s) for s in seq])
        S = len(per_seq_names)
        X = {}
        for k, (y, m, pr) in per.items():
            T = np.zeros((S, 2, 2))
            fi = np.broadcast_to(si[:, None], y.shape)
            for c in (0, 1):
                mm = m & (y == c)
                np.add.at(T, (fi[mm], c, 0), (pr[mm] == c))
                np.add.at(T, (fi[mm], c, 1), 1)
            X[k] = T
        uvm = (np.abs(uv) < 1.5).all(-1)
        errs = {"uv_px": np.where(uvm, np.linalg.norm(sp["uv"][keep] - uv, axis=-1) * QA.PX, np.nan),
                "dist": np.abs(sp["dist"][keep] - st["dist"]), "flex_deg": np.abs(sp["flex"][keep] - st["flex"]),
                "zcam_m": np.abs(sp["zcam"][keep] - aux["zcam"]), "body_m": np.linalg.norm(sp["body"][keep] - aux["body"], axis=-1),
                "bone_dir_deg": np.rad2deg(np.arccos(np.clip((sp["bone_dir"][keep] * st["bone_dir"]).sum(-1), -1, 1)))}
        for k, e in errs.items():
            T = np.zeros((S, 2))
            em = np.nanmean(e.reshape(len(e), -1), 1)
            np.add.at(T, (si, 0), np.nan_to_num(em))
            np.add.at(T, (si, 1), np.isfinite(em))
            X["err_" + k] = T
        d = np.linalg.norm(sp["uv"][keep][:, :, None] - uv[:, None], axis=-1)
        ident = (d.argmin(-1) == np.arange(24)) | ~uvm
        T = np.zeros((S, 2))
        np.add.at(T, (si, 0), ident.mean(1))
        np.add.at(T, (si, 1), 1)
        X["joint_identity"] = T
        # per region pair (cross-limb coverage) for depth
        y, m, pr = per["depth"]
        cat = np.array(["-".join(sorted((REL.JOINT_REGION[i].split()[-1], REL.JOINT_REGION[j].split()[-1]))) for i, j in REL.PAIRS])
        rp = {}
        for c in sorted(set(cat)):
            cc = cat == c
            T = np.array([[((pr[:, cc] == cl) & m[:, cc] & (y[:, cc] == cl)).sum(), (m[:, cc] & (y[:, cc] == cl)).sum()] for cl in (0, 1)], float)
            rp[c] = float(ba_from(T[None])[0])
        r["depth_by_region_pair"] = rp
        store[src] = (X, si, S, per_seq_names)
        out[src] = r
    names = store[list(paths)[0]][3]
    B = Boot(len(names))
    vals = {}
    for src, (X, si, S, nm) in store.items():
        assert nm == names
        v = {}
        bins = [B.agg(X[k]) for k in ("depth", "h", "v", "front")]
        v["S_BIN"] = (float(np.mean([ba_from(f)[0] for f, _ in bins])), np.mean(np.stack([ba_from(b) for _, b in bins]), 0))
        for k in ("depth", "h", "v", "front"):
            f, b = B.agg(X[k])
            v[k + "_ba"] = (ba_from(f)[0], ba_from(b))
        for k in X:
            if k.startswith("err_") or k == "joint_identity":
                f, b = B.agg(X[k])
                v[k] = (rate(f)[0], rate(b))
        vals[src] = v
        out[src].update({k: ci_of(x) for k, x in v.items()})
    comp = {}
    for a_, b_ in (("C24", "B24"), ("B24", "A"), ("C36", "B36"), ("B36", "B24"), ("C24", "A")):
        if a_ in vals and b_ in vals:
            comp[f"{a_}_minus_{b_}"] = {k: diff(vals[a_][k], vals[b_][k]) for k in vals[a_]}
            comp[f"{a_}_over_{b_}_error_ratio"] = {k: float(vals[a_][k][0] / vals[b_][k][0]) for k in vals[a_] if k.startswith("err_")}
    out["comparisons"] = comp
    out["sequences"] = names
    return out


# ------------------------------------------------------------------------------------------- analysis ---
def region_of(fam, subj):
    if fam == "C_flex":
        return subj.split()[-1]
    js = list(subj) if isinstance(subj, tuple) else [int(subj)]
    return "-".join(sorted(REGION.get(j, "other") for j in js))


def breakdowns(Rw, models, tv):
    """Per region and per motion-magnitude bin (forced directional on directional fwd/rev; none recall in bin 0)."""
    out = {}
    rows_all = Rw.idx(PRIM, ["fwd", "rev"], EVAL_POPS)
    for m, (c, fo) in models.items():
        r = {}
        for fam in PRIM:
            rows = rows_all[(Rw.family[rows_all] == fam) & (c[rows_all] >= 0)]
            reg = np.array([region_of(fam, Rw.subject[i]) for i in rows])
            r.setdefault("region", {})[fam] = {g: {"items": int((reg == g).sum()), "ba": DEC.ba(Rw.label[rows[reg == g]], c[rows[reg == g]])}
                                              for g in sorted(set(reg.tolist()))}
            mag = np.array([DEC.magnitude(fam, tv[i]) / DEC.DIRECTIONAL_BAND[fam] for i in rows])
            bins = np.digitize(mag, [1, 2, 4])
            d = Rw.label[rows] != QA.NONE_CLASS[fam]
            r.setdefault("magnitude", {})[fam] = {
                ["<1 band", "1-2", "2-4", ">4"][b]: {"directional_items": int((d & (bins == b)).sum()),
                                                      "forced_acc": float((fo[rows] == Rw.label[rows])[d & (bins == b)].mean()) if (d & (bins == b)).any() else None,
                                                      "none_rate": float((c[rows] == QA.NONE_CLASS[fam])[bins == b].mean()) if (bins == b).any() else None}
                for b in range(4)}
        out[m] = r
    return out


def continuous(Rw, val, tv):
    out = {}
    for fam in PRIM:
        rows = [i for i in Rw.idx([fam], ["fwd", "rev"], EVAL_POPS) if val[i] is not None and tv[i] is not None]
        e = [np.linalg.norm(np.asarray(val[i]) - np.asarray(tv[i])) for i in rows]
        t = [np.linalg.norm(np.asarray(tv[i])) for i in rows]
        out[fam] = {"mae": float(np.mean(e)), "mean_abs_true_change": float(np.mean(t)), "items": len(rows),
                    "corr_sign": float(np.mean([np.sign(np.ravel(val[i])[0]) == np.sign(np.ravel(tv[i])[0]) for i in rows])) if fam != "C_motion" else None}
    return out


def verdicts(R):
    g = R["pooled"]

    def v(m, k):
        return g["models"][m][k]

    def d(a, b, k):
        return g["diffs"].get(f"{a}-{b}", {}).get(k)

    out = {}
    # Q1
    imp_t = any(d(f"{t}_C24", f"{t}_B24", "FDIR")["value"] >= 0.03 and d(f"{t}_C24", f"{t}_B24", "FDIR")["lo"] > 0 for t in ("T0", "T1"))
    imp_ba = any(d(f"{t}_C24", f"{t}_B24", "BA_macro")["value"] >= 0.03 and d(f"{t}_C24", f"{t}_B24", "BA_macro")["lo"] > 0 for t in ("T0", "T1"))
    sb = R["static"]["comparisons"]["C24_minus_B24"]["S_BIN"]
    imp_s = sb["value"] >= 0.02 and sb["lo"] > 0
    red = sb["hi"] < -0.02 or any(d(f"{t}_C24", f"{t}_B24", "FDIR")["hi"] < -0.03 for t in ("T0", "T1"))
    if imp_t and not red:
        q1 = "SUCCESS"
    elif (imp_t or imp_ba or imp_s) and red:
        q1 = "INCONCLUSIVE"
    elif imp_ba or imp_s:
        q1 = "PARTIAL"
    else:
        q1 = "FAILURE"
    out["Q1_finetune_latent"] = {"verdict": q1, "temporal_fdir_improved": imp_t, "ba_improved": imp_ba, "static_improved": imp_s, "reduction": red}
    # Q2
    st = {}
    for t in ("T0", "T1"):
        x = d(f"{t}_B24", f"{t}_A", "FDIR")
        st[t] = "needed" if x["value"] >= 0.03 and x["lo"] > 0 else "not needed" if x["value"] <= 0.01 else "unclear"
    vals = set(st.values())
    q2 = "NEEDED (SUCCESS)" if vals == {"needed"} else "NOT NEEDED (FAILURE)" if vals == {"not needed"} else "PARTIAL" if vals == {"needed", "not needed"} else "INCONCLUSIVE"
    out["Q2_vision_vs_vlm"] = {"verdict": q2, "per_decoder": st}
    # Q3
    f0 = v("T0_B24", "FDIR")
    ok_ba = v("T0_B24", "BA_macro")["value"] >= v("ND", "BA_macro")["value"] - 0.02
    q3 = "SUCCESS" if f0["value"] >= 0.10 and f0["lo"] > 0 and ok_ba else "PARTIAL" if f0["lo"] > 0 else "FAILURE"
    out["Q3_static_difference"] = {"verdict": q3, "FDIR": f0, "BA_not_below_native": ok_ba}
    # Q4
    x, y, sw = d("T1_B24", "T0_B24", "FDIR"), d("T1_B24", "T0_B24", "BA_macro"), d("T1_B24", "T0_B24", "SWAP")
    gr = g["ground"]["B24"]
    if x["value"] >= 0.03 and x["lo"] > 0 and y["value"] >= 0 and gr["value"] >= 0.10 and gr["lo"] > 0:
        q4 = "SUCCESS"
    elif ((y["value"] >= 0.03 and y["lo"] > 0) or (sw["value"] >= 0.05 and sw["lo"] > 0)) and x["value"] > -0.02:
        q4 = "PARTIAL"
    elif x["value"] <= 0 and y["value"] < 0.03:
        q4 = "FAILURE"
    else:
        q4 = "INCONCLUSIVE"
    out["Q4_T1_over_T0"] = {"verdict": q4, "FDIR_diff": x, "BA_diff": y, "SWAP_diff": sw, "GROUND_T1_B24": gr}
    # Q5
    best = None
    for m in ("T0_B24", "T1_B24"):
        a1, a2 = d(m, "ND", "FDIR"), d(m, "ND", "FPAIR")
        ok1 = a1["value"] >= 0.10 and a1["lo"] > 0
        ok2 = a2["value"] >= 0.10 and a2["lo"] > 0
        okb = v(m, "BA_macro")["value"] >= v("ND", "BA_macro")["value"] - 0.02
        lvl = 2 if ok1 and ok2 and okb else 1 if ok1 or ok2 else 0
        if best is None or lvl > best[1]:
            best = (m, lvl, {"FDIR_diff": a1, "FPAIR_diff": a2, "BA_ok": okb})
    out["Q5_latent_vs_native"] = {"verdict": ["FAILURE", "PARTIAL", "SUCCESS"][best[1]], "decoder": best[0], **best[2]}
    # Q6
    sw = d("T1_B24", "ND", "SWAP")
    dup = v("T1_B24", "dup_none")["value"]
    okg = gr["value"] >= 0.10 and gr["lo"] > 0
    oks = sw["value"] >= 0.10 and sw["lo"] > 0
    q6 = "SUCCESS" if okg and oks and dup >= 0.80 else "PARTIAL" if okg or oks else "FAILURE"
    out["Q6_source_grounding"] = {"verdict": q6, "GROUND": gr, "SWAP_minus_ND": sw, "dup_none": dup}
    return out


def cmd_analyze(a):
    Rw = Rows()
    tv = truth(Rw)
    tr = Path(a.train)
    models, vals, taus = {}, {}, {}
    for src in ("A", "B24", "C24", "B36", "C36"):
        p = tr / f"spatial__{src}.npz"
        if not p.exists():
            continue
        sp = Spatial(p)
        taus[src] = choose_tau(sp, W155 / "data" / "labels_VAL_SELECT.npz")
        c, fo, val = t0_preds(Rw, sp, taus[src])
        models[f"T0_{src}"] = (c, fo)
        vals[src] = val
    for name in ("T1_A", "T1_B24", "T1_C24", "T1single_A", "T1single_B24", "T1single_C24", "J_B24"):
        p = tr / f"pred__{name}.json"
        if p.exists():
            models[name] = score_preds(Rw, J(p))
    models["NB"] = native_preds(Rw, W154 / "eval_frozen", a.native, "frozen")
    models["ND"] = native_preds(Rw, W154 / "eval_ft", a.native, "ft")
    models["PRIOR"] = prior_preds(Rw)
    B = Boot(len(Rw.seq_names))
    M = {m: Metrics(Rw, c, fo) for m, (c, fo) in models.items() if m != "J_B24"}
    keys = ("BA_macro", "FDIR", "FPAIR", "paired", "dironly", "SWAP", "dup_none", "far_ba", "swap_changed", "blank_none", "blank_agree", "none_prec", "none_rec", "same_fr")
    kmap = {"BA_macro": "ba", "FDIR": "fdir", "FPAIR": "fpair", "SWAP": "swap"}
    raw = {m: {k: mm.macro(B, kmap.get(k, k)) for k in keys} for m, mm in M.items()}
    pooled = {"sequences": Rw.seq_names, "models": {}, "per_family": {}, "diffs": {}}
    for m in M:
        pooled["models"][m] = {k: ci_of(raw[m][k]) for k in keys}
        pooled["per_family"][m] = {f: {k: ci_of(M[m].value(B, f, kmap.get(k, k))) for k in keys if k not in ("BA_macro",) and M[m].has(f, kmap.get(k, k))}
                                   | {"BA": ci_of(M[m].value(B, f, "ba"))} for f in FAMS if M[m].has(f, "ba")}
        pooled["per_family"][m]["2D_macro"] = {k: ci_of(M[m].macro(B, kmap.get(k, k), ("B_mot2", "B_dist2"))) for k in ("BA_macro", "FDIR", "FPAIR", "paired", "SWAP") if k != "SWAP"}
    comps = [(f"{t}_C24", f"{t}_B24") for t in ("T0", "T1", "T1single")] + [(f"{t}_B24", f"{t}_A") for t in ("T0", "T1", "T1single")] + \
            [("T0_C36", "T0_B36"), ("T0_B36", "T0_B24"), ("T1_B24", "T0_B24"), ("T1_A", "T0_A"), ("T1_C24", "T0_C24")] + \
            [(m, n) for m in ("T0_A", "T0_B24", "T0_C24", "T1_A", "T1_B24", "T1_C24") for n in ("ND", "NB", "PRIOR")] + [("ND", "NB")]
    for x, y in comps:
        if x in raw and y in raw:
            pooled["diffs"][f"{x}-{y}"] = {k: diff(raw[x][k], raw[y][k]) for k in keys}
    pooled["ground"] = {s: diff(raw[f"T1_{s}"]["FDIR"], raw[f"T1single_{s}"]["FDIR"]) for s in ("A", "B24", "C24") if f"T1_{s}" in raw}
    pooled["ground_ba"] = {s: diff(raw[f"T1_{s}"]["BA_macro"], raw[f"T1single_{s}"]["BA_macro"]) for s in ("A", "B24", "C24") if f"T1_{s}" in raw}
    # swap by contrast type
    sw = {}
    for m, (c, fo) in models.items():
        if m == "J_B24":
            continue
        r = {}
        for fam in PRIM:
            prs = Rw.swaps(fam)
            for kind in ("opposite", "moving_vs_still", "other_direction"):
                k = prs[[Rw.r[i]["contrast"] == kind for i in prs[:, 1]]] if len(prs) else prs
                k = k[(c[k[:, 0]] >= 0) & (c[k[:, 1]] >= 0)] if len(k) else k
                if len(k):
                    r.setdefault(fam, {})[kind] = {"groups": int(len(k)), "both_correct": float(((c[k[:, 0]] == Rw.label[k[:, 0]]) & (c[k[:, 1]] == Rw.label[k[:, 1]])).mean()),
                                                   "changed": float((c[k[:, 0]] != c[k[:, 1]]).mean()),
                                                   "forced_both_correct": float(((fo[k[:, 0]] == Rw.label[k[:, 0]]) & (fo[k[:, 1]] == Rw.label[k[:, 1]]))[
                                                       (Rw.label[k[:, 0]] != QA.NONE_CLASS[fam]) & (Rw.label[k[:, 1]] != QA.NONE_CLASS[fam])].mean())
                                                   if ((Rw.label[k[:, 0]] != QA.NONE_CLASS[fam]) & (Rw.label[k[:, 1]] != QA.NONE_CLASS[fam])).any() else None}
        sw[m] = r
    pooled["swap_by_contrast"] = sw
    R = {"taus": taus, "pooled": pooled}
    # per population
    R["per_population"] = {}
    for pop in EVAL_POPS:
        Bp = Boot(len(Rw.seq_names))
        mp = {m: Metrics(Rw, c, fo, pops=(pop,)) for m, (c, fo) in models.items() if m != "J_B24"}
        R["per_population"][pop] = {m: {k: (lambda v: None if not np.isfinite(v) else float(v))(mm.macro(Bp, kmap.get(k, k))[0]) for k in ("BA_macro", "FDIR", "FPAIR", "paired", "dup_none")} for m, mm in mp.items()}
    # joint-input diagnostic on its subset (EVAL_FRESH t+8 fwd / rev / dup)
    if "J_B24" in models:
        cj, fj = models["J_B24"]
        sub = {}
        mask = cj >= 0
        for m in ("J_B24", "T1_B24", "T0_B24", "ND", "NB"):
            c, fo = models[m]
            c2, f2 = np.where(mask, c, -9), np.where(mask, fo, -9)
            mm = Metrics(Rw, c2, f2, pops=("EVAL_FRESH",))
            sub[m] = {k: (lambda v: None if not np.isfinite(v) else float(v))(mm.macro(B, kmap.get(k, k))[0]) for k in ("BA_macro", "FDIR", "FPAIR", "paired", "dup_none")}
        R["joint_input_diagnostic_EVAL_FRESH"] = sub
    R["breakdowns"] = breakdowns(Rw, {m: models[m] for m in ("T0_A", "T0_B24", "T0_C24", "T1_A", "T1_B24", "T1_C24", "ND", "NB") if m in models}, tv)
    R["continuous_T0"] = {s: continuous(Rw, v, tv) for s, v in vals.items()}
    R["static"] = static_eval({s: tr / f"spatial__{s}.npz" for s in ("A", "B24", "C24", "B36", "C36") if (tr / f"spatial__{s}.npz").exists()})
    R["static_items"] = static_items(tr, a.native)
    R["flexc"] = flexc(a.native)
    R["verdicts"] = verdicts(R)
    Path(a.out).write_text(json.dumps(R, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    print(json.dumps(R["verdicts"], indent=1))


def static_items(tr, native):
    """W154 static anchor items (A_lr / A_depth / A_flex, EVAL_FRESH) answered from the per-frame readouts vs native."""
    ans = [x for x in J(W154 / "items" / "EVAL_FRESH.answers.json") if x["family"] in QA.STATIC]
    out = {}
    for src in ("A", "B24", "C24"):
        p = tr / f"spatial__{src}.npz"
        if not p.exists():
            continue
        sp = Spatial(p)
        pred = []
        for an in ans:
            R = sp.stack([(an["pair"], an["frames"][0])])
            s = skey(an["subject"])
            if an["family"] == "A_lr":
                pred.append(0 if R["uv"][0, s[0], 0] < R["uv"][0, s[1], 0] else 1)
            elif an["family"] == "A_depth":
                pred.append(0 if R["zcam"][0, s[0]] < R["zcam"][0, s[1]] else 1)
            else:
                pred.append(0 if R["flex"][0, REL.FLEX_NAMES.index(s)] < 150 else 1)
        out[f"readout_{src}"] = np.array(pred)
    for tag, d in (("NB", W154 / "eval_frozen"), ("ND", W154 / "eval_ft")):
        sc = {s["id"]: s for s in J(d / "EVAL_FRESH.scores.json")}
        out[tag] = np.array([an["order"][int(np.argmax(sc[an["id"]]["lp"]))] for an in ans])
    y = np.array([an["label"] for an in ans])
    fam = np.array([an["family"] for an in ans])
    return {m: {f: DEC.ba(y[fam == f], p[fam == f]) for f in QA.STATIC} for m, p in out.items()}


def flexc(native):
    p = Path(native) / "flexc__frozen.scores.json"
    if not p.exists():
        return None
    ans = J(W155 / "data" / "flexc.answers.json")
    out = {}
    for tag, w154 in (("frozen", W154 / "eval_frozen"), ("ft", W154 / "eval_ft")):
        sc = {s["id"]: s for s in J(Path(native) / f"flexc__{tag}.scores.json")}
        orig = {}
        for pop in EVAL_POPS:
            for s in J(w154 / f"{pop}.scores.json"):
                orig[(pop, s["id"])] = s
        y = np.array([a_["label"] for a_ in ans])
        pc = np.array([a_["order"][int(np.argmax(sc[a_["id"]]["lp"]))] for a_ in ans])
        po = np.array([a_["order"][int(np.argmax(orig[(a_["pop"], a_["matched_id"])]["lp"]))] for a_ in ans])
        d = y != 2
        out[tag] = {"items": len(ans), "clarified_ba": DEC.ba(y, pc), "original_ba": DEC.ba(y, po),
                    "clarified_directional_acc": float((pc == y)[d].mean()), "original_directional_acc": float((po == y)[d].mean()),
                    "clarified_none_rate": float((pc == 2).mean()), "original_none_rate": float((po == 2).mean()),
                    "agreement_clarified_vs_original": float((pc == po).mean())}
    return out


def cmd_stage0(a):
    """Reproduce the W153 static-difference forced paired correctness (EVAL_FRESH, directional C_dist / C_flex)."""
    st = dict(np.load(W153 / "readout" / "pred__C_static__EVAL_FRESH__static.npz"))
    pos = {(str(p), int(t)): i for i, (p, t) in enumerate(zip(st["pair"], st["t"]))}
    Rw = Rows()
    out = {}
    for fam in ("C_dist", "C_flex"):
        prs = Rw.pairs(fam, ("EVAL_FRESH",))
        prs = prs[Rw.label[prs[:, 0]] != QA.NONE_CLASS[fam]]
        ok, n = 0, 0
        for f_row, r_row in prs:
            a_, b_ = Rw.frames[f_row]
            if (Rw.pair[f_row], a_) not in pos or (Rw.pair[f_row], b_) not in pos:
                continue
            s = Rw.subject[f_row]
            if fam == "C_dist":
                k = REL.PAIRS.index(tuple(sorted(s)))
                v = st["dist"][pos[(Rw.pair[f_row], b_)], k] - st["dist"][pos[(Rw.pair[f_row], a_)], k]
            else:
                k = REL.FLEX_NAMES.index(s)
                v = (st["flex"][pos[(Rw.pair[f_row], b_)], k] - st["flex"][pos[(Rw.pair[f_row], a_)], k]) * QA.FLEX_MORE[s]
            fwd_ok = (0 if v > 0 else 1) == Rw.label[f_row]
            rev_ok = (0 if -v > 0 else 1) == Rw.label[r_row]
            ok += fwd_ok and rev_ok
            n += 1
        out[fam] = {"pairs": n, "forced_paired": ok / n}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stage0")
    p.add_argument("--out", required=True)
    p = sp.add_parser("analyze")
    p.add_argument("--train", required=True)
    p.add_argument("--native", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"stage0": cmd_stage0, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    main()
