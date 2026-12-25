"""Scores of MFB-162 for every reader: VLM answers, geometry estimates, W162 decoders (declaration "endpoints").

    python w162_score.py readers --split test            WHAM / W161 / HMR2.0a head motions -> results/mfb/<split>__<reader>.json
    python w162_score.py judges  --split test|train      candidate distances to WHAM and to DWPose -> results/mfb/<split>__judge_<name>.json
    python w162_score.py part1   --split test            -> results/score_part1_<split>.json
    python w162_score.py errors  --split test            -> results/score_errors_<split>.json
    python w162_score.py part2   --split test            -> results/score_part2_<split>.json

k = chance-corrected balanced accuracy.  CIs: 10,000 resamples of sequences, one resample matrix for all readers, so differences are paired.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_common as W  # noqa: E402

W2 = W.W2
MFB, VLM, RES = W2 / "results/mfb", W2 / "results/vlm", W2 / "results"
NB = 10000
MIN_ITEMS, MIN_SEQ = 30, 5


class Boot:
    """Shared resample counts over a fixed list of sequences."""

    def __init__(self, seqs, n=NB, seed=162):
        self.seqs = sorted(set(seqs))
        self.ix = {s: i for i, s in enumerate(self.seqs)}
        r = np.random.default_rng(seed).integers(0, len(self.seqs), (n, len(self.seqs)))
        self.W = np.zeros((n, len(self.seqs)), np.float32)
        np.add.at(self.W, (np.arange(n)[:, None], r), 1)

    def kappa(self, y, p, s, ncls):
        """-> point, (n,) bootstrap values.  y, p int arrays, s sequence names."""
        y, p, s = np.asarray(y), np.asarray(p), np.array([self.ix[q] for q in s], int)
        cor, tot = np.zeros((len(self.seqs), ncls), np.float32), np.zeros((len(self.seqs), ncls), np.float32)
        np.add.at(tot, (s, y), 1)
        np.add.at(cor, (s, y), (y == p).astype(np.float32))

        def f(w):
            t = w @ tot
            with np.errstate(invalid="ignore", divide="ignore"):
                r = np.where(t > 0, (w @ cor) / t, np.nan)
            n = (t > 0).sum(-1)
            ba = np.nansum(r, -1) / np.maximum(n, 1)
            return np.where(n > 1, (ba - 1 / np.maximum(n, 1)) / (1 - 1 / np.maximum(n, 2)), np.nan)
        return float(f(np.ones((1, len(self.seqs)), np.float32))[0]), f(self.W)

    def auc(self, pos, neg, sp, sn):
        """Weighted AUROC P(pos > neg)."""
        if not len(pos) or not len(neg):
            return np.nan, np.full(len(self.W), np.nan)
        M = (np.asarray(pos)[:, None] > np.asarray(neg)[None]) + 0.5 * (np.asarray(pos)[:, None] == np.asarray(neg)[None])
        S = len(self.seqs)
        A, N = np.zeros((S, S)), np.zeros((S, S))
        sp, sn = np.array([self.ix[q] for q in sp]), np.array([self.ix[q] for q in sn])
        np.add.at(A, (sp[:, None], sn[None]), M)
        np.add.at(N, (sp[:, None], sn[None]), 1)
        def f(w):                                                                # a resample without one of the groups has no value
            n = ((w @ N) * w).sum(-1)
            return np.where(n > 0, ((w @ A) * w).sum(-1) / np.maximum(n, 1e-9), np.nan)
        return float(f(np.ones((1, S)))[0]), f(self.W.astype(float))

    def mean(self, v, s):
        """Item mean."""
        s = np.array([self.ix[q] for q in s], int)
        a, n = np.zeros(len(self.seqs)), np.zeros(len(self.seqs))
        np.add.at(a, s, np.asarray(v, float))
        np.add.at(n, s, 1)
        d = self.W @ n
        return float(a.sum() / max(n.sum(), 1)), np.where(d > 0, (self.W @ a) / np.maximum(d, 1e-9), np.nan)


def ci(b):
    b = b[np.isfinite(b)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None]


def level(k, c, n, ns):
    if n < MIN_ITEMS or ns < MIN_SEQ:
        return "not evaluable"
    if k >= 0.6 and c[0] >= 0.45:
        return "present"
    return "partial" if c[0] is not None and c[0] > 0 else "not shown"


# ------------------------------------------------------------------------------------------------ readers --------
def motions(split):
    """{reader: fn(track) -> (T,24,3,3) at 30 fps or None}"""
    import w162_data as D

    def stored(p):
        def f(t):
            fn = Path(str(p).format(name=t.name))
            return D.rot6(np.load(fn)["R6"]) if fn.exists() else None
        return f

    def hmr2(t):
        from w162_eval import to30
        fn = D.FEAT / "hmr2" / t.split / f"{t.name}__native.npz"
        if not fn.exists():
            return None
        R, cov = to30(D.ray_corrected(np.load(fn)["R"].astype(float), t.cam), t.frames, len(t.wham30))
        return G.slerp_fill(R, cov)
    r = {"WHAM": lambda t: t.wham30, "HMR2head": hmr2}
    for arm in ("M0", "NOR", "FULL"):
        r[f"W161_{arm}"] = stored(W.W1 / "preds" / split / "main" / f"{arm}_s0" / "{name}.npz")
    return r


def cmd_readers(a):
    import w162_data as D
    import w162_eval as E
    clips = json.loads((W2 / "bench" / a.split / "clips.json").read_text())
    ds = D.Windows([(a.split, E.seqs_for(a.split))], train=False)
    E.attach30(ds)
    tr = {t.name: t for t in ds.tr}
    MFB.mkdir(parents=True, exist_ok=True)
    for name, f in motions(a.split).items():
        ans, R = {}, {}
        for c in clips:
            n = f"{c['seq']}__a{c['actor']}"
            if n not in tr:
                continue
            t = tr[n]
            if n not in R:
                R[n] = f(t)
            if R[n] is None:
                continue
            lo, hi = c["start"], c["start"] + W.CLIP
            z = np.load(D.STORE / t.split / f"{n}.npz")
            if name != "HMR2head" and z["wham_avail"][lo:hi].mean() < 0.5:
                continue
            ans[c["id"]] = E.clip_answers(R[n][lo:hi], t.Jin, E.clip_root(t, lo, hi), z["up"][lo:hi], c["hand"])
        if ans:
            (MFB / f"{a.split}__{name}.json").write_text(json.dumps({"answers": {"native": ans}, "judge": {}}))
        print(name, len(ans), flush=True)


# keypoint (K35) -> SMPL joint of its error entry (hand-tip points count for the hand joint)
KP2J = [15, 15, 15, 15, 15, 16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8, 10, 10, 7, 11, 11, 8, 15, 15, 15, 15, 15, 15, 22, 22, 22, 23, 23, 23]


def dist_vector(Rc, Rr, J):
    """Per joint distance (T,24) cm of two motions: pelvis-relative camera frame, hands in the chest frame."""
    def pts(R):
        P, L = G.fk_local(R, J)
        return np.einsum("tab,tjb->tja", R[:, 0], P), np.einsum("tba,tjb->tja", L[:, 9], P[:, [22, 23]] - P[:, 9][:, None])
    (X, H), (Y, K) = pts(Rc), pts(Rr)
    d = np.linalg.norm(X - Y, axis=-1)
    d[:, 22:] = np.linalg.norm(H - K, axis=-1)
    return d * 100


def cmd_judges(a):
    """Reference judges without any learnt critic: distance to the WHAM estimate, distance of the projection to DWPose."""
    import w162_data as D
    import w162_eval as E
    clips = {c["id"]: c for c in json.loads((W2 / "bench" / a.split / "clips.json").read_text())}
    ds = D.Windows([(a.split, E.seqs_for(a.split))], train=False)
    E.attach30(ds)
    tr = {t.name: t for t in ds.tr}
    out = {"wham": {}, "dwpose": {}}
    body, kv = C.Body("neutral"), np.load(C.W / "store/synth_stats.npz")["kp_vertex"]
    for f in sorted((W2 / "bench" / a.split / "cands").glob("*.npz")):
        c = clips[f.stem]
        t = tr.get(f"{c['seq']}__a{c['actor']}")
        if t is None:
            continue
        lo = c["start"]
        i = np.flatnonzero((t.frames >= lo) & (t.frames < lo + W.CLIP))
        fr = t.frames[i] - lo
        half = fr >= W.CLIP // 2
        if len(i) < 30:
            continue
        z = np.load(D.STORE / t.split / f"{t.name}.npz")
        q = np.load(f)
        for nm in q.files:
            if nm in ("root", "Jrest", "K"):
                continue
            Rc = D.rot6(q[nm])
            if z["wham_avail"][lo:lo + W.CLIP].mean() >= 0.5:
                d = dist_vector(Rc, t.wham30[lo:lo + W.CLIP], t.Jin)
                h = np.arange(W.CLIP) >= W.CLIP // 2
                out["wham"].setdefault(f.stem, {})[nm] = {"h1": d[~h].mean(0).round(3).tolist(), "h2": d[h].mean(0).round(3).tolist()}
            V = body.forward(Rc[fr], z["betas_in"], np.zeros((len(fr), 3)), verts=kv)["verts"]
            J = body.rest(z["betas_in"])[1]
            uv = align_projection(V - J[0], t.box[i], t.K)
            obs = (t.kp[i][..., :2] / 2 + [0.375, 0.5]) * D.CROP_H
            obs = (obs - t.M[i][:, None, :, 2]) / t.M[i][:, 0, 0][:, None, None]
            w = t.kp[i][..., 2] * (t.kp[i][..., 6] > 0) * (t.kp[i][..., 2] >= 0.3)
            uv = refit(uv, obs, w)
            e = np.linalg.norm(uv - obs, axis=-1) / (t.box[i][:, 3] - t.box[i][:, 1])[:, None] * 170              # about cm of a 1.7 m person
            v = {}
            for hn, hm in (("h1", ~half), ("h2", half)):
                x = np.zeros(24)
                for j in range(24):
                    m = [k for k in range(C.K) if KP2J[k] == j]
                    ww = w[hm][:, m] if m else np.zeros((1, 1))
                    x[j] = (e[hm][:, m] * ww).sum() / ww.sum() if ww.sum() > 0 else np.nan
                x[~np.isfinite(x)] = np.nanmean(x)
                v[hn] = np.round(x, 3).tolist()
            out["dwpose"].setdefault(f.stem, {})[nm] = v
    for n, d in out.items():
        (MFB / f"{a.split}__judge_{n}.json").write_text(json.dumps({"answers": {}, "judge": {"correct": d}}))
        print(n, len(d), flush=True)


def align_projection(X, box, K):
    """Pixels of pelvis-centred camera-frame points placed on the ray of the box centre at a depth given by the box size."""
    f, pp = np.array([K[0, 0], K[1, 1]]), K[:2, 2]
    c, s = (box[:, :2] + box[:, 2:]) / 2, (box[:, 3] - box[:, 1]) / 1.2
    Z = f[0] * np.maximum(np.ptp(X[..., :2], axis=1).max(1), 0.3) / s
    P = X + np.concatenate([(c - pp) / f * Z[:, None], Z[:, None]], 1)[:, None]
    return P[..., :2] / np.maximum(P[..., 2:], 0.2) * f + pp


def refit(uv, obs, w):
    """Weighted similarity without rotation (scale and shift) per frame: candidates are compared by pose, not by placement."""
    sw = np.maximum(w.sum(1), 1e-6)[:, None]
    a, b = (uv * w[..., None]).sum(1) / sw, (obs * w[..., None]).sum(1) / sw
    x, y = uv - a[:, None], obs - b[:, None]
    s = ((x * y).sum(-1) * w).sum(1) / np.maximum(((x ** 2).sum(-1) * w).sum(1), 1e-6)
    return x * np.clip(s, 0.3, 3)[:, None, None] + b[:, None]


# ------------------------------------------------------------------------------------------------ part 1 ---------
def load_answers(split):
    """{reader: {item id: class}} for all VLM conditions and geometry readers."""
    items = json.loads((W2 / "bench" / split / "items.json").read_text())
    fx = W2 / "bench" / split / "items_x.json"
    items += json.loads(fx.read_text()) if fx.exists() else []
    out = {}
    for f in sorted(VLM.glob(f"*/{split}_part1*.jsonl")) + sorted(VLM.glob(f"*/{split}_textqa*.jsonl")):
        tag = f.stem.replace(f"{split}_part1", "").replace(f"{split}_textqa", "")
        for r in map(json.loads, f.read_text().splitlines()):
            out.setdefault(f"{f.parent.name}{tag}|{r['cond']}", {})[r["id"]] = r["lp"]
    vlm = {k: {i: int(np.argmax(v)) for i, v in d.items()} for k, d in out.items()}
    it = {i["id"]: i for i in items}
    for k in [k for k in vlm if k.endswith("|agg_first")]:                      # fixed rule on the answers for the first and last frame
        b = k.rsplit("|", 1)[0]
        lst = vlm.get(f"{b}|agg_last", {})
        res = {}
        for i, x in vlm[k].items():
            if i not in lst:
                continue
            y = lst[i]
            if it[i]["q"] == "D1_turn":
                ang = {0: 0, 1: 180, 2: -90, 3: 90}
                d = (ang[y] - ang[x] + 180) % 360 - 180
                res[i] = 2 if d == 0 else (0 if d > 0 else 1)                   # a 180 degree change has no sign: counted as own right (fixed)
            else:
                res[i] = 2 if x == y else (0 if y < x else 1)
        vlm[f"{b}|frames_rule"] = res
    vlm = {k: v for k, v in vlm.items() if "|agg_" not in k}
    for f in sorted(MFB.glob(f"{split}__*.json")):
        if "__judge_" in f.name:
            continue
        for cond, d in json.loads(f.read_text())["answers"].items():
            vlm[f"{f.stem.split('__', 1)[1]}|{cond}"] = {i["id"]: d[i["clip"]][i["q"]] for i in items if i["q"] in W.GEOMETRY_Q and i["clip"] in d}
    return items, vlm


def strata_of(split):
    """Fixed before any answer was scored.  obscured: >= 10 % of the wrist and hand points have a DWPose score below 0.4 (hidden, cut off or blurred);
    clear: < 2 % and nobody near; near_other: another person near the subject in >= 5 % of the frames."""
    c = {x["id"]: x for x in json.loads((W2 / "bench" / split / "clips.json").read_text())}
    out = {"ALL": lambda i: True}
    if split == "test":
        out["TEST_U"] = lambda i: i["stratum"] == "TEST_U"
    out["clear"] = lambda i: c[i["clip"]]["low_score_share"] < 0.02 and c[i["clip"]]["near_other_share"] == 0
    out["obscured"] = lambda i: c[i["clip"]]["low_score_share"] >= 0.10
    out["near_other"] = lambda i: c[i["clip"]]["near_other_share"] >= 0.05
    f = RES / "gt_video_check.json"
    if f.exists():                                                               # amendment A3: clips whose ground truth contradicts the picture left out
        g = json.loads(f.read_text())["clips"]
        out["gt_fits_video"] = lambda i: not g[i["clip"]]["mismatch"]
    return out


def cmd_part1(a):
    items, ans = load_answers(a.split)
    strata = strata_of(a.split)
    out = {"n_boot": NB, "readers": sorted(ans)}
    for st, keep in strata.items():
        it = [i for i in items if keep(i)]
        B = Boot([i["seq"] for i in it])
        qs = [q for q in W.QUESTIONS if any(i["q"] == q for i in it)]
        ncls = {q: 4 if q == "B1_activity" else len(W.QUESTIONS[q][1]) for q in qs}
        tab, bt = {}, {}
        for r, d in ans.items():
            for q in qs + (["A1_hard"] if "A1_identity" in qs else []):
                x = [i for i in it if (i["q"] == q or (q == "A1_hard" and i["q"] == "A1_identity" and i.get("order_swapped"))) and i["id"] in d]
                if not x:
                    continue
                y, p, s = [i["label"] for i in x], [d[i["id"]] for i in x], [i["seq"] for i in x]
                k, b = B.kappa(y, p, s, ncls.get(q, 2))
                c = ci(b)
                tab.setdefault(q, {})[r] = {"k": k, "ci": c, "acc": float(np.mean(np.array(y) == np.array(p))), "n": len(x), "n_seq": len(set(s)), "level": level(k, c, len(x), len(set(s)))}
                bt[(q, r)] = (k, b, len(x), len(set(s)))
        cats = {}
        for r in ans:                                                            # category score: mean k over the evaluable questions, joint resampling
            for cat in "ABCDE":
                qq = [q for q in qs if W.QUESTIONS[q][0] == cat and (q, r) in bt and bt[(q, r)][2] >= MIN_ITEMS and bt[(q, r)][3] >= MIN_SEQ]
                if qq:
                    b = np.nanmean([bt[(q, r)][1] for q in qq], 0)
                    k = float(np.mean([bt[(q, r)][0] for q in qq]))
                    cats.setdefault(cat, {})[r] = {"k": k, "ci": ci(b), "questions": qq, "level": level(k, ci(b), 10 ** 6, 99)}
                    bt[(cat, r)] = (k, b, 10 ** 6, 99)
        diff = {}

        def dif(x, y, qs_):
            for q in qs_:
                if (q, x) in bt and (q, y) in bt and bt[(q, x)][2] == bt[(q, y)][2]:
                    diff.setdefault(f"{x} - {y}", {})[q] = {"d": bt[(q, x)][0] - bt[(q, y)][0], "ci": ci(bt[(q, x)][1] - bt[(q, y)][1])}
        base = {r.rsplit("|", 1)[0] for r in ans if r.endswith("|correct")}
        for m in base:
            for c in ("none", "mismatched", "reversed", "last", "text", "frames_rule"):
                dif(f"{m}|correct", f"{m}|{c}", qs + list("ABCDE"))
        for m in {r.rsplit("|", 1)[0] for r in ans if r.endswith("|ev")}:
            for c in ("ev_mism", "ev_rev"):
                dif(f"{m}|ev", f"{m}|{c}", qs + list("CD"))
            dif(f"{m}|wham", "WHAM|native", qs + list("CD"))
        comp = {}                                                                # does a reader know what the baseline motion gets wrong?
        w = ans.get("WHAM|native", {})
        for r, d in ans.items():
            x = [i for i in it if i["id"] in d and i["id"] in w]
            if not x or r == "WHAM|native":
                continue
            bad = [i for i in x if w[i["id"]] != i["label"]]
            good = [i for i in x if w[i["id"]] == i["label"]]
            c = {"n_wham_wrong": len(bad), "n_wham_right": len(good)}
            for n, g, v in (("right_where_wham_wrong", bad, 1), ("wrong_where_wham_right", good, 0)):
                if g:
                    k, b = B.mean([float((d[i["id"]] == i["label"]) == bool(v)) for i in g], [i["seq"] for i in g])
                    c[n], c[n + "_ci"] = k, ci(b)
            comp[r] = c
        out[st] = {"questions": tab, "categories": cats, "differences": diff, "against_wham": comp}
    RES.mkdir(exist_ok=True)
    (RES / f"score_part1_{a.split}.json").write_text(json.dumps(out, indent=1))
    show = [r for r in ans if a.show in r]
    for q in list(out["ALL"]["questions"]):
        print(q, {r: (round(v["k"], 2), [round(x, 2) if x is not None else None for x in v["ci"]], v["n"]) for r, v in out["ALL"]["questions"][q].items() if r in show})
    for c, d in out["ALL"]["categories"].items():
        print("CATEGORY", c, {r: (round(v["k"], 2), [round(x, 2) for x in v["ci"]], v["level"]) for r, v in d.items() if r in show})
    for r, c in out["ALL"]["against_wham"].items():
        if r in show:
            print("AGAINST WHAM", r, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in c.items() if "ci" not in k})


# ------------------------------------------------------------------------------------------------ error types ----
SIDES = {"C1_facing": (2, 3), "C2_higher_hand": (0, 1), "C3_closer_hand": (0, 1), "C7_front_foot": (0, 1), "D1_turn": (0, 1), "D5_more_active_hand": (0, 1), "X2_higher_hand": (0, 1), "X3_closer_hand": (0, 1), "X7_front_foot": (0, 1)}      # options that differ by left / right only


def cmd_errors(a):
    """Kinds of errors and confidence of every reader with the correct video: confusion matrices, left / right exchanges, preferred option, confidence of right and wrong answers."""
    items, ans = load_answers(a.split)
    raw = {}
    for f in sorted(VLM.glob(f"*/{a.split}_part1*.jsonl")):
        tag = f.stem.replace(f"{a.split}_part1", "")
        for r in map(json.loads, f.read_text().splitlines()):
            if r["cond"] == "correct":
                raw.setdefault(f"{f.parent.name}{tag}|correct", {})[r["id"]] = r["lp"]
    out = {}
    for r, d in ans.items():
        if r.rsplit("|", 1)[1] not in ("correct", "native", "ev", "wham"):
            continue
        o = out[r] = {"questions": {}}
        conf = {"p": [], "ok": [], "seq": []}
        for q in W.QUESTIONS:
            x = [i for i in items if i["q"] == q and i["id"] in d]
            if len(x) < 10:
                continue
            n = 4 if q == "B1_activity" else len(W.QUESTIONS[q][1])
            M = np.zeros((n, n), int)
            for i in x:
                M[i["label"], d[i["id"]]] += 1
            e = {"confusion": M.tolist(), "answer_share": (M.sum(0) / M.sum()).round(3).tolist(), "label_share": (M.sum(1) / M.sum()).round(3).tolist()}
            if q in SIDES:                                                       # of the items whose label is a side: right side, exchanged side, another option
                u, v = SIDES[q]
                t = M[u].sum() + M[v].sum()
                e["side"] = {"right": float((M[u, u] + M[v, v]) / max(t, 1)), "exchanged": float((M[u, v] + M[v, u]) / max(t, 1)), "n": int(t)}
            if r in raw:
                P = [np.exp(np.array(raw[r][i["id"]]) - np.max(raw[r][i["id"]])) for i in x]
                c = np.array([v.max() / v.sum() for v in P])
                ok = np.array([d[i["id"]] == i["label"] for i in x])
                e["confidence_right"], e["confidence_wrong"] = (float(c[m].mean()) if m.any() else None for m in (ok, ~ok))
                if n == 2:                                                       # is the information there although one option is preferred?
                    g, lab, sq = np.array([raw[r][i["id"]][0] - raw[r][i["id"]][1] for i in x]), np.array([i["label"] for i in x]), np.array([i["seq"] for i in x])
                    v, b = Boot(sq).auc(g[lab == 0], g[lab == 1], sq[lab == 0], sq[lab == 1])
                    e["auroc"], e["auroc_ci"] = v, ci(b)
                ch = 1 / n
                conf["p"] += ((c - ch) / (1 - ch)).tolist()
                conf["ok"] += ok.tolist()
                conf["seq"] += [i["seq"] for i in x]
            o["questions"][q] = e
        if conf["p"]:
            p, ok, sq = np.array(conf["p"]), np.array(conf["ok"]), np.array(conf["seq"])
            B = Boot(sq)
            v, b = B.auc(p[ok], p[~ok], sq[ok], sq[~ok])
            cut = np.quantile(p, [0.25, 0.5, 0.75])
            g = np.digitize(p, cut)
            o["confidence"] = {"auroc_right_vs_wrong": v, "ci": ci(b), "accuracy_by_confidence_quarter": [float(ok[g == j].mean()) for j in range(4)], "n": len(p)}
        sd = [e["side"] for q, e in o["questions"].items() if "side" in e and q[0] != "X"]
        if sd:
            n = sum(e["n"] for e in sd)
            o["side_all"] = {"right": sum(e["right"] * e["n"] for e in sd) / n, "exchanged": sum(e["exchanged"] * e["n"] for e in sd) / n, "n": n}
    (RES / f"score_errors_{a.split}.json").write_text(json.dumps(out, indent=1))
    for r, o in out.items():
        print(r, "sides right / exchanged", {k: round(v, 2) for k, v in o.get("side_all", {}).items()}, "confidence", o.get("confidence"))
        if a.show and a.show in r:
            for q, e in o["questions"].items():
                print("   ", q, e)


# ------------------------------------------------------------------------------------------------ part 2 ---------
def vec(v):
    x = [np.array(v[h]) for h in ("h1", "h2") if v.get(h) is not None]
    return np.mean(x, 0)


def part_features(v):
    return np.log1p(vec(v))


def fit_part_readout(name, cond="correct"):
    """Which part is wrong: logistic readout of a judge's 24 error entries, fitted on TRAIN clips."""
    from sklearn.linear_model import LogisticRegression
    f = MFB / f"train__{name}.json"
    if not f.exists():
        return None
    J = json.loads(f.read_text())["judge"].get(cond, {})
    it = [i for i in json.loads((W2 / "bench/train/items2.json").read_text()) if i["kind"] == "E3" and i["clip"] in J and i["a"] in J[i["clip"]]]
    X, y = np.stack([part_features(J[i["clip"]][i["a"]]) for i in it]), np.array([i["label"] for i in it])
    mu, sd = X.mean(0), X.std(0) + 1e-6
    m = LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y)
    return lambda v: int(m.predict(((part_features(v) - mu) / sd)[None])[0])


def judge_scores(split):
    """{judge: {(item id): value}}: E1 / N1 margin (option 0 minus option 1), E2 preference for `a`, E3 / E4 class."""
    items = json.loads((W2 / "bench" / split / "items2.json").read_text())
    out = {}
    for f in sorted(VLM.glob(f"*/{split}_part2*.jsonl")):
        tag = f.stem.replace(f"{split}_part2", "")
        raw = {}
        for r in map(json.loads, f.read_text().splitlines()):
            raw[(r["id"], r["cond"])] = np.array(r["lp"])
        for pre in ("", "novideo_"):
            d = {}
            for i in items:
                if i["kind"] == "E2":
                    x, y = raw.get((i["id"], pre + "ab")), raw.get((i["id"], pre + "ba"))
                    if x is not None and y is not None:
                        d[i["id"]] = float((x[0] - x[1] + y[1] - y[0]) / 2)
                else:
                    x = raw.get((i["id"], pre + "single"))
                    if x is not None:
                        d[i["id"]] = float(x[0] - x[1]) if i["kind"] in ("E1", "N1") else int(np.argmax(x))
            if d:
                out[f"{f.parent.name}{tag}|{'no video' if pre else 'correct'}"] = d
    for f in sorted(MFB.glob(f"{split}__*.json")):
        name = f.stem.split("__", 1)[1]
        for cond, J in json.loads(f.read_text())["judge"].items():
            part = fit_part_readout(name, cond)
            d = {}
            for i in items:
                q = J.get(i["clip"], {})
                sc = lambda n: float(vec(q[n])[1:].mean())                       # noqa: E731  mean over the 21 body joints and both hands
                if ":" in i["a"]:
                    continue                                                     # animation of another clip: not evaluated by the decoders (needs its own render geometry)
                if i["a"] not in q or (i["b"] and i["b"] not in q):
                    continue
                if i["kind"] == "E1":
                    d[i["id"]] = -sc(i["a"])
                elif i["kind"] == "E2":
                    d[i["id"]] = sc(i["b"]) - sc(i["a"])
                elif i["kind"] == "E3" and part is not None:
                    d[i["id"]] = part(q[i["a"]])
                elif i["kind"] == "E4" and q[i["a"]]["h1"] is not None and q[i["a"]]["h2"] is not None:
                    h = 22 if i["hand"] == "L" else 23
                    d[i["id"]] = int(q[i["a"]]["h2"][h] > q[i["a"]]["h1"][h])
            if d:
                out[f"{name}|{cond}"] = d
    return items, out


def cmd_part2(a):
    items, S = judge_scores(a.split)
    out = {"n_boot": NB}
    strata = strata_of(a.split)
    for st, keep in strata.items():
        it = [i for i in items if keep(i)]
        B = Boot([i["seq"] for i in it])
        res = {}
        for r, d in S.items():
            t = {}
            gt = {i["clip"]: d[i["id"]] for i in it if i["kind"] == "E1" and i["type"] == "1_correct" and i["id"] in d}
            sq = {i["clip"]: i["seq"] for i in it}
            for ty in sorted({i["type"] for i in it if i["kind"] == "E1"} - {"1_correct", "real"}):
                x = [i for i in it if i["kind"] == "E1" and i["type"] == ty and i["id"] in d and i["clip"] in gt]
                if len(x) >= 5:
                    v, b = B.auc(list(gt.values()), [d[i["id"]] for i in x], [sq[c] for c in gt], [i["seq"] for i in x])
                    w, bw = B.mean([float(gt[i["clip"]] > d[i["id"]]) + 0.5 * float(gt[i["clip"]] == d[i["id"]]) for i in x], [i["seq"] for i in x])
                    t[f"E1|{ty}"] = {"auroc": v, "ci": ci(b), "within_clip": w, "within_clip_ci": ci(bw), "n": len(x)}
            for ty in sorted({i["type"] for i in it if i["kind"] == "E2"}):
                x = [i for i in it if i["kind"] == "E2" and i["type"] == ty and i["id"] in d]
                if len(x) >= 5:
                    ok = [float((d[i["id"]] > 0) == (i["label"] == 0)) if d[i["id"]] != 0 else 0.5 for i in x]
                    v, b = B.mean(ok, [i["seq"] for i in x])
                    t[f"E2|{ty}"] = {"acc": v, "ci": ci(b), "n": len(x)}
                    fl = [i for i in x if i.get("closer_is_shakier")]
                    if len(fl) >= 10:
                        v, b = B.mean([float((d[i["id"]] > 0) == (i["label"] == 0)) for i in fl], [i["seq"] for i in fl])
                        t[f"E2|{ty}|closer_is_shakier"] = {"acc": v, "ci": ci(b), "n": len(fl)}
            for kd, nc in (("E3", 4), ("E4", 2)):
                x = [i for i in it if i["kind"] == kd and i["id"] in d]
                if len(x) >= 5:
                    v, b = B.kappa([i["label"] for i in x], [int(d[i["id"]]) for i in x], [i["seq"] for i in x], nc)
                    t[kd] = {"k": v, "ci": ci(b), "acc": float(np.mean([i["label"] == int(d[i["id"]]) for i in x])), "n": len(x)}
            x = [i for i in it if i["kind"] == "N1" and i["id"] in d]
            g, j = [i for i in x if i["type"] == "1_correct"], [i for i in x if i["type"] == "6_jitter"]
            if g and j:
                v, b = B.auc([d[i["id"]] for i in g], [d[i["id"]] for i in j], [i["seq"] for i in g], [i["seq"] for i in j])
                t["N1|jitter"] = {"auroc": v, "ci": ci(b), "n": len(j)}
            wrong = [q for q in t if q.startswith("E2|") and q.split("|")[1][0].isdigit() and "7_" not in q and q.count("|") == 1]
            if wrong:
                xs = [i for i in it if i["kind"] == "E2" and i["id"] in d and f"E2|{i['type']}" in wrong]
                v, b = B.mean([float((d[i["id"]] > 0) == (i["label"] == 0)) for i in xs], [i["seq"] for i in xs])
                t["E2|all_wrong_types"] = {"acc": v, "ci": ci(b), "n": len(xs)}
            res[r] = t
        out[st] = res
    (RES / f"score_part2_{a.split}.json").write_text(json.dumps(out, indent=1))
    for r, t in out["ALL"].items():
        print(r, {q: (round(v.get("acc", v.get("auroc", v.get("k"))) if "k" not in v else v["k"], 2), [round(x, 2) if x is not None else None for x in v["ci"]], v["n"]) for q, v in t.items()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("readers", "judges", "part1", "errors", "part2"):
        p = sub.add_parser(n)
        p.add_argument("--split", required=True)
        p.add_argument("--show", default="")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
