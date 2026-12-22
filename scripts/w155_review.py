"""W155 qualitative review (vislab70 WHAM env, CPU; private renders -> user_eval only).

One sheet per swap group (first frame and joint query fixed; matched second frame t+8 vs swapped second frame u):
  * the three source crops (t, t+8, u) with the reference 2D skeleton, query joint(s) circled;
  * a body-frame side view (up vs front) and front view (left vs up) of the reference skeletons at t / t+8 / u, so 3D
    changes invisible in the 2D projection are visible; T0_B24 readout positions of the query joint drawn as markers;
  * a table: reference labels and change values; native NB / ND answers; T0 (A / B24 / C24) value and class;
    T1 (A / B24 / C24) class and probability; T1 single-frame control; for matched and swapped second frames.
Selection (declared here, seed 155): per primary family, from the pooled swap groups: one where T1_B24 is right on
both, one where it is wrong on both, one boundary case (reference change within 1-2 directional bands) -> 12 sheets.
"""

from __future__ import annotations

import argparse
import json
import textwrap
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "src")]

import w153_relations as REL  # noqa: E402
import w154_data as W154D  # noqa: E402
import w154_qa as QA  # noqa: E402
import w155_analyze as AN  # noqa: E402
import w155_decode as DEC  # noqa: E402

MODELS = ("NB", "ND", "T0_A", "T0_B24", "T0_C24", "T1_A", "T1_B24", "T1_C24", "T1single_B24")


def opt_text(fam, c):
    if c is None or c < 0:
        return "-"
    return QA.T[fam][0][1][c] if fam != "C_flex" else ("more", "less", "no clear change")[c]


def joints_of(fam, s):
    if fam == "C_flex":
        return list(M153_FLEX[s])
    return list(s) if isinstance(s, tuple) else [int(s)]


M153_FLEX = {n: ((d[1], d[2], d[3]) if d[0] == "tri" else (d[1][1], d[2][0], d[2][1])) for n, d in REL.FLEX.items()}


def fmtv(v):
    a = np.atleast_1d(np.asarray(v, dtype=float))
    return "[" + ", ".join(f"{x:+.3f}" for x in a) + "]"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Rw = AN.Rows()
    tr = Path(a.train)
    models, sps, taus = {}, {}, {}
    for src in ("A", "B24", "C24"):
        sp = AN.Spatial(tr / f"spatial__{src}.npz")
        sps[src] = sp
        taus[src] = AN.choose_tau(sp, AN.W155 / "data" / "labels_VAL_SELECT.npz")
        c, fo, val = AN.t0_preds(Rw, sp, taus[src])
        models[f"T0_{src}"] = (c, fo, val)
    probs = {}
    for name in ("T1_A", "T1_B24", "T1_C24", "T1single_B24"):
        sc = AN.J(tr / f"pred__{name}.json")
        c, fo = AN.score_preds(Rw, sc)
        models[name] = (c, fo, None)
        probs[name] = sc
    for tag, d, t in (("NB", AN.W154 / "eval_frozen", "frozen"), ("ND", AN.W154 / "eval_ft", "ft")):
        c, fo = AN.native_preds(Rw, d, a.native, t)
        models[tag] = (c, fo, None)
    rng = np.random.default_rng(155)
    picks = []
    srcs = {}
    for fam in DEC.PRIMARY:
        prs = Rw.swaps(fam)
        c = models["T1_B24"][0]
        ok = (c[prs[:, 0]] == Rw.label[prs[:, 0]]) & (c[prs[:, 1]] == Rw.label[prs[:, 1]])
        bad = (c[prs[:, 0]] != Rw.label[prs[:, 0]]) & (c[prs[:, 1]] != Rw.label[prs[:, 1]])
        tv = []
        for m_, s_ in prs:
            p = Rw.pair[m_]
            if p not in srcs:
                srcs[p] = W154D.Src({"root": Rw.root[m_], "pair": p})
            S = srcs[p]
            t, b = Rw.frames[m_]
            v = DEC.t0_value(DEC.reference_readout(S.P[t], S.uv[t]), DEC.reference_readout(S.P[b], S.uv[b]), fam, Rw.subject[m_])
            tv.append(DEC.magnitude(fam, v) / DEC.DIRECTIONAL_BAND[fam])
        tv = np.array(tv)
        for tag, mask in (("T1_B24 right on both", ok), ("T1_B24 wrong on both", bad), ("boundary (1-2 bands)", (tv >= 1) & (tv < 2))):
            cand = np.where(mask)[0]
            if len(cand):
                picks.append((fam, tag, prs[cand[int(rng.integers(len(cand)))]]))
    index = []
    for n, (fam, tag, (mi, si)) in enumerate(picks):
        p = Rw.pair[mi]
        S = srcs[p]
        crops = np.load(Path(Rw.root[mi]) / f"{p}.npz")["crop"]
        t, b = Rw.frames[mi]
        u = Rw.frames[si][1]
        sub = Rw.subject[mi]
        js = joints_of(fam, sub)
        fig = plt.figure(figsize=(17, 10))
        gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.05])
        cols = {"t": "white", "t+8": "deepskyblue", "u": "orange"}
        for k, (fr, nm) in enumerate(((t, "t"), (b, "t+8"), (u, "u"))):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(crops[fr])
            uv = (S.uv[fr] + 1) * QA.PX
            for j in range(1, 24):
                q = REL.PARENTS[j]
                ax.plot([uv[q, 0], uv[j, 0]], [uv[q, 1], uv[j, 1]], "-", color=cols[nm], lw=1.1)
            ax.scatter(uv[js, 0], uv[js, 1], s=40, facecolors="none", edgecolors="yellow", linewidths=1.6)
            ax.set_title(f"{['first frame', 'matched second', 'swapped second'][k]} ({nm}={fr})", fontsize=9)
            ax.axis("off")
        for k, (ia, ib, title) in enumerate(((2, 1, "body frame side view (front -> right, up)"), (0, 1, "body frame front view (subject-left -> right, up)"))):
            ax = fig.add_subplot(gs[0, 3 + k])
            for fr, nm in ((t, "t"), (b, "t+8"), (u, "u")):
                q3 = DEC.aux_targets(S.P[fr])["body"]
                for j in range(1, 24):
                    q = REL.PARENTS[j]
                    ax.plot([q3[q, ia], q3[j, ia]], [q3[q, ib], q3[j, ib]], "-", color={"t": "gray", "t+8": "deepskyblue", "u": "orange"}[nm], lw=1.2)
                ax.scatter(q3[js, ia], q3[js, ib], s=25, color={"t": "gray", "t+8": "deepskyblue", "u": "orange"}[nm])
                rd = sps["B24"].stack([(p, fr)])["body"][0]
                ax.scatter(rd[js, ia], rd[js, ib], s=40, marker="x", color={"t": "black", "t+8": "blue", "u": "darkorange"}[nm])
            ax.set_aspect("equal")
            ax.set_title(title + "\nlines/dots = reference; x = T0_B24 readout", fontsize=8)
            ax.tick_params(labelsize=7)
        lines = [f"[{Rw.pop[mi]} | {Rw.seq[mi]} | {fam} | subject {sub} | case: {tag} | contrast: {Rw.r[si]['contrast']} | u - t = {u - t}]",
                 *textwrap.wrap("question (W154 template): " + QA.prompt(fam, sub, 0, list(range(QA.n_classes(fam))))[0].splitlines()[0], 150), ""]
        hdr = f"{'':14s} | {'matched second frame (t+8)':60s} | {'swapped second frame (u)':60s}"
        lines.append(hdr)
        refs = []
        for row in (mi, si):
            fr2 = Rw.frames[row][1]
            v = DEC.t0_value(DEC.reference_readout(S.P[t], S.uv[t]), DEC.reference_readout(S.P[fr2], S.uv[fr2]), fam, sub)
            refs.append(f"{opt_text(fam, Rw.label[row])[:30]} (v={fmtv(v)})")
        lines.append(f"{'reference':14s} | {refs[0]:60s} | {refs[1]:60s}")
        for m in MODELS:
            c, fo, val = models[m]
            cells = []
            for row in (mi, si):
                okm = "OK " if c[row] == Rw.label[row] else "ERR"
                extra = ""
                if val is not None and val[row] is not None:
                    extra = f" v={fmtv(val[row])}"
                elif m in probs:
                    lp = probs[m].get(Rw.qid[row])
                    extra = f" p={np.exp(np.max(lp)):.2f}" if lp else ""
                cells.append(f"{okm} {opt_text(fam, c[row])[:26]}{extra}"[:60])
            lines.append(f"{m:14s} | {cells[0]:60s} | {cells[1]:60s}")
        lines += ["", "NB / ND = W154 native letter answer (frozen / LoRA step 1000); T0 = per-frame readout difference (v: decoded change);",
                  "T1 = ordered latent decoder (p: probability of its answer); T1single = same decoder without the second frame."]
        ax = fig.add_subplot(gs[1, :])
        ax.axis("off")
        ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8.0, va="top")
        name = f"{n:02d}_{fam}_{tag.split()[0] if tag[0] != 'b' else 'boundary'}_{'right' if 'right' in tag else 'wrong' if 'wrong' in tag else ''}_{Rw.seq[mi]}.png".replace("__", "_")
        fig.tight_layout()
        fig.savefig(out / name, dpi=85)
        plt.close(fig)
        index.append({"file": name, "family": fam, "case": tag, "pop": Rw.pop[mi], "sequence": Rw.seq[mi], "contrast": Rw.r[si]["contrast"]})
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(len(index), "sheets")


if __name__ == "__main__":
    main()
