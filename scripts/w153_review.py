"""W153 private review material (vislab70 CPU, WHAM env; output copied to the gitignored user_eval/ only).

Reads stored EVAL_FRESH predictions (no inference) and renders whole-body relation views:
  cases/<kind>_<k>.png   crop | front view | side view.  Skeletons: reference (green), frozen WHAM (red).  Each joint is
                         coloured by the model's P(joint farther than the pelvis) (blue = nearer ... orange = farther);
                         a black ring marks a joint whose decisive GT depth-vs-pelvis relation the model gets wrong,
                         a red ring one that WHAM gets wrong.  Text: per-frame depth / front accuracy of model, WHAM.
                         kind = success (most accurate confident frames), failure (least accurate confident frames),
                         ambiguous (frames with the most depth relations inside the boundary band).  Rule-based picks.
  source_swap.png        frame t and same-actor frame t' (W152 far rule): the model's depth-vs-pelvis colouring on each
                         frame's own reference skeleton, with the joints whose relation changed between t and t'.
  temporal_order.png     two presented frames; per-joint GT body-relative motion (green) and the temporal model's
                         predicted direction for forward (blue) and reversed (orange) presentation (reversed drawn
                         negated: if the model uses order, blue and orange agree).
  per_joint.png          per-joint depth balanced accuracy, B vs C (and D if present), from the analysis JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import w152_geometry as GEO
import w153_relations as REL

GREEN, RED, BLUE, ORANGE, BLACK = (60, 180, 60), (40, 40, 220), (220, 120, 30), (0, 140, 255), (0, 0, 0)
S = 256
PELVIS_PAIR = [REL.PAIRS.index((0, j)) for j in range(1, REL.J)]      # depth = z_0 - z_j  (> 0: pelvis farther)


def load(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


def sig(x):
    return 1 / (1 + np.exp(-x))


def cmap(p):
    """P(joint farther than pelvis) -> BGR from blue (nearer) to orange (farther)."""
    p = float(np.clip(p, 0, 1))
    return tuple(int(a * (1 - p) + b * p) for a, b in zip(BLUE, ORANGE))


def proj(P, view, scale=95.0):
    if view == "front":
        x, y = P[:, 0], P[:, 1]
    else:
        x, y = P[:, 2], P[:, 1]
    return np.stack([S / 2 + x * scale, S / 2 + y * scale], -1).astype(int)


def draw(panel, P, color, view, thick=2):
    q = proj(P, view)
    for k, p in REL.BONES:
        cv2.line(panel, tuple(q[k]), tuple(q[p]), color, thick, cv2.LINE_AA)
    return q


def blank(label):
    p = np.full((S, S, 3), 255, np.uint8)
    cv2.putText(p, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return p


def joint_probs(pred_row):
    """P(joint j farther than the pelvis) for j = 1..23 from the model's pelvis-pair depth logits."""
    return 1 - sig(pred_row["depth"][PELVIS_PAIR])


def relation_panel(crop, Pg, Pw, prob, text):
    s = REL.static(Pg)
    y = s["depth"][PELVIS_PAIR] < 0                      # joint farther than pelvis
    m = np.abs(s["depth"][PELVIS_PAIR]) >= REL.BAND["depth_m"]
    yw = REL.static(Pw)["depth"][PELVIS_PAIR] < 0
    left = cv2.cvtColor(np.ascontiguousarray(crop), cv2.COLOR_RGB2BGR)
    out = [left]
    for view in ("front", "side"):
        pn = blank(f"{view} view" + ("  (x right, y down)" if view == "front" else "  (z away ->, y down)"))
        draw(pn, Pw, RED, view, 1)
        q = draw(pn, Pg, GREEN, view, 2)
        for j in range(1, REL.J):
            c = tuple(q[j])
            cv2.circle(pn, c, 5, cmap(prob[j - 1]), -1, cv2.LINE_AA)
            if m[j - 1] and (prob[j - 1] > 0.5) != y[j - 1]:
                cv2.circle(pn, c, 8, BLACK, 1, cv2.LINE_AA)
            if m[j - 1] and yw[j - 1] != y[j - 1]:
                cv2.circle(pn, c, 11, RED, 1, cv2.LINE_AA)
        out.append(pn)
    img = np.concatenate(out, 1)
    bar = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], 0)


def legend(width):
    bar = np.full((40, width, 3), 255, np.uint8)
    items = [("reference", GREEN), ("frozen WHAM", RED)]
    x = 6
    for lab, col in items:
        cv2.line(bar, (x, 14), (x + 22, 14), col, 2)
        cv2.putText(bar, lab, (x + 28, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        x += 150
    for i in range(60):
        cv2.line(bar, (x + i, 8), (x + i, 20), cmap(i / 59), 1)
    cv2.putText(bar, "model P(farther than pelvis) 0 -> 1", (x + 66, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(bar, "black ring: model wrong (decisive)   red ring: WHAM wrong", (6, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    return bar


def frame_scores(pred, i, Pg, Pw):
    s, sw = REL.static(Pg), REL.static(Pw)
    bt = REL.binary_targets(s)
    r = {}
    for fam in ("depth", "front"):
        y, m = bt[fam]
        r[fam] = float(((pred[fam][i] > 0) == y)[m].mean())
        r[fam + "_wham"] = float(((sw[fam] > 0) == y)[m].mean())
    p = sig(pred["depth"][i])
    r["conf"] = float(np.maximum(p, 1 - p).mean())
    r["boundary"] = float((np.abs(s["depth"]) < REL.BAND["depth_m"]).mean())
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--analysis", required=True)
    ap.add_argument("--model", default="C_static")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "cases").mkdir(parents=True, exist_ok=True)
    plan = {x["pair"]: x for x in json.loads(Path(a.samples).read_text())["pairs"] if x["role"] == "EVAL_FRESH"}
    arr = {p: load(Path(x["root"]) / f"{p}.npz") for p, x in plan.items()}
    pred = load(Path(a.pred) / f"pred__{a.model}__EVAL_FRESH__static.npz")
    idx = {(p, int(t)): i for i, (p, t) in enumerate(zip(pred["pair"], pred["t"]))}

    def geo(p, t):
        z = arr[p]
        return z["ref_rr"][t], GEO.fk_rr(z["wham_local"][t], z["wham_rest"][t])

    rows = []
    for i, (p, t) in enumerate(zip(pred["pair"], pred["t"].astype(int))):
        Pg, Pw = geo(p, t)
        rows.append(dict(i=i, pair=str(p), t=int(t), **frame_scores(pred, i, Pg, Pw)))
    conf_cut = np.median([r["conf"] for r in rows])
    confident = [r for r in rows if r["conf"] >= conf_cut]
    picks = {"success": sorted(confident, key=lambda r: -r["depth"])[:4], "failure": sorted(confident, key=lambda r: r["depth"])[:4],
             "ambiguous": sorted(rows, key=lambda r: -r["boundary"])[:4]}
    summary = {"model": a.model, "confidence_cut": conf_cut, "cases": {}}
    for kind, rs in picks.items():
        for k, r in enumerate(rs):
            Pg, Pw = geo(r["pair"], r["t"])
            row = {kk: v[r["i"]] for kk, v in pred.items()}
            txt = (f"{r['pair']} t{r['t']}  depth acc model {r['depth']:.2f} / WHAM {r['depth_wham']:.2f}   "
                   f"front acc model {r['front']:.2f} / WHAM {r['front_wham']:.2f}   boundary {r['boundary']:.2f}")
            img = relation_panel(arr[r["pair"]]["crop"][r["t"]], Pg, Pw, joint_probs(row), txt)
            img = np.concatenate([img, legend(img.shape[1])], 0)
            cv2.imwrite(str(out / "cases" / f"{kind}_{k}.png"), img)
            summary["cases"][f"{kind}_{k}"] = {kk: r[kk] for kk in ("pair", "t", "depth", "depth_wham", "front", "front_wham", "conf", "boundary")}
    # source swap: 4 rows spread over pairs with a far partner
    sw = []
    for p in sorted(plan):
        ts = plan[p]["static"]
        for t in ts[len(ts) // 3:len(ts) // 3 + 1] + ts[2 * len(ts) // 3:2 * len(ts) // 3 + 1]:
            f = plan[p]["far"].get(str(t))
            if f is not None and (p, f) in idx:
                sw.append((p, t, f))
    tiles = []
    for p, t, f in sw[:4]:
        Pt, Wt = geo(p, t)
        Pf, Wf = geo(p, f)
        rt = {kk: v[idx[(p, t)]] for kk, v in pred.items()}
        rf = {kk: v[idx[(p, f)]] for kk, v in pred.items()}
        a1 = relation_panel(arr[p]["crop"][t], Pt, Wt, joint_probs(rt), f"{p}  source t={t}")
        a2 = relation_panel(arr[p]["crop"][f], Pf, Wf, joint_probs(rf), f"same actor, source t'={f}")
        yt = REL.static(Pt)["depth"][PELVIS_PAIR] < 0
        yf = REL.static(Pf)["depth"][PELVIS_PAIR] < 0
        changed = int((yt != yf).sum())
        follow = int((((joint_probs(rf) > 0.5) == yf) & (yt != yf)).sum())
        bar = np.full((20, a1.shape[1] * 2, 3), 255, np.uint8)
        cv2.putText(bar, f"depth-vs-pelvis relations that change between t and t': {changed}; model follows the source on {follow}",
                    (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(np.concatenate([bar, np.concatenate([a1, a2], 1)], 0))
    if tiles:
        img = np.concatenate(tiles + [legend(tiles[0].shape[1])], 0)
        cv2.imwrite(str(out / "source_swap.png"), img)
    # temporal order
    tp = {k: Path(a.pred) / f"pred__{a.model.replace('static', 'temporal')}__EVAL_FRESH__{k}.npz" for k in ("tfwd", "trev")}
    if all(p.exists() for p in tp.values()):
        f_, r_ = load(tp["tfwd"]), load(tp["trev"])
        tl = []
        dirs = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
        cand = []
        for i, (p, t) in enumerate(zip(f_["pair"], f_["t"].astype(int))):
            Pa, Pb = arr[p]["ref_rr"][t], arr[p]["ref_rr"][t + REL.DELTA_T]
            mv = REL.temporal(Pa, Pb)["motion"]
            cand.append((int((mv >= 0).sum()), i))
        for _, i in sorted(cand, reverse=True)[:3]:
            p, t = str(f_["pair"][i]), int(f_["t"][i])
            Pa, Pb = arr[p]["ref_rr"][t], arr[p]["ref_rr"][t + REL.DELTA_T]
            tt = REL.temporal(Pa, Pb)
            R = REL.body_frame(Pa)
            pn = blank("front view, frame a; arrows: motion a->b")
            q = draw(pn, Pa, (150, 150, 150), "front", 2)
            gt_ok = fw_ok = rv_ok = n = 0
            for j in range(1, REL.J):
                g = tt["motion"][j - 1]
                pf = int(f_["motion"][i, j - 1].argmax())
                pr = int(r_["motion"][i, j - 1].argmax()) ^ 1          # negate reversed for comparison
                base = np.array(q[j], float)
                for cls, col, off in ((g, GREEN, 0), (pf, BLUE, 2), (pr, ORANGE, 4)):
                    if cls < 0:
                        continue
                    d = R @ dirs[cls]
                    tip = base + np.array([d[0], d[1]]) * 22 + off
                    cv2.arrowedLine(pn, tuple(base.astype(int) + off), tuple(tip.astype(int)), col, 1, cv2.LINE_AA, tipLength=0.3)
                if g >= 0:
                    n += 1
                    fw_ok += pf == g
                    rv_ok += pr == g
            ca = cv2.cvtColor(np.ascontiguousarray(arr[p]["crop"][t]), cv2.COLOR_RGB2BGR)
            cb = cv2.cvtColor(np.ascontiguousarray(arr[p]["crop"][t + REL.DELTA_T]), cv2.COLOR_RGB2BGR)
            img = np.concatenate([ca, cb, pn], 1)
            bar = np.full((20, img.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, f"{p} t{t}->t{t + REL.DELTA_T}: moving {n}; direction correct: fwd {fw_ok}, reversed(negated) {rv_ok}",
                        (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            tl.append(np.concatenate([bar, img], 0))
        leg = np.full((22, tl[0].shape[1], 3), 255, np.uint8)
        cv2.putText(leg, "green = reference motion   blue = model, forward order   orange = model, reversed order (negated)",
                    (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / "temporal_order.png"), np.concatenate(tl + [leg], 0))
    # per-joint chart
    an = json.loads(Path(a.analysis).read_text())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = an["EVAL_FRESH"]["static"]
    fig, ax = plt.subplots(figsize=(13, 4))
    keys = [k for k in ("B_static", "C_static", "D_static") if k in st]
    w = 0.8 / len(keys)
    for n, k in enumerate(keys):
        pj = st[k]["report"]["depth"]["breakdowns"]["per_joint"]
        ax.bar(np.arange(REL.J) + n * w, [pj[nm]["ba"] or np.nan for nm in REL.NAMES], w, label=k[0])
    ax.axhline(0.5, color="k", lw=0.8, ls="--")
    ax.set_xticks(np.arange(REL.J) + 0.4 - w / 2)
    ax.set_xticklabels(REL.NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("depth balanced accuracy (pairs with the joint)")
    ax.set_ylim(0.3, 1.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "per_joint.png", dpi=110)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")


if __name__ == "__main__":
    main()
