"""W154 qualitative review (private renders; WHAM env, CPU).

  select  pick review groups (EVAL_FRESH + EVAL_UNUSED, primary families, directional forward label) and write the
          item ids (fwd / rev / dup / blank of each group) for the raw-response job (w154_model.py gen)
  render  one sheet per group: frame pair with the reference skeleton and the asked joints' change, the question, the
          reference answers, frozen (B) and fine-tuned (D) raw responses and scored answers for fwd / rev / dup / blank

Renders contain 3DPW TEST frames: they go to user_eval/ only (gitignored), never into the repository.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "src")]
import w153_relations as REL  # noqa: E402
import w154_qa as QA  # noqa: E402

POPS = ("EVAL_FRESH", "EVAL_UNUSED")
W153 = Path("/ssd/nd/animcv-w153")


def load(items_dir, pop):
    it = json.loads((Path(items_dir) / f"{pop}.items.json").read_text())
    an = json.loads((Path(items_dir) / f"{pop}.answers.json").read_text())
    return {x["id"]: x for x in it}, {x["id"]: x for x in an}


def cmd_select(a):
    rng = np.random.default_rng(154)
    out, meta = {}, []
    for pop in POPS:
        _, an = load(a.items, pop)
        groups = {}
        for x in an.values():
            groups.setdefault((x["group"], x["family"]), {})[x["kind"]] = x
        ids = []
        for f in QA.PRIMARY:
            cand = [k for k, d in groups.items() if k[1] == f and "fwd" in d and "rev" in d
                    and d["fwd"]["label"] != QA.NONE_CLASS[f]]
            cand.sort()
            for j in rng.choice(len(cand), size=min(a.per_family, len(cand)), replace=False):
                d = groups[cand[int(j)]]
                kinds = [k for k in ("fwd", "rev", "dup", "blank") if k in d]
                ids += [d[k]["id"] for k in kinds]
                meta.append({"pop": pop, "family": f, "group": cand[int(j)][0], "ids": {k: d[k]["id"] for k in kinds}})
        out[pop] = sorted(ids)
    Path(a.out).write_text(json.dumps(out) + "\n")
    Path(a.out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({p: len(v) for p, v in out.items()}, len(meta), "groups")


def subject_joints(family, subject):
    if family in ("C_dist", "C_depth", "B_dist2", "A_lr", "A_depth"):
        return list(subject)
    if family in ("C_motion", "B_mot2"):
        return [int(subject)]
    if family in ("C_flex", "A_flex"):
        name = subject
        if name == "trunk":
            return [0, 3, 6, 9, 12]
        j = REL.NAMES.index(name)
        return [REL.PARENTS[j], j] + [k for k in range(24) if REL.PARENTS[k] == j][:1]
    return []


def class_text(family, tmpl, c):
    if c is None or c < 0:
        return "-"
    return QA.T[family][tmpl if tmpl in QA.T[family] else 0][1][c]


def response(gen, iid, it, an):
    g = gen.get(iid)
    if g is None:
        return "(not generated)", None, None
    lp = np.array(g["lp"])
    k = int(np.argmax(lp))
    cls = an["order"][k]
    p = float(np.exp(lp[k]) / np.exp(lp).sum())
    return g["text"].replace("\n", " ").strip(), cls, p


def draw_skel(ax, uv, color, hl, lw=1.2):
    for j in range(1, 24):
        p = REL.PARENTS[j]
        ax.plot([uv[p, 0], uv[j, 0]], [uv[p, 1], uv[j, 1]], "-", color=color, lw=lw, alpha=0.85)
    ax.scatter(uv[hl, 0], uv[hl, 1], s=36, facecolors="none", edgecolors="yellow", linewidths=1.6, zorder=5)


def cmd_render(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    meta = json.loads(Path(a.meta).read_text())
    fz = json.loads(Path(a.frozen).read_text())["pops"]
    ft = json.loads(Path(a.ft).read_text())["pops"] if a.ft else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache, index = {}, []
    for n, m in enumerate(meta):
        pop = m["pop"]
        if pop not in cache:
            cache[pop] = load(a.items, pop)
        items, answers = cache[pop]
        gB = {g["id"]: g for g in fz.get(pop, [])}
        gD = {g["id"]: g for g in ft.get(pop, [])}
        fw = items[m["ids"]["fwd"]]
        afw = answers[fw["id"]]
        root, pair = fw["root"], fw["pair"]
        z = np.load(Path(root) / f"{pair}.npz")
        uv = z["uv"] if "uv" in z.files else np.load(W153 / "uv" / f"{pair}.npz")["uv"]
        uv = (uv + 1.0) * QA.PX                                       # crop frame [-1, 1] -> px of the 256 crop
        ta, tb = fw["frames"]
        hl = subject_joints(afw["family"], afw["subject"] if not isinstance(afw["subject"], list) else tuple(afw["subject"]))

        fig = plt.figure(figsize=(15, 8.6))
        gs = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], width_ratios=[1, 1, 1.15])
        for c, (t, title) in enumerate(((ta, f"first image (t={ta})"), (tb, f"second image (t={tb})"))):
            ax = fig.add_subplot(gs[0, c])
            ax.imshow(z["crop"][t])
            draw_skel(ax, uv[t], "cyan" if c == 0 else "orange", hl)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
        ax = fig.add_subplot(gs[0, 2])
        ax.imshow(z["crop"][tb], alpha=0.35)
        draw_skel(ax, uv[ta], "cyan", hl, 1.0)
        draw_skel(ax, uv[tb], "orange", hl, 1.0)
        for j in hl:
            ax.annotate("", uv[tb, j], uv[ta, j], arrowprops=dict(arrowstyle="->", color="red", lw=1.8))
        ax.set_title("reference skeleton change (cyan first -> orange second)\nimage-plane view; 3D labels from reference joints", fontsize=9)
        ax.axis("off")

        lines = [f"[{pop} | {afw['sequence']} | {afw['family']} | template {afw['template']}]",
                 *textwrap.wrap(fw["text"].split("\n")[0], 150), *textwrap.wrap("options: " + "  ".join(
                     f"{L}={class_text(afw['family'], afw['template'], c)}" for L, c in zip(fw["letters"], afw["order"])), 150), ""]
        lines.append(f"{'kind':6s} {'reference':24s} | {'B frozen: raw / scored':52s} | {'D fine-tuned: raw / scored':52s}")
        for k, iid in m["ids"].items():
            an = answers[iid]
            ref = an["label"] if k != "blank" else an.get("fwd_label")
            reft = class_text(an["family"], an["template"], ref) + (" (fwd ref; frame 2 blank)" if k == "blank" else "")
            row = [f"{k:6s} {reft[:24]:24s}"]
            for g in (gB, gD):
                txt, cls, p = response(g, iid, items[iid], an)
                if cls is None:
                    row.append(f"{'-':52s}")
                    continue
                ok = "" if ref is None else ("OK " if cls == ref else "ERR")
                row.append(f"{txt[:16]!r:18s} -> {class_text(an['family'], an['template'], cls)[:20]:20s} p={p:.2f} {ok}")
            lines.append(" | ".join(row))
        pB = [response(gB, m["ids"][k], items[m["ids"][k]], answers[m["ids"][k]])[1] for k in ("fwd", "rev")]
        pD = [response(gD, m["ids"][k], items[m["ids"][k]], answers[m["ids"][k]])[1] for k in ("fwd", "rev")]
        refs = [answers[m["ids"]["fwd"]]["label"], answers[m["ids"]["rev"]]["label"]]
        pairedB = pB == refs
        pairedD = pD == refs if gD else None
        lines += ["", f"paired fwd/rev correct:  B={pairedB}   D={pairedD}   "
                  f"(same answer for fwd and rev: B={pB[0] == pB[1]}  D={(pD[0] == pD[1]) if gD else None})"]
        ax = fig.add_subplot(gs[1, :])
        ax.axis("off")
        ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8.2, va="top")
        name = f"{n:02d}_{pop}_{afw['family']}_{afw['sequence']}.png"
        fig.tight_layout()
        fig.savefig(out / name, dpi=90)
        plt.close(fig)
        index.append({"file": name, "pop": pop, "family": afw["family"], "sequence": afw["sequence"],
                      "paired_B": bool(pairedB), "paired_D": None if pairedD is None else bool(pairedD)})
    (out / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(len(index), "sheets")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("select")
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--per-family", type=int, default=2)
    p = sp.add_parser("render")
    p.add_argument("--items", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--frozen", required=True)
    p.add_argument("--ft")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"select": cmd_select, "render": cmd_render}[a.cmd](a)


if __name__ == "__main__":
    main()
