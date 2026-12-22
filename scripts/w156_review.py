"""W156 private review sheets (vislab70 CPU, WHAM env): F2 orientation cases with source crop, reference skeleton,
WHAM reconstruction and every condition's facing prediction (top view + front view + table).

Cases (deterministic): real WHAM torso errors (TEST and the VAL facing flip), decoder false positives on normal
reconstructions, native-wrong / decoder-right, decoder-wrong, back-facing boundary, synthetic 180 deg.
  python w156_review.py --out /ssd/nd/animcv-w156/review
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w156_analyze as AN  # noqa: E402
import w156_semantics as SEM  # noqa: E402

COND = ("NB", "ND", "O_A", "O_B24", "O_C24", "O_A512p", "O_B24_512", "O_LoRA", "PRIOR")
COLORS = {"reference": "black", "WHAM": "red", "O_A": "tab:green", "O_B24": "tab:blue", "O_C24": "tab:purple", "NB": "tab:orange",
          "ND": "gold", "O_A512p": "tab:olive", "O_B24_512": "tab:cyan", "O_LoRA": "magenta",
          "PRIOR": "gray"}


def load(F, a):
    census = json.loads((AN.W / "census_trainval.json").read_text())
    conds = {"PRIOR": AN.prior_pred(F, census["prior_labels"])}
    items = json.loads((AN.W / "data/orient.items.json").read_text())
    for tag, name in (("frozen", "NB"), ("ft", "ND")):
        p = Path(a.native) / f"orient__{tag}.scores.json"
        if p.exists():
            conds[name] = AN.native_pred(F, json.loads(p.read_text()), items)
    for s, root, tag in [(s, Path(a.train), s[2:]) for s in AN.HEADS] + [("O_LoRA", Path(a.stage2), "LoRA")]:
        p = root / f"pred__{tag}.npz"
        if p.exists():
            conds[s] = AN.align(F, np.load(p))
    return conds


def pick(F, C):
    test = np.isin(F.role, AN.TEST)
    val = F.role == "VAL_SELECT"
    fl = {c: AN.flags(F, C[c]) for c in ("O_A", "O_B24", "O_C24", "NB") if c in C}
    e = lambda c, i: abs(SEM.wrap(C[c]["yaw_upper"][i] - F.gt["yaw_upper"][i])) if C[c]["has"][i] else np.nan
    cases = []

    def add(tag, idx, k=1):
        for i in list(idx)[:k]:
            cases.append((tag, int(i)))

    add("real WHAM torso error (TEST)", np.where(test & (F.st == 1))[0], 2)
    add("real WHAM facing flip (VAL)", np.where(val & (F.st == 1))[0][::2], 2)
    rng = np.random.default_rng(156)
    if "O_B24" in fl:
        fp = np.where(test & (F.st == 0) & fl["O_B24"])[0]
        add("O_B24 false positive on a normal reconstruction", rng.permutation(fp), 2)
    if "NB" in C and "O_B24" in C:
        nw = [i for i in np.where(test & C["NB"]["has"])[0] if e("NB", i) >= 90 and e("O_B24", i) < 45]
        add("native wrong (>= 90 deg), O_B24 right", rng.permutation(nw) if nw else [], 2)
        dw = [i for i in np.where(test & C["NB"]["has"])[0] if e("O_B24", i) >= 90]
        add("O_B24 wrong (>= 90 deg)", rng.permutation(dw) if dw else [], 2)
    back = np.where(test & (np.abs(F.gt["yaw_upper"]) >= 135))[0]
    add("back-facing boundary (|yaw| >= 135)", rng.permutation(back), 2)
    side = np.where(test & (np.abs(np.abs(F.gt["yaw_upper"]) - 90) < 10))[0]
    add("side-on boundary (|yaw| ~ 90)", rng.permutation(side), 1)
    return cases


def arrow(ax, yaw, color, lw=2, ls="-", r=0.45, label=None):
    if not np.isfinite(yaw):
        return
    a = np.deg2rad(yaw)
    # top view: x right, depth toward the camera drawn downwards (camera at the bottom)
    ax.annotate("", xy=(r * np.sin(a), -r * np.cos(a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=color, lw=lw, ls=ls))
    if label:
        ax.plot([], [], color=color, lw=lw, ls=ls, label=label)


def draw_top(ax, P, color):
    for j in range(1, 24):
        q = SEM.PARENTS[j]
        ax.plot([P[q, 0], P[j, 0]], [P[q, 2], P[j, 2]], "-", color=color, lw=1, alpha=0.6)


def sheet(F, C, tag, i, out, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = [x for x in json.loads(AN.PLAN.read_text())["pairs"] if x["pair"] == F.pair[i]][0]["root"]
    A = np.load(Path(root) / f"{F.pair[i]}.npz")
    t = int(F.t[i])
    uvp = Path("/ssd/nd/animcv-w153/uv") / f"{F.pair[i]}.npz"
    fig = plt.figure(figsize=(17, 8.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[3, 2])
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(A["crop"][t])
    if uvp.exists():
        uv = (np.load(uvp)["uv"][t] + 1) * 128
        for j in range(1, 24):
            q = SEM.PARENTS[j]
            ax.plot([uv[q, 0], uv[j, 0]], [uv[q, 1], uv[j, 1]], "-", color="white", lw=1)
    ax.set_title(f"source crop ({F.pair[i]}, frame {int(A['native_frame'][t])}) + reference 2D", fontsize=8)
    ax.axis("off")
    ax = fig.add_subplot(gs[0, 1])
    draw_top(ax, F.Pg[i], "black")
    draw_top(ax, F.Pw[i], "red")
    arrow(ax, F.gt["yaw_upper"][i], COLORS["reference"], 3, label="reference")
    arrow(ax, F.wh["yaw_upper"][i], COLORS["WHAM"], 3, "--", label="WHAM")
    for c in COND:
        if c in C and C[c]["has"][i] and c != "PRIOR":
            arrow(ax, C[c]["yaw_upper"][i], COLORS[c], 1.5, r=0.38, label=c)
    ax.plot(0, -0.6, "ks", ms=8)
    ax.text(0.03, -0.6, "camera side", fontsize=7)
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(-0.7, 0.6)
    ax.set_aspect("equal")
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title("top view (image x right; camera at the bottom)\nskeletons: reference black, WHAM red; arrows = upper-body facing", fontsize=8)
    ax = fig.add_subplot(gs[0, 2])
    for P, col in ((F.Pg[i], "black"), (F.Pw[i], "red")):
        for j in range(1, 24):
            q = SEM.PARENTS[j]
            ax.plot([P[q, 2], P[j, 2]], [-P[q, 1], -P[j, 1]], "-", color=col, lw=1.2)
    ax.set_aspect("equal")
    ax.set_title("side view (camera depth z to the right, up)", fontsize=8)
    lines = [f"[{F.role[i]} | {F.seq[i]} | case: {tag} | torso error WHAM vs reference {F.terr[i]:.1f} deg | torso visible {bool(F.tvis[i])} | crop side {F.side[i]:.0f}px]",
             "", f"{'':12s} {'upper yaw':>10s} {'lower yaw':>10s} {'pitch':>8s} {'twist':>8s}   F2 flag vs WHAM"]
    lines.append(f"{'reference':12s} {F.gt['yaw_upper'][i]:10.1f} {F.gt['yaw_lower'][i]:10.1f} {F.gt['pitch'][i]:8.1f} {F.gt['twist'][i]:8.1f}   "
                 f"{bool(AN.flags(F, {k: F.gt[k] for k in F.gt} | {'has': np.ones(F.n, bool)})[i])} (oracle)")
    lines.append(f"{'WHAM':12s} {F.wh['yaw_upper'][i]:10.1f} {F.wh['yaw_lower'][i]:10.1f} {F.wh['pitch'][i]:8.1f} {F.wh['twist'][i]:8.1f}")
    for c in COND:
        if c not in C:
            continue
        P = C[c]
        if not P["has"][i]:
            lines.append(f"{c:12s} {'(no item for this frame)':>40s}")
            continue
        f = AN.flags(F, P)[i]
        v = [P[k][i] for k in ("yaw_upper", "yaw_lower", "pitch", "twist")]
        lines.append(f"{c:12s} " + " ".join(f"{x:10.1f}" if k < 2 else f"{x:8.1f}" for k, x in enumerate(v)).replace("nan", "  -") + f"   {bool(f)}")
    lines += ["", "yaw: 0 = chest toward the camera, +90 = toward the image right, +-180 = back to the camera; pitch + = top of the torso toward the camera;",
              "NB / ND = native letter answer (frozen / W154 LoRA; upper body only, every 2nd frame); O_* = orientation head on frozen features",
              "(A vision 256 px, B24 VLM layer 24, C24 W154-LoRA layer 24, *512 = 512 px crop); O_LoRA = Stage-2 LoRA (layers 1-24) + head. F2 flag = facing bins differ by >= 45 deg, or opposite pitch / twist."]
    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    ax.text(0, 1, "\n".join(lines), family="monospace", fontsize=8, va="top")
    fig.tight_layout()
    name = f"{n:02d}_{tag.split(' (')[0].replace(' ', '_').replace('>=', 'ge').replace(',', '')[:40]}_{F.seq[i]}.png"
    fig.savefig(out / name, dpi=80)
    plt.close(fig)
    return {"file": name, "case": tag, "role": str(F.role[i]), "sequence": str(F.seq[i]), "torso_err": float(F.terr[i])}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", default=str(AN.W / "train"))
    ap.add_argument("--native", default=str(AN.W / "native"))
    ap.add_argument("--stage2", default=str(AN.W / "stage2"))
    ap.add_argument("--out", default=str(AN.W / "review"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    F = AN.Frames()
    C = load(F, a)
    idx = [sheet(F, C, tag, i, out, n) for n, (tag, i) in enumerate(pick(F, C))]
    (out / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(len(idx), "sheets")


if __name__ == "__main__":
    main()
