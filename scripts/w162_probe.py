"""Linear readout of frozen encoder tokens (amendment A1 "linear_readout"): recoverability of pose, never reported as understanding.

    python w162_probe.py --feats hmr2,sapiens2,vjepa,qwen_vision,qwen_lm8,qwen_lm16,qwen_lm24      -> W2/results/probe_linear.json

Ridge regression from the 16 x 12 x 384 tokens of one frame (projected on 1,024 principal directions of TRAIN) to 22 pelvis-relative joints and the
root orientation (6D).  Regularisation chosen on VAL_FIT, numbers from VAL_SELECT and VAL_FIT; tokens of another sequence as control.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_data as D  # noqa: E402


def load(split, seqs, feat, sub):
    ds = D.Windows([(split, seqs)], train=False)
    X, Y, S = [], [], []
    for t in ds.tr:
        i = np.flatnonzero(t.valid)[::sub]
        P, _ = G.fk_local(t.gt[i], t.Jg)
        J = np.einsum("tab,tjb->tja", t.gt[i][:, 0], P)[:, 1:22]
        Y.append(np.concatenate([J.reshape(len(i), -1), G.rot_to_6d(t.gt[i][:, 0])], 1))
        f = np.load(D.FEAT / feat / split / f"{t.name}.npy", mmap_mode="r")
        X.append(np.asarray(f[i]).reshape(len(i), -1))
        S += [t.seq] * len(i)
    return np.concatenate(X), np.concatenate(Y).astype(np.float32), np.array(S)


def score(P, Y, S):
    e = np.linalg.norm((P[:, :63] - Y[:, :63]).reshape(len(P), 21, 3), axis=-1) * 100
    r = np.degrees(G.geodesic(D.rot6(P[:, 63:]), D.rot6(Y[:, 63:])))
    u = sorted(set(S.tolist()))
    return {"mpjpe": float(np.mean([e[S == s].mean() for s in u])), "wrist": float(np.mean([e[S == s][:, [19, 20]].mean() for s in u])), "root_deg": float(np.mean([r[S == s].mean() for s in u])), "n_seq": len(u)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--dim", type=int, default=1024)
    a = ap.parse_args()
    dev, fn = "cuda", D.W2 / "results/probe_linear.json"
    out = json.loads(fn.read_text()) if fn.exists() else {}
    fit = sorted(set(C.VAL_FIT) - set(C.GT_CORRUPT))
    for feat in a.feats.split(","):
        (X, Y, S), (Xf, Yf, Sf), (Xs, Ys, Ss) = load("train", None, feat, 3), load("validation", fit, feat, 3), load("validation", C.VAL_SELECT, feat, 3)
        t = lambda x: torch.from_numpy(x.astype(np.float32)).to(dev)              # noqa: E731
        x = t(X)
        mu = x.mean(0)
        _, _, V = torch.svd_lowrank(x - mu, q=a.dim, niter=3)
        z = lambda q: torch.cat([(t(q) - mu) @ V, torch.ones(len(q), 1, device=dev)], 1)         # noqa: E731
        A, y = z(X), t(Y)
        ym = y.mean(0)
        H, b = A.T @ A, A.T @ (y - ym)
        Af, As = z(Xf), z(Xs)
        best = None
        for lam in 10.0 ** np.arange(0, 7.1, 0.5):
            w = torch.linalg.solve(H + lam * torch.eye(len(H), device=dev), b)
            q = score((Af @ w + ym).cpu().numpy(), Yf, Sf)
            if best is None or q["mpjpe"] < best[1]["mpjpe"]:
                best = (float(lam), q, w)
        w = best[2]
        mean = {k: score(np.repeat(ym[None].cpu().numpy(), len(v), 0), v, s) for k, v, s in (("val_fit", Yf, Sf), ("val_select", Ys, Ss))}
        perm = np.concatenate([np.flatnonzero(Ss == s) for s in sorted(set(Ss.tolist()))])
        perm = np.roll(perm, len(perm) // 3)                                         # tokens of another place in the list: other sequences
        out[feat] = {"lambda": best[0], "val_fit": best[1], "val_select": score((As @ w + ym).cpu().numpy(), Ys, Ss), "val_select_shuffled": score((As[torch.from_numpy(perm.copy()).to(dev)] @ w + ym).cpu().numpy(), Ys, Ss),
                     "mean_pose": mean, "n_train": len(X)}
        print(feat, json.dumps(out[feat]), flush=True)
        fn.write_text(json.dumps(out, indent=1))
        del x, A, Af, As, V, H, b, y
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
