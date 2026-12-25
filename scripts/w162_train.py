"""W162 training of the motion readout decoder, identical for every arm.

    python w162_train.py --arm V_hmr2 --seed 0 --fit train                     encoder / setting comparison on VAL
    python w162_train.py --arm V_hmr2 --seed 0 --fit final --steps N           TRAIN + VAL_FIT, fixed length from the VAL runs

Arms: P0, G, Gh, V_<encoder>, GV_<encoder>, L_<text folder>.  Loss on 3DPW: rotations, joint positions, hands in the chest frame, joint
velocities, predicted errors, relation logits.  Loss on 3DHP windows: bone directions.  Weights are an exponential moving average.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_data as D  # noqa: E402
from w162_model import MRD  # noqa: E402

W2 = D.W2
CK = W2 / "ckpt"
W_LOSS = {"rot": 1.0, "pos": 10.0, "hand": 10.0, "vel": 1.0, "err": 0.1, "rel": 0.2, "bone": 2.0}
VAL_ALL = tuple(sorted((set(C.VAL_FIT) | set(C.VAL_SELECT)) - set(C.GT_CORRUPT)))


def arm_spec(arm):
    """-> model evidence, dataset keywords."""
    if arm == "P0":
        return (), {}
    if arm == "G":
        return ("kp",), {}
    if arm == "Gh":
        return ("smpl",), {"smpl": True}
    kind, enc = arm.split("_", 1)
    if kind == "V":
        return ("tok",), {"tok": enc}
    if kind == "GV":
        return ("kp", "tok"), {"tok": enc}
    if kind == "L":
        return ("text",), {"text": enc}
    raise KeyError(arm)


class Stream(torch.utils.data.IterableDataset):
    """Endless batches: a fixed share of 3DHP windows, the rest 3DPW, both drawn uniformly over windows."""

    def __init__(self, ds, hp, batch, hp_share, seed):
        self.ds, self.hp, self.seed = ds, hp, seed
        self.nh = int(round(batch * hp_share)) if hp is not None and len(hp) else 0
        self.nb = batch - self.nh

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        k = 0 if wi is None else wi.id
        rng = np.random.default_rng([self.seed, k, 162])
        while True:
            it = [self.ds.sample(int(rng.integers(len(self.ds))), rng) for _ in range(self.nb)]
            it += [self.hp.sample(int(rng.integers(len(self.hp))), rng) for _ in range(self.nh)]
            yield collate(it)


def collate(items):
    out = {}
    for q in items[0]:
        if q == "kind":
            continue
        out[q] = torch.from_numpy(np.stack([np.asarray(i[q]) for i in items]))
    return out


def to_dev(b, dev):
    b = {q: v.to(dev, non_blocking=True) for q, v in b.items()}
    b["grid"] = torch.from_numpy(D.grid_positions()).to(dev)
    if "tok" in b:
        b["tok"] = b["tok"].float()
    return b


def fk(R, J):
    P, L = G.t_fk_local(R, J)
    X = torch.einsum("btij,btnj->btni", R[:, :, 0], P)
    H = torch.einsum("btji,btnj->btni", L[:, :, 9], P[:, :, [22, 23]] - P[:, :, 9:10])
    return X, H


def joint_errors(X, H, Xg, Hg):
    """Per joint error (cm); entries 22, 23 are the hands in the chest frame."""
    e = (X - Xg).norm(dim=-1) * 100
    return torch.cat([e[:, :, :22], (H - Hg).norm(dim=-1) * 100], -1)


def losses(o, b):
    R = o["R"].float()
    Rg = G.t_rot6d_to_R(b["gt6"].float())
    X, H = fk(R, b["jrest"].float())
    Xg, Hg = fk(Rg, b["jrest"].float())
    m = (b["tmask"] & b["valid"]).float()
    n = m.sum().clamp_min(1)
    ang = G.t_geodesic(R, Rg)
    wj = torch.ones(24, device=R.device)
    wj[0], wj[22:] = 3.0, 0.0
    out = {"rot": ((ang * wj).sum(-1) / wj.sum() * m).sum() / n, "pos": ((X - Xg).abs().sum(-1).mean(-1) * m).sum() / n, "hand": ((H - Hg).abs().sum(-1).mean(-1) * m).sum() / n}
    mv = m[:, 1:] * m[:, :-1]
    dt = (b["time"][:, 1:] - b["time"][:, :-1]).clamp_min(1e-3)[..., None, None]
    out["vel"] = ((((X[:, 1:] - X[:, :-1]) - (Xg[:, 1:] - Xg[:, :-1])) / dt).abs().sum(-1).mean(-1) * mv).sum() / mv.sum().clamp_min(1)
    e = joint_errors(X, H, Xg, Hg).detach()
    hc = b["has_cand"].float()[:, None] * m
    out["err"] = ((o["err_out"] - torch.log1p(e)).abs().mean(-1) * m).sum() / n + ((o["err_cand"] - torch.log1p(b["err_cand"])).abs().mean(-1) * hc).sum() / hc.sum().clamp_min(1)
    out["rel"] = (F.binary_cross_entropy_with_logits(o["rel"].float(), b["rel"], reduction="none").mean(-1) * m).sum() / n
    h = (b["tmask"] & b["is3dhp"][:, None]).float()
    if h.sum() > 0:
        q = torch.tensor([[x[0], x[1]] for x in D.BONES], device=R.device)
        w = torch.tensor([x[4] for x in D.BONES], device=R.device)
        u = F.normalize(X[:, :, q[:, 1]] - X[:, :, q[:, 0]], dim=-1)
        out["bone"] = (((u - b["bones"]).norm(dim=-1) * w).sum(-1) / w.sum() * h).sum() / h.sum() * (h.sum() / (h.sum() + m.sum()))
    return out


EVAL_MODES = {"evidence_only": dict(cand="none"), "wham+evidence": dict(cand="wham"), "wham+none": dict(cand="wham", ev="none"),
              "evidence_only_mismatched": dict(cand="none", mism=True), "wham+mismatched": dict(cand="wham", mism=True), "gt+evidence": dict(cand="gt")}


def mismatch(ds, w):
    """Deterministic window of another sequence for the mismatched condition."""
    ti = ds.win[w][0]
    for j in range(1, len(ds.win)):
        q = (w + j * 37) % len(ds.win)
        if ds.tr[ds.win[q][0]].seq != ds.tr[ti].seq and ds.win[q][2] >= ds.win[w][2]:
            return ds.tr[ds.win[q][0]], ds.win[q][1]
    return None


@torch.no_grad()
def evaluate(model, ds, dev, modes, bs=32):
    """Window-level VAL metrics, mean over sequences (cm, deg)."""
    from concurrent.futures import ThreadPoolExecutor
    model.eval()
    res = {}
    with ThreadPoolExecutor(6) as ex:
        for name in modes:
            kw = dict(EVAL_MODES[name])
            mis = kw.pop("mism", False)
            rows = {}
            for i in range(0, len(ds), bs):
                ws = list(range(i, min(i + bs, len(ds))))
                it = list(ex.map(lambda w: ds.sample(w, np.random.default_rng(w), override=mismatch(ds, w) if mis else None, **kw), ws))
                b = to_dev(collate(it), dev)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    o = model(b)
                R, Rg = o["R"].float(), G.t_rot6d_to_R(b["gt6"].float())
                (X, H), (Xg, Hg) = fk(R, b["jrest"].float()), fk(Rg, b["jrest"].float())
                m = b["tmask"] & b["valid"]
                if kw["cand"] != "none":
                    m = m & b["avail"]
                e = joint_errors(X, H, Xg, Hg)
                Rc = G.t_rot6d_to_R(b["cand6"].float() if kw["cand"] != "none" else b["gt6"].float())
                Xc, Hc = fk(Rc, b["jrest"].float())
                ec = joint_errors(Xc, Hc, Xg, Hg)
                ang = torch.rad2deg(G.t_geodesic(R[:, :, 0], Rg[:, :, 0]))
                chg = (H - Hc).norm(dim=-1).mean(-1) * 100
                for j, w in enumerate(ws):
                    mm = m[j]
                    if mm.any():
                        rows.setdefault(ds.tr[ds.win[w][0]].seq, []).append([float(x) for x in (mm.sum(), e[j][mm][:, 1:22].mean(), e[j][mm][:, 22:].mean(), ang[j][mm].mean(), ec[j][mm][:, 22:].mean(), chg[j][mm].mean(), ec[j][mm][:, 1:22].mean())])
            q = {s: np.average(np.array(v)[:, 1:], axis=0, weights=np.array(v)[:, 0]) for s, v in rows.items()}
            a = np.mean(list(q.values()), 0)
            res[name] = dict(zip(("mpjpe", "hand", "root_deg", "cand_hand", "hand_change", "cand_mpjpe"), np.round(a, 3).tolist()), per_seq={s: np.round(v[:2], 2).tolist() for s, v in q.items()})
    return res


def mean_pose(ds):
    """Mean 6D rotation per joint over GT windows (locals; the root is fixed)."""
    A = np.concatenate([G.rot_to_6d(t.gt[t.valid]) for t in ds.tr])
    return A.mean(0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fit", choices=("train", "final"), default="train")
    ap.add_argument("--steps", type=int, default=0, help="0 = run until the declared VAL rule stops the run")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--hp", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--frac", type=float, default=1.0, help="share of the 3DPW training sequences (learning curve)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--overfit", type=int, default=0, help="smoke test: train on this many windows, no dropout")
    ap.add_argument("--min-steps", type=int, default=8000)
    ap.add_argument("--no-compile", action="store_true")
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")          # CPU: smoke tests only
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    evid, kw = arm_spec(a.arm)
    wc = json.loads((W2 / "results/whamcheck.json").read_text())
    scale = wc["error_scale_per_joint"] if wc["scale_train_errors"] else None
    seqs = sorted({f.stem.rsplit("__a", 1)[0] for f in (D.STORE / "train").glob("*.npz")})
    if a.frac < 1:
        seqs = sorted(np.random.default_rng(162).permutation(seqs)[:max(1, int(round(a.frac * len(seqs))))].tolist())
    items = [("train", seqs)] + ([("validation", sorted(set(C.VAL_FIT) - set(C.GT_CORRUPT)))] if a.fit == "final" else [])
    ds = D.Windows(items, train=True, seed=a.seed, wham_scale=scale, **kw)
    va = D.Windows([("validation", VAL_ALL if a.fit == "train" else C.VAL_SELECT)], train=False, **kw)
    use_hp = a.hp > 0 and bool(evid)
    hp = D.HP3D(tok=kw.get("tok"), smpl=kw.get("smpl", False), text=kw.get("text"), kp="kp" in evid) if use_hp else None
    if hp is not None and a.frac < 1:                                               # learning curve: the same share of the 3DHP subjects
        keep = set((np.random.default_rng(162).permutation(8)[:max(1, int(round(a.frac * 8)))] + 1).tolist())
        hp.idx = [i for i in hp.idx if int(hp.z["subject"][i]) in keep]
    if hp is not None and "kp" in evid and not hp.kp:
        raise SystemExit("3DHP keypoints missing")
    drop = a.drop
    if a.overfit:
        ds.win, hp, drop = ds.win[:: max(1, len(ds.win) // a.overfit)][: a.overfit], None, 0.0
        ds.train, ds.mix = False, {"none": 1.0} if evid else {"wham": 1.0}
        va = ds
    model = MRD(evid, drop=drop, mean6=mean_pose(ds)).to(dev)
    ema = MRD(evid, drop=drop, mean6=mean_pose(ds)).to(dev).eval()
    ema.load_state_dict(model.state_dict())
    fwd = model if a.no_compile or dev.type != "cuda" else torch.compile(model)          # same operations, fused kernels
    no_wd = [p for n, p in model.named_parameters() if p.ndim < 2 or "emb" in n or n in ("no_cand", "null")]
    ids = {id(p) for p in no_wd}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in ids], "weight_decay": a.wd}, {"params": no_wd, "weight_decay": 0.0}], lr=a.lr, betas=(0.9, 0.98), fused=True)
    st = Stream(ds, hp, a.batch, a.hp, a.seed)
    dl = iter(torch.utils.data.DataLoader(st, batch_size=None, num_workers=a.workers, prefetch_factor=3, pin_memory=True, persistent_workers=True))
    name = f"{a.arm}_s{a.seed}_{a.fit}{a.tag}"
    CK.mkdir(parents=True, exist_ok=True)
    log = open(CK / f"{name}.jsonl", "w")

    def put(**x):
        log.write(json.dumps(x) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in x.items() if k != "val"} | ({"val": {m: {q: r[q] for q in ("mpjpe", "hand", "root_deg", "hand_change")} for m, r in x["val"].items()}} if "val" in x else {})), flush=True)
    put(event="start", arm=a.arm, args=vars(a), windows=len(ds), tracks=len(ds.tr), windows_3dhp=0 if hp is None else len(hp), val_windows=len(va), params=sum(p.numel() for p in model.parameters()), wham_scaled=scale is not None)
    modes = list(EVAL_MODES) if evid else ["wham+evidence", "gt+evidence"]
    if a.overfit:
        modes = ["evidence_only"] if evid else ["wham+evidence"]
    best, best_step, step, t0, acc = 1e9, 0, 0, time.time(), {}
    warm = 500
    while True:
        b = to_dev(next(dl), dev)
        for g_ in opt.param_groups:
            g_["lr"] = a.lr * min(1, (step + 1) / warm)
        model.train()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            o = fwd(b)
        L = losses(o, b)
        loss = sum(W_LOSS[q] * v for q, v in L.items())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gn):
            raise SystemExit(f"non-finite gradient at step {step}")
        opt.step()
        step += 1
        d = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for p, q in zip(ema.parameters(), model.parameters()):
                p.lerp_(q, 1 - d)
        for q, v in L.items():
            acc[q] = acc.get(q, 0.0) + v.detach()
        if step % a.eval_every == 0:
            val = evaluate(ema, va, dev, modes)
            s = sum(val[m]["mpjpe"] for m in (("evidence_only", "wham+evidence") if evid else ("wham+evidence",)) if m in val)
            put(step=step, minutes=round((time.time() - t0) / 60, 1), loss={q: round(float(v) / a.eval_every, 4) for q, v in acc.items()}, val=val, score=round(s, 3), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev.type == "cuda" else None)
            acc = {}
            if s < best - 1e-3:
                best, best_step = s, step
                torch.save({"model": ema.state_dict(), "step": step, "args": vars(a), "evidence": evid, "kw": kw, "val": val}, CK / f"{name}_best.pt")
            if a.steps:
                if step >= a.steps:
                    break
            elif step >= a.min_steps and step - best_step >= max(2000, step // 4):
                break
    torch.save({"model": ema.state_dict(), "step": step, "args": vars(a), "evidence": evid, "kw": kw}, CK / f"{name}_last.pt")
    put(event="done", step=step, best=best, best_step=best_step, minutes=round((time.time() - t0) / 60, 1))


if __name__ == "__main__":
    main()
