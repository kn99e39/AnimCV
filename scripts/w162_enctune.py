"""Conditional encoder tuning (declaration "S3_acquisition" a): the last blocks of the HMR2.0a ViT-H trained together with the motion decoder.

    python w162_enctune.py cache  --split train|validation|test|3dhp        GPU: tokens after block 24 -> W2/feat/hmr2_b24/<split>/<track>.npy
    python w162_enctune.py train  --init V_hmr2_s0_train --seed 0           GPU: blocks 25-32, projection and decoder; start = frozen-encoder arm
    python w162_enctune.py export --name hmr2_tuned_s0 --split ...          GPU: tuned tokens on the common 16 x 12 x 384 grid

The start point is the finished frozen-encoder arm, so "before" and "after" share decoder, data, windows and readouts.  The exported tokens
have the format of every other encoder; evaluation code does not change.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w162_data as D  # noqa: E402
import w162_feat as FE  # noqa: E402
import w162_train as T  # noqa: E402
from w162_model import MRD  # noqa: E402

W2, CUT = D.W2, 24
RAW = "hmr2_b24"


def backbone(dev):
    return FE.HMR2(torch, dev).net.backbone


def cmd_cache(a):
    dev = torch.device("cuda")
    bb = backbone(dev)
    mean, std = (torch.tensor(v, device=dev)[:, None, None] for v in ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    from concurrent.futures import ThreadPoolExecutor
    out = D.FEAT / RAW / a.split
    out.mkdir(parents=True, exist_ok=True)
    t0, n = time.time(), 0
    with torch.no_grad(), ThreadPoolExecutor(6) as ex:
        for fn in FE.tracks(a.split):
            f = out / f"{fn.stem}.npy"
            if f.exists():
                continue
            tr = FE.Track(fn)
            buf = np.zeros((len(tr), 192, 1280), np.float16)
            for i in range(0, len(tr), 48):
                ii = range(i, min(i + 48, len(tr)))
                x = torch.from_numpy(np.stack(list(ex.map(lambda j: tr.image(j, FE.HMR2.hw), ii)))).to(dev).permute(0, 3, 1, 2).float()
                x, _ = bb.patch_embed(((x / 255 - mean) / std).half())
                x = x + bb.pos_embed[:, 1:] + bb.pos_embed[:, :1]
                for blk in bb.blocks[:CUT]:
                    x = blk(x)
                buf[i:i + len(x)] = x.cpu().numpy()
            np.save(f, buf)
            n += len(tr)
            print(a.split, fn.stem, len(tr), f"{n / (time.time() - t0):.0f}/s", flush=True)


class Tuned(nn.Module):
    """Tail of the encoder + projection (starts as the PCA of the frozen arm) + decoder."""

    def __init__(self, init, dev):
        super().__init__()
        bb = backbone(dev)
        self.tail = nn.ModuleList([b.float() for b in bb.blocks[CUT:]])
        self.norm = bb.last_norm.float()
        z = np.load(FE.pca_path("hmr2", None))
        self.proj = nn.Linear(1280, FE.DIM)
        with torch.no_grad():
            V = torch.from_numpy(z["V"]) / float(z["scale"])
            self.proj.weight.copy_(V.T)
            self.proj.bias.copy_(-(torch.from_numpy(z["mean"]) @ V))
        ck = torch.load(W2 / "ckpt" / f"{init}_best.pt", map_location="cpu", weights_only=False)
        self.dec = MRD(ck["evidence"], drop=0.1)
        self.dec.load_state_dict(ck["model"])
        self.evid, self.kw = ck["evidence"], ck["kw"]
        self.to(dev)

    def encode(self, x):
        """(n,192,1280) tokens after block 24 -> (n,192,384)"""
        for b in self.tail:
            x = cp.checkpoint(b, x, use_reentrant=False) if self.training and torch.is_grad_enabled() else b(x)
        return self.proj(self.norm(x))

    def forward(self, b):
        """b["tok"] (B,F,192,1280) belongs to the frames b["sel"] (B,F); the other frames of the window carry no evidence."""
        t, T_ = b["tok"], b["tmask"].shape[1]
        z = self.encode(t.flatten(0, 1).float()).view(t.shape[0], t.shape[1], 192, -1)
        ix = b["sel"][..., None, None].expand(-1, -1, 192, z.shape[-1])
        full = torch.zeros((t.shape[0], T_, 192, z.shape[-1]), dtype=z.dtype, device=z.device).scatter(1, ix, z)
        use = torch.zeros_like(b["use_tok"]).scatter(1, b["sel"], True) & b["use_tok"]
        return self.dec(dict(b, tok=full, use_tok=use))


class Subset(torch.utils.data.IterableDataset):
    """The batches of w162_train.Stream with image tokens on F of the 48 frames of each window: neighbouring frames show almost the same picture,
    so the encoder sees more windows for the same compute."""

    def __init__(self, st, frames):
        self.st, self.F = st, frames

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.st.seed, 0 if wi is None else wi.id, 163])
        for b in self.st:
            B, T_ = b["tok"].shape[:2]
            n = b["tmask"].sum(1).numpy()
            sel = np.stack([np.sort(rng.permutation(int(max(m, self.F)))[: self.F]) for m in n]) if self.F < T_ else np.tile(np.arange(T_), (B, 1))
            sel = torch.from_numpy(sel.astype(np.int64))
            b["tok"], b["sel"] = b["tok"][torch.arange(B)[:, None], sel], sel
            yield b


@torch.no_grad()
def encode_split(net, va, dev):
    """Tokens of the current encoder for every track of a dataset, kept in memory in the format of the frozen features."""
    for t in va.tr:
        f = np.load(D.FEAT / RAW / t.split / f"{t.name}.npy", mmap_mode="r")
        out = np.zeros((len(f), 192, FE.DIM), np.float16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(f), 192):
                out[i:i + 192] = net.encode(torch.from_numpy(np.asarray(f[i:i + 192])).to(dev).float()).float().cpu().numpy()
        va.feat[("tok", t.split, t.name)] = out


def windows(split_items, kw, train, scale=None, seed=0):
    k = dict(kw, tok=RAW)
    return D.Windows(split_items, train=train, seed=seed, wham_scale=scale, **k)


def cmd_train(a):
    dev = torch.device("cuda")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    net = Tuned(a.init, dev)
    ema = Tuned(a.init, dev).eval()
    wc = json.loads((W2 / "results/whamcheck.json").read_text())
    scale = wc["error_scale_per_joint"] if wc["scale_train_errors"] else None
    items = [("train", None)] + ([("validation", sorted(set(C.VAL_FIT) - set(C.GT_CORRUPT)))] if a.fit == "final" else [])
    ds = windows(items, net.kw, True, scale, a.seed)
    va = windows([("validation", T.VAL_ALL if a.fit == "train" else C.VAL_SELECT)], net.kw, False)
    hp = D.HP3D(tok=RAW, smpl=net.kw.get("smpl", False), kp="kp" in net.evid)
    st = Subset(T.Stream(ds, hp, a.batch, 0.25, a.seed + 7), a.frames)
    dl = iter(torch.utils.data.DataLoader(st, batch_size=None, num_workers=a.workers, prefetch_factor=2, pin_memory=True, persistent_workers=True))
    enc = list(net.tail.parameters()) + list(net.norm.parameters())
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr_enc, "weight_decay": 0.05}, {"params": net.proj.parameters(), "lr": a.lr_dec, "weight_decay": 0.0},
                             {"params": net.dec.parameters(), "lr": a.lr_dec, "weight_decay": 0.05}], betas=(0.9, 0.98), fused=True)
    base = [g["lr"] for g in opt.param_groups]
    name = f"{a.init}_tuned{a.tag}"
    log = open(W2 / "ckpt" / f"{name}.jsonl", "w")

    def put(**x):
        log.write(json.dumps(x) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in x.items() if k != "val"} | ({"val": {m: {q: r[q] for q in ("mpjpe", "hand", "root_deg", "hand_change")} for m, r in x["val"].items()}} if "val" in x else {})), flush=True)
    put(event="start", args=vars(a), windows=len(ds), windows_3dhp=len(hp), encoder_params=sum(p.numel() for p in enc))
    modes = list(T.EVAL_MODES)

    def check():
        ema.eval()
        encode_split(ema, va, dev)
        return T.evaluate(ema.dec, va, dev, modes)
    val = check()
    best = val["evidence_only"]["mpjpe"] + val["wham+evidence"]["mpjpe"]
    put(step=0, val=val, score=round(best, 3))
    best_step, step, t0, acc = 0, 0, time.time(), {}
    while True:
        for g, l0 in zip(opt.param_groups, base):
            g["lr"] = l0 * min(1, (step + 1) / 300)
        net.train()
        for _ in range(a.accum):
            b = T.to_dev(next(dl), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = net(b)
            L = T.losses(o, b)
            (sum(T.W_LOSS[q] * v for q, v in L.items()) / a.accum).backward()
            for q, v in L.items():
                acc[q] = acc.get(q, 0.0) + v.detach() / a.accum
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not torch.isfinite(gn):
            raise SystemExit(f"non-finite gradient at step {step}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        d = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for p, q in zip(ema.parameters(), net.parameters()):
                p.lerp_(q, 1 - d)
        if step % a.eval_every == 0:
            val = check()
            s = val["evidence_only"]["mpjpe"] + val["wham+evidence"]["mpjpe"]
            put(step=step, minutes=round((time.time() - t0) / 60, 1), loss={q: round(float(v) / a.eval_every, 4) for q, v in acc.items()}, val=val, score=round(s, 3), mem_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
            acc = {}
            if s < best - 1e-3:
                best, best_step = s, step
                torch.save({"enc": {k: v for k, v in ema.state_dict().items() if not k.startswith("dec.")}, "step": step, "args": vars(a)}, W2 / "ckpt" / f"{name}_encoder.pt")
                torch.save({"model": ema.dec.state_dict(), "step": step, "args": vars(a), "evidence": net.evid, "kw": dict(net.kw, tok=f"hmr2_tuned{a.tag}"), "val": val}, W2 / "ckpt" / f"{name}_best.pt")
            if (a.steps and step >= a.steps) or (not a.steps and step >= a.min_steps and step - best_step >= max(1000, step // 4)):
                break
    put(event="done", step=step, best=best, best_step=best_step, minutes=round((time.time() - t0) / 60, 1))


def cmd_export(a):
    dev = torch.device("cuda")
    net = Tuned(a.init, dev).eval()
    ck = torch.load(W2 / "ckpt" / f"{a.init}_tuned{a.tag}_encoder.pt", map_location="cpu", weights_only=False)
    miss = net.load_state_dict(ck["enc"], strict=False)
    assert not miss.unexpected_keys and all(k.startswith("dec.") for k in miss.missing_keys)
    for sp in a.split.split(","):
        out = D.FEAT / f"hmr2_tuned{a.tag}" / sp
        out.mkdir(parents=True, exist_ok=True)
        for f in sorted((D.FEAT / RAW / sp).glob("*.npy")):
            x = np.load(f, mmap_mode="r")
            y = np.zeros((len(x), 192, FE.DIM), np.float16)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for i in range(0, len(x), 96):
                    y[i:i + 96] = net.encode(torch.from_numpy(np.asarray(x[i:i + 96])).to(dev).float()).float().cpu().numpy()
            np.save(out / f.name, y)
        print("exported", sp, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("cache")
    p.add_argument("--split", required=True)
    p = sub.add_parser("train")
    p.add_argument("--init", required=True)
    p.add_argument("--fit", choices=("train", "final"), default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--frames", type=int, default=12, help="frames of a window that carry image tokens in training; all 48 in evaluation")
    p.add_argument("--lr-enc", type=float, default=2e-5)
    p.add_argument("--lr-dec", type=float, default=1e-4)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--min-steps", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--tag", default="")
    p = sub.add_parser("export")
    p.add_argument("--init", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--tag", default="")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
