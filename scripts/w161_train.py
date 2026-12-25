"""W161 training (declaration training_protocol): pretraining on AMASS synthetic windows, fine-tuning with the per-batch
mix 0.5 AMASS synthetic / 0.25 3DPW TRAIN / 0.25 VAL_FIT.  Fixed step counts, final checkpoint, no selection.

    python w161_train.py throughput [--mix]                      (Stage-1 throughput, no metric viewed)
    python w161_train.py pretrain   --seed 0 --steps N    (all arms on shared batches)
    python w161_train.py finetune   --seed 0 --steps 6000  (from ckpt/pretrain_<arm>_s<seed>.pt)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
from w161_model import RGM, CLS_HAND, CLS_REF  # noqa: E402

LW = {"geo": 1.0, "fk": 2.0, "lm": 2.0, "vel": 5.0, "rel": 1.0, "phase": 0.5, "relspace": 2.0, "vis": 0.2, "nll": 0.1}
POSE_J = list(range(22))                                     # hand joints 22/23 are identity (flat hands)
REF_LM = {"face": ("lm", 0), "head": ("lm", 1), "neck": ("j", 12), "chest": ("j", 9)}
REF_FRAME = {"face": 15, "head": 15, "neck": 9, "own_shoulder": 9, "other_shoulder": 9, "chest": 9, "other_hand": 9}


def ref_point(P, LM, h, r):
    if r in REF_LM:
        kind, i = REF_LM[r]
        return LM[:, :, i] if kind == "lm" else P[:, :, i]
    if r == "own_shoulder":
        return P[:, :, 16 if h == "L" else 17]
    if r == "other_shoulder":
        return P[:, :, 17 if h == "L" else 16]
    return LM[:, :, 3 if h == "L" else 2]                     # other hand centre


def hand_lm(LM, h):
    return LM[:, :, 2 if h == "L" else 3]


def focal_bce(logit, target, gamma=2.0):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    return ce * (1 - pt) ** gamma


def masked_mean(x, m):
    while m.dim() < x.dim():
        m = m.unsqueeze(-1)
    m = m.expand_as(x)
    return (x * m).sum() / m.sum().clamp(min=1.0)


def pose_losses(out, b):
    v = b["valid"]
    Rg = G.t_rot6d_to_R(b["gt6d"])
    R = out["R"]
    geo = G.t_geodesic(R[:, :, POSE_J], Rg[:, :, POSE_J])
    L = {"geo": masked_mean(geo, v)}
    P, Gm = G.t_fk_local(R, b["jrest_init"])
    LM = G.t_landmarks(Gm, P, b["jrest_init"], b["lmv_init"], b["lmw_init"])
    L["fk"] = masked_mean((P[:, :, 1:] - b["gtpos"][:, :, 1:]).abs().sum(-1), v)
    L["lm"] = masked_mean((LM - b["gtlm"]).abs().sum(-1), v)
    vv = v[:, 1:] * v[:, :-1]
    dP, dG = P[:, 1:] - P[:, :-1], b["gtpos"][:, 1:] - b["gtpos"][:, :-1]
    dL, dGl = LM[:, 1:] - LM[:, :-1], b["gtlm"][:, 1:] - b["gtlm"][:, :-1]
    L["vel"] = masked_mean((dP - dG).abs().sum(-1), vv) + masked_mean((dL - dGl).abs().sum(-1), vv)
    # relation-space L1: hand centre relative to the active reference, in the reference frame, weighted by GT coupling
    Pg, Gg = G.t_fk_local(Rg, b["jrest_gt"])
    rs, wsum = 0.0, 0.0
    for ci, (h, r) in enumerate(zip(CLS_HAND, CLS_REF)):
        w = b["active"][:, :, ci] * v
        if w.sum() < 1:
            continue
        fr = REF_FRAME[r]
        e_p = torch.einsum("btji,btj->bti", Gm[:, :, fr], hand_lm(LM, h) - ref_point(P, LM, h, r))
        e_g = torch.einsum("btji,btj->bti", Gg[:, :, fr], hand_lm(b["gtlm"], h) - ref_point(b["gtpos"], b["gtlm"], h, r))
        rs = rs + ((e_p - e_g).abs().sum(-1) * w).sum()
        wsum = wsum + w.sum()
    L["relspace"] = rs / wsum if wsum else torch.zeros((), device=v.device)
    L["nll"] = masked_mean(geo.detach() * torch.exp(-out["logscale"][:, :, POSE_J]) + out["logscale"][:, :, POSE_J], v)
    return L


def rel_losses(out, b):
    v = b["valid"]
    L = {"rel": masked_mean(focal_bce(out["rel_logit"], b["active"]), v)}
    L["phase"] = masked_mean(F.cross_entropy(out["phase_logit"].flatten(0, 2), b["phase"].flatten(), reduction="none").view_as(b["active"]), v)
    if "vis" in out:
        pres = b["ev"][..., 8]
        L["vis"] = masked_mean(F.cross_entropy(out["vis"].flatten(0, 2), b["vis"].long().flatten(), reduction="none").view_as(pres), v)
    return L


def total_loss(model, out, b):
    L = pose_losses(out, b)
    L.update(rel_losses(out, b))
    if model.arm == "FULL":
        Lu = rel_losses(out["pass_u"], b)
        for k, x in Lu.items():
            L[k] = L[k] + x
    tot = sum(LW[k] * x for k, x in L.items())
    return tot, {k: float(x.detach()) if torch.is_tensor(x) else float(x) for k, x in L.items()}


# ------------------------------------------------------------------------------------------- data loaders ------
def make_loader(ds, seed, batch, workers):
    from w161_synth import TorchSet
    return torch.utils.data.DataLoader(TorchSet(ds, seed), batch_size=batch, num_workers=workers, persistent_workers=workers > 0,
                                       prefetch_factor=4 if workers else None, pin_memory=True)


def engine(args):
    from w161_synth import Engine
    gates = C.W / "gates/G0.4_depth.json"
    use_depth = json.loads(gates.read_text())["G0.4_pass"] if gates.exists() else False
    return Engine(use_depth=use_depth and not args.no_depth)


def to_dev(b, dev):
    return {k: (v.to(dev, non_blocking=True).float() if v.dtype == torch.float64 else v.to(dev, non_blocking=True)) for k, v in b.items()}


def cat(bs):
    return {k: torch.cat([b[k] for b in bs], 0) for k in bs[0]}


def lr_at(step, steps, base, warm=500):
    if step < warm:
        return base * (step + 1) / warm
    q = (step - warm) / max(steps - warm, 1)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * q)))


def run(args, phase):
    """Trains every arm of ``args.arm`` for one seed in one process.  All arms see the same batches (the sampling seed never
    depended on the arm); each arm has its own model, optimizer and generator, so the result equals separate runs."""
    from w161_synth import AmassSynth, Real3DPW
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    E = engine(args)
    out_dir = C.W / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = {}
    for arm in args.arm:
        torch.manual_seed(args.seed)
        model = RGM(arm).to(dev)
        model.ckpt = True
        tag = f"{phase}_{arm}_s{args.seed}"
        if (out_dir / f"{tag}.pt").exists():
            raise SystemExit(f"{out_dir / tag}.pt exists; trained checkpoints are never overwritten")
        if phase == "finetune" or args.init:
            ck = torch.load((C.W / args.init if args.init else out_dir) / f"pretrain_{arm}_s{args.seed}.pt", map_location=dev)
            assert ck["arm"] == arm and ck["seed"] == args.seed and ck["use_depth"] == E.use_depth
            model.load_state_dict(ck["model"])
        gen = torch.Generator(device=dev)
        gen.manual_seed(args.seed)
        arms[arm] = {"model": model, "opt": torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01), "gen": gen,
                     "tag": tag, "log": open(out_dir / f"{tag}.log.jsonl", "w")}
    B = args.batch
    seed = args.seed * 7919 + (0 if phase == "pretrain" else 104729)
    if phase == "pretrain" or (phase == "throughput" and not args.mix):
        loaders = [make_loader(AmassSynth("train", E), seed, B, args.workers)]
    else:
        loaders = [make_loader(AmassSynth("train", E), seed, B // 2, args.workers // 2),
                   make_loader(Real3DPW("train", sorted({f.stem.split("__a")[0] for f in (C.W / "store/train").glob("*.npz")}), E, False),
                               seed + 1, B // 4, args.workers // 4),
                   make_loader(Real3DPW("validation", C.VAL_FIT, E, True), seed + 2, B // 4, args.workers // 4)]
    its = [iter(l) for l in loaders]

    def save(name, steps):
        for arm, A in arms.items():
            torch.save({"model": A["model"].state_dict(), "arm": arm, "seed": args.seed, "phase": phase, "steps": steps,
                        "use_depth": E.use_depth, "loss_weights": LW, "init": args.init}, out_dir / f"{A['tag']}{name}.pt")
    t0 = time.time()
    wait = 0.0
    for step in range(args.steps):
        tw = time.time()
        b = to_dev(cat([next(it) for it in its]), dev)
        wait += time.time() - tw
        for arm, A in arms.items():
            ta = time.time()
            model, opt = A["model"], A["opt"]
            for g in opt.param_groups:
                g["lr"] = lr_at(step, args.steps, args.lr)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_mixed(b, gen=A["gen"]) if arm == "FULL" else model(b)
            loss, parts = total_loss(model, out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                raise RuntimeError(f"non-finite gradient: {arm} step {step}")
            opt.step()
            if phase == "throughput":
                torch.cuda.synchronize()
                print(step, arm, "gpu_s", round(time.time() - ta, 3), "loader_wait_total", round(wait, 1), flush=True)
            if step % 50 == 0 or step == args.steps - 1:
                rec = {"arm": arm, "step": step, "loss": float(loss.detach()), "gn": float(gn), "lr": opt.param_groups[0]["lr"],
                       "elapsed": time.time() - t0, "s_per_step": (time.time() - t0) / (step + 1), "loader_wait_s": wait, **parts}
                A["log"].write(json.dumps(rec) + "\n")
                A["log"].flush()
                print(json.dumps({k: (round(x, 4) if isinstance(x, float) else x) for k, x in rec.items()}), flush=True)
            del out, loss, parts                                      # free this arm's graph before the next arm
        if args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
            save(f"_step{step + 1}", step + 1)
    if phase == "throughput":
        print("peak_gib", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), flush=True)
    else:
        save("", args.steps)
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("throughput", "pretrain", "finetune"))
    ap.add_argument("--arm", nargs="+", default=["M0", "NOR", "FULL"], choices=("M0", "NOR", "FULL"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--mix", action="store_true", help="throughput on the fine-tuning mix")
    ap.add_argument("--no-depth", action="store_true")
    ap.add_argument("--out", default="ckpt", help="output directory under the workspace")
    ap.add_argument("--init", default="", help="directory under the workspace whose pretrain_<arm>_s<seed>.pt initialises the run")
    ap.add_argument("--save-every", type=int, default=0, help="extra checkpoints, used only for the learning-curve report")
    a = ap.parse_args()
    dt = run(a, a.phase)
    print("seconds", round(dt, 1))


if __name__ == "__main__":
    main()
