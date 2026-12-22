"""W156 Stage 1 (Qwen container, vislab70 RTX 3080 Ti device 1 only): F2 orientation capability.

Sources (one person crop per frame; the W153 static joint-list prompt; nothing else is an input)
  A       frozen vision-encoder tokens, 256 px (64 tokens)                 TRAIN/VAL/FRESH: W155 cache; HIST_DEV: W156
  B24     frozen Qwen3-VL-8B joint-marker hidden states, layer 24, 256 px  "
  C24     same + W154 LoRA step 1000 (frozen), layer 24, 256 px            "
  A512p   vision tokens from the 512 px crop of the same bbox, 2x2-pooled to 64 tokens (same decoder as A)
  B24_512 layer-24 joint-marker states from the 512 px crop
Commands
  extract   hist (HIST_DEV planned frames, base + LoRA, W155 batching) / mirror (VAL + EVAL_FRESH horizontally
            flipped crops, base + LoRA) / hr (512 px, base only, all planned frames) / check (W155 identity)
  train     orientation heads (same FrameEnc as W155 + mean pool + MLP; 8-bin upper / lower facing + sin/cos yaw, pitch,
            twist regression) per source; TRAIN_ADAPT only; checkpoint by VAL_SELECT mean bin accuracy
  native    W154-style letter scoring of the upper-body facing question, frozen and W154 LoRA
Outputs stay private on vislab70.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import w152_geometry as G
import w153_model as M153
import w155_latent as L155
import w156_semantics as SEM

D = M153.D
PLAN = Path("/w153/samples.json")
W155C = Path("/w155/cache")
C256 = Path("/w/cache")
C512 = Path("/w/cache512")
CMIR = Path("/w/cache_mirror")
SOURCES = ("A", "B24", "C24", "A512p", "B24_512")
MIRROR_SOURCES = ("A", "B24", "C24")


def host(root):
    return root.replace("/ssd/nd/animcv-w152", "/w152")


def plan(roles):
    return [x for x in json.loads(PLAN.read_text())["pairs"] if x["role"] in roles]


def crops_of(x):
    return np.load(Path(host(x["root"])) / f"{x['pair']}.npz")["crop"]


def run(vlm, frames, batch=16, pool=False):
    H, V = [], []
    for s in range(0, len(frames), batch):
        hh, vv, _ = vlm.forward([[f] for f in frames[s:s + batch]], "static", layers=(24,))
        if pool:
            n = vv.shape[1]
            g = int(round(n ** 0.5))
            assert g * g == n and g % 2 == 0, n
            vv = vv.view(len(vv), g // 2, 2, g // 2, 2, -1).mean((2, 4)).reshape(len(vv), (g // 2) ** 2, -1)
        H.append(hh[:, 0].cpu().half().numpy())
        V.append(vv.cpu().half().numpy())
    return np.concatenate(H), np.concatenate(V)


def cmd_extract(a):
    t0 = time.monotonic()
    rep = {"part": a.part}
    vlm = M153.VLM()
    vlm.model.eval()
    d0 = M153.base_digest(vlm.model)
    if a.part == "check":
        x = plan(("VAL_SELECT",))[0]
        cr = crops_of(x)
        h, v = run(vlm, [cr[t] for t in x["static"][:16]])
        z = np.load(W155C / f"base__{x['pair']}.npz")
        rep["vs_w155"] = {"hid_rel": float(np.linalg.norm(h.astype(np.float32) - z["hid"][:16, 0].astype(np.float32)) / np.linalg.norm(z["hid"][:16, 0].astype(np.float32))),
                          "vis_rel": float(np.linalg.norm(v.astype(np.float32) - z["vis"][:16].astype(np.float32)) / np.linalg.norm(z["vis"][:16].astype(np.float32)))}
        vlm.processor.image_processor.size = {"shortest_edge": 512 * 512, "longest_edge": 512 * 512}
        c5 = np.load(f"/w/crops512/{x['pair']}.npz")["crop"]
        h5, v5 = run(vlm, list(c5[:4]), pool=True)
        rep["hr_tokens_pooled"] = int(v5.shape[1])
        t1 = time.monotonic()
        run(vlm, list(c5[:16]), pool=True)
        rep["hr_s_per_frame"] = (time.monotonic() - t1) / 16
    elif a.part in ("hist", "mirror"):
        roles = ("HIST_DEV",) if a.part == "hist" else ("VAL_SELECT", "EVAL_FRESH")
        out = C256 if a.part == "hist" else CMIR
        out.mkdir(parents=True, exist_ok=True)
        todo = plan(roles)
        n = 0
        for tag in ("base", "ft"):
            if tag == "ft":
                _, rep["lora_step"] = L155.add_w154_lora(vlm)
            for x in todo:
                f = out / f"{tag}__{x['pair']}.npz"
                if f.exists():
                    continue
                cr = crops_of(x)
                frs = [cr[t][:, ::-1].copy() if a.part == "mirror" else cr[t] for t in x["static"]]
                h, v = run(vlm, frs)
                np.savez(f, t=np.array(x["static"]), hid=h, **({"vis": v} if tag == "base" else {}))
                n += len(frs)
                print(a.part, tag, x["pair"], f"{time.monotonic() - t0:.0f}s", flush=True)
        rep["frames_x_passes"] = n
    elif a.part == "hr":
        vlm.processor.image_processor.size = {"shortest_edge": 512 * 512, "longest_edge": 512 * 512}
        C512.mkdir(parents=True, exist_ok=True)
        n = 0
        for x in plan(tuple(a.roles.split(","))):
            f = C512 / f"base__{x['pair']}.npz"
            if f.exists():
                continue
            z = np.load(f"/w/crops512/{x['pair']}.npz")
            assert list(z["t"]) == list(x["static"])
            h, v = run(vlm, list(z["crop"]), pool=True)
            np.savez(f, t=z["t"], hid=h, vis=v)
            n += len(z["t"])
            print("hr", x["pair"], f"{time.monotonic() - t0:.0f}s", flush=True)
        rep["frames"] = n
    rep.update({"base_digest_unchanged": d0 == M153.base_digest(vlm.model), "wall_s": time.monotonic() - t0, "memory": M153.gpu_mem()})
    p = Path(f"/w/extract_{a.part}.json")
    p.write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep))


# ------------------------------------------------------------------------------------------- features ---
def source_file(s, x):
    """-> (npz path, key, layer slice) for source s and plan pair x."""
    hist = x["role"] == "HIST_DEV"
    if s in ("A512p", "B24_512"):
        return C512 / f"base__{x['pair']}.npz", ("vis" if s == "A512p" else "hid"), None
    tag = "ft" if s == "C24" else "base"
    key = "vis" if s == "A" else "hid"
    if hist:
        return C256 / f"{tag}__{x['pair']}.npz", key, None
    return W155C / f"{tag}__{x['pair']}.npz", key, (0 if key == "hid" else None)


def load_source(s, xs, mirror=False):
    feats = {}
    for x in xs:
        if mirror:
            z = np.load(CMIR / f"{'ft' if s == 'C24' else 'base'}__{x['pair']}.npz")
            arr = z["vis" if s == "A" else "hid"]
        else:
            p, k, li = source_file(s, x)
            z = np.load(p)
            arr = z[k] if li is None else np.ascontiguousarray(z[k][:, li])
        feats[x["pair"]] = ({int(t): i for i, t in enumerate(z["t"])}, arr)
    return feats


def blank_feature(s):
    if s in ("A512p", "B24_512"):
        return None
    z = np.load(W155C / f"{'ft' if s == 'C24' else 'base'}__BLANK.npz")
    return z["vis"][0] if s == "A" else z["hid"][0, 0]


class Targets:
    def __init__(self):
        self.c = {}

    def get(self, x):
        if x["pair"] not in self.c:
            z = np.load(Path(host(x["root"])) / f"{x['pair']}.npz")
            Pg = G.fk_rr(z["ref_local"], z["ref_rest"])
            o = SEM.orientation(Pg)
            self.c[x["pair"]] = {k: np.asarray(v, np.float32) for k, v in o.items()}
        return self.c[x["pair"]]


def target_batch(T, rows):
    o = {k: np.array([T.get(x)[k][t] for x, t in rows]) for k in ("yaw_upper", "yaw_lower", "pitch", "twist")}
    yu, yl = np.deg2rad(o["yaw_upper"]), np.deg2rad(o["yaw_lower"])
    reg = np.stack([np.sin(yu), np.cos(yu), np.sin(yl), np.cos(yl), o["pitch"] / 45.0, o["twist"] / 45.0], -1)
    return {"bu": torch.as_tensor(SEM.yaw_bin(o["yaw_upper"]), device="cuda"),
            "bl": torch.as_tensor(SEM.yaw_bin(o["yaw_lower"]), device="cuda"),
            "reg": torch.as_tensor(reg, dtype=torch.float32, device="cuda")}


class Orient(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.enc = L155.FrameEnc("A" if src.startswith("A") else "B24")
        self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D), nn.GELU(), nn.Linear(D, 8 + 8 + 6))

    def forward(self, x):
        z = self.mlp(self.enc(x).mean(1))
        return {"lu": z[:, :8], "ll": z[:, 8:16], "reg": z[:, 16:]}


def orient_loss(o, y):
    ce = F.cross_entropy(o["lu"], y["bu"]) + F.cross_entropy(o["ll"], y["bl"])
    reg = (o["reg"] - y["reg"]).abs().mean() * 2
    return ce + reg, {"ce": float(ce), "reg": float(reg)}


def decode(o):
    r = o["reg"].float().cpu().numpy()
    return {"yaw_upper": np.rad2deg(np.arctan2(r[:, 0], r[:, 1])), "yaw_lower": np.rad2deg(np.arctan2(r[:, 2], r[:, 3])),
            "pitch": r[:, 4] * 45.0, "twist": r[:, 5] * 45.0,
            "pu": F.softmax(o["lu"].float(), -1).cpu().numpy(), "pl": F.softmax(o["ll"].float(), -1).cpu().numpy()}


def bin_acc(net, Fe, T, rows):
    net.eval()
    ok = []
    with torch.no_grad():
        for s in range(0, len(rows), 256):
            r = rows[s:s + 256]
            X = torch.as_tensor(np.stack([Fe[x["pair"]][1][Fe[x["pair"]][0][t]] for x, t in r]), device="cuda")
            o = decode(net(X))
            y = target_batch(T, r)
            ok.append(0.5 * ((SEM.yaw_bin(o["yaw_upper"]) == y["bu"].cpu().numpy()).astype(float)
                             + (SEM.yaw_bin(o["yaw_lower"]) == y["bl"].cpu().numpy()).astype(float)))
    net.train()
    return float(np.concatenate(ok).mean())


def fit(src, Fe, T, rows_tr, rows_va, steps, seed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Orient(src).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = L155.schedule(opt, steps)
    marks = {int(round(steps * f)) for f in (0.25, 0.5, 0.75, 1.0)}
    best, ck = None, {}
    for step in range(1, steps + 1):
        r = [rows_tr[i] for i in rng.integers(len(rows_tr), size=64)]
        X = torch.as_tensor(np.stack([Fe[x["pair"]][1][Fe[x["pair"]][0][t]] for x, t in r]), device="cuda")
        loss, parts = orient_loss(net(X), target_batch(T, r))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            log.append({"model": f"O_{src}", "step": step, "loss": float(loss), **parts})
        if step in marks:
            v = bin_acc(net, Fe, T, rows_va)
            ck[step] = v
            if best is None or v > best[1]:
                best = (step, v, {k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[2])
    info = {"checkpoint_val_bin_acc": ck, "selected_step": best[0], "params": L155.n_params(net),
            "train_bin_acc": bin_acc(net, Fe, T, rows_tr[::4])}
    net.eval()                                   # bin_acc() leaves the net in train mode
    return net, info


def predict(net, Fe, xs, blank=None):
    net.eval()                                   # dropout off (the first Stage-1 run predicted in train mode)
    out = {k: [] for k in ("yaw_upper", "yaw_lower", "pitch", "twist", "pu", "pl")}
    pairs, ts = [], []
    with torch.no_grad():
        for x in xs:
            if x["pair"] not in Fe:
                continue
            idx, arr = Fe[x["pair"]]
            fr = sorted(idx)
            for s in range(0, len(fr), 256):
                o = decode(net(torch.as_tensor(arr[[idx[t] for t in fr[s:s + 256]]], device="cuda")))
                for k in out:
                    out[k].append(o[k])
            pairs += [x["pair"]] * len(fr)
            ts += fr
        res = {k: np.concatenate(v) for k, v in out.items()}
        if blank is not None:
            o = decode(net(torch.as_tensor(blank[None], device="cuda")))
            res.update({f"blank_{k}": v for k, v in o.items()})
    return dict(pair=np.array(pairs), t=np.array(ts), **res)


def cmd_train(a):
    t0 = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = Targets()
    tr, va = plan(("TRAIN_ADAPT",)), plan(("VAL_SELECT",))
    ev = plan(("VAL_SELECT", "EVAL_FRESH", "HIST_DEV"))
    rows_tr = [(x, t) for x in tr for t in x["static"]]
    rows_va = [(x, t) for x in va for t in x["static"]]
    rep, log = {"steps": a.steps, "seed": 156, "train_rows": len(rows_tr), "val_rows": len(rows_va)}, []
    for s in a.sources.split(","):
        ts = time.monotonic()
        Fe = load_source(s, tr + ev)
        net, info = fit(s, Fe, T, rows_tr, rows_va, a.steps, 156, log)
        np.savez(out / f"pred__{s}.npz", **predict(net, Fe, ev, blank_feature(s)))
        np.savez(out / f"predtrain__{s}.npz", **predict(net, Fe, tr))
        if s in MIRROR_SOURCES and CMIR.exists():
            Fm = load_source(s, plan(("VAL_SELECT", "EVAL_FRESH")), mirror=True)
            np.savez(out / f"predmirror__{s}.npz", **predict(net, Fm, plan(("VAL_SELECT", "EVAL_FRESH"))))
        torch.save(net.state_dict(), out / f"O_{s}.pt")
        info["seconds"] = time.monotonic() - ts
        rep[s] = info
        print(s, info, flush=True)
        del Fe
    rep.update({"log": log, "wall_s": time.monotonic() - t0, "memory": M153.gpu_mem()})
    (out / f"train_{a.sources.replace(',', '-')}.json").write_text(json.dumps(rep, indent=1) + "\n")


def cmd_repredict(a):
    """Re-predict the saved Stage-1 heads in eval mode (no training, no selection change: checkpoint selection always ran
    in eval mode).  The first run's predictions were made with head dropout active; they are kept under <out>/train_mode/."""
    t0 = time.monotonic()
    out = Path(a.out)
    keep = out / "train_mode"
    keep.mkdir(exist_ok=True)
    tr = plan(("TRAIN_ADAPT",))
    ev = plan(("VAL_SELECT", "EVAL_FRESH", "HIST_DEV"))
    mv = plan(("VAL_SELECT", "EVAL_FRESH"))
    rep = {"sources": {}}
    for s in a.sources.split(","):
        net = Orient(s).cuda()
        net.load_state_dict(torch.load(out / f"O_{s}.pt", map_location="cuda"))
        Fe = load_source(s, tr + ev)
        files = {f"pred__{s}.npz": (Fe, ev, blank_feature(s)), f"predtrain__{s}.npz": (Fe, tr, None)}
        if s in MIRROR_SOURCES:
            files[f"predmirror__{s}.npz"] = (load_source(s, mv, mirror=True), mv, None)
        for f, (F_, xs, bl) in files.items():
            if (out / f).exists() and not (keep / f).exists():
                (out / f).rename(keep / f)
            np.savez(out / f, **predict(net, F_, xs, bl))
        z0, z1 = np.load(keep / f"pred__{s}.npz"), np.load(out / f"pred__{s}.npz")
        assert (z0["pair"] == z1["pair"]).all() and (z0["t"] == z1["t"]).all()
        d = np.abs((z0["yaw_upper"] - z1["yaw_upper"] + 180) % 360 - 180)
        rep["sources"][s] = {"train_mode_vs_eval_yaw_upper_abs_diff_mean": float(d.mean()), "max": float(d.max())}
        print(s, rep["sources"][s], flush=True)
        del Fe
    rep["wall_s"] = time.monotonic() - t0
    (out / "repredict.json").write_text(json.dumps(rep, indent=1) + "\n")


def cmd_native(a):
    import w154_model as M154
    M154.host_to_container = lambda root: root.replace("/ssd/nd/animcv-w152", "/w152")
    t0 = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    N = M154.Native()
    tok = N.processor.tokenizer
    N.letter_ids = [tok.convert_tokens_to_ids(c) for c in "ABCDEFGH"]
    rep = {"letter_single_token": all(len(tok.encode(c, add_special_tokens=False)) == 1 for c in "ABCDEFGH")}
    d0 = M153.base_digest(N.model)
    items = json.loads(Path(a.items).read_text())
    for tag in ("frozen", "ft"):
        if tag == "ft":
            M154.load_lora(N, L155.LORA_CKPT)
        t = time.monotonic()
        sc = N.score(items)
        (out / f"orient__{tag}.scores.json").write_text(json.dumps(sc) + "\n")
        rep[tag] = {"items": len(items), "seconds": time.monotonic() - t, "top_is_letter": float(np.mean([s["top_is_letter"] for s in sc]))}
        if tag == "frozen":
            rep["base_digest_unchanged_frozen_pass"] = d0 == M153.base_digest(N.model)
        print(tag, rep[tag], flush=True)
    rep["wall_s"] = time.monotonic() - t0
    rep["memory"] = M153.gpu_mem()
    (out / "native.json").write_text(json.dumps(rep, indent=1) + "\n")


# ------------------------------------------------------------------------------------------- stage 2 ---
LORA_LAYERS = 24          # declared: LoRA q/v r16 on language-model layers 1-24
RUN_DEPTH = 25            # one extra frozen layer so hidden_states[24] stays the un-normalised residual (as cached)
GATE_MARGIN = 0.03        # declared: VAL upper-bin accuracy >= frozen O_B24 VAL + 0.03 at the pilot step
PILOT, MAX_STEPS, BATCH = 300, 1000, 8


def gate(acc_pilot, acc_frozen, margin=GATE_MARGIN):
    return bool(acc_pilot >= acc_frozen + margin - 1e-12)


class CropBank:
    def __init__(self, xs, mirror=False):
        self.c = {}
        for x in xs:
            cr = crops_of(x)
            self.c[x["pair"]] = {int(t): (cr[t][:, ::-1].copy() if mirror else cr[t]) for t in x["static"]}

    def get(self, rows):
        return [self.c[x["pair"]][t] for x, t in rows]


def cmd_train_lora(a):
    """Stage 2 (declared in w156_declaration_stage1.json, run on explicit human approval): LoRA q/v r16 on LM layers
    1-24 of the frozen Qwen3-VL-8B NF4, trained through the orientation-head loss (O_B24 design, initialised from the
    frozen-run head) on TRAIN_ADAPT 256 crops.  Pilot gate at step 300 on VAL upper-bin accuracy; full run <= 1000."""
    t0 = time.monotonic()
    torch.manual_seed(156)
    rng = np.random.default_rng(156)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = Targets()
    tr, va = plan(("TRAIN_ADAPT",)), plan(("VAL_SELECT",))
    rows_tr = [(x, t) for x in tr for t in x["static"]][: a.limit_train or None]
    rows_va = [(x, t) for x in va for t in x["static"]][: a.limit_val or None]
    Btr, Bva = CropBank(tr), CropBank(va)
    vlm = M153.VLM()
    d0 = M153.base_digest(vlm.model)
    vlm.set_layers(RUN_DEPTH)
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = M153.add_lora(vlm, LORA_LAYERS, r=16, alpha=32, p=0.05, targets=("q_proj", "v_proj"))
    head = Orient("B24").cuda()
    head.load_state_dict(torch.load(a.init, map_location="cuda"))
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-4}, {"params": list(head.parameters()), "lr": 1e-4}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))

    def feats(crops, grad):
        hh, _, _ = vlm.forward([[c] for c in crops], "static", layers=(24,), grad=grad)
        return hh[:, 0]

    def evaluate(bank, rows, mirror_check=None):
        head.eval()
        vlm.model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(rows), 16):
                r = rows[s:s + 16]
                outs.append(decode(head(feats(bank.get(r), False))))
        head.train()
        vlm.model.train()
        return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}

    def val_acc(save=None):
        o = evaluate(Bva, rows_va)
        if save:
            np.savez(save, pair=np.array([x["pair"] for x, _ in rows_va]), t=np.array([t for _, t in rows_va]), **o)
        y = target_batch(T, rows_va)
        up = (SEM.yaw_bin(o["yaw_upper"]) == y["bu"].cpu().numpy()).astype(float)
        lo = (SEM.yaw_bin(o["yaw_lower"]) == y["bl"].cpu().numpy()).astype(float)
        return {"upper": float(up.mean()), "lower": float(lo.mean()), "mean": float(0.5 * (up.mean() + lo.mean()))}

    rep = {"declared": {"lora_layers": LORA_LAYERS, "run_depth": RUN_DEPTH, "targets": ["q_proj", "v_proj"], "r": 16, "alpha": 32,
                        "dropout": 0.05, "batch": BATCH, "lr": 1e-4, "warmup": 50, "pilot": PILOT, "max_steps": a.steps,
                        "gate_margin": GATE_MARGIN, "frozen_O_B24_val_upper": a.frozen_val_upper, "init": a.init},
           "train_rows": len(rows_tr), "val_rows": len(rows_va), "lora_params": int(sum(p.numel() for p in params)),
           "base_params_requiring_grad": int(sum(p.requires_grad for n, p in vlm.model.named_parameters()
                                                 if not (n.endswith(".A") or n.endswith(".B"))))}
    # step 0: LoRA B = 0 -> must reproduce the frozen head on cached-equivalent features
    rep["val_step0"] = val_acc(out / "val_step0.npz")
    print("VAL step0", rep["val_step0"], flush=True)
    vlm.model.train()
    head.train()
    pilot = min(PILOT, a.steps)                          # < PILOT only in a smoke run
    marks = sorted({pilot, *(int(round(a.steps * f)) for f in (0.5, 0.75, 1.0))})
    log, ck, best = [], {}, None
    for step in range(1, a.steps + 1):
        r = [rows_tr[i] for i in rng.integers(len(rows_tr), size=BATCH)]
        loss, parts = orient_loss(head(feats(Btr.get(r), True)), target_batch(T, r))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            rep["lora_grad_nonzero_step1"] = bool(sum(float(p.grad.abs().sum()) for p in params if p.grad is not None) > 0)
        torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0)
        opt.step()
        sched.step()
        if a.budget_s and step not in marks and time.monotonic() - t0 > a.budget_s:
            rep["stopped_for_budget_at"] = step          # declared GPU cap; the best evaluated checkpoint is used
            break
        if step % 25 == 0:
            log.append({"step": step, "loss": float(loss), **parts, "t": time.monotonic() - t0})
            print(json.dumps(log[-1]), flush=True)
        if step in marks:
            v = val_acc()
            ck[step] = v
            print("VAL", step, v, flush=True)
            if best is None or v["upper"] > best[1]:
                best = (step, v["upper"])
                torch.save({"lora": [p.detach().cpu() for p in params], "head": {k: t.cpu() for k, t in head.state_dict().items()}}, out / "best.pt")
            if step == pilot:
                rep["gate_pass"] = gate(v["upper"], a.frozen_val_upper)
                if not rep["gate_pass"]:
                    print("GATE FAIL -> stop", flush=True)
                    break
    rep.update({"checkpoint_val": ck, "log": log, "train_s": time.monotonic() - t0})
    if rep.get("gate_pass"):
        st = torch.load(out / "best.pt", map_location="cuda")
        with torch.no_grad():
            for p, q in zip(params, st["lora"]):
                p.copy_(q)
        head.load_state_dict(st["head"])
        rep["selected_step"], rep["selected_val_upper"] = best
        ev = plan(("VAL_SELECT", "EVAL_FRESH", "HIST_DEV"))[: a.limit_eval_pairs or None]
        res = {k: [] for k in ("yaw_upper", "yaw_lower", "pitch", "twist", "pu", "pl")}
        pairs, ts = [], []
        for x in ev:
            rows = [(x, t) for t in x["static"]]
            o = evaluate(CropBank([x]), rows)
            for k in res:
                res[k].append(o[k])
            pairs += [x["pair"]] * len(rows)
            ts += list(x["static"])
        res = {k: np.concatenate(v) for k, v in res.items()}
        head.eval()
        vlm.model.eval()
        with torch.no_grad():
            ob = decode(head(feats([np.full((256, 256, 3), 128, np.uint8)], False)))
        res.update({f"blank_{k}": v for k, v in ob.items()})
        np.savez(out / "pred__LoRA.npz", pair=np.array(pairs), t=np.array(ts), **res)
        if not a.skip_mirror:
            mv = plan(("VAL_SELECT", "EVAL_FRESH"))[: a.limit_eval_pairs or None]
            res = {k: [] for k in ("yaw_upper", "yaw_lower", "pitch", "twist", "pu", "pl")}
            pairs, ts = [], []
            for x in mv:
                rows = [(x, t) for t in x["static"]]
                o = evaluate(CropBank([x], mirror=True), rows)
                for k in res:
                    res[k].append(o[k])
                pairs += [x["pair"]] * len(rows)
                ts += list(x["static"])
            np.savez(out / "predmirror__LoRA.npz", pair=np.array(pairs), t=np.array(ts), **{k: np.concatenate(v) for k, v in res.items()})
        torch.save({"lora": [p.detach().cpu() for p in params], "head": head.state_dict()}, out / "O_LoRA.pt")
    vlm.set_layers(36)
    rep.update({"base_digest_before": d0, "base_digest_after": M153.base_digest(vlm.model), "wall_s": time.monotonic() - t0,
                "memory": M153.gpu_mem(), "device": torch.cuda.get_device_name(0)})
    rep["base_unchanged"] = rep["base_digest_before"] == rep["base_digest_after"]
    (out / "stage2.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: v for k, v in rep.items() if k != "log"}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--part", choices=("check", "hist", "mirror", "hr"), required=True)
    e.add_argument("--roles", default="TRAIN_ADAPT,VAL_SELECT,EVAL_FRESH,HIST_DEV")
    t = sub.add_parser("train")
    t.add_argument("--sources", default=",".join(SOURCES))
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--out", default="/w/train")
    n = sub.add_parser("native")
    n.add_argument("--items", default="/w/data/orient.items.json")
    n.add_argument("--out", default="/w/native")
    rp = sub.add_parser("repredict")
    rp.add_argument("--sources", default=",".join(SOURCES))
    rp.add_argument("--out", default="/w/train")
    s2 = sub.add_parser("train_lora")
    s2.add_argument("--init", default="/w/train/O_B24.pt")
    s2.add_argument("--frozen-val-upper", type=float, required=True)
    s2.add_argument("--steps", type=int, default=MAX_STEPS)
    s2.add_argument("--budget-s", type=float, default=0.0)
    s2.add_argument("--limit-train", type=int, default=0)
    s2.add_argument("--limit-val", type=int, default=0)
    s2.add_argument("--limit-eval-pairs", type=int, default=0)
    s2.add_argument("--skip-mirror", action="store_true")
    s2.add_argument("--out", default="/w/stage2")
    a = ap.parse_args()
    {"extract": cmd_extract, "train": cmd_train, "native": cmd_native, "repredict": cmd_repredict,
     "train_lora": cmd_train_lora}[a.cmd](a)


if __name__ == "__main__":
    main()
