"""W155 latent semantic decoding (Qwen3-VL container, vislab70 RTX 3080 Ti device 1 only).

Feature paths (one source crop per frame, W153 static prompt listing the 24 joints; latents at the 24
<|object_ref_end|> positions; nothing but the crop and the fixed joint-name text is ever an input):
  A    frozen vision encoder tokens (64 per image, after the merger)
  B24  frozen Qwen3-VL-8B hidden states, layer 24 (B36: final, normed)
  C24  same model + the W154 LoRA (step 1000, frozen), layer 24 (C36: final)
  All three are re-extracted in one job with identical batching (the W153 cache is used only for the identity
  check, the W153 two-image joint-input diagnostic and the W153 static-difference reproduction).

Commands
  stage0   identity of re-extracted B vs the W153 cache, LoRA provenance, vision invariance under the LoRA, timing
  extract  base (A, B) then LoRA (C) features for every needed frame (+ BLANK), same batching
  train    spatial readouts (A, B24, C24, B36, C36; W153 static heads + continuous zcam / body heads; per-frame
           predictions for T0) and the T1 ordered latent decoder (A, B24, C24, each with a single-frame control) +
           a joint-input diagnostic (W153 two-image B24 cache) -> per-query class scores
  native   W154 native answers (frozen and step-1000 LoRA) for the swap items and the clarified-flexion items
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

import w153_model as M153
import w153_relations as REL
import w154_qa as QA
import w155_decode as DEC

D = M153.D
W153C = Path("/w153/cache")
LORA_CKPT = "/w154/train/ckpt_1000.pt"


def host(root):
    return root.replace("/ssd/nd/animcv-w152", "/w152").replace("/ssd/nd/animcv-w154", "/w154")


def gpu_mem():
    return M153.gpu_mem()


def plan():
    return json.loads(Path("/w153/samples.json").read_text())["pairs"]


def unused():
    out = []
    for x in json.loads(Path("/w154/fresh/index.json").read_text())["pairs"]:
        z = np.load(Path(host(x["root"])) / f"{x['pair']}.npz")
        out.append(dict(x, static=[int(t) for t in np.where(z["sample_valid"])[0]], role="EVAL_UNUSED"))
    return out


def crops_of(x):
    return np.load(Path(host(x["root"])) / f"{x['pair']}.npz")["crop"]


def add_w154_lora(vlm):
    import w154_model as M154
    params = M154.add_lora(vlm.model)
    st = torch.load(LORA_CKPT, map_location="cuda")
    assert len(st["lora"]) == len(params) and all(p.shape == q.shape for p, q in zip(params, st["lora"]))
    with torch.no_grad():
        for p, q in zip(params, st["lora"]):
            p.copy_(q)
    for p in params:
        p.requires_grad_(False)
    vlm.model.eval()
    return params, int(st["step"])


def extract(vlm, frames_list, batch=16):
    H, V = [], []
    for s in range(0, len(frames_list), batch):
        hh, vv, _ = vlm.forward([[f] for f in frames_list[s:s + batch]], "static", layers=(24, 36))
        H.append(hh.cpu().half().numpy())
        V.append(vv.cpu().half().numpy())
    return np.concatenate(H), np.concatenate(V)


# --------------------------------------------------------------------------------------------- stage0 ---
def cmd_stage0(a):
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    vlm = M153.VLM()
    vlm.model.eval()
    rep = {"load_s": time.monotonic() - t0}
    P = plan()
    probe = [x for x in P if x["role"] == "TRAIN_ADAPT"][:1] + [x for x in P if x["role"] == "EVAL_FRESH"][:1]
    ident, base_h, base_v = {}, {}, {}
    for x in probe:
        z = np.load(W153C / f"static__{x['pair']}.npz")
        sel = list(range(0, len(z["t"]), max(1, len(z["t"]) // 8)))[:8]
        cr = crops_of(x)
        h, v = extract(vlm, [cr[int(z["t"][i])] for i in sel])
        ref_h = z["hid"][sel][:, 1:3].astype(np.float32)
        ref_v = z["vis"][sel].astype(np.float32)
        hf = h.astype(np.float32)
        cos = (hf * ref_h).sum(-1) / (np.linalg.norm(hf, axis=-1) * np.linalg.norm(ref_h, axis=-1) + 1e-9)
        ident[x["pair"]] = {"frames": [int(z["t"][i]) for i in sel], "hid_max_abs_diff": float(np.abs(hf - ref_h).max()),
                            "hid_rel_diff": float(np.linalg.norm(hf - ref_h) / np.linalg.norm(ref_h)), "hid_min_cos": float(cos.min()),
                            "vis_rel_diff": float(np.linalg.norm(v.astype(np.float32) - ref_v) / np.linalg.norm(ref_v))}
        base_h[x["pair"]], base_v[x["pair"]] = (h, [cr[int(z["t"][i])] for i in sel]), v
    rep["identity_vs_w153_cache"] = ident
    d0 = M153.base_digest(vlm.model)
    params, step = add_w154_lora(vlm)
    rep["lora"] = {"checkpoint": LORA_CKPT, "step": step, "params": int(sum(p.numel() for p in params)),
                   "trainable_after_load": int(sum(p.requires_grad for p in vlm.model.parameters()))}
    diff = {}
    for pr, (h, frs) in base_h.items():
        hc, vc = extract(vlm, frs)
        hb, hcf = h.astype(np.float32), hc.astype(np.float32)
        diff[pr] = {"vis_max_abs_diff_lora_vs_base": float(np.abs(vc.astype(np.float32) - base_v[pr].astype(np.float32)).max()),
                    "hid_rel_change_L24": float(np.linalg.norm(hcf[:, 0] - hb[:, 0]) / np.linalg.norm(hb[:, 0])),
                    "hid_rel_change_L36": float(np.linalg.norm(hcf[:, 1] - hb[:, 1]) / np.linalg.norm(hb[:, 1]))}
    rep["lora_vs_base"] = diff
    rep["base_digest_unchanged_with_lora"] = d0 == M153.base_digest(vlm.model)
    frs = list(base_h.values())[0][1] * 2
    torch.cuda.synchronize()
    t = time.monotonic()
    extract(vlm, frs)
    torch.cuda.synchronize()
    rep["extract_s_per_frame"] = (time.monotonic() - t) / len(frs)
    rep["memory"] = gpu_mem()
    rep["wall_s"] = time.monotonic() - t0
    rep["device"] = torch.cuda.get_device_name(0)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


# -------------------------------------------------------------------------------------------- extract ---
def cmd_extract(a):
    """Base (A + B) and LoRA (C) features for every needed frame, same batching for both passes (16 consecutive
    frames of one actor window), so B vs C differ only by the adapter.  A repeat of the first base batch measures the
    extraction noise floor."""
    t0 = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vlm = M153.VLM()
    vlm.model.eval()
    d0 = M153.base_digest(vlm.model)
    todo = [x for x in plan() if x["role"] in ("TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH")] + unused()
    blank = np.full((256, 256, 3), 128, np.uint8)
    counts = {"base": 0, "ft": 0}
    rep = {}
    for tag in ("base", "ft"):
        if tag == "ft":
            params, rep["lora_step"] = add_w154_lora(vlm)
        h, v = extract(vlm, [blank])
        np.savez(out / f"{tag}__BLANK.npz", t=np.array([-1]), hid=h, **({"vis": v} if tag == "base" else {}))
        for k, x in enumerate(todo):
            f = out / f"{tag}__{x['pair']}.npz"
            cr = crops_of(x)
            frs = [cr[t] for t in x["static"]]
            if not f.exists():
                h, v = extract(vlm, frs)
                np.savez(f, t=np.array(x["static"]), hid=h, **({"vis": v} if tag == "base" else {}))
                counts[tag] += len(frs)
            if k == 0 and tag == "base":
                z = np.load(f)
                h2, v2 = extract(vlm, frs[:16])
                rep["repeat_noise"] = {"hid_rel": float(np.linalg.norm(h2.astype(np.float32) - z["hid"][:16].astype(np.float32)) / np.linalg.norm(z["hid"][:16].astype(np.float32))),
                                       "vis_rel": float(np.linalg.norm(v2.astype(np.float32) - z["vis"][:16].astype(np.float32)) / np.linalg.norm(z["vis"][:16].astype(np.float32)))}
            print(tag, x["pair"], x["role"], f"{time.monotonic() - t0:.0f}s", flush=True)
    rep.update({"counts": counts, "base_digest_unchanged": d0 == M153.base_digest(vlm.model), "layers": [24, 36], "batch": 16,
                "wall_s": time.monotonic() - t0, "memory": gpu_mem(), "device": torch.cuda.get_device_name(0)})
    (out / "extract.json").write_text(json.dumps(rep, indent=1) + "\n")


# ------------------------------------------------------------------------------------------- features ---
SOURCES = ("A", "B24", "B36", "C24", "C36")


class Feats:
    """source -> pair -> (frame -> row, array (n, tokens, 4096) fp16) from the W155 extraction; BLANK per source."""

    KEY = {"A": ("base", "vis", None), "B24": ("base", "hid", 0), "B36": ("base", "hid", 1), "C24": ("ft", "hid", 0), "C36": ("ft", "hid", 1)}

    def __init__(self, cache, sources, roles):
        self.src = {s: {} for s in sources}
        self.blank = {}
        cache = Path(cache)
        xs = [x for x in plan() if x["role"] in roles] + (unused() if "EVAL_UNUSED" in roles else [])
        for x in xs:
            for tag in ("base", "ft"):
                ss = [s for s in sources if self.KEY[s][0] == tag]
                if not ss:
                    continue
                z = np.load(cache / f"{tag}__{x['pair']}.npz")
                idx = {int(t): i for i, t in enumerate(z["t"])}
                for s in ss:
                    _, k, li = self.KEY[s]
                    self.src[s][x["pair"]] = (idx, z[k] if li is None else np.ascontiguousarray(z[k][:, li]))
        for s in sources:
            tag, k, li = self.KEY[s]
            z = np.load(cache / f"{tag}__BLANK.npz")
            self.blank[s] = z[k][0] if li is None else z[k][0, li]

    def one(self, s, pair, t):
        if t is None:
            return self.blank[s]
        idx, arr = self.src[s][pair]
        return arr[idx[int(t)]]


# ------------------------------------------------------------------------------------------- models ---
class FrameEnc(nn.Module):
    """Per-frame latent -> 24 joint embeddings.  A: learned joint queries over 64 vision tokens (W153 B design);
    B / C: projection of the 24 joint hidden states + identity embedding + 2-layer encoder (W153 C design)."""

    def __init__(self, src, h=4096):
        super().__init__()
        self.vision = src == "A"
        self.inp = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, D))
        if self.vision:
            self.pos = nn.Parameter(torch.zeros(64, D))
            self.q = nn.Parameter(torch.randn(REL.J, D) * 0.02)
            self.tf = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, 4, 4 * D, 0.1, batch_first=True, norm_first=True), 2)
        else:
            self.ident = nn.Embedding(REL.J, D)
            self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 4 * D, 0.1, batch_first=True, norm_first=True), 2,
                                            enable_nested_tensor=False)

    def forward(self, x):
        if self.vision:
            return self.tf(self.q.expand(len(x), -1, -1), self.inp(x.float()) + self.pos)
        return self.tf(self.inp(x.float()) + self.ident.weight)


class Spatial(nn.Module):
    """Per-frame spatial readout: W153 static heads + continuous zcam (m) and body-frame position (m) heads."""

    def __init__(self, src):
        super().__init__()
        self.enc = FrameEnc(src)
        self.heads = M153.Heads(False)
        self.zcam = nn.Linear(D, 1)
        self.body = nn.Linear(D, 3)

    def forward(self, x):
        E = self.enc(x)
        o = self.heads(E)
        o["zcam"] = self.zcam(E)[..., 0]
        o["body"] = self.body(E)
        return o


def spatial_targets(P, uv):
    y = M153.label_batch(P, uv)
    aux = DEC.aux_targets(P)
    y["zcam"] = torch.as_tensor(aux["zcam"], dtype=torch.float32, device="cuda")
    y["body"] = torch.as_tensor(aux["body"], dtype=torch.float32, device="cuda")
    return y


def spatial_loss(o, y):
    loss, parts = M153.loss_fn(o, y)
    z = (o["zcam"] - y["zcam"]).abs().mean() * 5
    b = (o["body"] - y["body"]).abs().mean() * 5
    parts.update({"zcam": float(z), "body": float(b)})
    return loss + z + b, parts


QP = torch.tensor([p[0] for p in QA.PAIRS]), torch.tensor([p[1] for p in QA.PAIRS])
FJ = torch.tensor(M153.FLEX_J)
MJ = torch.tensor(QA.MOT_J)
NCLS = {"C_dist": 3, "C_depth": 3, "B_dist2": 3, "C_flex": 3, "C_motion": 7, "B_mot2": 5}


class TemporalHeads(nn.Module):
    def __init__(self):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, D), nn.GELU(), nn.Linear(D, o))  # noqa: E731
        self.pair = nn.ModuleDict({f: mlp(3 * D, 3) for f in ("C_dist", "C_depth", "B_dist2")})
        self.flex = mlp(3 * D, 3)
        self.motion = nn.Linear(D, 7)
        self.mot2 = nn.Linear(D, 5)
        for n, t in (("pi", QP[0]), ("pj", QP[1]), ("fj", FJ), ("mj", MJ)):
            self.register_buffer(n, t.clone(), persistent=False)

    def forward(self, R):
        ri, rj = R[:, self.pi], R[:, self.pj]
        pf = torch.cat([ri, rj, ri * rj], -1)
        o = {f: self.pair[f](pf) for f in self.pair}
        o["C_flex"] = self.flex(R[:, self.fj].flatten(2))
        o["C_motion"] = self.motion(R[:, self.mj])
        o["B_mot2"] = self.mot2(R[:, self.mj])
        return o


class T1(nn.Module):
    """Ordered latent decoder: per-frame joint embeddings of the first and second presented frame (shared encoder),
    frame-order embeddings, a 2-layer encoder over the 48 joint tokens (cross-frame attention), per-joint relation
    features from [z_first, z_second, z_second - z_first] -> QA-class heads.  single=True: the second frame is
    replaced by a learned 'absent' token set (single-frame control, same capacity / training)."""

    def __init__(self, src, single=False):
        super().__init__()
        self.single = single
        self.enc = FrameEnc(src)
        self.order = nn.Parameter(torch.zeros(2, D))
        self.ident = nn.Embedding(REL.J, D)
        if single:
            self.absent = nn.Parameter(torch.zeros(REL.J, D))
        self.comp = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 4 * D, 0.1, batch_first=True, norm_first=True), 2,
                                          enable_nested_tensor=False)
        self.rel = nn.Sequential(nn.Linear(3 * D, D), nn.GELU(), nn.Linear(D, D))
        self.heads = TemporalHeads()

    def forward(self, xa, xb):
        ea = self.enc(xa)
        eb = self.absent.expand(len(xa), -1, -1) if self.single else self.enc(xb)
        z = self.comp(torch.cat([ea + self.order[0] + self.ident.weight, eb + self.order[1] + self.ident.weight], 1))
        za, zb = z[:, :REL.J], z[:, REL.J:]
        return self.heads(self.rel(torch.cat([za, zb, zb - za], -1)))


class JointDiag(nn.Module):
    """Diagnostic: the W153 two-image joint-input hidden states (one 24-token set) -> same heads."""

    def __init__(self):
        super().__init__()
        self.enc = FrameEnc("B24")
        self.rel = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D))
        self.heads = TemporalHeads()

    def forward(self, x, _=None):
        return self.heads(self.rel(self.enc(x)))


def temporal_loss(o, y):
    parts = {}
    for f, lg in o.items():
        t = y[f].long()
        m = t >= 0
        parts[f] = F.cross_entropy(lg[m], t[m]) if m.any() else lg.sum() * 0
    return sum(parts.values()) / len(parts), {k: float(v) for k, v in parts.items()}


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


def schedule(opt, steps):
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))


# --------------------------------------------------------------------------------------------- train ---
class Arrays:
    """Reference joints / uv per pair (labels and targets only)."""

    def __init__(self):
        self.c = {}

    def get(self, x):
        if x["pair"] not in self.c:
            z = np.load(Path(host(x["root"])) / f"{x['pair']}.npz")
            uv = z["uv"] if "uv" in z.files else np.load(Path("/w153/uv") / f"{x['pair']}.npz")["uv"]
            self.c[x["pair"]] = (z["ref_rr"], uv)
        return self.c[x["pair"]]


def fit_spatial(src, Fe, AR, rows_tr, rows_va, steps, seed, log):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Spatial(src).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = schedule(opt, steps)

    def batch(rows):
        X = np.stack([Fe.one(src, x["pair"], t) for x, t in rows])
        P = np.stack([AR.get(x)[0][t] for x, t in rows])
        uv = np.stack([AR.get(x)[1][t] for x, t in rows])
        return torch.as_tensor(X, device="cuda"), spatial_targets(P, uv)

    def vloss():
        net.eval()
        tot = 0.0
        with torch.no_grad():
            for s in range(0, len(rows_va), 128):
                X, y = batch(rows_va[s:s + 128])
                tot += float(spatial_loss(net(X), y)[0]) * len(X)
        net.train()
        return tot / len(rows_va)

    marks = {int(round(steps * f)) for f in (0.25, 0.5, 0.75, 1.0)}
    best, ck = None, {}
    for step in range(1, steps + 1):
        X, y = batch([rows_tr[i] for i in rng.integers(len(rows_tr), size=64)])
        loss, parts = spatial_loss(net(X), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            log.append({"model": f"S_{src}", "step": step, "loss": float(loss), **parts})
        if step in marks:
            v = vloss()
            ck[step] = v
            if best is None or v < best[1]:
                best = (step, v, {k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[2])
    net.eval()
    return net, {"checkpoint_val_loss": ck, "selected_step": best[0], "params": n_params(net)}


def predict_spatial(net, src, Fe, xs, out_path):
    keys = ("uv", "dist", "flex", "zcam", "body", "depth", "h", "v", "front", "bone_dir")
    res = {k: [] for k in keys}
    pairs, ts = [], []
    with torch.no_grad():
        for x in xs:
            idx, arr = Fe.src[src][x["pair"]]
            fr = sorted(idx)
            for s in range(0, len(fr), 128):
                o = net(torch.as_tensor(arr[[idx[t] for t in fr[s:s + 128]]], device="cuda"))
                for k in keys:
                    res[k].append(o[k].float().cpu().numpy())
            pairs += [x["pair"]] * len(fr)
            ts += fr
        o = net(torch.as_tensor(Fe.blank[src][None], device="cuda"))
        blank = {f"blank_{k}": o[k].float().cpu().numpy() for k in keys}
    np.savez(out_path, pair=np.array(pairs), t=np.array(ts), **{k: np.concatenate(v) for k, v in res.items()}, **blank)


def val_rows_metric(net, src, Fe, VL, joint=None):
    """VAL macro BA over the primary families on the VALIDATION label rows (d = +-8)."""
    preds = {f: [] for f in DEC.PRIMARY}
    net.eval()
    with torch.no_grad():
        for s in range(0, len(VL["t"]), 128):
            sl = slice(s, s + 128)
            pr = VL["pairs"][VL["pair_idx"][sl]]
            if joint is None:
                xa = np.stack([Fe.one(src, p, t) for p, t in zip(pr, VL["t"][sl])])
                xb = np.stack([Fe.one(src, p, u) for p, u in zip(pr, VL["u"][sl])])
                o = net(torch.as_tensor(xa, device="cuda"), torch.as_tensor(xb, device="cuda"))
            else:
                o = net(torch.as_tensor(np.stack([joint(p, t, u) for p, t, u in zip(pr, VL["t"][sl], VL["u"][sl])]), device="cuda"))
            for f in DEC.PRIMARY:
                preds[f].append(o[f].argmax(-1).cpu().numpy())
    net.train()
    out = {}
    for f in DEC.PRIMARY:
        p = np.concatenate(preds[f]).ravel()
        y = VL[f].ravel()
        m = y >= 0
        out[f] = DEC.ba(y[m], p[m])
    out["mean"] = float(np.mean([out[f] for f in DEC.PRIMARY]))
    return out


def fit_t1(net, name, src, Fe, TL, VL, steps, seed, log, joint=None, rows=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = schedule(opt, steps)
    rows = np.arange(len(TL["t"])) if rows is None else rows
    marks = {int(round(steps * f)) for f in (0.25, 0.5, 0.75, 1.0)}
    best, ck = None, {}
    for step in range(1, steps + 1):
        idx = rows[rng.integers(len(rows), size=64)]
        pr = TL["pairs"][TL["pair_idx"][idx]]
        y = {f: torch.as_tensor(TL[f][idx], device="cuda") for f in DEC.TEMPORAL_FAMS}
        if joint is None:
            xa = torch.as_tensor(np.stack([Fe.one(src, p, t) for p, t in zip(pr, TL["t"][idx])]), device="cuda")
            xb = torch.as_tensor(np.stack([Fe.one(src, p, u) for p, u in zip(pr, TL["u"][idx])]), device="cuda")
            o = net(xa, xb)
        else:
            o = net(torch.as_tensor(np.stack([joint(p, t, u) for p, t, u in zip(pr, TL["t"][idx], TL["u"][idx])]), device="cuda"))
        loss, parts = temporal_loss(o, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            log.append({"model": name, "step": step, "loss": float(loss), **parts})
            print(name, step, round(float(loss), 4), flush=True)
        if step in marks:
            v = val_rows_metric(net, src, Fe, VL, joint)
            ck[step] = v
            if best is None or v["mean"] > best[1]:
                best = (step, v["mean"], {k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[2])
    net.eval()
    return {"checkpoint_val": ck, "selected_step": best[0], "selected_val_mean_ba": best[1], "params": n_params(net)}


def predict_queries(net, src, Fe, Q, joint=None):
    out = {}
    with torch.no_grad():
        for s in range(0, len(Q), 128):
            qs = Q[s:s + 128]
            if joint is None:
                xa = np.stack([Fe.one(src, q["pair"], q["frames"][0]) for q in qs])
                xb = np.stack([Fe.one(src, q["pair"], q["frames"][1]) for q in qs])
                o = net(torch.as_tensor(xa, device="cuda"), torch.as_tensor(xb, device="cuda"))
            else:
                o = net(torch.as_tensor(np.stack([joint(q["pair"], q["frames"][0], q["frames"][1]) for q in qs]), device="cuda"))
            o = {f: F.log_softmax(v.float(), -1).cpu().numpy() for f, v in o.items()}
            for k, q in enumerate(qs):
                out[q["qid"]] = o[q["family"]][k, DEC.subject_index(q["family"], q["subject"])].tolist()
    return out


def cmd_train(a):
    t0 = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep, log = {"steps_spatial": a.steps_spatial, "steps_t1": a.steps_t1, "seed": a.seed}, []
    P = plan()
    U = unused()
    AR = Arrays()
    Q = json.loads(Path(a.queries).read_text())
    rep["queries"] = len(Q)
    TL = dict(np.load(Path(a.labels) / "labels_TRAIN_ADAPT.npz"))
    VL = dict(np.load(Path(a.labels) / "labels_VAL_SELECT.npz"))
    roles = {"TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH", "EVAL_UNUSED"}
    for group in a.groups.split(","):
        sources = {"A": ("A",), "B": ("B24", "B36"), "C": ("C24", "C36")}[group]
        Fe = Feats(a.cache, sources, roles)
        miss = [q["qid"] for q in Q if any(t is not None and int(t) not in Fe.src[sources[0]][q["pair"]][0] for t in q["frames"])]
        if miss:
            raise RuntimeError(f"{len(miss)} query frames without cached features, e.g. {miss[:5]}")
        print("features", group, f"{time.monotonic() - t0:.0f}s", flush=True)
        for src in sources:
            if "spatial" in a.parts:
                tr = [(x, t) for x in P if x["role"] == "TRAIN_ADAPT" for t in x["static"]]
                va = [(x, t) for x in P if x["role"] == "VAL_SELECT" for t in x["static"]]
                net, fr = fit_spatial(src, Fe, AR, tr, va, a.steps_spatial, a.seed, log)
                rep[f"S_{src}"] = fr
                torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f"S_{src}.pt")
                predict_spatial(net, src, Fe, [x for x in P if x["role"] in ("VAL_SELECT", "EVAL_FRESH")] + U, out / f"spatial__{src}.npz")
                print("spatial", src, fr["selected_step"], f"{time.monotonic() - t0:.0f}s", flush=True)
                del net
            if "t1" in a.parts and src in ("A", "B24", "C24"):
                for single in (False, True):
                    name = f"T1{'single' if single else ''}_{src}"
                    torch.manual_seed(a.seed)
                    net = T1(src, single).cuda()
                    fr = fit_t1(net, name, src, Fe, TL, VL, a.steps_t1, a.seed, log)
                    rep[name] = fr
                    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f"{name}.pt")
                    (out / f"pred__{name}.json").write_text(json.dumps(predict_queries(net, src, Fe, Q)) + "\n")
                    print(name, fr["selected_step"], round(fr["selected_val_mean_ba"], 4), f"{time.monotonic() - t0:.0f}s", flush=True)
                    del net
            torch.cuda.empty_cache()
        if "joint" in a.parts and group == "B":
            rep["J_B24"] = joint_diag(a, TL, VL, log, out)
        del Fe
    rep["log"] = log
    rep["wall_s"] = time.monotonic() - t0
    rep["memory"] = gpu_mem()
    (out / f"train_{a.groups.replace(',', '')}_{'-'.join(a.parts.split(','))}.json").write_text(json.dumps(rep, indent=1) + "\n")


def joint_diag(a, TL, VL, log, out):
    """W153 two-image joint-input cache (B24; t + 8 forward / reversed; EVAL dup) -> same temporal heads."""
    cache = {}
    for x in plan():
        if x["role"] not in ("TRAIN_ADAPT", "VAL_SELECT", "EVAL_FRESH") or not x["temporal"]:
            continue
        for k in ("tfwd", "trev", "tdup"):
            p = W153C / f"{k}__{x['pair']}.npz"
            if p.exists():
                z = np.load(p)
                cache[(x["pair"], k)] = ({int(t): i for i, t in enumerate(z["t"])}, np.ascontiguousarray(z["hid"][:, 1]))

    def joint(pair, t, u):
        t, u = int(t), int(u)
        if u == t + REL.DELTA_T:
            idx, arr = cache[(pair, "tfwd")]
            return arr[idx[t]]
        if t == u + REL.DELTA_T:
            idx, arr = cache[(pair, "trev")]
            return arr[idx[u]]
        idx, arr = cache[(pair, "tdup")]
        return arr[idx[t]]

    def ok(pair, t, u):
        t, u = int(t), int(u)
        if u == t + REL.DELTA_T:
            return (pair, "tfwd") in cache and t in cache[(pair, "tfwd")][0]
        if t == u + REL.DELTA_T:
            return (pair, "trev") in cache and u in cache[(pair, "trev")][0]
        return False

    rows = np.array([i for i in range(len(TL["t"])) if ok(TL["pairs"][TL["pair_idx"][i]], TL["t"][i], TL["u"][i])])
    vrows = [i for i in range(len(VL["t"])) if ok(VL["pairs"][VL["pair_idx"][i]], VL["t"][i], VL["u"][i])]
    VLj = {k: (v[vrows] if k != "pairs" else v) for k, v in VL.items()}
    torch.manual_seed(a.seed)
    net = JointDiag().cuda()
    fr = fit_t1(net, "J_B24", "B24", None, TL, VLj, a.steps_t1, a.seed, log, joint=joint, rows=rows)
    fr["train_rows"] = int(len(rows))
    Q = [q for q in json.loads(Path(a.queries).read_text()) if q["pop"] == "EVAL_FRESH" and q["frames"][1] is not None
         and (ok(q["pair"], *q["frames"]) or q["frames"][0] == q["frames"][1])]
    (out / "pred__J_B24.json").write_text(json.dumps(predict_queries(net, "B24", None, Q, joint=joint)) + "\n")
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / "J_B24.pt")
    return fr


# -------------------------------------------------------------------------------------------- native ---
def cmd_native(a):
    import w154_model as M154
    M154.host_to_container = host
    t0 = time.monotonic()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    N = M154.Native()
    d0 = M153.base_digest(N.model)
    rep = {"sets": a.sets}
    for tag in ("frozen", "ft"):
        if tag == "ft":
            M154.load_lora(N, LORA_CKPT)
        for name in a.sets.split(","):
            items = json.loads((Path(a.items) / f"{name}.items.json").read_text())
            t = time.monotonic()
            sc = N.score(items)
            gen = N.generate([x for x in items if x["id"] % 40 == 0])
            (out / f"{name}__{tag}.scores.json").write_text(json.dumps(sc) + "\n")
            (out / f"{name}__{tag}.generation.json").write_text(json.dumps(gen) + "\n")
            rep[f"{name}__{tag}"] = {"items": len(items), "seconds": time.monotonic() - t,
                                     "parsed": float(np.mean([g["parsed"] is not None for g in gen])) if gen else None}
            print(name, tag, rep[f"{name}__{tag}"], flush=True)
        if tag == "frozen":
            rep["base_digest_unchanged_frozen_pass"] = d0 == M153.base_digest(N.model)
    rep["wall_s"] = time.monotonic() - t0
    rep["memory"] = gpu_mem()
    (out / "native.json").write_text(json.dumps(rep, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("stage0")
    p.add_argument("--out", required=True)
    p = sp.add_parser("extract")
    p.add_argument("--out", required=True)
    p = sp.add_parser("train")
    for k in ("cache", "labels", "queries", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--groups", default="A,B,C")
    p.add_argument("--parts", default="spatial,t1,joint")
    p.add_argument("--steps-spatial", type=int, default=2000)
    p.add_argument("--steps-t1", type=int, default=3000)
    p.add_argument("--seed", type=int, default=155)
    p = sp.add_parser("native")
    p.add_argument("--items", required=True)
    p.add_argument("--sets", default="swap,flexc")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"stage0": cmd_stage0, "extract": cmd_extract, "train": cmd_train, "native": cmd_native}[a.cmd](a)


if __name__ == "__main__":
    main()
