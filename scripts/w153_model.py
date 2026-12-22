"""W153 source-only spatial / motion understanding (Qwen3-VL container, vislab70 RTX 3080 Ti device 1 only).

Input contract: the person crop(s) from the source video ONLY (256x256 around WHAM's detection bbox, as in W152).
No reference geometry, WHAM pose, corrected pose, pose error, camera pose or relation label is ever an input.

  A  prior        per-label training frequency / mean (computed by the analysis).
  B  vision       frozen Qwen3-VL vision encoder tokens (64 per image, after the merger) -> light readout.
  C  frozen VLM   the same crop(s) into frozen Qwen3-VL-8B (NF4) with a fixed text listing the 24 joints as
                  <|object_ref_start|>name<|object_ref_end|>; hidden states at the 24 <|object_ref_end|> positions
                  (layers 12, 24, final) -> light readout.
  D  adapted VLM  (conditional, Stage 2) C + LoRA on the LLM attention projections; same readout contract.

Commands: stage0 | cache | readout | lora.  Outputs (caches, checkpoints, predictions) stay private on vislab70.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import w153_relations as REL

SNAP = "/hf/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
REF0, REF1 = "<|object_ref_start|>", "<|object_ref_end|>"
REFS = ", ".join(f"{REF0}{n}{REF1}" for n in REL.NAMES)
TEXT_STATIC = "Body joints of the person in the image: " + REFS
TEXT_TEMPORAL = "Two moments of the same person: the first image, then the second image. Body joints of the person: " + REFS
LAYERS = (12, 24, 36)
D = 256
NP = len(REL.PAIRS)
NB = len(REL.BONES)
NF = len(REL.FLEX)
FLEX_J = [(d[1], d[2], d[3]) if d[0] == "tri" else (d[1][1], d[2][0], d[2][1]) for d in REL.FLEX.values()]


def gpu_mem():
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


# ---------------------------------------------------------------------------------------------- frozen VLM ---
class VLM:
    def __init__(self, layers=None, device="cuda"):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(SNAP)
        self.processor.image_processor.size = {"shortest_edge": 256 * 256, "longest_edge": 256 * 256}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            SNAP, device_map={"": device}, dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=False))
        self.model.requires_grad_(False)
        self.lm = self.model.model.language_model
        self.all_layers = list(self.lm.layers)
        self.ref_id = self.processor.tokenizer.convert_tokens_to_ids(REF1)
        self.vis = None
        self.model.model.visual.register_forward_hook(self._vis_hook)
        self.texts = {n: self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}] * k + [{"type": "text", "text": t}]}], tokenize=False, add_generation_prompt=False)
            for n, k, t in (("static", 1, TEXT_STATIC), ("temporal", 2, TEXT_TEMPORAL))}
        if layers:
            self.set_layers(layers)

    def set_layers(self, k):
        self.lm.layers = nn.ModuleList(self.all_layers[:k])
        self.lm.config.num_hidden_layers = k

    def _vis_hook(self, mod, inp, out):
        self.vis = out[0] if isinstance(out, tuple) else out

    def inputs(self, images, kind):
        from PIL import Image
        imgs = [[Image.fromarray(np.asarray(c, np.uint8)) for c in group] for group in images]
        enc = self.processor(text=[self.texts[kind]] * len(imgs), images=imgs, return_tensors="pt")
        return {k: v.to(self.model.device) for k, v in enc.items()}

    def forward(self, images, kind, layers=LAYERS, grad=False):
        """images: list of [crop] (static) or [crop_a, crop_b] (temporal).  -> hidden (B, len(layers), 24, H), vision tokens."""
        enc = self.inputs(images, kind)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.model.model(**enc, use_cache=False, output_hidden_states=True)
        m = enc["input_ids"] == self.ref_id
        if int(m.sum()) != len(images) * REL.J:
            raise RuntimeError("joint marker count differs from 24 per sample")
        hs = out.hidden_states
        sel = []
        for L in layers:
            h = out.last_hidden_state if L == 36 else hs[L]     # 12 / 24: un-normalised residual stream; 36: final norm
            sel.append(h[m].view(len(images), REL.J, -1))
        vis = self.vis.view(len(images), -1, self.vis.shape[-1])
        return torch.stack(sel, 1), vis, enc


def base_digest(model):
    h = hashlib.sha256()
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if name.endswith(".A") or name.endswith(".B"):
            continue
        h.update(name.replace(".base.", ".").encode())
        h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        qs = getattr(t, "quant_state", None)
        if qs is not None:
            h.update(qs.absmax.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


class LoRA(nn.Module):
    def __init__(self, base, r, alpha, p):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.drop = nn.Dropout(p)

    def forward(self, x):
        out = self.base(x)
        return out + (self.scale * (self.drop(x).float() @ self.A.t() @ self.B.t())).to(out.dtype)


def add_lora(vlm, n_layers, r=16, alpha=32, p=0.05, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
    params = []
    for layer in vlm.all_layers[:n_layers]:
        for t in targets:
            m = LoRA(getattr(layer.self_attn, t), r, alpha, p)
            setattr(layer.self_attn, t, m)
            params += [m.A, m.B]
    return params


# ------------------------------------------------------------------------------------------------- readouts ---
class Heads(nn.Module):
    """Shared output contract (static; + temporal outputs when temporal=True)."""

    def __init__(self, temporal=False, d=D):
        super().__init__()
        mlp = lambda i, o: nn.Sequential(nn.Linear(i, d), nn.GELU(), nn.Linear(d, o))  # noqa: E731
        self.temporal = temporal
        self.uv = nn.Linear(d, 2)
        self.pair = mlp(3 * d, 4 + temporal)
        self.bone = mlp(2 * d, 4)
        self.flex = mlp(3 * d, 1 + temporal)
        if temporal:
            self.motion = nn.Linear(d, 6)
        self.register_buffer("pi", torch.tensor(REL.PI), persistent=False)
        self.register_buffer("pj", torch.tensor(REL.PJ), persistent=False)
        self.register_buffer("bc", torch.tensor([k for k, _ in REL.BONES]), persistent=False)
        self.register_buffer("bp", torch.tensor([p for _, p in REL.BONES]), persistent=False)
        self.register_buffer("fj", torch.tensor(FLEX_J), persistent=False)

    def forward(self, E):
        ei, ej = E[:, self.pi], E[:, self.pj]
        pr = self.pair(torch.cat([ei, ej, ei * ej], -1))
        bo = self.bone(torch.cat([E[:, self.bc], E[:, self.bp]], -1))
        fx = self.flex(E[:, self.fj].flatten(2))
        o = {"uv": self.uv(E), "depth": pr[..., 0], "h": pr[..., 1], "v": pr[..., 2], "dist": pr[..., 3],
             "bone_dir": F.normalize(bo[..., :3], dim=-1), "front": bo[..., 3], "flex": fx[..., 0] * 100}
        if self.temporal:
            o["dchange"], o["flexchange"], o["motion"] = pr[..., 4], fx[..., 1], self.motion(E[:, 1:])
        return o


class ReadC(nn.Module):
    """C / D: per-joint VLM hidden states (B, 24, H) -> joint embeddings -> heads."""

    def __init__(self, temporal=False, h=4096):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, D))
        self.ident = nn.Embedding(REL.J, D)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 4 * D, 0.1, batch_first=True, norm_first=True), 2, enable_nested_tensor=False)
        self.heads = Heads(temporal)

    def forward(self, x):
        x = self.inp(x.float()) + self.ident.weight
        return self.heads(self.tf(x))


class ReadB(nn.Module):
    """B: vision tokens (B, n_img * 64, H) -> 24 learned joint queries cross-attending -> heads."""

    def __init__(self, temporal=False, h=4096):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, D))
        self.pos = nn.Parameter(torch.zeros(64, D))
        self.img = nn.Parameter(torch.zeros(2, D))
        self.q = nn.Parameter(torch.randn(REL.J, D) * 0.02)
        self.tf = nn.TransformerDecoder(nn.TransformerDecoderLayer(D, 4, 4 * D, 0.1, batch_first=True, norm_first=True), 2)
        self.heads = Heads(temporal)

    def forward(self, x):
        n = x.shape[1] // 64
        mem = self.inp(x.float()) + self.pos.repeat(n, 1) + self.img[:n].repeat_interleave(64, 0)
        return self.heads(self.tf(self.q.expand(len(x), -1, -1), mem))


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


# ----------------------------------------------------------------------------------------------- labels ---
def label_batch(Pa, uva=None, Pb=None, device="cuda"):
    """Training targets from reference joints (first presented frame a; temporal from a to b)."""
    s = REL.static(Pa)
    y = {k: torch.as_tensor(v, dtype=torch.float32, device=device) for k, v in s.items()}
    bt = REL.binary_targets(s, REL.temporal(Pa, Pb) if Pb is not None else None)
    for k, (lab, m) in bt.items():
        y[k + "_y"] = torch.as_tensor(lab, dtype=torch.float32, device=device)
        y[k + "_m"] = torch.as_tensor(m, dtype=torch.float32, device=device)
    if uva is not None:
        y["uv"] = torch.as_tensor(uva, dtype=torch.float32, device=device)
        y["uv_m"] = torch.as_tensor((np.abs(uva) < 1.5).all(-1), dtype=torch.float32, device=device)
    if Pb is not None:
        t = REL.temporal(Pa, Pb)
        y["motion_y"] = torch.as_tensor(t["motion"], dtype=torch.long, device=device)
    return y


def loss_fn(o, y):
    def bce(k):
        return (F.binary_cross_entropy_with_logits(o[k], y[k + "_y"], reduction="none") * y[k + "_m"]).sum() / y[k + "_m"].sum().clamp(min=1)
    parts = {k: bce(k) for k in ("depth", "h", "v", "front")}
    parts["dist"] = (o["dist"] - y["dist"]).abs().mean() * 5
    parts["bone_dir"] = (1 - (o["bone_dir"] * y["bone_dir"]).sum(-1)).mean()
    parts["flex"] = (o["flex"] - y["flex"]).abs().mean() / 30
    if "uv" in y:
        parts["uv"] = ((o["uv"] - y["uv"]).abs().sum(-1) * y["uv_m"]).sum() / y["uv_m"].sum().clamp(min=1)
    if "dchange" in o:
        parts["dchange"], parts["flexchange"] = bce("dchange"), bce("flexchange")
        mv = y["motion_y"] >= 0
        parts["motion"] = F.cross_entropy(o["motion"][mv], y["motion_y"][mv]) if mv.any() else o["motion"].sum() * 0
    return sum(parts.values()), {k: float(v.detach()) for k, v in parts.items()}


def to_np(o):
    return {k: v.detach().float().cpu().numpy() for k, v in o.items()}


# ------------------------------------------------------------------------------------------------- data ---
class Store:
    """W152 paired arrays + W153 uv labels + sample plan."""

    def __init__(self, samples, uv_dir):
        self.plan = json.loads(Path(samples).read_text())["pairs"]
        self.uv_dir = Path(uv_dir)
        self.cache = {}

    def arr(self, x):
        if x["pair"] not in self.cache:
            z = np.load(Path(x["root"].replace("/ssd/nd/animcv-w152", "/w152")) / f"{x['pair']}.npz")
            self.cache[x["pair"]] = {"crop": z["crop"], "ref_rr": z["ref_rr"], "uv": np.load(self.uv_dir / f"{x['pair']}.npz")["uv"]}
        return self.cache[x["pair"]]

    def role(self, r):
        return [x for x in self.plan if x["role"] == r]


# ------------------------------------------------------------------------------------------------- stage0 ---
def cmd_stage0(a):
    """Feasibility: markers, grids, hidden / vision shapes, cache throughput, LoRA step time, frozen-base invariance."""
    t0 = time.monotonic()
    S = Store(a.samples, a.uv)
    x = S.role("TRAIN_ADAPT")[0]
    ar = S.arr(x)
    crops = [ar["crop"][t] for t in x["static"][:16]]
    torch.cuda.reset_peak_memory_stats()
    vlm = VLM()
    rep = {"load_s": time.monotonic() - t0}
    h, vis, enc = vlm.forward([[c] for c in crops[:2]], "static")
    ids = enc["input_ids"][0]
    rep["static"] = {"sequence_length": int(len(ids)), "grid": enc["image_grid_thw"].tolist(), "markers": int((ids == vlm.ref_id).sum()),
                     "hidden": list(h.shape), "vision": list(vis.shape),
                     "text_has_no_numbers": not any(ch.isdigit() for ch in TEXT_STATIC)}
    h2, vis2, enc2 = vlm.forward([[crops[0], crops[5]]], "temporal")
    rep["temporal"] = {"sequence_length": int(enc2["input_ids"].shape[1]), "grid": enc2["image_grid_thw"].tolist(),
                       "markers": int((enc2["input_ids"][0] == vlm.ref_id).sum()), "hidden": list(h2.shape), "vision": list(vis2.shape)}
    h3, _, _ = vlm.forward([[crops[5], crops[0]]], "temporal")
    rep["temporal_order_changes_hidden"] = float((h2 - h3).abs().mean())
    hb, _, _ = vlm.forward([[np.full((256, 256, 3), 128, np.uint8)]], "static")
    rep["blank_changes_hidden"] = float((h[:1] - hb).abs().mean())
    for kind, n, imgs in (("static", 16, [[c] for c in crops]), ("temporal", 16, [[crops[i], crops[(i + 3) % 16]] for i in range(16)])):
        torch.cuda.synchronize()
        t = time.monotonic()
        for _ in range(2):
            vlm.forward(imgs, kind)
        torch.cuda.synchronize()
        rep[f"cache_s_per_sample_{kind}"] = (time.monotonic() - t) / (2 * n)
    rep["memory_cache"] = gpu_mem()
    d0 = base_digest(vlm.model)
    # LoRA feasibility at each candidate readout depth
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vlm.model.train()
    rep["lora"] = {}
    params = add_lora(vlm, 36)
    rd = ReadC().cuda()
    opt = torch.optim.AdamW(params + list(rd.parameters()), lr=1e-4)
    P = ar["ref_rr"][x["static"][:8]]
    y = label_batch(P, ar["uv"][x["static"][:8]])
    for L in (36, 24, 12):
        vlm.set_layers(L)
        torch.cuda.reset_peak_memory_stats()
        ts = []
        for _ in range(3):
            torch.cuda.synchronize()
            t = time.monotonic()
            hh, _, _ = vlm.forward([[c] for c in crops[:8]], "static", layers=(L,), grad=True)
            loss, _ = loss_fn(rd(hh[:, 0]), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            ts.append(time.monotonic() - t)
        rep["lora"][L] = {"step_s_batch8": float(np.median(ts[1:])), "memory": gpu_mem()}
        print(L, rep["lora"][L], flush=True)
    rep["lora_params"] = int(sum(p.numel() for p in params))
    rep["lora_grad_nonzero"] = bool(sum(float(p.grad.abs().sum()) for p in params if p.grad is not None) > 0)
    vlm.set_layers(36)                                  # digest over the full depth (truncation hides layers)
    rep["base_digest_unchanged_after_lora_steps"] = d0 == base_digest(vlm.model)
    rep["base_params_requiring_grad"] = int(sum(p.requires_grad for n, p in vlm.model.named_parameters() if not (n.endswith(".A") or n.endswith(".B"))))
    rep["readout_params"] = {"C_static": n_params(ReadC()), "C_temporal": n_params(ReadC(True)), "B_static": n_params(ReadB()), "B_temporal": n_params(ReadB(True))}
    rep["wall_s"] = time.monotonic() - t0
    rep["device"] = torch.cuda.get_device_name(0)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


# -------------------------------------------------------------------------------------------------- cache ---
def cmd_cache(a):
    """Frozen features for every planned sample: static (C hidden 3 layers + B vision tokens), temporal fwd / rev / dup."""
    t0 = time.monotonic()
    S = Store(a.samples, a.uv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vlm = VLM()
    vlm.model.eval()
    blank = np.full((256, 256, 3), 128, np.uint8)
    h, vis, _ = vlm.forward([[blank]], "static")
    np.savez(out / "static__BLANK.npz", t=np.array([-1]), hid=h.cpu().half().numpy(), vis=vis.cpu().half().numpy())
    counts = {}
    for x in S.plan:
        ar = S.arr(x)
        jobs = [("static", x["static"], lambda t: [ar["crop"][t]])]
        if x["temporal"]:
            jobs += [("tfwd", x["temporal"], lambda t: [ar["crop"][t], ar["crop"][t + REL.DELTA_T]]),
                     ("trev", x["temporal"], lambda t: [ar["crop"][t + REL.DELTA_T], ar["crop"][t]])]
            if x["role"] == "EVAL_FRESH":
                jobs.append(("tdup", x["temporal"], lambda t: [ar["crop"][t], ar["crop"][t]]))
        for name, ts, mk in jobs:
            f = out / f"{name}__{x['pair']}.npz"
            if f.exists():
                continue
            H, V = [], []
            for s in range(0, len(ts), a.batch):
                hh, vv, _ = vlm.forward([mk(t) for t in ts[s:s + a.batch]], "static" if name == "static" else "temporal")
                H.append(hh.cpu().half().numpy())
                if name == "static":
                    V.append(vv.cpu().half().numpy())
            arrs = {"t": np.array(ts), "hid": np.concatenate(H)}
            if V:
                arrs["vis"] = np.concatenate(V)
            tmp = f.with_name(f.stem + ".part.npz")
            np.savez(tmp, **arrs)
            tmp.rename(f)
            counts[name] = counts.get(name, 0) + len(ts)
        print(x["pair"], x["role"], f"{time.monotonic() - t0:.0f}s", flush=True)
    rep = {"counts": counts, "wall_s": time.monotonic() - t0, "memory": gpu_mem(), "layers": LAYERS, "device": torch.cuda.get_device_name(0)}
    (out / "cache.json").write_text(json.dumps(rep, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------ readouts ---
def load_feats(cache, S, roles, kind, source, layer_i=None):
    """-> list of (x, ts, features (n, ...), second-frame offset) for one cache kind and source (B: vis, C: hid layer)."""
    out = []
    for x in S.plan:
        if x["role"] not in roles:
            continue
        if kind == "static":
            z = np.load(cache / f"static__{x['pair']}.npz")
            f = z["vis"] if source == "B" else z["hid"][:, layer_i]
            out.append((x, z["t"], f))
        else:
            if not x["temporal"]:
                continue
            if source == "B":
                z = np.load(cache / f"static__{x['pair']}.npz")
                pos = {int(t): i for i, t in enumerate(z["t"])}
                ts = np.array(x["temporal"])
                a_ = z["vis"][[pos[int(t)] for t in ts]]
                b_ = z["vis"][[pos[int(t) + REL.DELTA_T] for t in ts]]
                if kind == "tfwd":
                    f = np.concatenate([a_, b_], 1)
                elif kind == "trev":
                    f = np.concatenate([b_, a_], 1)
                else:
                    f = np.concatenate([a_, a_], 1)
                out.append((x, ts, f))
            else:
                p = cache / f"{kind}__{x['pair']}.npz"
                if p.exists():
                    z = np.load(p)
                    out.append((x, z["t"], z["hid"][:, layer_i]))
    return out


def presented(kind, t):
    """(first presented frame, second presented frame) for a temporal cache kind."""
    if kind == "tfwd":
        return t, t + REL.DELTA_T
    if kind == "trev":
        return t + REL.DELTA_T, t
    return t, t


def flatten(S, items, kind):
    X, Pa, Pb, UV = [], [], [], []
    for x, ts, f in items:
        ar = S.arr(x)
        X.append(f)
        for t in ts:
            ta, tb = presented(kind, int(t)) if kind != "static" else (int(t), int(t))
            Pa.append(ar["ref_rr"][ta])
            Pb.append(ar["ref_rr"][tb])
            UV.append(ar["uv"][ta])
    return np.concatenate(X), np.array(Pa), np.array(Pb), np.array(UV)


def predict(net, X, batch=128):
    net.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(X), batch):
            outs.append(to_np(net(torch.as_tensor(X[s:s + batch], device="cuda"))))
    net.train()
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def val_loss(net, X, Pa, Pb, UV, temporal, batch=128):
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(X), batch):
            y = label_batch(Pa[s:s + batch], UV[s:s + batch], Pb[s:s + batch] if temporal else None)
            l, _ = loss_fn(net(torch.as_tensor(X[s:s + batch], device="cuda")), y)
            tot += float(l) * len(X[s:s + batch])
            n += len(X[s:s + batch])
    net.train()
    return tot / n


def fit(net, X, Pa, Pb, UV, V, temporal, steps, seed, out_name, log):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    marks = {int(round(steps * f)) for f in (0.25, 0.5, 0.75, 1.0)}
    best, ck = None, {}
    for step in range(1, steps + 1):
        idx = rng.integers(len(X), size=64)
        y = label_batch(Pa[idx], UV[idx], Pb[idx] if temporal else None)
        loss, parts = loss_fn(net(torch.as_tensor(X[idx], device="cuda")), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 250 == 0:
            log.append({"model": out_name, "step": step, "loss": float(loss), **parts})
        if step in marks:
            v = val_loss(net, *V, temporal)
            ck[step] = v
            if best is None or v < best[1]:
                best = (step, v, {k: t.detach().clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[2])
    return {"checkpoint_val_loss": ck, "selected_step": best[0], "selected_val_loss": best[1]}


def cmd_readout(a):
    """Train B / C readouts on frozen caches (one schedule each; C layer chosen by VAL loss among 12 / 24 / final),
    then predict every cached evaluation population and condition."""
    t0 = time.monotonic()
    torch.manual_seed(a.seed)
    S = Store(a.samples, a.uv)
    cache = Path(a.cache)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep, log = {}, []
    for mode in ("static", "temporal"):
        temporal = mode == "temporal"
        kinds = ("static",) if not temporal else ("tfwd", "trev")
        for source in ("B", "C"):
            cands = [None] if source == "B" else [0, 1, 2]
            best = None
            for li in cands:
                def data(roles):
                    parts = [flatten(S, load_feats(cache, S, roles, k, source, li), k) for k in kinds]
                    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))
                X, Pa, Pb, UV = data({"TRAIN_ADAPT"})
                V = data({"VAL_SELECT"})
                torch.manual_seed(a.seed)
                net = (ReadB(temporal) if source == "B" else ReadC(temporal)).cuda()
                name = f"{source}_{mode}" + ("" if li is None else f"_L{LAYERS[li]}")
                fr = fit(net, X, Pa, Pb, UV, V, temporal, a.steps, a.seed, name, log)
                fr.update({"train_samples": int(len(X)), "val_samples": int(len(V[0])), "params": n_params(net)})
                rep[name] = fr
                print(name, fr["selected_step"], round(fr["selected_val_loss"], 4), f"{time.monotonic() - t0:.0f}s", flush=True)
                if best is None or fr["selected_val_loss"] < best[1]:
                    best = (name, fr["selected_val_loss"], net, li)
                del X, Pa, Pb, UV, V
            name, _, net, li = best
            key = f"{source}_{mode}"
            rep[key + "_selected"] = name
            torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f"{key}.pt")
            # predictions
            ev_kinds = ("static",) if not temporal else ("tfwd", "trev", "tdup")
            for role in (("EVAL_FRESH", "HIST_DEV", "VAL_SELECT") if not temporal else ("EVAL_FRESH", "VAL_SELECT")):
                for k in ev_kinds:
                    items = load_feats(cache, S, {role}, k, source, li)
                    if not items:
                        continue
                    X = np.concatenate([f for _, _, f in items])
                    pr = predict(net, X)
                    pr["pair"] = np.array([x["pair"] for x, ts, _ in items for _ in ts])
                    pr["t"] = np.concatenate([ts for _, ts, _ in items])
                    np.savez(out / f"pred__{key}__{role}__{k}.npz", **pr)
            if not temporal:
                zb = np.load(cache / "static__BLANK.npz")
                pr = predict(net, zb["vis"] if source == "B" else zb["hid"][:, li])
                np.savez(out / f"pred__{key}__BLANK.npz", **pr)
            del net
            torch.cuda.empty_cache()
    rep["log"] = log
    rep["wall_s"] = time.monotonic() - t0
    rep["memory"] = gpu_mem()
    (out / "readout.json").write_text(json.dumps(rep, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------- LoRA ---
def cmd_lora(a):
    """Stage 2 adaptation pilot (declared before execution): LoRA r16 / alpha 32 / dropout 0.05 on q, k, v, o of the
    LLM layers up to the C-selected readout layer; readout initialised from C's static readout; batch 8; lr 1e-4;
    warm-up 50 + cosine; steps from the declared rule; checkpoint by VAL_SELECT loss at 25/50/75/100%; static only."""
    t0 = time.monotonic()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    S = Store(a.samples, a.uv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    vlm = VLM()
    L = a.layer
    d0 = base_digest(vlm.model)                          # full depth, before any adapter
    vlm.set_layers(L)
    vlm.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    vlm.model.train()
    params = add_lora(vlm, L)
    rd = ReadC().cuda()
    rd.load_state_dict(torch.load(a.init, map_location="cuda"))
    opt = torch.optim.AdamW([{"params": params, "lr": 1e-4}, {"params": list(rd.parameters()), "lr": 1e-4}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    train = [(x, t) for x in S.role("TRAIN_ADAPT") for t in x["static"]]
    val = [(x, t) for x in S.role("VAL_SELECT") for t in x["static"]][::2]

    def batch_forward(items, grad):
        imgs = [[S.arr(x)["crop"][t]] for x, t in items]
        hh, _, _ = vlm.forward(imgs, "static", layers=(L,), grad=grad)
        return hh[:, 0]

    def labels(items):
        return label_batch(np.array([S.arr(x)["ref_rr"][t] for x, t in items]), np.array([S.arr(x)["uv"][t] for x, t in items]))

    def vloss():
        rd.eval()
        vlm.model.eval()
        tot = 0.0
        with torch.no_grad():
            for s in range(0, len(val), 16):
                it = val[s:s + 16]
                tot += float(loss_fn(rd(batch_forward(it, False)), labels(it))[0]) * len(it)
        rd.train()
        vlm.model.train()
        return tot / len(val)

    marks = {int(round(a.steps * f)) for f in (0.25, 0.5, 0.75, 1.0)}
    log, ck, best = [], {}, None
    for step in range(1, a.steps + 1):
        it = [train[i] for i in rng.integers(len(train), size=8)]
        loss, parts = loss_fn(rd(batch_forward(it, True)), labels(it))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params + list(rd.parameters()), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            log.append({"step": step, "loss": float(loss), **parts, "t": time.monotonic() - t0})
            print(json.dumps(log[-1]), flush=True)
        if step in marks:
            v = vloss()
            ck[step] = v
            print("VAL", step, v, flush=True)
            if best is None or v < best[1]:
                best = (step, v)
                torch.save({"lora": [p.detach().cpu() for p in params], "readout": {k: t.cpu() for k, t in rd.state_dict().items()}}, out / "best.pt")
    st = torch.load(out / "best.pt", map_location="cuda")
    with torch.no_grad():
        for p, q in zip(params, st["lora"]):
            p.copy_(q)
    rd.load_state_dict(st["readout"])
    rd.eval()
    vlm.model.eval()
    for role in ("EVAL_FRESH", "HIST_DEV", "VAL_SELECT"):
        for x in S.role(role):
            outs = []
            with torch.no_grad():
                for s in range(0, len(x["static"]), 16):
                    outs.append(to_np(rd(batch_forward([(x, t) for t in x["static"][s:s + 16]], False))))
            pr = {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}
            pr["pair"] = np.array([x["pair"]] * len(x["static"]))
            pr["t"] = np.array(x["static"])
            np.savez(out / f"part__{role}__{x['pair']}.npz", **pr)
        parts = sorted(out.glob(f"part__{role}__*.npz"))
        zs = [dict(np.load(p)) for p in parts]
        np.savez(out / f"pred__D_static__{role}__static.npz", **{k: np.concatenate([z[k] for z in zs]) for k in zs[0]})
        for p in parts:
            p.unlink()
    with torch.no_grad():
        hb, _, _ = vlm.forward([[np.full((256, 256, 3), 128, np.uint8)]], "static", layers=(L,))
        np.savez(out / "pred__D_static__BLANK.npz", **to_np(rd(hb[:, 0])))
    rep = {"layer": L, "steps": a.steps, "lora_params": int(sum(p.numel() for p in params)), "readout_params": n_params(rd),
           "checkpoint_val_loss": ck, "selected_step": best[0], "selected_val_loss": best[1], "log": log,
           "base_digest_before": d0, "base_digest_after": (vlm.set_layers(36), base_digest(vlm.model))[1], "wall_s": time.monotonic() - t0, "memory": gpu_mem(),
           "device": torch.cuda.get_device_name(0)}
    rep["base_unchanged"] = rep["base_digest_before"] == rep["base_digest_after"]
    (out / "lora.json").write_text(json.dumps(rep, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("stage0", "cache", "readout", "lora"):
        p = sp.add_parser(name)
        p.add_argument("--samples", required=True)
        p.add_argument("--uv", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=153)
        if name == "cache":
            p.add_argument("--batch", type=int, default=16)
        if name == "readout":
            p.add_argument("--cache", required=True)
            p.add_argument("--steps", type=int, default=2000)
        if name == "lora":
            p.add_argument("--layer", type=int, required=True)
            p.add_argument("--init", required=True)
            p.add_argument("--steps", type=int, required=True)
    a = ap.parse_args()
    {"stage0": cmd_stage0, "cache": cmd_cache, "readout": cmd_readout, "lora": cmd_lora}[a.cmd](a)


if __name__ == "__main__":
    main()
