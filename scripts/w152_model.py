"""W152 Geometry-aware Motion VLM (experimental) and its learned controls.  Runs in ``animcv-qwen3vl:cu124`` on the
vislab70 RTX 3080 Ti only (``--gpus device=1``).

  D  candidate   HumanMotionState window -> GeometryEncoder -> GeometryProjector -> 25 geometry tokens + 25 query tokens
                 injected at dedicated placeholder positions of the FROZEN Qwen3-VL-8B-Instruct (NF4, bf16 compute;
                 revision 0c351dd0...).  The source RGB person crop (256x256 -> 64 visual tokens) enters through the
                 model's own visual path.  The readout sees ONLY the VLM hidden states at the 25 query positions.
  B  control     same encoder + a small transformer; geometry only (no source).
  C  control     B + WHAM's own per-frame HMR2 image feature (1024) and ViTPose keypoints (17x3) as two extra tokens.
  A  control     frozen WHAM (identity correction) -- evaluated by the analysis, not trained.

Trainable: encoder, projector (+ query vectors), readout (D); encoder, core, readout (B, C).  No LoRA, no unfreezing.

Commands: stage0 (feasibility + integrity probes), train (one bounded schedule; checkpoint rule on VAL_SELECT),
eval (predictions under the declared conditions; private arrays only).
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

import w152_geometry as GEO

SNAP = "/hf/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
GEO_TOKEN, QRY_TOKEN = "<|quad_start|>", "<|quad_end|>"
N_TOK = GEO.J + 1
D_ENC = 256
SUP = torch.tensor(GEO.SUP_MASK)
PROMPT = "Body geometry hypothesis (SMPL-24 joints, then whole-body motion): {geo}\nAnatomical readout: {qry}"


# ------------------------------------------------------------------------------------------- torch geometry ---
def from6d_t(x):
    a, b = x[..., :3], x[..., 3:]
    c0 = F.normalize(a, dim=-1)
    c1 = F.normalize(b - (c0 * b).sum(-1, keepdim=True) * c0, dim=-1)
    return torch.stack([c0, c1, torch.cross(c0, c1, dim=-1)], dim=-1)


def fk_t(local, rest):
    G, P = [local[:, 0]], [torch.zeros_like(rest[:, 0])]
    for k in range(1, GEO.J):
        p = GEO.PARENTS[k]
        G.append(G[p] @ local[:, k])
        P.append(P[p] + (G[p] @ rest[:, k, :, None])[..., 0])
    return torch.stack(P, 1)


# ------------------------------------------------------------------------------------------------- modules ---
class GeometryEncoder(nn.Module):
    """24 joint tokens + 1 whole-body token; explicit joint-identity and parent-identity embeddings."""

    def __init__(self, d=D_ENC, layers=2):
        super().__init__()
        self.jin, self.gin = nn.Linear(GEO.F_JOINT, d), nn.Linear(GEO.F_GLOBAL, d)
        self.ident = nn.Embedding(N_TOK, d)
        self.parent = nn.Embedding(N_TOK + 1, d)
        self.register_buffer("parent_idx", torch.tensor([p + 1 for p in GEO.PARENTS] + [N_TOK]), persistent=False)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.0, batch_first=True, norm_first=True), layers,
                                        enable_nested_tensor=False)

    def forward(self, jt, gt):
        x = torch.cat([self.jin(jt), self.gin(gt)[:, None]], 1)
        ids = torch.arange(N_TOK, device=x.device)
        return self.tf(x + self.ident(ids) + self.parent(self.parent_idx))


class Projector(nn.Module):
    """Encoder tokens -> LLM embedding space (fixed per-token RMS = measured text-embedding RMS) + 25 query tokens."""

    def __init__(self, hidden, rms, d=D_ENC):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1024), nn.GELU(), nn.Linear(1024, hidden))
        self.query = nn.Parameter(torch.randn(N_TOK, d) * 0.02)
        self.register_buffer("rms", torch.tensor(float(rms)), persistent=True)

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.rms

    def forward(self, z):
        return self.norm(self.net(z)), self.norm(self.net(self.query.expand(len(z), -1, -1)))


class Readout(nn.Module):
    def __init__(self, h_in, d=D_ENC):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(h_in), nn.Linear(h_in, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        self.delta, self.pos, self.rot, self.depth = nn.Linear(d, 6), nn.Linear(d, 3), nn.Linear(d, 6), nn.Linear(d, 1)
        nn.init.zeros_(self.delta.weight)
        with torch.no_grad():
            self.delta.bias.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0]))   # identity correction at initialisation

    def forward(self, h):
        z = self.trunk(h[:, : GEO.J])
        return {"delta6": self.delta(z), "pos": self.pos(z), "rot6": self.rot(z), "depth": self.depth(z)[..., 0]}


class SmallCore(nn.Module):
    def __init__(self, d=D_ENC, layers=6, extra=False):
        super().__init__()
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, batch_first=True, norm_first=True), layers,
                                        enable_nested_tensor=False)
        self.extra = extra
        if extra:
            self.hmr, self.kp = nn.Linear(1024, d), nn.Linear(51, d)
            self.kind = nn.Parameter(torch.zeros(2, d))

    def forward(self, z, batch):
        if self.extra:
            e = torch.stack([self.hmr(batch["hmr"]), self.kp(batch["kp"].flatten(1))], 1) + self.kind
            z = torch.cat([z, e], 1)
        return self.tf(z)[:, :N_TOK]


class Frozen:
    """Frozen Qwen3-VL with an embedding hook that writes the projected geometry/query tokens at their placeholders."""

    def __init__(self, layers=None, device="cuda"):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(SNAP)
        ip = self.processor.image_processor
        ip.size = {"shortest_edge": 256 * 256, "longest_edge": 256 * 256}
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            SNAP, device_map={"": device}, dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=False))
        self.model.requires_grad_(False)
        self.lm = self.model.model.language_model
        self.all_layers = list(self.lm.layers)
        self.hidden = self.model.config.text_config.hidden_size
        tok = self.processor.tokenizer
        self.geo_id, self.qry_id = tok.convert_tokens_to_ids(GEO_TOKEN), tok.convert_tokens_to_ids(QRY_TOKEN)
        self.inject = None
        self.lm.embed_tokens.register_forward_hook(self._hook)
        w = self.lm.embed_tokens.weight
        self.text_rms = float(w.float().pow(2).mean(-1).sqrt().median())
        self.set_layers(layers or len(self.all_layers))
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()                        # activates checkpointing only; the model has no active dropout
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(geo=GEO_TOKEN * N_TOK, qry=QRY_TOKEN * N_TOK)}]}],
            tokenize=False, add_generation_prompt=False)
        self.text = text

    def set_layers(self, k):
        self.layers = int(k)
        self.lm.layers = nn.ModuleList(self.all_layers[:k])
        self.lm.config.num_hidden_layers = k

    def _hook(self, mod, inp, out):
        if self.inject is None:
            return out
        ids = inp[0]
        geo, qry = self.inject
        gm, qm = ids == self.geo_id, ids == self.qry_id
        if int(gm.sum()) != geo.shape[0] * N_TOK or int(qm.sum()) != qry.shape[0] * N_TOK:
            raise RuntimeError("geometry/query placeholder count differs from the injected tokens")
        out = out.clone()
        out[gm] = geo.reshape(-1, geo.shape[-1]).to(out.dtype)
        out[qm] = qry.reshape(-1, qry.shape[-1]).to(out.dtype)
        return out

    def inputs(self, crops):
        from PIL import Image
        imgs = [Image.fromarray(np.asarray(c, np.uint8)) for c in crops]
        enc = self.processor(text=[self.text] * len(imgs), images=imgs, return_tensors="pt")
        return {k: v.to(self.model.device) for k, v in enc.items()}

    def __call__(self, geo, qry, crops, enc=None):
        enc = enc or self.inputs(crops)
        self.inject = (geo, qry)
        try:
            out = self.model.model(**enc, use_cache=False)
        finally:
            self.inject = None
        h = out.last_hidden_state
        qm = enc["input_ids"] == self.qry_id
        return h[qm].view(len(crops), N_TOK, -1).float(), enc


class Net(nn.Module):
    def __init__(self, kind, frozen=None):
        super().__init__()
        self.kind = kind
        self.enc = GeometryEncoder()
        if kind == "D":
            self.proj = Projector(frozen.hidden, frozen.text_rms)
            self.read = Readout(frozen.hidden)
            object.__setattr__(self, "frozen", frozen)
        else:
            self.core = SmallCore(extra=(kind == "C"))
            self.read = Readout(D_ENC)

    def forward(self, b, return_hidden=False):
        z = self.enc(b["jt"], b["gt"])
        if self.kind == "D":
            geo, qry = self.proj(z)
            h, _ = self.frozen(geo, qry, b["crop"])
        else:
            h = self.core(z, b)
        out = self.read(h)
        if return_hidden:
            out["hidden"] = h
        return out


def n_params(m):
    return int(sum(p.numel() for p in m.parameters() if p.requires_grad))


# ---------------------------------------------------------------------------------------------------- data ---
class Pairs:
    """In-memory paired arrays (``w152_data build``) for one population."""

    KEYS = ("wham_local", "wham_rest", "ref_local", "ref_rest", "ref_rr", "wham_present", "ref_valid", "assoc", "sample_valid",
            "crop", "crop_inside", "hmr_feat", "kp2d", "native_frame")

    def __init__(self, root, roles):
        idx = json.loads((Path(root) / "index.json").read_text())
        self.meta = [p for p in idx["pairs"] if p["role"] in roles and p["samples"] > 0]
        self.arr = []
        for p in self.meta:
            z = np.load(Path(root) / f"{p['pair']}.npz")
            self.arr.append({k: z[k] for k in self.KEYS})
        self.samples = [(i, int(t)) for i, a in enumerate(self.arr) for t in np.where(a["sample_valid"])[0]]

    def geo_valid(self, i, src):
        a = self.arr[i]
        return (a["wham_present"] & a["assoc"]) if src == "wham" else (a["ref_valid"] & a["assoc"])

    def item(self, i, t, geo="wham", g=None, src=None, rng=None, k=None, no_temporal=False, blank=False):
        """One sample.  geo: wham | ref | perturb; g: geometry frame (default t); src: (pair, frame) of the source."""
        a = self.arr[i]
        g = t if g is None else g
        valid = self.geo_valid(i, "wham" if geo == "wham" else "ref")
        idx, ok = GEO.window_index(g, valid)
        if no_temporal:
            idx, ok = np.full(GEO.WINDOW, g), np.eye(GEO.WINDOW)[GEO.HALF]
        local = (a["wham_local"] if geo == "wham" else a["ref_local"])[idx]
        D_syn, joints = None, []
        if geo == "perturb":
            local, D_syn, joints = GEO.perturb(local, rng, k=k)
        rest_c = a["wham_rest"][g]
        jt, gt = GEO.tokens(local, rest_c, ok)
        R_in = local[GEO.HALF]
        si, st = src if src is not None else (i, t)
        s = self.arr[si]
        crop = np.full((256, 256, 3), 128, np.uint8) if blank else s["crop"][st]
        hmr = np.zeros(1024, np.float32) if blank else s["hmr_feat"][st].astype(np.float32)
        kp = np.zeros((17, 3), np.float32) if blank else s["kp2d"][st]
        return {"jt": jt, "gt": gt, "crop": crop, "hmr": hmr, "kp": kp, "R_in": R_in, "R_ref": a["ref_local"][t],
                "rest_ref": a["ref_rest"][t], "rest_in": rest_c, "delta": GEO.delta(R_in, a["ref_local"][t]),
                "pos_in": GEO.fk_rr(R_in, rest_c), "R_in_c6": GEO.to6d(R_in), "perturbed": joints}


def collate(items, device):
    b = {"crop": [it["crop"] for it in items]}
    for k in ("jt", "gt", "hmr", "kp", "R_in", "R_ref", "rest_ref", "rest_in", "delta", "pos_in", "R_in_c6"):
        b[k] = torch.as_tensor(np.stack([it[k] for it in items]), dtype=torch.float32, device=device)
    return b


def train_items(P, rng, n):
    out = []
    for _ in range(n):
        i, t = P.samples[rng.integers(len(P.samples))]
        u = rng.random()
        if u < 0.5:
            out.append(P.item(i, t, "wham"))
        else:
            out.append(P.item(i, t, "perturb", rng=rng, k=0 if u >= 0.9 else None))
    return out


def loss_fn(o, b):
    Dp = from6d_t(o["delta6"])
    sup = SUP.to(Dp.device)
    l_rot = ((Dp - b["delta"]) ** 2).sum((-1, -2))[:, sup].mean()
    Rc = torch.where(sup[None, :, None, None], b["R_in"] @ Dp, b["R_in"])
    P_c, P_r = fk_t(Rc, b["rest_ref"]), fk_t(b["R_ref"], b["rest_ref"])
    l_fk = (P_c - P_r).norm(dim=-1).mean()
    l_pos = (o["pos"] - b["pos_in"]).abs().mean()
    l_r6 = F.mse_loss(o["rot6"], b["R_in_c6"])
    l_dep = F.binary_cross_entropy_with_logits(o["depth"], (b["pos_in"][..., 2] > 0).float())
    total = l_rot + 2.0 * l_fk + 0.5 * (5.0 * l_pos + l_r6 + 0.2 * l_dep)
    return total, {"rot": l_rot.item(), "fk_m": l_fk.item(), "pos_m": l_pos.item(), "r6": l_r6.item(), "dep": l_dep.item()}


def val_error(net, P, device, batch, stride=2):
    """Checkpoint rule metric: mean supervised-joint rotation error (deg) after correction, VAL_SELECT authentic."""
    net.eval()
    errs = []
    with torch.no_grad():
        smp = P.samples[::stride]
        for s in range(0, len(smp), batch):
            b = collate([P.item(i, t, "wham") for i, t in smp[s:s + batch]], device)
            o = net(b)
            Rc = b["R_in"] @ from6d_t(o["delta6"])
            e = GEO.rel_deg(Rc.cpu().numpy(), b["R_ref"].cpu().numpy())[:, GEO.SUP_MASK]
            errs.append(e.mean(1))
    net.train()
    return float(np.concatenate(errs).mean())


# --------------------------------------------------------------------------------------------- integrity ---
def frozen_digest(model):
    h = hashlib.sha256()
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        h.update(name.encode())
        h.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        qs = getattr(t, "quant_state", None)
        if qs is not None:
            h.update(qs.absmax.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def gpu_mem():
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


# ------------------------------------------------------------------------------------------------- stage0 ---
def dummy_items(n, crop, rng):
    out = []
    for _ in range(n):
        local = GEO.axis_angle(rng.normal(size=(GEO.WINDOW, GEO.J, 3)), rng.uniform(0, 30, size=(GEO.WINDOW, GEO.J)))
        rest = rng.normal(scale=0.08, size=(GEO.J, 3))
        rest[0] = 0
        jt, gt = GEO.tokens(local, rest, np.ones(GEO.WINDOW))
        R_ref = local[GEO.HALF] @ GEO.axis_angle(rng.normal(size=(GEO.J, 3)), rng.uniform(0, 20, size=GEO.J))
        out.append({"jt": jt, "gt": gt, "crop": crop, "hmr": np.zeros(1024, np.float32), "kp": np.zeros((17, 3), np.float32),
                    "R_in": local[GEO.HALF], "R_ref": R_ref, "rest_ref": rest, "rest_in": rest, "delta": GEO.delta(local[GEO.HALF], R_ref),
                    "pos_in": GEO.fk_rr(local[GEO.HALF], rest), "R_in_c6": GEO.to6d(local[GEO.HALF])})
    return out


def cmd_stage0(a):
    """Feasibility and integrity on the authorised GPU with synthetic geometry and one real 3DPW TRAIN crop.

    Layer rule (declared before measurement): largest K in (36, 24, 18) whose measured training step (batch 8)
    is <= 2.0 s; otherwise K = 18.  Steps = min(1500, floor(2000 s / step)).
    """
    from PIL import Image
    t0 = time.monotonic()
    rng = np.random.default_rng(0)
    img = Image.open(a.image).convert("RGB")
    w, h = img.size
    s = min(w, h) // 2
    crop = np.asarray(img.crop((w // 2 - s // 2, h // 2 - s // 2, w // 2 + s // 2, h // 2 + s // 2)).resize((256, 256), Image.BILINEAR))
    torch.cuda.reset_peak_memory_stats()
    fz = Frozen(device="cuda")
    rep = {"load_s": time.monotonic() - t0, "after_load": gpu_mem(), "text_embedding_rms_median": fz.text_rms, "hidden": fz.hidden,
           "layers_total": len(fz.all_layers), "geo_token_id": fz.geo_id, "query_token_id": fz.qry_id}
    enc = fz.inputs([crop])
    ids = enc["input_ids"][0]
    gpos = torch.where(ids == fz.geo_id)[0].tolist()
    qpos = torch.where(ids == fz.qry_id)[0].tolist()
    rep["tokens"] = {"sequence_length": int(len(ids)), "image_grid_thw": enc["image_grid_thw"][0].tolist(),
                     "image_tokens": int((ids == fz.model.config.image_token_id).sum()), "geometry_tokens": len(gpos), "query_tokens": len(qpos),
                     "geometry_positions_contiguous": gpos == list(range(gpos[0], gpos[0] + N_TOK)),
                     "query_positions_contiguous": qpos == list(range(qpos[0], qpos[0] + N_TOK)), "queries_after_geometry": qpos[0] > gpos[-1],
                     "placeholder_text_occurrences_in_template": fz.text.count(GEO_TOKEN) + fz.text.count(QRY_TOKEN)}
    torch.manual_seed(0)
    net = Net("D", fz).cuda()
    rep["trainable_params"] = {"D": n_params(net), "D_encoder": n_params(net.enc), "D_projector": n_params(net.proj), "D_readout": n_params(net.read),
                               "B": n_params(Net("B")), "C": n_params(Net("C"))}
    rep["frozen_params_requiring_grad"] = int(sum(p.requires_grad for p in fz.model.parameters()))
    digest0 = frozen_digest(fz.model)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    timing = {}
    for K in (36, 24, 18):
        fz.set_layers(K)
        torch.cuda.reset_peak_memory_stats()
        times = []
        for step in range(4):
            b = collate(dummy_items(8, crop, rng), "cuda")
            torch.cuda.synchronize()
            t = time.monotonic()
            loss, _ = loss_fn(net(b), b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            torch.cuda.synchronize()
            times.append(time.monotonic() - t)
        mem_train = gpu_mem()
        with torch.no_grad():
            b = collate(dummy_items(16, crop, rng), "cuda")
            torch.cuda.synchronize()
            t = time.monotonic()
            net(b)
            torch.cuda.synchronize()
            ev = time.monotonic() - t
        timing[K] = {"train_step_s_batch8": float(np.median(times[1:])), "eval_s_batch16": ev, "memory_train": mem_train}
        print(K, timing[K], flush=True)
    rep["timing"] = timing
    K = next((k for k in (36, 24, 18) if timing[k]["train_step_s_batch8"] <= 2.0), 18)
    steps = int(min(1500, math.floor(2000 / timing[K]["train_step_s_batch8"])))
    rep["selected"] = {"layers": K, "steps": steps, "rule": cmd_stage0.__doc__.strip().splitlines()[2:4]}
    fz.set_layers(K)
    # gradient path: trainable modules receive gradient, frozen model none
    b = collate(dummy_items(4, crop, rng), "cuda")
    opt.zero_grad(set_to_none=True)
    loss_fn(net(b), b)[0].backward()
    g = {n: (float(sum(p.grad.norm() ** 2 for p in m.parameters() if p.grad is not None)) ** 0.5) for n, m in (("encoder", net.enc), ("projector", net.proj), ("readout", net.read))}
    rep["gradient_norms"] = g
    rep["frozen_params_with_grad"] = int(sum(p.grad is not None for p in fz.model.parameters()))
    opt.zero_grad(set_to_none=True)
    # consumption / dependence probes (eval mode, no grad)
    net.eval()
    with torch.no_grad():
        o1 = net(b, return_hidden=True)
        b2 = dict(b)
        b2["jt"] = b["jt"][torch.tensor([1, 2, 3, 0])]
        o2 = net(b2, return_hidden=True)
        b3 = dict(b)
        b3["crop"] = [np.full((256, 256, 3), 128, np.uint8)] * len(b["crop"])
        o3 = net(b3, return_hidden=True)
        perm = torch.randperm(GEO.J)
        b4 = dict(b)
        b4["jt"] = b["jt"][:, perm]
        o4 = net(b4, return_hidden=True)
        hz = net.read(torch.zeros_like(o1["hidden"]))
    rep["dependence"] = {
        "query_hidden_change_when_geometry_changes": float((o1["hidden"] - o2["hidden"]).abs().mean()),
        "query_hidden_change_when_source_blank": float((o1["hidden"] - o3["hidden"]).abs().mean()),
        "query_hidden_change_when_joint_order_permuted": float((o1["hidden"] - o4["hidden"]).abs().mean()),
        "readout_change_when_hidden_zeroed": float((o1["delta6"] - hz["delta6"]).abs().mean() + (o1["pos"] - hz["pos"]).abs().mean()),
        "readout_input": "VLM last hidden state (after final norm) at the 25 query positions only; no encoder skip path"}
    rep["frozen_digest_before"] = digest0
    rep["frozen_digest_after"] = frozen_digest(fz.model)
    rep["frozen_unchanged"] = rep["frozen_digest_before"] == rep["frozen_digest_after"]
    rep["wall_s"] = time.monotonic() - t0
    rep["memory_final"] = gpu_mem()
    rep["device"] = torch.cuda.get_device_name(0)
    Path(a.out).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep[k] for k in ("tokens", "trainable_params", "selected", "gradient_norms", "dependence", "frozen_unchanged", "wall_s")}, indent=1))


# -------------------------------------------------------------------------------------------------- train ---
def cmd_train(a):
    t0 = time.monotonic()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    fz = None
    if a.kind == "D":
        fz = Frozen(layers=a.layers)
        digest0 = frozen_digest(fz.model)
    tr = Pairs(a.data, {"TRAIN_ADAPT"})
    va = Pairs(a.data, {"VAL_SELECT"})
    net = Net(a.kind, fz).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    warm = 50
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    marks = sorted({int(round(a.steps * f)) for f in (0.25, 0.5, 0.75, 1.0)})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log, ckpts, best = [], {}, None
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, a.steps + 1):
        b = collate(train_items(tr, rng, a.batch), "cuda")
        loss, parts = loss_fn(net(b), b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 25 == 0:
            log.append({"step": step, "loss": loss.item(), **parts, "t": time.monotonic() - t0})
            print(json.dumps(log[-1]), flush=True)
        if step in marks:
            v = val_error(net, va, "cuda", 16)
            ckpts[step] = v
            print("VAL", step, v, flush=True)
            if best is None or v < best[1]:
                best = (step, v)
                torch.save({k: v_.detach().cpu() for k, v_ in net.state_dict().items()}, out / "best.pt")
    rep = {"kind": a.kind, "seed": a.seed, "steps": a.steps, "batch": a.batch, "lr": a.lr, "layers": a.layers if a.kind == "D" else None,
           "trainable_params": n_params(net), "train_samples": len(tr.samples), "val_samples": len(va.samples),
           "train_pairs": len(tr.meta), "val_pairs": len(va.meta), "checkpoint_val_error_deg": ckpts, "selected_step": best[0],
           "selected_val_error_deg": best[1], "log": log, "wall_s": time.monotonic() - t0, "memory": gpu_mem(),
           "device": torch.cuda.get_device_name(0), "best_sha256": hashlib.sha256((out / "best.pt").read_bytes()).hexdigest()}
    if fz is not None:
        rep["frozen_digest_before"] = digest0
        rep["frozen_digest_after"] = frozen_digest(fz.model)
        rep["frozen_unchanged"] = digest0 == rep["frozen_digest_after"]
    (out / "train.json").write_text(json.dumps(rep, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------- eval ---
def conditions(P, kind, role):
    """Deterministic evaluation conditions -> list of (name, [item kwargs]).  Counterfactuals use every 3rd sample."""
    rng_map = np.random.default_rng(1520)
    full = P.samples
    sub = P.samples[::3]
    by_pair = {}
    for i, t in P.samples:
        by_pair.setdefault(i, []).append(t)
    seq_of = [m["sequence"] for m in P.meta]

    def far(i, t):
        ts = np.array(by_pair[i])
        c = ts[np.abs(ts - t) >= 45]
        return None if len(c) == 0 else int(c[np.argmin(np.abs(c - ((t + 75) if t + 75 <= ts.max() else t - 75)))])

    def other(i, t):
        cands = [j for j in by_pair if seq_of[j] != seq_of[i]]
        if not cands:
            return None
        j = cands[(i * 7 + t) % len(cands)]
        ts = by_pair[j]
        return j, ts[min(len(ts) - 1, int(round((t - min(by_pair[i])) / max(1, max(by_pair[i]) - min(by_pair[i])) * (len(ts) - 1))))]

    C = {"matched": [dict(i=i, t=t) for i, t in full],
         "synthetic": [dict(i=i, t=t, geo="perturb", seed=1_000_000 + n) for n, (i, t) in enumerate(full)],
         "correct_hypothesis": [dict(i=i, t=t, geo="ref") for i, t in sub],
         "no_temporal": [dict(i=i, t=t, no_temporal=True) for i, t in sub]}
    if role == "HIST_DEV":
        return {k: C[k] for k in ("matched",)}
    swaps = [(i, t, far(i, t)) for i, t in sub]
    C["swap_geometry"] = [dict(i=i, t=t, g=f) for i, t, f in swaps if f is not None]
    if kind in ("C", "D"):
        C["swap_source_same_seq"] = [dict(i=i, t=t, src=(i, f)) for i, t, f in swaps if f is not None]
        C["swap_source_other_seq"] = [dict(i=i, t=t, src=other(i, t)) for i, t in sub if other(i, t) is not None]
        C["blank_source"] = [dict(i=i, t=t, blank=True) for i, t in sub]
        C["synthetic_swap_source"] = [dict(i=i, t=t, geo="perturb", seed=1_000_000 + n, src=(i, f))
                                      for n, (i, t) in enumerate(full) if (n % 3 == 0) and (f := far(i, t)) is not None]
    return C


def make(P, c):
    kw = dict(c)
    seed = kw.pop("seed", None)
    i, t = kw.pop("i"), kw.pop("t")
    it = P.item(i, t, rng=np.random.default_rng(seed) if seed is not None else None, **kw)
    it["id"] = (i, t)
    return it


def cmd_eval(a):
    t0 = time.monotonic()
    fz = None
    if a.kind == "D":
        fz = Frozen(layers=a.layers)
        fz.model.eval()
    net = Net(a.kind, fz).cuda()
    net.load_state_dict(torch.load(Path(a.ckpt), map_location="cuda"))
    net.eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"kind": a.kind, "conditions": {}}
    jobs = [(r, a.data) for r in a.roles.split(",")] + ([("HIST_DEV", a.hist_data)] if a.hist_data else [])
    for role, root in jobs:
        P = Pairs(root, {role})
        for name, cs in conditions(P, a.kind, role).items():
            res = {"pair": [], "t": [], "delta6": [], "pos": [], "depth": [], "perturbed": [], "R_in": [], "src": []}
            with torch.no_grad():
                for s in range(0, len(cs), a.batch):
                    items = [make(P, c) for c in cs[s:s + a.batch]]
                    o = net(collate(items, "cuda"))
                    res["delta6"].append(o["delta6"].float().cpu().numpy())
                    res["pos"].append(o["pos"].float().cpu().numpy())
                    res["depth"].append(o["depth"].float().cpu().numpy())
                    for c, it in zip(cs[s:s + a.batch], items):
                        res["pair"].append(c["i"])
                        res["t"].append(c["t"])
                        res["R_in"].append(it["R_in"])
                        m = np.zeros(GEO.J, bool)
                        m[list(it["perturbed"])] = True
                        res["perturbed"].append(m)
                        res["src"].append(c.get("src") or (c["i"], c["t"]))
            arr = {k: (np.concatenate(v) if k in ("delta6", "pos", "depth") else np.asarray(v)) for k, v in res.items()}
            np.savez(out / f"{role}__{name}.npz", pairs=np.array([m["pair"] for m in P.meta]), **arr)
            rep["conditions"][f"{role}/{name}"] = len(cs)
            print(role, name, len(cs), f"{time.monotonic() - t0:.0f}s", flush=True)
    rep["wall_s"] = time.monotonic() - t0
    rep["memory"] = gpu_mem()
    (out / "eval.json").write_text(json.dumps(rep, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage0")
    p.add_argument("--image", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("train")
    for k, d in (("--kind", None), ("--data", None), ("--out", None)):
        p.add_argument(k, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=152)
    p = sub.add_parser("eval")
    for k in ("--kind", "--data", "--ckpt", "--out", "--roles"):
        p.add_argument(k, required=True)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--hist-data", default=None)
    a = ap.parse_args()
    {"stage0": cmd_stage0, "train": cmd_train, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
