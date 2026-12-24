"""W161 RGM (relation-grounded motion) model: arms M0 / NOR / FULL (declaration "model")."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402

HAND_EV = {"L": [9, 29, 30, 31], "R": [10, 32, 33, 34]}
FACE_EV = [0, 1, 2, 3, 4, 23, 24, 25, 26, 27, 28]
WRIST = {"L": 20, "R": 21}
NCLS = len(C.CLASSES)


def ref_joint(ref, h):
    o = "R" if h == "L" else "L"
    return {"face": 15, "head": 15, "neck": 12, "own_shoulder": 16 if h == "L" else 17, "other_shoulder": 17 if h == "L" else 16,
            "chest": 9, "other_hand": WRIST[o]}[ref]


CLS_HAND = [c.split(":")[0] for c in C.CLASSES]
CLS_REF = [c.split(":")[1] for c in C.CLASSES]
CLS_HJ = [WRIST[h] for h in CLS_HAND]
CLS_RJ = [ref_joint(r, h) for h, r in zip(CLS_HAND, CLS_REF)]


def time_embedding(t, d):
    """t (B,T) seconds -> (B,T,d) sinusoidal, periods 0.05 s .. 20 s."""
    half = d // 2
    freqs = torch.exp(torch.linspace(math.log(2 * math.pi / 0.05), math.log(2 * math.pi / 20.0), half, device=t.device))
    a = t[..., None] * freqs
    return torch.cat([torch.sin(a), torch.cos(a)], -1)


class Attn(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Factorised block: spatial attention within a frame, temporal attention within a token, MLP (pre-norm)."""

    def __init__(self, d, h):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(d), Attn(d, h)
        self.n2, self.ta = nn.LayerNorm(d), Attn(d, h)
        self.n3 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, N, D = x.shape
        x = x + self.sa(self.n1(x).reshape(B * T, N, D)).reshape(B, T, N, D)
        y = self.n2(x).transpose(1, 2).reshape(B * N, T, D)
        x = x + self.ta(y).reshape(B, N, T, D).transpose(1, 2)
        return x + self.mlp(self.n3(x))


class RGM(nn.Module):
    def __init__(self, arm, d=256, L=6, H=4):
        super().__init__()
        assert arm in ("M0", "NOR", "FULL")
        self.arm, self.d = arm, d
        self.ckpt = False
        self.use_ev = arm != "M0"
        self.j_in = nn.Linear(10, d)
        self.j_emb = nn.Parameter(torch.randn(24, d) * 0.02)
        if self.use_ev:
            self.e_in = nn.Linear(G.N_EV_FEAT, d)
            self.e_emb = nn.Parameter(torch.randn(C.K, d) * 0.02)
            self.vis = nn.Linear(d, 2)
        self.blocks = nn.ModuleList([Block(d, H) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 7)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.cls_emb = nn.Parameter(torch.randn(NCLS, d) * 0.02)
        self.rel = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 5))
        if arm == "FULL":
            self.r_in = nn.ModuleDict({h: nn.Linear(7 + 28, d) for h in ("L", "R")})
            for m in self.r_in.values():
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        self.register_buffer("id6", torch.tensor([1.0, 0, 0, 0, 1.0, 0]))

    # ------------------------------------------------------------------ pieces
    def embed(self, b):
        B, T = b["avail"].shape
        te = time_embedding(b["time"], self.d)[:, :, None]
        jt = torch.cat([b["init6d"], b["initpos"], b["avail"][:, :, None, None].expand(B, T, 24, 1)], -1)
        x = self.j_in(jt) + self.j_emb + te
        if self.use_ev:
            e = self.e_in(b["ev"]) + self.e_emb + te
            x = torch.cat([x, e], 2)
        return x

    def trunk(self, x):
        for blk in self.blocks:
            if self.ckpt and torch.is_grad_enabled():                 # checkpointing in batch chunks: same result, less memory
                x = torch.cat([checkpoint(blk, c, use_reentrant=False) for c in x.chunk(4)])
            else:
                x = blk(x)
        return self.norm(x)

    def heads(self, x, b):
        Jt = x[:, :, :24]
        o = self.out(Jt).float()
        with torch.autocast(x.device.type, enabled=False):              # rotations stay float32 (matmul would autocast to bf16)
            R = G.t_rot6d_to_R(b["init6d"].float()) @ G.t_rot6d_to_R(o[..., :6] + self.id6)
        out = {"R": R, "logscale": o[..., 6], "res6": o[..., :6]}
        hand = Jt[:, :, CLS_HJ]
        ref = Jt[:, :, CLS_RJ]
        if self.use_ev:
            E = x[:, :, 24:]
            hev = {h: E[:, :, HAND_EV[h]].mean(2) for h in ("L", "R")}
            fev = E[:, :, FACE_EV].mean(2)
            hand = hand + torch.stack([hev[h] for h in CLS_HAND], 2)
            radd = []
            for h, r in zip(CLS_HAND, CLS_REF):
                if r in ("face", "head"):
                    radd.append(fev)
                elif r == "other_hand":
                    radd.append(hev["R" if h == "L" else "L"])
                else:
                    radd.append(torch.zeros_like(fev))
            ref = ref + torch.stack(radd, 2)
            out["vis"] = self.vis(E).float()
        hand = hand + self.cls_emb
        h3 = torch.cat([hand, ref, hand * ref], -1)
        rl = (checkpoint(self.rel, h3, use_reentrant=False) if self.ckpt and torch.is_grad_enabled() else self.rel(h3)).float()
        out["rel_logit"], out["phase_logit"] = rl[..., 0], rl[..., 1:]
        return out

    @staticmethod
    def r_features(coupling, phase_p):
        """coupling (B,T,14) in [0,1], phase_p (B,T,14,4) -> {'L': (B,T,35), 'R': (B,T,35)}."""
        out = {}
        for h, sl in (("L", slice(0, 7)), ("R", slice(7, 14))):
            out[h] = torch.cat([coupling[..., sl], phase_p[..., sl, :].flatten(-2)], -1)
        return out

    def forward(self, b, r_mode="pred", r_override=None):
        """r_mode for FULL: 'pred' (detached pass-U prediction), 'gt' (b['active'], b['phase']), 'zero', or
        'given' with r_override = (coupling, phase_p)."""
        x0 = self.embed(b)
        u = self.heads(self.trunk(x0), b)
        if self.arm != "FULL":
            return u
        if r_mode == "pred":
            cp, pp = torch.sigmoid(u["rel_logit"]).detach(), torch.softmax(u["phase_logit"], -1).detach()
        elif r_mode == "gt":
            cp, pp = b["active"].float(), F.one_hot(b["phase"].long(), 4).float()
        elif r_mode == "zero":
            cp, pp = torch.zeros_like(u["rel_logit"]), torch.zeros_like(u["phase_logit"])
        else:
            cp, pp = r_override
        g = self._pass_g(x0, b, cp, pp)
        g["pass_u"] = u
        g["r_in"] = (cp, pp)
        return g

    def _pass_g(self, x0, b, cp, pp):
        rf = self.r_features(cp, pp)
        add = torch.zeros_like(x0)
        for h in ("L", "R"):
            e = self.r_in[h](rf[h].to(x0.dtype))[:, :, None]
            idx = torch.zeros(x0.shape[2], device=x0.device, dtype=x0.dtype)
            idx[list(C.ARM_CHAIN[h])] = 1
            if self.use_ev:
                idx[[24 + i for i in HAND_EV[h]]] = 1
            add = add + e * idx[None, None, :, None]
        return self.heads(self.trunk(x0 + add), b)

    def forward_mixed(self, b, p=(0.3, 0.5, 0.2), gen=None):
        """Training for FULL: per sample R input GT / detached prediction / zeros with the declared probabilities."""
        x0 = self.embed(b)
        u = self.heads(self.trunk(x0), b)
        B = x0.shape[0]
        r = torch.rand(B, device=x0.device, generator=gen)
        gt_m = (r < p[0]).float()[:, None, None]
        pr_m = ((r >= p[0]) & (r < p[0] + p[1])).float()[:, None, None]
        cp = gt_m * b["active"].float() + pr_m * torch.sigmoid(u["rel_logit"]).detach()
        pp = gt_m[..., None] * F.one_hot(b["phase"].long(), 4).float() + pr_m[..., None] * torch.softmax(u["phase_logit"], -1).detach()
        g = self._pass_g(x0, b, cp, pp)
        g["pass_u"] = u
        return g
