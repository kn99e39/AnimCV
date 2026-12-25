"""W162 motion readout decoder: one architecture for every information path (declaration "task5_representation_study").

Per frame 24 joint queries and one body query.  Each block: attention among the queries of a frame, cross-attention to the evidence
tokens of that frame, attention over time per query, MLP.  The output is a rotation relative to the candidate motion, scaled by a
need gate per joint, so "no change" is the zero of the parametrisation; without a candidate the base is a fixed mean pose.
Evidence tokens keep their place in the crop (2D position encoding) and their share of the subject mask.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w161_geom as G  # noqa: E402

NJ, NQ, NREL = 24, 25, 14
KP_DIM, TOK_DIM = 7, 384
ROOT0 = torch.tensor([1.0, 0, 0, 0, -1.0, 0])                      # upright and facing the camera (6D: columns x, y)


def fourier(x, n, top):
    """x (...,k) in about [-1, 1] -> (..., 2kn) sin / cos features with frequencies up to `top` cycles per unit."""
    f = torch.exp(torch.linspace(0, math.log(top), n, device=x.device, dtype=x.dtype)) * math.pi
    a = x[..., None] * f
    return torch.cat([a.sin(), a.cos()], -1).flatten(-2)


class Attn(nn.Module):
    def __init__(self, d, h, dk=None):
        super().__init__()
        self.h, self.q, self.kv, self.o = h, nn.Linear(d, d), nn.Linear(dk or d, 2 * d), nn.Linear(d, d)

    def forward(self, x, y=None, mask=None):
        y = x if y is None else y
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(y).view(B, y.shape[1], 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=None if mask is None else mask[:, None, None, :])
        return self.o(z.transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.n1, self.sa = nn.LayerNorm(d), Attn(d, h)
        self.n2, self.ca = nn.LayerNorm(d), Attn(d, h)
        self.n3, self.ta = nn.LayerNorm(d), Attn(d, h)
        self.n4, self.mlp = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, e, em, tm):
        """x (B,T,Q,D); e (B*T,N,D) evidence, em (B*T,N) usable; tm (B,T) frames that exist."""
        B, T, Q, D = x.shape
        x = x + self.drop(self.sa(self.n1(x).view(B * T, Q, D)).view(B, T, Q, D))
        x = x + self.drop(self.ca(self.n2(x).view(B * T, Q, D), e, em).view(B, T, Q, D))
        y = self.n3(x).transpose(1, 2).reshape(B * Q, T, D)
        x = x + self.drop(self.ta(y, mask=tm.repeat_interleave(Q, 0)).view(B, Q, T, D).transpose(1, 2))
        return x + self.drop(self.mlp(self.n4(x)))


class MRD(nn.Module):
    """evidence: subset of {"kp", "tok", "smpl", "text"}; an empty tuple is the motion-prior arm P0."""

    def __init__(self, evidence=(), d=384, L=6, h=6, drop=0.1, tok_dim=TOK_DIM, mean6=None):
        super().__init__()
        self.evidence, self.d = tuple(evidence), d
        self.q_emb = nn.Parameter(torch.randn(NQ, d) * 0.02)
        self.cand = nn.Linear(6 + 3 + 1, d)
        self.cand_pos = nn.Linear(2 * 2 * 8, d)
        self.no_cand = nn.Parameter(torch.randn(NQ, d) * 0.02)
        self.cam = nn.Linear(3, d)
        self.time = nn.Linear(2 * 16, d)
        self.null = nn.Parameter(torch.randn(1, d) * 0.02)
        self.pos = nn.Linear(2 * 2 * 8, d)
        if "kp" in self.evidence:
            self.kp, self.kp_emb = nn.Linear(KP_DIM, d), nn.Parameter(torch.randn(35, d) * 0.02)
        if "tok" in self.evidence:
            self.tok = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, d))
            self.mask = nn.Linear(2, d)
        if "smpl" in self.evidence:
            self.smpl, self.smpl_emb = nn.Linear(6 + 3, d), nn.Parameter(torch.randn(NJ, d) * 0.02)
        if "text" in self.evidence:
            self.text = nn.Sequential(nn.LayerNorm(tok_dim), nn.Linear(tok_dim, d))
            self.text_pos = nn.Linear(2 * 16, d)
        self.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(L)])
        self.norm = nn.LayerNorm(d)
        self.rot, self.gate, self.err = nn.Linear(d, 6), nn.Linear(d, 1), nn.Linear(d, 2)
        self.rel = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, 7))
        nn.init.zeros_(self.rot.weight), nn.init.zeros_(self.rot.bias)
        nn.init.zeros_(self.gate.weight), nn.init.zeros_(self.gate.bias)
        self.register_buffer("id6", torch.tensor([1.0, 0, 0, 0, 1.0, 0]))
        m = torch.zeros(NJ, 6) + self.id6 if mean6 is None else torch.as_tensor(mean6, dtype=torch.float32).clone()
        m[0] = ROOT0
        self.register_buffer("mean6", m)

    def evidence_tokens(self, b):
        """-> (B*T,N,D), usable (B*T,N).  The null token is always usable, so frames without evidence stay defined."""
        B, T = b["tmask"].shape
        out, use = [self.null.expand(B * T, 1, -1)], [torch.ones(B * T, 1, dtype=torch.bool, device=b["tmask"].device)]
        fl = lambda x: x.reshape((B * T,) + x.shape[2:])                         # noqa: E731
        if "kp" in self.evidence:
            k = fl(b["kp"])
            out.append(self.kp(k) + self.kp_emb + self.pos(fourier(k[..., :2], 8, 32)))
            use.append((k[..., 6] > 0) & fl(b["use_kp"])[:, None])
        if "tok" in self.evidence:
            t = fl(b["tok"])
            out.append(self.tok(t) + self.pos(fourier(b["grid"], 8, 32))[None] + self.mask(fl(b["tokmask"])))
            u = fl(b["use_tok"])[:, None].expand(-1, t.shape[1])
            use.append(u & fl(b["tok_keep"]) if "tok_keep" in b else u)
        if "smpl" in self.evidence:
            out.append(self.smpl(fl(b["smpl"])) + self.smpl_emb)
            use.append(fl(b["use_tok"])[:, None].expand(-1, NJ))
        if "text" in self.evidence:
            x = b["text"]
            p = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)[:, None] / 256
            e = self.text(x) + self.text_pos(fourier(p, 16, 128))[None]
            out.append(e[:, None].expand(-1, T, -1, -1).reshape(B * T, x.shape[1], -1))
            use.append((b["text_ok"][:, None] & b["use_tok"][..., None]).reshape(B * T, -1))
        dt = self.null.dtype
        return torch.cat([o.to(dt) if not torch.is_autocast_enabled() else o for o in out], 1), torch.cat(use, 1)

    def forward(self, b):
        """b: cand6 (B,T,24,6) base pose, candpos (B,T,24,3), canduv (B,T,24,2), avail (B,T), has_cand (B,), cam (B,T,3), time (B,T), tmask (B,T)."""
        B, T = b["tmask"].shape
        hc = b["has_cand"].view(B, 1, 1, 1).float()
        q = self.cand(torch.cat([b["cand6"], b["candpos"], b["avail"][..., None, None].float().expand(B, T, NJ, 1)], -1)) + self.cand_pos(fourier(b["canduv"], 8, 32))
        q = torch.cat([q, q.mean(2, keepdim=True)], 2)
        x = hc * q + (1 - hc) * self.no_cand + self.q_emb + self.cam(b["cam"])[:, :, None] + self.time(fourier(b["time"][..., None] / 4, 16, 64))[:, :, None]
        e, em = self.evidence_tokens(b)
        for blk in self.blocks:
            x = blk(x, e, em, b["tmask"])
        x = self.norm(x)
        j = x[:, :, :NJ]
        with torch.autocast(x.device.type, enabled=False):
            jf = j.float()
            g = torch.sigmoid(self.gate(jf))
            g = torch.where(b["has_cand"].view(B, 1, 1, 1), g, torch.ones_like(g))
            d6 = self.rot(jf)
            base = torch.where(b["has_cand"].view(B, 1, 1, 1), b["cand6"].float(), self.mean6)
            R = G.t_rot6d_to_R(base) @ G.t_rot6d_to_R(self.id6 + g * d6)
            err = self.err(jf)
            w = jf[:, :, [20, 21]]
            rel = self.rel(torch.cat([w, w.flip(2), x[:, :, NJ:].float().expand(-1, -1, 2, -1)], -1)).flatten(2)       # L:7, R:7
        return {"R": R, "gate": g[..., 0], "err_cand": err[..., 0], "err_out": err[..., 1], "rel": rel}
