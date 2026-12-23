"""W158 Stage 1/2 training and inference (vislab70 RTX 3080 Ti, device 1 only; WHAM env, torch 1.11).

  pretrain   geometry prior on GT motion + controlled corruption (AMASS train subsets + 3DPW TRAIN GT tracks);
             smoke gate at --gate_at (declared), continues to --steps only if the gate passes
  finetune   --variant B | C | D: from the common pretrained state, the same real-HMR (P_H VAL_FIT) + synthetic mixed
             schedule; C adds frozen vision-encoder tokens, D frozen VLM layer-24 latents (identical projection
             capacity); checkpoint chosen on P_H VAL_SELECT MPJPE only
  predict    centre-row predictions for every evaluated real row, with temporal / visual counterfactuals
  synth      held-out synthetic recovery (AMASS validation subsets, 3DPW TEST GT; evaluation only)
Outputs (checkpoints, predictions) stay private on vislab70.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import w158_core as C  # noqa: E402

T = C.torch_parts()
W = Path("/ssd/nd/animcv-w158")
TRACKS = Path("/ssd/nd/animcv-w157/data/tracks")
SEQ3DPW = Path("/ssd/nd/animcv-data/datasets/3dpw/sequenceFiles")
DEV = "cuda"
L, CEN = C.L_WIN, C.CENTRE
SYN_STRIDES, SYN_P = (1, 2, 3, 5, 6), (0.15, 0.15, 0.30, 0.25, 0.15)   # 30, 15, 10, 6, 5 fps
REAL_STRIDES, REAL_P = (1, 2), (0.6, 0.4)                            # 10 fps (native VAL rows), 5 fps
P_AMASS = 0.6
CTX_DROP = 0.10
FEAT_DROP = 0.20
FEAT_SRC = {"C": "A", "D": "B24"}


def log(f, **k):
    k["t"] = time.time()
    with open(f, "a") as h:
        h.write(json.dumps(k) + "\n")
    print(json.dumps(k), flush=True)


# ------------------------------------------------------------------------------------------- GT corpora ---
class Store:
    """Flat row store with segment (clip / track) boundaries."""

    def __init__(self, P, t, conf, known, ok, off, src, G=None, fid=None):
        self.P, self.t, self.conf, self.known, self.ok = P, t, conf, known, ok
        self.off = np.asarray(off)
        self.len = np.diff(self.off)
        self.src = np.asarray(src)
        self.G = G
        self.fid = fid

    def sample(self, rng, n, strides, sp, segs=None):
        segs = np.arange(len(self.len)) if segs is None else np.asarray(segs)
        w = self.len[segs].astype(float)
        seg = segs[rng.choice(len(segs), n, p=w / w.sum())]
        st = rng.choice(strides, n, p=sp)
        span = st * (L - 1)
        start = np.floor(rng.random(n) * np.maximum(self.len[seg] - span, 1)).astype(int)
        idx = self.off[seg][:, None] + start[:, None] + st[:, None] * np.arange(L)[None]
        inside = idx < self.off[seg + 1][:, None]
        return np.where(inside, idx, self.off[seg][:, None]), inside


def gt_store(split_3dpw="train", amass_split="train"):
    z = np.load(W / f"data/gt_amassfull_{amass_split}.npz")
    Pa, o = z["P"], z["off"]                                         # read each npz member ONCE
    n = len(Pa)
    P, t = [Pa], [z["t"]]
    conf, known = [np.zeros((n, C.J), np.float32)], [np.zeros((n, C.J), np.float32)]
    ok, off, src = [np.ones(n, bool)], list(o), [0] * (len(o) - 1)
    if split_3dpw:
        import w158_data as D
        for f in sorted(TRACKS.glob("3dpw__*.npz")):
            seq = f.stem.split("__")[1]
            if not (SEQ3DPW / split_3dpw / f"{seq}.pkl").exists():
                continue
            q = np.load(f)
            Pq = q["P"].astype(np.float32)
            v = q["valid"] & np.isfinite(Pq).all((1, 2))
            c, kn = D.conf_known(q["det"])
            P.append(np.nan_to_num(Pq))
            t.append(np.arange(len(Pq)) / 30.0)
            conf.append(c)
            known.append(kn)
            ok.append(v)
            off.append(off[-1] + len(Pq))
            src.append(1)
    return Store(np.concatenate(P), np.concatenate(t), np.concatenate(conf), np.concatenate(known), np.concatenate(ok), off, src)


def real_store(tracks, roles, pop="P_H"):
    sel = [i for i, d in enumerate(tracks) if d["pop"] == pop and d["role"] in roles]
    P, G, t, conf, known, off, fid = [], [], [], [], [], [0], []
    for i in sel:
        d = tracks[i]
        P.append(d["X"]), G.append(d["G"]), t.append(d["t"]), conf.append(d["conf"]), known.append(d["known"])
        off.append(off[-1] + len(d["t"]))
        fid += [(i, k) for k in range(len(d["t"]))]
    s = Store(np.concatenate(P), np.concatenate(t), np.concatenate(conf), np.concatenate(known), np.ones(off[-1], bool), off,
              np.zeros(len(sel)), G=np.concatenate(G), fid=fid)
    s.track_ids = sel
    return s


def to_dev(*a):
    return [torch.as_tensor(x, device=DEV) for x in a]


def assemble(store, idx, inside, rng, ctx_drop=CTX_DROP):
    present = inside & store.ok[idx]
    tau = store.t[idx] - store.t[idx[:, CEN]][:, None]
    present &= np.abs(tau) <= C.CONTEXT_MAX_S
    cen_ok = present[:, CEN].copy()
    drop = rng.random(len(idx)) < ctx_drop
    present[drop] = False
    present[drop, CEN] = cen_ok[drop]
    keep = present.any(1)
    return idx[keep], present[keep], np.where(present[keep], tau[keep], 0.0)


def synth_batch(store, rng, g, n, view=True):
    idx, inside = store.sample(rng, n, SYN_STRIDES, SYN_P)
    idx, present, tau = assemble(store, idx, inside, rng)
    Gt, conf, known, pres, tau_t = to_dev(store.P[idx].astype(np.float32), store.conf[idx], store.known[idx], present, tau.astype(np.float32))
    if view:
        amass = torch.as_tensor(store.src[np.searchsorted(store.off, idx[:, CEN], side="right") - 1] == 0, device=DEV)
        Gv, _ = T["random_view"](Gt, g)
        Gt = torch.where(amass[:, None, None, None], Gv, Gt)
    Gt = torch.where(pres[..., None, None], Gt, torch.zeros_like(Gt))
    X, _ = T["corrupt"](Gt, pres, conf, known, g)
    return X, Gt, conf, known, tau_t, pres


def real_batch(store, rng, n, feats=None, frng=None):
    idx, inside = store.sample(rng, n, REAL_STRIDES, REAL_P)
    idx, present, tau = assemble(store, idx, inside, rng)
    X, Gt, conf, known, pres, tau_t = to_dev(store.P[idx], store.G[idx], store.conf[idx], store.known[idx], present, tau.astype(np.float32))
    rows = fp = None
    if feats is not None:
        fp = torch.as_tensor(frng.random(len(idx)) >= FEAT_DROP, device=DEV)[:, None].expand(-1, L) & pres
        rows = torch.as_tensor(idx, device=DEV)[fp]
    return X, Gt, conf, known, tau_t, pres, rows, fp


# ------------------------------------------------------------------------------------------- evaluation ---
def real_eval(net, tracks, ids, feats=None):
    """Mean centre-row MPJPE (mm) over the rows of the given tracks."""
    err, n = 0.0, 0
    for i in ids:
        d = tracks[i]
        f = fo = None
        if feats is not None:
            f, fo = feats[i], np.ones(len(d["t"]), bool)
        Y = C.predict_track(net, d["X"], d["conf"], d["known"], d["t"], f, fo, device=DEV)
        err += 1000 * C.mpjpe(Y, d["G"]).sum()
        n += len(Y)
    return err / n


def synth_sets(seed=158, n=4096):
    """Fixed held-out synthetic windows (same generator seed for every model)."""
    out = {}
    for name, (sp3, am) in {"amass_validation": (None, "validation"), "3dpw_test_gt": ("test", "validation")}.items():
        st = gt_store(sp3, am)
        if name == "3dpw_test_gt":
            keep = np.where(st.src == 1)[0]
        else:
            keep = np.where(st.src == 0)[0]
        rng = np.random.default_rng(seed)
        g = torch.Generator(device=DEV).manual_seed(seed)
        idx, inside = st.sample(rng, n, SYN_STRIDES, SYN_P, segs=keep)
        idx, present, tau = assemble(st, idx, inside, rng, ctx_drop=0.0)
        Gt, conf, known, pres, tau_t = to_dev(st.P[idx].astype(np.float32), st.conf[idx], st.known[idx], present, tau.astype(np.float32))
        Gt = torch.where(pres[..., None, None], Gt, torch.zeros_like(Gt))
        X, ev = T["corrupt"](Gt, pres, conf, known, g)
        Xc, _ = T["corrupt"](Gt, pres, conf, known, g, p_clean=1.0)
        out[name] = (X, Xc, Gt, conf, known, tau_t, pres, ev)
    return out


def synth_metrics(net, sets, modes=("normal", "centre_only")):
    rep = {}
    with torch.no_grad():
        for name, (X, Xc, Gt, conf, known, tau, pres, ev) in sets.items():
            r = {}
            cen = pres[:, CEN]
            for mode in modes:
                p = pres.clone()
                if mode == "centre_only":
                    p[:] = False
                    p[:, CEN] = pres[:, CEN]
                ys, yc = [], []
                for s in range(0, len(X), 512):
                    sl = slice(s, s + 512)
                    ys.append(net(X[sl], conf[sl], known[sl], tau[sl], p[sl])[:, CEN])
                    yc.append(net(Xc[sl], conf[sl], known[sl], tau[sl], p[sl])[:, CEN])
                y, yc_ = torch.cat(ys), torch.cat(yc)
                g, x, xc = Gt[:, CEN], X[:, CEN], Xc[:, CEN]
                e = ev[:, CEN]
                dj = lambda a: (a - g).norm(dim=-1)                       # noqa: E731
                r[mode] = {"mpjpe_mm": float(1000 * dj(y).mean(-1)[cen].mean()), "identity_mpjpe_mm": float(1000 * dj(x).mean(-1)[cen].mean()),
                           "event_joint_err_mm": float(1000 * dj(y)[e & cen[:, None]].mean()),
                           "identity_event_joint_err_mm": float(1000 * dj(x)[e & cen[:, None]].mean()),
                           "clean_mpjpe_mm": float(1000 * dj(yc_).mean(-1)[cen].mean()),
                           "identity_clean_mpjpe_mm": float(1000 * dj(xc).mean(-1)[cen].mean()),
                           "clean_bone_len_err_mm": float(1000 * (T["to_bones"](yc_).norm(dim=-1) - T["to_bones"](g).norm(dim=-1)).abs()[cen].mean()),
                           "identity_clean_bone_len_err_mm": float(1000 * (T["to_bones"](xc).norm(dim=-1) - T["to_bones"](g).norm(dim=-1)).abs()[cen].mean())}
            rep[name] = r
    return rep


def smoke_gate(m):
    a = m["amass_validation"]
    n, c = a["normal"], a["centre_only"]
    checks = {"corrupted_mpjpe_reduction": 1 - n["mpjpe_mm"] / n["identity_mpjpe_mm"],
              "event_joint_reduction": 1 - n["event_joint_err_mm"] / n["identity_event_joint_err_mm"],
              "clean_increase_mm": n["clean_mpjpe_mm"] - n["identity_clean_mpjpe_mm"],
              "temporal_use_event_ratio": c["event_joint_err_mm"] / n["event_joint_err_mm"],
              "clean_bone_len_err_vs_identity_mm": n["clean_bone_len_err_mm"] - n["identity_clean_bone_len_err_mm"]}
    ok = (checks["corrupted_mpjpe_reduction"] >= 0.25 and checks["event_joint_reduction"] >= 0.30 and checks["clean_increase_mm"] <= 2.0
          and checks["temporal_use_event_ratio"] >= 1.10 and checks["clean_bone_len_err_vs_identity_mm"] <= 1.0)
    return ok, checks


# ------------------------------------------------------------------------------------------------ train ---
def cosine(step, total, warm, lr):
    if step < warm:
        return lr * (step + 1) / warm
    return lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def cmd_pretrain(a):
    torch.manual_seed(158)
    rng = np.random.default_rng(158)
    g = torch.Generator(device=DEV).manual_seed(158)
    st = gt_store("train", "train")
    lg = W / "logs/pretrain.jsonl"
    lg.parent.mkdir(exist_ok=True)
    (W / "ckpt").mkdir(exist_ok=True)
    log(lg, event="data", rows=int(len(st.P)), segments=int(len(st.len)), amass_segments=int((st.src == 0).sum()),
        threedpw_tracks=int((st.src == 1).sum()))
    net = T["Completer"]().to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    sets = synth_sets()
    p_am = np.where(st.src == 0)[0]
    p_pw = np.where(st.src == 1)[0]
    step0 = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=DEV)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step0 = ck["step"]
        rng = ck["rng"]
        g.set_state(ck["g"].cpu())
    t0 = time.time()
    for step in range(step0, a.steps):
        net.train()
        for pg in opt.param_groups:
            pg["lr"] = cosine(step, a.steps, 500, a.lr)
        n_am = int(rng.binomial(a.batch, P_AMASS))
        parts = []
        for segs, n in ((p_am, n_am), (p_pw, a.batch - n_am)):
            if n:
                parts.append(st.sample(rng, n, SYN_STRIDES, SYN_P, segs=segs))
        idx = np.concatenate([p[0] for p in parts])
        inside = np.concatenate([p[1] for p in parts])
        idx, present, tau = assemble(st, idx, inside, rng)
        Gt, conf, known, pres, tau_t = to_dev(st.P[idx].astype(np.float32), st.conf[idx], st.known[idx], present, tau.astype(np.float32))
        amass = torch.as_tensor(st.src[np.searchsorted(st.off, idx[:, CEN], side="right") - 1] == 0, device=DEV)
        Gv, _ = T["random_view"](Gt, g)
        Gt = torch.where(amass[:, None, None, None], Gv, Gt)
        Gt = torch.where(pres[..., None, None], Gt, torch.zeros_like(Gt))
        X, _ = T["corrupt"](Gt, pres, conf, known, g)
        y = net(X, conf, known, tau_t, pres)
        loss, pos, vel = T["loss_fn"](y, Gt, pres)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == a.steps - 1:
            log(lg, event="step", step=step, loss=float(loss), pos_mm=1000 * float(pos), vel_mm=1000 * float(vel), grad_norm=float(gn),
                s=time.time() - t0)
        if step + 1 == a.gate_at and not a.resume:
            net.eval()
            m = synth_metrics(net, sets)
            ok, checks = smoke_gate(m)
            torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "step": step + 1, "rng": rng, "g": g.get_state()},
                       W / f"ckpt/pre_{step + 1}.pt")
            log(lg, event="smoke_gate", step=step + 1, ok=ok, checks=checks, metrics=m)
            (W / "smoke.json").write_text(json.dumps({"ok": ok, "checks": checks, "metrics": m, "step": step + 1}, indent=1))
            if not ok or a.stop_after_gate:
                return
    net.eval()
    torch.save({"model": net.state_dict(), "step": a.steps}, W / "ckpt/pre_final.pt")
    m = synth_metrics(net, sets)
    ok, checks = smoke_gate(m)                                       # amendment 1: same gate at the declared final step
    (W / "smoke_final.json").write_text(json.dumps({"ok": ok, "checks": checks, "metrics": m, "step": a.steps}, indent=1))
    log(lg, event="final", ok=ok, checks=checks, metrics=m, s=time.time() - t0)


def load_feats(tracks, src, ids):
    """Per-track frozen features (n, N, F) float16 from the W158 cache."""
    out = {}
    for i in ids:
        z = np.load(W / f"feat/{tracks[i]['group']}.npz")
        assert np.array_equal(z["frames"], tracks[i]["frames"]), "feature rows differ from the track rows"
        out[i] = z[src]
    return out


def cmd_finetune(a):
    torch.manual_seed(1580)
    rng = np.random.default_rng(1580)
    frng = np.random.default_rng(1581)
    g = torch.Generator(device=DEV).manual_seed(1580)
    tracks = pickle.load(open(W / "data/real_tracks.pkl", "rb"))
    rs = real_store(tracks, ("VAL_FIT",))
    st = gt_store("train", "train")
    sel_ids = [i for i, d in enumerate(tracks) if d["pop"] == "P_H" and d["role"] == "VAL_SELECT"]
    fsrc = FEAT_SRC.get(a.variant)
    feats_fit = feats_sel = None
    F = None
    if fsrc:
        ff = load_feats(tracks, fsrc, rs.track_ids)
        feats_fit = torch.as_tensor(np.concatenate([ff[i] for i in rs.track_ids])).to(DEV)   # GPU half, row order = store
        F = feats_fit.shape[-1]
        feats_sel = load_feats(tracks, fsrc, sel_ids)
    net = T["Completer"](feat_dim=F).to(DEV)
    tag = a.tag or a.variant
    if a.init == "pretrained":
        ck = torch.load(W / "ckpt/pre_final.pt", map_location=DEV)
        missing, unexpected = net.load_state_dict(ck["model"], strict=False)
        assert not unexpected and all(k.startswith("feat.") for k in missing), (missing, unexpected)
    # --init none (post-hoc diagnostic B_scratch): same construction / RNG consumption, no geometry prior loaded
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    lg = W / f"logs/finetune_{tag}.jsonl"
    sel = {0: real_eval(net, tracks, sel_ids, feats_sel)}
    torch.save({"model": net.state_dict(), "step": 0}, W / f"ckpt/{tag}_0.pt")
    log(lg, event="select", step=0, val_select_mpjpe=sel[0], n_params=sum(p.numel() for p in net.parameters()),
        n_feat_params=sum(p.numel() for p in net.feat.parameters()) if net.feat is not None else 0)
    t0 = time.time()
    for step in range(a.steps):
        net.train()
        for pg in opt.param_groups:
            pg["lr"] = a.lr * min(1.0, (step + 1) / 100)
        X, Gt, conf, known, tau, pres, rows, fp = real_batch(rs, rng, a.batch // 2, feats_fit if fsrc else None, frng)
        emb = None
        if fsrc:
            emb = torch.zeros(X.shape[0], L, net.head.in_features, device=DEV)
            if len(rows):
                emb[fp] = net.feat.embed(feats_fit[rows])
        y = net(X, conf, known, tau, pres, emb, fp)
        l_real, pos_r, _ = T["loss_fn"](y, Gt, pres)
        Xs, Gs, cs, ks, ts, ps = synth_batch(st, rng, g, a.batch // 2)
        ys = net(Xs, cs, ks, ts, ps)
        l_syn, pos_s, _ = T["loss_fn"](ys, Gs, ps)
        loss = 0.5 * (l_real + l_syn)
        opt.zero_grad()
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if (step + 1) % 100 == 0:
            log(lg, event="step", step=step + 1, loss=float(loss), real_pos_mm=1000 * float(pos_r), syn_pos_mm=1000 * float(pos_s),
                grad_norm=float(gn), feat_grad=float(sum(p.grad.abs().sum() for p in net.feat.parameters() if p.grad is not None)) if net.feat is not None else 0.0,
                s=time.time() - t0)
        if (step + 1) % a.eval_every == 0:
            sel[step + 1] = real_eval(net, tracks, sel_ids, feats_sel)
            torch.save({"model": net.state_dict(), "step": step + 1}, W / f"ckpt/{tag}_{step + 1}.pt")
            log(lg, event="select", step=step + 1, val_select_mpjpe=sel[step + 1])
    best = C.choose_step(sel)
    (W / f"select_{tag}.json").write_text(json.dumps({"val_select_mpjpe": sel, "chosen_step": best, "rule": "min VAL_SELECT MPJPE; ties -> earlier"}, indent=1))
    log(lg, event="chosen", step=best, s=time.time() - t0)


# ---------------------------------------------------------------------------------------------- predict ---
def wrong_frame_index(t, rng, min_gap=2.0):
    n = len(t)
    out = np.zeros(n, int)
    for i in range(n):
        far = np.where(np.abs(t - t[i]) >= min_gap)[0]
        out[i] = rng.choice(far) if len(far) else int(np.argmax(np.abs(t - t[i])))
    return out


def cmd_predict(a):
    tracks = pickle.load(open(W / "data/real_tracks.pkl", "rb"))
    roles = {"P_H": ("VAL_SELECT", "TEST"), "P_X": ("TEST",), "P_W": ("TEST",)}
    ids = [i for i, d in enumerate(tracks) if d["role"] in roles.get(d["pop"], ())]
    if a.variant in FEAT_SRC:
        ids = [i for i in ids if tracks[i]["pop"] == "P_H"]
    name = a.variant
    if a.variant == "B_syn":
        ck = W / "ckpt/pre_final.pt"
        F = None
    else:
        step = json.loads((W / f"select_{a.variant}.json").read_text())["chosen_step"]
        ck = W / f"ckpt/{a.variant}_{step}.pt"
        F = 4096 if a.variant in FEAT_SRC else None
    net = T["Completer"](feat_dim=F).to(DEV)
    net.load_state_dict(torch.load(ck, map_location=DEV)["model"])
    net.eval()
    feats = load_feats(tracks, FEAT_SRC[a.variant], ids) if a.variant in FEAT_SRC else None
    modes = ["normal", "centre_only", "duplicate", "shuffle"]
    out = {m: {} for m in modes}
    if feats is not None:
        out.update({"feat_removed": {}, "feat_wrong_frame": {}})
    rng = np.random.default_rng(158)
    t0 = time.time()
    for i in ids:
        d = tracks[i]
        f = feats[i] if feats is not None else None
        fo = np.ones(len(d["t"]), bool)
        for m in modes:
            if m != "normal" and d["pop"] != "P_H":
                continue
            out[m][i] = C.predict_track(net, d["X"], d["conf"], d["known"], d["t"], f, fo if f is not None else None, mode=m, device=DEV,
                                        rng=np.random.default_rng(158 + i))
        if d["pop"] == "P_H":                                         # post-hoc diagnostic (not a declared control)
            out.setdefault("conf_unknown", {})[i] = C.predict_track(net, d["X"], d["conf"], np.zeros_like(d["known"]), d["t"], f,
                                                                    fo if f is not None else None, device=DEV)
        if feats is not None:
            out["feat_removed"][i] = C.predict_track(net, d["X"], d["conf"], d["known"], d["t"], f, np.zeros(len(d["t"]), bool), device=DEV)
            wf = wrong_frame_index(d["t"], rng)
            out["feat_wrong_frame"][i] = C.predict_track(net, d["X"], d["conf"], d["known"], d["t"], f[wf], fo, device=DEV)
    (W / "preds").mkdir(exist_ok=True)
    with open(W / f"preds/{name}.pkl", "wb") as h:
        pickle.dump({"checkpoint": str(ck), "outputs": out}, h)
    print(name, "predicted", len(ids), "tracks", f"{time.time() - t0:.0f}s", flush=True)


def cmd_synth(a):
    sets = synth_sets(seed=1158)
    rep = {}
    for name in a.models:
        if name == "identity":
            net = T["Completer"]().to(DEV)
        else:
            ck = W / "ckpt/pre_final.pt" if name == "B_syn" else W / f"ckpt/{name}_{json.loads((W / f'select_{name}.json').read_text())['chosen_step']}.pt"
            net = T["Completer"]().to(DEV)
            net.load_state_dict(torch.load(ck, map_location=DEV)["model"], strict=False)
        net.eval()
        rep[name] = synth_metrics(net, sets)
    (W / "synth_eval.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pretrain")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--gate_at", type=int, default=2000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--resume", default="")
    p.add_argument("--stop_after_gate", action="store_true")
    p = sp.add_parser("finetune")
    p.add_argument("--variant", choices=("B", "C", "D"), required=True)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--eval_every", type=int, default=500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--init", choices=("pretrained", "none"), default="pretrained")
    p.add_argument("--tag", default="")
    p = sp.add_parser("predict")
    p.add_argument("--variant", choices=("B_syn", "B", "C", "D", "B_scratch"), required=True)
    p = sp.add_parser("synth")
    p.add_argument("--models", nargs="+", default=["identity", "B_syn", "B"])
    a = ap.parse_args()
    {"pretrain": cmd_pretrain, "finetune": cmd_finetune, "predict": cmd_predict, "synth": cmd_synth}[a.cmd](a)


if __name__ == "__main__":
    main()
