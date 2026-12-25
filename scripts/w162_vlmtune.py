"""Question tuning of a video language model with ground-truth geometry labels (declaration "S3_acquisition" b).

    python w162_vlmtune.py items                                       CPU -> W2/bench/tune/items.json     3DPW TRAIN starts every 0.5 s + 3DHP windows
    python w162_vlmtune.py panels                                      CPU -> W2/bench/tune/panels/<clip>.npz (3DPW part; 3DHP panels come from w162_3dhp.py crops)
    python w162_vlmtune.py train --model qwen35 --tag _t1              GPU -> W2/ckpt/vlm_<model><tag>/

Labels: the benchmark label function on ground-truth joints, never text of a model.  Eight question types are trained; the other types of the
benchmark are never seen, so a gain on them is transfer.  The prompt of the first question of a sequence is the benchmark prompt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w162_common as W  # noqa: E402

W2 = W.W2
TUNE = W2 / "bench/tune"
TRAIN_Q = ("C1_facing", "C2_higher_hand", "C4_hand_height", "C5_elbow", "C8_legs", "D1_turn", "D2_hand_vertical", "D5_more_active_hand")
HELD_Q = ("C3_closer_hand", "C6_hand_place", "C7_front_foot", "D3_playback", "D4_move_state", "D6_peak_time")
STEP = 15
FLIP = np.diag([-1.0, 1.0, 1.0])
# SMPL-24 joint -> 3DHP-28 joint
HP2SMPL = [4, 18, 23, 3, 19, 24, 2, 20, 25, 0, 22, 27, 5, 8, 13, 6, 9, 14, 10, 15, 11, 16, 12, 17]


def labels_of(X, G9, up):
    """Strict labels of one clip for both hands -> [(question, hand or None, class)] restricted to the trained types."""
    out, seen = [], set()
    for hand in "LR":
        lab = W.strict_labels(W.measures(X, G9, up, hand))
        for q in TRAIN_Q:
            h = hand if q in W.HAND_Q else None
            if lab[q] is not None and (q, h) not in seen:
                out.append((q, h, int(lab[q])))
                seen.add((q, h))
    return out


def mirrored(X, G9, up):
    """The clip seen in a mirror: x changes sign and left / right joints change places."""
    from w162_bench import MIRROR
    return (X @ FLIP)[:, MIRROR], FLIP @ G9 @ FLIP, up @ FLIP


def chest_from_joints(X):
    """Chest rotation (columns = own left, up, forward) for skeletons without rotations."""
    lft, upb, fwd = W.body_axes(X)
    upo = np.cross(fwd, lft)
    return np.stack([lft, W.unit(upo), fwd], -1)


def resample(x, t, T=W.CLIP):
    """Linear interpolation of (n,...) samples at times t to T equal steps over the same span."""
    q = np.linspace(t[0], t[-1], T)
    f = x.reshape(len(x), -1)
    return np.stack([np.interp(q, t, f[:, i]) for i in range(f.shape[1])], 1).reshape((T,) + x.shape[1:])


def cmd_items(a):
    import w162_bench as B
    rows = []
    for seq in B.seqs_of("train"):
        for k in B.actors_of("train", seq):
            z = B.rec("train", seq, k)
            v = z["valid"]
            for s in range(0, len(v) - W.CLIP + 1, STEP):
                if v[s:s + W.CLIP].mean() < 0.8 or not v[s + W.CLIP - 1]:
                    continue
                sl = slice(s, s + W.CLIP)
                g = (z["X"][sl], z["G9"][sl], z["up"][sl])
                rows.append({"id": f"tune-{seq}-a{k}-{s:05d}", "src": "3dpw", "seq": seq, "actor": k, "start": s, "items": labels_of(*g), "items_mirror": labels_of(*mirrored(*g))})
        B._REC.clear()
    n0 = len(rows)
    z = np.load(W2 / "data/3dhp_windows.npz")
    up = np.load(W2 / "data/3dhp_up.npz")["up"]
    t = np.arange(48.0)
    for i in range(len(z["cam"])):
        X = resample(z["xyz"][i][10:][:, HP2SMPL].astype(float), t[10:])
        u = np.repeat(up[i][None], W.CLIP, 0)
        g = (X, chest_from_joints(X), u)
        rows.append({"id": f"w{i:05d}", "src": "3dhp", "seq": f"S{z['subject'][i]}_{z['seq'][i]}", "actor": 0, "start": 0, "items": labels_of(*g), "items_mirror": labels_of(*mirrored(*g))})
    rows = [r for r in rows if r["items"]]
    TUNE.mkdir(parents=True, exist_ok=True)
    (TUNE / "items.json").write_text(json.dumps(rows))
    cnt = {}
    for r in rows:
        for q, _, y in r["items"]:
            cnt.setdefault((q, r["src"]), {}).setdefault(y, 0)
            cnt[(q, r["src"])][y] += 1
    print(n0, "3dpw clips", len(rows), "clips with labels")
    for q, c in sorted(cnt.items()):
        print(q, dict(sorted(c.items())))


def one_panel(r):
    import cv2
    import w162_draw as DR
    cv2.setNumThreads(1)
    fn = TUNE / "panels" / f"{r['id']}.npz"
    if not fn.exists():
        z = DR.record("train", r["seq"], r["actor"])
        p = DR.jpegs(DR.source_panels(z, r["seq"], r["start"], DR.clip_boxes(z, r["start"])))
        np.savez(fn, source__data=p["data"], source__offs=p["offs"])
    return r["id"]


def cmd_panels(a):
    from multiprocessing import Pool
    (TUNE / "panels").mkdir(parents=True, exist_ok=True)
    rows = [r for r in json.loads((TUNE / "items.json").read_text()) if r["src"] == "3dpw"]
    with Pool(a.workers) as p:
        for i, x in enumerate(p.imap(one_panel, rows, chunksize=8)):
            if i % 200 == 0:
                print(i, len(rows), x, flush=True)


# ------------------------------------------------------------------------------------------------ training --------
def load_clip(r, flip):
    import cv2
    f = (TUNE / "panels" if r["src"] == "3dpw" else W2 / "data/panels3dhp") / f"{r['id']}.npz"
    z = np.load(f)
    d, o = z["source__data"], z["source__offs"]
    out = [cv2.imdecode(d[o[i]:o[i + 1]], 1)[:, :, ::-1] for i in range(len(o) - 1)]
    return [x[:, ::-1].copy() if flip else x for x in out]


def class_weights(rows):
    """Inverse frequency per question type and class, mean 1 within a type."""
    n = {}
    for r in rows:
        for q, _, y in r["items"] + r["items_mirror"]:
            n.setdefault(q, {}).setdefault(y, 0)
            n[q][y] += 1
    return {q: {y: sum(c.values()) / (len(c) * v) for y, v in c.items()} for q, c in n.items()}


def make_dialog(model, r, flip, rng, cw, nq):
    """-> prefix text, list of (text after the previous answer, letter index, weight, n options)."""
    import w162_items as I
    import w162_vlm as V
    it = r["items_mirror"] if flip else r["items"]
    p = np.array([cw[q][y] for q, _, y in it])
    pick = rng.choice(len(it), min(nq, len(it)), replace=False, p=p / p.sum())
    turns = []
    for j in pick:
        q, h, y = it[j]
        o = list(W.QUESTIONS[q][1])
        perm = rng.permutation(len(o))
        text = V.INTRO + I.TEXT[q].format(hand=I.SIDE[h or "L"])
        turns.append((V.fill(text, [o[i] for i in perm], 0), int(np.flatnonzero(perm == y)[0]), float(np.clip(cw[q][y], 0.2, 5)), len(o)))
    return turns


def encode_dialog(model, frames, turns):
    """Token ids of video + question / answer turns -> processor batch, positions that predict a letter, letters."""
    a, tail = model.split_text("video")
    head = model.encode(a, "video", frames)
    ids, pos, let = [], [], []
    user = "<|im_start|>user\n"
    for i, (tx, y, w, n) in enumerate(turns):
        q = (("" if i == 0 else user) + tx + tail)
        ids += model.tok.encode(q, add_special_tokens=False)
        pos.append(len(ids) - 1)
        let.append(y)
        ids += [int(model.ids[y])] + model.tok.encode("<|im_end|>\n", add_special_tokens=False)
    t = model.t
    add = t.tensor([ids], device=model.dev)
    n0 = head["input_ids"].shape[1]
    b = dict(head)
    b["input_ids"] = t.cat([head["input_ids"], add], 1)
    b["attention_mask"] = t.ones_like(b["input_ids"])
    if "mm_token_type_ids" in b:
        b["mm_token_type_ids"] = t.cat([head["mm_token_type_ids"], t.zeros_like(add)], 1)
    return b, [n0 + p for p in pos], let


def lora_targets(net):
    """All linear projections of the language model (attention, linear attention, MLP); the vision tower stays frozen."""
    import torch
    out = set()
    for n, m in net.named_modules():
        if "language_model" in n and "layers" in n and (isinstance(m, torch.nn.Linear) or "Linear4bit" in type(m).__name__):
            out.add(n)
    return sorted(out)


def cmd_train(a):
    import torch
    import torch.nn.functional as F
    from concurrent.futures import ThreadPoolExecutor
    from peft import LoraConfig, get_peft_model
    import w162_vlm as V
    torch.manual_seed(a.seed)
    rng = np.random.default_rng([a.seed, 162])
    rows = json.loads((TUNE / "items.json").read_text())
    rows = [r for r in rows if ((TUNE / "panels" if r["src"] == "3dpw" else W2 / "data/panels3dhp") / f"{r['id']}.npz").exists()]
    cw = class_weights(rows)
    m = V.build(a.model)
    for p in m.net.parameters():
        p.requires_grad_(False)
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, target_modules=lora_targets(m.net), bias="none")
    peft = get_peft_model(m.net, cfg)
    base = peft.base_model.model
    m.net = base
    base.model.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.model.language_model.train()
    par = [p for p in peft.parameters() if p.requires_grad]
    for p in par:
        p.data = p.data.float()
    print("lora parameters", sum(p.numel() for p in par) / 1e6, "M;", len(rows), "clips", {s: sum(r["src"] == s for r in rows) for s in ("3dpw", "3dhp")}, flush=True)
    opt = torch.optim.AdamW(par, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.99))
    head = m.head.detach()                                                           # fixed letter directions, no graph
    out = W2 / "ckpt" / f"vlm_{a.model}{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    per = len(rows) // a.accum
    total = a.steps or int(round(a.epochs * per))
    order = []
    t0, acc, hit, cnt = time.time(), 0.0, 0, 0

    def draw():
        nonlocal order
        if not order:
            order = rng.permutation(len(rows)).tolist()
        r = rows[order.pop()]
        flip = bool(rng.random() < 0.5) and bool(r["items_mirror"])
        if not flip and not r["items"]:
            flip = True
        return r, flip, make_dialog(m, r, flip, rng, cw, a.questions)
    with ThreadPoolExecutor(3) as ex:
        q = [(d, ex.submit(load_clip, d[0], d[1])) for d in (draw() for _ in range(6))]
        for step in range(1, total + 1):
            lr = a.lr * min(1, step / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total)))
            for g in opt.param_groups:
                g["lr"] = lr
            for _ in range(a.accum):
                (r, flip, turns), fut = q.pop(0)
                d = draw()
                q.append((d, ex.submit(load_clip, d[0], d[1])))
                with torch.no_grad():
                    b, pos, let = encode_dialog(m, fut.result(), turns)
                base.model.rope_deltas = None
                with torch.autocast(m.dev, dtype=torch.bfloat16, enabled=m.dev == "cuda"):
                    h = base.model(**b, use_cache=False).last_hidden_state[0, pos]
                s = h.float() @ head.T
                loss = 0
                for i, (_, y, w, n) in enumerate(turns):
                    loss = loss + w * F.cross_entropy(s[i:i + 1, :n], torch.tensor([y], device=m.dev))
                    hit += int(s[i, :n].argmax()) == y
                    cnt += 1
                (loss / len(turns) / a.accum).backward()
                acc += float(loss) / len(turns)
            torch.nn.utils.clip_grad_norm_(par, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            if step % 20 == 0 or step == 2:
                x = {"step": step, "total": total, "loss": round(acc / a.accum / (20 if step > 2 else 2), 4), "acc": round(hit / cnt, 3), "min": round((time.time() - t0) / 60, 1), "gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if m.dev == "cuda" else None}
                log.write(json.dumps(x) + "\n")
                log.flush()
                print(json.dumps(x), flush=True)
                acc, hit, cnt = 0.0, 0, 0
            if step % max(1, per // 2) == 0 or step == total:
                peft.save_pretrained(str(out / f"step{step}"))
            if a.max_minutes and (time.time() - t0) / 60 > a.max_minutes:
                break
    peft.save_pretrained(str(out / "last"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("items")
    p = sub.add_parser("panels")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("train")
    p.add_argument("--model", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--questions", type=int, default=5)
    p.add_argument("--steps", type=int, default=0, help="smoke test only")
    p.add_argument("--max-minutes", type=float, default=0, help="smoke test only")
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
