"""W154 native motion-QA with Qwen3-VL-8B (Qwen container, vislab70 RTX 3080 Ti device 1 only).

The model sees the person crop(s) and the question text only, and answers through its own language-model head.
Scoring reads the next-token log-probabilities of the option letters after the assistant prefix (format-independent);
a deterministic subset is also decoded greedily to measure native-response parsing.  The target candidate is LoRA
(rank 16, alpha 32, dropout 0.05) on q_proj / v_proj of all 36 language-model layers (the W147 adapter configuration),
trained with cross-entropy on the answer letter of the four primary 3D temporal families.

Commands: stage0 | eval | train.  Checkpoints and predictions stay private on vislab70.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import w153_relations as REL
import w154_qa as QA
from w153_model import SNAP, LoRA, base_digest

BLANK = np.full((256, 256, 3), 128, np.uint8)
PARSE = re.compile(r"^\s*\(?([A-G])\)?(?:[.):\s]|$)")
W152_HOST = "/ssd/nd/animcv-w152"
W154_HOST = "/ssd/nd/animcv-w154"


def gpu_mem():
    return {"peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30}


def host_to_container(root):
    return root.replace(W152_HOST, "/w152").replace(W154_HOST, "/w")


class Crops:
    def __init__(self):
        self.c = {}

    def get(self, root, pair, t):
        if t is None:
            return BLANK
        k = (root, pair)
        if k not in self.c:
            self.c[k] = np.load(Path(host_to_container(root)) / f"{pair}.npz")["crop"]
        return self.c[k][int(t)]


class Native:
    def __init__(self, device="cuda"):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(SNAP)
        self.processor.image_processor.size = {"shortest_edge": 256 * 256, "longest_edge": 256 * 256}
        self.processor.tokenizer.padding_side = "left"
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            SNAP, device_map={"": device}, dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                                   bnb_4bit_use_double_quant=False))
        self.model.requires_grad_(False)
        tok = self.processor.tokenizer
        self.letter_ids = [tok.convert_tokens_to_ids(c) for c in QA.LETTERS]
        self.crops = Crops()

    def chat(self, n_img, text):
        return self.processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}] * n_img + [{"type": "text", "text": text}]}],
                                                  tokenize=False, add_generation_prompt=True)

    def encode(self, items):
        from PIL import Image
        texts, imgs = [], []
        for it in items:
            ims = [self.crops.get(it["root"], it["pair"], t) for t in it["frames"]]
            texts.append(self.chat(len(ims), it["text"]))
            imgs.append([Image.fromarray(np.asarray(c, np.uint8)) for c in ims])
        enc = self.processor(text=texts, images=imgs, return_tensors="pt", padding=True)
        return {k: v.to(self.model.device) for k, v in enc.items()}

    def last_logits(self, enc, grad=False):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = self.model(**enc, use_cache=False, logits_to_keep=1)
        return out.logits[:, -1, :]

    def score(self, items, batch=16):
        """-> per item: log-probabilities of its option letters (full-vocabulary softmax), top-1 token is a valid letter."""
        res = []
        for s in range(0, len(items), batch):
            it = items[s:s + batch]
            lg = self.last_logits(self.encode(it)).float()
            lp = F.log_softmax(lg, -1)
            top = lg.argmax(-1).tolist()
            for k, x in enumerate(it):
                ids = self.letter_ids[:len(x["letters"])]
                res.append({"id": x["id"], "lp": lp[k, ids].tolist(), "top_is_letter": top[k] in ids, "top_id": int(top[k])})
        return res

    def generate(self, items, batch=8, max_new=6):
        out = []
        for s in range(0, len(items), batch):
            it = items[s:s + batch]
            enc = self.encode(it)
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False)
            txt = self.processor.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for x, t in zip(it, txt):
                m = PARSE.match(t)
                ok = bool(m) and m.group(1) in x["letters"]
                out.append({"id": x["id"], "text": t, "parsed": m.group(1) if ok else None})
        return out


def add_lora(model, r=16, alpha=32, p=0.05, targets=("q_proj", "v_proj")):
    params = []
    for layer in model.model.language_model.layers:
        for t in targets:
            m = LoRA(getattr(layer.self_attn, t), r, alpha, p)
            setattr(layer.self_attn, t, m)
            params += [m.A, m.B]
    return params


# ------------------------------------------------------------------------------------------------ training data ---
class TrainSampler:
    """Online items from TRAIN_ADAPT temporal pairs (W153 plan): primary family uniform, class-balanced subject,
    seen templates (0 / 1), seeded option order; each source pair is presented forward AND reversed."""

    def __init__(self, samples, uv_dir, seed):
        self.rows = []
        self.arr = {}
        for x in json.loads(Path(samples).read_text())["pairs"]:
            if x["role"] != "TRAIN_ADAPT":
                continue
            z = np.load(Path(host_to_container(x["root"])) / f"{x['pair']}.npz")
            self.arr[x["pair"]] = {"P": z["ref_rr"], "uv": np.load(Path(uv_dir) / f"{x['pair']}.npz")["uv"], "root": x["root"]}
            self.rows += [(x["pair"], t) for t in x["temporal"]]
        self.rng = np.random.default_rng(seed)

    def batch(self, n_pairs=4):
        fam = QA.PRIMARY[self.rng.integers(len(QA.PRIMARY))]
        items, targets = [], []
        while len(items) < 2 * n_pairs:
            pair, t = self.rows[self.rng.integers(len(self.rows))]
            A = self.arr[pair]
            a, b = t, t + REL.DELTA_T
            lab = QA.temporal_labels(A["P"][a], A["P"][b], A["uv"][a], A["uv"][b])
            ch = QA.choose(lab, self.rng, fam)
            if ch is None:
                continue
            sub, c = ch
            tmpl = int(self.rng.integers(2))
            order = [int(v) for v in self.rng.permutation(QA.n_classes(fam))]
            text, letters = QA.prompt(fam, sub, tmpl, order)
            for fr, cls in (((a, b), c), ((b, a), QA.reverse_class(fam, c))):
                items.append({"id": -1, "root": A["root"], "pair": pair, "frames": list(fr), "text": text, "letters": letters})
                targets.append(order.index(cls))
        return fam, items, targets


# ---------------------------------------------------------------------------------------------------- metrics ---
def val_metric(scores, answers):
    """Mean over primary families of balanced accuracy (forward + reversed pooled); letter argmax over the options."""
    by = {a["id"]: a for a in answers}
    fam = {}
    for s in scores:
        an = by[s["id"]]
        pred_cls = an["order"][int(np.argmax(s["lp"]))]
        fam.setdefault(an["family"], []).append((an["label"], pred_cls))
    out = {}
    for f, v in fam.items():
        y = np.array([a for a, _ in v])
        p = np.array([b for _, b in v])
        out[f] = float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))
    out["mean"] = float(np.mean([out[f] for f in QA.PRIMARY if f in out]))
    return out


def load_items(path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------------------------------------------ stage0 ---
def cmd_stage0(a):
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    N = Native()
    rep = {"load_s": time.monotonic() - t0}
    tok = N.processor.tokenizer
    rep["letter_tokens"] = {c: {"id": i, "single": len(tok.encode(c, add_special_tokens=False)) == 1} for c, i in zip(QA.LETTERS, N.letter_ids)}
    val = load_items(Path(a.items) / "VAL_SELECT.items.json")
    ev = load_items(Path(a.items) / "EVAL_FRESH.items.json")
    st = [x for x in ev if len(x["frames"]) == 1][:32]
    tp = val[:64]
    rep["chat_tail"] = N.chat(2, "QUESTION")[-80:]
    rep["prompt_tokens"] = {"temporal_max": int(N.encode(tp[:16])["input_ids"].shape[1]), "static_max": int(N.encode(st[:16])["input_ids"].shape[1])}
    g = N.generate(tp[:24] + st[:8])
    rep["native_generation"] = {"parsed_frac": float(np.mean([x["parsed"] is not None for x in g])), "examples": [x["text"] for x in g[:12]]}
    sc = N.score(tp[:24] + st[:8])
    rep["score_vs_generation_agree"] = float(np.mean([gg["parsed"] == x["letters"][int(np.argmax(s["lp"]))] for gg, s, x in zip(g, sc, tp[:24] + st[:8]) if gg["parsed"]]))
    rep["letter_mass_mean"] = float(np.mean([np.exp(np.array(s["lp"])).sum() for s in sc]))
    for name, its in (("temporal", tp), ("static", st)):
        torch.cuda.synchronize()
        t = time.monotonic()
        N.score(its)
        torch.cuda.synchronize()
        rep[f"score_s_per_item_{name}"] = (time.monotonic() - t) / len(its)
    rep["memory_eval"] = gpu_mem()
    d0 = base_digest(N.model)
    N.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    N.model.train()
    params = add_lora(N.model)
    rep["lora_params"] = int(sum(p.numel() for p in params))
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    TS = TrainSampler(a.samples, a.uv, 0)
    torch.cuda.reset_peak_memory_stats()
    ts, losses = [], []
    for k in range(5):
        fam, items, tg = TS.batch()
        torch.cuda.synchronize()
        t = time.monotonic()
        lg = N.last_logits(N.encode(items), grad=True)
        loss = F.cross_entropy(lg.float(), torch.tensor([N.letter_ids[i] for i in tg], device=lg.device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(sum(float(p.grad.abs().sum()) for p in params if p.grad is not None))
        opt.step()
        torch.cuda.synchronize()
        ts.append(time.monotonic() - t)
        losses.append(float(loss))
    rep["train_step_s_batch8"] = float(np.median(ts[1:]))
    rep["train_losses"] = losses
    rep["lora_grad_abs_sum_last"] = gn
    rep["memory_train"] = gpu_mem()
    rep["base_params_requiring_grad"] = int(sum(p.requires_grad for n, p in N.model.named_parameters() if not (n.endswith(".A") or n.endswith(".B"))))
    rep["base_digest_unchanged"] = d0 == base_digest(N.model)
    rep["wall_s"] = time.monotonic() - t0
    rep["device"] = torch.cuda.get_device_name(0)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


# -------------------------------------------------------------------------------------------------------- eval ---
def load_lora(N, path):
    params = add_lora(N.model)
    st = torch.load(path, map_location="cuda")
    with torch.no_grad():
        for p, q in zip(params, st["lora"]):
            p.copy_(q)
    N.model.eval()
    return params


def cmd_eval(a):
    t0 = time.monotonic()
    N = Native()
    d0 = base_digest(N.model)
    if a.lora:
        load_lora(N, a.lora)
    N.model.eval()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"lora": a.lora, "pops": {}}
    for pop in a.pops.split(","):
        items = load_items(Path(a.items) / f"{pop}.items.json")
        t = time.monotonic()
        sc = N.score(items)
        gen = N.generate([x for x in items if x["id"] % a.gen_every == 0])
        (out / f"{pop}.scores.json").write_text(json.dumps(sc) + "\n")
        (out / f"{pop}.generation.json").write_text(json.dumps(gen) + "\n")
        rep["pops"][pop] = {"items": len(items), "generated": len(gen), "seconds": time.monotonic() - t}
        print(pop, rep["pops"][pop], flush=True)
    rep["base_digest_unchanged"] = d0 == base_digest(N.model) if not a.lora else "lora loaded (base digest checked in training)"
    rep["wall_s"] = time.monotonic() - t0
    rep["memory"] = gpu_mem()
    (out / "eval.json").write_text(json.dumps(rep, indent=1) + "\n")


def cmd_gen(a):
    """Raw greedy responses (longer budget) for the qualitative-review subset only; no metric uses these."""
    t0 = time.monotonic()
    N = Native()
    if a.lora:
        load_lora(N, a.lora)
    N.model.eval()
    want = json.loads(Path(a.ids).read_text())
    rep = {"lora": a.lora, "max_new": a.max_new, "pops": {}}
    for pop, ids in want.items():
        ids = set(ids)
        items = [x for x in load_items(Path(a.items) / f"{pop}.items.json") if x["id"] in ids]
        g = N.generate(items, max_new=a.max_new)
        sc = N.score(items)
        rep["pops"][pop] = [dict(x, lp=s["lp"]) for x, s in zip(g, sc)]
    rep["wall_s"] = time.monotonic() - t0
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")


# ------------------------------------------------------------------------------------------------------- train ---
def cmd_train(a):
    """Declared schedule: AdamW lr 1e-4 (10-step warm-up, then constant), wd 0, clip 1.0, batch 8 = 4 source pairs x
    (forward, reversed); VAL_SELECT metric at the declared marks; every mark saved; resume continues the same stream."""
    t0 = time.monotonic()
    torch.manual_seed(a.seed)
    N = Native()
    d0 = base_digest(N.model)
    N.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = add_lora(N.model)
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    TS = TrainSampler(a.samples, a.uv, a.seed)
    start = 0
    if a.resume:
        st = torch.load(a.resume, map_location="cuda")
        with torch.no_grad():
            for p, q in zip(params, st["lora"]):
                p.copy_(q)
        opt.load_state_dict(st["opt"])
        start = st["step"]
        TS.rng = np.random.default_rng(st["rng_seed"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (start + s + 1) / 10))
    val_items = load_items(Path(a.items) / "VAL_SELECT.items.json")
    val_ans = load_items(Path(a.items) / "VAL_SELECT.answers.json")
    marks = sorted(int(m) for m in a.marks.split(","))
    log_path = out / "train_log.jsonl"
    acc_w = []
    for step in range(start + 1, a.steps + 1):
        N.model.train()
        fam, items, tg = TS.batch()
        lg = N.last_logits(N.encode(items), grad=True).float()
        tgt = torch.tensor([N.letter_ids[i] for i in tg], device=lg.device)
        loss = F.cross_entropy(lg, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            sub = lg[:, N.letter_ids[:len(items[0]["letters"])]]
            acc_w.append(float((sub.argmax(-1).cpu().numpy() == np.array(tg)).mean()))
        if step % 10 == 0:
            rec = {"step": step, "family": fam, "loss": float(loss), "train_acc_last10": float(np.mean(acc_w[-10:])), "t": time.monotonic() - t0}
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
        if step in marks:
            N.model.eval()
            vm = val_metric(N.score(val_items), val_ans)
            seed_next = int(TS.rng.integers(2**31))
            TS.rng = np.random.default_rng(seed_next)
            torch.save({"lora": [p.detach().cpu() for p in params], "opt": opt.state_dict(), "step": step, "rng_seed": seed_next, "val": vm},
                       out / f"ckpt_{step}.pt")
            with (out / "val.jsonl").open("a") as fh:
                fh.write(json.dumps({"step": step, **vm, "t": time.monotonic() - t0}) + "\n")
            print("VAL", step, json.dumps(vm), flush=True)
    rep = {"start": start, "steps": a.steps, "marks": marks, "lora_params": int(sum(p.numel() for p in params)), "wall_s": time.monotonic() - t0,
           "memory": gpu_mem(), "device": torch.cuda.get_device_name(0)}
    rep["base_params_requiring_grad"] = int(sum(p.requires_grad for n, p in N.model.named_parameters() if not (n.endswith(".A") or n.endswith(".B"))))
    rep["base_digest_unchanged"] = d0 == base_digest(N.model)
    (out / f"train_{start}_{a.steps}.json").write_text(json.dumps(rep, indent=1) + "\n")


def cmd_valframe(a):
    """Frozen VAL_SELECT metric (step 0 of the learning curve)."""
    N = Native()
    N.model.eval()
    vm = val_metric(N.score(load_items(Path(a.items) / "VAL_SELECT.items.json")), load_items(Path(a.items) / "VAL_SELECT.answers.json"))
    Path(a.out).write_text(json.dumps(vm) + "\n")
    print(vm)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sp = ap.add_subparsers(dest="cmd", required=True)
    for n in ("stage0", "eval", "train", "valframe", "gen"):
        p = sp.add_parser(n)
        p.add_argument("--items", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--seed", type=int, default=154)
        if n in ("stage0", "train"):
            p.add_argument("--samples", required=True)
            p.add_argument("--uv", required=True)
        if n == "eval":
            p.add_argument("--pops", required=True)
            p.add_argument("--lora")
            p.add_argument("--gen-every", type=int, default=40)
        if n == "gen":
            p.add_argument("--ids", required=True)
            p.add_argument("--lora")
            p.add_argument("--max-new", type=int, default=24)
        if n == "train":
            p.add_argument("--steps", type=int, required=True)
            p.add_argument("--marks", required=True)
            p.add_argument("--resume")
    a = ap.parse_args()
    {"stage0": cmd_stage0, "eval": cmd_eval, "train": cmd_train, "valframe": cmd_valframe, "gen": cmd_gen}[a.cmd](a)


if __name__ == "__main__":
    main()
