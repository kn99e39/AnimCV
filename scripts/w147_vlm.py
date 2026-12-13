"""W147 Phases 4-5: frozen Qwen3-VL-8B-Instruct evaluation and the one bounded LoRA pilot (runs in animcv-qwen3vl:cu124).

Model contract (frozen, inherited from W67/W92): Qwen/Qwen3-VL-8B-Instruct revision 0c351dd0, bitsandbytes NF4 4-bit,
bf16 compute, no double quantisation, greedy decoding, left padding, HF_HUB_OFFLINE=1, images at their stored size.
Prompts come only from w147_core; items carry no source/model/file identity inside the text or pixels.

infer : responses.jsonl (raw text, strict parse, latency) + probe.npz (prefill last-token hidden states, for the separate
        probe-recoverability analysis; never used by any decision).
train : manual LoRA (rank/alpha/targets from the declaration) on the language-model attention projections; loss only on
        the answer tokens; fixed schedule; final checkpoint (no selection on held-out data).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import w147_core as wc

REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
PROBE_LAYERS = (12, 24, 35)
MAX_NEW = {"pair": 16, "fields": 112}


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def prompt_text(item):
    k = item["prompt"]
    if k == "fields_source":
        return wc.prompt_fields_source()
    if k == "fields_render":
        return wc.prompt_fields_render()
    if k == "fields_numeric":
        return wc.prompt_fields_numeric(item["numeric"])
    if k == "pair_source":
        return wc.prompt_pair(True)
    if k == "pair_candidate_only":
        return wc.prompt_pair(False)
    raise ValueError(k)


def target_text(item):
    if item["task"] == "pair":
        return json.dumps({"match": item["target"]})
    return wc.field_target(item["target"])


def messages(item, answer=None):
    content = [{"type": "image"} for _ in item["images"]] + [{"type": "text", "text": prompt_text(item)}]
    m = [{"role": "user", "content": content}]
    if answer is not None:
        m.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return m


def add_lora(model, rank, alpha, dropout, targets, seed):
    import torch
    import torch.nn as nn

    class _LoRA(nn.Module):
        def __init__(self, base, r, a, p):
            super().__init__()
            self.base = base
            self.r, self.scale = r, a / r
            self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            self.drop = nn.Dropout(p)

        def forward(self, x):
            out = self.base(x)
            z = self.drop(x).to(torch.float32) @ self.A.t() @ self.B.t()
            return out + (self.scale * z).to(out.dtype)

    torch.manual_seed(seed)
    layers = model.model.language_model.layers
    names = []
    for i, layer in enumerate(layers):
        for t in targets:
            mod = getattr(layer.self_attn, t)
            lora = _LoRA(mod, rank, alpha, dropout).to(mod.weight.device)
            setattr(layer.self_attn, t, lora)
            names.append(f"language_model.layers.{i}.self_attn.{t}")
    for n, p in model.named_parameters():
        p.requires_grad = (n.endswith(".A") or n.endswith(".B")) and "self_attn" in n
    return names


def lora_state(model):
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


def load(args, adapter=None, train=False, lora_cfg=None):
    import torch
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    if Path(args.snapshot).name != REVISION:
        raise SystemExit("STOP: snapshot is not the pinned revision")
    processor = AutoProcessor.from_pretrained(args.snapshot)
    processor.tokenizer.padding_side = "left"
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.snapshot, device_map="cuda:0", dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                               bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=False))
    for p in model.parameters():
        p.requires_grad = False
    if adapter is not None or train:
        cfg = lora_cfg or json.loads((Path(adapter) / "adapter_config.json").read_text())
        add_lora(model, cfg["rank"], cfg["alpha"], cfg["dropout"] if train else 0.0, cfg["targets"], cfg["seed"])
        if adapter is not None:
            sd = torch.load(Path(adapter) / "adapter.pt", map_location="cpu")
            missing = [n for n, p in model.named_parameters() if p.requires_grad and n not in sd]
            if missing:
                raise SystemExit(f"STOP: adapter does not cover {len(missing)} LoRA parameters")
            with torch.no_grad():
                for n, p in model.named_parameters():
                    if n in sd:
                        p.copy_(sd[n].to(p.device))
    return processor, model


def open_images(item, root):
    from PIL import Image
    return [Image.open(root / name).convert("RGB") for name in item["images"]]


def cmd_infer(args):
    import torch
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    ids = json.loads(Path(args.items).read_text())
    by_id = {it["item"]: it for it in manifest["items"]}
    items = [by_id[i] for i in ids]
    args.out.mkdir(parents=True, exist_ok=True)
    resp = args.out / "responses.jsonl"
    done = set()
    if resp.exists():
        done = {json.loads(line)["item"] for line in resp.read_text().splitlines()}
    todo = [it for it in items if it["item"] not in done]
    processor, model = load(args, adapter=args.adapter)
    model.eval()
    captured = {}
    hooks = []
    for k in PROBE_LAYERS:
        def hook(_m, _inp, output, k=k):
            h = output[0] if isinstance(output, tuple) else output
            if h.shape[1] > 1:                       # prefill only: last prompt position
                captured[k] = h[:, -1, :].float().cpu().numpy()
        hooks.append(model.model.language_model.layers[k].register_forward_hook(hook))
    probe = {}
    if (args.out / "probe.npz").exists():
        z = np.load(args.out / "probe.npz")
        probe = {k: z[k] for k in z.files}
    started = time.time()
    root = args.dataset / "images"
    todo.sort(key=lambda it: (it["task"], it["prompt"]))     # homogeneous batches; order recorded per item
    with resp.open("a") as fh:
        for s in range(0, len(todo), args.batch_size):
            batch = todo[s:s + args.batch_size]
            texts = [processor.apply_chat_template(messages(it), tokenize=False, add_generation_prompt=True) for it in batch]
            imgs = [im for it in batch for im in open_images(it, root)]
            inputs = processor(text=texts, images=imgs or None, return_tensors="pt", padding=True).to(model.device)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, do_sample=False, max_new_tokens=max(MAX_NEW[it["task"]] for it in batch))
            dt = time.time() - t0
            outs = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for n, (it, text) in enumerate(zip(batch, outs)):
                parsed = wc.parse_pair(text) if it["task"] == "pair" else wc.parse_fields(text)
                fh.write(json.dumps({"item": it["item"], "raw_text": text, "parsed": parsed,
                                     "prompt_tokens": int(inputs["attention_mask"][n].sum()),
                                     "batch_seconds": dt, "batch_size": len(batch)}) + "\n")
                for k in PROBE_LAYERS:
                    probe[f"{it['item']}/L{k}"] = captured[k][n].astype(np.float16)
            fh.flush()
            if (s // args.batch_size) % 20 == 0:
                print(json.dumps({"done": s + len(batch), "of": len(todo), "seconds": round(time.time() - started, 1)}), flush=True)
            if args.max_seconds and time.time() - started > args.max_seconds:
                print(json.dumps({"stopped_at_ceiling": True, "done": s + len(batch)}), flush=True)
                break
    np.savez(args.out / "probe.npz", **probe)
    for h in hooks:
        h.remove()
    (args.out / "run.json").write_text(json.dumps({"items": len(items), "new": len(todo), "seconds": time.time() - started,
                                                   "device": torch.cuda.get_device_name(0),
                                                   "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                                                   "adapter": str(args.adapter) if args.adapter else None}, indent=1))


def cmd_train(args):
    import torch
    cfg = json.loads(Path(args.config).read_text())
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    by_id = {it["item"]: it for it in manifest["items"]}
    ids = json.loads(Path(args.items).read_text())
    items = [by_id[i] for i in ids]
    for it in items:
        if it["split"] not in ("TRAIN", "VAL_ADAPT"):
            raise SystemExit(f"STOP: non-training item in the training population: {it['item']} {it['split']}")
    processor, model = load(args, train=True, lora_cfg=cfg)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    total = cfg["optimizer_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / cfg["warmup"]) * max(0.0, (total - s) / max(1, total - cfg["warmup"])) if s >= cfg["warmup"] else (s + 1) / cfg["warmup"])
    order = np.random.default_rng(cfg["seed"]).permutation(len(items))
    root = args.dataset / "images"
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "train_log.jsonl").open("w")
    started, micro, step, run_loss = time.time(), 0, 0, []
    stop_reason = "schedule_complete"
    while step < total:
        it = items[order[micro % len(items)]]
        micro += 1
        ans = target_text(it)
        full = processor.apply_chat_template(messages(it, ans), tokenize=False)
        prompt = processor.apply_chat_template(messages(it), tokenize=False, add_generation_prompt=True)
        imgs = open_images(it, root) or None
        enc = processor(text=[full], images=imgs, return_tensors="pt")
        plen = processor(text=[prompt], images=imgs, return_tensors="pt")["input_ids"].shape[1]
        if not torch.equal(enc["input_ids"][0, :plen], processor(text=[prompt], images=imgs, return_tensors="pt")["input_ids"][0]):
            raise SystemExit("STOP: prompt is not a prefix of the supervised sequence")
        labels = enc["input_ids"].clone()
        labels[:, :plen] = -100
        enc = enc.to(model.device)
        out = model(**enc, labels=labels.to(model.device))
        (out.loss / cfg["grad_accum"]).backward()
        run_loss.append(float(out.loss))
        if micro % cfg["grad_accum"] == 0:
            torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log.write(json.dumps({"step": step, "loss": float(np.mean(run_loss)), "lr": sched.get_last_lr()[0],
                                  "seconds": time.time() - started}) + "\n")
            log.flush()
            run_loss = []
            if step % 10 == 0:
                print(json.dumps({"step": step, "of": total, "seconds": round(time.time() - started, 1)}), flush=True)
            if time.time() - started > cfg["max_train_seconds"]:
                stop_reason = "resource_ceiling"
                break
    sd = lora_state(model)
    torch.save(sd, args.out / "adapter.pt")
    (args.out / "adapter_config.json").write_text(json.dumps({**cfg, "trainable_parameters": n_train,
                                                              "optimizer_steps_done": step, "micro_batches": micro,
                                                              "stop_reason": stop_reason, "seconds": time.time() - started,
                                                              "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}, indent=1))
    print(json.dumps({"finished": step, "stop_reason": stop_reason, "trainable": n_train}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("infer", "train"))
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()
    (cmd_infer if args.mode == "infer" else cmd_train)(args)


if __name__ == "__main__":
    main()
