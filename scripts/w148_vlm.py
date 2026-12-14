"""W148 Phases 5-6: frozen Qwen3-VL-8B-Instruct whole-body readout and frozen-feature capture (animcv-qwen3vl:cu124).

Model contract inherited unchanged from W147/W67: Qwen/Qwen3-VL-8B-Instruct revision 0c351dd0, bitsandbytes NF4 4-bit,
bf16 compute, no double quantisation, greedy decoding, left padding, offline.  No adapter is ever loaded here.

infer   : items (prompt text + images, no labels) -> responses.jsonl (raw text, strict parse, latency, prompt tokens).
          Multi-image items are interleaved "Frame k:" text + image in the stated time order.
feat    : prefill-only feature capture for single-image items, with token provenance (16x16 merged visual-token grid in
          raster order, verified by `tokencheck`):
            V0   = language-model layer-0 INPUT at the visual positions (the multimodal merger output)   [256 x 4096]
            L24  = layer-24 output at the visual positions                                           [256 x 4096]
            pooled mean over visual positions at L0in/L12/L24/L35 and last-prompt-token at L12/L24/L35  [4096 each]
tokencheck : synthetic images (one bright cell on black) -> which visual position changes most (token->region map).
stage0  : parse/latency feasibility on PROBE-split crops only (never an evaluation item).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import w147_vlm as w7
import w148_contract as C

POOL_LAYERS = (12, 24, 35)
TOKEN_LAYERS = (24,)


def parse(item, text):
    r = item["readout"]
    if r == "SK2D":
        return C.parse_skeleton(text, 3)
    if r == "SK3D":
        return C.parse_skeleton(text, 3)
    if r == "REL":
        return C.parse_rel(text, item["n_queries"])
    if r == "ORI":
        return C.parse_ori(text)
    if r == "TEMP":
        return C.parse_temp(text)
    if r == "MATCH":
        return C.parse_match(text)
    if r == "REGION":
        return {"region": C.parse_choice(text, "region", C.REGION_OPTIONS)}
    raise ValueError(r)


def messages(item):
    imgs = item["images"]
    if len(imgs) > 1:
        content = []
        for k in range(len(imgs)):
            content += [{"type": "text", "text": f"Frame {k + 1}:"}, {"type": "image"}]
    else:
        content = [{"type": "image"} for _ in imgs]
    content.append({"type": "text", "text": item["prompt"]})
    return [{"role": "user", "content": content}]


def load_model(snapshot):
    class A:
        pass
    a = A()
    a.snapshot = snapshot
    return w7.load(a, adapter=None)


def open_images(item, root):
    from PIL import Image
    return [Image.open(root / n).convert("RGB") for n in item["images"]]


def cmd_infer(args):
    import torch
    items = json.loads(Path(args.items).read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    resp = args.out / "responses.jsonl"
    done = set()
    if resp.exists():
        done = {json.loads(line)["item"] for line in resp.read_text().splitlines() if line.strip()}
    todo = [it for it in items if it["item"] not in done]
    todo.sort(key=lambda it: (len(it["images"]), it["readout"], it["max_new_tokens"]))
    processor, model = load_model(args.snapshot)
    model.eval()
    root = args.dataset / "images"
    started = time.time()
    n_tok = 0
    with resp.open("a") as fh:
        k = 0
        while k < len(todo):
            nimg = len(todo[k]["images"])
            bs = args.batch_size if nimg <= 1 else max(1, args.batch_size // 2)
            batch = [todo[k]]
            while len(batch) < bs and k + len(batch) < len(todo) and len(todo[k + len(batch)]["images"]) == nimg \
                    and todo[k + len(batch)]["readout"] == todo[k]["readout"]:
                batch.append(todo[k + len(batch)])
            k += len(batch)
            texts = [processor.apply_chat_template(messages(it), tokenize=False, add_generation_prompt=True) for it in batch]
            imgs = [im for it in batch for im in open_images(it, root)]
            inputs = processor(text=texts, images=imgs or None, return_tensors="pt", padding=True).to(model.device)
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, do_sample=False, max_new_tokens=max(it["max_new_tokens"] for it in batch))
            dt = time.time() - t0
            new = gen[:, inputs["input_ids"].shape[1]:]
            outs = processor.batch_decode(new, skip_special_tokens=True)
            pad = processor.tokenizer.pad_token_id
            for n, (it, text) in enumerate(zip(batch, outs)):
                ntok = int((new[n] != pad).sum())
                n_tok += ntok
                fh.write(json.dumps({"item": it["item"], "raw_text": text, "parsed": parse(it, text),
                                     "prompt_tokens": int(inputs["attention_mask"][n].sum()), "new_tokens": ntok,
                                     "batch_seconds": dt, "batch_size": len(batch)}) + "\n")
            fh.flush()
            if (k // max(1, bs)) % 10 == 0:
                el = time.time() - started
                print(json.dumps({"done": k, "of": len(todo), "seconds": round(el, 1), "tok_per_s": round(n_tok / max(el, 1e-9), 1)}), flush=True)
            if args.max_seconds and time.time() - started > args.max_seconds:
                print(json.dumps({"stopped_at_ceiling": True, "done": k}), flush=True)
                break
    (args.out / f"run_{int(started)}.json").write_text(json.dumps({
        "items": len(items), "attempted": len(todo), "seconds": time.time() - started, "new_tokens": n_tok,
        "device": torch.cuda.get_device_name(0), "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}, indent=1))


def _visual_positions(processor, ids):
    img_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return [np.flatnonzero(row == img_id) for row in ids.cpu().numpy()]


def capture(model, processor, batch_images, prompts):
    """One prefill; returns per sample dict of arrays."""
    import torch
    layers = model.model.language_model.layers
    cap = {}

    def pre0(_m, args, kwargs):
        h = kwargs.get("hidden_states", args[0] if args else None)
        cap["L0in"] = h.detach().float().cpu()

    def post(k):
        def f(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            cap[f"L{k}"] = h.detach().float().cpu()
        return f
    hooks = [layers[0].register_forward_pre_hook(pre0, with_kwargs=True)]
    for k in POOL_LAYERS:
        hooks.append(layers[k].register_forward_hook(post(k)))
    texts = [processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}], tokenize=False,
        add_generation_prompt=True) for p in prompts]
    inputs = processor(text=texts, images=batch_images, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        model(**inputs)
    for h in hooks:
        h.remove()
    vpos = _visual_positions(processor, inputs["input_ids"])
    grid = inputs["image_grid_thw"].cpu().numpy()
    out = []
    for n in range(len(prompts)):
        p = vpos[n]
        d = {"grid": grid[n], "n_visual": len(p)}
        d["V0"] = cap["L0in"][n, p].numpy().astype(np.float16)
        for k in TOKEN_LAYERS:
            d[f"T{k}"] = cap[f"L{k}"][n, p].numpy().astype(np.float16)
        d["pool_L0in"] = cap["L0in"][n, p].mean(0).numpy().astype(np.float32)
        for k in POOL_LAYERS:
            d[f"pool_L{k}"] = cap[f"L{k}"][n, p].mean(0).numpy().astype(np.float32)
            d[f"last_L{k}"] = cap[f"L{k}"][n, -1].numpy().astype(np.float32)
        out.append(d)
    return out


def cmd_feat(args):
    import torch
    items = json.loads(Path(args.items).read_text())
    processor, model = load_model(args.snapshot)
    model.eval()
    root = args.dataset / "images"
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    keys = None
    store = {}
    meta = []
    for s in range(0, len(items), args.batch_size):
        batch = items[s:s + args.batch_size]
        res = capture(model, processor, [open_images(it, root)[0] for it in batch], [it["prompt"] for it in batch])
        for it, d in zip(batch, res):
            if d["n_visual"] != 256:
                raise SystemExit(f"STOP: {it['item']} has {d['n_visual']} visual tokens, expected 256")
            for k, v in d.items():
                if k in ("grid", "n_visual"):
                    continue
                store.setdefault(k, []).append(v)
            meta.append({"item": it["item"], "tid": it["tid"], "grid": d["grid"].tolist()})
        if (s // args.batch_size) % 10 == 0:
            print(json.dumps({"done": s + len(batch), "of": len(items), "seconds": round(time.time() - started, 1)}), flush=True)
    for k, v in store.items():
        np.save(args.out / f"{k}.npy", np.stack(v))
    (args.out / "meta.json").write_text(json.dumps({"rows": meta, "seconds": time.time() - started,
                                                    "device": torch.cuda.get_device_name(0),
                                                    "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}))


def cmd_tokencheck(args):
    """Bright 32x32 cell on a black 512x512 image at several cells.  Token->region provenance is read at the vision
    patch embedding (before any attention mixing): the most-changed 16-px patch, mapped to its 2x2 merge group, must be
    the raster-order merged token of the bright cell.  The most-changed V0 position after the ViT is also recorded (global
    attention mixes information across positions, so it need not be local)."""
    import torch
    from PIL import Image
    processor, model = load_model(args.snapshot)
    model.eval()
    cap = {}
    h = model.model.visual.patch_embed.register_forward_hook(lambda _m, _i, o: cap.__setitem__("pe", o.detach().float().cpu()))
    base = Image.new("RGB", (512, 512))
    cells = [(0, 0), (15, 0), (0, 15), (7, 3), (12, 9), (5, 14)]
    out = []
    pe0 = None
    res0 = capture(model, processor, [base], ["Describe the image."])[0]
    pe0 = cap["pe"].clone()
    for cx, cy in cells:
        a = np.zeros((512, 512, 3), np.uint8)
        a[cy * 32:(cy + 1) * 32, cx * 32:(cx + 1) * 32] = 255
        r = capture(model, processor, [Image.fromarray(a)], ["Describe the image."])[0]
        dpe = torch.linalg.norm(cap["pe"] - pe0, dim=-1).numpy()
        changed = np.flatnonzero(dpe > 1e-3 * dpe.max())
        tok = sorted({int(p // 4) for p in changed})
        dv = np.linalg.norm(r["V0"].astype(np.float32) - res0["V0"].astype(np.float32), axis=1)
        out.append({"cell_xy": [cx, cy], "raster_expected": cy * 16 + cx, "changed_patch_tokens": tok,
                    "v0_argmax": int(np.argmax(dv)), "v0_rank_of_expected": int((dv > dv[cy * 16 + cx]).sum())})
    h.remove()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokencheck.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("infer", "feat", "tokencheck"))
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--items", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-seconds", type=float, default=0)
    args = ap.parse_args()
    {"infer": cmd_infer, "feat": cmd_feat, "tokencheck": cmd_tokencheck}[args.mode](args)


if __name__ == "__main__":
    main()
