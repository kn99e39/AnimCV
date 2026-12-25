"""Molmo2-8B behind the interface of w162_vlm.Qwen (its published code targets transformers 4.57: run with PYLIB=.../pylibs/tf457)."""
from __future__ import annotations

import copy

import numpy as np

import w162_common as W
import w162_draw as DR


def square(f):
    """Black borders around a frame that is not square (whole-scene frames of the identity items)."""
    h, w = f.shape[:2]
    if h == w:
        return f
    n = max(h, w)
    out = np.zeros((n, n, 3), np.uint8)
    y, x = (n - h) // 2, (n - w) // 2
    out[y:y + h, x:x + w] = f
    return out


class Molmo2:
    """4-bit language model, vision tower in bfloat16.  The published model accepts only 378 x 378 px video frames: other shapes are padded to a square."""

    def __init__(self, rid, generate=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.t, self.dev, self.dt = torch, "cuda", torch.bfloat16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["vision_backbone", "lm_head", "wte"])
        self.net = AutoModelForImageTextToText.from_pretrained(rid, trust_remote_code=True, quantization_config=q, torch_dtype=torch.bfloat16, device_map={"": 0}).eval()
        self.proc = AutoProcessor.from_pretrained(rid, trust_remote_code=True)
        self.tok = self.proc.tokenizer
        ids = [self.tok.encode(x, add_special_tokens=False) for x in "ABCD"]
        assert all(len(i) == 1 for i in ids)
        self.ids = torch.tensor([i[0] for i in ids], device="cuda")
        self.head = self.net.lm_head.weight[self.ids].float().clone()
        self.tail = "<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, texts, kind, clips):
        kw = {}
        if kind == "video":
            clips = [[square(f) for f in c] for c in clips]
            h, w = clips[0][0].shape[:2]
            meta = [{"fps": 30.0, "total_num_frames": W.CLIP, "frames_indices": DR.clip_frames(0, len(c)).tolist(), "duration": W.CLIP / 30, "height": h, "width": w} for c in clips]
            kw = dict(videos=[np.stack(c) for c in clips], videos_kwargs={"size": {"height": 378, "width": 378}, "video_metadata": meta, "do_sample_frames": False})     # nested: flat options are ignored next to a nested one
        elif kind == "image":
            from PIL import Image
            kw = dict(images=[Image.fromarray(np.asarray(f)) for c in clips for f in c])
        head = {"video": "<|video|>", "image": "<|image|>", "none": ""}[kind]
        b = self.proc(text=[head + "<|im_start|>user\n" + x for x in texts], return_tensors="pt", return_mm_token_type_ids=True, padding=True, **kw)
        return {k: (v.to(self.dev, self.dt) if v.is_floating_point() else v.to(self.dev)) for k, v in b.items() if hasattr(v, "to")}

    def prefix(self, kind, frames):
        return self.net.model(**self.encode([""], kind, [frames] if frames is not None else None), use_cache=True).past_key_values

    def answer(self, cache, texts, bs):
        t = self.t
        enc = [self.tok.encode(x + self.tail, add_special_tokens=False) for x in texts]
        order = np.argsort([len(e) for e in enc])
        out = t.zeros(len(enc), 4)
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            L = max(len(enc[j]) for j in b)
            ids = t.full((len(b), L), self.tok.pad_token_id or 0, dtype=t.long, device=self.dev)
            for r, j in enumerate(b):
                ids[r, :len(enc[j])] = t.tensor(enc[j], device=self.dev)
            c = copy.deepcopy(cache)
            c.batch_repeat_interleave(len(b))
            h = self.net.model(input_ids=ids, past_key_values=c, use_cache=True).last_hidden_state
            last = t.tensor([len(enc[j]) - 1 for j in b], device=self.dev)
            out[t.as_tensor(b.copy())] = (h[t.arange(len(b), device=self.dev), last].float() @ self.head.T).cpu()
            del c
        return out.numpy()

    def full(self, kind, frames, text):
        h = self.net.model(**self.encode([text + self.tail], kind, [frames] if frames is not None else None), use_cache=False).last_hidden_state[0, -1]
        return (h.float() @ self.head.T).cpu().numpy()

    def generate(self, kind, batch, text, max_new):
        b = self.encode([text + self.tail] * len(batch), kind, batch)
        o = self.net.generate(**b, max_new_tokens=max_new, do_sample=False)
        return [x.strip() for x in self.tok.batch_decode(o[:, b["input_ids"].shape[1]:], skip_special_tokens=True)]


def build(name, rid, generate):
    if name == "molmo2":
        return Molmo2(rid, generate)
    raise KeyError(name)
