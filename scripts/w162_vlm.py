"""Video language models on MFB-162 (declaration "task3_candidates", "task4_benchmark", amendment A1 "vlm_protocol").

    python w162_vlm.py part1    --model qwen35 --split test [--conds correct,none,mismatched,reversed,last,agg]
    python w162_vlm.py describe --model qwen35 --split test                 free description of every clip (language path)
    python w162_vlm.py textqa   --model qwen35 --split test                 the same items answered from the model's own text only
    python w162_vlm.py part2    --model qwen35 --split test [--novideo]
    python w162_vlm.py check    --model qwen35 --split validation           cached prefix = full forward

Answers are the next-token scores of the option letters, averaged over all cyclic rotations of the options.  The video is read once per
clip and every question of the clip continues from the same cache.  Output: W2/results/vlm/<model>/<split>_<part>.jsonl
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w162_common as W  # noqa: E402
import w162_draw as DR  # noqa: E402
import w162_items as I  # noqa: E402

OUT = W.W2 / "results/vlm"
MODELS = {"qwen3vl": "Qwen/Qwen3-VL-8B-Instruct", "qwen35": "Qwen/Qwen3.5-9B", "molmo2": "allenai/Molmo2-8B", "internvl": "OpenGVLab/InternVL3_5-8B-HF"}
LETTERS = "ABCD"
INTRO = "The video shows a person outlined by a thin cyan box. " + I.OWN + " "
INTRO_LAST = "This image is the last frame of a 3-second video. A person is outlined by a thin cyan box. " + I.OWN + " "
INTRO_NONE = "A 3-second video shows a person outlined by a thin cyan box. You cannot see the video; give the most likely answer. " + I.OWN + " "
ASK = "\nAnswer with the letter of the correct option only."
DESCRIBE = ("The video shows a person outlined by a thin cyan box. Describe the body motion of this person precisely, so that an animator could reproduce it without seeing the video. " + I.OWN +
            " Cover: which way the body faces (toward the camera, away, image left or image right) at the start and at the end, and any turn; how the person moves through the scene; for the own left hand and the own right hand "
            "separately: height, place relative to the body, what it touches, elbow bent or straight, how it moves and when; the legs and which foot is in front; contact with other people or objects. "
            "Go through the clip in time order: start, middle, end. Do not guess what cannot be seen.")
TEXT_INTRO = "Below is a description of a 3-second video. In the video one person (\"the outlined person\") is outlined. " + I.OWN + "\n\nDescription:\n{desc}\n\n"
AGG = {"D1_turn": "C1_facing", "D2_hand_vertical": "C4_hand_height"}


def fill(text, options, rot):
    n = len(options)
    o = [options[(i + rot) % n] for i in range(n)]
    return text + "\n" + "\n".join(f"{LETTERS[i]}. {x}" for i, x in enumerate(o)) + ASK


class Qwen:
    """Qwen3-VL and Qwen3.5: 4-bit language model, full-precision vision tower."""

    def __init__(self, rid, generate=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        self.t, self.dev = torch, "cuda"
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"])
        self.net = AutoModelForImageTextToText.from_pretrained(rid, quantization_config=q, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
        self.proc = AutoProcessor.from_pretrained(rid)
        self.tok = self.proc.tokenizer
        self.ids = [self.tok.encode(x, add_special_tokens=False) for x in LETTERS]
        assert all(len(i) == 1 for i in self.ids)
        self.ids = torch.tensor([i[0] for i in self.ids], device="cuda")
        self.head = self.net.lm_head.weight[self.ids].float().clone()
        if not generate:                                                         # only four rows of the output layer are needed for option letters
            self.net.lm_head = torch.nn.Identity()
            torch.cuda.empty_cache()

    def template(self, content):
        return self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def split_text(self, kind):
        """Chat text before and after the question."""
        c = {"video": [{"type": "video"}], "image": [{"type": "image"}], "image2": [{"type": "image"}, {"type": "image"}], "none": []}[kind]
        a, b = self.template(c + [{"type": "text", "text": "@@Q@@"}]).split("@@Q@@")
        return a, b

    def encode(self, text, kind, frames, n=1):
        kw = {}
        if kind == "video":
            v = frames if n > 1 else [frames]
            kw = dict(videos=[[f for f in x] for x in v], video_metadata=[{"fps": 30.0, "total_num_frames": W.CLIP, "frames_indices": DR.clip_frames(0, len(x)).tolist(), "duration": W.CLIP / 30, "height": x[0].shape[0],
                                                                            "width": x[0].shape[1]} for x in v], do_sample_frames=False)
        elif kind.startswith("image"):
            kw = dict(images=[[f for f in frames]])
        return self.proc(text=[text] * n if isinstance(text, str) else text, return_tensors="pt", **kw).to(self.dev)

    def prefix(self, kind, frames):
        a, self.tail = self.split_text(kind)
        b = self.encode(a, kind, frames)
        self.net.model.rope_deltas = None                                        # a text-only prefix would otherwise keep the position offset of the last video
        o = self.net.model(**b, use_cache=True)
        return getattr(o, "past_key_values", None) or o.cache

    def answer(self, cache, texts, bs):
        """Continuations of one cached prefix -> (n, 4) letter scores."""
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
            c.reorder_cache(t.zeros(len(b), dtype=t.long, device=self.dev))
            h = self.net.model(input_ids=ids, past_key_values=c, use_cache=True).last_hidden_state
            last = t.tensor([len(enc[j]) - 1 for j in b], device=self.dev)
            out[t.as_tensor(b.copy())] = (h[t.arange(len(b), device=self.dev), last].float() @ self.head.T).cpu()
            del c
        return out.numpy()

    def full(self, kind, frames, text):
        """Reference without cache, one question."""
        a, z = self.split_text(kind)
        b = self.encode(a + text + z, kind, frames)
        h = self.net.model(**b, use_cache=False).last_hidden_state[0, -1]
        return (h.float() @ self.head.T).cpu().numpy()

    def generate(self, kind, batch, text, max_new):
        a, z = self.split_text(kind)
        b = self.encode(a + text + z, kind, batch if len(batch) > 1 else batch[0], n=len(batch))
        o = self.net.generate(**b, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.pad_token_id)
        return [x.strip() for x in self.tok.batch_decode(o[:, b["input_ids"].shape[1]:], skip_special_tokens=True)]


def build(name, generate=False, adapter=""):
    if name in ("qwen3vl", "qwen35"):
        m = Qwen(MODELS[name], generate)
        if adapter:                                                              # question tuning (w162_vlmtune.py): low-rank adapters on the language model
            from peft import PeftModel
            m.net = PeftModel.from_pretrained(m.net, str(W.W2 / "ckpt" / adapter)).eval().base_model.model
            n = sum(x.numel() for k, x in m.net.named_parameters() if "lora" in k)
            assert n, "no adapter weights"
            print("adapter", adapter, n, flush=True)
        return m
    assert not adapter
    import w162_vlm_other as O                                                  # other families: same interface
    return O.build(name, MODELS[name], generate)


# ---------------------------------------------------------------------------------------------- running ----------
def rotate_scores(raw, n):
    """raw (n, 4): letter scores for every rotation -> mean log-probability per option."""
    x = raw[:, :n] - raw[:, :n].max(1, keepdims=True)
    lp = x - np.log(np.exp(x).sum(1, keepdims=True))
    out = np.zeros(n)
    for r in range(n):
        for i in range(n):
            out[(i + r) % n] += lp[r, i] / n
    return out


def done_keys(fn):
    return {(r["id"], r["cond"]) for r in map(json.loads, fn.read_text().splitlines())} if fn.exists() else set()


def run_groups(model, groups, fn, bs):
    """groups: {key: (loader, kind, [(item id, cond, text, options)])}"""
    t0, n = time.time(), 0
    keys = list(groups)
    import torch
    with ThreadPoolExecutor(3) as ex, open(fn, "a") as f, torch.no_grad():
        fut = {}
        for i, k in enumerate(keys):
            for q in keys[i:i + 4]:
                if q not in fut:
                    fut[q] = ex.submit(groups[q][0])
            frames = fut.pop(k).result()
            _, kind, qs = groups[k]
            if kind != "none" and frames is None:
                print("no panel", k, flush=True)
                continue
            cache = model.prefix(kind, frames)
            texts, idx = [], []
            for j, (_, _, text, opts) in enumerate(qs):
                for r in range(len(opts)):
                    texts.append(fill(text, opts, r))
                    idx.append(j)
            raw = model.answer(cache, texts, bs)
            del cache
            idx = np.array(idx)
            for j, (iid, cond, _, opts) in enumerate(qs):
                f.write(json.dumps({"id": iid, "cond": cond, "lp": np.round(rotate_scores(raw[idx == j], len(opts)), 4).tolist()}) + "\n")
            f.flush()
            n += len(texts)
            if i % 20 == 0:
                print(f"{i + 1}/{len(keys)} prefixes, {n} sequences, {time.time() - t0:.0f}s", flush=True)


def image_text(s):
    return s.replace("At the end of the video, ", "In this image, ").replace("at the end of the video", "in this image")


def cmd_part1(a):
    items = json.loads((I.B.BENCH / a.split / a.items).read_text())
    if a.limit:
        ids = sorted({i["clip"] for i in items})
        ids = set(ids[:: max(1, len(ids) // a.limit)][:a.limit])
        items = [i for i in items if i["clip"] in ids]
    conds = a.conds.split(",")
    fn = OUT / a.model / f"{a.split}_part1{a.tag}.jsonl"
    fn.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(fn)
    G = {}

    def add(clip, panel, mode, iid, cond, text, opts):
        if (iid, cond) in done:
            return
        key = (clip, panel, mode) if mode != "none" else ("none", "none", "none")
        if key not in G:
            def load(clip=clip, panel=panel, mode=mode):
                if mode == "none":
                    return None
                f = DR.load_panel(a.split, clip, panel)
                if f is None:
                    return None
                return {"fwd": f, "rev": f[::-1], "last": f[-1:], "first": f[:1]}[mode]
            G[key] = (load, {"none": "none", "last": "image", "first": "image"}.get(mode, "video"), [])
        G[key][2].append((iid, cond, text, opts))
    for i in items:
        intro = "" if i["q"] == "A1_identity" else INTRO
        for c in conds:
            if c == "agg":
                if i["q"] in AGG:
                    q = AGG[i["q"]]
                    tx = INTRO_LAST.replace("the last frame", "one frame") + image_text(I.TEXT[q].format(hand=I.SIDE[i["hand"] or "L"]))
                    for m in ("first", "last"):
                        add(i["clip"], i["panel"], m, i["id"], f"agg_{m}", tx, list(W.QUESTIONS[q][1]))
                continue
            if i["q"] == "A1_identity" and c == "last":
                continue
            clip = i["mismatched_clip"] if c == "mismatched" else i["clip"]
            mode = {"none": "none", "last": "last"}.get(c) or ("rev" if i["reverse"] != (c == "reversed") else "fwd")
            text = {"none": INTRO_NONE, "last": INTRO_LAST}.get(c, intro) + (image_text(i["text"]) if c == "last" else i["text"])
            add(clip, i["panel"], mode, i["id"], c, text, i["options"])
    print(len(items), "items", len(G), "prefixes", flush=True)
    if G:
        run_groups(build(a.model, adapter=a.adapter), G, fn, a.bs)


def cmd_describe(a):
    import torch
    clips = json.loads((I.B.BENCH / a.split / "clips.json").read_text())
    if a.limit:
        clips = clips[:: max(1, len(clips) // a.limit)][:a.limit]
    fn = OUT / a.model / f"{a.split}_describe{a.tag}.jsonl"
    fn.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(x)["clip"] for x in fn.read_text().splitlines()} if fn.exists() else set()
    todo = [c["id"] for c in clips if c["id"] not in done]
    model = build(a.model, True, a.adapter)
    t0 = time.time()
    with open(fn, "a") as f, torch.no_grad():
        for i in range(0, len(todo), a.gen_bs):
            b = todo[i:i + a.gen_bs]
            for c, x in zip(b, model.generate("video", [DR.load_panel(a.split, c, "source") for c in b], DESCRIBE, 320)):
                f.write(json.dumps({"clip": c, "text": x}) + "\n")
            f.flush()
            print(i + len(b), len(todo), f"{time.time() - t0:.0f}s", flush=True)


def cmd_textqa(a):
    items = [i for i in json.loads((I.B.BENCH / a.split / "items.json").read_text()) if i["q"] not in ("A1_identity", "D3_playback")]
    desc = {r["clip"]: r["text"] for r in map(json.loads, (OUT / a.model / f"{a.split}_describe{a.tag}.jsonl").read_text().splitlines())}
    fn = OUT / a.model / f"{a.split}_textqa{a.tag}.jsonl"
    done = done_keys(fn)
    G = {("none", "none", "none"): (lambda: None, "none", [(i["id"], "text", TEXT_INTRO.format(desc=desc[i["clip"]]) + i["text"], i["options"]) for i in items if i["clip"] in desc and (i["id"], "text") not in done])}
    model = build(a.model, adapter=a.adapter)
    k, (l, kind, qs) = next(iter(G.items()))
    for s in range(0, len(qs), 200):
        run_groups(model, {k: (l, kind, qs[s:s + 200])}, fn, a.bs)


def header(im, text):
    import cv2
    im = im.copy()
    cv2.rectangle(im, (0, 0), (12 + 13 * len(text), 28), (0, 0, 0), -1)
    cv2.putText(im, text, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def composite(split, clip, cands, blank=False):
    """Source panel and one or two animation panels side by side, frame by frame.  A candidate 'x:gt' comes from clip x."""
    src = DR.load_panel(split, clip, "source")
    P = []
    for c in cands:
        q, n = c.split(":") if ":" in c else (clip, c)
        P.append(DR.load_panel(split, q, f"cand_{n}"))
    if src is None or any(p is None for p in P):
        return None
    names = ["ANIMATION"] if len(P) == 1 else ["A", "B"]
    out = []
    for t in range(len(src)):
        s = np.full_like(src[t], 128) if blank else src[t]
        out.append(np.concatenate([header(s, "VIDEO")] + [header(p[t], n) for p, n in zip(P, names)], 1))
    return out


def cmd_part2(a):
    items = json.loads((I.B.BENCH / a.split / "items2.json").read_text())
    if a.kinds:
        items = [i for i in items if i["kind"] in a.kinds.split(",")]
    if a.limit:
        ids = sorted({i["clip"] for i in items})
        ids = set(ids[:: max(1, len(ids) // a.limit)][:a.limit])
        items = [i for i in items if i["clip"] in ids]
    fn = OUT / a.model / f"{a.split}_part2{a.tag}.jsonl"
    fn.parent.mkdir(parents=True, exist_ok=True)
    done = done_keys(fn)
    G = {}
    tag = "novideo_" if a.novideo else ""

    def add(clip, cands, iid, cond, text, opts):
        if (iid, cond) in done:
            return
        key = (clip,) + tuple(cands)
        if key not in G:
            G[key] = (lambda clip=clip, cands=cands: composite(a.split, clip, cands, a.novideo), "video", [])
        G[key][2].append((iid, cond, text, opts))
    for i in items:
        k = i["kind"]
        if k == "E2":
            add(i["clip"], (i["a"], i["b"]), i["id"], tag + "ab", I.E2_TEXT + " " + I.OWN, ["animation A", "animation B"])
            add(i["clip"], (i["b"], i["a"]), i["id"], tag + "ba", I.E2_TEXT + " " + I.OWN, ["animation A", "animation B"])
            continue
        tx, op = {"E1": (I.E1_TEXT, ["yes", "no"]), "E3": (I.E3_TEXT + " " + I.OWN, list(I.PART_OPT)), "E4": (I.E4_TEXT, ["the first half", "the second half"]), "N1": (I.N1_TEXT, ["smooth", "shaky"])}[k]
        add(i["clip"], (i["a"],), i["id"], tag + "single", tx.format(hand=I.SIDE[i.get("hand") or "L"]), op)
    print(len(items), "items", len(G), "prefixes", flush=True)
    if G:
        run_groups(build(a.model, adapter=a.adapter), G, fn, a.bs)


def cmd_check(a):
    """Cached prefix against a full forward for a few questions of three clips."""
    import torch
    items = json.loads((I.B.BENCH / a.split / "items.json").read_text())
    clips = sorted({i["clip"] for i in items if i["q"] == "C5_elbow"})[:3]
    m = build(a.model)
    d = []
    with torch.no_grad():
        for c in clips:
            f = DR.load_panel(a.split, c, "source")
            t0 = time.time()
            cache = m.prefix("video", f)
            torch.cuda.synchronize()
            t1 = time.time()
            tx = [fill(INTRO + i["text"], i["options"], r) for i in items if i["clip"] == c and i["panel"] == "source" for r in range(len(i["options"]))][:12]
            x = m.answer(cache, tx, a.bs)
            t2 = time.time()
            y = np.stack([m.full("video", f, q) for q in tx[:6]])
            d.append(np.abs((x[:6] - x[:6].mean(1, keepdims=True)) - (y - y.mean(1, keepdims=True))).max())
            print(c, f"prefix {t1 - t0:.2f}s, {len(tx)} answers {t2 - t1:.2f}s, max score difference {d[-1]:.3f}, same letter {(x[:6].argmax(1) == y.argmax(1)).mean():.2f}", np.round(x[0], 2), np.round(y[0], 2),
                  f"mem {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("part1", "describe", "textqa", "part2", "check"):
        p = sub.add_parser(n)
        p.add_argument("--model", required=True, choices=sorted(MODELS))
        p.add_argument("--split", required=True)
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--bs", type=int, default=8)
        p.add_argument("--gen-bs", type=int, default=6)
        p.add_argument("--tag", default="")
        p.add_argument("--conds", default="correct,none,mismatched,reversed,last,agg")
        p.add_argument("--kinds", default="")
        p.add_argument("--items", default="items.json", help="part 1: items_x.json for the diagnostic questions")
        p.add_argument("--novideo", action="store_true")
        p.add_argument("--adapter", default="", help="folder below ckpt/, e.g. vlm_qwen35_a/last; needs --tag")
    a = ap.parse_args()
    assert not a.adapter or a.tag, "--adapter needs --tag, the untuned answers must not be mixed with tuned ones"
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
