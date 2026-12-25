"""Language path of the representation study: the text Qwen3.5-9B writes about a window, encoded by the same model (arm L).

    python w162_text.py write  --split train|validation|test|3dhp        GPU -> W2/text/<split>.jsonl
    python w162_text.py encode --layer 16                                 GPU -> W2/feat/qwen_text/<split>/<track>.npz

The model sees exactly the 48 crop frames from which the latent features of arm V_qwen_lm are taken, so L and V_qwen_lm differ only in
what is passed on: words or hidden states.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w162_data as D  # noqa: E402
import w162_feat as F  # noqa: E402

TXT, OUT = D.W2 / "text", D.FEAT / "qwen_text"
MAX_NEW, MAX_TOK = 256, 256
PROMPT = ("Describe the body motion of the person in the centre of this video precisely, so that an animator could reproduce it without seeing the video. \"Own left\" and \"own right\" are the person's own sides, not the sides "
          "of the image. Cover: which way the body faces (toward the camera, away, image left or image right) at the start and at the end, and any turn; for the own left hand and the own right hand separately: height, place relative "
          "to the body, what it touches, elbow bent or straight, how it moves and when; the legs and which foot is in front; posture of the back. Go through the clip in time order: start, middle, end. Do not guess what cannot be seen.")


def windows(split):
    """[(crop file, track name, start index)]: training grid plus the benchmark clip starts."""
    out = []
    clips = {}
    f = D.W2 / "bench" / split / "clips.json"
    if f.exists():
        for c in json.loads(f.read_text()):
            clips.setdefault(f"{c['seq']}__a{c['actor']}", []).append(c["start"])
    for fn in F.tracks(split):
        if split == "3dhp":
            out.append((fn, fn.stem, 0))
            continue
        fr = np.load(fn)["frames"]
        st = {s for s, _ in D.window_index(fr)}
        for c in clips.get(fn.stem, []):
            i = np.flatnonzero((fr >= c) & (fr < c + 90))
            if len(i) >= 30:
                st.add(int(i[0]))
        out += [(fn, fn.stem, int(s)) for s in sorted(st)]
    return out


def run_end(fr, s):
    e = s + 1
    while e < len(fr) and e < s + 48 and (len(fr) == 48 or fr[e] - fr[e - 1] == 2):
        e += 1
    return e


def cmd_write(a):
    import torch
    enc = F.Qwen35(torch, "cuda")
    tok = enc.proc.tokenizer
    TXT.mkdir(exist_ok=True)
    out = TXT / f"{a.split}{'' if a.parts == 1 else f'_{a.part}'}.jsonl"
    done = {(r["track"], r["start"]) for r in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    W = [w for w in windows(a.split)[a.part::a.parts] if (w[1], w[2]) not in done]
    if a.limit:
        W = W[:: max(1, len(W) // a.limit)][:a.limit]
    txt = enc.proc.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    t0 = time.time()

    def load(w):
        tr = F.Track(w[0])
        e = run_end(tr.frames, w[2])
        return [tr.image(int(i), enc.hw) for i in np.clip(np.arange(w[2], w[2] + 48), 0, e - 1)]
    fps = 12.5 if a.split == "3dhp" else 15.0
    meta = {"fps": fps, "total_num_frames": 48, "frames_indices": list(range(48)), "duration": 48 / fps, "height": enc.hw[0], "width": enc.hw[1]}
    with ThreadPoolExecutor(4) as ex, torch.no_grad(), open(out, "a") as f:
        nxt = None
        for i in range(0, len(W), a.bs):
            b = W[i:i + a.bs]
            fr = nxt.result() if nxt else [load(w) for w in b]
            nxt = ex.submit(lambda q: [load(w) for w in q], W[i + a.bs:i + 2 * a.bs])
            x = enc.proc(text=[txt] * len(b), videos=fr, video_metadata=[meta] * len(b), do_sample_frames=False, do_resize=False, return_tensors="pt").to("cuda")
            o = enc.net.generate(**x, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.pad_token_id)
            for w, y in zip(b, tok.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)):
                f.write(json.dumps({"track": w[1], "start": w[2], "text": y.strip()}) + "\n")
            f.flush()
            if (i // a.bs) % 10 == 0:
                print(a.split, i + len(b), len(W), f"{time.time() - t0:.0f}s", f"{torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", flush=True)


def cmd_encode(a):
    import torch
    enc = F.Qwen35(torch, "cuda")
    tok, lm = enc.proc.tokenizer, enc.net.model.language_model
    got = {}
    lm.layers[a.layer - 1].register_forward_hook(lambda m, i, o: got.__setitem__("h", (o[0] if isinstance(o, tuple) else o).detach()))
    head = "A description of the body motion of a person in a short video:\n"
    n0 = len(tok.encode(head, add_special_tokens=False))

    def hidden(text):
        ids = tok.encode(head + text, add_special_tokens=False)[:n0 + MAX_TOK]
        enc.net.model(input_ids=torch.tensor([ids], device="cuda"), use_cache=False)
        return got["h"][0, n0:].float()
    data = {}
    for sp in ("train", "validation", "test", "3dhp"):
        for f in sorted(TXT.glob(f"{sp}*.jsonl")):
            for r in map(json.loads, f.read_text().splitlines()):
                data.setdefault(sp, {}).setdefault(r["track"], {})[r["start"]] = r["text"]
    pf = F.FEAT / f"qwen_text_lm{a.layer}_pca.npz"
    with torch.no_grad():
        if not pf.exists():
            n, m, Cv = 0, 0, 0
            for tr in data["train"].values():
                for x in list(tr.values()):
                    h = hidden(x)
                    n, m, Cv = n + len(h), m + h.double().sum(0), Cv + h.T @ h
            mu = m / n
            w, V = torch.linalg.eigh((Cv.double() / n - torch.outer(mu, mu)).cpu())
            w, V = w.flip(0), V.flip(1)[:, :F.DIM]
            np.savez(pf, mean=mu.cpu().numpy().astype(np.float32), V=V.numpy().astype(np.float32), scale=float(torch.sqrt(w[:F.DIM].mean())), kept=float(w[:F.DIM].sum() / w.sum()))
            print("text PCA keeps", float(w[:F.DIM].sum() / w.sum()), "tokens", n, flush=True)
        P = {k: torch.from_numpy(v).cuda() if v.ndim else float(v) for k, v in np.load(pf).items()}
        for sp, d in data.items():
            (OUT / sp).mkdir(parents=True, exist_ok=True)
            for name, ws in d.items():
                st = sorted(ws)
                T, N = np.zeros((len(st), MAX_TOK, F.DIM), np.float16), np.zeros(len(st), np.int32)
                for i, s in enumerate(st):
                    h = ((hidden(ws[s]) - P["mean"]) @ P["V"] / P["scale"]).half().cpu().numpy()
                    T[i, :len(h)], N[i] = h, len(h)
                np.savez_compressed(OUT / sp / f"{name}.npz", tok=T, n=N, start=np.array(st))
            print(sp, len(d), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("write")
    p.add_argument("--split", required=True)
    p.add_argument("--bs", type=int, default=6)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p = sub.add_parser("encode")
    p.add_argument("--layer", type=int, required=True)
    a = ap.parse_args()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
