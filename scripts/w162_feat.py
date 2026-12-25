"""W162 subject crops and frozen features on one token grid (16 x 12) for every encoder.

    python w162_feat.py crops   --split train|validation|test                      CPU: W2/data/crops/<split>/<seq>__a<k>.npz
    python w162_feat.py pca     --enc <name>                                       GPU: PCA fitted on 3DPW TRAIN tokens
    python w162_feat.py extract --enc <name> --split train|validation|test|3dhp    GPU: W2/feat/<enc>/<split>/<track>.npy (N,192,384)

Crop: 3:4 window of 1.15 x the subject box (W161 box: GT-based jittered box on TRAIN, tracker / mask box on VAL and TEST), box track
smoothed, 1024 x 768 JPEG, every second frame (15 fps).  The same crop feeds all encoders, so tokens of all arms cover the same pixels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
W2 = Path(os.environ.get("W162_ROOT", "/ssd/nd/animcv-w162"))
CROP_HW, CROP_SCALE, GRID, DIM = (1024, 768), 1.15, (16, 12), 384
CROPS, FEAT = W2 / "data/crops", W2 / "feat"
MAX_BOX_GAP = 30                                            # frames (1 s): longer spans without a box stay without evidence


# ------------------------------------------------------------------------------------------------ crops ----------
def smooth_track(x, sigma):
    """Gaussian smoothing of a box track (inputs only), reflected ends."""
    n = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma) ** 2)
    k /= k.sum()
    n = min(n, len(x) - 1)
    if n < 1:
        return x
    k = k[len(k) // 2 - n:len(k) // 2 + n + 1]
    k = k / k.sum()
    p = np.pad(x, ((n, n), (0, 0)), mode="reflect")
    return np.stack([np.convolve(p[:, i], k, "valid") for i in range(x.shape[1])], 1)


def crop_affine(box):
    """(T,4) square boxes -> (T,2,3) image-to-crop matrices of the 3:4 crop."""
    c, side = (box[:, :2] + box[:, 2:]) / 2, box[:, 3] - box[:, 1]
    s = CROP_HW[0] / (CROP_SCALE * side)
    M = np.zeros((len(box), 2, 3))
    M[:, 0, 0] = M[:, 1, 1] = s
    M[:, 0, 2], M[:, 1, 2] = CROP_HW[1] / 2 - s * c[:, 0], CROP_HW[0] / 2 - s * c[:, 1]
    return M


def pack_jpegs(js):
    off = np.concatenate([[0], np.cumsum([len(j) for j in js])]).astype(np.int64)
    return {"data": np.concatenate(js).astype(np.uint8), "offs": off}


def smooth_boxes(box):
    """Fill gaps up to MAX_BOX_GAP, smooth each covered run -> boxes, usable flags."""
    ok = np.isfinite(box).all(1) & ((box[:, 2] - box[:, 0]) > 8)
    out, use = np.full_like(box, np.nan, float), ok.copy()
    idx = np.flatnonzero(ok)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= MAX_BOX_GAP:
            use[a:b] = True
    run = np.flatnonzero(np.diff(np.concatenate([[0], use.astype(int), [0]])))
    for s, e in zip(run[::2], run[1::2]):
        t = np.arange(s, e)
        k = idx[(idx >= s) & (idx < e)]
        b = np.stack([np.interp(t, k, box[k, i]) for i in range(4)], 1)
        cs = np.concatenate([(b[:, :2] + b[:, 2:]) / 2, b[:, 2:3] - b[:, :1]], 1)
        cs = smooth_track(cs, 4.0) if e - s > 3 else cs
        out[s:e] = np.concatenate([cs[:, :2] - cs[:, 2:] / 2, cs[:, :2] + cs[:, 2:] / 2], 1)
    return out, use


def token_mask(m4, M):
    """Share of subject-mask pixels under every token.  m4 (h,w) bool at 1/4 resolution, M image-to-crop."""
    import cv2
    A = M.copy() * 0.25                                     # crop / 4
    A[:, :2] *= 4                                           # mask pixel -> image pixel
    w = cv2.warpAffine(m4.astype(np.float32), A, (CROP_HW[1] // 4, CROP_HW[0] // 4), flags=cv2.INTER_LINEAR)
    return cv2.resize(w, (GRID[1], GRID[0]), interpolation=cv2.INTER_AREA)


def crop_track(job):
    import cv2
    import w161_common as C
    from w161_perceive import P, image_path, load_mask4
    split, seq, k = job
    fn = CROPS / split / f"{seq}__a{k}.npz"
    if fn.exists():
        return f"skip {seq} {k}"
    cv2.setNumThreads(1)
    z = np.load(C.W / "store" / split / f"{seq}__a{k}.npz")
    box, use = smooth_boxes(z["box"].astype(float))
    fr = np.flatnonzero(use[::2]) * 2
    M = crop_affine(box[fr])
    m4, _ = load_mask4(P / "sam2" / split / f"{seq}__a{k}.npz")

    def one(i):
        im = cv2.imread(str(image_path(seq, int(fr[i]))))
        inter = cv2.INTER_AREA if M[i][0, 0] < 1 else cv2.INTER_LINEAR
        return cv2.imencode(".jpg", cv2.warpAffine(im, M[i], (CROP_HW[1], CROP_HW[0]), flags=inter), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel(), im.shape[:2]
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(one, range(len(fr))))
    tm = np.stack([token_mask(m4[f], M[i]) for i, f in enumerate(fr)]) if len(fr) else np.zeros((0,) + GRID)
    np.savez(fn, **pack_jpegs([r[0] for r in res]), frames=fr, M=M, box=box[fr], wh=np.array(res[0][1][::-1]), mask=(tm * 255).astype(np.uint8), K=z["K"])
    return f"{split} {seq} a{k} {len(fr)} crops scale {np.median(M[:, 0, 0]):.2f}"


def cmd_crops(a):
    from multiprocessing import Pool
    import w161_common as C
    (CROPS / a.split).mkdir(parents=True, exist_ok=True)
    jobs = [(a.split,) + tuple([f.stem.rsplit("__a", 1)[0], int(f.stem.rsplit("__a", 1)[1])]) for f in sorted((C.W / "store" / a.split).glob("*__a*.npz"))]
    jobs = [j for j in jobs if j[1] not in C.GT_CORRUPT]
    with Pool(a.workers) as p:
        for r in p.imap_unordered(crop_track, jobs):
            print(r, flush=True)


# ------------------------------------------------------------------------------------------- crop reader ---------
class Track:
    def __init__(self, fn):
        import cv2
        self.cv2, z = cv2, np.load(fn)
        self.name, self.data, self.offs = fn.stem, z["data"], z["offs"]
        self.frames = z["frames"] if "frames" in z.files else np.arange(len(self.offs) - 1)
        self.M, self.box = z["M"], z["box"]

    def __len__(self):
        return len(self.offs) - 1

    def image(self, i, hw=CROP_HW):
        """RGB uint8 crop i at size hw."""
        im = self.cv2.imdecode(self.data[self.offs[i]:self.offs[i + 1]], 1)[:, :, ::-1]
        return im if hw == CROP_HW else self.cv2.resize(im, hw[::-1], interpolation=self.cv2.INTER_AREA)


def tracks(split):
    return sorted((CROPS / split).glob("*.npz"))


# ------------------------------------------------------------------------------------------- encoders ------------
def pool_tokens(x, torch):
    """(N,D,h,w) tokens -> (N,D,16,12) by area / bilinear resampling."""
    import torch.nn.functional as F
    if x.shape[-2:] == GRID:
        return x
    if x.shape[-2] % GRID[0] == 0 and x.shape[-1] % GRID[1] == 0:
        return F.avg_pool2d(x, (x.shape[-2] // GRID[0], x.shape[-1] // GRID[1]))
    return F.interpolate(x, GRID, mode="bilinear", antialias=True, align_corners=False)


class HMR2:
    """HMR2.0a ViT-H (supervised on 3D humans), the backbone inside WHAM; also returns its own SMPL output."""
    hw, video, dim = (256, 192), False, 1280
    batch = 48

    def __init__(self, torch, dev):
        src = "/home/nd/animcv-w146a.AH3KSpVl/wham-source"
        sys.path.insert(0, src)
        import os
        import types
        cwd = os.getcwd()
        os.chdir(src)                                                               # mean SMPL parameters are read from a relative path
        for n in ("lib", "lib.models", "lib.models.preproc", "lib.models.preproc.backbone", "lib.utils"):     # skip package inits: they load the WHAM network
            m = types.ModuleType(n)
            m.__path__ = [src + "/" + n.replace(".", "/")]
            sys.modules[n] = m
        try:
            import yacs.config  # noqa: F401
        except ImportError:                                                         # only imported there, never used
            m = types.ModuleType("yacs.config")
            m.CfgNode = dict
            sys.modules.update({"yacs": types.ModuleType("yacs"), "yacs.config": m})
        try:
            import timm.models.layers  # noqa: F401
        except ImportError:
            import timm.layers
            sys.modules["timm.models.layers"] = timm.layers
        from lib.models.preproc.backbone.hmr2 import HMR2 as Net
        net = Net()
        ck = torch.load(src + "/checkpoints/hmr2a.ckpt", map_location="cpu", weights_only=False)
        miss = net.load_state_dict(ck["state_dict"], strict=False)
        os.chdir(cwd)
        assert not [k for k in miss.missing_keys if "smpl." not in k], miss.missing_keys[:5]
        self.net, self.torch, self.dev = net.half().to(dev).eval(), torch, dev
        self.net.smpl_head.float()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    def __call__(self, x):
        t = self.torch
        f = self.net.backbone(((x / 255 - self.mean) / self.std).half())
        with t.autocast("cuda", enabled=False):
            p, cam, _ = self.net.smpl_head(f.float())
        self.extra = {"R": t.cat([p["global_orient"].reshape(-1, 1, 3, 3), p["body_pose"].reshape(-1, 23, 3, 3)], 1), "betas": p["betas"].reshape(-1, 10), "cam": cam}
        return f


class Sapiens2:
    """Sapiens2-0.8B: human-centric self-supervision, native 1024 x 768 input; 2 x 2 sub-tokens are kept per grid cell."""
    hw, video, dim = (1024, 768), False, 5120
    batch = 4

    def __init__(self, torch, dev):
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained("facebook/sapiens2-pretrain-0.8b", dtype=torch.float16).to(dev).eval()
        self.torch, self.dev = torch, dev
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    def __call__(self, x):
        import torch.nn.functional as F
        o = self.net(pixel_values=((x / 255 - self.mean) / self.std).half())
        h = o.last_hidden_state
        if h.dim() == 3:
            h = h[:, -64 * 48:].transpose(1, 2).reshape(len(x), -1, 64, 48)
        h = F.avg_pool2d(h.float(), 2)                                              # 32 x 24
        return F.pixel_unshuffle(h, 2)                                              # 16 x 12, 4 sub-tokens concatenated


class VJEPA21:
    """V-JEPA 2.1 ViT-L: video self-supervision.  64-frame chunks at 15 fps, tubelets of 2 frames, 384 x 288 input."""
    hw, video, dim = (384, 288), True, 1024
    chunk, stride, tub = 64, 48, 2

    def __init__(self, torch, dev):
        sys.path.insert(0, str(W2 / "vjepa2_src"))
        from src.hub.backbones import vjepa2_1_vit_large_384 as build
        enc = build(pretrained=False)
        enc = enc[0] if isinstance(enc, tuple) else enc
        ck = torch.load(W2 / "weights/vjepa21/vjepa2_1_vitl_dist_vitG_384.pt", map_location="cpu", weights_only=True)
        key = [k for k in ("ema_encoder", "target_encoder", "encoder") if k in ck][0]
        sd = {k.replace("module.", "").replace("backbone.", ""): v for k, v in ck[key].items()}
        miss = enc.load_state_dict(sd, strict=False)
        print("vjepa key", key, "missing", len(miss.missing_keys), "unexpected", len(miss.unexpected_keys), miss.missing_keys[:3], miss.unexpected_keys[:3], flush=True)
        assert not miss.missing_keys
        self.net, self.torch = enc.to(dev).eval(), torch
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev)[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev)[:, None, None]

    def __call__(self, x):
        """x (T,3,H,W) uint8-valued -> (T/2,D,h,w)."""
        t = self.torch
        v = ((x / 255 - self.mean) / self.std).transpose(0, 1)[None]
        with t.autocast("cuda", dtype=t.float16):
            o = self.net(v)
        o = o[-1] if isinstance(o, (list, tuple)) else o
        T, h, w = len(x) // 2, self.hw[0] // 16, self.hw[1] // 16
        return o.reshape(T, h, w, -1).permute(0, 3, 1, 2)


class Qwen35:
    """Qwen3.5-9B (4-bit): merged vision tokens and language-model hidden states of the video tokens (instruction before the video)."""
    hw, video, dim = (512, 384), True, 4096
    chunk, stride, tub = 48, 48, 2
    layers = (8, 16, 24)
    PROMPT = ("Watch the person in the centre of this video. Pay attention to the position and orientation of the body, head, arms, hands, legs and feet, "
              "to the person's own left and right side, to depth, and to how the body moves over time.")

    def __init__(self, torch, dev, rid="Qwen/Qwen3.5-9B"):
        from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True, llm_int8_skip_modules=["visual", "lm_head"])
        self.net = AutoModelForImageTextToText.from_pretrained(rid, quantization_config=q, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
        self.proc, self.torch, self.dev = AutoProcessor.from_pretrained(rid), torch, dev

    def inputs(self, frames, fps=15.0):
        """frames: (T,H,W,3) uint8 -> processor inputs with the instruction before the video."""
        msg = [{"role": "user", "content": [{"type": "text", "text": self.PROMPT}, {"type": "video"}]}]
        txt = self.proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=False)
        meta = {"fps": fps, "total_num_frames": len(frames), "frames_indices": list(range(len(frames))), "duration": len(frames) / fps, "height": frames.shape[1], "width": frames.shape[2]}
        return self.proc(text=[txt], videos=[list(frames)], video_metadata=[meta], do_sample_frames=False, do_resize=False, return_tensors="pt").to(self.dev)

    def __call__(self, frames):
        """-> {"vision": (T/2,D,16,12), "lm8": ..., ...}"""
        t = self.torch
        b = self.inputs(frames)
        o = self._run(b)
        m = b["input_ids"][0] == self.net.config.video_token_id
        n = len(frames) // 2
        assert int(m.sum()) == n * GRID[0] * GRID[1], (int(m.sum()), b["video_grid_thw"])
        return {k: h[0][m].reshape(n, GRID[0], GRID[1], -1).permute(0, 3, 1, 2).float() for k, h in o.items()}

    def _run(self, b):
        """Forward with hooks: input embeddings after vision merging and the chosen decoder layers."""
        lm = self.net.model.language_model
        got, hs = {}, []
        hs.append(lm.layers[0].register_forward_pre_hook(lambda m, a, kw: got.__setitem__("vision", (a[0] if a else kw["hidden_states"]).detach()), with_kwargs=True))
        for i in self.layers:
            hs.append(lm.layers[i - 1].register_forward_hook(lambda m, a, o, i=i: got.__setitem__(f"lm{i}", (o[0] if isinstance(o, tuple) else o).detach())))
        try:
            self.net.model(**b, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        return got


ENC = {"hmr2": HMR2, "sapiens2": Sapiens2, "vjepa": VJEPA21, "qwen": Qwen35}


def outputs_of(name):
    return ["vision"] + [f"lm{i}" for i in Qwen35.layers] if name == "qwen" else [None]


def run_track(enc, name, tr, torch, dev, sub=None):
    """Yield (indices, {output: (n,D,16,12)}, extra) for a crop track; video encoders use overlapping chunks and keep the centre."""
    cls = ENC[name]
    N = len(tr)
    with ThreadPoolExecutor(6) as ex:
        if not cls.video:
            idx = np.arange(N) if sub is None else np.arange(N)[::sub]
            nxt = [idx[i:i + cls.batch] for i in range(0, len(idx), cls.batch)]
            for b in nxt:
                im = np.stack(list(ex.map(lambda i: tr.image(int(i), cls.hw), b)))
                x = torch.from_numpy(im).to(dev).permute(0, 3, 1, 2).float()
                f = enc(x)
                yield b, {None: pool_tokens(f.float(), torch)}, getattr(enc, "extra", None)
            return
        # contiguous 15 fps runs
        fr = tr.frames
        step = np.median(np.diff(fr)) if N > 1 else 1
        cut = np.flatnonzero(np.diff(fr) != step) + 1
        for s, e in zip(np.concatenate([[0], cut]), np.concatenate([cut, [N]])):
            starts = list(range(int(s), max(int(e) - cls.chunk, int(s)) + 1, cls.stride))
            if starts[-1] + cls.chunk < e:
                starts.append(int(e) - cls.chunk)
            if sub is not None:
                starts = starts[::sub]
            mid = np.array(starts) + cls.chunk / 2
            for j, c in enumerate(starts):
                ii = np.clip(np.arange(c, c + cls.chunk), s, e - 1)                    # short runs repeat the last frame
                im = np.stack(list(ex.map(lambda i: tr.image(int(i), cls.hw), ii)))
                o = enc(im) if name == "qwen" else enc(torch.from_numpy(im).to(dev).permute(0, 3, 1, 2).float())
                o = o if isinstance(o, dict) else {None: o}
                t = np.arange(c, min(c + cls.chunk, e))
                keep = t if sub is not None else t[np.abs(t[:, None] + 0.5 - mid[None]).argmin(1) == j]
                yield keep, {k: pool_tokens(v.float(), torch)[(keep - c) // cls.tub] for k, v in o.items()}, None


def pca_path(name, out):
    return FEAT / f"{name}{'' if out is None else '_' + out}_pca.npz"


def cmd_pca(a):
    import torch
    dev = torch.device("cuda")
    enc = ENC[a.enc](torch, dev)
    rng = np.random.default_rng(162)
    acc = {}
    t0 = time.time()
    with torch.no_grad():
        for fn in tracks("train"):
            tr = Track(fn)
            for idx, o, _ in run_track(enc, a.enc, tr, torch, dev, sub=a.sub):
                for k, v in o.items():
                    v = v.permute(0, 2, 3, 1).reshape(-1, v.shape[1])
                    s = acc.setdefault(k, {"n": 0, "m": 0, "C": 0})
                    q = torch.from_numpy(rng.permutation(len(v))[:max(len(v) // 4, 1)]).to(dev)
                    x = v[q].double() if v.shape[1] <= 1536 else v[q].float()
                    s["n"], s["m"], s["C"] = s["n"] + len(x), s["m"] + x.sum(0), s["C"] + x.T @ x
            print(fn.stem, {k: s["n"] for k, s in acc.items()}, f"{time.time() - t0:.0f}s", flush=True)
        FEAT.mkdir(parents=True, exist_ok=True)
        for k, s in acc.items():
            mu = s["m"] / s["n"]
            Cv = (s["C"] / s["n"] - torch.outer(mu, mu)).double().cpu() if len(mu) > 1536 else s["C"] / s["n"] - torch.outer(mu, mu)
            w, V = torch.linalg.eigh(Cv)
            V, w = V.flip(1)[:, :DIM], w.flip(0)
            print(k, "variance kept by", DIM, float(w[:DIM].sum() / w.sum()), "of", len(w), flush=True)
            np.savez(pca_path(a.enc, k), mean=mu.cpu().numpy().astype(np.float32), V=V.cpu().numpy().astype(np.float32), scale=float(torch.sqrt(w[:DIM].mean())), kept=float(w[:DIM].sum() / w.sum()), n=s["n"])


def cmd_extract(a):
    import torch
    dev = torch.device("cuda")
    enc = None
    outs = outputs_of(a.enc)
    P = {k: {q: torch.from_numpy(v).to(dev) if v.ndim else float(v) for q, v in np.load(pca_path(a.enc, k)).items()} for k in outs}
    t0, n = time.time(), 0
    fl = tracks(a.split)[a.part::a.parts]
    with torch.no_grad():
        for fn in fl:
            tg = {k: FEAT / (a.enc if k is None else f"{a.enc}_{k}") / a.split / f"{fn.stem}.npy" for k in outs}
            if all(p.exists() for p in tg.values()):
                continue
            enc = enc or ENC[a.enc](torch, dev)
            tr = Track(fn)
            buf = {k: np.zeros((len(tr), GRID[0] * GRID[1], DIM), np.float16) for k in outs}
            done, ext = np.zeros(len(tr), bool), {}
            for idx, o, x in run_track(enc, a.enc, tr, torch, dev):
                for k, v in o.items():
                    v = v.flatten(2).transpose(1, 2)                                   # (n,192,D)
                    buf[k][idx] = (((v - P[k]["mean"]) @ P[k]["V"]) / P[k]["scale"]).half().cpu().numpy()
                done[idx] = True
                for q, v in (x or {}).items():
                    ext.setdefault(q, []).append(v.float().cpu().numpy())
            assert done.all(), fn
            for k, p in tg.items():
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, buf[k])
            if ext:
                np.savez_compressed(FEAT / a.enc / a.split / f"{fn.stem}__native.npz", **{q: np.concatenate(v) for q, v in ext.items()})
            n += len(tr)
            print(a.enc, a.split, fn.stem, len(tr), f"total {n} frames {n / (time.time() - t0):.1f}/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("crops")
    p.add_argument("--split", required=True)
    p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("pca")
    p.add_argument("--enc", required=True, choices=sorted(ENC))
    p.add_argument("--sub", type=int, default=8)
    p = sub.add_parser("extract")
    p.add_argument("--enc", required=True, choices=sorted(ENC))
    p.add_argument("--split", required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    a = ap.parse_args()
    {"crops": cmd_crops, "pca": cmd_pca, "extract": cmd_extract}[a.cmd](a)


if __name__ == "__main__":
    main()
