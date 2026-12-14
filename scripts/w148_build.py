"""W148 Phases 2-4: whole-body capability population, runtime person crops, references and inference items (vislab70).

Two stages, run in order:
  select      : freezes the evaluation population from reference/population metadata only (no model output of any kind
                is read).  Writes population.json.
  materialize : runtime person detection (frozen YOLOv8x shipped with the W146A WHAM release, person class) on every
                frame a target needs, evaluation-only association of the detection to the reference subject, square
                crops, reference labels, historical predictions and the item manifest.

Populations
  NEW   = the 15 official 3DPW TEST sequences NOT used by W146B/W147 (previously unused for VLM work; S0 and HMR 2.0b
          W97 predictions exist at every 5th native frame).  Primary capability population.
  HDHP  = MPI-INF-3DHP test set TS1-TS6 (measured joints, single person, no SMPL rotations).  Independent population.
  DEV   = the W146B/W147 3DPW TEST clips (frozen WHAM available).  Historical development-comparison data only.
  PROBE = 3DPW official TRAIN and VALIDATION sequences, used only to fit diagnostic probes (sequence-disjoint).
Target-person selection for model input uses only the runtime detection box; the reference decides only WHICH runtime
detection is the evaluated subject (identity association, recorded) and is never drawn into the pixels or prompts of
source-only conditions.  Oracle conditions (C, D, E) are labelled as such.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w146b_core as core  # noqa: E402
import w148_contract as C  # noqa: E402
from motion.torso_frame import torso_frames  # noqa: E402

SEED = 148
K = {"NEW": 5, "HDHP": 8, "DEV": 4, "PROBE": 10}
MAX_ACTORS_PER_SEQUENCE = 2
SPACING = {"NEW": 45, "DEV": 45, "PROBE": 30, "HDHP": 3}       # native frames (HDHP: valid-frame steps)
B_OFFSETS = (-12, -6, 0, 6, 12)                                # 0.2 s at 30 fps; 0.8 s span
CROP_PX, CROP_MARGIN = 512, 1.2
YOLO_CONF, ASSOC_IOU = 0.25, 0.3
W146B_SEQUENCES_EXCLUDED = True
MAX_NEW = {"SK2D": 300, "SK3D": 330, "REL": 110, "ORI": 160, "TEMP": 150, "MATCH": 40, "REGION": 24, "FEAT": 1}
EXTRA_TAGS = ("frontal", "rear_facing", "crossed_limbs", "multi_person", "walking", "fast_limb")
HDHP_ACTIVITY = {1: "standing_walking", 2: "exercise", 3: "sitting", 4: "reach_crouch", 5: "on_floor", 6: "sports",
                 7: "misc"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


class Namer:
    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def __call__(self, ext):
        while True:
            n = "".join(self.rng.choice(list("0123456789abcdef"), 16)) + ext
            if n not in self.used:
                self.used.add(n)
                return n


# ------------------------------------------------------------------ references ---------------------------------------
SMPL_IDX = [C.SMPL24[n] for n in C.NAMES]


class Seq3DPW:
    def __init__(self, path):
        self.ref = core.Reference3DPW(path)
        with Path(path).open("rb") as h:
            raw = pickle.load(h, encoding="latin1")
        self.poses = [np.asarray(p, float) for p in raw["poses"]]
        self.name = self.ref.name

    def frames(self, a):
        return self.ref.frames(a)

    def state(self, a, f):
        """Reference whole-body state at one native frame (camera canonical, metres)."""
        A = self.ref.actors[a]
        jcv = A["jcv"][f][SMPL_IDX]
        j = jcv @ core.CV_TO_CANON.T
        uv, z = self.ref.project(a, f)
        uv = uv[SMPL_IDX]
        valid = np.isfinite(uv).all(1) & (z[SMPL_IDX] > 0)
        p = self.poses[a][f]
        G9 = core.rotvec_to_matrix(p[0:3]) @ core.rotvec_to_matrix(p[9:12]) @ core.rotvec_to_matrix(p[18:21]) @ \
            core.rotvec_to_matrix(p[27:30])
        Rt_native = core.CV_TO_CANON @ A["Rwc"][f] @ G9 @ core.SMPL_BODY
        Rt_j, Rp_j = torso_frames(j - j[0])
        return {"j": j, "uv": uv, "valid": valid, "Rp": A["pelvis"][f], "Rt": Rt_native, "Rp_joint": Rp_j,
                "Rt_joint": Rt_j, "up": A["up"][f], "dataset": "3dpw",
                "elbow_native_deg": [float(np.degrees(np.linalg.norm(p[3 * 18:3 * 18 + 3]))),
                                     float(np.degrees(np.linalg.norm(p[3 * 19:3 * 19 + 3])))]}

    def yaws(self, a, frames):
        """World yaw (right-handed about world +Y, + = turn to the person's left) and camera-relative yaw of the native
        pelvis forward axis, unwrapped over ``frames``."""
        A = self.ref.actors[a]
        fw = A["Rgo"][frames][:, :, 2]
        yw = np.degrees(np.unwrap(np.arctan2(-fw[:, 2], fw[:, 0])))
        yc = []
        for f in frames:
            up = C.unit(A["up"][f])
            b1 = C.unit(np.array([1.0, 0, 0]) - up[0] * up)
            b2 = np.cross(up, b1)
            fc = A["pelvis"][f][:, 1]
            yc.append(math.atan2(float(fc @ b2), float(fc @ b1)))
        return yw, np.degrees(np.unwrap(np.array(yc)))


class Seq3DHP:
    def __init__(self, root, ts):
        import h5py
        f = h5py.File(Path(root) / ts / "annot_data.mat", "r")
        self.name, self.root = ts, Path(root)
        self.a3 = np.array(f["annot3"])[:, 0] / 1000.0
        self.a2 = np.array(f["annot2"])[:, 0]
        self.valid_frame = np.array(f["valid_frame"]).ravel() > 0
        self.activity = np.array(f["activity_annotation"]).ravel().astype(int)

    def state(self, f):
        idx = [C.HDHP17[n] for n in C.NAMES]
        j = np.full((17, 3), np.nan)
        uv = np.full((17, 2), np.nan)
        for k, s in enumerate(idx):
            if s is not None:
                j[k] = self.a3[f, s] @ core.CV_TO_CANON.T
                uv[k] = self.a2[f, s]
        valid = np.isfinite(uv).all(1) & np.isfinite(j).all(1) & (j[:, 1] > 0)
        jj = j - j[0]
        jt = jj.copy()
        jt[8] = jj[9]                       # trunk top substitute (3DHP has no thorax): neck; declared
        Rt_j, Rp_j = torso_frames(jt)
        return {"j": j, "uv": uv, "valid": valid, "Rp": Rp_j, "Rt": Rt_j, "Rp_joint": Rp_j, "Rt_joint": Rt_j,
                "up": None, "dataset": "3dhp", "activity": HDHP_ACTIVITY.get(int(self.activity[f]), "unknown")}

    def image(self, f):
        return self.root / self.name / "imageSequence" / f"img_{f + 1:06d}.jpg"


def ori_reference(st):
    """Reference orientation labels + availability.  3DPW: native SMPL pelvis/thorax, gravity up.  3DHP: joint-derived
    frames (trunk top = neck), camera-up approximation for facing, lean unavailable."""
    j = st["j"] - st["j"][0]
    if st["dataset"] == "3dpw":
        lab = C.orientation_labels(j, st["Rp"], st["Rt"], st["up"])
        joint = C.orientation_labels(j, st["Rp_joint"], st["Rt_joint"], st["up"])
        avail = {k: "native_smpl" if k in ("hips_facing", "chest_facing", "twist") else
                 ("joint_derived_gravity" if k == "lean" else "joint_derived") for k in C.ORI_FIELDS}
    else:
        jt = j.copy()
        jt[8] = j[9]
        lab = C.orientation_labels(jt, st["Rp"], st["Rt"], np.array([0.0, 0, 1.0]))
        lab["lean"] = "UNAVAILABLE"
        joint = dict(lab)
        avail = {k: "joint_derived_camera_up_approx" if k in ("hips_facing", "chest_facing") else
                 ("unavailable" if k == "lean" else "joint_derived_neck_trunk") for k in C.ORI_FIELDS}
    return lab, joint, avail


def pair_reference(uv1000, depth, valid, available):
    ext = C.image_extent(uv1000, valid & available)
    out = {}
    for a, b in C.PAIRS:
        if not (available[a] and available[b]):
            out[f"{a}-{b}"] = "UNAVAILABLE"
            continue
        out[f"{a}-{b}"] = C.pair_relation(uv1000, depth, valid, a, b, ext)
    return out, ext


# ------------------------------------------------------------------ selection ----------------------------------------
def extra_tags(seq, a, f):
    st = seq.state(a, f)
    A = seq.ref.actors[a]
    j = st["j"] - st["j"][0]
    tags = set()
    th = C.facing_angle(st["Rp"], st["up"])
    if th is not None:
        tags.add("frontal" if abs(th) < 60 else ("rear_facing" if abs(th) > 120 else "side"))
    x = st["Rp"][:, 0]
    if float(j[13] @ x) > 0.05 or float(j[16] @ x) < -0.05:
        tags.add("crossed_limbs")
    uv = st["uv"][st["valid"]]
    if len(uv):
        lo, hi = uv.min(0), uv.max(0)
        for b in range(len(seq.ref.actors)):
            if b == a or f >= seq.frames(b) or not seq.ref.actors[b]["valid"][f]:
                continue
            uvb, zb = seq.ref.project(b, f)
            okb = np.isfinite(uvb).all(1) & (zb > 0)
            if okb.sum() < 4:
                continue
            lb, hb = uvb[okb].min(0), uvb[okb].max(0)
            if (np.minimum(hi, hb) > np.maximum(lo, lb)).all():
                tags.add("multi_person")
    n = seq.frames(a)
    f0, f1 = max(0, f - 5), min(n - 1, f + 5)
    dt = (f1 - f0) / core.FPS
    world = lambda t: A["Rwc"][t].T @ (A["jcv"][t][0] - A["tc"][t])  # noqa: E731
    v = world(f1) - world(f0)
    v[1] = 0.0
    if dt > 0 and np.linalg.norm(v) / dt >= 0.6:
        tags.add("walking")
    lim = A["g17"][[f0, f1]][:, [3, 6, 13, 16]]
    if dt > 0 and float(np.max(np.linalg.norm(lim[1] - lim[0], axis=1))) / dt >= 1.5:
        tags.add("fast_limb")
    return tags


def greedy_pick(cands, k, spacing, rng, global_counts):
    """cands: list of (frame, tags).  Pick up to k frames covering the globally rarest tags first (seeded ties)."""
    chosen = []
    order = list(rng.permutation(len(cands)))
    for _ in range(k):
        best, best_key = None, None
        for i in order:
            f, tags = cands[i]
            if any(abs(f - g) < spacing for g, _ in chosen):
                continue
            rare = min([global_counts[t] for t in tags], default=10 ** 6)
            key = (rare, -len(tags))
            if best_key is None or key < best_key:
                best, best_key = i, key
        if best is None:
            break
        chosen.append(cands[best])
        for t in cands[best][1]:
            global_counts[t] += 1
    return sorted(chosen)


def stage_select(args):
    rng = np.random.default_rng(SEED)
    hist = args.hist
    bank = json.loads((hist / "bank_3dpw_paired_v2.json").read_text())["samples"]
    bank_at = {(s["split"], s["sequence_id"], s["frame_index"]): i for i, s in enumerate(bank)}
    hmr = np.load(hist / "hmr_pred_full.npz")
    hmr_ok = {(str(pp), int(bp)) for pp, bp, v in zip(hmr["population"], hmr["index"][0], hmr["valid"]) if v}
    w146b = json.loads(args.population.read_text())
    dev_seqs = sorted({c["sequence"] for c in w146b["clips"]})
    test_dir = args.raw3dpw / "sequenceFiles" / "test"
    all_test = sorted(p.stem for p in test_dir.glob("*.pkl"))
    new_seqs = [s for s in all_test if s not in dev_seqs]
    targets, trace = [], {"NEW": {}, "DEV": {}, "HDHP": {}, "PROBE": {}}
    counts = Counter()
    # ---------------- NEW
    for s in new_seqs:
        seq = Seq3DPW(test_dir / f"{s}.pkl")
        actors = list(range(len(seq.ref.actors)))[:MAX_ACTORS_PER_SEQUENCE]
        for a in actors:
            labels, _ = core.cohort_labels(seq.ref, a)
            n = seq.frames(a)
            cands = []
            for f in range(n):
                p = bank_at.get(("test", f"3dpw:{s}:actor{a}", f))
                if p is None or ("3dpw_test", p) not in hmr_ok:
                    continue
                win = [f + o for o in B_OFFSETS]
                if win[0] < 0 or win[-1] >= n or not all(seq.ref.actors[a]["valid"][w] for w in win):
                    continue
                tags = {c for c in core.COHORTS if labels[c][f]} | extra_tags(seq, a, f)
                cands.append((f, tags or {"none"}))
            pick = greedy_pick(cands, K["NEW"], SPACING["NEW"], rng, counts)
            trace["NEW"][f"{s}:{a}"] = {"candidates": len(cands), "picked": len(pick)}
            for f, tags in pick:
                targets.append({"pop": "NEW", "dataset": "3dpw", "sequence": s, "split_dir": "test", "actor": a, "frame": f,
                                "tags": sorted(tags), "bank_position": bank_at[("test", f"3dpw:{s}:actor{a}", f)]})
    # ---------------- DEV (W146B rows; frozen WHAM exists)
    dcounts = Counter()
    for clip in w146b["clips"]:
        seq = Seq3DPW(test_dir / f"{clip['sequence']}.pkl")
        for a in sorted({r["actor"] for r in clip["rows"]}):
            cands = []
            for r in clip["rows"]:
                if r["actor"] != a or not r["reference_valid"]:
                    continue
                f = r["frame_index"]
                if ("3dpw_test", r["bank_position"]) not in hmr_ok:
                    continue
                cands.append((f, set(r["cohorts"]) | extra_tags(seq, a, f) or {"none"}))
            pick = greedy_pick(cands, K["DEV"], SPACING["DEV"], rng, dcounts)
            trace["DEV"][f"{clip['clip_id']}:{a}"] = {"candidates": len(cands), "picked": len(pick)}
            for f, tags in pick:
                targets.append({"pop": "DEV", "dataset": "3dpw", "sequence": clip["sequence"], "split_dir": "test",
                                "actor": a, "frame": f, "clip_id": clip["clip_id"], "tags": sorted(tags),
                                "bank_position": bank_at[("test", f"3dpw:{clip['sequence']}:actor{a}", f)]})
    # ---------------- HDHP
    hcounts = Counter()
    for ts in ("TS1", "TS2", "TS3", "TS4", "TS5", "TS6"):
        sq = Seq3DHP(args.hdhp, ts)
        vf = np.flatnonzero(sq.valid_frame)
        cands = []
        for rank, f in enumerate(vf):
            st = sq.state(int(f))
            if not st["valid"][[0, 1, 4, 9, 11, 14]].all():
                continue
            lab, _, _ = ori_reference(st)
            tags = {st["activity"]}
            if lab["hips_facing"] is not None:
                tags.add(f"facing_{lab['hips_facing']}")
            if lab["l_elbow"] == "bent" or lab["r_elbow"] == "bent":
                tags.add("elbow_bent")
            cands.append((rank, tags))
        pick = greedy_pick(cands, K["HDHP"], SPACING["HDHP"], rng, hcounts)
        trace["HDHP"][ts] = {"valid_frames": int(len(vf)), "candidates": len(cands), "picked": len(pick)}
        for rank, tags in pick:
            targets.append({"pop": "HDHP", "dataset": "3dhp", "sequence": ts, "actor": 0, "frame": int(vf[rank]),
                            "tags": sorted(tags)})
    # ---------------- PROBE (train + validation; sequence-disjoint from every evaluation population)
    for split_dir in ("train", "validation"):
        for p in sorted((args.raw3dpw / "sequenceFiles" / split_dir).glob("*.pkl")):
            seq = Seq3DPW(p)
            for a in range(len(seq.ref.actors)):
                ok = np.flatnonzero(seq.ref.actors[a]["valid"])
                if len(ok) < K["PROBE"]:
                    continue
                step = len(ok) / K["PROBE"]
                off = float(rng.uniform(0, step))
                fr = sorted({int(ok[min(len(ok) - 1, int(off + i * step))]) for i in range(K["PROBE"])})
                trace["PROBE"][f"{p.stem}:{a}"] = len(fr)
                for f in fr:
                    targets.append({"pop": "PROBE", "dataset": "3dpw", "sequence": p.stem, "split_dir": split_dir,
                                    "actor": a, "frame": f, "tags": []})
    for i, t in enumerate(targets):
        t["tid"] = f"t{i:04d}"
    eval_seqs = {t["sequence"] for t in targets if t["pop"] in ("NEW", "DEV")}
    probe_seqs = {t["sequence"] for t in targets if t["pop"] == "PROBE"}
    if eval_seqs & probe_seqs or {t["sequence"] for t in targets if t["pop"] == "NEW"} & set(dev_seqs):
        raise SystemExit("STOP: split overlap")
    pop = {"schema": "w148_population_v1", "seed": SEED, "K": K, "spacing": SPACING, "b_offsets": B_OFFSETS,
           "new_sequences": new_seqs, "dev_sequences": dev_seqs, "w146b_population_sha256": sha(args.population),
           "rules": {"NEW": "15 official 3DPW TEST sequences minus the 9 W146B/W147 sequences; <= 2 actors per sequence; "
                            "candidate = W97 bank row with valid HMR 2.0b and reference-valid +-12 native frames; greedy "
                            "rarest-tag coverage (W146B cohort rules + extra tags), >= 45 frames apart, seeded",
                     "DEV": "W146B scored rows (reference valid, HMR valid), greedy rarest W146B-cohort coverage, 4 per clip-actor",
                     "HDHP": "valid_frame rows with valid core joints, greedy rarest activity/facing/elbow tag coverage, 8 per TS",
                     "PROBE": "10 evenly spaced valid frames per actor of every official 3DPW train/validation sequence"},
           "selection_inputs": "reference geometry, W146B population metadata, bank/HMR validity flags; no model output",
           "trace": trace, "targets": targets,
           "counts": dict(Counter(t["pop"] for t in targets)), "tag_counts": {
               p: dict(Counter(g for t in targets if t["pop"] == p for g in t["tags"])) for p in ("NEW", "DEV", "HDHP")}}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "population.json").write_text(json.dumps(pop, indent=1))
    print(json.dumps({"counts": pop["counts"], "sha256": sha(args.out / "population.json")}))


# ------------------------------------------------------------------ runtime detection ---------------------------------
def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def ref_box(uv, valid, pad=0.1):
    p = uv[valid]
    lo, hi = p.min(0), p.max(0)
    d = (hi - lo) * pad
    return [float(lo[0] - d[0]), float(lo[1] - d[1]), float(hi[0] + d[0]), float(hi[1] + d[1])]


def square(box, margin=CROP_MARGIN):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    s = max(box[2] - box[0], box[3] - box[1]) * margin
    return [cx - s / 2, cy - s / 2, s]


def crop(img, sq):
    import cv2
    x0, y0, s = sq
    k = CROP_PX / s
    M = np.array([[k, 0, -x0 * k], [0, k, -y0 * k]], float)
    return cv2.warpAffine(img, M, (CROP_PX, CROP_PX), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def to1000(uv, sq):
    x0, y0, s = sq
    return (np.asarray(uv, float) - np.array([x0, y0])) / s * 1000.0


# ------------------------------------------------------------------ materialize ---------------------------------------
def stage_materialize(args):
    import cv2
    import w146b_evaluate as ev
    import w147_core as w7
    t_start = time.time()
    pop = json.loads((args.out / "population.json").read_text())
    rng = np.random.default_rng(SEED + 1)
    namer = Namer(np.random.default_rng(SEED + 2))
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    hist = args.hist
    bank = json.loads((hist / "bank_3dpw_paired_v2.json").read_text())["samples"]
    input_valid = np.load(hist / "bank_3dpw_paired_v2.npz")["input_valid"]
    s0 = np.load(hist / "prediction_test.npy")
    s0_row = {p: k for k, p in enumerate([i for i, s in enumerate(bank) if s["split"] == "test"])}
    hmr = np.load(hist / "hmr_pred_full.npz")
    hmr_at = {(str(pp), int(bp)): i for i, (pp, bp) in enumerate(zip(hmr["population"], hmr["index"][0]))}
    seqs, hdhp = {}, {}

    def S(t):
        if t["dataset"] == "3dhp":
            if t["sequence"] not in hdhp:
                hdhp[t["sequence"]] = Seq3DHP(args.hdhp, t["sequence"])
            return hdhp[t["sequence"]]
        if t["sequence"] not in seqs:
            seqs[t["sequence"]] = Seq3DPW(args.raw3dpw / "sequenceFiles" / t["split_dir"] / f"{t['sequence']}.pkl")
        return seqs[t["sequence"]]

    def image_path(t, f):
        if t["dataset"] == "3dhp":
            return S(t).image(f)
        return args.raw3dpw / "imageFiles" / t["sequence"] / f"image_{f:05d}.jpg"

    def frames_of(t):
        return [t["frame"] + o for o in B_OFFSETS] if (t["pop"] == "NEW") else [t["frame"]]

    # ---------------- runtime detection (frozen YOLOv8x, person class)
    from ultralytics import YOLO
    import torch
    det_model = YOLO(str(args.yolo))
    need = sorted({str(image_path(t, f)) for t in pop["targets"] for f in frames_of(t)})
    dets = {}
    t_det = time.time()
    for i in range(0, len(need), 16):
        chunk = need[i:i + 16]
        res = det_model.predict(chunk, classes=[0], conf=YOLO_CONF, verbose=False, device=0)
        for pth, r in zip(chunk, res):
            dets[pth] = [[float(v) for v in b] + [float(c)] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    det_seconds = time.time() - t_det
    det_device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

    def runtime_box(t, f):
        sq = S(t)
        st = sq.state(f) if t["dataset"] == "3dhp" else sq.state(t["actor"], f)
        ok = st["valid"]
        if ok.sum() < 4:
            return None, None
        rb = ref_box(st["uv"], ok)
        cands = dets.get(str(image_path(t, f)), [])
        if not cands:
            return None, None
        scores = [iou(rb, d[:4]) for d in cands]
        k = int(np.argmax(scores))
        return (cands[k][:4], {"iou": scores[k], "conf": cands[k][4], "detections": len(cands)}) if scores[k] >= ASSOC_IOU else (None, {"iou": scores[k], "detections": len(cands)})

    items, labels, refs = [], {}, {}
    acct = Counter()
    wham_cache = {}
    smpl = ev.Smpl(args.smpl)
    w146b = {c["clip_id"]: c for c in json.loads(args.population.read_text())["clips"]}
    plans_needed = [t for t in pop["targets"] if t["pop"] != "PROBE"]
    plans = C.query_plan(len(plans_needed), SEED + 3,
                         available=[[k for k in range(17) if not (t["dataset"] == "3dhp" and k == 8)] for t in plans_needed])
    plan_of = {t["tid"]: p for t, p in zip(plans_needed, plans)}

    def add(t, cond, readout, images, prompt, label, **meta):
        iid = f"i{len(items):05d}"
        items.append({"item": iid, "tid": t["tid"], "pop": t["pop"], "dataset": t["dataset"], "sequence": t["sequence"],
                      "condition": cond, "readout": readout, "images": images, "prompt": prompt,
                      "max_new_tokens": MAX_NEW[readout], **meta})
        labels[iid] = label
        return iid

    def save(img):
        n = namer(".jpg")
        cv2.imwrite(str(args.out / "images" / n), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return n

    def d_text(p):
        return (p.replace(C._TARGET, "No image is given. The target person is described by the 3D data below.")
                .replace("in the image", "in the camera view").replace("image right", "camera-view right")
                .replace("image left", "camera-view left").replace("image horizontal", "camera-view horizontal")
                .replace("image vertical", "camera-view vertical"))

    target_rows = []
    for t in pop["targets"]:
        sq = S(t)
        f = t["frame"]
        st = sq.state(f) if t["dataset"] == "3dhp" else sq.state(t["actor"], f)
        box, det = runtime_box(t, f)
        if box is None:
            acct[f"{t['pop']}:no_runtime_detection"] += 1
            target_rows.append({**t, "status": "NO_RUNTIME_DETECTION", "detection": det})
            continue
        sqA = square(box)
        img = cv2.imread(str(image_path(t, f)))
        if img is None:
            raise SystemExit(f"STOP: missing frame {image_path(t, f)}")
        cropA = crop(img, sqA)
        imA = save(cropA)
        available = np.array([not (t["dataset"] == "3dhp" and k == 8) for k in range(17)])
        uv1000 = to1000(st["uv"], sqA)
        valid = st["valid"] & available
        depth = st["j"][:, 1]
        rel, ext = pair_reference(uv1000, depth, valid, available)
        ori, ori_joint, ori_avail = ori_reference(st)
        jrel = st["j"] - st["j"][0]
        others = []
        if t["dataset"] == "3dpw":
            for b in range(len(sq.ref.actors)):
                if b != t["actor"] and f < sq.frames(b) and sq.ref.actors[b]["valid"][f]:
                    uvb, zb = sq.ref.project(b, f)
                    others.append(to1000(uvb[SMPL_IDX], sqA).tolist())
        in_crop = valid & (uv1000 >= 0).all(1) & (uv1000 <= 1000).all(1)
        R = {"tid": t["tid"], "pop": t["pop"], "dataset": t["dataset"], "sequence": t["sequence"], "actor": t["actor"],
             "frame": f, "tags": t["tags"], "crop": sqA, "detection": det, "uv1000": uv1000.tolist(),
             "valid": valid.tolist(), "available": available.tolist(), "in_crop": in_crop.tolist(),
             "j_cam": st["j"].tolist(), "extent1000": ext, "rel": rel, "ori": ori, "ori_joint": ori_joint,
             "ori_availability": ori_avail, "others_uv1000": others,
             "Rp": None if st["Rp"] is None else np.asarray(st["Rp"]).tolist(),
             "Rt": None if st["Rt"] is None else np.asarray(st["Rt"]).tolist(),
             "Rp_joint": None if st["Rp_joint"] is None else np.asarray(st["Rp_joint"]).tolist(),
             "Rt_joint": None if st["Rt_joint"] is None else np.asarray(st["Rt_joint"]).tolist(),
             "up": None if st["up"] is None else np.asarray(st["up"]).tolist(), "image_A": imA,
             "activity": st.get("activity"), "elbow_native_deg": st.get("elbow_native_deg")}
        # tokens actually visible: 512 px -> 32x32 patches of 16 px -> 16x16 merged visual tokens of 32 px
        R["token_cells"] = [[int(min(15, max(0, u // 62.5))), int(min(15, max(0, v // 62.5)))] if ok else None
                            for (u, v), ok in zip(uv1000, in_crop)]
        if t["pop"] == "PROBE":
            add(t, "PROBE", "FEAT", [imA], C.prompt_sk2d(), None)
            refs[t["tid"]] = R
            continue
        # ---------------- historical predictions at the target frame
        preds = {}
        if t["dataset"] == "3dpw":
            p = t["bank_position"]
            if bool(input_valid[p][[1, 4, 11, 14]].all()) and p in s0_row:
                js = np.asarray(s0[s0_row[p]], float)
                preds["S0"] = (js - js[0]).tolist()
            i = hmr_at.get(("3dpw_test", p))
            if i is not None and hmr["valid"][i]:
                preds["HMR"] = core.smpl24_to_canonical17(hmr["joints24"][i]).tolist()
                preds["HMR_Rp"] = core.pelvis_from_root(hmr["global_orient"][i]).tolist()
        if t["pop"] == "DEV":
            clip = w146b[t["clip_id"]]
            if t["clip_id"] not in wham_cache:
                states, kp = ev.wham_tracks(args.run_dir, clip, smpl)
                wham_cache[t["clip_id"]] = (states, ev.associate(sq.ref, clip, kp) if kp else {})
            states, assoc = wham_cache[t["clip_id"]]
            tr = assoc.get(t["actor"], {}).get(f)
            if tr is not None and f in states[tr]:
                w = states[tr][f]
                preds["WHAM"] = np.asarray(w["j17"]).tolist()
                preds["WHAM_Rp"] = np.asarray(w["R_p"]).tolist()
                preds["WHAM_Rt"] = None if w["R_t"] is None else np.asarray(w["R_t"]).tolist()
        R["predictions"] = preds
        plan = plan_of[t["tid"]]
        R["plan"] = plan
        qs = plan["queries"]

        def rel_labels(rel_map, qs=qs):
            out = []
            for q in qs:
                a, b = q["a"], q["b"]
                r = rel_map[f"{min(a, b)}-{max(a, b)}"]
                if r == "UNAVAILABLE":
                    out.append("UNAVAILABLE")
                else:
                    out.append(r if a < b else C.invert(r))
            return out

        # ---------------- A: RGB single frame (source only)
        add(t, "A", "SK2D", [imA], C.prompt_sk2d(), {"uv1000": R["uv1000"], "valid": R["valid"]})
        add(t, "A", "SK3D", [imA], C.prompt_sk3d(), {"j_rel": jrel.tolist()})
        add(t, "A", "REL", [imA], C.prompt_rel(qs), {"rel": rel_labels(rel), "queries": qs})
        add(t, "A", "ORI", [imA], C.prompt_ori(), {"ori": ori})
        if t["pop"] in ("NEW", "HDHP"):
            # ---------------- Phase 7: horizontal reflection (coordinate change + anatomical relabelling)
            imM = save(cv2.flip(cropA, 1))
            mrel = C.mirror_rel_map(rel)
            add(t, "A_mirror", "REL", [imM], C.prompt_rel(qs), {"rel": rel_labels(mrel), "queries": qs})
            add(t, "A_mirror", "ORI", [imM], C.prompt_ori(), {"ori": C.mirror_orientation(ori)})
            # ---------------- C: RGB + oracle identified 2D
            ctx = C.numeric2d_block(uv1000, available)
            add(t, "C", "SK3D", [imA], C.prompt_sk3d(ctx), {"j_rel": jrel.tolist()}, oracle="2D")
            add(t, "C", "REL", [imA], C.prompt_rel(qs, ctx), {"rel": rel_labels(rel), "queries": qs}, oracle="2D")
            add(t, "C", "ORI", [imA], C.prompt_ori(ctx), {"ori": ori}, oracle="2D")
            # ---------------- D: explicit oracle 3D (gravity-levelled camera view axes; native rotations where present)
            L = w7.level_rotation(st["up"]) if st["up"] is not None else np.eye(3)
            jlev = (jrel @ L.T)
            view = C.canon_to_view(jlev) * 1000.0
            rots = None
            if t["dataset"] == "3dpw":
                rots = {}
                for nm, Rm in (("hips", st["Rp"]), ("chest", st["Rt"])):
                    Rl = L @ np.asarray(Rm)
                    rots[nm] = {"forward": C.canon_to_view(Rl[:, 1]).tolist(), "up": C.canon_to_view(Rl[:, 2]).tolist()}
            dblock = C.numeric3d_block(view, available, rots)
            vrel = {}
            for a, b in C.PAIRS:
                vrel[f"{a}-{b}"] = "UNAVAILABLE" if not (available[a] and available[b]) else C.view_relation(view / 1000.0, available, a, b)
            add(t, "D", "REL", [], d_text(C.prompt_rel(qs, dblock)), {"rel": rel_labels(vrel), "queries": qs}, oracle="3D")
            add(t, "D", "ORI", [], d_text(C.prompt_ori(dblock)), {"ori": ori}, oracle="3D")
            R["view_mm"] = view.tolist()
            R["d_rotations"] = rots
            # ---------------- E: RGB + oracle 3D correspondence (correct / L-R relabelled / front-back mirrored / other pose)
            variants = {"correct": view}
            variants["left_right_swapped"] = view[C.SWAP]
            fb = jlev.copy()
            fb[:, 1] *= -1.0
            variants["front_back_reversed"] = C.canon_to_view(fb) * 1000.0
            R["e_variants"] = list(variants)
            for name, v in variants.items():
                add(t, "E", "MATCH", [imA], C.prompt_match(C.numeric3d_block(v, available)),
                    {"match": "yes" if name == "correct" else "no",
                     "problem": "none" if name == "correct" else name}, oracle="3D", variant=name)
        if t["pop"] == "NEW":
            # ---------------- B / G: RGB sequence (fixed union crop of the runtime boxes), reversed, suppressed
            fr = frames_of(t)
            boxes = []
            for g in fr:
                bx, _ = runtime_box(t, g)
                boxes.append(bx)
            okb = [b for b in boxes if b is not None]
            if len(okb) >= 3:
                ub = [min(b[0] for b in okb), min(b[1] for b in okb), max(b[2] for b in okb), max(b[3] for b in okb)]
                sqB = square(ub)
                ims = [save(crop(cv2.imread(str(image_path(t, g))), sqB)) for g in fr]
                ctx = "The images are 5 frames of one video in time order (frame 1 first), 0.2 s apart. Answer about frame 3 (the middle frame). "
                add(t, "B", "REL", ims, C.prompt_rel(qs, ctx), {"rel": rel_labels(rel), "queries": qs})
                add(t, "B", "ORI", ims, C.prompt_ori(ctx), {"ori": ori})
                seq_c = np.stack([sq.state(t["actor"], g)["j"] for g in fr])
                native = list(range(fr[0], fr[-1] + 1))
                yw, yc = sq.yaws(t["actor"], native)
                pick = [native.index(g) for g in fr]
                tl = C.temporal_labels(seq_c, yw[pick], yc[pick])
                seq_n = np.stack([sq.state(t["actor"], g)["j"] for g in native])
                tl_native = C.temporal_labels(seq_n, yw, yc)
                add(t, "B", "TEMP", ims, C.prompt_temp(5, 0.2), {"temp": tl})
                add(t, "G_reversed", "TEMP", ims[::-1], C.prompt_temp(5, 0.2), {"temp": C.reverse_temporal(tl)})
                add(t, "G_static", "TEMP", [ims[2]] * 5, C.prompt_temp(5, 0.2), {"temp": C.static_temporal()})
                R["b_crop"], R["b_boxes_detected"] = sqB, len(okb)
                R["temporal"], R["temporal_native"] = tl, tl_native
            else:
                acct["NEW:b_insufficient_runtime_boxes"] += 1
        if t["pop"] == "DEV" and "WHAM" in preds:
            # ---------------- F: RGB + predicted (runtime WHAM) 3D, WHAM's own camera axes (no reference levelling)
            wv = C.canon_to_view(np.asarray(preds["WHAM"])) * 1000.0
            fblock = C.numeric3d_block(wv, available).replace(" The camera is level (y is vertical).", "")
            add(t, "F", "REL", [imA], C.prompt_rel(qs, fblock), {"rel": rel_labels(rel), "queries": qs}, runtime_geometry="WHAM")
            add(t, "F", "ORI", [imA], C.prompt_ori(fblock), {"ori": ori}, runtime_geometry="WHAM")
            # local controlled alternatives of the WHAM hypothesis (one limb reflected in depth about its middle joint,
            # or the upper body twisted 40 deg about the trunk axis); unchanged WHAM is the third item
            alts = {}
            for region, (mid, end) in (("left_arm", (12, 13)), ("right_arm", (15, 16)), ("left_leg", (2, 3)), ("right_leg", (5, 6))):
                if abs(wv[end, 2] - wv[mid, 2]) >= 80.0:
                    v2 = wv.copy()
                    v2[end, 2] = 2 * wv[mid, 2] - wv[end, 2]
                    alts[region] = v2
            limb = [k for k in alts]
            chosen = {}
            if limb:
                k = limb[int(rng.integers(len(limb)))]
                chosen[k] = alts[k]
            wc_ = np.asarray(preds["WHAM"])
            axis = C.unit(wc_[8] - wc_[0])
            Rz = w7.rot_about(axis, 40.0)
            tw = wc_.copy()
            for k in (8, 9, 10, 11, 12, 13, 14, 15, 16):
                tw[k] = wc_[8] + Rz @ (wc_[k] - wc_[8])
            chosen["torso"] = C.canon_to_view(tw) * 1000.0
            chosen["unchanged"] = wv
            R["f_alternatives"] = {k: v.tolist() for k, v in chosen.items()}
            for name, v in chosen.items():
                blk = C.numeric3d_block(v, available).replace(" The camera is level (y is vertical).", "")
                add(t, "F_alt", "REGION", [imA], C.prompt_region(blk), {"region": name}, runtime_geometry="WHAM", variant=name)
        refs[t["tid"]] = R
        target_rows.append({**t, "status": "OK"})
    # ---------------- E other-pose variant (needs all targets of an actor): farthest same-actor target pose
    by_actor = defaultdict(list)
    for tid, R in refs.items():
        if R["pop"] in ("NEW", "HDHP"):
            by_actor[(R["sequence"], R["actor"])].append(tid)
    for key, tids in by_actor.items():
        for tid in tids:
            R = refs[tid]
            best, bd = None, 0.0
            for o in tids:
                if o == tid:
                    continue
                a, b = np.asarray(refs[o]["view_mm"]), np.asarray(R["view_mm"])
                m = np.asarray(R["available"])
                d = float(np.linalg.norm(a[m] - b[m], axis=1).mean())
                if d > bd:
                    best, bd = o, d
            if best is not None and bd >= 150.0:
                t = next(x for x in pop["targets"] if x["tid"] == tid)
                add(t, "E", "MATCH", [R["image_A"]], C.prompt_match(C.numeric3d_block(np.asarray(refs[best]["view_mm"]), np.asarray(R["available"]))),
                    {"match": "no", "problem": "different_pose"}, oracle="3D", variant="different_pose", donor=best, donor_mpjpe_mm=bd)
            else:
                acct["E:no_different_pose_donor"] += 1
    manifest = {"schema": "w148_manifest_v1", "population_sha256": sha(args.out / "population.json"),
                "crop": {"px": CROP_PX, "margin": CROP_MARGIN, "visual_tokens": "16x16 (patch 16, merge 2)"},
                "detector": {"weights": str(args.yolo), "sha256": sha(args.yolo), "conf": YOLO_CONF, "assoc_iou": ASSOC_IOU,
                             "frames": len(need), "seconds": det_seconds, "device": det_device},
                "accounting": dict(acct), "targets": target_rows, "items": items,
                "item_counts": dict(Counter(f"{i['pop']}:{i['condition']}:{i['readout']}" for i in items)),
                "seconds": time.time() - t_start}
    (args.out / "manifest.json").write_text(json.dumps(manifest))
    (args.out / "labels.json").write_text(json.dumps(labels))
    (args.out / "references.json").write_text(json.dumps(refs))
    print(json.dumps({"items": len(items), "targets_ok": sum(r["status"] == "OK" for r in target_rows),
                      "accounting": dict(acct), "det_seconds": round(det_seconds, 1), "counts": manifest["item_counts"]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("select", "materialize"))
    for name in ("raw3dpw", "hdhp", "population", "hist", "run_dir", "smpl", "yolo", "out"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    stage_select(args) if args.stage == "select" else stage_materialize(args)


if __name__ == "__main__":
    main()
