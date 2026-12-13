"""W147 Phase 2: split-isolated paired motion capability dataset (runs on vislab70, read-only on every historical input).

Splits are fixed BEFORE any derived sample is generated:
  TRAIN      = official 3DPW train sequences (adaptation only; synthetic C/D pairs + source relations)
  VAL_ADAPT  = seeded half of the official 3DPW validation sequences (adaptation only; adds actual S0 vs HMR 2.0b pairs)
  VAL_CHECK  = the other half (checkpoint / validation gate only)
  TEST       = the preserved W146B 3DPW TEST population clips (held-out evaluation only; never used for adaptation)
Every derived sample (perturbation, alternative motion, swap, order) is generated inside its own split from segments of
that split.  Images get opaque random names; prediction-source names never enter an image, a file name or a prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w146b_core as core  # noqa: E402
import w147_core as wc  # noqa: E402
from motion.torso_frame import geodesic_degrees, torso_frames  # noqa: E402

SEED = 147
SPAN = wc.PANEL_STEP * (wc.PANELS - 1)
STARTS = {"TRAIN": 90, "VAL": 60, "TEST": 60}          # native-frame step between segment starts
TRAIN_CAP = 30                                          # max segments per TRAIN sequence-actor
REAL_PELVIS_MARGIN, REAL_MPJPE_MARGIN, VISIBLE_UNDET_M = 5.0, 15.0, 0.06
DONOR_MIN_M = 0.12
TURN_E = 45.0
C_KINDS = ("depth_flip", "yaw60", "lr_swap", "reverse", "tiny_yaw")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Namer:
    def __init__(self, rng):
        self.rng, self.used = rng, set()

    def __call__(self, ext):
        while True:
            n = "".join(self.rng.choice(list("0123456789abcdef"), 16)) + ext
            if n not in self.used:
                self.used.add(n)
                return n


def visible_metrics(cand, ref):
    """Per-sample error of a candidate AS THE VLM SEES IT (visible template skeleton, levelled frame)."""
    pel, mp, art = [], [], []
    for c, r in zip(cand, ref):
        vc, vr = wc.visible_skeleton(c)[0], wc.visible_skeleton(r)[0]
        Rc, Rr = torso_frames(vc)[1], torso_frames(vr)[1]
        pel.append(geodesic_degrees(Rc, Rr))
        idx = list(wc.VISIBLE)
        mp.append(1000 * float(np.linalg.norm(vc[idx] - vr[idx], axis=1).mean()))
        art.append(1000 * float(np.linalg.norm((vc[idx] @ Rc) - (vr[idx] @ Rr), axis=1).mean()))  # pelvis-local
    return {"pelvis_deg": float(np.mean(pel)), "mpjpe_mm": float(np.mean(mp)), "articulation_mm": float(np.mean(art))}


def real_pair_label(ma, mb, dist):
    """Correct candidate of an actual-hypothesis pair: 'a', 'b' or UNDETERMINED (reference cannot separate them)."""
    if dist < VISIBLE_UNDET_M:
        return wc.UNDET
    dp, dm = mb["pelvis_deg"] - ma["pelvis_deg"], mb["mpjpe_mm"] - ma["mpjpe_mm"]
    if dp >= REAL_PELVIS_MARGIN and dm >= REAL_MPJPE_MARGIN:
        return "a"
    if dp <= -REAL_PELVIS_MARGIN and dm <= -REAL_MPJPE_MARGIN:
        return "b"
    return wc.UNDET


def part_label(va, vb, margin):
    return "a" if vb - va >= margin else ("b" if va - vb >= margin else wc.UNDET)


def crop_boxes(A, frames):
    boxes = []
    for f in frames:
        b = None
        for df in (0, -1, 1, -2, 2, -3, 3):
            g = f + df
            if 0 <= g < len(A["p2d"]):
                b = wc.crop_box(A["p2d"][g])
                if b is not None:
                    break
        if b is None:
            return None
        boxes.append(b)
    return boxes


def smoothness(seq_rows):
    """Geometry-only plausibility score (lower = smoother): mean 2nd difference of visible joints at the row stride."""
    v = np.stack([wc.visible_skeleton(j)[0][list(wc.VISIBLE)] for j in seq_rows])
    if len(v) < 3:
        return None
    return float(np.linalg.norm(v[2:] - 2 * v[1:-1] + v[:-2], axis=-1).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("raw", "population", "w146b_declaration", "hist", "run_dir", "smpl", "out"):
        ap.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = ap.parse_args()
    import cv2
    import w146b_evaluate as ev

    rng = np.random.default_rng(SEED)
    namer = Namer(np.random.default_rng(SEED + 1))
    out = args.out
    (out / "images").mkdir(parents=True, exist_ok=True)
    decl = json.loads(args.w146b_declaration.read_text())
    identity = {"w146b_population_sha256": sha(args.population)}
    if identity["w146b_population_sha256"] != decl["population"]["sha256"]:
        raise SystemExit("STOP: W146B population differs from its declaration")
    hist = args.hist
    for key, name in (("hmr", "hmr_pred_full.npz"), ("s0_test", "prediction_test.npy"), ("bank_json", "bank_3dpw_paired_v2.json"),
                      ("bank_npz", "bank_3dpw_paired_v2.npz")):
        identity[key] = sha(hist / name)
        if identity[key] != ev.PINS[key]:
            raise SystemExit(f"STOP: historical input identity {name}")
    identity["s0_validation"] = sha(hist / "prediction_validation.npy")
    population = json.loads(args.population.read_text())
    bank = json.loads((hist / "bank_3dpw_paired_v2.json").read_text())["samples"]
    input_valid = np.load(hist / "bank_3dpw_paired_v2.npz")["input_valid"]
    s0 = {"test": np.load(hist / "prediction_test.npy"), "validation": np.load(hist / "prediction_validation.npy")}
    s0_row = {sp: {p: k for k, p in enumerate([i for i, s in enumerate(bank) if s["split"] == sp])} for sp in s0}
    bank_at = {(s["split"], s["sequence_id"], s["frame_index"]): i for i, s in enumerate(bank)}
    hmr = np.load(hist / "hmr_pred_full.npz")
    hmr_at = {(str(pp), int(bp)): i for i, (pp, bp) in enumerate(zip(hmr["population"], hmr["index"][0]))}

    seqdir = args.raw / "sequenceFiles"
    val_seqs = sorted(p.stem for p in (seqdir / "validation").glob("*.pkl"))
    perm = list(np.random.default_rng(SEED + 2).permutation(len(val_seqs)))
    val_adapt = sorted(val_seqs[i] for i in perm[: len(val_seqs) // 2])
    val_check = sorted(val_seqs[i] for i in perm[len(val_seqs) // 2:])
    test_clips = population["clips"]
    split_of = {**{p.stem: "TRAIN" for p in (seqdir / "train").glob("*.pkl")}, **{s: "VAL_ADAPT" for s in val_adapt},
                **{s: "VAL_CHECK" for s in val_check}, **{c["sequence"]: "TEST" for c in test_clips}}
    assert len(set(split_of)) == len(split_of)

    def predictions(split, seq, actor, f):
        """Actual historical hypotheses at one native frame (camera canonical, root-relative)."""
        bsplit = {"VAL_ADAPT": "validation", "VAL_CHECK": "validation", "TEST": "test"}.get(split)
        if bsplit is None:
            return {}
        p = bank_at.get((bsplit, f"3dpw:{seq}:actor{actor}", f))
        if p is None:
            return None
        outp = {}
        js = np.asarray(s0[bsplit][s0_row[bsplit][p]], float)
        if bool(input_valid[p][[1, 4, 11, 14]].all()):
            outp["S0"] = js - js[0]
        i = hmr_at.get((f"3dpw_{bsplit}", p))
        if i is not None and hmr["valid"][i]:
            outp["HMR"] = core.smpl24_to_canonical17(hmr["joints24"][i])
        return outp

    smpl = ev.Smpl(args.smpl)
    segments, refs = [], {}

    def add_segment(split, seq, ref, actor, f0, clip=None, wham=None, assoc=None):
        A = ref.actors[actor]
        frames = [f0 + wc.PANEL_STEP * k for k in range(wc.PANELS)]
        if frames[-1] >= ref.frames(actor) or not all(A["valid"][f] for f in frames):
            return None
        boxes = crop_boxes(A, frames)
        if boxes is None:
            return None
        up = wc.unit(np.mean(A["up"][frames], axis=0))
        L = wc.level_rotation(up)
        refseq = np.stack([A["g17"][f] - A["g17"][f][0] for f in frames]) @ L.T
        labels = wc.field_labels(refseq, [np.array([0, 0, 1.0])] * wc.PANELS)
        if labels is None:
            return None
        seg = {"segment": f"g{len(segments):04d}", "split": split, "sequence": seq, "actor": actor, "frames": frames,
               "clip_id": clip["clip_id"] if clip else None, "boxes": boxes, "level": L.tolist(),
               "labels": {k: labels[k] for k in wc.FIELDS}, "label_values": labels["_values"],
               "type_E_genuine_turn": bool(abs(labels["_values"]["turn_deg"]) >= TURN_E),
               "ref": refseq, "cands": {}, "panel_metrics": {}, "window_metrics": {}}
        if split != "TRAIN":
            per = [predictions(split, seq, actor, f) for f in frames]
            names = ("S0", "HMR", "WHAM") if split == "TEST" else ("S0", "HMR")
            for m in names:
                seqm = []
                for f, pf in zip(frames, per):
                    if m == "WHAM":
                        t = assoc.get(actor, {}).get(f) if assoc else None
                        j = wham[t][f]["j17"] if t is not None and f in wham[t] else None
                    else:
                        j = pf.get(m) if pf else None
                    seqm.append(None if j is None else np.asarray(j, float) - np.asarray(j, float)[0])
                if all(x is not None for x in seqm):
                    seg["cands"][m] = np.stack(seqm) @ L.T
                    seg["panel_metrics"][m] = visible_metrics(seg["cands"][m], refseq)
            if split == "TEST":   # independent (non-normalised) W146B measures over every bank row of the window
                rows = sorted(f for f in range(f0, f0 + SPAN + 1) if (("test", f"3dpw:{seq}:actor{actor}", f) in bank_at) and A["valid"][f])
                for m in seg["cands"]:
                    vals, raw_rows = defaultdict(list), []
                    for f in rows:
                        if m == "WHAM":
                            t = assoc.get(actor, {}).get(f)
                            st = wham[t][f] if t is not None and f in wham[t] else None
                        else:
                            pf = predictions(split, seq, actor, f) or {}
                            j = pf.get(m)
                            st = None
                            if j is not None:
                                if m == "S0":
                                    Rt, Rp = torso_frames(j)
                                    st = {"R_p": Rp, "R_t": Rt, "j17": j} if Rt is not None and Rp is not None else None
                                else:
                                    i = hmr_at[("3dpw_test", bank_at[("test", f"3dpw:{seq}:actor{actor}", f)])]
                                    st = {"R_p": core.pelvis_from_root(hmr["global_orient"][i]), "R_t": torso_frames(j)[0], "j17": j}
                        if st is None:
                            continue
                        G = A["g17"][f]
                        rm = core.row_metrics(st["R_p"], st["R_t"], st["j17"], A["pelvis"][f], torso_frames(G)[0], G, ev.PELVIS_DEF[m])
                        for k in ("pelvis_geo", "thorax_geo", "relative_thorax_geo", "mpjpe_mm", "pa_mpjpe_mm"):
                            if rm.get(k) is not None:
                                vals[k].append(rm[k])
                        raw_rows.append((np.asarray(st["j17"], float) - np.asarray(st["j17"], float)[0]) @ L.T)
                    seg["window_metrics"][m] = {"rows": len(raw_rows), **{k: float(np.mean(v)) for k, v in vals.items()},
                                                "smoothness": smoothness(raw_rows)}
                seg["window_rows"] = rows
        segments.append(seg)
        return seg

    def ref_for(split_dir, seq):
        if seq not in refs:
            refs[seq] = core.Reference3DPW(seqdir / split_dir / f"{seq}.pkl")
        return refs[seq]

    for seq in sorted(s for s, sp in split_of.items() if sp == "TRAIN"):
        ref = ref_for("train", seq)
        for a in range(len(ref.actors)):
            n = 0
            for f0 in range(0, ref.frames(a) - SPAN, STARTS["TRAIN"]):
                if n < TRAIN_CAP and add_segment("TRAIN", seq, ref, a, f0):
                    n += 1
    for seq in val_adapt + val_check:
        ref = ref_for("validation", seq)
        sp = split_of[seq]
        for a in range(len(ref.actors)):
            rows = sorted(s["frame_index"] for s in bank if s["split"] == "validation" and s["sequence_id"] == f"3dpw:{seq}:actor{a}")
            last = -10 ** 9
            for f0 in rows:
                if f0 - last >= STARTS["VAL"] and add_segment(sp, seq, ref, a, f0):
                    last = f0
    wham_runs = {}
    for clip in test_clips:
        seq = clip["sequence"]
        ref = ref_for("test", seq)
        states, keypoints = ev.wham_tracks(args.run_dir, clip, smpl)
        assoc = ev.associate(ref, clip, keypoints) if keypoints else {}
        wham_runs[clip["clip_id"]] = bool(states)
        a0, a1 = clip["scored_interval"]
        for a in sorted({r["actor"] for r in clip["rows"]}):
            rowf = sorted(r["frame_index"] for r in clip["rows"] if r["actor"] == a and r["reference_valid"])
            last = -10 ** 9
            for f0 in rowf:
                if f0 + SPAN <= a1 and f0 - last >= STARTS["TEST"] and add_segment("TEST", seq, ref, a, f0, clip, states, assoc):
                    last = f0

    # ------------------------------------------------------------ images (opaque names) -----------------------------
    img_root = args.raw / "imageFiles"
    for seg in segments:
        imgs = [cv2.imread(str(img_root / seg["sequence"] / f"image_{f:05d}.jpg")) for f in seg["frames"]]
        if any(i is None for i in imgs):
            raise SystemExit(f"STOP: missing source frame for {seg['sequence']}")
        strip = wc.render_source(imgs, seg["boxes"])
        seg["source_image"] = namer(".jpg")
        cv2.imwrite(str(out / "images" / seg["source_image"]), strip, [cv2.IMWRITE_JPEG_QUALITY, 92])
        seg["source_image_reversed"] = namer(".jpg")
        rev = wc.render_source(imgs[::-1], seg["boxes"][::-1])
        cv2.imwrite(str(out / "images" / seg["source_image_reversed"]), rev, [cv2.IMWRITE_JPEG_QUALITY, 92])

    def render(seq3):
        name = namer(".png")
        cv2.imwrite(str(out / "images" / name), wc.render_candidate(seq3))
        return name

    # ------------------------------------------------------------ items ------------------------------------------------
    items = []
    ups = [np.array([0, 0, 1.0])] * wc.PANELS

    def add_item(seg, task, cond, images, target, prompt, **meta):
        items.append({"item": f"i{len(items):05d}", "split": seg["split"], "segment": seg["segment"], "sequence": seg["sequence"],
                      "task": task, "condition": cond, "images": images, "prompt": prompt, "target": target, **meta})

    def add_pair(seg, kind, cand_a, cand_b, correct, source_image=None, cond="C_source_candidates", family=None, swap_of=None, **meta):
        """Both candidate orders.  correct in {'a','b',UNDET}; the first order is seeded-random, the second its reversal."""
        ra, rb = render(cand_a), render(cand_b)
        a_first = bool(rng.integers(2))
        for order in ("primary", "reversed"):
            first = a_first if order == "primary" else not a_first
            X, Y = (ra, rb) if first else (rb, ra)
            tgt = wc.UNDET if correct == wc.UNDET else ("X" if (correct == "a") == first else "Y")
            imgs = ([source_image] if source_image else []) + [X, Y]
            add_item(seg, "pair", cond, imgs, tgt, "pair_source" if source_image else "pair_candidate_only", kind=kind,
                     order=order, x_is="a" if first else "b", family=family, swap_of=swap_of, **meta)

    by_split = defaultdict(list)
    for s in segments:
        by_split[s["split"]].append(s)
    for split, segs in by_split.items():
        kinds = [C_KINDS[i % len(C_KINDS)] for i in rng.permutation(len(segs))]
        vis = np.stack([np.stack([wc.visible_skeleton(j)[0][list(wc.VISIBLE)] for j in s["ref"]]) for s in segs])
        for k, seg in enumerate(segs):
            fam = f"{seg['segment']}"
            heldout = split in ("TEST", "VAL_CHECK")
            # A: source-only relations
            add_item(seg, "fields", "A_source", [seg["source_image"]], seg["labels"], "fields_source")
            if heldout:   # F: known-geometry controls on the reference itself (render vs compact numeric)
                add_item(seg, "fields", "F_render", [render(seg["ref"])], seg["labels"], "fields_render")
                add_item(seg, "fields", "F_numeric", [], seg["labels"], "fields_numeric", numeric=wc.numeric_candidate(seg["ref"]))
            # C: controlled perturbation of the authenticated reference (E: genuine turns get turn_freeze)
            kind = "turn_freeze" if seg["type_E_genuine_turn"] else kinds[k]
            pert = wc.perturb(seg["ref"], ups, kind, sign=float(rng.choice([-1, 1])))
            d = wc.motion_distance(seg["ref"], pert)
            correct = wc.UNDET if (kind == "tiny_yaw" or d < VISIBLE_UNDET_M) else "a"
            add_pair(seg, kind, seg["ref"], pert, correct, seg["source_image"], family=fam, visible_distance=d)
            if heldout:
                add_pair(seg, kind, seg["ref"], pert, correct, None, cond="B_candidate_only", family=fam, visible_distance=d)
            if kind == "reverse" and correct != wc.UNDET:   # D: counterfactual source = the time-reversed video
                add_pair(seg, kind, seg["ref"], pert, "b", seg["source_image_reversed"], cond="D_source_swap", family=fam,
                         swap_of="reverse", visible_distance=d)
            # D: plausible alternative motion = the most similar other-sequence segment of the same split
            dist = np.linalg.norm(vis - vis[k][None], axis=-1).mean(axis=(1, 2))
            other = [i for i in np.argsort(dist) if segs[i]["sequence"] != seg["sequence"] and dist[i] >= DONOR_MIN_M]
            if other:
                donor = segs[other[0]]
                add_pair(seg, "alt_motion", seg["ref"], donor["ref"], "a", seg["source_image"], family=fam,
                         donor=donor["segment"], visible_distance=float(dist[other[0]]))
                if heldout:
                    add_pair(seg, "alt_motion", seg["ref"], donor["ref"], "a", None, cond="B_candidate_only", family=fam,
                             donor=donor["segment"], visible_distance=float(dist[other[0]]))
                    add_pair(seg, "alt_motion", seg["ref"], donor["ref"], "b", donor["source_image"], cond="D_source_swap",
                             family=fam, swap_of="donor_source", donor=donor["segment"], visible_distance=float(dist[other[0]]))
            # B: actual reconstruction hypotheses
            names = sorted(seg["cands"])
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    ma, mb = seg["panel_metrics"][a], seg["panel_metrics"][b]
                    dd = wc.motion_distance(seg["cands"][a], seg["cands"][b])
                    lab = real_pair_label(ma, mb, dd)
                    meta = {"pair_sources": [a, b], "visible_distance": dd,
                            "part_labels": {"pelvis": part_label(ma["pelvis_deg"], mb["pelvis_deg"], REAL_PELVIS_MARGIN),
                                            "articulation": part_label(ma["articulation_mm"], mb["articulation_mm"], REAL_MPJPE_MARGIN)}}
                    add_pair(seg, "real", seg["cands"][a], seg["cands"][b], lab, seg["source_image"], family=fam, **meta)
                    if split == "TEST":
                        add_pair(seg, "real", seg["cands"][a], seg["cands"][b], lab, None, cond="B_candidate_only", family=fam, **meta)

    # ------------------------------------------------------------ manifest ---------------------------------------------
    arrays = {}
    for s in segments:
        arrays[f"{s['segment']}/ref"] = s.pop("ref")
        for m, v in s.pop("cands").items():
            arrays[f"{s['segment']}/{m}"] = v
    np.savez_compressed(out / "geometry.npz", **arrays)
    manifest = {"schema": "animcv_w147_dataset_v1", "seed": SEED, "identity": identity,
                "splits": {"TRAIN": sorted(s for s, v in split_of.items() if v == "TRAIN"), "VAL_ADAPT": val_adapt,
                           "VAL_CHECK": val_check, "TEST_clips": [c["clip_id"] for c in test_clips]},
                "wham_clip_outputs": wham_runs,
                "rules": {"label_rules": wc.LABEL_RULES, "panel_step": wc.PANEL_STEP, "panels": wc.PANELS,
                          "real_pair": f"a better iff visible pelvis-frame error lower by >= {REAL_PELVIS_MARGIN} deg AND visible MPJPE lower by >= {REAL_MPJPE_MARGIN} mm; UNDETERMINED otherwise or if visible distance < {VISIBLE_UNDET_M} m",
                          "perturbation_undetermined": f"tiny_yaw always; any pair with visible distance < {VISIBLE_UNDET_M} m",
                          "donor": f"most similar other-sequence segment of the same split with visible distance >= {DONOR_MIN_M} m",
                          "type_E": f"reference turn >= {TURN_E} deg within the 2.5 s window -> turn_freeze perturbation"},
                "segments": segments, "items": items}
    (out / "manifest.json").write_text(json.dumps(manifest, default=float) + "\n")
    counts = defaultdict(int)
    for it in items:
        counts[(it["split"], it["task"], it["condition"], it.get("kind"))] += 1
    print(json.dumps({"segments": {sp: len(v) for sp, v in by_split.items()}, "items": len(items),
                      "wham": wham_runs}, indent=1))
    for k in sorted(counts, key=str):
        print(k, counts[k])


if __name__ == "__main__":
    main()
