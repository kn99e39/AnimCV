"""W147 Phase 3 (no VLM): information preservation and shortcut availability of the candidate representation.

1. Label preservation: labels recomputed from the model-visible template skeleton vs labels from the reference itself.
2. Pair separability: visible distance per pair kind (what the representation can show at all).
3. Shortcut availability, candidate-only geometry (ridge probe, leave-one-sequence-out):
   - prediction-source fingerprints (S0 vs HMR vs WHAM) in the visible skeleton;
   - reference vs controlled perturbation from ONE candidate alone (no source) -> plausibility-detectable perturbations.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import w147_analyze as an
import w147_core as wc

UP = [np.array([0.0, 0.0, 1.0])] * wc.PANELS


def vis_feat(seq):
    return np.concatenate([wc.visible_skeleton(j)[0][list(wc.VISIBLE)].ravel() for j in seq])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    m = json.loads((args.dataset / "manifest.json").read_text())
    z = np.load(args.dataset / "geometry.npz")
    segs = m["segments"]
    out = {}

    # 1. label preservation through template normalisation (all visible label joints are shown)
    agree = defaultdict(list)
    for s in segs:
        ref = z[f"{s['segment']}/ref"]
        vis = np.stack([wc.normalize_skeleton(j) for j in ref])
        L = wc.field_labels(vis, UP)
        for f in wc.FIELDS:
            agree[f].append(L[f] == s["labels"][f])
    out["label_preservation_after_template_normalisation"] = {f: float(np.mean(v)) for f, v in agree.items()}
    out["label_joints_hidden_by_representation"] = []   # torso_frames uses pelvis/hips/thorax/shoulders; labels use wrists: all VISIBLE

    # 2. pair separability per kind (determined pairs must be visibly different)
    dist = defaultdict(list)
    for it in m["items"]:
        if it["task"] == "pair" and it["order"] == "primary" and it["condition"] == "C_source_candidates":
            dist[(it["kind"], it["target"] == wc.UNDET)].append(it["visible_distance"])
    out["visible_distance_m"] = {f"{k[0]}{'_undetermined' if k[1] else ''}": {"n": len(v), "min": float(np.min(v)), "median": float(np.median(v))}
                                 for k, v in sorted(dist.items())}

    # 3a. prediction-source fingerprints on TEST (+ VAL) actual candidates
    rows = [(s, mname) for s in segs if s["split"] != "TRAIN" for mname in ("S0", "HMR", "WHAM") if f"{s['segment']}/{mname}" in z.files]
    fp = {}
    for a, b in (("S0", "HMR"), ("HMR", "WHAM"), ("S0", "WHAM")):
        sub = [(s, mm) for s, mm in rows if mm in (a, b)]
        X = np.stack([vis_feat(z[f"{s['segment']}/{mm}"]) for s, mm in sub])
        y = [1 if mm == a else -1 for _, mm in sub]
        fp[f"{a}_vs_{b}"] = an.ridge_probe(X, y, [s["sequence"] for s, _ in sub], lam=10.0)
    # same probe with the reference as one class: does a prediction look different from the reference at all?
    for mm in ("S0", "HMR", "WHAM"):
        sub = [s for s in segs if s["split"] == "TEST" and f"{s['segment']}/{mm}" in z.files]
        X = np.stack([vis_feat(z[f"{s['segment']}/{mm}"]) for s in sub] + [vis_feat(z[f"{s['segment']}/ref"]) for s in sub])
        y = [1] * len(sub) + [-1] * len(sub)
        fp[f"{mm}_vs_reference"] = an.ridge_probe(X, y, [s["sequence"] for s in sub] * 2, lam=10.0)
    out["source_fingerprint_probe_visible_geometry"] = fp

    # 3b. single-candidate detectability of each controlled perturbation (candidate-only shortcut availability)
    rng = np.random.default_rng(147)
    det = {}
    for kind in ("depth_flip", "yaw60", "lr_swap", "reverse", "turn_freeze"):
        X, y, g = [], [], []
        for s in segs:
            ref = z[f"{s['segment']}/ref"]
            if kind == "turn_freeze" and not s["type_E_genuine_turn"]:
                continue
            pert = wc.perturb(ref, UP, kind, sign=float(rng.choice([-1, 1])))
            X += [vis_feat(ref), vis_feat(pert)]
            y += [1, -1]
            g += [s["sequence"]] * 2
        det[kind] = an.ridge_probe(np.stack(X), y, g, lam=10.0)
    out["single_candidate_perturbation_detectability"] = det
    out["notes"] = {"probe": "ridge, z-scored, leave-one-sequence-out; chance = majority",
                    "render_information": "orthographic camera view (x,z) + top view (x,depth, 1.8x); depth is visible only in the top view; "
                                          "root translation, bone lengths, spine/neck/head articulation and native-rate timing (only 6 panels at 0.5 s) are removed",
                    "numeric_information": "integer centimetres of the 14 visible template joints per panel (rounding <= 5 mm); same information as the render minus the head/chest-facing tick"}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "representation.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
