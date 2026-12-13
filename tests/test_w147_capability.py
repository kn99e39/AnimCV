"""W147 focused tests: coordinate semantics, labels, perturbations, representation, parsing, accounting, isolation.

Dataset-level tests run when W147_DATASET points at the built dataset directory (manifest.json + geometry.npz + images).
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import w147_analyze as an  # noqa: E402
import w147_core as wc  # noqa: E402

UP = [np.array([0.0, 0.0, 1.0])] * wc.PANELS


def skeleton():
    """Standing person facing the camera (-Y): the subject's LEFT side is at +X (image right)."""
    J = np.zeros((17, 3))
    J[wc.L_HIP], J[wc.R_HIP] = [0.1, 0, -0.05], [-0.1, 0, -0.05]
    J[wc.L_KNEE], J[wc.R_KNEE] = [0.1, -0.05, -0.45], [-0.1, -0.05, -0.45]
    J[wc.L_ANKLE], J[wc.R_ANKLE] = [0.1, 0, -0.85], [-0.1, 0, -0.85]
    J[wc.SPINE], J[wc.THORAX], J[wc.NECK], J[wc.HEAD] = [0, 0, 0.12], [0, 0, 0.38], [0, 0, 0.5], [0, -0.03, 0.6]
    J[wc.L_SHO], J[wc.R_SHO] = [0.17, 0, 0.36], [-0.17, 0, 0.36]
    J[wc.L_ELB], J[wc.R_ELB] = [0.22, -0.05, 0.1], [-0.22, 0, 0.1]
    J[wc.L_WRI], J[wc.R_WRI] = [0.25, -0.3, 0.05], [-0.25, 0.0, -0.15]
    return J


def turning(deg_per_panel):
    J = skeleton()
    return np.stack([J @ wc.rot_about([0, 0, 1], deg_per_panel * t).T for t in range(wc.PANELS)])


# ------------------------------------------------------------ coordinate semantics / labels ---------------------------
def test_static_frontal_labels():
    L = wc.field_labels(np.stack([skeleton()] * wc.PANELS), UP)
    assert L["left_hand_side"] == "IMAGE_RIGHT"         # facing the camera: own left appears at image right
    assert L["closer_hand"] == "LEFT"                   # left wrist 0.3 m nearer the camera
    assert L["facing"] == "TOWARD_CAMERA" and L["trunk"] == "UPRIGHT"
    assert L["turn"] == "NO_TURN" and L["twist"] == "NEITHER"


def test_turn_direction_matches_anatomy():
    # facing -Y the subject's left is +X; a counter-clockwise turn seen from above (+Z) takes the forward axis
    # (0,-1) to (+sin, -cos), i.e. toward +X = the subject's own LEFT.
    assert wc.field_labels(turning(+18), UP)["turn"] == "TURN_LEFT"
    assert wc.field_labels(turning(-18), UP)["turn"] == "TURN_RIGHT"
    assert wc.field_labels(turning(-18), UP)["twist"] == "WHOLE_BODY"


def test_facing_away_and_side():
    J = skeleton() @ wc.rot_about([0, 0, 1], 180).T
    L = wc.field_labels(np.stack([J] * wc.PANELS), UP)
    assert L["facing"] == "AWAY_FROM_CAMERA" and L["left_hand_side"] == "IMAGE_LEFT"
    J = skeleton() @ wc.rot_about([0, 0, 1], 90).T          # forward -Y -> +X: hips face image right
    assert wc.field_labels(np.stack([J] * wc.PANELS), UP)["facing"] == "IMAGE_RIGHT"


def test_torso_only_twist_and_bent_trunk():
    J = skeleton()
    seq = []
    for t in range(wc.PANELS):
        K = J.copy()
        R = wc.rot_about([0, 0, 1], 8 * t)
        for k in (wc.THORAX, wc.NECK, wc.HEAD, wc.L_SHO, wc.L_ELB, wc.L_WRI, wc.R_SHO, wc.R_ELB, wc.R_WRI):
            K[k] = J[k] @ R.T
        seq.append(K)
    assert wc.field_labels(np.stack(seq), UP)["twist"] == "TORSO_ONLY"
    B = skeleton()
    R = wc.rot_about([1, 0, 0], 50)
    for k in (wc.SPINE, wc.THORAX, wc.NECK, wc.HEAD, wc.L_SHO, wc.L_ELB, wc.L_WRI, wc.R_SHO, wc.R_ELB, wc.R_WRI):
        B[k] = B[k] @ R.T
    assert wc.field_labels(np.stack([B] * wc.PANELS), UP)["trunk"] == "BENT"


def test_level_rotation_maps_up_to_z():
    up = wc.unit(np.array([0.1, -0.3, 0.95]))
    assert np.allclose(wc.level_rotation(up) @ up, [0, 0, 1], atol=1e-9)
    assert np.allclose(wc.level_rotation([0, 0, 1]), np.eye(3))


# ------------------------------------------------------------ perturbations -------------------------------------------
def test_perturbation_semantics():
    seq = turning(-18)
    df = wc.perturb(seq, UP, "depth_flip")
    assert np.allclose(df[..., [0, 2]], seq[..., [0, 2]])         # projection-preserving (orthographic)
    assert wc.field_labels(df, UP)["turn"] == "TURN_LEFT"          # mirrored turn
    sw = wc.perturb(seq, UP, "lr_swap")
    assert np.allclose(sw[:, wc.L_WRI], seq[:, wc.R_WRI])
    assert wc.field_labels(sw, UP)["left_hand_side"] != wc.field_labels(seq, UP)["left_hand_side"]
    assert np.allclose(wc.perturb(seq, UP, "reverse"), seq[::-1])
    fr = wc.perturb(seq, UP, "turn_freeze")
    assert wc.field_labels(fr, UP)["turn"] == "NO_TURN"
    assert wc.motion_distance(seq, wc.perturb(seq, UP, "tiny_yaw")) < 0.06 < wc.motion_distance(seq, wc.perturb(seq, UP, "yaw60"))


# ------------------------------------------------------------ representation -----------------------------------------
def test_normalisation_keeps_directions_and_imposes_template():
    J = skeleton() * 1.37 + np.array([2.0, 5.0, 0.3])
    n = wc.normalize_skeleton(J)
    for c, p in wc.PARENT.items():
        assert abs(np.linalg.norm(n[c] - n[p]) - wc.TEMPLATE_LENGTH[c]) < 1e-9
        d0, d1 = wc.unit(J[c] - J[p]), wc.unit(n[c] - n[p])
        assert np.allclose(d0, d1)
    assert wc.motion_distance(np.stack([J] * 6), np.stack([skeleton()] * 6)) < 1e-9   # scale/translation invisible


def test_render_and_numeric_are_deterministic_and_identity_free():
    seq = turning(10)
    a, b = wc.render_candidate(seq), wc.render_candidate(seq)
    assert a.shape == (320, 960, 3) and np.array_equal(a, b)
    assert not np.array_equal(a, wc.render_candidate(wc.perturb(seq, UP, "lr_swap")))
    text = wc.numeric_candidate(seq)
    rows = text.splitlines()
    assert len(rows) == wc.PANELS
    vals = re.findall(r"(\w+)\((-?\d+),(-?\d+),(-?\d+)\)", rows[0])
    assert [v[0] for v in vals] == list(wc.VISIBLE_NAMES)
    n = wc.visible_skeleton(seq[0])[0]
    assert all(abs(int(v[1]) - round(n[k, 0] * 100)) <= 0 for v, k in zip(vals, wc.VISIBLE))


def test_prompts_contain_no_source_identity():
    texts = [wc.prompt_fields_source(), wc.prompt_fields_render(), wc.prompt_fields_numeric("t1: x"), wc.prompt_pair(True), wc.prompt_pair(False)]
    for t in texts:
        for bad in ("S0", "HMR", "WHAM", "3DPW", "reference", "ground truth", "SMPL"):
            assert bad not in t


# ------------------------------------------------------------ parsing -------------------------------------------------
def test_strict_parsing():
    assert wc.parse_pair('{"match": "X"}') == "X"
    assert wc.parse_pair('```json\n{"match": "UNDETERMINED"}\n```') == wc.UNDET
    assert wc.parse_pair('The answer is {"match": "X"}') == "INVALID"
    assert wc.parse_pair('{"match": "x"}') == "INVALID"
    assert wc.parse_pair('{"match": "X", "why": 1}') == "INVALID"
    good = json.dumps({k: v[0] for k, v in wc.FIELDS.items()})
    assert all(v != "INVALID" for v in wc.parse_fields(good).values())
    bad = json.loads(good)
    bad["facing"] = "SIDEWAYS"
    assert wc.parse_fields(json.dumps(bad))["facing"] == "INVALID"
    assert set(wc.parse_fields("{}").values()) == {"INVALID"}


# ------------------------------------------------------------ order / ranking / abstention accounting ----------------
def _pair(order, x_is, target, seq="s", seg="g1", kind="yaw60", cond="C_source_candidates", item=None):
    return {"item": item or f"{seg}{order}{cond}", "split": "TEST", "segment": seg, "sequence": seq, "task": "pair", "condition": cond,
            "kind": kind, "order": order, "x_is": x_is, "target": target}


def test_family_decision_is_position_free():
    p, r = _pair("primary", "a", "X"), _pair("reversed", "b", "Y")
    fam = an.families([p, r], {p["item"]: "X", r["item"]: "Y"})[0]
    assert fam["correct"] == "a" and fam["decision"] == "a"
    fam = an.families([p, r], {p["item"]: "X", r["item"]: "X"})[0]       # always-X policy
    assert fam["decision"] == "inconsistent"
    fam = an.families([p, r], {p["item"]: wc.UNDET, r["item"]: wc.UNDET})[0]
    assert fam["decision"] == "abstain"


def test_copeland_ties_fall_back_and_count_abstention():
    fams = [{"pair_sources": ["HMR", "S0"], "decision": "a"}, {"pair_sources": ["HMR", "WHAM"], "decision": "b"},
            {"pair_sources": ["S0", "WHAM"], "decision": "b"}]
    assert an.copeland(fams, ("S0", "HMR", "WHAM")) == ("WHAM", False)
    fams = [{"pair_sources": ["HMR", "S0"], "decision": "a"}, {"pair_sources": ["HMR", "WHAM"], "decision": "b"},
            {"pair_sources": ["S0", "WHAM"], "decision": "a"}]
    assert an.copeland(fams, ("S0", "HMR", "WHAM")) == ("WHAM", True)     # 3-way cycle


def test_oracle_is_separate_from_selectors():
    seg = {"segment": "g1", "sequence": "s", "split": "TEST", "window_metrics": {
        m: {"pelvis_geo": v, "thorax_geo": v, "relative_thorax_geo": v, "mpjpe_mm": 10 * v, "pa_mpjpe_mm": v, "smoothness": s}
        for m, v, s in (("S0", 3.0, 0.3), ("HMR", 1.0, 0.2), ("WHAM", 2.0, 0.1))}}
    fams = [{"segment": "g1", "pair_sources": ["HMR", "S0"], "decision": "b"}, {"segment": "g1", "pair_sources": ["HMR", "WHAM"], "decision": "b"},
            {"segment": "g1", "pair_sources": ["S0", "WHAM"], "decision": "a"}]
    out = an.selection([seg], {"vlm_frozen": fams})
    assert out["selectors"]["oracle_pelvis"]["choices"] == {"HMR": 1}
    assert out["selectors"]["vlm_frozen"]["choices"] == {"S0": 1}           # follows its own decisions, not the oracle
    assert out["selectors"]["geometry_only"]["choices"] == {"WHAM": 1}
    src = (ROOT / "scripts" / "w147_vlm.py").read_text()
    tree = ast.parse(src)
    infer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "cmd_infer")
    names = {n.attr for n in ast.walk(infer) if isinstance(n, ast.Attribute)} | {n.s for n in ast.walk(infer) if isinstance(n, ast.Constant) and isinstance(n.s, str)}
    assert not names & {"target", "window_metrics", "panel_metrics", "labels", "label_values"}


def test_ridge_probe_recovers_linear_signal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 40))
    y = np.where(X[:, 0] > 0, 1, -1)
    assert an.ridge_probe(X, y, np.repeat(np.arange(6), 20), lam=1.0)["accuracy"] > 0.85


# ------------------------------------------------------------ dataset-level ------------------------------------------
DATASET = os.environ.get("W147_DATASET")
needs_dataset = pytest.mark.skipif(not DATASET, reason="W147_DATASET not set")


@pytest.fixture(scope="module")
def manifest():
    return json.loads((Path(DATASET) / "manifest.json").read_text())


@needs_dataset
def test_split_isolation_and_test_population(manifest):
    seq_split = {}
    for s in manifest["segments"]:
        assert seq_split.setdefault(s["sequence"], s["split"]) == s["split"]      # one split per source sequence
    splits = manifest["splits"]
    assert not set(splits["TRAIN"]) & set(splits["VAL_ADAPT"]) and not set(splits["VAL_ADAPT"]) & set(splits["VAL_CHECK"])
    test_seqs = {s["sequence"] for s in manifest["segments"] if s["split"] == "TEST"}
    assert not test_seqs & (set(splits["TRAIN"]) | set(splits["VAL_ADAPT"]) | set(splits["VAL_CHECK"]))
    seg = {s["segment"]: s for s in manifest["segments"]}
    test_images = {n for s in manifest["segments"] if s["split"] == "TEST" for n in (s["source_image"], s["source_image_reversed"])}
    for it in manifest["items"]:
        assert seg[it["segment"]]["split"] == it["split"]
        if it.get("donor"):
            assert seg[it["donor"]]["split"] == it["split"] and seg[it["donor"]]["sequence"] != it["sequence"]
        if it["split"] in ("TRAIN", "VAL_ADAPT"):
            assert not set(it["images"]) & test_images
    img_users = {}
    for it in manifest["items"]:
        for n in it["images"]:
            img_users.setdefault(n, set()).add(it["split"])
    assert all(len(v) == 1 for v in img_users.values())          # no image shared across splits


@needs_dataset
def test_frame_correspondence_and_leakage(manifest):
    for s in manifest["segments"]:
        f = s["frames"]
        assert f == [f[0] + wc.PANEL_STEP * k for k in range(wc.PANELS)]
    names = re.compile(r"^[0-9a-f]{16}\.(jpg|png)$")
    for it in manifest["items"]:
        assert all(names.match(n) for n in it["images"])
        text = json.dumps({k: it.get(k) for k in ("prompt", "numeric")})
        for bad in ("S0", "HMR", "WHAM", it["sequence"]):
            assert bad not in text


@needs_dataset
def test_order_randomization_and_families(manifest):
    from collections import defaultdict
    fam = defaultdict(dict)
    for it in manifest["items"]:
        if it["task"] == "pair":
            fam[an.family_key(it)][it["order"]] = it
    xs = [f["primary"]["x_is"] == "a" for f in fam.values()]
    assert 0.4 < np.mean(xs) < 0.6
    for f in fam.values():
        assert set(f) == {"primary", "reversed"} and f["primary"]["x_is"] != f["reversed"]["x_is"]
        assert an.correct_candidate(f["primary"]) == an.correct_candidate(f["reversed"])
    tgt = [it["target"] for it in manifest["items"] if it["task"] == "pair"]
    assert tgt.count("X") == tgt.count("Y")


@needs_dataset
def test_labels_reproduce_from_stored_geometry(manifest):
    z = np.load(Path(DATASET) / "geometry.npz")
    for s in manifest["segments"]:
        L = wc.field_labels(z[f"{s['segment']}/ref"], UP)
        assert {k: L[k] for k in wc.FIELDS} == s["labels"]
    for it in manifest["items"]:
        if it.get("kind") == "tiny_yaw":
            assert it["target"] == wc.UNDET
        if it.get("kind") == "real":
            a, b = it["pair_sources"]
            assert f"{it['segment']}/{a}" in z.files and f"{it['segment']}/{b}" in z.files


# ------------------------------------------------------------ historical baseline preservation ------------------------
def test_w146b_evidence_and_declaration_unchanged():
    import hashlib
    pins = {"examples/experimental_body_frame/w146b_declaration.json": "c497d0d360bd9167f21a743c39a8d88347c1087107f132a547237cab0505bf4a",
            "examples/experimental_body_frame/w146b_benchmark_result.json": "756d3821ec00f2a1479b8971f421f920ff99e422a4e5f2322e9e500e81414c8e"}
    for rel, h in pins.items():
        p = ROOT / rel
        if not p.exists():
            pytest.skip("repository evidence not present on this host")
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    # W147 code must not import or write the reconstruction models, Generator or Production schemas
    for name in ("w147_core.py", "w147_build.py", "w147_vlm.py", "w147_analyze.py", "w147_representation.py", "w147_examples.py"):
        tree = ast.parse((ROOT / "scripts" / name).read_text(encoding="utf-8"))
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not {m for m in mods if m.split(".")[0] in ("framepose", "generator", "production", "wham", "lib")}, (name, mods)
