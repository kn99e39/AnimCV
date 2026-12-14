"""W148 focused tests: whole-body contract, coordinate/angle/depth semantics, all-pair accounting, consistency measures,
counterfactual transforms, strict parsing, probe isolation, complementarity accounting and historical preservation.

Dataset-level tests run when W148_DATASET points at the built dataset directory (population/manifest/labels/references).
Synthetic contract correctness does not establish learned whole-body understanding.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import w148_analyze as an  # noqa: E402
import w148_contract as C  # noqa: E402


def body(facing_deg=0.0):
    """Standing person (canonical camera frame, root-relative) facing the camera rotated by ``facing_deg`` about +Z
    (positive = the front turns toward image right).  Anatomical left at +X when facing the camera."""
    J = np.zeros((17, 3))
    J[1], J[4] = [0.1, 0, -0.05], [-0.1, 0, -0.05]
    J[2], J[5] = [0.1, -0.02, -0.45], [-0.1, -0.02, -0.45]
    J[3], J[6] = [0.1, 0, -0.85], [-0.1, 0, -0.85]
    J[7], J[8], J[9], J[10] = [0, 0, 0.12], [0, 0, 0.38], [0, 0, 0.5], [0, -0.03, 0.6]
    J[11], J[14] = [0.17, 0, 0.36], [-0.17, 0, 0.36]
    J[12], J[15] = [0.22, -0.05, 0.1], [-0.22, 0, 0.1]
    J[13], J[16] = [0.25, -0.3, 0.05], [-0.25, 0.0, -0.15]
    t = math.radians(facing_deg)
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    return J @ Rz.T


def frame_of(J):
    from motion.torso_frame import torso_frames
    return torso_frames(J)


# ------------------------------------------------------------------ vocabulary / hierarchy ----------------------------
def test_joint_identity_and_hierarchy():
    assert len(C.NAMES) == 17 and len(set(C.NAMES)) == 17
    assert all(C.SWAP[C.SWAP[k]] == k for k in range(17))
    assert all(C.NAMES[k].startswith("l_") for k in C.LEFT) and all(C.NAMES[k].startswith("r_") for k in C.RIGHT)
    for c, p in C.PARENT.items():                                  # tree rooted at the pelvis, parents before children
        seen, x = set(), c
        while x in C.PARENT:
            assert x not in seen
            seen.add(x)
            x = C.PARENT[x]
        assert x == 0
    assert C.SMPL24["l_hip"] == 1 and C.SMPL24["r_shoulder"] == 17 and C.HDHP17["thorax"] is None
    assert set(C.REGION.values()) == set(C.REGIONS)


def test_all_pair_accounting():
    assert len(C.PAIRS) == 136 == 17 * 16 // 2
    cats = Counter(C.pair_category(a, b) for a, b in C.PAIRS)
    assert cats == {"adjacent": 16, "symmetric": 6, "cross_body": 30, "upper_lower": 36, "other_nonadjacent": 48}
    plans = C.query_plan(200, 7)
    cover = Counter((min(q["a"], q["b"]), max(q["a"], q["b"])) for p in plans for q in p["queries"])
    assert set(cover) == set(C.PAIRS)                                # every pair queried somewhere
    for p in plans:
        assert len(p["queries"]) == 13 and sum(q["role"] == "antisymmetry" for q in p["queries"]) == 1
    p3 = C.query_plan(50, 7, available=[[k for k in range(17) if k != 8]] * 50)
    assert all(8 not in (q["a"], q["b"]) for p in p3 for q in p["queries"])


# ------------------------------------------------------------------ coordinate / depth / angle semantics -------------
def test_view_axes_round_trip_and_depth_sign():
    J = body()
    v = C.canon_to_view(J)
    assert np.allclose(C.view_to_canon(v), J)
    assert np.allclose(v[:, 2], -J[:, 1])                           # view z toward camera = -depth
    uv = np.stack([J[:, 0], -J[:, 2]], 1) * 1000 + 500               # orthographic image, y down
    rel = C.pair_relation(uv, J[:, 1], np.ones(17, bool), C.IDX["l_wrist"], C.IDX["r_wrist"], 1000)
    assert rel == {"H": "R", "V": "U", "Z": "N"}                     # left wrist: image right, higher, nearer
    assert C.invert(rel) == {"H": "L", "V": "D", "Z": "F"}
    near = C.pair_relation(uv, J[:, 1], np.ones(17, bool), C.IDX["l_hip"], C.IDX["r_hip"], 1000)
    assert near["Z"] is None                                         # 0 mm depth difference -> undetermined
    vr = C.view_relation(v, np.ones(17, bool), C.IDX["l_wrist"], C.IDX["r_wrist"])
    assert vr == {"H": "R", "V": "U", "Z": "N"}


def test_facing_twist_flexion_semantics():
    up = np.array([0, 0, 1.0])
    for deg, want in ((0, "toward"), (90, "right"), (-90, "left"), (180, "away"), (45, "toward_right"), (-135, "away_left")):
        Rt, Rp = frame_of(body(deg))
        assert C.facing_sector(C.facing_angle(Rp, up)) == want
        assert C.facing_sector(-C.facing_angle(Rp, up)) == C.mirror_facing(want)
    assert C.facing_sector(22.5) is None and C.facing_sector(20.0) is None and C.facing_sector(10.0) == "toward"
    Rt, Rp = frame_of(body(0))
    assert abs(C.twist_degrees(Rp, Rt)) < 1e-6 and C.twist_label(0.0) == "none"
    t = math.radians(30)
    Rz = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    # rotating the chest +30 deg about up while facing the camera turns it toward image right = the person's LEFT
    assert C.twist_label(C.twist_degrees(Rp, Rz @ Rt)) == "left"
    J = body()
    assert C.flex_label(C.flexion_deg(J, 11, 12, 13)) in ("bent", None)
    J2 = J.copy()
    J2[13] = J2[12] + (J2[12] - J2[11])
    assert C.flex_label(C.flexion_deg(J2, 11, 12, 13)) == "straight"


def test_orientation_labels_and_mirror():
    J = body(0)
    Rt, Rp = frame_of(J)
    lab = C.orientation_labels(J, Rp, Rt, np.array([0, 0, 1.0]))
    assert lab["hips_facing"] == "toward" and lab["lean"] == "upright" and lab["l_wrist_front"] == "front"
    m = C.mirror_orientation(lab)
    assert C.mirror_orientation(m) == lab
    assert m["l_wrist_front"] == lab["r_wrist_front"]


def test_mirror_relation_transform_matches_reflected_geometry():
    rng = np.random.default_rng(0)
    for _ in range(5):
        J = body(float(rng.uniform(-180, 180))) + rng.normal(0, 0.05, (17, 3))
        uv = np.stack([J[:, 0], -J[:, 2]], 1) * 400 + 500
        ok = np.ones(17, bool)
        rel = {f"{a}-{b}": C.pair_relation(uv, J[:, 1], ok, a, b, C.image_extent(uv, ok)) for a, b in C.PAIRS}
        uvm = uv[C.SWAP].copy()
        uvm[:, 0] = 1000 - uvm[:, 0]
        dm = J[C.SWAP, 1]
        direct = {f"{a}-{b}": C.pair_relation(uvm, dm, ok, a, b, C.image_extent(uvm, ok)) for a, b in C.PAIRS}
        assert C.mirror_rel_map(rel) == direct


def test_temporal_labels_reverse_static_mirror():
    T = 5
    seq = np.stack([body() + np.array([0.06 * k, 0, 0]) for k in range(T)])      # walks toward image right
    seq[:, 13] += np.array([[0, 0, 0.0], [0, 0, 0.1], [0, 0, 0.2], [0, 0, 0.1], [0, 0, 0.0]])
    lab = C.temporal_labels(seq, np.zeros(T), np.zeros(T))
    assert lab["pelvis"]["h"] == "R" and lab["pelvis"]["v"] == "0" and lab["turn"] == "none"
    assert lab["l_wrist_pattern"] == "out_back"
    rev = C.temporal_labels(seq[::-1], np.zeros(T), np.zeros(T))
    assert C.reverse_temporal(lab) == rev
    assert C.static_temporal()["turn"] == "none"
    turn = C.temporal_labels(seq, np.linspace(0, 40, T), np.linspace(0, 40, T))
    assert turn["turn"] == "left"
    assert C.temporal_labels(seq, np.linspace(0, 40, T), np.zeros(T))["turn"] is None   # camera/world disagree
    assert C.mirror_temporal(C.mirror_temporal(lab)) == lab


# ------------------------------------------------------------------ consistency -------------------------------------
def test_cycle_closure_and_antisymmetry_measures():
    acyclic = [(0, 1, {"Z": "N"}), (1, 2, {"Z": "N"}), (0, 2, {"Z": "N"})]
    assert C.cyclic_triangles([0, 1, 2], C.ordered_edges(acyclic, "Z")) == (1, 0)
    cyclic = [(0, 1, {"Z": "N"}), (1, 2, {"Z": "N"}), (0, 2, {"Z": "F"})]
    assert C.cyclic_triangles([0, 1, 2], C.ordered_edges(cyclic, "Z")) == (1, 1)
    abst = [(0, 1, {"Z": "?"}), (1, 2, {"Z": "N"}), (0, 2, {"Z": "F"})]
    assert C.cyclic_triangles([0, 1, 2], C.ordered_edges(abst, "Z")) == (0, 0)
    J = body()
    assert C.symmetry_error(J) < 0.2 and abs(C.scale_fit(2 * J, J) - 0.5) < 1e-9


# ------------------------------------------------------------------ parsers ------------------------------------------
def test_strict_parsers_never_repair():
    sk = json.dumps({n: [1, 2, 1] for n in C.NAMES})
    assert C.parse_skeleton(sk, 3)["status"] == "VALID"
    cut = sk[:-40]
    assert C.parse_skeleton(cut, 3)["status"] == C.INVALID
    p = C.parse_rel('{"1": "LUN", "2": "F?N", "3": "RUD"}', 3)
    assert p["status"] == "PARTIAL" and p["answers"][1]["H"] == C.INVALID and p["answers"][2]["Z"] == C.INVALID
    assert C.parse_rel("no json", 2)["status"] == C.INVALID
    o = C.parse_ori('{"hips_facing": "toward", "chest_facing": "sideways", "lean": "?"}')
    assert o["fields"]["hips_facing"] == "toward" and o["fields"]["chest_facing"] == C.INVALID and o["fields"]["lean"] == "?"
    t = C.parse_temp('{"pelvis": "R0T", "head": "XX", "turn": "left"}')
    assert t["fields"]["pelvis.h"] == "R" and t["fields"]["head.h"] == C.INVALID and t["fields"]["turn"] == "left"
    assert C.parse_match('{"match": "no", "problem": "front_back_reversed"}') == {"match": "no", "problem": "front_back_reversed"}
    assert C.score_letter("?", "N") == "abstain" and C.score_letter("N", None) is None and C.score_letter(C.INVALID, "N") == "invalid"


def test_prompts_carry_no_answer_for_source_only_readouts():
    for p in (C.prompt_sk2d(), C.prompt_sk3d(), C.prompt_ori(), C.prompt_temp(5, 0.2)):
        assert "[" not in p.split("Answer with JSON only")[0] or "x, y" in p    # no supplied coordinates
    q = C.query_plan(1, 3)[0]["queries"]
    p = C.prompt_rel(q)
    assert p.count(", B = ") == len(q)


# ------------------------------------------------------------------ analysis accounting ------------------------------
def test_complementarity_partition_accounting():
    refs = {"t1": {"sequence": "s", "predictions": {"WHAM": body().tolist(), "WHAM_Rp": frame_of(body())[1].tolist(),
                                                     "WHAM_Rt": frame_of(body())[0].tolist()}, "up": [0, 0, 1.0]}}
    rows = [{"pop": "DEV", "tid": "t1", "seq": "s", "a": 13, "b": 16, "axis": "Z", "ref": "N", "out": "correct", "regions": "x"},
            {"pop": "DEV", "tid": "t1", "seq": "s", "a": 13, "b": 16, "axis": "Z", "ref": "F", "out": "wrong", "regions": "x"},
            {"pop": "DEV", "tid": "t1", "seq": "s", "a": 16, "b": 13, "axis": "Z", "ref": "F", "out": "abstain", "regions": "x"}]
    c = an.complementarity(rows, [], refs, "WHAM", "DEV")["all"]
    assert c["hmr_correct"] + c["hmr_wrong"] == 3
    assert c["hmr_correct/vlm_correct"] == 1 and c["hmr_wrong/vlm_wrong"] == 1 and c["hmr_correct/vlm_abstain_or_invalid"] == 1


def test_mirror_counterfactual_categories():
    o = [{"tid": "a", "field": "f", "ref": "left", "pred": "left", "out": "correct"},
         {"tid": "b", "field": "f", "ref": "left", "pred": "left", "out": "correct"}]
    m = [{"tid": "a", "field": "f", "ref": "right", "pred": "right", "out": "correct"},
         {"tid": "b", "field": "f", "ref": "right", "pred": "left", "out": "wrong"}]
    r = an.mirror_counterfactual(o, m, ("tid", "field"))
    assert r["counts"] == {"correct_change": 1, "source_invariant": 1}


# ------------------------------------------------------------------ probe isolation (static) ---------------------------
def test_probe_trains_only_on_probe_split():
    src = (ROOT / "scripts" / "w148_probe.py").read_text()
    assert 'tr = [t for t in tids if refs[t]["pop"] == "PROBE"]' in src
    assert "PCA(Xtr)" in src and "PCA(Ftr" in src                   # PCA fitted on the training split only


def test_vlm_runner_never_reads_labels_or_references():
    src = (ROOT / "scripts" / "w148_vlm.py").read_text()
    assert "labels.json" not in src and "references.json" not in src
    items_src = (ROOT / "scripts" / "w148_items.py").read_text()
    assert 'KEEP = ("item", "tid", "readout", "images", "prompt", "max_new_tokens")' in items_src


# ------------------------------------------------------------------ historical preservation ---------------------------
def test_historical_evidence_preserved():
    pins = {"w146b_declaration.json": "c497d0d360bd9167f21a743c39a8d88347c1087107f132a547237cab0505bf4a",
            "w146b_benchmark_result.json": "756d3821ec00f2a1479b8971f421f920ff99e422a4e5f2322e9e500e81414c8e",
            "w147_declaration.json": "b974552139230568325e01873890bbec4c7707d6f4beeee04d155b3f8b512586",
            "w147_capability_result.json": "8922e6e90777ddf1e2b07311f03960d0d942206467c3c553ccdbac06341ebdb7"}
    base = ROOT / "examples" / "experimental_body_frame"
    if not (base / "w147_capability_result.json").exists():
        pytest.skip("repository evidence not present")
    for name, h in pins.items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == h


# ------------------------------------------------------------------ dataset-level ------------------------------------
DATASET = os.environ.get("W148_DATASET")
needs_dataset = pytest.mark.skipif(not DATASET, reason="W148_DATASET not set")


@needs_dataset
def test_dataset_split_integrity_and_identity():
    d = Path(DATASET)
    pop = json.loads((d / "population.json").read_text())
    seqs = {p: {t["sequence"] for t in pop["targets"] if t["pop"] == p} for p in ("NEW", "DEV", "HDHP", "PROBE")}
    assert not seqs["NEW"] & seqs["DEV"] and not seqs["PROBE"] & (seqs["NEW"] | seqs["DEV"])
    assert seqs["DEV"] == set(pop["dev_sequences"]) and len(seqs["NEW"]) == 15
    ids = [(t["pop"], t["sequence"], t["actor"], t["frame"]) for t in pop["targets"]]
    assert len(ids) == len(set(ids))
    refs = json.loads((d / "references.json").read_text())
    for r in refs.values():
        assert len(r["uv1000"]) == 17 and r["crop"][2] > 0
        if r["dataset"] == "3dhp":
            assert r["available"][8] is False and r["ori"]["lean"] == "UNAVAILABLE"


@needs_dataset
def test_dataset_no_reference_leakage_into_source_only_items():
    d = Path(DATASET)
    man = json.loads((d / "manifest.json").read_text())
    items = json.loads((d / "items_eval.json").read_text())
    assert all(set(i) <= {"item", "tid", "readout", "images", "prompt", "max_new_tokens", "n_queries"} for i in items)
    by = {i["item"]: i for i in man["items"]}
    for it in items:
        cond = by[it["item"]]["condition"]
        if cond in ("A", "A_mirror", "B", "G_reversed", "G_static"):
            assert "millimetres" not in it["prompt"] and "Accurate 2D image positions" not in it["prompt"]
        if cond == "D":
            assert it["images"] == []
    labels = json.loads((d / "labels.json").read_text())
    assert set(labels) == {i["item"] for i in man["items"]}


@needs_dataset
def test_dataset_token_mapping_and_all_pair_labels():
    d = Path(DATASET)
    refs = json.loads((d / "references.json").read_text())
    for r in list(refs.values())[:50]:
        for (u, v), cell, ok in zip(r["uv1000"], r["token_cells"], r["in_crop"]):
            if ok:
                assert cell == [int(min(15, u // 62.5)), int(min(15, v // 62.5))]
        if r["pop"] != "PROBE":
            assert len(r["rel"]) == 136
