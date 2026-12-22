"""W155 tests: T0 explicit-difference contract (numerics vs the W154 labels, reversal, duplicate), decoder layout,
auxiliary targets (camera vs body convention), T1 gradient path / order sensitivity / single-frame control, frozen-
backbone and source-only contracts, split usage, bootstrap / metric arithmetic, swap contrast, declaration.

Synthetic only; no dataset, cache, checkpoint or prediction is read.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import w152_geometry as GEO  # noqa: E402
import w153_relations as REL  # noqa: E402
import w154_qa as QA  # noqa: E402
import w155_decode as DEC  # noqa: E402

DECL = ROOT / "examples/experimental_body_frame/w155_declaration.json"


def pose(rng):
    rest = rng.normal(scale=0.12, size=(24, 3))
    rest[0] = 0
    return GEO.fk_rr(GEO.axis_angle(rng.normal(size=(24, 3)), rng.uniform(5, 40, size=24)), rest)


def stack(R):
    return {k: v[None] for k, v in R.items()}


def pair_values(Pa, Pb, ua, ub):
    return DEC.t0_all(stack(DEC.reference_readout(Pa, ua)), stack(DEC.reference_readout(Pb, ub)))


def mid_tau(f):
    none = {"C_dist": QA.BANDS["dist_none"], "C_flex": QA.BANDS["flex_none_deg"], "C_depth": QA.BANDS["depthc_none_m"],
            "C_motion": QA.BANDS["motion_none_m"], "B_dist2": QA.BANDS["dist2_none_px"], "B_mot2": QA.BANDS["mot2_none_px"]}[f]
    return (none + DEC.DIRECTIONAL_BAND[f]) / 2


def test_t0_on_reference_reproduces_labels():
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(20):
        Pa, Pb = pose(rng), pose(rng)
        ua, ub = Pa[:, :2] * 1.5, Pb[:, :2] * 1.5
        V = pair_values(Pa, Pb, ua, ub)
        lab = DEC.label_vectors(Pa, Pb, ua, ub)
        for f in DEC.TEMPORAL_FAMS:
            c, fo = DEC.t0_classes(f, V[f][0], mid_tau(f))
            m = lab[f] >= 0
            assert np.array_equal(c[m], lab[f][m]), f
            d = m & (lab[f] != QA.NONE_CLASS[f])
            assert np.array_equal(fo[d], lab[f][d])
            n += int(m.sum())
    assert n > 1000


def test_vectorised_equals_scalar():
    rng = np.random.default_rng(1)
    Pa, Pb = pose(rng), pose(rng)
    ua, ub = Pa[:, :2] * 1.5, Pb[:, :2] * 1.5
    Ra, Rb = DEC.reference_readout(Pa, ua), DEC.reference_readout(Pb, ub)
    V = DEC.t0_all(stack(Ra), stack(Rb))
    for f in DEC.TEMPORAL_FAMS:
        for k, s in enumerate(DEC.SUBJECTS[f]):
            v = DEC.t0_value(Ra, Rb, f, s)
            assert np.allclose(v, V[f][0, k])
            assert DEC.t0_classify(f, v, 0.5 * DEC.DIRECTIONAL_BAND[f]) == tuple(int(x) for x in DEC.t0_classes(f, V[f][0, k], 0.5 * DEC.DIRECTIONAL_BAND[f]))


def test_t0_reversal_and_duplicate_structure():
    rng = np.random.default_rng(2)
    Pa, Pb = pose(rng), pose(rng)
    ua, ub = Pa[:, :2] * 1.5, Pb[:, :2] * 1.5
    F_, R_ = pair_values(Pa, Pb, ua, ub), pair_values(Pb, Pa, ub, ua)
    Dp = pair_values(Pa, Pa, ua, ua)
    for f in DEC.TEMPORAL_FAMS:
        assert np.allclose(F_[f], -R_[f])
        _, ff = DEC.t0_classes(f, F_[f][0], 0.0)
        _, rf = DEC.t0_classes(f, R_[f][0], 0.0)
        assert all(QA.REVERSE[f][a] == b for a, b in zip(ff.ravel(), rf.ravel()))
        c, _ = DEC.t0_classes(f, Dp[f][0], 1e-6)
        assert np.all(c == QA.NONE_CLASS[f])


def test_subject_layout_and_index():
    assert DEC.SUBJECTS["C_dist"] == list(QA.PAIRS) and DEC.SUBJECTS["C_motion"] == list(QA.MOT_J)
    assert DEC.SUBJECTS["C_flex"] == list(REL.FLEX_NAMES)
    assert DEC.subject_index("C_dist", list(QA.PAIRS[3])) == 3
    assert DEC.subject_index("C_motion", 20) == list(QA.MOT_J).index(20)


def test_aux_targets_camera_vs_body():
    rng = np.random.default_rng(3)
    P = pose(rng)
    Rot = GEO.axis_angle(np.array([0.3, 1.0, -0.2]), 40.0)
    a, b = DEC.aux_targets(P), DEC.aux_targets(P @ Rot.T)
    assert np.allclose(a["body"], b["body"], atol=1e-9)           # body frame: camera-rotation invariant
    assert not np.allclose(a["zcam"], b["zcam"])                    # camera depth: not invariant
    assert np.allclose(a["zcam"], P[:, 2])
    V = pair_values(P, P @ Rot.T, P[:, :2], (P @ Rot.T)[:, :2])
    assert np.allclose(V["C_motion"], 0, atol=1e-9) and np.allclose(V["C_dist"], 0, atol=1e-9)


def test_chance_levels_differ():
    assert DEC.CHANCE_FORCED["C_motion"] == pytest.approx(1 / 6) and DEC.CHANCE_FORCED["C_dist"] == 0.5
    assert DEC.CHANCE_FORCED["B_mot2"] == 0.25


def test_forced_from_scores_excludes_none():
    s = np.log([0.1, 0.2, 0.7])
    assert DEC.forced_from_scores("C_dist", s) == 1
    s = np.log([0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.5])
    assert DEC.forced_from_scores("C_motion", s) in (2, 3, 4, 5)


# --------------------------------------------------------------------------------------------- decoders ---
torch = pytest.importorskip("torch")


def small_inputs(n=3, src="B24"):
    t = 64 if src == "A" else 24
    return torch.randn(n, t, 4096), torch.randn(n, t, 4096)


def test_t1_gradient_order_and_single_control():
    import w155_latent as L
    torch.manual_seed(0)
    for src in ("A", "B24"):
        net = L.T1(src)
        net.eval()
        xa, xb = small_inputs(src=src)
        o = net(xa, xb)
        assert o["C_dist"].shape == (3, len(QA.PAIRS), 3) and o["C_motion"].shape == (3, len(QA.MOT_J), 7)
        assert o["C_flex"].shape == (3, 9, 3) and o["B_mot2"].shape == (3, len(QA.MOT_J), 5)
        o2 = net(xb, xa)
        assert not torch.allclose(o["C_dist"], o2["C_dist"])           # order matters (not structurally antisymmetric)
        net.train()
        y = {f: torch.randint(-1, L.NCLS[f], o[f].shape[:2]) for f in o}
        loss, _ = L.temporal_loss(net(xa, xb), y)
        loss.backward()
        assert all(p.grad is not None for n, p in net.named_parameters() if n.startswith("enc."))
    s = L.T1("B24", single=True)
    s.eval()
    xa, xb = small_inputs()
    with torch.no_grad():
        assert torch.allclose(s(xa, xb)["C_dist"], s(xa, torch.zeros_like(xb))["C_dist"])   # never sees frame b


def test_spatial_readout_outputs_and_loss():
    import w155_latent as L
    net = L.Spatial("B24")
    x, _ = small_inputs(4)
    o = net(x)
    assert o["zcam"].shape == (4, 24) and o["body"].shape == (4, 24, 3) and o["dist"].shape == (4, len(REL.PAIRS))
    rng = np.random.default_rng(4)
    P = np.stack([pose(rng) for _ in range(4)])
    if not torch.cuda.is_available():
        pytest.skip("targets are built on the CUDA device (container contract)")
    net = net.cuda()
    uv = P[:, :, :2] * 1.5
    loss, parts = L.spatial_loss(net(x.cuda()), L.spatial_targets(P, uv))
    loss.backward()
    assert {"zcam", "body", "dist", "flex"} <= set(parts) and net.zcam.weight.grad is not None


def test_frozen_backbone_and_source_only_contracts():
    src = (ROOT / "scripts/w155_latent.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fns = {n.name: ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    assert "requires_grad_(False)" in fns["add_w154_lora"] and "ckpt_1000" in src
    for f in ("cmd_train", "fit_spatial", "fit_t1", "predict_queries", "joint_diag"):
        assert "VLM(" not in fns[f] and "Native(" not in fns[f]                 # decoders never touch the backbone
    assert "label" not in fns["predict_queries"]
    assert '"TRAIN_ADAPT"' in fns["cmd_train"] and "labels_TRAIN_ADAPT" in fns["cmd_train"] and "labels_VAL_SELECT" in fns["cmd_train"]
    feats = ast.get_source_segment(src, [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Feats"][0])
    assert "ref_rr" not in feats and "wham" not in feats.lower() and "uv" not in feats
    data = (ROOT / "scripts/w155_data.py").read_text(encoding="utf-8")
    q = data.split("def cmd_queries")[1].split("def main")[0]
    assert '"label"' not in q.split("q.append")[1] and '"label"' not in q.split("q.append")[2]


def test_bootstrap_and_ba_arithmetic():
    import w155_analyze as AN
    T = np.zeros((3, 2, 2))
    T[0, 0] = (3, 4)
    T[1, 1] = (1, 4)
    T[2, 0] = (1, 2)
    full = AN.ba_from(T.sum(0)[None])[0]
    assert full == pytest.approx(np.mean([4 / 6, 1 / 4]))
    B = AN.Boot(3, n=500, seed=0)
    f, b = B.agg(T)
    assert np.allclose(f, T.sum(0)[None]) and b.shape == (500, 2, 2)
    assert np.allclose(B.W.sum(1), 3)
    r = AN.ci(0.5, np.array([0.4, 0.6, np.nan]))
    assert r["lo"] <= 0.5 <= r["hi"]


def test_swap_contrast():
    import w155_data as WD
    assert WD._contrast(0, 1, "C_dist") == "opposite"
    assert WD._contrast(0, 2, "C_dist") == "moving_vs_still" and WD._contrast(2, 1, "C_dist") == "moving_vs_still"
    assert WD._contrast(0, 2, "C_motion") == "other_direction" and WD._contrast(0, 1, "C_motion") == "opposite"
    assert WD._contrast(1, 1, "C_dist") is None and WD._contrast(0, QA.AMBIG, "C_dist") is None


def test_declaration():
    d = json.loads(DECL.read_text(encoding="utf-8"))
    assert d["amendments"] == [] or isinstance(d["amendments"], list)
    for k in ("Q1_finetune_latent", "Q2_vision_vs_vlm", "Q3_static_difference", "Q4_T1_over_T0", "Q5_latent_vs_native", "Q6_source_grounding"):
        assert k in d["criteria"]
    assert "7,200" in d["compute"] and "no VLM / LoRA" in d["compute"]


def test_result_evidence_contract():
    res = ROOT / "examples/experimental_body_frame/w155_result.json"
    if not res.exists():
        pytest.skip("w155_result.json not produced")
    r = json.loads(res.read_text(encoding="utf-8"))
    assert r["declaration"]["sha256"] == r["declaration"]["frozen_sha256"]
    assert r["gpu"]["total_seconds"] <= r["gpu"]["ceiling_seconds"] == 7200
    assert all(j["rc"] == 0 for j in r["gpu"]["jobs"])
    assert set(r["verdicts"]) == {"Q1_finetune_latent", "Q2_vision_vs_vlm", "Q3_static_difference", "Q4_T1_over_T0",
                                  "Q5_latent_vs_native", "Q6_source_grounding"}
    assert r["extraction"]["repeat_noise"] == {"hid_rel": 0.0, "vis_rel": 0.0} and r["extraction"]["base_digest_unchanged"]
    assert r["stage0"]["lora"]["trainable_after_load"] == 0 and r["stage0"]["lora"]["step"] == 1000
    txt = res.read_text(encoding="utf-8")
    for k in ('"qid"', '"logp"', '"hid"', '"answer"', '"generation"', '"uv_pred"'):
        assert k not in txt                                                        # aggregate only
    assert "log" not in r["training"]
