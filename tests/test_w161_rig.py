"""W161 rig adapter controls (declaration tests_spec_10: all-zero / NaN weights, own-root floor, other-hand cap)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

R = pytest.importorskip("w161_rig")


class _Src:
    def __init__(self, T=20, seed=0):
        rng = np.random.default_rng(seed)
        names = ("wrist_l", "wrist_r", "shoulder_l", "shoulder_r", "neck", "thorax", "face", "head_c")
        self.points = {n: rng.normal(0, 30, (T, 3)) for n in names}
        self.scale = {"wrist_l": np.full(T, 55.0), "wrist_r": np.full(T, 55.0)}


class _Tgt:
    def limb_len(self, e):
        return 60.0


def weights(rels, e):
    return {(r.ref, r.origin): r.weight for r in rels if r.effector == e}


def test_all_zero_and_nan_weights_give_own_root_only():
    src, tgt = _Src(), _Tgt()
    for P in (np.zeros((20, 14)), np.full((20, 14), np.nan)):
        rels = R.adapter_relations(src, tgt, P)
        for e, root in (("wrist_l", "shoulder_l"), ("wrist_r", "shoulder_r")):
            w = weights(rels, e)
            assert np.allclose(w[(root, "adapter_own_root")], 1.0)
            assert all(np.allclose(v, 0.0) for (ref, o), v in w.items() if o == "adapter_learned")


def test_own_root_floor_and_other_hand_cap():
    src, tgt = _Src(), _Tgt()
    P = np.ones((20, 14))
    rels = R.adapter_relations(src, tgt, P, smooth_sigma=0)
    w = weights(rels, "wrist_l")
    assert np.allclose(w[("shoulder_l", "adapter_own_root")], 0.05)            # floor
    assert np.allclose(w[("wrist_r", "adapter_learned")], 0.9)                 # other-hand cap
    w = weights(rels, "wrist_r")
    assert np.allclose(w[("wrist_l", "adapter_learned")], 0.9)


def test_offsets_from_own_landmarks_scaled():
    src, tgt = _Src(), _Tgt()
    P = np.zeros((20, 14))
    P[:, R.CLASSES.index("L:face")] = 1.0
    rels = R.adapter_relations(src, tgt, P, smooth_sigma=0)
    r = [x for x in rels if x.effector == "wrist_l" and x.ref == "face"][0]
    assert np.allclose(r.offset, (60.0 / 55.0) * (src.points["wrist_l"] - src.points["face"]))


def test_smoothing_preserves_constant_and_range():
    P = np.full((30, 14), 0.4)
    assert np.allclose(R.smooth(P), 0.4)
    P = (np.arange(30)[:, None] % 2 == 0).astype(float).repeat(14, 1)
    S = R.smooth(P)
    assert S.min() >= 0 and S.max() <= 1


def test_wrist_thorax_is_invariant_to_root_rotation():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    local = np.broadcast_to(np.eye(3), (4, 23, 3, 3)).copy()
    J = rng.normal(size=(4, 24, 3))
    a = R.wrist_thorax(np.broadcast_to(np.eye(3), (4, 3, 3)), local, J)
    b = R.wrist_thorax(np.broadcast_to(q, (4, 3, 3)), local, J @ q.T)
    assert np.allclose(a, J[:, [20, 21]] - J[:, [9]])
    assert np.allclose(a, b)


def test_committed_evidence_is_aggregate_only_and_linked():
    import hashlib
    import json
    d = ROOT / "examples/experimental_body_frame"
    p = d / "w161_result.json"
    if not p.exists():
        pytest.skip("evidence not generated yet")
    ev = json.loads(p.read_text(encoding="utf-8"))
    decl = (d / "w161_declaration.json").read_bytes().replace(b"\r\n", b"\n")
    assert ev["declaration"]["sha256"] == hashlib.sha256(decl).hexdigest()
    assert p.stat().st_size < 500_000

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                assert k not in ("per_sequence", "intervals"), path
                walk(v, f"{path}/{k}")
        elif isinstance(o, list):
            assert len(o) <= 24, path                      # no per-frame arrays
            for v in o:
                walk(v, path)
    walk(ev)
    st = {k: v["status"] for k, v in ev["hypothesis_status"].items()}
    m, rig = ev["TEST_U_metrics"], ev["rig"]["strata"]["TEST_U"]["contrasts"]["wrist"]["FULL|A1L - WHAM|A0"]
    assert m["E1_NOR_minus_M0"]["all"]["ci"][0] > 0 and m["E2_FULL_minus_NOR"]["active"]["ci"][1] > 0       # neither contrast is beneficial
    assert st["H_E_utility_causality"] == "Not Supported"
    assert rig["ci"][1] < 0 and st["H_F_animation"] == "Supported"
    assert all(ev["relations_interventions_attribution"]["B1_FULL_minus"][c]["ci"][0] <= 0 for c in ("M0", "LF_WHAM", "LF_FULL"))
    assert st["H_B_relations"] == "Not Supported"
