"""W153 tests: relation contract (numerical accuracy, L/R and region identity, coordinate convention), temporal /
frame identity, counterfactual correspondence (swap / reversal / pose hypotheses), source-only input contract,
train / eval separation and the analysis arithmetic.

Everything is synthetic; no body model, dataset, feature cache or prediction is read.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import w152_geometry as GEO  # noqa: E402
import w153_analyze as AN  # noqa: E402
import w153_relations as REL  # noqa: E402

DECL = ROOT / "examples/experimental_body_frame/w153_declaration.json"


def rand_pose(rng, n=None):
    rest = rng.normal(scale=0.12, size=(REL.J, 3))
    rest[0] = 0
    shape = (REL.J,) if n is None else (n, REL.J)
    loc = GEO.axis_angle(rng.normal(size=shape + (3,)), rng.uniform(5, 40, size=shape))
    return GEO.fk_rr(loc, rest)


def rot(axis, deg):
    return GEO.axis_angle(np.asarray(axis, float), deg)


# ---------------------------------------------------------------------------------------- contract basics ---
def test_skeleton_identity_matches_w152():
    assert REL.PARENTS == GEO.PARENTS
    assert len(REL.PAIRS) == 276 and len(REL.BONES) == 23 and len(REL.FLEX) == 9


def test_lr_pairs_and_regions():
    for a, b in REL.LR:
        assert REL.NAMES[a].startswith("left ") and REL.NAMES[b].startswith("right ")
        assert REL.NAMES[a][5:] == REL.NAMES[b][6:]
        assert REL.PAIRS[REL.LR_IDX[REL.LR.index((a, b))]] == (a, b)
    joints = sorted(j for js in REL.REGION.values() for j in js)
    assert joints == list(range(REL.J))
    for r, js in REL.REGION.items():
        for j in js:
            if r.startswith("left"):
                assert REL.NAMES[j].startswith("left")
            if r.startswith("right"):
                assert REL.NAMES[j].startswith("right")


def test_camera_axes_and_signs():
    P = np.zeros((REL.J, 3))
    P[1] = [0.1, 0.0, 0.0]          # left hip to image-right (subject faces camera)
    P[2] = [-0.1, 0.0, 0.0]
    P[12] = [0.0, -0.5, 0.0]        # neck above pelvis (y down)
    P[15] = [0.0, -0.7, 0.3]        # head farther from the camera
    s = REL.static(P)
    k = REL.PAIRS.index((12, 15))
    assert s["depth"][k] < 0        # neck nearer than head -> z_12 - z_15 < 0
    assert s["v"][k] > 0            # neck below head
    k = REL.PAIRS.index((1, 2))
    assert s["h"][k] > 0 and abs(s["depth"][k]) < 1e-12
    R = REL.body_frame(P)
    assert np.allclose(R[:, 0], [1, 0, 0]) and np.allclose(R[:, 1], [0, -1, 0])
    assert np.allclose(R[:, 2], [0, 0, -1])   # subject faces the camera -> front points to -z


def test_relations_numerically_exact():
    rng = np.random.default_rng(1)
    P = rand_pose(rng)
    s = REL.static(P)
    for k, (i, j) in enumerate(REL.PAIRS):
        assert np.isclose(s["depth"][k], P[i, 2] - P[j, 2])
        assert np.isclose(s["h"][k], P[i, 0] - P[j, 0])
        assert np.isclose(s["v"][k], P[i, 1] - P[j, 1])
        assert np.isclose(s["dist"][k], np.linalg.norm(P[i] - P[j]) / REL.scale(P))
    v1, v2 = P[1] - P[4], P[7] - P[4]
    assert np.isclose(s["flex"][0], np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2))))
    assert np.allclose(np.linalg.norm(s["bone_dir"], axis=-1), 1)


def test_body_relative_invariant_camera_relative_not():
    rng = np.random.default_rng(2)
    P = rand_pose(rng)
    Q = P @ rot([0.3, 1, 0.2], 70).T
    a, b = REL.static(P), REL.static(Q)
    for k in ("bone_dir", "front", "flex", "dist"):
        assert np.allclose(a[k], b[k], atol=1e-9)
    assert not np.allclose(a["depth"], b["depth"])


def test_binary_bands():
    s = {"depth": np.array([0.04, -0.06, 0.2]), "h": np.array([0.02, 0.05, -0.1]), "v": np.array([0.0, 0.031, -0.031]),
         "front": np.array([0.2, 0.3, -0.9])}
    bt = REL.binary_targets(s)
    assert bt["depth"][1].tolist() == [False, True, True] and bt["depth"][0].tolist() == [True, False, True]
    assert bt["h"][1].tolist() == [False, True, True]
    assert bt["front"][1].tolist() == [False, True, True]


def test_project_crop_centre():
    K = np.array([[1000.0, 0, 500], [0, 1000, 400], [0, 0, 1]])
    bbox = np.array([500.0, 400.0, 2.0])
    jcv = np.array([[[0.0, 0.0, 5.0], [0.5, 0.0, 5.0]]])
    uv = REL.project_crop(jcv, K, bbox[None])
    assert np.allclose(uv[0, 0], 0) and np.isclose(uv[0, 1, 0], 100 / 200)


# --------------------------------------------------------------------------------------------- temporal ---
def test_temporal_reversal_and_duplicate():
    rng = np.random.default_rng(3)
    Pa, Pb = rand_pose(rng, 5), rand_pose(rng, 5)
    f, r = REL.temporal(Pa, Pb), REL.temporal(Pb, Pa)
    assert np.allclose(f["dchange"], -r["dchange"]) and np.allclose(f["flexchange"], -r["flexchange"])
    mv = f["motion"] >= 0
    assert np.array_equal(r["motion"][mv], f["motion"][mv] ^ 1)
    d = REL.temporal(Pa, Pa)
    assert np.allclose(d["dchange"], 0) and (d["motion"] == -1).all()


def test_camera_motion_is_not_body_motion():
    rng = np.random.default_rng(4)
    P = rand_pose(rng)
    Q = P @ rot([0, 1, 0], 40).T          # same body, camera rotated
    t = REL.temporal(P, Q)
    assert (t["motion"] == -1).all() and np.allclose(t["dchange"], 0, atol=1e-12)


def test_motion_direction_class():
    P = np.zeros((REL.J, 3))
    P[1], P[2], P[12] = [0.1, 0, 0], [-0.1, 0, 0], [0, -0.5, 0]
    P[3:, :] += 0.0
    P[20] = [0.3, -0.3, 0.0]
    Q = P.copy()
    Q[20] += [0.05, 0, 0]                   # subject-left (+x body) by 5 cm
    t = REL.temporal(P, Q)
    assert t["motion"][19] == 0 and (np.delete(t["motion"], 19) == -1).all()
    Q = P.copy()
    Q[20] += [0, 0, -0.05]                  # towards the camera = body front (subject faces camera)
    assert REL.temporal(P, Q)["motion"][19] == 4


# ------------------------------------------------------------------------------- counterfactual hypotheses ---
def test_depth_flip_preserves_2d_and_lengths():
    rng = np.random.default_rng(5)
    P = rand_pose(rng)
    for r in (16, 17, 1, 2):
        Q = REL.depth_flip_limb(P, r)
        assert np.allclose(P[:, :2], Q[:, :2])
        for k, p in REL.BONES:
            assert np.isclose(np.linalg.norm(P[k] - P[p]), np.linalg.norm(Q[k] - Q[p]))
        desc = [k for k in range(REL.J) if REL._is_desc(k, r)]
        assert desc and all(not REL._is_desc(k, r) for k in range(REL.J) if k not in desc)


def test_flip_choice_maximises_changed_depth():
    rng = np.random.default_rng(6)
    P = rand_pose(rng, 4)
    Q = AN.flip_choice(P)
    gy, gm = REL.binary_targets(REL.static(P))["depth"]
    best = []
    for r in (16, 17, 1, 2):
        qy, qm = REL.binary_targets(REL.static(REL.depth_flip_limb(P, r)))["depth"]
        best.append(((gy != qy) & (gm | qm)).sum(1))
    qy, qm = REL.binary_targets(REL.static(Q))["depth"]
    assert np.array_equal(((gy != qy) & (gm | qm)).sum(1), np.max(best, 0))


def test_pose_score_oracle_prefers_truth():
    rng = np.random.default_rng(7)
    P = rand_pose(rng, 6)
    sg, m = AN.signs(P)
    L = np.where(m, np.where(sg, 4.6, -4.6), 0.0)
    for Q in (AN.flip_choice(P), P * np.array([1.0, -1.0, 1.0]), rand_pose(rng, 6)):
        qs, qm = AN.signs(Q)
        M = m | qm
        assert (AN.score(L, sg, M) > AN.score(L, qs, M)).all()


# ----------------------------------------------------------------------------------------- analysis math ---
def test_balanced_accuracy_and_bootstrap():
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [1, 1], [0, 0]] * 5, bool)
    m = np.ones_like(y)
    pp = y.copy()
    pp[0, 0] = False
    si = np.repeat([0, 1], 15)
    C = AN.conf_counts(pp, y, m, si, 2)
    b, n = AN.ba_of(C.sum(0))
    tpr0 = 14 / 15
    assert n == 2 and np.isclose(b, ((tpr0 + 1) / 2 + 1) / 2)
    r, _ = AN.boot_ba(C, AN.boot_pick(2, np.random.default_rng(0)), np.array([True, True]))
    assert r["lo"] <= r["value"] <= r["hi"]


def test_hist_auc_matches_exact():
    rng = np.random.default_rng(8)
    pos, neg = rng.uniform(size=300) ** 0.5, rng.uniform(size=400)
    exact = (pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()
    b = 4000
    Hp = np.bincount((pos * b).astype(int), minlength=b).astype(float)
    Hn = np.bincount((neg * b).astype(int), minlength=b).astype(float)
    assert abs(AN.hist_auc(Hp, Hn) - exact) < 2e-3


def test_constant_model_cannot_beat_half_on_reversal_pool():
    rng = np.random.default_rng(9)
    v = rng.normal(size=(50, 10))
    y = np.concatenate([v > 0, -v > 0])
    m = np.ones_like(y)
    pred = np.concatenate([rng.normal(size=(50, 10))] * 2) > 0      # order-blind
    assert np.isclose((pred == y).mean(), 0.5)
    si = np.zeros(100, int)
    b, _ = AN.ba_of(AN.conf_counts(pred, y, m, si, 1)[0])
    assert np.isclose(b, 0.5)


# ---------------------------------------------------------------------------------- source-only contract ---
def test_model_inputs_are_source_only():
    src = (ROOT / "scripts/w153_model.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    fn = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    keys = set(re.findall(r'z\["(\w+)"\]', ast.get_source_segment(src, fn["load_feats"])))
    assert keys <= {"t", "vis", "hid"}
    cache_src = ast.get_source_segment(src, fn["cmd_cache"])
    assert 'ar["crop"]' in cache_src and "ref_rr" not in cache_src and "wham" not in cache_src
    lora_src = ast.get_source_segment(src, fn["cmd_lora"])
    assert re.search(r'batch_forward\(.*\)', lora_src)
    fwd = ast.get_source_segment(src, fn["cmd_lora"]).split("def batch_forward")[1].split("def labels")[0]
    assert '["crop"]' in fwd and "ref_rr" not in fwd and "uv" not in fwd
    texts = re.findall(r'TEXT_(?:STATIC|TEMPORAL) = (.+)', src)
    assert texts and not any(re.search(r"\d", t.split("+")[0]) for t in texts)


def test_prompt_lists_joint_names_only():
    torch = pytest.importorskip("torch")  # noqa: F841
    import w153_model as M
    assert not any(ch.isdigit() for ch in M.TEXT_STATIC + M.TEXT_TEMPORAL)
    assert M.TEXT_STATIC.count(M.REF1) == 24 and M.TEXT_TEMPORAL.count(M.REF1) == 24
    for n in REL.NAMES:
        assert f"{M.REF0}{n}{M.REF1}" in M.TEXT_STATIC


def test_label_batch_matches_contract():
    torch = pytest.importorskip("torch")
    import w153_model as M
    rng = np.random.default_rng(10)
    Pa, Pb = rand_pose(rng, 3), rand_pose(rng, 3)
    y = M.label_batch(Pa, np.zeros((3, 24, 2)), Pb, device="cpu")
    bt = REL.binary_targets(REL.static(Pa), REL.temporal(Pa, Pb))
    for k, (lab, msk) in bt.items():
        assert np.array_equal(y[k + "_y"].numpy().astype(bool), lab) and np.array_equal(y[k + "_m"].numpy().astype(bool), msk)
    assert torch.equal(y["motion_y"], torch.as_tensor(REL.temporal(Pa, Pb)["motion"]))


def test_readout_shapes_and_shared_contract():
    torch = pytest.importorskip("torch")
    import w153_model as M
    c, b = M.ReadC(True, h=32), M.ReadB(True, h=32)
    oc, ob = c(torch.randn(2, 24, 32)), b(torch.randn(2, 128, 32))
    assert set(oc) == set(ob)
    assert oc["depth"].shape == (2, 276) and oc["bone_dir"].shape == (2, 23, 3) and oc["motion"].shape == (2, 23, 6)


# ------------------------------------------------------------------------------------ train / eval split ---
def test_sample_rules():
    import w153_data as WD
    sv = np.ones(200, bool)
    sv[50:60] = False
    st, tt = WD.plan_samples({"role": "HIST_DEV"}, {"sample_valid": sv})
    assert tt == [] and st == np.where(sv)[0][::2].tolist()
    st, tt = WD.plan_samples({"role": "TRAIN_ADAPT"}, {"sample_valid": sv})
    full = [t for t in np.where(sv)[0] if t + REL.DELTA_T < 200 and sv[t + REL.DELTA_T]]
    assert tt == full[::2] and all(sv[t] and sv[t + REL.DELTA_T] for t in tt)
    st, tt = WD.plan_samples({"role": "EVAL_FRESH"}, {"sample_valid": sv})
    assert tt == full
    for t in st:
        f = WD.far(st, t)
        assert f is None or abs(f - t) >= 45


def test_integrity_detects_overlap(tmp_path):
    class Stub:
        plan = [{"role": "TRAIN_ADAPT", "sequence": "a", "pair": "p1", "static": [], "temporal": []},
                {"role": "EVAL_FRESH", "sequence": "a", "pair": "p2", "static": [], "temporal": []}]

    class Args:
        pred = str(tmp_path)
        cache = None
    r = AN.integrity(Stub(), Args())
    assert not r["no_overlap"] and r["sequence_overlap"]["EVAL_FRESH&TRAIN_ADAPT"] == ["a"]


def test_declaration_frozen_fields():
    d = json.loads(DECL.read_text(encoding="utf-8"))
    assert d["budget"]["gpu_seconds_ceiling"] == 7200
    assert "EVAL_FRESH" in d["hypotheses_scoring_population"]
    for h in ("H1_anatomical_grounding", "H2_whole_body_3d", "H3_temporal_motion", "H4_vlm_and_adaptation", "H5_complementarity_to_wham", "H6_pose_consistency"):
        assert h in d["hypotheses"]
    assert d["machine"]["gpu"].startswith("vislab70") and "3080 Ti" in d["machine"]["gpu"]
