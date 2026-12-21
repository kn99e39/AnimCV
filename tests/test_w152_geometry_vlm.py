"""W152 tests: geometry contract, discrepancy algebra, token/identity/gradient contracts of the experimental
Geometry-aware Motion VLM and its controls, evaluation conditions and analysis arithmetic.

Everything here is synthetic (random rotations, hand-made rest offsets); no body model, dataset or prediction is read.
The frozen Qwen3-VL itself is exercised only on the authorised GPU (``w152_model stage0``); here a small stand-in with
the same interface checks the wiring (placeholder injection, query-only readout, gradient path).  Tests that read the
private W152 run tree skip when it is absent and are reported as SKIPPED, never as PASS.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import w152_geometry as GEO  # noqa: E402
from hmr_native.rotation import rotvec_to_matrix  # noqa: E402
from hmr_native.skeleton import SMPL24, fk_positions, globals_from_locals  # noqa: E402

torch = pytest.importorskip("torch")
import w152_analyze as AN  # noqa: E402
import w152_model as M  # noqa: E402

DECL = ROOT / "examples/experimental_body_frame/w152_declaration.json"
RESULT = ROOT / "examples/experimental_body_frame/w152_result.json"


def rand_window(rng, scale=0.4):
    L = rotvec_to_matrix(rng.normal(scale=scale, size=(GEO.WINDOW, GEO.J, 3)))
    rest = rng.normal(scale=0.1, size=(GEO.J, 3))
    rest[0] = 0
    return L, rest


# ------------------------------------------------------------------------------------------ geometry contract ---
def test_skeleton_identity_and_supervision_split():
    assert GEO.PARENTS == SMPL24.parents
    assert set(GEO.SUPERVISED) | set(GEO.UNSUPPORTED) == set(range(24))
    assert not set(GEO.SUPERVISED) & set(GEO.UNSUPPORTED)
    assert set(GEO.UNSUPPORTED) == {10, 11, 22, 23}  # toes and hands: reference-unsupported leaf DOFs
    assert sorted(j for r in GEO.REGIONS.values() for j in r) == sorted(GEO.SUPERVISED)


def test_fk_matches_hmr_native():
    rng = np.random.default_rng(1)
    L, rest = rand_window(rng)
    G = globals_from_locals(SMPL24.parents, L[:, 0], L[:, 1:])
    P = fk_positions(SMPL24.parents, G, np.broadcast_to(rest, (GEO.WINDOW, 24, 3)), np.zeros((GEO.WINDOW, 3)))
    assert np.abs(P - GEO.fk_rr(L, rest)).max() < 1e-12
    assert np.abs(GEO.globals_(L) - G).max() < 1e-12


def test_tokens_preserve_information_and_layout():
    rng = np.random.default_rng(2)
    L, rest = rand_window(rng)
    ok = np.ones(GEO.WINDOW)
    ok[0] = 0
    rep = GEO.contract_check(L, rest, ok)
    assert rep["pass"], rep
    jt, gt = GEO.tokens(L, rest, ok)
    assert jt.shape == (24, GEO.F_JOINT) and gt.shape == (GEO.F_GLOBAL,)
    R, P, f, r = GEO.decode_tokens(jt)
    assert np.abs(P[:, 0]).max() == 0          # pelvis at the origin: root-relative only
    assert np.isclose(gt[-1], GEO.body_scale(rest))
    # centre-frame root increment is the identity
    inc = gt[: GEO.WINDOW * 7].reshape(GEO.WINDOW, 7)[GEO.HALF, :6]
    assert np.allclose(inc, [1, 0, 0, 0, 1, 0], atol=1e-6)


def test_no_translation_input():
    """Tokens are a function of rotations + rest offsets only; there is no translation argument to supply."""
    import inspect
    assert list(inspect.signature(GEO.tokens).parameters) == ["local_win", "rest_c", "ok"]
    rng = np.random.default_rng(3)
    L, rest = rand_window(rng)
    a, _ = GEO.tokens(L, rest, np.ones(GEO.WINDOW))
    b, _ = GEO.tokens(L.copy(), rest.copy(), np.ones(GEO.WINDOW))
    assert np.array_equal(a, b)


def test_6d_roundtrip_and_so3():
    rng = np.random.default_rng(4)
    R = rotvec_to_matrix(rng.normal(size=(100, 3)))
    assert np.abs(GEO.from6d(GEO.to6d(R)) - R).max() < 1e-12
    X = GEO.from6d(rng.normal(size=(100, 6)))
    assert np.abs(X @ np.swapaxes(X, -1, -2) - np.eye(3)).max() < 1e-12
    assert np.allclose(np.linalg.det(X), 1)


def test_delta_algebra_and_unsupported_joints_untouched():
    rng = np.random.default_rng(5)
    R_in = rotvec_to_matrix(rng.normal(size=(7, 24, 3)))
    R_ref = rotvec_to_matrix(rng.normal(size=(7, 24, 3)))
    D = GEO.delta(R_in, R_ref)
    Rc = GEO.apply_delta(R_in, D)
    assert np.abs(Rc[:, list(GEO.SUPERVISED)] - R_ref[:, list(GEO.SUPERVISED)]).max() < 1e-12
    assert np.array_equal(Rc[:, list(GEO.UNSUPPORTED)], R_in[:, list(GEO.UNSUPPORTED)])
    assert np.abs(Rc @ np.swapaxes(Rc, -1, -2) - np.eye(3)).max() < 1e-12


def test_synthetic_perturbation_is_known_and_flagged():
    rng = np.random.default_rng(6)
    L, _ = rand_window(rng)
    Lp, D, joints = GEO.perturb(L, rng, k=2)
    assert len(joints) == 2 and set(joints) <= set(GEO.SUPERVISED)
    assert np.abs(GEO.apply_delta(Lp, D) - L).max() < 1e-12
    other = [j for j in range(24) if j not in joints]
    assert np.array_equal(Lp[:, other], L[:, other])
    ang = GEO.angle_deg(D[joints])
    assert ((ang >= 15 - 1e-9) & (ang <= 60 + 1e-9)).all()
    Lz, Dz, jz = GEO.perturb(L, rng, k=0)
    assert jz == [] and np.array_equal(Lz, L) and np.allclose(Dz, np.eye(3))


def test_window_index_identity_and_edges():
    valid = np.array([1, 1, 0, 1, 1, 1, 1, 1], bool)
    idx, ok = GEO.window_index(1, valid)
    assert idx[GEO.HALF] == 1 and ok[GEO.HALF] == 1
    assert ok.tolist() == [0, 0, 0, 1, 1, 0, 1, 1, 1]
    assert all(valid[i] for i in idx)
    with pytest.raises(ValueError):
        GEO.window_index(2, valid)


# ---------------------------------------------------------------------------------------- torch-side contract ---
def test_torch_geometry_matches_numpy():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(5, 24, 6))
    assert np.abs(M.from6d_t(torch.tensor(x)).numpy() - GEO.from6d(x)).max() < 1e-10
    L = rotvec_to_matrix(rng.normal(size=(5, 24, 3)))
    rest = rng.normal(scale=0.1, size=(5, 24, 3))
    assert np.abs(M.fk_t(torch.tensor(L), torch.tensor(rest)).numpy() - GEO.fk_rr(L, rest)).max() < 1e-10


def batch(rng, n=4):
    items = M.dummy_items(n, np.zeros((256, 256, 3), np.uint8), rng)
    return M.collate(items, "cpu")


def test_identity_initialisation_equals_frozen_hypothesis():
    torch.manual_seed(0)
    net = M.Net("B")
    o = net(batch(np.random.default_rng(8)))
    Dp = M.from6d_t(o["delta6"])
    assert torch.allclose(Dp, torch.eye(3).expand_as(Dp), atol=1e-6)


def test_joint_identity_is_explicit():
    torch.manual_seed(0)
    enc = M.GeometryEncoder()
    b = batch(np.random.default_rng(9))
    same = b["jt"][:, :1].expand(-1, 24, -1).contiguous()        # identical content in every joint slot
    z = enc(same, b["gt"])
    assert (z[:, 0] - z[:, 5]).abs().max() > 1e-3                   # identity/parent embeddings still separate them


def test_controls_gradient_path_and_param_budget():
    torch.manual_seed(0)
    b = batch(np.random.default_rng(10))
    for kind in ("B", "C"):
        net = M.Net(kind)
        loss, parts = M.loss_fn(net(b), b)
        loss.backward()
        assert all(p.grad is not None for p in net.parameters() if p.requires_grad)
        assert np.isfinite(list(parts.values())).all()
    nb, nc = M.n_params(M.Net("B")), M.n_params(M.Net("C"))
    assert 0 < nc - nb < 400_000


class FakeFrozen:
    """Stand-in with the Frozen interface: a fixed random 'LLM' mixing image and placeholder embeddings."""

    hidden, text_rms = 64, 0.7

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.W = torch.randn(64, 64, generator=g) / 8
        self.calls = []

    def __call__(self, geo, qry, crops):
        img = torch.tensor(np.stack([np.asarray(c, np.float32).mean() for c in crops]))[:, None, None] / 255
        self.calls.append((geo.shape, qry.shape))
        ctx = geo.mean(1, keepdim=True)
        return torch.tanh((qry + ctx + img) @ self.W), None


def test_candidate_readout_sees_only_query_hidden_states():
    torch.manual_seed(0)
    fz = FakeFrozen()
    net = M.Net("D", fz)
    assert "frozen" not in dict(net.named_modules()) and all("frozen" not in k for k in net.state_dict())
    b = batch(np.random.default_rng(11))
    o = net(b, return_hidden=True)
    assert fz.calls[-1] == ((4, M.N_TOK, 64), (4, M.N_TOK, 64))
    # projected tokens carry the declared RMS
    geo, qry = net.proj(net.enc(b["jt"], b["gt"]))
    assert torch.allclose(geo.pow(2).mean(-1).sqrt(), torch.full(geo.shape[:2], 0.7), atol=1e-3)
    # the readout is a function of the hidden states alone
    o2 = net.read(o["hidden"])
    assert torch.equal(o2["delta6"], o["delta6"])
    loss, _ = M.loss_fn(o, b)
    loss.backward()
    for mod in (net.enc, net.proj, net.read):
        assert sum(float(p.grad.abs().sum()) for p in mod.parameters() if p.grad is not None) > 0
    # source dependence through the stand-in
    b2 = dict(b)
    b2["crop"] = [np.full((256, 256, 3), 255, np.uint8)] * 4
    assert not torch.allclose(net(b2)["pos"], net(b)["pos"])   # delta head is zero-initialised (identity)


def test_loss_zero_at_perfect_correction():
    rng = np.random.default_rng(12)
    b = batch(rng)
    o = {"delta6": torch.tensor(GEO.to6d(b["delta"].numpy()), dtype=torch.float32), "pos": b["pos_in"], "rot6": b["R_in_c6"],
         "depth": torch.where(b["pos_in"][..., 2] > 0, 50.0, -50.0)}
    _, parts = M.loss_fn(o, b)
    assert parts["rot"] < 1e-10 and parts["fk_m"] < 1e-6 and parts["pos_m"] == 0 and parts["r6"] == 0


# ------------------------------------------------------------------------------------- evaluation conditions ---
def fake_pairs(rng):
    P = M.Pairs.__new__(M.Pairs)
    P.meta, P.arr = [], []
    for s in range(3):
        T = 150
        L = rotvec_to_matrix(rng.normal(scale=0.3, size=(T, 24, 3)))
        R = rotvec_to_matrix(rng.normal(scale=0.3, size=(T, 24, 3)))
        rest = np.broadcast_to(rng.normal(scale=0.1, size=(24, 3)), (T, 24, 3)).copy()
        ones = np.ones(T, bool)
        P.meta.append({"pair": f"p{s}", "sequence": f"seq{s % 2 if s < 2 else 9}", "samples": T})
        P.arr.append({"wham_local": L, "wham_rest": rest, "ref_local": R, "ref_rest": rest, "ref_rr": GEO.fk_rr(R, rest), "wham_present": ones,
                      "ref_valid": ones, "assoc": ones, "sample_valid": ones, "crop": np.zeros((T, 256, 256, 3), np.uint8),
                      "crop_inside": np.ones(T), "hmr_feat": np.zeros((T, 1024), np.float16), "kp2d": np.ones((T, 17, 3), np.float32),
                      "native_frame": np.arange(T)})
    P.samples = [(i, t) for i in range(3) for t in range(150)]
    return P


def test_counterfactual_conditions_are_well_formed():
    P = fake_pairs(np.random.default_rng(13))
    C = M.conditions(P, "D", "EVAL_FRESH")
    assert len(C["matched"]) == len(P.samples) and len(C["synthetic"]) == len(P.samples)
    assert all(abs(c["src"][1] - c["t"]) >= 45 and c["src"][0] == c["i"] for c in C["swap_source_same_seq"])
    assert all(P.meta[c["src"][0]]["sequence"] != P.meta[c["i"]]["sequence"] for c in C["swap_source_other_seq"])
    assert all(abs(c["g"] - c["t"]) >= 45 for c in C["swap_geometry"])
    assert "swap_source_same_seq" not in M.conditions(P, "B", "EVAL_FRESH")     # B never sees a source
    it1 = M.make(P, C["synthetic"][5])
    it2 = M.make(P, C["synthetic"][5])
    assert np.array_equal(it1["jt"], it2["jt"]) and it1["perturbed"] == it2["perturbed"]   # seeded, reproducible
    it = M.make(P, C["correct_hypothesis"][0])
    assert np.abs(it["delta"] - np.eye(3)).max() < 1e-12
    nt = M.make(P, C["no_temporal"][0])
    _, _, f, _ = GEO.decode_tokens(nt["jt"])
    assert f[:, 0].tolist() == np.eye(GEO.WINDOW)[GEO.HALF].tolist()


def test_analysis_identity_and_oracle():
    rng = np.random.default_rng(14)
    P = fake_pairs(rng)
    D = AN.Data.__new__(AN.Data)
    D.meta, D.arr, D.names = P.meta, P.arr, [m["pair"] for m in P.meta]
    pred = {"pair": np.array([0, 1, 2]), "t": np.array([3, 4, 5]), "R_in": np.stack([P.arr[i]["wham_local"][t] for i, t in ((0, 3), (1, 4), (2, 5))])}
    A = AN.per_sample(D, pred)
    O = AN.per_sample(D, pred, oracle=True)
    assert np.allclose(A["rot"], A["rot_in"]) and np.allclose(A["delta_deg"], 0, atol=1e-5)
    assert O["rot"].max() < 1e-4 and O["mpjpe_pose_mm"].max() < 1e-6
    b = AN.boot(np.arange(10.0), np.array(list("aabbccddee")), np.random.default_rng(0))
    assert b["lo"] <= b["mean"] <= b["hi"] and b["sequences"] == 5


# ----------------------------------------------------------------------------------- declaration / evidence ---
def _sha_lf(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_declaration_frozen_and_consistent():
    if not DECL.exists():
        pytest.skip("declaration not written")
    d = json.loads(DECL.read_text(encoding="utf-8"))
    assert d["controls"].keys() >= {"A", "B", "C", "D"}
    assert d["geometry_contract"]["supervised_joints"] == list(GEO.SUPERVISED)
    assert d["geometry_contract"]["unsupported_joints"] == list(GEO.UNSUPPORTED)
    assert d["budget"]["gpu_seconds_ceiling"] == 7200
    assert set(d["gates"]) == {"G1", "G2", "G3", "G4", "G5"}


def test_result_references_declaration():
    if not RESULT.exists():
        pytest.skip("result not written")
    r = json.loads(RESULT.read_text(encoding="utf-8"))
    assert r["declaration_sha256_lf"] == _sha_lf(DECL)
    assert r["budget"]["gpu_seconds_used"] <= 7200
    assert set(r["hypotheses"]) == {"H1", "H2", "H3", "H4"}
