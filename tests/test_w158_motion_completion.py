"""W158 Conditional Motion Completion: focused contract tests (no data, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import w157_semantics as S  # noqa: E402
import w158_core as C  # noqa: E402
import w158_data as D  # noqa: E402
import w158_eval as E  # noqa: E402

T = C.torch_parts()


def _pose(n=1, seed=0):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n, C.J, 3)) * 0.2
    return P - P[:, :1]


# ------------------------------------------------------------------------------------------ skeleton ---
def test_skeleton_contract_matches_w157_and_amass_adapter():
    assert all(C.PARENT[j] < j for j in range(1, C.J))
    for k, (name, joints) in enumerate(S.LIMBS.items()):
        assert C.LIMB_JOINTS4[k] == joints
        assert C.LIMB_BONES[k] == joints[1:]
    from pose.amass_adapter import _SMPL  # existing AMASS corpus mapping
    assert tuple(_SMPL[n] for n in S.J17) == S.SMPL24_TO_17
    P = torch.as_tensor(_pose(4), dtype=torch.float32)
    assert torch.allclose(T["from_bones"](T["to_bones"](P)), P, atol=1e-6)


def test_coordinate_conversions():
    canon = np.array([[0.1, 0.2, 0.3]])
    assert np.allclose(D.cv_from_canon(canon), [[0.1, -0.3, 0.2]])
    zup = np.array([[[0, 0, 0.0], [0, 0, 1.0]]])          # second point 1 m above
    cv = D.zup_to_cv(zup)
    assert cv[0, 1, 1] < cv[0, 0, 1]                          # above = smaller y (y down)


def test_smplh_fk_zero_pose_is_rest():
    r = np.zeros((2, 3))
    assert np.allclose(D._rodrigues(r), np.eye(3))
    ax = np.array([[0, 0, np.pi / 2]])
    assert np.allclose(D._rodrigues(ax)[0] @ [1, 0, 0], [0, 1, 0], atol=1e-9)


# ------------------------------------------------------------------------------------------ temporal ---
def test_windows_centre_presence_and_time():
    t = np.array([0, 0.1, 0.2, 0.3, 5.0, 5.1])
    idx, ok, tau = C.windows(t)
    assert idx.shape == (6, C.L_WIN) and (idx[:, C.CENTRE] == np.arange(6)).all()
    assert ok[:, C.CENTRE].all() and (tau[:, C.CENTRE] == 0).all()
    assert not ok[0, :C.CENTRE].any()                          # before the start
    assert not ok[3, C.CENTRE + 1]                             # 4.7 s gap > CONTEXT_MAX_S
    assert (np.abs(tau[ok]) <= C.CONTEXT_MAX_S).all()


def test_velocity_accel_use_real_time_and_skip_gaps():
    t = np.array([0, 1 / 6, 2 / 6, 3 / 6, 2.0])
    G = np.zeros((5, C.J, 3))
    Y = G.copy()
    Y[:, 13, 0] = np.array([0, 1, 2, 3, 4]) * 0.01            # 1 cm per row
    v, ok = C.velocity_err(Y, G, t, 1 / 6)
    assert ok.tolist() == [True, True, True, False]
    assert np.allclose(v, 1000 * 0.01 * 6 / C.J)
    a, tri = C.accel_err(Y, G, t, 1 / 6)
    assert np.allclose(a, 0) and tri.sum() == 2


def test_val_split_rule():
    seqs = [f"s{i:02d}" for i in range(12)]
    vs = D.val_split(seqs[::-1])
    assert [q for q in sorted(vs) if vs[q] == "VAL_SELECT"] == ["s01", "s05", "s09"]


# ----------------------------------------------------------------------------- model / output contract ---
def test_identity_at_init_root_relative_and_eval_determinism():
    net = T["Completer"](feat_dim=8)
    n = 20
    X = _pose(n).astype(np.float32)
    t = np.arange(n) / 10
    Y1 = C.predict_track(net, X, np.ones((n, C.J)), np.zeros((n, C.J)), t)
    assert np.abs(Y1 - X).max() < 1e-6
    torch.nn.init.normal_(net.head.weight, std=0.05)
    Y1 = C.predict_track(net, X, np.ones((n, C.J)), np.zeros((n, C.J)), t)
    Y2 = C.predict_track(net, X, np.ones((n, C.J)), np.zeros((n, C.J)), t)
    assert np.array_equal(Y1, Y2) and np.abs(Y1[:, 0]).max() < 1e-6
    assert not net.training


def test_gradient_reaches_core_and_feature_projection():
    net = T["Completer"](feat_dim=8)
    B, L = 3, C.L_WIN
    x = torch.as_tensor(_pose(B * L).reshape(B, L, C.J, 3), dtype=torch.float32)
    pres = torch.ones(B, L, dtype=torch.bool)
    fp = pres.clone()
    emb = net.feat.embed(torch.randn(B * L, 5, 8)).reshape(B, L, -1)
    y = net(x, torch.ones(B, L, C.J), torch.zeros(B, L, C.J), torch.zeros(B, L), pres, emb, fp)
    T["loss_fn"](y, x + 0.01, pres)[0].backward()
    assert net.head.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(net.head.weight, std=0.05)
    net.zero_grad()
    y = net(x, torch.ones(B, L, C.J), torch.zeros(B, L, C.J), torch.zeros(B, L), pres,
            net.feat.embed(torch.randn(B * L, 5, 8)).reshape(B, L, -1), fp)
    T["loss_fn"](y, x + 0.01, pres)[0].backward()
    assert net.feat.lin.weight.grad.abs().sum() > 0


def test_pretrained_state_loads_into_feature_model_only_feat_missing():
    base = T["Completer"]()
    feat = T["Completer"](feat_dim=8)
    missing, unexpected = feat.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("feat.") for k in missing)


def test_corruption_preserves_clean_windows_and_moves_only_limbs():
    g = torch.Generator().manual_seed(1)
    B, L = 64, C.L_WIN
    G = torch.as_tensor(_pose(B * L, 3).reshape(B, L, C.J, 3), dtype=torch.float32)
    pres = torch.ones(B, L, dtype=torch.bool)
    conf, known = torch.ones(B, L, C.J), torch.zeros(B, L, C.J)
    Xc, ev_c = T["corrupt"](G, pres, conf, known, g, p_clean=1.0)
    assert not ev_c.any()
    assert (Xc - G).norm(dim=-1).mean() < 0.006                # jitter only (sigma <= 4 mm)
    X, ev = T["corrupt"](G, pres, conf, known, g, p_clean=0.0)
    assert ev.any()
    moved = set(np.where(ev.any(0).any(0).numpy())[0].tolist())
    assert moved <= {2, 3, 5, 6, 12, 13, 15, 16}
    assert torch.allclose(X[..., 0, :], torch.zeros_like(X[..., 0, :]))


def test_counterfactual_modes():
    net = T["Completer"](feat_dim=8)
    torch.nn.init.normal_(net.head.weight, std=0.05)
    n = 24
    X = _pose(n, 5).astype(np.float32)
    t = np.arange(n) / 6
    c, k = np.ones((n, C.J)), np.zeros((n, C.J))
    normal = C.predict_track(net, X, c, k, t)
    co = C.predict_track(net, X, c, k, t, mode="centre_only")
    single = np.stack([C.predict_track(net, X[i:i + 1], c[i:i + 1], k[i:i + 1], t[i:i + 1])[0] for i in range(n)])
    assert np.allclose(co, single, atol=1e-5) and not np.allclose(co, normal)
    f = np.random.default_rng(0).normal(size=(n, 5, 8)).astype(np.float16)
    off = C.predict_track(net, X, c, k, t, f, np.zeros(n, bool))
    assert np.allclose(off, normal, atol=1e-6)                 # removed features == the learned null path
    on = C.predict_track(net, X, c, k, t, f, np.ones(n, bool))
    assert not np.allclose(on, normal)


# ----------------------------------------------------------------------------------- evaluation contract ---
def test_before_after_correction_and_bootstrap():
    lim0 = np.array([[40.0, 10, 10, 10], [35, 10, 12, 50]])
    lim = np.array([[20.0, 10, 40, 10], [36, 9, 12, 20]])
    cls = np.array([["B", "A", "A", "A"], ["B", "A", "A", "C"]])
    keys = np.empty((2, 4), object)
    for r in range(2):
        for j in range(4):
            keys[r, j] = ("P_H", "g", j)
    times = np.array([[0.0] * 4, [0.2] * 4])
    out = E.correction(cls, lim0, lim, np.array(["s", "s"]), keys, times)
    e = out["erroneous_units"]
    assert e["units"] == 3 and np.isclose(e["fixed_lt30"], 2 / 3)
    n = out["normal_units"]
    assert n["units"] == 5 and np.isclose(n["new_major_ge30"], 1 / 5)
    assert out["episodes"]["n"] == 2                           # unit 0 rows 0.2 s apart = one episode; unit 3 another
    b = E.boot_diff(np.array(["a", "a", "b"]), np.array([1.0, 1.0, 1.0]), np.array([2.0, 2.0, 2.0]), n=50)
    assert b["diff"] == -1.0 and b["ci95"] == [-1.0, -1.0]


def test_smoothing_baseline_and_selection_rule():
    n = 30
    X = np.repeat(_pose(1), n, 0)
    t = np.arange(n) / 10
    assert np.allclose(C.gauss_smooth(X, t, 0.2), X)          # a static pose is unchanged
    assert np.array_equal(C.gauss_smooth(X, t, 0.0), X)
    assert C.choose_step({0: 50.0, 500: 49.0, 1000: 49.0}) == 500
    w = C.conf_weight(np.array([[0.0, 0.5]]), np.array([[1.0, 0.0]]))
    assert np.allclose(w, [[0.1, 1.0]])


def test_pa_mpjpe_invariant_to_similarity():
    P = _pose(3, 7)
    R = D._rodrigues(np.array([0.3, -0.2, 0.5]))
    Y = 1.3 * P @ R.T + 0.1
    assert C.pa_mpjpe(Y, P).max() < 1e-9
