"""W161 Stage-0 controls that run without server data (declaration tests_spec_10, partial; the data-dependent controls
run on vislab70 and are recorded in the W161 result)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w161_labels as L  # noqa: E402

torch = pytest.importorskip("torch")
from w161_model import RGM, CLS_HJ, CLS_RJ  # noqa: E402


# ------------------------------------------------------------------------------------- strata / disjointness -----
def test_strata_disjoint_and_complete():
    assert not set(C.TEST_U) & set(C.TEST_I)
    assert len(C.TEST_U) == 13 and len(C.TEST_I) == 11
    assert not set(C.VAL_FIT) & set(C.VAL_SELECT)
    assert len(C.VAL_FIT) + len(C.VAL_SELECT) == 12
    assert not (C.AMASS_TRAIN & C.AMASS_VALIDATION) and not (C.AMASS_TRAIN & C.AMASS_HOLDOUT) and not (C.AMASS_VALIDATION & C.AMASS_HOLDOUT)


# ------------------------------------------------------------------------------------------ keypoint mapping -----
def test_k35_mapping():
    assert C.K == 35 and len(C.KP_NAMES) == 35
    kp = np.zeros((2, 133, 2))
    sc = np.zeros((2, 133))
    kp[:, :, 0] = np.arange(133)
    sc[:] = 1.0
    xy, s = C.wholebody_to_k35(kp, sc)
    assert xy.shape == (2, 35, 2) and s.shape == (2, 35)
    assert xy[0, :23, 0].tolist() == list(range(23))                       # body 17 + feet 6
    assert xy[0, 23:29, 0].tolist() == [23 + i for i in (8, 30, 48, 54, 51, 57)]
    assert xy[0, 29, 0] == 91 and xy[0, 30, 0] == 100                      # left wrist, middle MCP
    assert np.isclose(xy[0, 31, 0], np.mean([91 + t for t in (4, 8, 12, 16, 20)]))
    assert xy[0, 32, 0] == 112 and xy[0, 33, 0] == 121
    assert np.isclose(xy[0, 34, 0], np.mean([112 + t for t in (4, 8, 12, 16, 20)]))


def test_relation_vocabulary_and_head_indices():
    assert len(C.CLASSES) == 14
    assert CLS_HJ[:7] == [20] * 7 and CLS_HJ[7:] == [21] * 7
    assert CLS_RJ[C.CLASSES.index("L:own_shoulder")] == 16 and CLS_RJ[C.CLASSES.index("R:own_shoulder")] == 17
    assert CLS_RJ[C.CLASSES.index("L:other_hand")] == 21 and CLS_RJ[C.CLASSES.index("R:other_hand")] == 20


# ------------------------------------------------------------------------------------------- label engine --------
def test_label_engine_contact_and_dwell():
    T = 200
    d = np.full(T, 0.5)
    d[50:52] = 0.01                       # 2-frame touch: below the 3-frame contact minimum
    d[100:104] = 0.02                     # 4-frame contact
    d[140:160] = 0.08                     # 20 frames within 10 cm, slow -> dwell
    d[130:140] = np.linspace(0.3, 0.09, 10)
    sp = np.zeros(T)
    sp[140:160] = 0.1
    a, c, p = L.labels_from_distance(d, sp)
    assert np.where(c)[0].tolist() == [100, 101, 102, 103]
    assert L.runs(a) == [(100, 104), (139, 160)]
    assert set(np.where(p == 1)[0]) >= set(range(130, 139))   # approach: monotone decrease before onset
    sp[140:160] = 1.0                     # fast relative motion: no dwell
    a, _, _ = L.labels_from_distance(d, sp)
    assert L.runs(a) == [(100, 104)]
    a, _, _ = L.labels_from_distance(d, np.zeros(T), scale=0.75)   # strict: 0.08 > 7.5 cm dwell radius except where < 7.5
    assert (100, 104) in L.runs(a)


def test_min_dist():
    rng = np.random.default_rng(1)
    A, B = rng.random((7, 9, 3)), rng.random((7, 5, 3))
    ref = np.linalg.norm(A[:, :, None] - B[:, None], axis=-1).min((1, 2))
    assert np.allclose(L.min_dist(A, B, chunk=3), ref)


# --------------------------------------------------------------------------------------- numerical validity ------
def test_rotations_and_fill():
    rng = np.random.default_rng(0)
    rv = rng.normal(size=(50, 3))
    rv = rv / np.linalg.norm(rv, axis=1, keepdims=True) * rng.uniform(0, 3.0, (50, 1))   # angles below pi
    R = C.rodrigues(rv)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-10)
    assert np.allclose(G.so3_log(R), rv, atol=1e-8)
    Rs = C.rodrigues(rng.normal(size=(12, 24, 3)) * 0.3)
    av = np.ones(12, bool)
    av[4:9] = False
    Fl = G.slerp_fill(Rs, av)
    assert np.allclose(Fl[av], Rs[av])
    assert np.allclose(Fl @ np.swapaxes(Fl, -1, -2), np.eye(3), atol=1e-8)


def test_fk_bone_lengths_fixed():
    rng = np.random.default_rng(2)
    J = rng.normal(size=(24, 3)) * 0.2
    R = C.rodrigues(rng.normal(size=(5, 24, 3)))
    P, _ = G.fk_local(R, J)
    for j in range(1, 24):
        p = C.PARENTS[j]
        assert np.allclose(np.linalg.norm(P[:, j] - P[:, p], axis=-1), np.linalg.norm(J[j] - J[p]))


def test_torch_geodesic_gradient_finite():
    R = torch.eye(3).repeat(4, 1, 1).requires_grad_(True)
    g = G.t_geodesic(R, torch.eye(3).repeat(4, 1, 1)).sum()
    g.backward()
    assert torch.isfinite(R.grad).all()


def test_occlusion_point_behind_torso():
    J = np.zeros((1, 24, 3))
    J[0, :, 2] = 5.0
    J[0, :, 0] = np.linspace(-1, 1, 24) * 3         # spread joints sideways so only the torso capsule sits on the axis
    J[0, 0] = [0, 0.2, 5.0]
    J[0, 3] = [0, -0.2, 5.0]
    X = np.zeros((1, 35, 3))
    X[0, :, 0] = -20.0                               # other points: rays far from every capsule
    X[0, :, 2] = 5.5
    X[0, 0] = [0, 0, 5.5]                            # nose point straight behind the pelvis-spine capsule
    occ = G.occluded(X, J)
    assert occ[0, 0] and not occ[0, 1:].any()


# ------------------------------------------------------------------------------------------- model --------------
def batch(B=2, T=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    R = G.t_rot6d_to_R(torch.randn(B, T, 24, 6, generator=g))
    b = {"init6d": G.t_R_to_6d(R), "initpos": torch.randn(B, T, 24, 3, generator=g) * 0.3, "avail": torch.ones(B, T),
         "ev": torch.randn(B, T, 35, G.N_EV_FEAT, generator=g), "time": torch.arange(T).float()[None].repeat(B, 1) / 30,
         "gt6d": G.t_R_to_6d(G.t_rot6d_to_R(torch.randn(B, T, 24, 6, generator=g))), "gtpos": torch.randn(B, T, 24, 3, generator=g) * 0.3,
         "gtlm": torch.randn(B, T, 4, 3, generator=g) * 0.3, "valid": torch.ones(B, T),
         "active": (torch.rand(B, T, 14, generator=g) < 0.2).float(), "phase": torch.randint(0, 4, (B, T, 14), generator=g),
         "hardneg": torch.zeros(B, T, 14), "vis": (torch.rand(B, T, 35, generator=g) < 0.8).float(),
         "jrest_init": torch.randn(B, 24, 3, generator=g) * 0.2, "lmv_init": torch.randn(B, 64, 3, generator=g) * 0.2,
         "lmw_init": torch.softmax(torch.randn(B, 64, 24, generator=g), -1), "jrest_gt": torch.randn(B, 24, 3, generator=g) * 0.2}
    return b


@pytest.mark.parametrize("arm", ["M0", "NOR", "FULL"])
def test_identity_at_init_and_gradient_flow(arm):
    import w161_train as TR
    torch.manual_seed(0)
    m = RGM(arm, d=64, L=2, H=4)
    b = batch()
    out = m(b, r_mode="pred") if arm == "FULL" else m(b)
    Rinit = G.t_rot6d_to_R(b["init6d"])
    assert torch.allclose(out["R"], Rinit, atol=1e-5)                    # zero-initialised residual head
    # one optimiser step so zero-initialised layers become non-zero, then every parameter must receive gradient
    opt = torch.optim.SGD(m.parameters(), lr=1e-2)
    for _ in range(2):
        out = m.forward_mixed(b) if arm == "FULL" else m(b)
        loss, _ = TR.total_loss(m, out, b)
        opt.zero_grad()
        loss.backward()
        opt.step()
    out = m.forward_mixed(b) if arm == "FULL" else m(b)
    loss, _ = TR.total_loss(m, out, b)
    opt.zero_grad()
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
    assert not missing, missing


def test_m0_ignores_evidence_and_full_uses_r():
    torch.manual_seed(0)
    b = batch()
    m0 = RGM("M0", d=64, L=2, H=4)
    with torch.no_grad():
        m0.out.weight.normal_(0, 0.1)
    o1 = m0(b)["R"]
    b2 = dict(b)
    b2["ev"] = torch.randn_like(b["ev"])
    assert torch.allclose(o1, m0(b2)["R"])                                # M0 has no evidence path
    full = RGM("FULL", d=64, L=2, H=4)
    with torch.no_grad():
        full.out.weight.normal_(0, 0.1)
        for lin in full.r_in.values():
            lin.weight.normal_(0, 0.1)
    rz = full(b, r_mode="zero")["R"]
    rg = full(b, r_mode="gt")["R"]
    assert not torch.allclose(rz, rg)                                     # R input reaches the output
    u1 = full(b, r_mode="zero")["pass_u"]["R"]
    u2 = full(b, r_mode="gt")["pass_u"]["R"]
    assert torch.allclose(u1, u2)                                         # pass U does not see R


# ------------------------------------------------------------------------------- evaluation helpers (CPU only) -----
def test_interp_max_gap_hold_rule():
    rng = np.random.default_rng(3)
    R = G.R_from_quat(np.tile(rng.normal(size=(1, 2, 4)), (40, 1, 1)) / 2.0)
    R[20:] = G.R_from_quat(np.tile(rng.normal(size=(1, 2, 4)), (20, 1, 1)) / 2.0)
    av = np.zeros(40, bool)
    av[[0, 10, 20, 39]] = True                     # gaps 10 (slerp), 10 (slerp), 19 (> 15: hold)
    F = G.slerp_fill(R, av, max_gap=15)
    assert np.allclose(F[21:39], R[20])            # held
    assert not np.allclose(F[15], R[10]) or np.allclose(R[10], R[20])
    F2 = G.slerp_fill(R, av)
    assert not np.allclose(F2[30], R[20]) or np.allclose(R[20], R[39])


def test_census_runs_and_held_mask():
    import w161_eval as EV
    e = np.full(40, 10.0)
    e[5:16] = 50.0
    e[9:11] = 20.0                                 # dip of 2 frames is allowed
    e[25:30] = 60.0                                # too short (< 10)
    assert EV.census_runs(e) == [(5, 15)]
    e[9:12] = 20.0                                 # dip of 3 frames splits the run -> both parts < 10
    assert EV.census_runs(e) == []
    av = np.zeros(60, bool)
    av[[5, 10, 40, 50]] = True
    h = EV.held_mask(av)
    assert h[:5].all() and not h[5:11].any() and h[11:40].all() and not h[40:51].any() and h[51:].all()


def test_pair_auc():
    import w161_eval as EV
    assert EV.pair_auc(np.array([0.9, 0.5]), np.array([0.1, 0.5])) == 0.75
    assert np.isnan(EV.pair_auc(np.zeros(0), np.zeros(0)))


def test_checkpointing_gives_identical_gradients():
    import w161_train as TR
    grads = []
    for ck in (False, True):
        torch.manual_seed(0)
        m = RGM("FULL", d=64, L=2, H=4)
        with torch.no_grad():
            m.out.weight.normal_(0, 0.05)
        m.ckpt = ck
        b = batch()
        loss, _ = TR.total_loss(m, m.forward_mixed(b, gen=torch.Generator().manual_seed(1)), b)
        loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters() if p.grad is not None]))
    assert torch.allclose(grads[0], grads[1], rtol=1e-5, atol=1e-7)


def test_latent_noise_marginal_and_correlation():
    from w161_synth import latent_noise
    from w161_data import fit_two_ar, NOISE_LAGS
    par = np.tile([[0.6, 0.99, 0.2]], (400, 1))
    u = latent_noise(par, 200, np.random.default_rng(0))
    assert abs(u.mean() - 0.5) < 0.02 and abs(u.std() - 12 ** -0.5) < 0.02
    c = [np.corrcoef(u[l:].ravel(), u[:-l].ravel())[0, 1] for l in NOISE_LAGS]
    want = [0.6 * 0.99 ** l + 0.4 * 0.2 ** l for l in NOISE_LAGS]
    assert np.allclose(c, want, atol=0.06)
    a, rs, rf = fit_two_ar(want)
    assert abs(a - 0.6) < 0.03 and rs == 0.99 and rf == 0.2


def test_rotations_stay_float32_under_autocast():
    torch.manual_seed(0)
    m = RGM("FULL", d=64, L=2, H=4)
    b = batch()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        R = m(b, r_mode="pred")["R"]
    assert R.dtype == torch.float32
    assert torch.allclose(R @ R.transpose(-1, -2), torch.eye(3).expand_as(R), atol=1e-5)


def test_ap_resampled_matches_plain_ap_and_repeats_sequences():
    import w161_eval as EV
    rng = np.random.default_rng(0)
    n = 400
    grp = rng.integers(0, 4, n)
    y = rng.random(n) < 0.2
    s = rng.random(n) + 0.4 * y
    one = EV.ap_resampled(s, y, grp, np.ones((1, 4), int))[0]
    assert abs(one - EV.average_precision(s, y)) < 1e-5
    w = np.array([[2, 0, 1, 1]])
    idx = np.concatenate([np.flatnonzero(grp == g) for g in (0, 0, 2, 3)])
    o = np.argsort(-s[idx], kind="stable")
    ys, ss = y[idx][o], s[idx][o]
    ends = np.searchsorted(-ss, -ss, side="right") - 1                    # ties evaluated at their last copy
    ref = ((np.cumsum(ys) / np.arange(1, len(ys) + 1))[ends] * ys).sum() / ys.sum()
    assert abs(EV.ap_resampled(s, y, grp, w)[0] - ref) < 1e-5
    assert np.isnan(EV.ap_resampled(s, np.zeros(n, bool), grp, w)[0])


def test_residual_gain_uses_only_sequences_with_the_intervention():
    import w161_eval as EV
    r = EV.residual_gain(np.array([4.0, np.nan]), np.array([3.0, 0.0]), np.array([5.0, 10.0]))
    assert r["n_seq"] == 1 and abs(r["residual_gain"] - 0.5) < 1e-12


def test_evidence_use_cluster_ci_resamples_files():
    import w161_evidence_use as EU
    r = EU.cluster_ci(np.array([1.0, 1.0, 3.0]), np.array([7, 7, 9]))
    assert abs(r["mean"] - 5 / 3) < 1e-12 and r["n_files"] == 2 and r["ci"] == [1.0, 3.0]
