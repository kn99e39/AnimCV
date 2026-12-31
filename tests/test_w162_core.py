"""Focused tests of the W162 modules: label function, benchmark edits, items, windows, crops, decoder.  No GPU, no dataset, no weights."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import w161_common as C  # noqa: E402
import w161_geom as G  # noqa: E402
import w162_common as W  # noqa: E402

torch = pytest.importorskip("torch")

# SMPL-like rest skeleton (metres; x = the person's left, y = up, z = front)
J0 = np.zeros((24, 3))
for i, p in {0: (0, 0, 0), 1: (.06, -.09, 0), 2: (-.06, -.09, 0), 3: (0, .11, 0), 4: (.10, -.47, 0), 5: (-.10, -.47, 0), 6: (0, .24, 0), 7: (.09, -.87, -.03), 8: (-.09, -.87, -.03),
             9: (0, .30, 0), 10: (.11, -.93, .09), 11: (-.11, -.93, .09), 12: (0, .51, 0), 13: (.08, .42, 0), 14: (-.08, .42, 0), 15: (0, .60, .03), 16: (.17, .45, 0), 17: (-.17, .45, 0),
             18: (.43, .45, 0), 19: (-.43, .45, 0), 20: (.68, .45, 0), 21: (-.68, .45, 0), 22: (.76, .45, 0), 23: (-.76, .45, 0)}.items():
    J0[i] = p
FACING = np.diag([1.0, -1.0, -1.0])                                       # upright, chest toward the camera (y down)
UP = np.array([0, -1.0, 0])
T = W.CLIP


def pose(T=T, root=FACING):
    R = np.tile(np.eye(3), (T, 24, 1, 1))
    R[:, 0] = root
    return R


def arms_down(R):
    R[:, 16] = C.rodrigues(np.array([0, 0, -np.pi / 2 * 0.95]))
    R[:, 17] = C.rodrigues(np.array([0, 0, np.pi / 2 * 0.95]))
    return R


def joints(R, root=(0, 0, 4.0)):
    X, Gg = W.fk_camera(R, J0, np.tile(np.array(root, float), (len(R), 1)))
    return X, Gg[:, 9]


def labels(R, hand="L", root=(0, 0, 4.0)):
    X, G9 = joints(R, root)
    m = W.measures(X, G9, np.tile(UP, (len(R), 1)), hand)
    return m, W.strict_labels(m), W.forced_answers(m)


# ------------------------------------------------------------------------------------------------ labels ---------
@pytest.mark.parametrize("deg,cls", [(0, 0), (180, 1), (90, 3), (-90, 2)])
def test_facing_classes_and_sign(deg, cls):
    R = pose()
    R[:, 0] = C.rodrigues(UP * np.radians(deg)) @ FACING                   # a positive turn about "up" is a turn to the person's own left
    m, s, f = labels(R)
    assert abs((m["phi_end"] - deg + 180) % 360 - 180) < 1e-6
    assert s["C1_facing"] == cls and f["C1_facing"] == cls
    X, _ = joints(R)
    fwd = W.body_axes(X)[2][-1]
    if cls == 3:
        assert fwd[0] > 0.9                                                # image right
    if cls == 2:
        assert fwd[0] < -0.9


def test_facing_uses_the_viewing_ray():
    """A person at the image side who looks straight at the camera is 'toward the camera'."""
    R = pose()
    root = np.array([3.0, 0, 3.0])
    d = -root / np.linalg.norm(root)
    a = np.arctan2(np.cross([0, 0, -1.0], d) @ UP, np.array([0, 0, -1.0]) @ d)
    R[:, 0] = C.rodrigues(UP * a) @ FACING
    m, s, _ = labels(R, root=root)
    assert abs(m["phi_end"]) < 1e-6 and s["C1_facing"] == 0


def test_left_is_own_left_on_image_right_when_facing():
    X, _ = joints(pose())
    assert X[0, 20, 0] > 0 > X[0, 21, 0]
    R = arms_down(pose())
    R[:, 16] = C.rodrigues(np.array([0, 0, np.pi / 2 * 0.9]))              # own left arm up
    m, s, f = labels(R, "L")
    assert s["C2_higher_hand"] == 0 and f["C2_higher_hand"] == 0 and s["C4_hand_height"] == 0
    m, s, f = labels(R, "R")
    assert s["C4_hand_height"] == 2 and s["C5_elbow"] == 1


def test_turn_and_hand_motion_labels():
    R = arms_down(pose())
    a = np.linspace(0, np.radians(80), T)
    R[:, 0] = C.rodrigues(UP * a[:, None]) @ FACING
    b = np.linspace(-np.pi / 2 * 0.95, np.pi / 3, T)
    R[:, 16] = C.rodrigues(np.stack([0 * b, 0 * b, b], 1))
    m, s, f = labels(R, "L")
    assert s["D1_turn"] == 0 and s["D2_hand_vertical"] == 0 and s["D5_more_active_hand"] == 0 and s["D6_peak_time"] == 2
    m, s, f = labels(R[::-1], "L")
    assert s["D1_turn"] == 1 and s["D2_hand_vertical"] == 1 and s["D6_peak_time"] == 0
    assert labels(R, "R")[1]["D2_hand_vertical"] == 2


def test_forced_answers_agree_with_strict_labels_on_random_poses():
    rng = np.random.default_rng(0)
    n = 0
    for _ in range(60):
        R = pose()
        w = W.smooth(rng.normal(size=(T, 24, 3)).cumsum(0).reshape(T, -1) * 0.05, 15).reshape(T, 24, 3) + rng.normal(size=(1, 24, 3)) * 0.35
        R[:, 1:] = C.rodrigues(w[:, 1:])
        R[:, 0] = C.rodrigues(UP * rng.uniform(-np.pi, np.pi)) @ FACING
        _, s, f = labels(R, "LR"[rng.integers(2)])
        for q, v in s.items():
            if v is not None:
                n += 1
                assert f[q] == v, q
    assert n > 150


def test_labels_do_not_depend_on_the_camera_roll_of_the_world():
    """Rotating camera frame, body and vertical together leaves height, turn and place labels unchanged."""
    R = arms_down(pose())
    R[:, 16] = C.rodrigues(np.array([0, 0, 0.6]))
    X, G9 = joints(R)
    Q = C.rodrigues(np.array([0, 0, 0.5]))
    a = W.strict_labels(W.measures(X, G9, np.tile(UP, (T, 1)), "L"))
    b = W.strict_labels(W.measures(X @ Q.T, Q @ G9, np.tile(Q @ UP, (T, 1)), "L"))
    assert a == b


def test_kappa_and_bootstrap():
    y = np.array([0, 0, 0, 1, 2, 2])
    assert W.kappa(y, y, 3) == 1.0
    assert abs(W.kappa(y, np.zeros(6, int), 3)) < 1e-12
    v, lo, hi = W.cluster_boot(lambda i: W.kappa(y[i], y[i], 3), ["a", "a", "b", "b", "c", "c"], 200)
    assert v == 1.0 and lo == 1.0 and hi == 1.0
    r = W.seq_mean_ci([1.0, 1.0, None, np.nan], 100)
    assert r["n_seq"] == 2 and r["mean"] == 1.0


# ------------------------------------------------------------------------------------------------ edits ----------
def rec():
    R = arms_down(pose())
    R[:, 18] = C.rodrigues(np.array([0, -0.8, 0]))
    X, Gg = W.fk_camera(R, J0, np.tile([0, 0, 4.0], (T, 1)))
    return R, {"Jrest": J0, "root": np.tile([0, 0, 4.0], (T, 1)), "X": X, "G9": Gg[:, 9], "R": R, "valid": np.ones(T, bool), "up": np.tile(UP, (T, 1))}


def test_set_arm_reaches_the_target_and_keeps_bones_and_other_joints():
    import w162_bench as B
    R, z = rec()
    sl = slice(0, T)
    tgt = z["X"][:, 20] + np.array([0.0, -0.15, -0.12])
    R2, ok = B.set_arm(R, z, sl, "L", tgt)
    X2, _ = W.fk_camera(R2, J0, z["root"])
    assert ok.all() and np.abs(X2[:, 20] - tgt).max() < 1e-3
    keep = [j for j in range(24) if j not in (18, 20, 22)]
    assert np.abs(X2[:, keep] - z["X"][:, keep]).max() < 1e-9
    assert np.allclose(R2 @ np.swapaxes(R2, -1, -2), np.eye(3), atol=1e-9)


def test_mirror_yaw_and_jitter():
    import w162_bench as B
    R, z = rec()
    assert np.allclose(B.mirror_pose(B.mirror_pose(R)), R)
    Xm, _ = W.fk_camera(B.mirror_pose(R), J0, z["root"])
    m = z["X"].copy()
    m[..., 0] *= -1                                                        # mirrored across the body's own sagittal plane (x here)
    assert np.abs(Xm[:, 21] - m[:, 20]).max() < 1e-9
    a = W.facing_angle(z["X"], z["up"])
    b = W.facing_angle(W.fk_camera(B.yaw(R, z["up"], 90), J0, z["root"])[0], z["up"])
    assert np.allclose((b - a + 180) % 360 - 180, 90)
    Rj, amp = B.add_jitter(R, z, slice(0, T), 300.0, np.random.default_rng(0))
    assert abs(B.jerk(W.fk_camera(Rj, J0, z["root"])[0]) - 300) < 3 and 0 < amp < 0.3
    e = B.clip_error(R, z, slice(0, T))
    assert e["joints"] == 0 and e["root_deg"] < 1e-3


def test_items_use_labels_and_balanced_controls():
    import w162_items as I
    def clip(i, seq, gait, ident=None):
        lab = {q: None for q in W.QUESTIONS}
        lab.update(B2_gait=gait, C5_elbow=1, D3_playback=0, A1_identity=ident)
        return {"id": f"t-{seq}-a0-{i:05d}", "seq": seq, "stratum": "TEST_U", "hand": "L", "labels": lab, "activity_options": list("abcd")}
    cl = [clip(0, "s1", 1, 0), clip(1, "s2", 1), clip(2, "s3", 2), clip(3, "s4", None, 1)]
    it = I.part1(cl)
    assert all(i["mismatched_clip"].split("-")[1] != i["seq"] for i in it)
    pb = [i for i in it if i["q"] == "D3_playback"]
    assert len(pb) == 8 and {(i["reverse"], i["label"]) for i in pb} == {(False, 0), (True, 1)}
    assert [i for i in it if i["clip"] == cl[0]["id"] and i["q"] == "C5_elbow"][0]["mismatched_clip"] == cl[3]["id"]          # two people needed for the identity item
    assert "left" in [i for i in it if i["q"] == "C5_elbow"][0]["text"]
    err = {"hand_L": 0.0, "hand_R": 0.0, "joints": 0.0, "jerk": 1.0}
    far = {"hand_L": 20.0, "hand_R": 10.0, "joints": 6.0, "jerk": 0.5}
    c2 = []
    for c in cl:
        c2 += [{"clip": c["id"], "cand": "gt", "type": "1_correct", "truth": {}, "err": err}, {"clip": c["id"], "cand": "hand_offset", "type": "2_hand_displaced", "truth": {"part": "arm_L"}, "err": far},
               {"clip": c["id"], "cand": "wham", "type": "real", "truth": {}, "err": far}]
    p = I.part2(cl, c2)
    yes = [i for i in p if i["kind"] == "E1" and i["type"] == "1_correct"]
    mis = [i for i in p if i["type"] == "mismatched_video"]
    assert len(yes) == len(mis) == 4 and all(i["label"] == 0 for i in yes) and all(i["label"] == 1 and i["a"].split(":")[0] != i["clip"] for i in mis)
    rp = [i for i in p if i["type"] == "real_vs_gt"]
    assert all(i["label"] == 1 and i["closer_is_shakier"] for i in rp) and len(rp) == 4


# ------------------------------------------------------------------------------------------------ crops / windows
def test_crop_geometry_and_token_mask():
    import w162_feat as F
    box = np.array([[100.0, 200, 300, 400]])
    M = F.crop_affine(box)[0]
    p = lambda x, y: M[:, :2] @ np.array([x, y], float) + M[:, 2]          # noqa: E731
    assert np.allclose(p(200, 300), [384, 512])
    assert np.allclose(p(200, 300 + 115), [384, 1024])                     # half height = 1.15 x half side
    pytest.importorskip("cv2")
    m4 = np.zeros((200, 200), bool)
    m4[50:75, 25:50] = True                                                # image pixels x 100..200, y 200..300 = upper left quarter of the box
    t = F.token_mask(m4, M)
    assert t.shape == (16, 12)
    r, c = np.unravel_index(np.argmax(t), t.shape)
    assert t[:8, :6].sum() > 0.97 * t.sum() and t.max() > 0.95 and r < 8 and c < 6


def test_window_index_covers_runs_once_per_grid():
    pytest.importorskip("w162_data")
    import w162_data as D
    fr = np.concatenate([np.arange(0, 200, 2), np.arange(300, 330, 2), np.arange(400, 440, 2)])
    w = D.window_index(fr)
    assert all(n <= D.T_WIN for _, n in w)
    cov = np.zeros(len(fr), int)
    for s, n in w:
        assert (np.diff(fr[s:s + n]) == 2).all()
        cov[s:s + n] += 1
    assert (cov[:100] >= 1).all() and (cov[100:115] == 0).all() and (cov[115:] == 1).all()           # the 15-frame run is below the minimum


def test_box_alignment_recovers_the_projection():
    import w162_data as D
    K = np.array([[1000.0, 0, 540], [0, 1000, 960], [0, 0, 1]])
    X, _ = joints(arms_down(pose(4)), (0.4, 0.2, 5.0))
    uv = X[..., :2] / X[..., 2:] * 1000 + K[:2, 2]
    lo, hi = uv.min(1), uv.max(1)
    c, s = (lo + hi) / 2, (hi - lo).max(1, keepdims=True) * 1.2 / 2
    got = D.box_align(X - X[:, :1], np.concatenate([c - s, c + s], 1), K)
    assert np.abs(got - uv).max() < 0.5


def test_ray_correction_and_grid():
    import w162_data as D
    R = pose(2)
    cam = np.array([[0.0, 0, 1], [0.5, 0, 1]])
    Q = D.ray_corrected(R, cam)
    assert np.allclose(Q[0], R[0])
    f = Q[1, 0] @ np.array([0, 0, 1.0])                                    # body forward now points back along the ray of the crop centre
    assert np.allclose(f, -W.unit(np.array([0.5, 0, 1.0])), atol=1e-9)
    g = D.grid_positions()
    assert g.shape == (192, 2) and np.allclose(g.mean(0), 0, atol=1e-6) and abs(g[:, 1]).max() < 1 and abs(g[:, 0]).max() < 0.75
    M = np.tile(np.array([[1.0, 0, 0], [0, 1.0, 0]]), (1, 1, 1))
    assert np.allclose(D.crop_norm(np.array([[[384.0, 512.0], [0, 0]]]), M), [[[0, 0], [-0.75, -1]]])


def test_bone_table_points_at_the_same_body_parts():
    import w162_data as D
    names3 = {4: "neck", 5: "head", 6: "head_top", 9: "l_shoulder", 10: "l_elbow", 11: "l_wrist", 12: "l_hand", 14: "r_shoulder", 15: "r_elbow", 16: "r_wrist", 17: "r_hand", 18: "l_hip", 19: "l_knee",
              20: "l_ankle", 21: "l_foot", 22: "l_toe", 23: "r_hip", 24: "r_knee", 25: "r_ankle", 26: "r_foot", 27: "r_toe"}
    side = {"left": "l_", "right": "r_"}
    for a, b, c, d, _ in D.BONES:
        for s, t in ((a, c), (b, d)):
            n = C.JOINTS[s]
            for k, v in side.items():
                if n.startswith(k) and s not in (0, 12, 15):
                    assert names3[t].startswith(v), (n, names3[t])


# ------------------------------------------------------------------------------------------------ decoder --------
def batch(B=2, T=6, seed=0, tok=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)                            # noqa: E731
    import w162_data as D
    b = {"cand6": torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(B, T, 24, 1) + 0.2 * r(B, T, 24, 6), "candpos": r(B, T, 24, 3), "canduv": r(B, T, 24, 2) * 0.3, "avail": torch.ones(B, T, dtype=torch.bool),
         "has_cand": torch.tensor([True, False][:B]), "cam": r(B, T, 3), "time": torch.arange(T).float()[None].repeat(B, 1) / 15, "tmask": torch.ones(B, T, dtype=torch.bool),
         "kp": torch.cat([r(B, T, 35, 2) * 0.3, torch.rand(B, T, 35, 4, generator=g), torch.ones(B, T, 35, 1)], -1), "use_kp": torch.ones(B, T, dtype=torch.bool), "use_tok": torch.ones(B, T, dtype=torch.bool),
         "grid": torch.from_numpy(D.grid_positions())}
    if tok:
        b["tok"], b["tokmask"] = r(B, T, 192, 384), torch.rand(B, T, 192, 2, generator=g)
        b["tok_keep"] = torch.ones(B, T, 192, dtype=torch.bool)
    return b


def small(ev, seed=0):
    from w162_model import MRD
    torch.manual_seed(seed)
    m = MRD(ev, d=48, L=2, h=4, drop=0.0).eval()
    return m


def wake(m):
    """Give the zero-initialised heads weights, as after training."""
    torch.manual_seed(1)
    for l in (m.rot, m.gate):
        torch.nn.init.normal_(l.weight, std=0.05)
    return m


def test_decoder_starts_at_the_candidate_and_at_the_mean_pose():
    b = batch()
    m = small(("kp", "tok"))
    R = m(b)["R"]
    assert torch.allclose(R[0], G.t_rot6d_to_R(b["cand6"][0]), atol=1e-5)
    assert torch.allclose(R[1], G.t_rot6d_to_R(m.mean6).expand(6, -1, -1, -1), atol=1e-5)
    assert np.allclose(R[1, 0, 0].detach().numpy(), FACING, atol=1e-6)


def test_decoder_ignores_evidence_that_is_switched_off_and_padding():
    m = wake(small(("kp", "tok")))
    b = batch()
    b["use_kp"][:] = False
    b["use_tok"][:] = False
    a = m(b)["R"]
    b2 = dict(b, kp=torch.randn_like(b["kp"]), tok=torch.randn_like(b["tok"]))
    assert torch.allclose(a, m(b2)["R"], atol=1e-5)
    b = batch()
    b["tmask"][:, 4:] = False
    a = m(b)["R"][:, :4]
    b2 = {k: v.clone() for k, v in b.items()}
    for k in ("cand6", "candpos", "tok", "kp", "cam"):
        b2[k][:, 4:] = 7.0
    assert torch.allclose(a, m(b2)["R"][:, :4], atol=1e-5)
    b3 = dict(b, tok=b["tok"] + torch.randn_like(b["tok"]))                # (a constant shift would be removed by the token LayerNorm)
    assert not torch.allclose(a, m(b3)["R"][:, :4], atol=1e-4)                                         # evidence reaches the output


def test_candidate_is_not_visible_without_the_flag():
    """An evidence-only window must not leak the candidate that sits in the unused arrays."""
    m = wake(small(("tok",)))
    b = batch()
    a = m(b)["R"][1]
    b2 = dict(b, cand6=b["cand6"].clone(), candpos=b["candpos"].clone(), canduv=b["canduv"].clone())
    for k in ("cand6", "candpos", "canduv"):
        b2[k][1] = torch.randn_like(b2[k][1])
    assert torch.allclose(a, m(b2)["R"][1], atol=1e-5)


def test_losses_and_gradients_are_finite_and_bones_train_only_3dhp():
    from w162_train import W_LOSS, losses
    import w162_data as D
    m = wake(small(("kp", "tok")))
    b = batch()
    B, T_ = 2, 6
    J = torch.tensor(J0, dtype=torch.float32)[None].repeat(B, 1, 1)
    b.update(gt6=torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(B, T_, 24, 1), valid=torch.ones(B, T_, dtype=torch.bool), jrest=J, err_cand=torch.rand(B, T_, 24), rel=torch.zeros(B, T_, 14),
             bones=torch.nn.functional.normalize(torch.randn(B, T_, len(D.BONES), 3), dim=-1), is3dhp=torch.tensor([False, True]))
    b["valid"][1] = False
    o = m(b)
    L = losses(o, b)
    assert set(L) == set(W_LOSS) and all(torch.isfinite(v) for v in L.values())
    sum(W_LOSS[k] * v for k, v in L.items()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    b["is3dhp"][:] = False
    assert "bone" not in losses(m(b), b)


def test_perfect_output_has_zero_pose_loss():
    from w162_train import losses
    import w162_data as D
    B, T_ = 1, 5
    gt = torch.tensor(G.rot_to_6d(arms_down(pose(T_))), dtype=torch.float32)[None]
    b = {"gt6": gt, "jrest": torch.tensor(J0, dtype=torch.float32)[None], "tmask": torch.ones(B, T_, dtype=torch.bool), "valid": torch.ones(B, T_, dtype=torch.bool), "time": torch.arange(T_).float()[None] / 15,
         "has_cand": torch.tensor([False]), "err_cand": torch.zeros(B, T_, 24), "rel": torch.zeros(B, T_, 14), "is3dhp": torch.tensor([False]), "bones": torch.zeros(B, T_, len(D.BONES), 3)}
    L = losses({"R": G.t_rot6d_to_R(gt), "err_out": torch.zeros(B, T_, 24), "err_cand": torch.zeros(B, T_, 24), "rel": torch.zeros(B, T_, 14)}, b)
    assert float(L["pos"]) < 1e-6 and float(L["hand"]) < 1e-6 and float(L["vel"]) < 1e-5 and float(L["rot"]) < 5e-3


# ------------------------------------------------------------------------------------------------ time base ------
def test_time_base_keeps_an_unchanged_candidate_and_uncovered_frames():
    import w162_eval as E
    rng = np.random.default_rng(3)
    T_ = 101
    Rc = C.rodrigues(W.smooth(rng.normal(size=(T_, 72)), 9).reshape(T_, 24, 3))
    fr = np.concatenate([np.arange(0, 40, 2), np.arange(60, 90, 2)])
    R, cov = E.apply_correction(Rc[fr], fr, Rc)
    assert np.allclose(R, Rc, atol=1e-9) and cov[:40].all() and not cov[41:60].any() and cov[60:90].all() and not cov[90:].any()
    Q = np.tile(C.rodrigues(np.array([0.0, 0.3, 0])), (len(fr), 24, 1, 1))
    R, cov = E.apply_correction(Rc[fr] @ Q, fr, Rc)
    assert np.allclose(np.swapaxes(Rc[cov], -1, -2) @ R[cov], Q[0, 0], atol=1e-7) and np.allclose(R[~cov], Rc[~cov])


def test_midpoints_and_blending():
    import w162_eval as E
    a = np.linspace(0, 1.0, 11)
    X = np.tile(C.rodrigues(np.stack([0 * a, a, 0 * a], 1))[:, None], (1, 24, 1, 1))
    R, cov = E.to30(X, np.arange(0, 22, 2), 22)
    b = np.linspace(0, 1.05, 22)
    assert cov.all() and np.allclose(R[:21, 0], C.rodrigues(np.stack([0 * b, b, 0 * b], 1))[:21], atol=1e-6) and np.allclose(R[21], R[20])
    six = G.rot_to_6d(X)
    assert np.allclose(E.blend(11, [(0, six[:7]), (4, six[4:])]), X, atol=1e-7)


def test_inference_windows_cover_every_crop_frame():
    import w162_eval as E
    fr = np.concatenate([np.arange(0, 260, 2), np.arange(300, 310, 2)])
    w = E.infer_windows(fr)
    cov = np.zeros(len(fr), bool)
    for s, n in w:
        assert (np.diff(fr[s:s + n]) == 2).all() and n <= 48
        cov[s:s + n] = True
    assert cov.all()
    w = E.infer_windows(fr, 90, 180)
    assert [(int(fr[s]), n) for s, n in w] == [(90, 45)]


# ------------------------------------------------------------------------------------------------ scoring --------
def test_scoring_bootstrap_matches_the_plain_statistics():
    import w162_score as S
    rng = np.random.default_rng(0)
    s = np.array([f"s{i}" for i in rng.integers(0, 8, 200)])
    y, p = rng.integers(0, 3, 200), rng.integers(0, 3, 200)
    B = S.Boot(s, 400)
    k, b = B.kappa(y, p, s, 3)
    assert abs(k - W.kappa(y, p, 3)) < 1e-6 and b.shape == (400,) and np.percentile(b, 2.5) < k < np.percentile(b, 97.5)
    w = B.W[0].astype(int)
    idx = np.concatenate([np.repeat(np.flatnonzero(s == q), w[i]) for i, q in enumerate(B.seqs)])
    assert abs(b[0] - W.kappa(y[idx], p[idx], 3)) < 1e-5
    x, z = rng.normal(1, 1, 40), rng.normal(0, 1, 50)
    a, _ = B.auc(x, z, s[:40], s[40:90])
    assert abs(a - (x[:, None] > z[None]).mean()) < 1e-9


def test_option_rotation_average_is_unbiased():
    import w162_vlm as V
    n = 3
    pref, letter = np.array([2.0, 0.0, -1.0]), np.array([5.0, 0.0, 0.0])           # a strong preference for the letter A
    raw = np.full((n, 4), -9.0)
    for r in range(n):
        for i in range(n):
            raw[r, i] = pref[(i + r) % n] + letter[i]
    lp = V.rotate_scores(raw, n)
    assert lp.argmax() == 0 and np.allclose(np.diff(lp), np.diff(pref), atol=1e-6)
    t = V.fill("Q?", ["a", "b", "c"], 1)
    assert "A. b" in t and "C. a" in t


def test_projection_judge_prefers_the_true_pose():
    import w162_score as S
    R = arms_down(pose(6))
    K = np.array([[1000.0, 0, 540], [0, 1000, 960], [0, 0, 1]])
    X, _ = joints(R)
    uv = X[..., :2] / X[..., 2:] * 1000 + K[:2, 2]
    c, h = (uv.min(1) + uv.max(1)) / 2, (uv.max(1) - uv.min(1)).max(1, keepdims=True) * 0.6
    box, w = np.concatenate([c - h, c + h], 1), np.ones((6, 24))
    e = lambda Q: np.linalg.norm(S.refit(S.align_projection(joints(Q)[0] - X[:, :1], box, K), uv, w) - uv, axis=-1).mean()      # noqa: E731
    Q = R.copy()
    Q[:, 16] = C.rodrigues(np.array([0, 0, 0.8]))
    assert e(R) < 2.0 and e(Q) > 5 * e(R)


def test_bootstrap_without_a_group_gives_no_value():
    """A resample that misses one candidate type must be left out of the interval, not counted as zero."""
    import w162_score as S
    b = S.Boot(["a", "b", "c", "d"], n=500)
    v, d = b.auc([1.0, 1.0], [0.0], ["a", "b"], ["c"])
    assert v == 1.0 and np.isnan(d).any() and np.nanmin(d) == 1.0
    m, d = b.mean([1.0, 1.0], ["a", "a"])
    assert m == 1.0 and np.isnan(d).any() and np.nanmin(d) == 1.0


def test_gt_fit_flags_only_the_span_with_a_displaced_limb():
    import w162_data as D
    T = 400
    uv = np.zeros((T, 35, 2)) + np.arange(35)[None, :, None] * 10.0
    xy = uv.copy()
    box = np.tile([0.0, 0.0, 408.0, 408.0], (T, 1))                              # 408 px square = 340 px person: 20 px are 10 cm
    xy[200:, 9, 0] += 60                                                         # left wrist 30 cm off in the second half
    ones = np.ones((T, 35))
    f = D.gt_fits(uv, xy, ones, ones, np.zeros((T, 35)), box, np.ones(T, bool))
    assert f[:150].all() and not f[250:].any()
    low = ones.copy()
    low[:, 9] = 0.2                                                              # no confident wrist: not judged
    assert D.gt_fits(uv, xy, low, ones, np.zeros((T, 35)), box, np.ones(T, bool)).all()


def test_encoder_tuning_puts_tokens_on_their_frames():
    """Image tokens computed for a subset of the frames land on exactly these frames; the others carry no evidence."""
    torch = pytest.importorskip("torch")
    import w162_enctune as ET
    B, T, F, D0 = 2, 48, 12, 1280
    raw = torch.randn(B, T, 192, D0)
    tm = torch.ones(B, T, dtype=torch.bool)
    tm[1, 20:] = False

    class St:
        seed = 0

        def __iter__(self):
            yield {"tok": raw.clone(), "tmask": tm, "use_tok": tm.clone()}
    b = next(iter(ET.Subset(St(), F)))
    assert b["tok"].shape == (B, F, 192, D0) and (b["sel"].diff(dim=1) > 0).all() and int(b["sel"][1].max()) < 20
    seen = {}
    net = ET.Tuned.__new__(ET.Tuned)
    torch.nn.Module.__init__(net)
    net.encode = lambda x: x[..., :384] * 2
    net.dec = lambda q: seen.update(q)
    ET.Tuned.forward(net, b)
    for i in range(B):
        on = seen["use_tok"][i].nonzero()[:, 0]
        assert on.tolist() == b["sel"][i].tolist()
        assert torch.allclose(seen["tok"][i, on], raw[i, on][..., :384] * 2)
        off = [t for t in range(T) if t not in on.tolist()]
        assert float(seen["tok"][i, off].abs().max()) == 0


def test_diagnostic_items_name_the_same_limb_by_its_picture_side(monkeypatch):
    """Own left hand higher and seen on the right of the picture -> the answer is the hand on the right; single-limb questions keep the label."""
    import w162_common as W
    import w162_items as I
    X = np.zeros((W.CLIP, 24, 3))
    X[:, W.WRIST["L"], 0], X[:, W.WRIST["R"], 0] = 0.3, -0.3                      # facing the camera: own left is at larger image x
    X[:, W.ANKLE["L"], 0], X[:, W.ANKLE["R"], 0] = 0.05, 0.0                      # feet too close to be told apart by side
    monkeypatch.setattr(I.B, "rec", lambda *a: {"X": X})
    lab = {"C2_higher_hand": 0, "C3_closer_hand": 1, "C4_hand_height": 2, "C5_elbow": 1, "C7_front_foot": 0}
    c = {"id": "x", "seq": "s", "actor": 0, "start": 0, "stratum": "VAL", "hand": "L", "labels": lab}
    d = dict(c, id="y", seq="t")
    it = {i["q"]: i for i in I.diagnostic("validation", [c, d]) if i["clip"] == "x"}
    assert it["X2_higher_hand"]["label"] == 1 and it["X3_closer_hand"]["label"] == 0
    assert it["X4_hand_height"]["label"] == 2 and "right in the image" in it["X4_hand_height"]["text"]
    assert it["X5_elbow"]["label"] == 1 and "X7_front_foot" not in it


def test_final_runs_use_the_last_weights(tmp_path, monkeypatch):
    import w162_eval as E
    monkeypatch.setattr(E, "W2", tmp_path)
    (tmp_path / "ckpt").mkdir()
    for n in ("A_s0_train_best", "A_s0_train_last", "A_s0_final_best", "A_s0_final_last", "B_s0_train_last"):
        (tmp_path / "ckpt" / f"{n}.pt").write_bytes(b"")
    assert E.checkpoint("A_s0_train").name == "A_s0_train_best.pt"
    assert E.checkpoint("A_s0_final").name == "A_s0_final_last.pt"
    assert E.checkpoint("B_s0_train").name == "B_s0_train_last.pt"
