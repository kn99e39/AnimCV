"""W157 contracts: 17-joint semantics, GT-geometry observability, temporal classes, episodes, label propagation,
camera-ray alignment (numpy only; real 3DPW / 3DHP arrays stay private on vislab70)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import w157_semantics as S  # noqa: E402
import w157_census as C  # noqa: E402


def skeleton(yaw_deg=0.0, depth=3.0, arm_forward=False):
    """Upright person facing the camera (yaw 0), pelvis at (0, 0, depth); OpenCV axes (y down)."""
    P = np.zeros((17, 3))
    P[S.J17.index("left_hip")] = [0.1, 0.0, 0]      # subject-left = image right when facing the camera
    P[S.J17.index("right_hip")] = [-0.1, 0.0, 0]
    P[S.J17.index("left_knee")] = [0.1, 0.45, 0]
    P[S.J17.index("right_knee")] = [-0.1, 0.45, 0]
    P[S.J17.index("left_ankle")] = [0.1, 0.9, 0]
    P[S.J17.index("right_ankle")] = [-0.1, 0.9, 0]
    P[S.J17.index("spine")] = [0, -0.2, 0]
    P[S.J17.index("thorax")] = [0, -0.4, 0]
    P[S.J17.index("neck")] = [0, -0.5, 0]
    P[S.J17.index("head")] = [0, -0.7, 0]
    P[S.J17.index("left_shoulder")] = [0.18, -0.45, 0]
    P[S.J17.index("right_shoulder")] = [-0.18, -0.45, 0]
    P[S.J17.index("left_elbow")] = [0.2, -0.15, 0]
    P[S.J17.index("right_elbow")] = [-0.2, -0.15, 0]
    P[S.J17.index("left_wrist")] = [0.2, 0.1, 0]
    P[S.J17.index("right_wrist")] = [-0.2, 0.1, 0]
    if arm_forward:
        P[S.J17.index("left_elbow")] = [0.18, -0.45, -0.3]
        P[S.J17.index("left_wrist")] = [0.18, -0.45, -0.55]
    # as built the body front (x_body cross y_body) points to -z camera, i.e. the person faces the camera
    a = np.deg2rad(yaw_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    return P @ R.T + np.array([0, 0, depth])


def test_body_frame_and_yaw():
    P = S.root_rel(skeleton(0.0))
    o = S.orientation(P)
    assert abs(S.wrap(o[0])) < 1e-6 and abs(S.wrap(o[1])) < 1e-6           # facing the camera
    P90 = S.root_rel(skeleton(90.0))
    assert abs(abs(S.orientation(P90)[0]) - 90) < 1e-6
    assert S.torso_error(P, P) < 1e-6
    assert abs(S.torso_error(P, P90) - 90) < 1e-4
    assert S.yaw_bin(np.array([0.0, 44.0, 46.0, 180.0])).tolist() == [0, 1, 1, 4]


def test_limb_errors_swap_and_relation():
    P = S.root_rel(skeleton(0.0, arm_forward=True))
    assert np.allclose(S.limb_error(P, P), 0, atol=1e-5)
    assert not S.swap_flag(P, P).any()
    Q = P.copy()
    Q[[11, 12, 13]], Q[[14, 15, 16]] = P[[14, 15, 16]], P[[11, 12, 13]]   # left / right arms exchanged
    assert S.swap_flag(Q, P)[:2].all() and not S.swap_flag(Q, P)[2:].any()
    # relation: forward arm -> the elbow / wrist lie in front (+z body) of the shoulder
    lab = S.r_label(P)
    assert lab[0, 1, 2] == 1 and lab[1, 1, 2] == 0
    P2 = P.copy()
    P2[[12, 13], 2] = P[[12, 13], 2] + 0.6                          # arm pushed behind the body
    assert S.r_flag_lab(S.r_label(P2), lab)[0]
    assert not S.r_flag_lab(S.r_label(P2), lab)[1]
    assert S.limb_error(P2, P)[0] >= 30


def test_discontinuity_and_motion_status():
    P0 = S.root_rel(skeleton(0.0))
    P1 = S.root_rel(skeleton(0.0, arm_forward=True))
    d = S.discontinuity(P0, P1, P0, P0)                             # estimator jumps, reference still
    assert d[0] >= 30 and S.mstatus(d)[0] == 1 and S.mstatus(d)[1] == 0
    De = S.end_body(P1) - S.end_body(P0)
    assert S.m_flag(De, np.zeros_like(De))[0] and not S.m_flag(De, De)[0]


def test_geometric_occlusion():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    size = (1920, 1080)
    P = skeleton(0.0)[None]
    vis, inside, hid_o = S.joint_visible(P, [], K, size)
    assert vis[0, list(S.LIMB_JOINTS)].all()                        # frontal T-ish pose: every limb joint visible
    # profile (yaw 90): the far arm / leg joints hide behind the torso
    Pp = skeleton(90.0)[None]
    vis, inside, _ = S.joint_visible(Pp, [], K, size)
    far = [j for j in S.LIMB_JOINTS if Pp[0, j, 2] > Pp[0, 0, 2] + 0.05]
    near = [j for j in S.LIMB_JOINTS if Pp[0, j, 2] < Pp[0, 0, 2] - 0.05]
    assert far and near
    assert not vis[0, far].any() or vis[0, far].mean() < 0.5
    assert vis[0, near].all()
    # another actor standing in front hides the target; out-of-image joints are not inside
    O = skeleton(0.0, depth=1.5)[None]
    vis, inside, hid_o = S.joint_visible(P, [O], K, size)
    assert hid_o[0, S.J17.index("left_knee")]
    Pout = P + np.array([10.0, 0, 0])
    vis, inside, _ = S.joint_visible(Pout, [], K, size)
    assert not inside[0, list(S.LIMB_JOINTS)].any()
    assert S.limb_observable(vis).shape == (1, 4)


def test_temporal_class_and_episodes():
    c = S.temporal_class(np.array([True, False, False, False, False]), np.array([False, False, False, False, True]),
                         np.array([[0, 0], [1, 0], [1, 0], [0, 0], [1, 1]], bool), np.array([[0, 0], [1, 0], [0, 1], [0, 0], [1, 1]], bool),
                         np.array([False, False, True, False, False]))
    assert c.tolist() == ["A", "B", "C_ext", "C", "D"]
    t = np.array([0.0, 0.2, 0.6, 1.2, 0.1, 0.1])
    k = ["a", "a", "a", "a", "b", "a2"]
    e = S.episodes(t, k)
    assert e[0] == e[1] == e[2] and e[3] != e[2] and len({e[4], e[5], e[0]}) == 3     # 0.6 -> 1.2 is a 0.6 s gap


def test_label_propagation_prefers_centre_then_nearest():
    center_obs = np.array([[True], [False], [False]])
    center_lab = np.array([[1], [1], [1]])
    ev_obs = np.zeros((3, 8, 1), bool)
    ev_lab = np.zeros((3, 8, 1), int)
    order = np.argsort(np.abs(np.asarray(S.CONTEXT_S)), kind="stable")
    ev_obs[1, order[3], 0] = True
    ev_lab[1, order[3], 0] = 7
    ev_obs[1, order[5], 0] = True
    ev_lab[1, order[5], 0] = 9
    lab, have = C.nearest_prop(center_obs, ev_obs, ev_lab, center_lab)
    assert lab[:, 0].tolist()[:2] == [1, 7] and have[:, 0].tolist() == [True, True, False]


def test_camera_ray_rotation():
    K = np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]])
    ray = np.linalg.solve(K, np.array([1460.0, 540.0, 1.0]))
    R = S.rot_to_ray(ray)
    assert np.allclose(R @ [0, 0, 1], S.unit(ray)) and np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.allclose(S.rot_to_ray([0, 0, 1]), np.eye(3))


def test_joint_maps():
    assert len(S.SMPL24_TO_17) == len(S.HP17_TO_17) == 17
    assert S.J17[S.LIMBS["left arm"][0]] == "left_shoulder" and S.J17[S.LIMBS["right leg"][2]] == "right_ankle"
    # 3DHP test order: 5 = left_shoulder, 11 = left_hip, 14 = pelvis
    assert S.HP17_TO_17[S.J17.index("left_shoulder")] == 5 and S.HP17_TO_17[0] == 14
    # OpenPose COCO-18: 5 = LShoulder, 8 = RHip
    assert S.OP18_TO_17[S.J17.index("left_shoulder")] == 5 and S.OP18_TO_17[S.J17.index("right_hip")] == 8
    c = np.array([[0.1, 0.2, 0.3]])
    assert np.allclose(C.cv_from_canon(c), [[0.1, -0.3, 0.2]])


def _fam(prec, fp, eps, seqs, caught, tonly, catch):
    return {"oracle_temporal": {"precision": prec, "fp_rate": fp, "episodes_caught": caught, "episode_catch": catch},
            "episodes": eps, "episode_sequences": seqs, "temporal_only_episodes": tonly}


def test_selection_rule_and_gate():
    fr = {"R_relation": _fam(0.11, 0.04, 195, 20, 93, 48, 0.48),          # precision fails
          "O_orientation": _fam(0.65, 0.001, 17, 8, 6, 1, 0.35),           # episodes fail
          "J_articulation": _fam(0.6, 0.01, 30, 6, 12, 6, 0.4),
          "M_motion": _fam(0.7, 0.01, 40, 9, 20, 2, 0.5)}
    r = C.select(fr)
    assert not r["candidates"]["R_relation"]["eligible"] and not r["candidates"]["O_orientation"]["eligible"]
    assert r["selected"] == "M_motion" and r["stage1_temporal_gate"] is False   # 2 temporal-only episodes < 5
    fr["M_motion"]["temporal_only_episodes"] = 5
    assert C.select(fr)["stage1_temporal_gate"] is True
    assert C.select({"R_relation": fr["R_relation"]})["selected"] is None


def test_family_report_counts_episodes_not_frames():
    st = np.array([1, 1, 1, 0, 0, 1, -1])
    d = {"st": st, "valid": np.ones(7, bool), "cls": np.array(["B", "B", "A", "A", "A", "C", "A"]),
         "eid": np.array([0, 0, 0, -1, -1, 1, -1]), "seq": np.array(["s1"] * 5 + ["s2"] * 2), "err": np.array([40, 60, 35, 5, 5, 50, 20.0]),
         "c": np.array([0, 0, 1, 0, 1, 0, 0], bool), "t_flag": np.array([1, 0, 1, 0, 1, 0, 0], bool), "all": np.array([1, 1, 1, 0, 0, 1, 0], bool)}
    r = C.family_report(d, np.ones(7, bool))
    assert r["episodes"] == 2 and r["erroneous_units"] == 4 and r["episode_sequences"] == 2
    assert r["episode_class"] == {"B": 1, "C": 1}                  # class of the largest-error unit (60 deg, B)
    assert r["oracle_center"]["episodes_caught"] == 1 and r["oracle_temporal"]["episodes_caught"] == 1
    assert r["temporal_only_episodes"] == 0
    assert r["oracle_center"]["fp_rate"] == 0.5 and r["oracle_unrestricted"]["fp_rate"] == 0.0


def test_condition_a_tau_rule():
    st = np.array([0] * 100 + [1] * 5)
    inst = np.concatenate([np.linspace(0, 40, 100), np.full(5, 80.0)])
    tau = C.choose_tau(st, inst)
    assert tau == 45.0                                             # 30 deg would flag 25 % of normal units
    assert C.choose_tau(np.zeros(10, int), np.full(10, 200.0)) is None


def test_result_evidence_contract():
    p = ROOT / "examples/experimental_body_frame/w157_result.json"
    decl = ROOT / "examples/experimental_body_frame/w157_declaration_stage0.json"
    if not p.exists():
        pytest.skip("evidence not built")
    r = json.loads(p.read_text())
    d = json.loads(decl.read_text())
    import hashlib
    assert r["declaration"]["sha256"] == hashlib.sha256(decl.read_bytes()).hexdigest() == r["declaration"]["freeze_log"][-1]["sha256"]
    assert [a["id"] for a in d["amendments"]] == [1, 2]
    assert "before any TEST" in d["amendments"][1]["recorded"]
    assert all(r["integrity"]["checks"][k] for k in ("image_count_equals_frames", "bank_gt_ok", "bank_det_ok", "hmr_rows_ok", "3dhp_fit_ok"))
    assert r["selection"]["selected"] is None and r["selection"]["stage1_temporal_gate"] is None
    assert r["stage1"].startswith("NOT RUN") and r["stage2"].startswith("NOT RUN") and r["compute"]["gpu_s"] == 0
    for fam, c in r["selection"]["candidates"].items():                       # the stop follows from the frozen rule
        rule = r["selection"]["rule"]["eligible"]
        ok = (c["precision"] is not None and c["precision"] >= rule["min_precision"] and c["fp_rate"] <= rule["max_fp"]
              and c["episodes"] >= rule["min_episodes"] and c["episode_sequences"] >= rule["min_sequences"])
        assert c["eligible"] == ok and not ok
    assert "P_X:TEST" in r["test_descriptive"] and r["test_descriptive"]["P_X:TEST"]["distribution"]["D_rate"] is None
    s = p.read_text()
    assert "episodes_list" not in s and p.stat().st_size < 400_000                 # aggregates only
