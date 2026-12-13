"""W146B focused tests: coordinate semantics, population mapping, identity accounting, GT isolation and metrics."""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import w146b_core as core  # noqa: E402
from motion.torso_frame import geodesic_degrees, torso_frames  # noqa: E402


def rot_y(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def rot_x(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def test_rodrigues_matches_known_rotations():
    for axis, fn in ((np.array([0, 1.0, 0]), rot_y), (np.array([1.0, 0, 0]), rot_x)):
        for deg in (0.0, 30.0, -100.0, 179.0):
            assert np.allclose(core.rotvec_to_matrix(axis * math.radians(deg)), fn(deg), atol=1e-12)


def test_conversions_are_proper_and_upright_facing_subject_maps_to_body_axes():
    for M in (core.CV_TO_CANON, core.SMPL_BODY):
        assert np.isclose(np.linalg.det(M), 1.0) and np.allclose(M @ M.T, np.eye(3))
    # Subject facing the camera: SMPL +y (up) -> OpenCV -y, SMPL +z (forward) -> OpenCV -z (towards the camera).
    G = np.diag([1.0, -1.0, -1.0])
    R_p = core.pelvis_from_root(G)
    assert np.allclose(R_p[:, 2], [0, 0, 1], atol=1e-12)          # body up = AnimCV camera up
    assert np.allclose(R_p[:, 1], [0, -1, 0], atol=1e-12)         # body forward points back at the camera (-depth)
    assert not np.allclose(core.SMPL_BODY, np.eye(3))


def test_reference_world_round_trip_and_facing_error():
    ref = core.Reference3DPW.__new__(core.Reference3DPW)
    R_wc = rot_x(10.0) @ np.diag([1.0, -1.0, -1.0])
    Rgo = rot_y(37.0)
    ref.actors = [{"Rwc": np.array([R_wc])}]
    R_canon = core.CV_TO_CANON @ R_wc @ Rgo @ core.SMPL_BODY
    assert np.allclose(ref.world_from_camera_pelvis(0, 0, R_canon), Rgo, atol=1e-12)
    assert math.isclose(core.facing_error_world(rot_y(170.0), rot_y(-170.0)), 20.0, abs_tol=1e-9)
    assert math.isclose(float(core.world_yaw(rot_y(90.0))), 90.0, abs_tol=1e-9)


def skeleton(R_pelvis_body, R_thorax_body):
    j = np.zeros((17, 3))
    j[1], j[4] = R_pelvis_body @ [-0.1, 0, 0], R_pelvis_body @ [0.1, 0, 0]
    j[8] = R_thorax_body @ [0, 0, 0.5]
    j[11], j[14] = j[8] + R_thorax_body @ [-0.2, 0, 0], j[8] + R_thorax_body @ [0.2, 0, 0]
    for k, v in {2: [-0.1, 0, -0.45], 3: [-0.1, 0, -0.9], 5: [0.1, 0, -0.45], 6: [0.1, 0, -0.9], 7: [0, 0, 0.25], 9: [0, 0, 0.6],
                 10: [0, 0, 0.75], 12: [-0.45, 0, 0.5], 13: [-0.7, 0, 0.5], 15: [0.45, 0, 0.5], 16: [0.7, 0, 0.5]}.items():
        j[k] = R_pelvis_body @ v
    return j


def test_thorax_is_one_definition_for_every_source_and_relative_rotation_isolates_twist():
    twist = np.array([[math.cos(0.4), -math.sin(0.4), 0], [math.sin(0.4), math.cos(0.4), 0], [0, 0, 1]])
    j = skeleton(np.eye(3), twist)
    Rt, Rp = torso_frames(j)
    m = core.row_metrics(np.eye(3), Rt, j, np.eye(3), torso_frames(j)[0], j, "test")
    assert m["thorax_geo"] == pytest.approx(0.0, abs=1e-9) and m["relative_thorax_geo"] == pytest.approx(0.0, abs=1e-9)
    m2 = core.row_metrics(np.eye(3), np.eye(3), j, np.eye(3), Rt, j, "test")
    assert m2["relative_thorax_geo"] == pytest.approx(math.degrees(0.4), abs=1e-6)
    assert m2["mpjpe_mm"] == pytest.approx(0.0) and m2["pa_mpjpe_mm"] == pytest.approx(0.0, abs=1e-6)


def test_persistent_branch_needs_six_consecutive_rows_and_breaks_on_gaps():
    frames = list(range(0, 100, 5))
    err = [10.0] * 3 + [120.0] * 6 + [10.0] * 3 + [150.0] * 5 + [10.0] * 3
    out = core.persistent_branches(err, frames)
    assert len(out["events"]) == 1 and out["rows"] == 6
    gap_frames = frames[:6] + [f + 40 for f in frames[6:]]
    out2 = core.persistent_branches([120.0] * 12, gap_frames)
    assert [e["rows"] for e in out2["events"]] == [6, 14 - 8]


def test_false_large_rotation_requires_still_reference():
    frames = [0, 5, 10]
    ref = [np.eye(3)] * 3
    cand = [np.eye(3), rot_y(60.0), rot_y(60.0)]
    ev = core.false_large_rotations(cand, ref, frames)
    assert len(ev) == 1 and ev[0]["from_frame"] == 0
    ref_turning = [np.eye(3), rot_y(50.0), rot_y(50.0)]
    assert core.false_large_rotations(cand, ref_turning, frames) == []
    assert core.false_large_rotations([None, rot_y(90), rot_y(90)], ref, frames) == []


def test_true_turn_is_preserved_and_lag_is_measured():
    frames = np.arange(0, 120, 5)
    ref = np.clip((frames - 20) * 3.0, 0, 180)              # 90 deg/s turn of 180 deg
    lagged = np.clip((frames - 30) * 3.0, 0, 180)           # same turn 10 native frames later
    events = core.turn_events(ref, frames)
    assert events and abs(ref[events[0][1]] - ref[events[0][0]]) >= 60
    r = core.turn_recovery(ref.copy(), ref, frames, events[0])
    assert r["preserved"] and r["lag_native_frames"] == 0
    assert core.lag_pairs([0, 5, 10, 20]) == [(0, 1), (1, 2)]
    r2 = core.turn_recovery(lagged, ref, frames, events[0])
    assert r2["lag_native_frames"] == pytest.approx(10.0)
    frozen = np.zeros_like(ref)
    r3 = core.turn_recovery(frozen, ref, frames, events[0])
    assert not r3["preserved"] and r3["lag_native_frames"] is None


def test_association_is_one_to_one_and_identity_switches_are_counted():
    cost = np.array([[0.05, 0.5, np.inf], [0.4, 0.06, 0.1]])
    assert core.assign(cost) == {0: 0, 1: 1}
    assert core.assign(np.array([[0.5, 0.6]])) == {}
    assert core.assign(np.array([[0.1], [0.05]])) == {1: 0}
    acc = core.identity_accounting([(0, 3), (1, 3), (2, None), (3, 5), (4, 5), (5, 3)])
    assert acc == {"rows": 6, "unmatched": 1, "identity_switches": 2}


def test_association_cost_uses_only_confident_keypoints():
    uv = np.zeros((24, 2))
    for s in core.COCO_TO_SMPL.values():
        uv[s] = [s * 10.0, s * 20.0]
    kp = np.zeros((17, 3))
    for c, s in core.COCO_TO_SMPL.items():
        kp[c] = [uv[s][0], uv[s][1], 0.9]
    assert core.association_cost(uv, np.ones(24, bool), kp) == pytest.approx(0.0)
    kp[:, 2] = 0.1
    assert core.association_cost(uv, np.ones(24, bool), kp) == math.inf


def test_cluster_bootstrap_is_deterministic_and_clustered():
    clusters = ["a"] * 50 + ["b"] * 50
    values = [-1.0] * 50 + [-3.0] * 50
    r1, r2 = core.cluster_bootstrap(clusters, values), core.cluster_bootstrap(clusters, values)
    assert r1 == r2 and r1["clusters"] == 2 and r1["excludes_zero"] and r1["ci95"][1] < 0


def test_population_selection_is_deterministic_and_respects_one_clip_per_sequence():
    import w146b_population as pop
    def win(seq, start, n, cohort):
        counts = dict.fromkeys(core.COHORTS, 0)
        counts[cohort] = n
        return {"sequence": seq, "start": start, "end": start + 449, "rows": [{}] * (n + 100), "counts": counts}
    windows = [win("s1", 0, 30, "rapid_turn"), win("s1", 150, 40, "rapid_turn"), win("s2", 0, 20, "side_facing"),
               win("s3", 0, 10, "waist_bend")]
    chosen, trace, unavailable, totals = pop.select(windows, core.SELECTION_RULE)
    assert [(w["sequence"], w["start"]) for w in chosen] == [("s1", 150), ("s2", 0), ("s3", 0)]
    assert "gradual_turn" in unavailable and totals["rapid_turn"] == 40
    assert pop.candidate_windows(1000, 450, 150) == [(0, 449), (150, 599), (300, 749), (450, 899), (550, 999)]


def test_candidate_inference_reads_no_reference_or_population_labels():
    import w146b_wham_infer as infer  # noqa: F401  (import only checks the module parses with its dependencies absent)
    tree = ast.parse((ROOT / "scripts" / "w146b_wham_infer.py").read_text())
    for node in ast.walk(tree):  # drop docstrings; comments are dropped by unparse
        body = getattr(node, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                and isinstance(body[0].value.value, str):
            node.body = body[1:] or [ast.Pass()]
    source = ast.unparse(tree)
    imported = {n.names[0].name for n in ast.walk(tree) if isinstance(n, ast.Import)} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not imported & {"w146b_core", "w146b_population", "w146b_evaluate", "pickle"}
    for forbidden in ("sequenceFiles", "cam_poses", "jointPositions", "poses2d", "cohort", "population.json"):
        assert forbidden not in source


def test_inference_plan_rejects_extra_fields(tmp_path):
    pytest.importorskip("cv2")
    import w146b_wham_infer as infer
    good = {"schema": "x", "fps": 30.0, "clips": [{"clip_id": "c", "sequence": "s", "input_frames": [0, 9]}]}
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(good))
    assert infer.load_plan(p)["clips"][0]["input_frames"] == [0, 9]
    bad = json.loads(json.dumps(good))
    bad["clips"][0]["cohorts"] = ["rapid_turn"]
    p.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        infer.load_plan(p)


def test_unwrap_rows_breaks_on_missing_and_gaps():
    import importlib
    ev = importlib.import_module("w146b_evaluate") if importlib.util.find_spec("joblib") else None
    if ev is None:
        pytest.skip("joblib not installed")
    out = ev.unwrap_rows([170.0, -175.0, None, 10.0, 20.0], [0, 5, 10, 15, 60])
    assert out[1] == pytest.approx(185.0) and np.isnan(out[2]) and out[3] == pytest.approx(10.0) and out[4] == pytest.approx(20.0)


def test_attribution_target_segment_and_track_slicing():
    torch = pytest.importorskip("torch")
    import w146b_attribution as att
    clip = {"scored_interval": [150, 599], "input_frames": [120, 599]}
    assert att.target_segment(clip) == (255, 479)  # second half of the scored interval, clip-video indices
    track = {"frame_id": np.arange(10), "bbox": np.zeros((10, 3)), "features": torch.arange(10.0)[:, None],
             "init_global_orient": torch.zeros(1, 1, 3, 3), "init_betas": torch.zeros(1, 10)}
    out = att.slice_track(track, np.arange(10) >= 4)
    assert out["frame_id"].tolist() == [4, 5, 6, 7, 8, 9] and out["features"][:, 0].tolist() == [4, 5, 6, 7, 8, 9]
    assert out["init_global_orient"] is track["init_global_orient"] and out["init_betas"].shape == (1, 10)


def test_s1_review_azimuth_and_window_mapping():
    import w146b_s1_review as s1
    facing_camera = core.pelvis_from_root(np.diag([1.0, -1.0, -1.0]))
    assert s1.azimuth(facing_camera) == pytest.approx(0.0, abs=1e-9)
    turned = core.pelvis_from_root(np.diag([1.0, -1.0, -1.0]) @ rot_y(90.0))
    assert abs(s1.azimuth(turned)) == pytest.approx(90.0, abs=1e-9)
    assert s1.OFFSET == 78 and (176, 177) in s1.WINDOWS and len(s1.WINDOWS) == 8


def _rig_ctx_or_skip():
    pytest.importorskip("cv2")
    import w121_independent_transfer as W121
    return W121, W121.rig_ctx()


def _standing_skeleton():
    j = skeleton(np.eye(3), np.eye(3))
    j[11], j[12], j[13] = j[8] + [-0.2, 0, 0], j[8] + [-0.25, 0.1, -0.25], j[8] + [-0.25, 0.3, -0.2]
    for side, x in ((2, -0.1), (5, 0.1)):  # bent knees: a straight vertical leg has no bend plane, so yaw would not show
        j[side], j[side + 1] = [x, 0.15, -0.42], [x, 0.0, -0.85]
    return j


def test_action_b_slot_equals_frozen_adapter_when_given_the_a_parent():
    W121, rc = _rig_ctx_or_skip()
    import w146b_action_b as AB
    j = _standing_skeleton()
    Rt, Rp = torso_frames(j - j[0])
    ref = W121.fixed_slot(j, rc)
    mine = AB.slot(j, Rp, Rt, rc)
    assert ref is not None and mine is not None
    assert W121.state_values_from_cases([ref]) == W121.state_values_from_cases([mine])


def test_action_b_object_owner_follows_the_supplied_pelvis_and_children_are_recomputed():
    W121, rc = _rig_ctx_or_skip()
    import w146b_action_b as AB
    from motion.torso_frame import matrix_to_quaternion_xyzw  # noqa: F401
    j = _standing_skeleton()
    Rt, Rp = torso_frames(j - j[0])
    turn = np.array([[math.cos(0.5), -math.sin(0.5), 0], [math.sin(0.5), math.cos(0.5), 0], [0, 0, 1]])  # 28.6 deg about up
    v0 = W121.state_values_from_cases([AB.slot(j, Rp, Rt, rc)])
    v1 = W121.state_values_from_cases([AB.slot(j, turn @ Rp, Rt, rc)])

    def qang(a, b):
        return math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(a, b))))))
    assert qang(v0["__object__"][0], v1["__object__"][0]) == pytest.approx(math.degrees(0.5), abs=1e-6)
    # the thorax stays where the joints say: spine_01 (Rp^T Rt) and the dependent leg locals change with the new parent
    assert qang(v0["spine_01"][0], v1["spine_01"][0]) > 1.0 and qang(v0["thigh_l"][0], v1["thigh_l"][0]) > 1.0
