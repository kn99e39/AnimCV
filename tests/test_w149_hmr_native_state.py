"""W149 tests: experimental HMR-native Human Motion State and rotation-aware BaseRig transfer.

Synthetic known-pose controls use the hand-authored GENERIC_REST_OFFSETS (no licensed model).  Tests that read W149
run artefacts (S1 state, Blender readbacks) skip when the private result/ tree is absent.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
import w149_state as HS  # noqa: E402
import w149_transfer as TR  # noqa: E402

RIG = TR.load_rig()
AL, A = TR.rig_alignment()
OUT = ROOT / "result/w149/s1"


def axis_angle(axis, deg):
    a = np.asarray(axis, float)
    return HS.rotvec_to_matrix(a / np.linalg.norm(a) * np.radians(deg))


def synth(locals_by_joint=None, root=None, T=1):
    L = np.broadcast_to(np.eye(3), (T, 23, 3, 3)).copy()
    for j, R in (locals_by_joint or {}).items():
        L[:, j - 1] = R
    R0 = np.broadcast_to(np.eye(3) if root is None else root, (T, 3, 3)).copy()
    G = HS.globals_from_locals(R0, L)
    off = np.broadcast_to(HS.GENERIC_REST_OFFSETS, (T, 24, 3)).copy()
    return {"global_rotation_cv": G, "root_orientation_cv": R0, "local_rotation": L, "rest_offsets_m": off,
            "joints24_camera_cv_m": HS.fk_positions(G, off, np.zeros((T, 3)))}


def pose(state, mapping=TR.MATCHED):
    vals, diag = TR.transfer(state, RIG, A, mapping, continuity=False)
    P, H, Tl = TR.armature_fk(RIG, diag["basis"])
    return vals, diag, P


# ------------------------------------------------------------------------------------- serialization / provenance ---
def test_state_round_trip_and_tamper_detection(tmp_path):
    s = synth({18: axis_angle((0, -1, 0), 70)}, T=3)
    rest = np.broadcast_to(np.cumsum(np.zeros((24, 3)), 0), (3, 24, 3)).copy()
    meta, arr = HS.make_state(source={"video_sha256": "x"}, subject={"identity": "TRACK_CONTINUITY_UNVERIFIED"}, frames=[79, 80, 81],
                              fps=30.0, root_cv=s["root_orientation_cv"], local23=s["local_rotation"], betas=np.zeros((3, 10)),
                              rest_joints=rest, joints24_cv=s["joints24_camera_cv_m"], translation_cv=np.zeros((3, 3)),
                              provenance={"adapter": "test"})
    m = HS.save(tmp_path / "st", meta, arr)
    meta2, arr2 = HS.load(tmp_path / "st")
    assert meta2["arrays_sha256"] == m["arrays_sha256"] and meta2["schema"] == HS.SCHEMA
    for k in arr:
        assert np.array_equal(arr[k], arr2[k])
    assert np.allclose(arr2["source_time_s"], np.array([79, 80, 81]) / 30.0)
    raw = (tmp_path / "st.npz").read_bytes()
    (tmp_path / "st.npz").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError):
        HS.load(tmp_path / "st")


def test_unavailable_fields_are_flagged_not_fabricated():
    fs = HS.FIELD_STATUS
    for k in ("per_joint_confidence", "per_frame_confidence", "visibility", "world_root_motion", "calibrated_confidence"):
        assert fs[k]["available"] is False and fs[k]["kind"] == "UNAVAILABLE"
    assert "NOT world root motion" in fs["nominal_camera_translation_m"]["verified"]
    assert fs["subject_identity"]["verified"] == "TRACK_CONTINUITY_UNVERIFIED"


def test_wham_field_inventory_accounts_for_every_native_key():
    inv = HS.inventory(["frame_ids", "pose", "trans", "pose_world", "trans_world", "betas", "verts"])
    assert "UNACCOUNTED" not in inv.values()
    assert HS.inventory(["mystery"])["mystery"] == "UNACCOUNTED"


# ----------------------------------------------------------------------------------------------- hierarchy ---
def test_smpl_hierarchy_identity():
    assert len(HS.SMPL_PARENTS) == len(HS.SMPL_NAMES) == 24 and HS.SMPL_PARENTS[0] == -1
    assert all(0 <= p < k for k, p in enumerate(HS.SMPL_PARENTS) if k)
    assert HS.SMPL_NAMES[18] == "left_elbow" and HS.SMPL_PARENTS[18] == 16 and HS.SMPL_PARENTS[20] == 18
    for b, (k, c) in {**TR.MATCHED, **TR.FULL}.items():
        assert b in RIG["bones"] and (c is None or HS.SMPL_PARENTS[c] == k)
    assert TR.MATCHED_CHANNELS[1:] == list(TR.MATCHED)


# ---------------------------------------------------------------------------------------- rotation convention ---
def test_native_rotation_convention_right_handed_and_round_trip():
    R = HS.rotvec_to_matrix(np.array([0, 0, np.pi / 2]))
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
    rng = np.random.default_rng(1)
    rv = rng.normal(size=(500, 3)) * 1.2
    rv = rv[np.linalg.norm(rv, axis=1) < np.pi - 1e-3]
    assert np.abs(HS.matrix_to_rotvec(HS.rotvec_to_matrix(rv)) - rv).max() < 1e-9
    q = HS.matrix_to_quat_wxyz(HS.rotvec_to_matrix(rv))
    assert (q[:, 0] >= 0).all() and np.allclose(TR.xyzw_to_matrix(q[:, [1, 2, 3, 0]]), HS.rotvec_to_matrix(rv), atol=1e-12)
    assert np.isnan(HS.matrix_to_quat_wxyz(np.full((3, 3), np.nan))).all()


def test_global_local_round_trip():
    rng = np.random.default_rng(2)
    L = HS.rotvec_to_matrix(rng.normal(size=(4, 23, 3)) * 0.5)
    R0 = HS.rotvec_to_matrix(rng.normal(size=(4, 3)))
    assert np.abs(HS.locals_from_globals(HS.globals_from_locals(R0, L)) - L).max() < 1e-12


# -------------------------------------------------------------------------------------------- coordinates ---
def test_coordinate_conventions():
    assert np.isclose(np.linalg.det(HS.CV_TO_CANON), 1) and np.isclose(np.linalg.det(HS.SMPL_BODY), 1)
    assert np.allclose(HS.CV_TO_CANON @ [0, -1, 0], [0, 0, 1])          # OpenCV up (-y) -> canonical up (+z)
    j = np.random.default_rng(3).normal(size=(2, 24, 3))
    c = HS.canonical_joints17(j)
    assert np.allclose(c[:, 0], 0) and c.shape == (2, 17, 3)
    # rig alignment: SMPL left hip -> armature +x, SMPL up -> armature +z, SMPL front -> armature -y
    M = A @ HS.SMPL_BODY.T
    assert (M @ [1, 0, 0])[0] > 0.99 and (M @ [0, 1, 0])[2] > 0.99 and (M @ [0, 0, 1])[1] < -0.99


# ------------------------------------------------------------------------------------- rest-frame mapping ---
def test_rest_correspondence_maps_rig_axis_onto_smpl_segment():
    s = synth()
    _, diag, P = pose(s, TR.FULL)
    M = A @ HS.SMPL_BODY.T
    for b, (k, c) in TR.FULL.items():
        if c is None:
            continue
        r = M @ HS.GENERIC_REST_OFFSETS[c]
        y = P[b][0, :, 1] / np.linalg.norm(P[b][0, :, 1])
        assert np.degrees(np.linalg.norm(np.cross(y, r / np.linalg.norm(r)))) < 5e-3, b  # float32 rest, 8-deep chains


def test_smpl_locals_are_not_copied_into_blender_channels():
    s = synth({18: axis_angle((0, -1, 0), 90)})
    vals, _, _ = pose(s)
    q_native = HS.matrix_to_quat_wxyz(s["local_rotation"][:, 17])[:, [1, 2, 3, 0]]
    assert not np.allclose(np.abs(np.sum(vals["lowerarm_l"] * q_native, axis=1)), 1, atol=1e-3)


# ----------------------------------------------------------------------------------------- FK / transport ---
def test_fk_reproduces_desired_rotations_and_transport_random_pose():
    rng = np.random.default_rng(149)
    L = HS.rotvec_to_matrix(rng.normal(size=(20, 23, 3)) * 0.4)
    T = 20
    R0 = HS.rotvec_to_matrix(rng.normal(size=(T, 3)))
    G = HS.globals_from_locals(R0, L)
    off = np.broadcast_to(HS.GENERIC_REST_OFFSETS, (T, 24, 3)).copy()
    s = {"global_rotation_cv": G, "root_orientation_cv": R0, "rest_offsets_m": off}
    for mapping in (TR.MATCHED, TR.FULL):
        _, diag, P = pose(s, mapping)
        for b in mapping:
            # BaseRig rest matrices are float32 (orthonormality ~4e-7): error accumulates with chain depth (hand ~3e-5)
            assert np.abs(P[b] - diag["W"][b]).max() < 5e-5, b
        Q = TR.native_pelvis_relative(s, A)
        M = A @ HS.SMPL_BODY.T
        for b, (k, c) in mapping.items():
            if c is None:
                continue
            d = np.einsum("tij,j->ti", Q[:, k], M @ HS.GENERIC_REST_OFFSETS[c])
            d /= np.linalg.norm(d, axis=1, keepdims=True)
            y = P[b][:, :, 1] / np.linalg.norm(P[b][:, :, 1], axis=1, keepdims=True)
            assert np.degrees(np.arcsin(np.minimum(1, np.linalg.norm(np.cross(y, d), axis=1)))).max() < 5e-3, b


def test_pelvis_yaw_moves_object_only():
    s0, s1 = synth(), synth(root=axis_angle((0, 1, 0), 90))
    v0, _, P0 = pose(s0)
    v1, _, P1 = pose(s1)
    assert HS.geodesic_deg(TR.xyzw_to_matrix(v0["__object__"]), TR.xyzw_to_matrix(v1["__object__"]))[0] == pytest.approx(90, abs=1e-6)
    for b in TR.MATCHED:
        assert np.abs(P0[b] - P1[b]).max() < 1e-9


def test_parent_composition_torso_bend_and_twist():
    bend, twist = axis_angle((1, 0, 0), 45), axis_angle((0, 1, 0), 30)
    s = synth({3: bend @ twist})
    _, diag, P = pose(s)
    _, _, P0 = pose(synth())
    E = P["spine_01"][0] @ P0["spine_01"][0].T
    M = A @ HS.SMPL_BODY.T
    assert np.allclose(E, M @ bend @ twist @ M.T, atol=1e-5)                       # whole thorax carried by spine_01
    for b in LIMBS_LEGS:
        assert np.abs(P[b] - P0[b]).max() < 1e-9                                     # legs are pelvis children
    assert HS.geodesic_deg(P["upperarm_l"][0], P0["upperarm_l"][0]) > 1               # arm follows its native global


LIMBS_LEGS = ("thigh_l", "calf_l", "thigh_r", "calf_r")


# ---------------------------------------------------------------------------------------- twist / hinge ---
@pytest.mark.parametrize("joint,bone,child,deg", [(18, "lowerarm_l", 20, 60), (1, "thigh_l", 4, 40), (16, "upperarm_l", 18, -35)])
def test_twist_about_segment_axis_is_preserved_without_swing(joint, bone, child, deg):
    ax = HS.GENERIC_REST_OFFSETS[child]
    _, _, P0 = pose(synth())
    _, _, P1 = pose(synth({joint: axis_angle(ax, deg)}))
    d, tw, full = TR.swing_twist(P0[bone], P1[bone])
    assert d[0] < 1e-4 and abs(abs(tw[0]) - abs(deg)) < 0.01 and abs(full[0] - abs(deg)) < 0.01


def hinge_off_axis_deg(prox, dist, joint, axis, deg):
    """Angle between the armature-space rotation axis of the distal bone (flexion deg vs a small reference flexion,
    proximal bone unchanged) and the rig's own hinge n = y_prox x y_dist carried by the posed proximal bone."""
    _, _, P0 = pose(synth({joint: axis_angle(axis, 1.0)}), TR.FULL)
    _, _, P1 = pose(synth({joint: axis_angle(axis, deg)}), TR.FULL)
    assert np.abs(P0[prox] - P1[prox]).max() < 1e-12
    E = P1[dist][0] @ np.linalg.inv(P0[dist][0])
    rv = HS.matrix_to_rotvec(E)
    n_rig = np.cross(RIG["bones"][prox]["R"][:, 1], RIG["bones"][dist]["R"][:, 1])
    n_posed = P1[prox][0] @ np.linalg.inv(RIG["bones"][prox]["R"]) @ n_rig
    c = abs(rv @ n_posed) / (np.linalg.norm(rv) * np.linalg.norm(n_posed))
    return float(np.degrees(np.arccos(min(1.0, c))))


@pytest.mark.parametrize("deg", [30, 90, 130])
def test_elbow_flexion_stays_on_rig_hinge(deg):
    assert hinge_off_axis_deg("upperarm_l", "lowerarm_l", 18, (0, -1, 0), deg) < 0.01
    assert hinge_off_axis_deg("upperarm_r", "lowerarm_r", 19, (0, 1, 0), deg) < 0.02


def test_knee_hinge_residual_is_constant_skeleton_mismatch():
    offs = [hinge_off_axis_deg("thigh_l", "calf_l", 4, (1, 0, 0), d) for d in (30, 90, 120)]
    assert max(offs) < 5.0 and np.ptp(offs) < 0.05          # declared ~4.4 deg constant (SMPL rest valgus vs rig)


# ------------------------------------------------------------------------------------------- reversibility ---
def test_native_rotation_recoverable_from_channels():
    rng = np.random.default_rng(7)
    T = 10
    L = HS.rotvec_to_matrix(rng.normal(size=(T, 23, 3)) * 0.5)
    R0 = HS.rotvec_to_matrix(rng.normal(size=(T, 3)))
    s = {"global_rotation_cv": HS.globals_from_locals(R0, L), "root_orientation_cv": R0,
         "rest_offsets_m": np.broadcast_to(HS.GENERIC_REST_OFFSETS, (T, 24, 3)).copy()}
    vals, diag, _ = pose(s, TR.FULL)
    P, _, _ = TR.armature_fk(RIG, TR.values_to_basis(vals, ["__object__", *TR.FULL]))
    Q = TR.native_pelvis_relative(s, A)
    for b, (k, _) in TR.FULL.items():
        rec = P[b] @ RIG["bones"][b]["R"].T @ np.swapaxes(diag["D"][b], -1, -2)
        assert HS.geodesic_deg(rec, Q[:, k]).max() < 2e-3, b
    Rp = HS.SMPL_BODY.T @ A.T @ TR.xyzw_to_matrix(vals["__object__"]) @ A @ HS.SMPL_BODY.T
    assert np.abs(HS.CV_TO_CANON.T @ (A.T @ TR.xyzw_to_matrix(vals["__object__"]) @ A) @ HS.SMPL_BODY.T - R0).max() < 1e-9
    del Rp


# ------------------------------------------------------------------------------------ reference isolation ---
def test_reference_isolation_in_referenced_evaluation():
    tree = ast.parse((ROOT / "scripts/w149_native.py").read_text(encoding="utf-8"))
    forbidden = {"raw", "raws", "pg", "Mg", "Gg", "Gg_world", "Jg_world", "Jg_cam", "Rwc", "root_cam", "st_g", "j17g", "Rpg", "Rtg"}
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("st_w", "bw_v", "Mw", "Gw", "Jw", "j17w", "Rpw", "Rtw")
                                                for t in node.targets):
            found = True
            names = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
            assert not names & forbidden, ast.unparse(node)
    assert found
    # the transfer itself consumes only the declared state fields
    s = synth()
    TR.transfer({k: s[k] for k in ("global_rotation_cv", "root_orientation_cv", "rest_offsets_m")}, RIG, A)


# ------------------------------------------------------------------------------------- H4 boundary audit ---
C_PATH = ("scripts/w149_state.py", "scripts/w149_transfer.py")
FORBIDDEN = ("w102", "w105", "w121", "w116", "run_", "motion.torso_frame", "w146b", "w126", "perception", "generator", "vlm")


def test_c_path_static_import_audit():
    for f in C_PATH:
        tree = ast.parse((ROOT / f).read_text(encoding="utf-8"))
        mods = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                mods |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                mods.add(n.module or "")
        assert not [m for m in mods if any(m.startswith(x) or x in m.split(".") for x in FORBIDDEN)], (f, mods)
    text = (ROOT / "scripts/w149_transfer.py").read_text(encoding="utf-8") + (ROOT / "scripts/w149_state.py").read_text(encoding="utf-8")
    assert "observations_predictions" not in text and "m1s0" not in text


def test_c_path_runtime_module_audit():
    code = ("import sys; sys.path[:0]=['scripts','src']; import w149_transfer as T; T.rig_alignment(); T.load_rig(); "
            "bad=[m for m in sys.modules if m.startswith(('w102','w105','w121','w116','run_','w146','motion.torso_frame'))]; print(bad); "
            "sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_no_production_source_changes():
    r = subprocess.run(["git", "status", "--porcelain", "--", "src", "docs/next_batch.md", "scripts/batch_automation.py"], cwd=ROOT,
                       capture_output=True, text=True)
    changed = [ln for ln in r.stdout.splitlines() if not ln.endswith("docs/next_batch.md")]  # externally edited, untouched by W149
    assert changed == []


# --------------------------------------------------------------- run artefacts (skip without private result/) ---
needs_run = pytest.mark.skipif(not (OUT / "analysis.json").exists(), reason="W149 private run artefacts absent")


@needs_run
def test_s1_frame_action_mapping_and_adapter_authentication():
    rep = json.loads((OUT / "s1_adapter_report.json").read_text())
    assert rep["pinned_state_sha256_ok"] and rep["authentication"]["source_frames_equal"]
    assert rep["authentication"]["local_rotation_max_abs"] < 1e-6 and rep["authentication"]["joints17_max_abs_m"] < 1e-5
    meta, arr = HS.load(OUT / "s1_state")
    assert np.array_equal(arr["source_frame"], np.arange(79, 319)) and meta["fps"] == 30.0
    st = json.loads((OUT / "action_c_state_for_blender.json").read_text())["states"]["action_c"]
    assert st["frames"][0] - 78 == 1 and st["frames"][-1] - 78 == 240


@needs_run
def test_fresh_process_blender_readback_and_historical_preservation():
    an = json.loads((OUT / "analysis.json").read_text())
    for n in ("C", "C_full"):
        L = an["level1"][n]
        assert L["blender_vs_python_armature_fk_max_m"] < 1e-5 and L["build_equals_readback"] and L["frames"] == 240
        assert L["non_integer_keys"] == 0 and not L["object_location_keyed"] and L["bone_length_max_abs_change_m"] < 1e-6
    assert an["level1"]["C_data_paths_equal_B"]
    assert all(an["level1"]["historical_preservation"].values())
    assert an["level2_source_fidelity"]["object_C_equals_B_min_abs_dot"] > 1 - 1e-9
    assert an["level2_source_fidelity"]["C"]["native_rotation_recovered_from_blender_keys_max_deg"] < 1e-2
