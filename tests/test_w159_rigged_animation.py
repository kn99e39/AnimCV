"""W159 Rigged Animation Readiness: synthetic rig / rotation contract tests (no Blender, no licensed body model).

Real-video animation quality is NOT tested here; it is evidenced by result/w159 (private) and the worklog."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import w159_core as K  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.chain import CHAIN_SCOPES, chain_transfer  # noqa: E402
from hmr_native.rotation import geodesic_deg, rotvec_to_matrix, swing_twist, xyzw_to_matrix  # noqa: E402
from hmr_native.skeleton import SMPL24  # noqa: E402

DECL = json.loads((ROOT / "examples/experimental_body_frame/w159_declaration.json").read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rest_offsets(T=1):
    """A plausible SMPL-like rest skeleton (m) in SMPL model axes (+x left, +y up, +z front); no licensed data."""
    J = np.zeros((24, 3))
    J[1], J[2], J[3] = (0.06, -0.09, 0), (-0.06, -0.09, 0), (0, 0.11, -0.02)
    J[4], J[5], J[6] = J[1] + (0.04, -0.38, 0), J[2] + (-0.04, -0.38, 0), J[3] + (0, 0.14, 0.01)
    J[7], J[8], J[9] = J[4] + (-0.01, -0.40, -0.04), J[5] + (0.01, -0.40, -0.04), J[6] + (0, 0.06, 0.02)
    J[10], J[11], J[12] = J[7] + (0.02, -0.06, 0.12), J[8] + (-0.02, -0.06, 0.12), J[9] + (0, 0.22, -0.03)
    J[13], J[14], J[15] = J[9] + (0.08, 0.12, -0.02), J[9] + (-0.08, 0.12, -0.02), J[12] + (0, 0.09, 0.05)
    J[16], J[17] = J[13] + (0.10, 0.03, 0), J[14] + (-0.10, 0.03, 0)
    J[18], J[19] = J[16] + (0.26, 0, -0.02), J[17] + (-0.26, 0, -0.02)
    J[20], J[21] = J[18] + (0.25, 0.01, 0), J[19] + (-0.25, 0.01, 0)
    J[22], J[23] = J[20] + (0.08, -0.01, 0), J[21] + (-0.08, -0.01, 0)
    off = np.zeros_like(J)
    off[1:] = J[1:] - J[list(SMPL24.parents[1:])]
    return np.broadcast_to(off, (T, 24, 3)).copy()


def random_motion(T=40, seed=0, scale=0.5):
    rng = np.random.default_rng(seed)
    root = rotvec_to_matrix(rng.normal(0, 1.0, (T, 3)))
    local = rotvec_to_matrix(rng.normal(0, scale, (T, 23, 3)))
    return root, local, rest_offsets(T)


def make_state(root, local, rest, frames=None):
    T = len(root)
    frames = np.arange(T) * 5 if frames is None else frames
    P, _ = K.fk_rr(root, local, rest)
    fs = {k: S.field_status(True, "INFERRED_BY_MODEL") for k in ("root_orientation", "local_rotation")}
    return S.build(skeleton=SMPL24, source={"test": True}, subject={}, fps=30.0, frames=frames, root=root, local=local, joints=P,
                   rest_offsets=rest, translation=np.zeros((T, 3)), coordinates={"root": "camera_cv"}, field_status_=fs, provenance={})


# ------------------------------------------------------------------------------------------- mapping ---------
def test_joint_mapping_and_hierarchy():
    import w157_semantics as SEM
    assert K.SMPL24_TO_17 == tuple(SEM.SMPL24_TO_17)
    assert all(SMPL24.parents[c] == k for k, c in K.SWING.items())          # every swing is a real parent -> child bone
    prof = {b: (j, c) for b, j, c in CHAIN_SCOPES["full_chain"].base.bones}
    for bone, (k, c) in K.LIMB_JOINTS.items():                                # rig limb bones = the same SMPL segments
        assert prof[bone] == (SMPL24.joint_names[k], SMPL24.joint_names[c])
    assert set(K.J17) == set(K.SMPL24_TO_17) and len(K.J17) == 17


def test_rig_asset_and_code_pins():
    assert sha(TR.BASERIG_FBX) == DECL["asset"]["fbx_sha256"] == TR.RIG_PINS["fbx"]
    assert sha(TR.BASERIG_REST_JSON) == DECL["asset"]["rest_json_sha256"] == TR.RIG_PINS["rest_json"]
    assert sha(ROOT / "src/hmr_native/chain.py").startswith("a1a3d541")       # W151 candidate unchanged
    assert TR.BASERIG_FBX.name == "BaseRig_Skinned.fbx"


def test_rest_bind_consistency():
    """Rest JSON bones load into a tree with unit-orthonormal rest frames; identity basis gives the rest pose."""
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    for b in rig.bones.values():
        assert np.allclose(b["R"].T @ b["R"], np.eye(3), atol=1e-9) and abs(np.linalg.det(b["R"]) - 1) < 1e-9
    P, H, Tl = TR.armature_fk(rig, {}, T=1)
    for n, b in rig.bones.items():
        assert np.allclose(H[n][0], b["head"], atol=1e-6)
        assert abs(np.linalg.norm(Tl[n][0] - H[n][0]) - b["len"]) < 1e-9


# ------------------------------------------------------------------------------------------- conversion ------
def test_swing_identity_noop():
    root, local, rest = random_motion()
    P, _ = K.fk_rr(root, local, rest)
    r2, l2, rep = K.swing_on_native(root, local, rest, P[:, list(K.SMPL24_TO_17)])
    assert np.abs(r2 - root).max() < 1e-9 and np.abs(l2 - local).max() < 1e-9
    assert rep["direction_residual_deg_max"] < 1e-6


def test_swing_matches_directions_preserves_lengths_and_twist():
    root, local, rest = random_motion(seed=1)
    P, G = K.fk_rr(root, local, rest)
    rng = np.random.default_rng(2)
    Y = P[:, list(K.SMPL24_TO_17)] + rng.normal(0, 0.04, (len(P), 17, 3))
    Y -= Y[:, :1]
    r2, l2, rep = K.swing_on_native(root, local, rest, Y)
    P2, G2 = K.fk_rr(r2, l2, rest)
    assert rep["direction_residual_deg_max"] < 1e-6
    for k, p in enumerate(SMPL24.parents):
        if p >= 0:
            assert np.allclose(np.linalg.norm(P2[:, k] - P2[:, p], axis=-1), np.linalg.norm(P[:, k] - P[:, p], axis=-1), atol=1e-12)
    # parents of unobservable segments keep their locals (spine2, collars, ankles, wrists, hands, feet, head)
    for k in (6, 7, 8, 10, 11, 13, 14, 15, 20, 21, 22, 23):
        assert np.allclose(l2[:, k - 1], local[:, k - 1], atol=1e-12)


def test_swing_is_pure_swing_about_segment():
    """For a swung limb joint whose parent is unchanged, G' = MinRot(d, d') G exactly (no added twist)."""
    root, local, rest = random_motion(seed=3)
    P, G = K.fk_rr(root, local, rest)
    Y = P[:, list(K.SMPL24_TO_17)].copy()
    Y[:, K.J17[20]] += np.array([0.05, -0.03, 0.04])        # move only the left wrist -> only the left elbow swings
    r2, l2, _ = K.swing_on_native(root, local, rest, Y)
    P2, G2 = K.fk_rr(r2, l2, rest)
    k, c = 18, 20
    R = K.min_rot(G[:, k] @ rest[0, c], Y[:, K.J17[c]] - Y[:, K.J17[k]])
    assert np.allclose(R @ G[:, k], G2[:, k], atol=1e-9)
    others = [j for j in range(24) if j not in (18, 20, 22)]
    assert np.allclose(G2[:, others], G[:, others], atol=1e-12)


def test_min_rot_and_kabsch():
    a = np.array([[0.0, 0, 1], [1.0, 0, 0]])
    b = np.array([[0.0, 0, -1], [0.0, 1, 0]])
    R = K.min_rot(a, b)
    assert np.allclose(np.einsum("tij,tj->ti", R, a), b, atol=1e-12)
    assert np.allclose(R @ np.swapaxes(R, -1, -2), np.eye(3), atol=1e-12)
    Rt = rotvec_to_matrix(np.array([[0.3, -0.2, 0.9]]))
    V = np.random.default_rng(0).normal(size=(1, 5, 3))
    U = np.einsum("tij,tkj->tki", Rt, V)
    assert geodesic_deg(K.kabsch(V, U), Rt).max() < 1e-9


# ------------------------------------------------------------------------------------------- rig level -------
def test_noop_state_gives_identical_rig_channels():
    root, local, rest = random_motion(seed=4, scale=0.3)
    st = make_state(root, local, rest)
    P, _ = K.fk_rr(root, local, rest)
    r2, l2, _ = K.swing_on_native(root, local, rest, P[:, list(K.SMPL24_TO_17)])
    st2 = make_state(r2, l2, rest)
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    _, A = TR.rig_alignment()
    v1 = chain_transfer(st, rig, A, CHAIN_SCOPES["full_chain"]).values
    v2 = chain_transfer(st2, rig, A, CHAIN_SCOPES["full_chain"]).values
    for ch in v1:
        assert np.allclose(xyzw_to_matrix(np.asarray(v1[ch])), xyzw_to_matrix(np.asarray(v2[ch])), atol=1e-9)


def test_rig_bone_lengths_preserved_under_correction():
    root, local, rest = random_motion(seed=5, scale=0.3)
    P, _ = K.fk_rr(root, local, rest)
    Y = P[:, list(K.SMPL24_TO_17)] * np.random.default_rng(6).uniform(0.85, 1.15, (len(P), 17, 1))   # fluctuating "bones"
    r2, l2, _ = K.swing_on_native(root, local, rest, Y - Y[:, :1])
    st = make_state(r2, l2, rest)
    rig = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
    _, A = TR.rig_alignment()
    res = chain_transfer(st, rig, A, CHAIN_SCOPES["full_chain"])
    basis = {c: xyzw_to_matrix(np.asarray(res.values[c])) for c in CHAIN_SCOPES["full_chain"].channels if c != "__object__"}
    _, H, Tl = TR.armature_fk(rig, basis, T=st.frames)
    for n, b in rig.bones.items():
        assert np.abs(np.linalg.norm(Tl[n] - H[n], axis=-1) - b["len"]).max() < 1e-9


# ------------------------------------------------------------------------------------------- time ------------
def test_slerp_resample_keys_midpoints_and_holds():
    R = rotvec_to_matrix(np.array([[0, 0, 0], [0, 0, 1.0], [0, 0, 1.5], [0, 0, 3.0]]))
    fr = np.array([0, 5, 10, 40])
    out, flags = K.slerp_resample(fr, R, np.arange(0, 41), max_gap=15)
    assert np.allclose(out[[0, 5, 10, 40]], R, atol=1e-12) and (flags[[0, 5, 10, 40]] == 0).all()
    assert geodesic_deg(out[2:3], rotvec_to_matrix(np.array([[0, 0, 0.4]]))).max() < 1e-9
    assert (flags[11:40] == 2).all() and np.allclose(out[11:40], R[2], atol=1e-12)      # 30-frame gap held, not invented


def test_state_timestamps_and_playback_rate():
    root, local, rest = random_motion(T=10, seed=7)
    st = make_state(root, local, rest, frames=np.array([3, 8, 13, 18, 23, 28, 33, 38, 43, 48]))
    st.validate()
    assert np.allclose(st.arrays["source_time_s"], st.arrays["source_frame"] / 30.0)
    # Blender frame rule used by every group: native frame - first + 1 at 30 fps -> 6 fps keys keep their real spacing
    bf = st.arrays["source_frame"] - st.arrays["source_frame"][0] + 1
    assert list(np.diff(bf)) == [5] * 9


def test_angular_speed_and_path_ratio():
    R = rotvec_to_matrix(np.array([[0, 0, 0], [0, 0, np.pi / 6]]))
    assert np.allclose(K.angular_speed_deg_s(R, np.array([0, 1 / 30.0])), 900.0)
    P = np.array([[0, 0, 0], [1.0, 0, 0], [1, 1, 0]])
    assert K.path_ratio(P, P) == 1.0 and K.path_ratio(0.5 * P, P) == 0.5


def test_stage0_evidence_if_present():
    p = ROOT / "result/w159/stage0/stage0.json"
    if not p.exists():
        pytest.skip("private Stage-0 evidence not on this machine")
    rep = json.loads(p.read_text())
    # Blender build / readback contract holds
    assert rep["pass"]["blender_vs_python"] and rep["blender_vs_python_bone_vector_max_m"] <= 1e-4
    # declared verdict for the EXISTING exporter is recorded as-is (FAIL at 1.6 mm > 1 mm; tolerance not changed) and
    # the attribution run (curve simplification off) closes the gap -> the loss is the exporter's key simplification
    assert set(rep["pass"]) == {"blender_vs_python", "reimport_skinned", "reimport_bound"}
    for k in ("re_skinned_s0", "re_bound_s0"):
        assert rep[k]["bone_head_max_dev_m"] <= 1e-5 and rep[k]["vertex_max_dev_m"] <= 1e-5 and rep[k]["meshes"]
    assert rep["re_bound"]["target_bones_missing_in_animation"] == []


def test_display_flags_recomputable_from_keys():
    # compose recomputes the held / interpolated flags from the keyed frames alone (rotations are irrelevant to flags)
    kf = np.array([0, 5, 10, 40, 45])
    out = np.arange(0, 46)
    _, f_id = K.slerp_resample(kf, np.broadcast_to(np.eye(3), (5, 3, 3)), out, 15)
    _, f_rnd = K.slerp_resample(kf, rotvec_to_matrix(np.random.default_rng(3).normal(size=(5, 3))), out, 15)
    assert np.array_equal(f_id, f_rnd)
    assert set(np.where(f_id == 2)[0]) == set(range(11, 40)) and set(np.where(f_id == 0)[0]) == set(kf)


def test_committed_evidence_is_aggregate_only():
    p = ROOT / "examples/experimental_body_frame/w159_result.json"
    if not p.exists():
        pytest.skip("evidence not generated yet")
    ev = json.loads(p.read_text())
    assert p.stat().st_size < 2_000_000

    def walk(o, path=""):
        if isinstance(o, dict):
            for k, v in o.items():
                assert not str(k).startswith("_"), path + "/" + k
                walk(v, path + "/" + str(k))
        elif isinstance(o, list):
            # no per-frame arrays: long lists may only hold records (file / job metadata), never numbers
            assert len(o) <= 64 or all(isinstance(v, dict) for v in o), path
            for v in o:
                walk(v, path)
    walk(ev)
    decl = ROOT / "examples/experimental_body_frame/w159_declaration.json"
    assert ev["declaration"]["sha256"] == hashlib.sha256(decl.read_bytes()).hexdigest()
