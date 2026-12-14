"""W150 tests: the opt-in ``src/hmr_native`` foundation (backend contract, Human Motion State, reusable BaseRig transfer,
editable Action) and the W150 evidence artefacts.

Synthetic controls use the hand-authored generic SMPL-24 rest offsets of W149 (no licensed model).  Tests that read W150
run artefacts (private ``result/w150``) skip when that tree is absent; they are reported as SKIPPED, never as PASS.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import SCHEMA  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.backends import BackendError, BackendUnavailable, NativeOutput, get_backend  # noqa: E402
from hmr_native.backends.base import ReconstructionBackend, sha256_file  # noqa: E402
from hmr_native.backends.wham import NATIVE_FIELD_PLAN, WhamBackend, native_inventory  # noqa: E402
from hmr_native.profiles import SCOPES, SMPL24_BASERIG_FULL, SMPL24_BASERIG_MATCHED  # noqa: E402
from hmr_native.rotation import (geodesic_deg, orthonormal_error, polar_so3, quat_xyzw, rotvec_to_matrix,  # noqa: E402
                                 vector_angle_deg, xyzw_to_matrix)
from hmr_native.skeleton import SMPL24, SkeletonSpec, fk_positions, globals_from_locals, locals_from_globals  # noqa: E402

GENERIC = __import__("w149_state").GENERIC_REST_OFFSETS
RIG = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
RIG_NONE = TR.load_rig(TR.BASERIG_REST_JSON, "none")
AL, A = TR.rig_alignment()
OUT = ROOT / "result/w150"
DECL = ROOT / "examples/experimental_body_frame/w150_declaration.json"


def axis_angle(axis, deg):
    a = np.asarray(axis, float)
    return rotvec_to_matrix(a / np.linalg.norm(a) * np.radians(deg))


def synth(T=4, seed=0, scale=0.6, frames=None, root=None, local=None):
    rng = np.random.default_rng(seed)
    L = rotvec_to_matrix(rng.normal(scale=scale, size=(T, 23, 3))) if local is None else local
    R0 = rotvec_to_matrix(rng.normal(scale=1.0, size=(T, 3))) if root is None else root
    G = globals_from_locals(SMPL24.parents, R0, L)
    off = np.broadcast_to(GENERIC, (T, 24, 3)).copy()
    tr = np.tile([0.1, 0.2, 3.0], (T, 1))
    J = fk_positions(SMPL24.parents, G, off, tr)
    fs = {k: S.field_status(True, "INFERRED_BY_MODEL") for k in ("source_frame", "root_orientation", "local_rotation", "global_rotation",
                                                                 "joints", "rest_offsets")}
    fs["translation"] = S.field_status(True, "NOMINAL", "NOT world root motion")
    return S.build(skeleton=SMPL24, source={"synthetic": True}, subject={"id": 0}, fps=30.0,
                   frames=np.arange(10, 10 + T) if frames is None else frames, root=R0, local=L, joints=J, rest_offsets=off,
                   translation=tr, coordinates={"root": "camera_cv", "joints": "camera_cv"}, field_status_=fs, provenance={"test": True})


def seg_dirs(st, profile):
    """Native segment directions in armature axes (pelvis-relative), per driven bone."""
    M = A @ TR.BODY_AXES["smpl24_v1"].T
    G0, J = st.arrays["global_rotation"][:, 0], st.arrays["joints"]
    return {b: np.einsum("ij,tkj,tk->ti", M, G0, J[:, SMPL24.index(c)] - J[:, SMPL24.index(j)]) for b, j, c in profile.bones if c is not None}


# ---------------------------------------------------------------------------------------------- backend contract ---
def test_backend_registry_and_unavailable_backend():
    with pytest.raises(BackendUnavailable):
        get_backend("no_such_backend")
    assert isinstance(get_backend("wham"), WhamBackend) and issubclass(WhamBackend, ReconstructionBackend)


def test_wham_backend_reports_missing_payloads_without_running(tmp_path):
    b = WhamBackend(wham_root=tmp_path / "absent", smpl_model=tmp_path / "absent.pkl")
    with pytest.raises(BackendUnavailable) as e:
        b.check_available()
    assert "demo.py" in str(e.value) and "SMPL" in str(e.value)
    (tmp_path / "m.pkl").write_bytes(b"not the pinned model")
    with pytest.raises(BackendUnavailable, match="differs from the W146A pin"):
        WhamBackend(smpl_model=tmp_path / "m.pkl").check_available(need_inference=False)


def test_subject_selection_is_declared_and_reference_free():
    tracks = [{"track_id": 3, "count": 10}, {"track_id": 1, "count": 12}, {"track_id": 0, "count": 12}]
    assert ReconstructionBackend.select_subject(tracks, "longest") == 0  # most frames; tie -> lowest id
    assert ReconstructionBackend.select_subject(tracks, 3) == 3
    with pytest.raises(BackendError):
        ReconstructionBackend.select_subject(tracks, 7)
    with pytest.raises(BackendError):
        ReconstructionBackend.select_subject([], "longest")


def test_native_output_detects_post_inference_change(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"native")
    no = NativeOutput("wham", str(tmp_path), {"a.bin": sha256_file(tmp_path / "a.bin")}, {"p": 1}, [{"track_id": 0}])
    no.write(tmp_path / "native_output.json")
    back = NativeOutput.read(tmp_path / "native_output.json")
    assert back.verify()
    (tmp_path / "a.bin").write_bytes(b"changed")
    with pytest.raises(BackendError):
        back.verify()


def test_wham_native_inventory_accounts_for_every_released_key():
    inv = native_inventory(["frame_ids", "pose", "trans", "pose_world", "trans_world", "betas", "verts"])
    assert "UNACCOUNTED" not in inv.values()
    assert native_inventory(["new_key"]) == {"new_key": "UNACCOUNTED"}
    assert set(NATIVE_FIELD_PLAN) >= {"pose", "betas", "trans", "frame_ids"}


# -------------------------------------------------------------------------------------- Human Motion State ---
def test_state_round_trip_tamper_and_no_overwrite(tmp_path):
    st = synth()
    digest = S.save(st, tmp_path / "s")
    back = S.load(tmp_path / "s")
    assert back.meta["schema"] == SCHEMA and back.meta["arrays_sha256"] == digest
    for k in S.COMMON_ARRAYS:
        assert np.array_equal(back.arrays[k], st.arrays[k])
    with pytest.raises(FileExistsError):
        S.save(synth(), tmp_path / "s")
    raw = (tmp_path / "s/state.npz").read_bytes()
    (tmp_path / "s/state.npz").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(S.StateContractError):
        S.load(tmp_path / "s")


def test_backend_payload_is_hash_bound(tmp_path):
    st = synth()
    st.meta["backend_payload"] = S.save_payload(tmp_path / "s", "payload.npz", {"x": np.arange(3)}, "test payload")
    S.save(st, tmp_path / "s")
    S.load(tmp_path / "s")
    np.savez(tmp_path / "s/payload.npz", x=np.arange(4))
    with pytest.raises(S.StateContractError, match="payload"):
        S.load(tmp_path / "s")


def test_time_units_and_coordinates_are_explicit():
    st = synth(frames=np.array([5, 6, 8, 9]))
    t = st.meta["time"]
    assert t["first"] == 5 and t["last"] == 9 and t["count"] == 4 and t["contiguous"] is False
    assert np.allclose(st.arrays["source_time_s"], np.array([5, 6, 8, 9]) / 30.0)
    assert st.meta["units"] == {"length": "m", "time": "s", "rotation": "matrix SO(3)"}
    assert st.meta["coordinates"]["root"] == "camera_cv"


@pytest.mark.parametrize("breaker, message", [
    (lambda a, m: a["joints"].__setitem__((0, 3, 0), np.nan), "non-finite"),
    (lambda a, m: a["source_frame"].__setitem__(1, a["source_frame"][0]), "strictly increasing"),
    (lambda a, m: a["source_time_s"].__setitem__(0, 99.0), "time"),
    (lambda a, m: a["local_rotation"].__setitem__((0, 2), np.eye(3) * 1.01), "SO\\(3\\)"),
    (lambda a, m: a["global_rotation"].__setitem__((0, 5), np.eye(3)), "tree"),
    (lambda a, m: m["field_status"].pop("visibility"), "must be declared"),
    (lambda a, m: m["field_status"].__setitem__("joints", {**m["field_status"]["joints"], "calibrated": True}), "calibration"),
    (lambda a, m: m["field_status"].__setitem__("visibility", {**m["field_status"]["visibility"], "available": True}), "inconsistent"),
])
def test_validate_rejects_contract_violations(breaker, message):
    st = synth()
    st.validate()
    breaker(st.arrays, st.meta)
    with pytest.raises(S.StateContractError, match=message):
        st.validate()


def test_optional_fields_default_to_unavailable_not_fabricated():
    st = synth()
    for k in S.OPTIONAL_FIELDS:
        assert st.meta["field_status"][k]["available"] is False and st.meta["field_status"][k]["kind"] == "UNAVAILABLE"
    for k in S.OPTIONAL_FIELDS:
        assert k not in st.arrays
    with pytest.raises(S.StateContractError):
        S.field_status(False, "INFERRED_BY_MODEL")


def test_numerical_validity_is_not_reliability():
    nv = synth().meta["numerical_validity"]
    assert nv["all_finite"] and nv["native_fk_reproduces_joints_max_m"] < 1e-12
    assert "NOT reliability" in nv["meaning"]


def test_subset_keeps_frame_identity():
    st = synth(T=6)
    sub = st.subset([11, 13, 14])
    assert sub.arrays["source_frame"].tolist() == [11, 13, 14]
    assert np.array_equal(sub.arrays["local_rotation"], st.arrays["local_rotation"][[1, 3, 4]])


# --------------------------------------------------------------------------------- rotation / skeleton semantics ---
def test_native_rotation_preserved_one_to_one_and_tree_round_trip():
    rng = np.random.default_rng(3)
    rv = rng.normal(scale=0.8, size=(5, 24, 3))
    M = rotvec_to_matrix(rv)
    assert orthonormal_error(M)[0] < 1e-12
    G = globals_from_locals(SMPL24.parents, M[:, 0], M[:, 1:])
    L = locals_from_globals(SMPL24.parents, G)
    assert np.abs(L - M[:, 1:]).max() < 1e-12
    q = quat_xyzw(M.reshape(-1, 3, 3), continuity=False)
    assert geodesic_deg(xyzw_to_matrix(q), M.reshape(-1, 3, 3)).max() < 1e-5   # arccos resolution ~1e-6 deg


def test_polar_projection_is_nearest_proper_rotation():
    R = axis_angle((1, 2, 3), 40)
    noisy = R + 1e-6 * np.random.default_rng(0).normal(size=(3, 3))
    P = polar_so3(noisy)
    assert orthonormal_error(P)[0] < 1e-14 and np.linalg.det(P) > 0 and geodesic_deg(P, R) < 1e-3
    refl = np.diag([1.0, 1.0, -1.0]) @ R
    assert np.linalg.det(polar_so3(refl)) > 0


def test_skeleton_spec_validation_and_serialisation():
    with pytest.raises(ValueError):
        SkeletonSpec("bad", ("a", "b"), (-1, 5), "x", {}, {})
    back = SkeletonSpec.from_dict(SMPL24.to_dict())
    assert back == SMPL24 and SMPL24.hinge_axis("left_knee") is not None


# ------------------------------------------------------------------------------------------- reusable transfer ---
@pytest.mark.parametrize("profile", [SMPL24_BASERIG_MATCHED, SMPL24_BASERIG_FULL], ids=["matched", "full"])
def test_transfer_drives_rig_axis_onto_native_segment_and_is_reversible(profile):
    st = synth(T=6, seed=7)
    res = TR.transfer(st, RIG, A, profile, continuity=False)
    basis = {c: xyzw_to_matrix(np.asarray(res.values[c])) for c in profile.channels if c != "__object__"}
    P, _, _ = TR.armature_fk(RIG, basis, T=st.frames)
    for b, seg in seg_dirs(st, profile).items():
        assert vector_angle_deg(P[b][:, :, 1], seg).max() < 1e-6, b
    rec = TR.recover_native(res, RIG, profile, st)
    for b, j, _ in profile.bones:
        assert geodesic_deg(rec[b], res.Q[:, SMPL24.index(j)]).max() < 1e-5, b   # arccos resolution ~1e-6 deg


def test_world_map_is_alignment_times_camera_axes():
    """Object rotation x pelvis-relative armature pose = A . CV_TO_CANON . camera (the rotation-only placement)."""
    st = synth(T=3, seed=11)
    res = TR.transfer(st, RIG, A, SMPL24_BASERIG_FULL, continuity=False)
    obj = xyzw_to_matrix(np.asarray(res.values["__object__"]))
    J = st.arrays["joints"]
    segs = seg_dirs(st, SMPL24_BASERIG_FULL)
    for b, j, c in SMPL24_BASERIG_FULL.bones:
        if c is None:
            continue
        seg = segs[b]
        cam = J[:, SMPL24.index(c)] - J[:, SMPL24.index(j)]
        assert vector_angle_deg(np.einsum("tij,tj->ti", obj, seg), (A @ TR.CV_TO_CANON @ cam.T).T).max() < 1e-6
    assert res.provenance["translation_keyed"] is False


def test_rest_projection_none_vs_polar_attribution():
    assert orthonormal_error(np.stack([b["R"] for b in RIG_NONE.bones.values()]))[0] > 1e-8   # float32 rest (W149)
    assert orthonormal_error(np.stack([b["R"] for b in RIG.bones.values()]))[0] < 1e-12
    st = synth(T=4, seed=5)
    a = TR.transfer(st, RIG_NONE, A, SMPL24_BASERIG_FULL, continuity=False)
    b = TR.transfer(st, RIG, A, SMPL24_BASERIG_FULL, continuity=False)
    diff = max(geodesic_deg(xyzw_to_matrix(np.asarray(a.values[c])), xyzw_to_matrix(np.asarray(b.values[c]))).max() for c in a.values)
    assert diff < 1e-2


def test_profiles_scope_and_declared_unsupported():
    assert set(SCOPES) == {"matched", "full"}
    full = [b for b, _, _ in SMPL24_BASERIG_FULL.bones]
    assert len(full) == 19 and not [b for b in full if any(f in b for f in ("index", "middle", "ring", "pinky", "thumb"))]
    assert [b for b, _, _ in SMPL24_BASERIG_MATCHED.bones] == ["spine_01", "thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l"]
    for p in (SMPL24_BASERIG_MATCHED, SMPL24_BASERIG_FULL):
        names = " ".join(n for n, _ in p.unsupported)
        assert "fingers" in names and "toes" in names and "root translation" in names


def test_transfer_rejects_foreign_skeleton():
    st = synth()
    other = SkeletonSpec("other_v1", SMPL24.joint_names, SMPL24.parents, SMPL24.rest_frame, SMPL24.model_axes, SMPL24.hinge_axes)
    st.meta["skeleton"] = other.to_dict()
    with pytest.raises((ValueError, KeyError)):
        TR.transfer(S.HumanMotionState(st.meta, st.arrays), RIG, A, SMPL24_BASERIG_FULL)


# ------------------------------------------------------------------------------------------------ ownership ---
FORBIDDEN = ("w102", "w105", "w116", "w121", "w126", "w146", "w149", "run_", "motion.torso_frame", "framepose.s0")


def _imports(path):
    mods = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(("." * n.level) + (n.module or ""))
    return mods


def test_hmr_native_static_import_audit():
    files = sorted((ROOT / "src/hmr_native").rglob("*.py"))
    assert files
    for f in files:
        bad = [m for m in _imports(f) if any(m.lstrip(".").startswith(x) for x in FORBIDDEN)]
        assert not bad, (f, bad)
        text = f.read_text(encoding="utf-8")
        assert "observations_predictions" not in text and "m1s0" not in text


def test_hmr_native_runtime_module_audit():
    code = ("import sys; sys.path[:0]=['src']; import hmr_native.cli, hmr_native.transfer as T, hmr_native.action, hmr_native.backends.wham; "
            "T.rig_alignment(); T.load_rig(); "
            "bad=[m for m in sys.modules if m.startswith(('w102','w105','w116','w121','w126','w146','w149','run_','motion.torso_frame'))]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_default_cli_and_gui_do_not_reach_hmr_native():
    users = [p for p in (ROOT / "src").rglob("*.py") if "hmr_native" not in p.parts and "hmr_native" in p.read_text(encoding="utf-8", errors="ignore")]
    assert users == []
    code = "import sys; sys.path[:0]=['src']; import app.cli; print([m for m in sys.modules if m.startswith('hmr_native')])"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("app.cli not importable in this environment: " + r.stderr[-300:])
    assert r.stdout.strip() == "[]"


def test_hmr_native_cli_help():
    r = subprocess.run([sys.executable, "-m", "hmr_native", "--help"], cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ,
                                                                                                                   "PYTHONPATH": "src"})
    assert r.returncode == 0 and "reconstruct" in r.stdout and "animate" in r.stdout


def test_declaration_frozen():
    assert hashlib.sha256(DECL.read_bytes()).hexdigest() == "04d15eafd0eca17d7b7c6a09852d3164f638a604e5fd3556841571068471b161"


# --------------------------------------------------------------- run artefacts (skip without private result/) ---
needs_run = pytest.mark.skipif(not (OUT / "actions/actions.json").exists(), reason="W150 private run artefacts absent")


def _j(p):
    return json.loads((OUT / p).read_text())


@needs_run
def test_group_a_replay_is_identical_to_w149():
    g = _j("groupA/groupA.json")
    assert g["state_validate"] and g["protected_unchanged"]
    for s in ("matched", "full"):
        r = g[s]
        assert r["value_max_abs_diff_vs_W149"] == 0.0 and r["blender_world_max_diff_vs_W149_m"] == 0.0
        assert r["value_digest_equal_W149"] and r["data_paths_equal"] and r["frames"] == 240 and r["blender_vs_python_fk_m"] < 1e-5


@needs_run
def test_numerical_control_adoption_rule():
    c = _j("control/control.json")
    assert c["tolerance"] == 1e-6 and c["adopt_polar_default"] and all(c["adoption_gate"].values())
    assert c["W149_original_contract"]["still_unmet_with_none"]
    assert c["protected_unchanged"]


@needs_run
def test_fresh_state_frame_identity_and_unavailable_fields():
    st = S.load(OUT / "states/fresh")
    assert st.arrays["source_frame"].tolist() == list(range(450)) and st.meta["time"]["fps"] == 30.0
    assert st.meta["subject"]["selection"] == "longest" and st.meta["subject"]["identity"] == "TRACK_CONTINUITY_UNVERIFIED"
    for k in S.OPTIONAL_FIELDS:
        assert st.meta["field_status"][k]["kind"] == "UNAVAILABLE"
    ex = json.loads((OUT / "states/fresh/execution.json").read_text())
    assert "3080 Ti" in ex["device"] and ex["peak_cuda_allocated_bytes"] > 0 and set(ex["weights"]) == {"wham_vit_bedlam_w_3dpw.pth.tar", "hmr2a.ckpt",
                                                                       "vitpose-h-multi-coco.pth", "yolov8x.pt"}


@needs_run
def test_actions_are_editable_and_faithful():
    rep = _j("actions/actions.json")
    assert rep["protected_unchanged"]
    for name in ("fresh_full", "fresh_matched", "c02_full", "c03_full", "c05_full", "c06_full"):
        r = rep[name]
        assert r["frame_mapping_complete"] and r["non_integer_keys"] == 0 and not r["location_keyed"]
        assert r["build_equals_readback"] and r["blender_vs_python_fk_m"] < 1e-5 and r["bone_length_max_change_m"] < 1e-6
        assert r["fidelity_max_deg"] < 1e-3 and r["native_recovered_from_blender_keys_max_deg"] < 1e-3
        assert set(r["provenance_unavailable_fields"]) >= {"per_joint_confidence", "visibility", "world_root_motion"}


@needs_run
def test_disposable_copy_edit_and_restoration():
    e = _j("edit/edit.json")
    assert e["edited"]["keyframe_insert"] and e["edited"]["digest_changed"] and e["edited"]["frames_with_fk_change"] == [e["frame"]]
    assert e["restored"]["digest_equals_original"] and e["restored"]["fk_max_diff_vs_original_m"] == 0.0
    assert e["restored_fresh_readback"]["value_digest_equal"] and e["original_blend_unchanged"] and e["protected_unchanged"]


@needs_run
def test_reference_hinge_residual_is_reported_not_hidden():
    gb = _j("groupB/groupB.json")
    for cid, c in gb["clips"].items():
        for key, t in c["tracks"].items():
            h = t["hinge_on_reference"]
            assert {"left_elbow", "right_elbow", "left_knee", "right_knee"} <= set(h)
            assert all(np.isfinite(h[j]["off_hinge_max_deg"]) for j in h)


@needs_run
def test_attribution_world_map_verified():
    a = _j("attribution.json")
    assert a["protected_unchanged"] and max(a["per_bone_driven_max_deg"].values()) < 1e-2
