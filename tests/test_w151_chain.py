"""W151 tests: the EXPERIMENTAL opt-in chain-aware spine transfer (``hmr_native.chain``, scope ``full_chain``).

Synthetic controls use the hand-authored generic SMPL-24 rest offsets of W149 (no licensed model).  Tests that read W151
run artefacts (private ``result/w151``) skip when that tree is absent; they are reported as SKIPPED, never as PASS.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import chain as C  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.profiles import SCOPES, SMPL24_BASERIG_FULL  # noqa: E402
from hmr_native.rotation import geodesic_deg, matrix_to_quat_wxyz, orthonormal_error, rotvec_to_matrix, vector_angle_deg, xyzw_to_matrix  # noqa: E402
from hmr_native.skeleton import SMPL24, fk_positions, globals_from_locals  # noqa: E402

GENERIC = __import__("w149_state").GENERIC_REST_OFFSETS
RIG = TR.load_rig(TR.BASERIG_REST_JSON, "polar")
AL, A = TR.rig_alignment()
PROF = C.SMPL24_BASERIG_FULL_CHAIN
SPINE = ("spine_01", "spine_02", "spine_03", "spine_04", "spine_05")
OUT = ROOT / "result/w151"
DECL = ROOT / "examples/experimental_body_frame/w151_declaration.json"
UP = A @ TR.BODY_AXES["smpl24_v1"].T @ np.array([0.0, 1.0, 0.0])


def make_state(T=4, seed=0, scale=0.5, offsets=None, local=None, root=None):
    rng = np.random.default_rng(seed)
    L = rotvec_to_matrix(rng.normal(scale=scale, size=(T, 23, 3))) if local is None else local
    R0 = rotvec_to_matrix(rng.normal(scale=1.0, size=(T, 3))) if root is None else root
    off = np.broadcast_to(GENERIC if offsets is None else offsets, (T, 24, 3)).copy()
    G = globals_from_locals(SMPL24.parents, R0, L)
    J = fk_positions(SMPL24.parents, G, off, np.zeros((T, 3)))
    fs = {k: S.field_status(True, "DERIVED") for k in ("source_frame", "root_orientation", "local_rotation", "global_rotation", "joints",
                                                       "rest_offsets", "translation")}
    return S.build(skeleton=SMPL24, source={"synthetic": True}, subject={}, fps=30.0, frames=np.arange(T), root=R0, local=L, joints=J,
                   rest_offsets=off, translation=np.zeros((T, 3)), coordinates={"root": "camera_cv", "joints": "camera_cv"},
                   field_status_=fs, provenance={"test": True})


def with_spine(offsets, spine):
    off = np.array(offsets, float).copy()
    for j, v in spine.items():
        off[SMPL24.index(j)] = v
    return off


STRAIGHT = with_spine(GENERIC, {"spine1": (0, 0.115, 0), "spine2": (0, 0.146, 0), "spine3": (0, 0.062, 0), "neck": (0, 0.224, 0)})
UNEQUAL = with_spine(GENERIC, {"spine1": (0, 0.03, 0), "spine2": (0, 0.30, 0), "spine3": (0, 0.03, 0), "neck": (0, 0.18, 0)})


def spine_locals(axis, total_deg, T=1):
    L = np.broadcast_to(np.eye(3), (T, 23, 3, 3)).copy()
    R = rotvec_to_matrix(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(total_deg / 3))
    for j in ("spine1", "spine2", "spine3"):
        L[:, SMPL24.index(j) - 1] = R
    return L


def pair(st, continuity=True):
    return TR.transfer(st, RIG, A, SMPL24_BASERIG_FULL, continuity=continuity), C.chain_transfer(st, RIG, A, PROF, continuity=continuity)


def armature(res, T):
    return TR.armature_fk(RIG, C.recover_basis(res.values, PROF.channels if "spine_02" in res.values else SMPL24_BASERIG_FULL.channels), T=T)


# ------------------------------------------------------------------------------------------ correspondence ---
def test_chain_correspondence_and_breakpoints():
    st = make_state()
    rest, posed, u, idx = C.source_chain(st, A, TR.native_pelvis_relative(st, A), C.SMPL_BASERIG_SPINE)
    assert [SMPL24.joint_names[i] for i in idx] == ["pelvis", "spine1", "spine2", "spine3", "neck"]
    assert rest.shape == posed.shape == (4, 4, 3)
    assert np.allclose(u[:, 0], 0) and np.allclose(u[:, -1], 1) and np.all(np.diff(u, axis=1) > 0)
    v, attach = C.target_chain(RIG, C.SMPL_BASERIG_SPINE)
    assert len(v) == 7 and v[0] == 0 and abs(v[-1] - 1) < 1e-12 and np.all(np.diff(v) > 0)
    assert 3.0 < np.linalg.norm(attach) < 6.0                                   # rigid spine_05.tail -> neck_01.head (rig cm)
    assert PROF.chain_bones == ("spine_01", "spine_02", "spine_03", "spine_04")
    assert PROF.channels == SMPL24_BASERIG_FULL.channels + ["spine_02", "spine_04"]


def test_non_parent_chains_are_rejected():
    st = make_state()
    bad = C.ChainSpec("bad", ("pelvis", "spine2", "neck"), SPINE, "neck_01", "spine_05")
    with pytest.raises(ValueError):
        C.source_chain(st, A, TR.native_pelvis_relative(st, A), bad)
    with pytest.raises(ValueError):
        C.target_chain(RIG, C.ChainSpec("bad", C.SMPL_BASERIG_SPINE.source_joints, ("spine_01", "spine_03"), "neck_01", "spine_03"))


def test_min_rotation_and_slerp():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
    R = C.min_rotation(a, b)
    assert orthonormal_error(R)[0] < 1e-12
    assert vector_angle_deg(np.einsum("tij,tj->ti", R, a), b).max() < 1e-9
    with pytest.raises(ValueError):
        C.min_rotation(np.array([[0, 0, 1.0]]), np.array([[0, 0, -1.0]]))
    R0, R1 = rotvec_to_matrix(rng.normal(size=(5, 3))), rotvec_to_matrix(rng.normal(size=(5, 3)))
    assert geodesic_deg(C.slerp(R0, R1, np.zeros(5)), R0).max() < 1e-5 and geodesic_deg(C.slerp(R0, R1, np.ones(5)), R1).max() < 1e-5


# ---------------------------------------------------------------------------------------------- contracts ---
@pytest.mark.parametrize("offsets", [GENERIC, STRAIGHT, UNEQUAL], ids=["generic", "straight", "unequal"])
def test_chord_contract_thorax_anchor_and_non_spine_identity(offsets):
    st = make_state(T=6, seed=1, offsets=offsets)
    base, cand = pair(st)
    P, H, Tl = armature(cand, st.frames)
    for b in SPINE:
        assert vector_angle_deg(P[b][:, :, 1], cand.chain["chords"][b]).max() < 1e-6
    for b in base.W:
        if b not in PROF.chain_bones:
            assert np.abs(P[b] - base.W[b]).max() < 1e-9, b  # matrix residual (geodesic_deg has a ~2e-6 deg arccos floor)
    assert np.array_equal(cand.values["__object__"], base.values["__object__"])
    for c in SMPL24_BASERIG_FULL.channels[1:]:
        if not c.startswith("spine_"):
            assert np.abs(np.asarray(cand.values[c]) - np.asarray(base.values[c])).max() < 1e-9, c
    assert cand.chain["thorax_interval_inside_last_segment"].all()


def test_so3_fk_and_bone_lengths():
    st = make_state(T=5, seed=2)
    _, cand = pair(st)
    for c in PROF.channels[1:]:
        q = np.asarray(cand.values[c])
        assert np.abs(np.linalg.norm(q, axis=-1) - 1).max() < 1e-12
        assert orthonormal_error(cand.basis[c])[0] < 1e-9
    P, H, Tl = armature(cand, st.frames)
    for b in RIG.order:
        assert np.abs(np.linalg.norm(Tl[b] - H[b], axis=-1) - RIG.bones[b]["len"]).max() < 1e-9
    for b, W in cand.W.items():                                             # stored keys reproduce the desired rotations
        assert np.abs(P[b] - W).max() < 1e-9, b


def test_parent_child_composition_spine05_local_changes_global_does_not():
    st = make_state(T=4, seed=4)
    base, cand = pair(st)
    Pb, _, _ = armature(base, st.frames)
    Pc, _, _ = armature(cand, st.frames)
    assert np.abs(Pc["spine_05"] - Pb["spine_05"]).max() < 1e-9
    assert geodesic_deg(xyzw_to_matrix(np.asarray(cand.values["spine_05"])), xyzw_to_matrix(np.asarray(base.values["spine_05"]))).max() > 0.1


def test_rest_equivalence_straight_spine_is_collinear():
    st = make_state(T=1, offsets=STRAIGHT, local=np.broadcast_to(np.eye(3), (1, 23, 3, 3)).copy(), root=np.eye(3)[None])
    _, cand = pair(st)
    P, _, _ = armature(cand, 1)
    for b in SPINE:
        assert vector_angle_deg(P[b][:, :, 1], UP[None]).max() < 1e-9, b


def twist_about_up(P, Pn):
    q = matrix_to_quat_wxyz(P @ np.swapaxes(Pn, -1, -2))
    return float((2 * np.degrees(np.arctan2(q[..., 1:] @ UP, q[..., 0]))[0] + 180) % 360 - 180)


@pytest.mark.parametrize("offsets", [GENERIC, STRAIGHT, UNEQUAL], ids=["generic", "straight", "unequal"])
def test_axial_twist_distributes_monotonically_with_terminal_equal(offsets):
    n = make_state(T=1, offsets=offsets, local=spine_locals((0, 1, 0), 0.0), root=np.eye(3)[None])
    t = make_state(T=1, offsets=offsets, local=spine_locals((0, 1, 0), 45.0), root=np.eye(3)[None])
    Pn, _, _ = armature(pair(n)[1], 1)
    Pt, _, _ = armature(pair(t)[1], 1)
    tw = [twist_about_up(Pt[b], Pn[b]) for b in SPINE]
    assert all(y >= x - 1e-6 for x, y in zip(tw[:-1], tw[1:])), tw
    assert abs(tw[-1] - 45.0) < 1e-6


@pytest.mark.parametrize("axis", [(1, 0, 0), (-1, 0, 0), (0, 0, 1)], ids=["forward", "backward", "lateral"])
def test_bends_follow_source_chain(axis):
    import w151_metrics as MX
    st = make_state(T=1, offsets=GENERIC, local=spine_locals(axis, 40.0), root=np.eye(3)[None])
    base, cand = pair(st)
    mb = MX.evaluate(st, RIG, A, base.values)
    mc = MX.evaluate(st, RIG, A, cand.values)
    assert mc["E_pn"][0] < 0.5 * mb["E_pn"][0] and mc["E_shape"][0] < 0.5 * mb["E_shape"][0]


def test_root_and_camera_invariance():
    import w151_metrics as MX
    rng = np.random.default_rng(9)
    L = rotvec_to_matrix(rng.normal(scale=0.4, size=(5, 23, 3)))
    s0 = make_state(T=5, local=L, root=np.broadcast_to(np.eye(3), (5, 3, 3)).copy())
    s1 = make_state(T=5, local=L, root=rotvec_to_matrix(rng.normal(size=(5, 3))))
    for st_a, st_b in ((s0, s1),):
        ca, cb = pair(st_a)[1], pair(st_b)[1]
        for c in PROF.channels[1:]:
            assert np.abs(np.asarray(ca.values[c]) - np.asarray(cb.values[c])).max() < 1e-9
        assert np.abs(MX.evaluate(st_a, RIG, A, ca.values)["E_pn"] - MX.evaluate(st_b, RIG, A, cb.values)["E_pn"]).max() < 1e-9


def test_temporal_continuity_on_smooth_motion():
    import w151_metrics as MX
    T = 60
    t = np.linspace(0, 1, T)
    L = np.broadcast_to(np.eye(3), (T, 23, 3, 3)).copy()
    for j, ax in (("spine1", (1, 0.2, 0)), ("spine2", (0.3, 1, 0)), ("spine3", (0, 0.4, 1))):
        L[:, SMPL24.index(j) - 1] = rotvec_to_matrix(np.outer(np.sin(2 * np.pi * t), ax) * np.radians(25))
    st = make_state(T=T, local=L, root=np.broadcast_to(np.eye(3), (T, 3, 3)).copy())
    _, cand = pair(st)
    P, _, _ = armature(cand, T)
    cs, ss = MX.temporal(P, cand.Q)
    assert (cs > ss + 1.0).sum() == 0
    for c in PROF.channels[1:]:                                              # quaternion hemisphere continuity
        q = np.asarray(cand.values[c])
        assert (np.einsum("ti,ti->t", q[1:], q[:-1]) >= 0).all()


# ------------------------------------------------------------------------------------------ opt-in / default ---
def test_default_scopes_unchanged_and_chain_is_opt_in():
    assert set(SCOPES) == {"matched", "full"} and "full_chain" in C.CHAIN_SCOPES
    src = (ROOT / "src/hmr_native/cli.py").read_text(encoding="utf-8")
    assert 'default="full"' in src and '"full_chain"' in src
    for f in ("transfer.py", "profiles.py", "action.py", "state.py"):
        text = (ROOT / "src/hmr_native" / f).read_text(encoding="utf-8")
        assert "full_chain" not in text and "hmr_native.chain" not in text and "from .chain" not in text, f
    users = [p for p in (ROOT / "src").rglob("*.py") if "hmr_native" not in p.parts and "hmr_native" in p.read_text(encoding="utf-8", errors="ignore")]
    assert users == []


def test_cli_help_lists_full_chain():
    r = subprocess.run([sys.executable, "-m", "hmr_native", "animate", "--help"], cwd=ROOT, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": "src"})
    assert r.returncode == 0 and "full_chain" in r.stdout


def _sha_lf(p):
    return hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_declarations_frozen_and_historical_preserved():
    # frozen W151 declaration: raw working-copy (CRLF) sha 4aab6087...257e recorded in every W151 output; LF-normalised:
    assert _sha_lf(DECL) == "faa288f98c5f2543c8e00c7fac848a5d718d9264c8443f4d09b004951173ff39"
    assert _sha_lf(ROOT / "examples/experimental_body_frame/w150_declaration.json") == "04d15eafd0eca17d7b7c6a09852d3164f638a604e5fd3556841571068471b161"
    d = json.loads(DECL.read_text())
    tracked = {k: p for k, p in d["protected_unchanged_sha256"]["paths"].items() if not p.startswith("result/")}
    for k, p in tracked.items():
        if p in ("docs/next_batch.md", "scripts/batch_automation.py") or p.endswith((".json", ".md", ".py")):
            continue                                                         # text files: line-ending dependent; checked by git status
        assert hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == d["protected_unchanged_sha256"]["sha256"][k], k
    for p in ("src/hmr_native/transfer.py", "src/hmr_native/profiles.py", "src/hmr_native/state.py"):
        r = subprocess.run(["git", "diff", "--quiet", "6c6f89e", "--", p], cwd=ROOT)
        assert r.returncode == 0, p


# ------------------------------------------------------------- run artefacts (skip without private result/) ---
needs_run = pytest.mark.skipif(not (OUT / "blender_eval.json").exists(), reason="W151 private run artefacts absent")


@needs_run
def test_blender_actions_contract():
    rep = json.loads((OUT / "blender_eval.json").read_text())
    assert set(rep["populations"]) == {"s1", "fresh", "c02", "c03", "c05", "c06"}
    for name, p in rep["populations"].items():
        b = p["B"]
        assert b["fcurves"] == 88 and b["interpolation"] == {"CONSTANT": 88} and b["non_integer_keys"] == 0 and not b["location_keyed"]
        assert b["frame_mapping_complete"] and len(b["actions_in_file"]) == 1 and b["ownership"]["objects_with_animation"] == ["root"]
        assert p["nonspine_stored_keys_A_vs_B_max_abs"] <= 1e-6 and b["chord_contract_blender_max_deg"] <= 1e-3
        assert b["bone_length_max_change_m"] <= 1e-5 and p["B_blender_vs_python_fk_m"] <= 1e-5 and p["B_build_equals_readback"]


@needs_run
def test_disposable_edit_restores_exactly():
    rep = json.loads((OUT / "edit/edit.json").read_text())
    assert rep["original_blend_unchanged"] and rep["restored"]["digest_equals_original"] and rep["restored_fresh_readback"]["value_digest_equal"]
