"""W151 local instruments (CPU numpy + local Blender 5.1): chain-aware spine transfer, A = W150 full (polar) vs
B = ``hmr_native.chain`` full_chain candidate, on frozen W149/W150 states only (no inference).

  authenticate   W150 artefact identities (commit-bound result JSON, state array hashes, Action blends) + protected set
  controls       synthetic chain controls (neutral / bend / lateral / twist / bend+twist / unequal lengths /
                 discretization-only arc / root invariance) -> result/w151/controls.json
  dev            Python evaluation on the six development states (S1, fresh, c02, c03, c05, c06) -> dev.json
  actions        candidate Blender Actions through ``python -m hmr_native animate --scope full_chain``
  blender-eval   fresh-process readbacks of A (W150 Actions) and B (candidate) -> blender_eval.json
  edit           bounded edit + restoration on a DISPOSABLE copy of the fresh candidate Action
  render         identical-view A/B renders of the declared windows
  compose        private A/B review tiles (user_eval only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from hmr_native import action as AC  # noqa: E402
from hmr_native import chain as C  # noqa: E402
from hmr_native import state as S  # noqa: E402
from hmr_native import transfer as TR  # noqa: E402
from hmr_native.profiles import SMPL24_BASERIG_FULL  # noqa: E402
from hmr_native.rotation import geodesic_deg, rotvec_to_matrix, vector_angle_deg, xyzw_to_matrix  # noqa: E402
from hmr_native.skeleton import SMPL24, fk_positions, globals_from_locals  # noqa: E402
import w151_metrics as MX  # noqa: E402

DECL = ROOT / "examples/experimental_body_frame/w151_declaration.json"
OUT = ROOT / "result/w151"
W150 = ROOT / "result/w150"
BLENDER = AC.DEFAULT_BLENDER
PROFILE = C.SMPL24_BASERIG_FULL_CHAIN
DEV = {  # name: (state dir or "s1", baseline W150 Action dir, baseline name, candidate name)
    "s1": ("s1", W150 / "control", "polar_full", "s1_chain"),
    "fresh": (W150 / "states/fresh", W150 / "actions/fresh_full", "fresh_full", "fresh_chain"),
    "c02": (W150 / "states/c02_downtown_rampAndStairs_00", W150 / "actions/c02_full", "c02_full", "c02_chain"),
    "c03": (W150 / "states/c03_downtown_runForBus_00", W150 / "actions/c03_full", "c03_full", "c03_chain"),
    "c05": (W150 / "states/c05_downtown_sitOnStairs_00", W150 / "actions/c05_full", "c05_full", "c05_chain"),
    "c06": (W150 / "states/c06_downtown_walking_00", W150 / "actions/c06_full", "c06_full", "c06_chain"),
}
W150_ATTR_KEY = {"s1": "S1_W149_C_full", "fresh": "fresh_full", "c02": "c02_full", "c03": "c03_full", "c05": "c05_full", "c06": "c06_full"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def decl():
    return json.loads(DECL.read_text())


def protected():
    d = decl()["protected_unchanged_sha256"]
    now = {k: sha(ROOT / p) for k, p in d["paths"].items()}
    return {"declared_equal": now == d["sha256"], "mismatch": [k for k in d["sha256"] if now.get(k) != d["sha256"][k]]}


def rig_A():
    return TR.load_rig(TR.BASERIG_REST_JSON, "polar"), TR.rig_alignment()[1]


def load_dev_state(name):
    sdir = DEV[name][0]
    if sdir == "s1":
        return S.load(OUT / "states/s1")
    return S.load(sdir)


def ints(rb):
    return [f for f in rb["frames"] if float(f.get("subframe", 0.0)) == 0.0]


# ------------------------------------------------------------------------------------------------ authenticate ---
def cmd_authenticate(a):
    OUT.mkdir(parents=True, exist_ok=True)
    d = decl()
    rep = {"schema": "animcv_w151_authenticate_v1", "declaration_sha256": sha(DECL)}
    rep["protected"] = protected()
    committed = subprocess.run(["git", "show", "6c6f89e:examples/experimental_body_frame/w150_result.json"], cwd=ROOT, capture_output=True).stdout
    work = (ROOT / "examples/experimental_body_frame/w150_result.json").read_bytes()
    rep["w150_result_equals_commit_6c6f89e"] = committed.replace(b"\r\n", b"\n") == work.replace(b"\r\n", b"\n")  # git autocrlf
    states = {}
    for name, (sdir, _, _, _) in DEV.items():
        if sdir == "s1":
            continue
        meta = json.loads((Path(sdir) / "state.json").read_text())
        st = S.load(sdir)
        states[name] = {"arrays_sha256": meta["arrays_sha256"], "file_matches": sha(Path(sdir) / "state.npz") == meta["arrays_sha256"], "frames": st.frames}
    rep["w150_states"] = states
    acts = {}
    for name, (_, adir, bname, _) in DEV.items():
        build = json.loads((adir / f"{bname}_build.json").read_text())
        acts[name] = {"blend": str((adir / f"{bname}.blend").relative_to(ROOT)), "blend_sha256": sha(adir / f"{bname}.blend"),
                      "equals_build_record": sha(adir / f"{bname}.blend") == build["blend_sha256"]}
    rep["w150_actions"] = acts
    # S1: the frozen W149 S1 state as a common Human Motion State (same arrays; W150 Group A path)
    import w150_local as L
    s1, _ = L.w149_state_as_common()
    s1.validate()
    sdir = OUT / "states/s1"
    if not (sdir / "state.npz").exists():
        S.save(s1, sdir)
    rep["s1_state"] = {"from_w149_arrays_sha256": json.loads((L.W149 / "s1_state.json").read_text())["arrays_sha256"],
                       "saved_arrays_sha256": json.loads((sdir / "state.json").read_text())["arrays_sha256"], "frames": s1.frames}
    rig, A = rig_A()
    st = S.load(sdir)
    res = TR.transfer(st, rig, A, SMPL24_BASERIG_FULL)
    hist = json.loads((W150 / "control/polar_full_state_for_blender.json").read_text())["states"]["polar_full"]["values"]
    rep["s1_baseline_reproduces_w150_polar_full_values_max_abs"] = max(float(np.abs(np.asarray(res.values[c]) - np.asarray(hist[c])).max()) for c in hist)
    ok = (rep["protected"]["declared_equal"] and rep["w150_result_equals_commit_6c6f89e"] and all(v["file_matches"] for v in states.values())
          and all(v["equals_build_record"] for v in acts.values()) and rep["s1_baseline_reproduces_w150_polar_full_values_max_abs"] <= 1e-12)
    rep["authenticated"] = ok
    (OUT / "authenticate.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    if not ok:
        raise SystemExit("STOP: authentication failed")


# ---------------------------------------------------------------------------------------------- synthetic controls ---
STRAIGHT = {"spine1": (0.0, 0.115, 0.0), "spine2": (0.0, 0.146, 0.0), "spine3": (0.0, 0.062, 0.0), "neck": (0.0, 0.224, 0.0)}
UNEQUAL = {"spine1": (0.0, 0.03, 0.0), "spine2": (0.0, 0.30, 0.0), "spine3": (0.0, 0.03, 0.0), "neck": (0.0, 0.18, 0.0)}


def synth_state(offsets, locals_=None, root=None, T=1):
    L = np.broadcast_to(np.eye(3), (T, 23, 3, 3)).copy() if locals_ is None else locals_
    R0 = np.broadcast_to(np.eye(3), (T, 3, 3)).copy() if root is None else root
    off = np.broadcast_to(offsets, (T, 24, 3)).copy()
    G = globals_from_locals(SMPL24.parents, R0, L)
    J = fk_positions(SMPL24.parents, G, off, np.zeros((T, 3)))
    fs = {k: S.field_status(True, "DERIVED") for k in ("source_frame", "root_orientation", "local_rotation", "global_rotation", "joints",
                                                       "rest_offsets", "translation")}
    return S.build(skeleton=SMPL24, source={"synthetic": True}, subject={}, fps=30.0, frames=np.arange(T), root=R0, local=L, joints=J,
                   rest_offsets=off, translation=np.zeros((T, 3)), coordinates={"root": "camera_cv", "joints": "camera_cv"},
                   field_status_=fs, provenance={"synthetic_control": True})


def offsets_with(base, spine):
    off = np.array(base, float).copy()
    for j, v in spine.items():
        off[SMPL24.index(j)] = v
    return off


def spine_locals(axis, total_deg, joints=("spine1", "spine2", "spine3"), T=1, extra=None):
    L = np.broadcast_to(np.eye(3), (T, 23, 3, 3)).copy()
    R = rotvec_to_matrix(np.asarray(axis, float) / np.linalg.norm(axis) * np.radians(total_deg / len(joints)))
    for j in joints:
        L[:, SMPL24.index(j) - 1] = R if extra is None else R @ extra
    return L


def chain_twist_profile(P_neutral, P, axis):
    """Signed rotation (deg) of each spine bone's armature orientation relative to the neutral control, about the
    source vertical axis expressed in armature axes (twist part of P . P_neutral^T)."""
    from hmr_native.rotation import matrix_to_quat_wxyz
    n = np.asarray(axis, float) / np.linalg.norm(axis)
    out = {}
    for b in MX.SPINE:
        q = matrix_to_quat_wxyz(P[b] @ np.swapaxes(P_neutral[b], -1, -2))
        tw = 2 * np.degrees(np.arctan2(q[..., 1:] @ n, q[..., 0]))
        out[b] = float((tw[0] + 180) % 360 - 180)
    return out


def run_pair(st, rig, A):
    base = TR.transfer(st, rig, A, SMPL24_BASERIG_FULL, continuity=False)
    cand = C.chain_transfer(st, rig, A, PROFILE, continuity=False)
    mb = MX.evaluate(st, rig, A, base.values, ref_W=base.W)
    mc = MX.evaluate(st, rig, A, cand.values, ref_W=base.W)
    return base, cand, mb, mc


def cmd_controls(a):
    rig, A = rig_A()
    generic = __import__("w149_state").GENERIC_REST_OFFSETS
    fresh = S.load(W150 / "states/fresh")
    real = fresh.arrays["rest_offsets"].mean(0)
    rep = {"schema": "animcv_w151_controls_v1", "declaration_sha256": sha(DECL), "controls": {}}
    up_arm = A @ TR.BODY_AXES["smpl24_v1"].T @ TR.SOURCE_FRONT_UP["smpl24_v1"][1]
    skeletons = {"real_fresh_subject": real, "straight_spine": offsets_with(real, STRAIGHT), "unequal_lengths": offsets_with(real, UNEQUAL),
                 "generic_w149": generic}
    # source up axis in SMPL rest = +y; bend about x (forward/backward), lateral about z, axial twist about y
    motions = {"neutral": None, "bend_fwd_30": ((1, 0, 0), 30.0), "bend_back_20": ((1, 0, 0), -20.0), "lateral_30": ((0, 0, 1), 30.0),
               "twist_45": ((0, 1, 0), 45.0)}
    for sk, off in skeletons.items():
        neutral = synth_state(off)
        _, cand_n, _, mc_n = run_pair(neutral, rig, A)
        for mname, m in list(motions.items()) + [("bend30_twist45", "combo")]:
            if m is None:
                L = None
            elif m == "combo":
                L = spine_locals((1, 0, 0), 30.0, extra=rotvec_to_matrix(np.array([0, 1.0, 0]) * np.radians(15.0)))
            else:
                L = spine_locals(*m)
            st = synth_state(off, L)
            base, cand, mb, mc = run_pair(st, rig, A)
            row = {"baseline": {k: float(v[0]) for k, v in mb.items() if not k.startswith("_")},
                   "candidate": {k: float(v[0]) for k, v in mc.items() if not k.startswith("_")},
                   "chord_contract_max_deg": max(float(vector_angle_deg(mc["_P"][b][:, :, 1], cand.chain["chords"][b]).max()) for b in MX.SPINE),
                   "thorax_inside_last_segment": bool(cand.chain["thorax_interval_inside_last_segment"].all())}
            if mname in ("twist_45", "bend30_twist45"):
                tw = chain_twist_profile(mc_n["_P"], mc["_P"], up_arm)
                row["candidate_twist_profile_deg"] = tw
                seq = [tw[b] for b in MX.SPINE]
                sgn = 1.0 if seq[-1] >= 0 else -1.0
                row["candidate_twist_monotone"] = bool(all(sgn * y >= sgn * x - 1e-6 for x, y in zip(seq[:-1], seq[1:])))
                _, _, _, mbn = run_pair(neutral, rig, A)
                row["baseline_twist_profile_deg"] = chain_twist_profile(mbn["_P"], mb["_P"], up_arm)
                row["source_thorax_twist_deg"] = 45.0
                row["candidate_terminal_equals_source_deg"] = abs(tw["spine_05"] - 45.0)
            rep["controls"][f"{sk}/{mname}"] = row
    # discretization-only: a uniform arc sampled by the SMPL breakpoints (straight rest chain, equal per-joint bend
    # including a pelvis-segment-free arc) -> ideal target lies on the same arc
    for deg in (30.0, 60.0):
        st = synth_state(skeletons["straight_spine"], spine_locals((1, 0, 0), deg))
        base, cand, mb, mc = run_pair(st, rig, A)
        rep["controls"][f"straight_spine/arc_{int(deg)}"] = {"baseline": {k: float(v[0]) for k, v in mb.items() if not k.startswith("_")},
                                                            "candidate": {k: float(v[0]) for k, v in mc.items() if not k.startswith("_")}}
    # root / camera invariance on real-subject offsets and on the fresh WHAM state with replaced root orientations
    rng = np.random.default_rng(151)
    L = spine_locals((1, 0.3, 0.2), 40.0, T=8)
    st0 = synth_state(skeletons["real_fresh_subject"], L, T=8)
    st1 = synth_state(skeletons["real_fresh_subject"], L, root=rotvec_to_matrix(rng.normal(size=(8, 3))), T=8)
    _, _, b0, c0 = run_pair(st0, rig, A)
    _, _, b1, c1 = run_pair(st1, rig, A)
    fr = fresh.subset(fresh.arrays["source_frame"][:60])
    fr2 = S.build(skeleton=SMPL24, source={}, subject={}, fps=30.0, frames=fr.arrays["source_frame"],
                  root=rotvec_to_matrix(rng.normal(size=(60, 3))), local=fr.arrays["local_rotation"],
                  joints=np.zeros((60, 24, 3)), rest_offsets=fr.arrays["rest_offsets"], translation=np.zeros((60, 3)),
                  coordinates={}, field_status_={}, provenance={})
    _, _, fb0, fc0 = run_pair(fr, rig, A)
    _, _, fb1, fc1 = run_pair(fr2, rig, A)
    rep["root_invariance_max_deg"] = {"synthetic_baseline": float(np.abs(b0["E_pn"] - b1["E_pn"]).max()),
                                      "synthetic_candidate": float(np.abs(c0["E_pn"] - c1["E_pn"]).max()),
                                      "fresh_baseline": float(np.abs(fb0["E_pn"] - fb1["E_pn"]).max()),
                                      "fresh_candidate": float(np.abs(fc0["E_pn"] - fc1["E_pn"]).max())}
    (OUT / "controls.json").write_text(json.dumps(rep, indent=1))
    show = {k: {"E_pn": (round(v["baseline"]["E_pn"], 3), round(v["candidate"]["E_pn"], 3)),
                "E_shape": (round(v["baseline"]["E_shape"], 4), round(v["candidate"]["E_shape"], 4))} for k, v in rep["controls"].items()}
    print(json.dumps(show, indent=0))
    print(json.dumps(rep["root_invariance_max_deg"]))
    for k, v in rep["controls"].items():
        if "candidate_twist_profile_deg" in v:
            print(k, v["candidate_twist_monotone"], {b: round(x, 2) for b, x in v["candidate_twist_profile_deg"].items()},
                  {b: round(x, 2) for b, x in v["baseline_twist_profile_deg"].items()})


# --------------------------------------------------------------------------------------------- dev (Python) ---
def cmd_dev(a):
    before = protected()
    rig, A = rig_A()
    w150_attr = json.loads((W150 / "attribution.json").read_text())["transfer"]
    rep = {"schema": "animcv_w151_dev_v1", "declaration_sha256": sha(DECL), "populations": {}}
    pooled = {"A": {}, "B": {}}
    for name in DEV:
        st = load_dev_state(name)
        base = TR.transfer(st, rig, A, SMPL24_BASERIG_FULL)
        cand = C.chain_transfer(st, rig, A, PROFILE)
        src = MX.source_positions(st, A, base.Q)
        mb = MX.evaluate(st, rig, A, base.values, ref_W=base.W, src_pos=src)
        mc = MX.evaluate(st, rig, A, cand.values, ref_W=base.W, src_pos=src)
        nons = [c for c in base.values if not c.startswith("spine_")]
        cstep, sstep = MX.temporal(mc["_P"], base.Q)
        bstep, _ = MX.temporal(mb["_P"], base.Q)
        chord = max(float(vector_angle_deg(mc["_P"][b][:, :, 1], cand.chain["chords"][b]).max()) for b in MX.SPINE)
        nonspine_fid = max(float(geodesic_deg(mc["_P"][b], base.W[b]).max()) for b in base.W if not b.startswith("spine_"))
        row = {"frames": st.frames,
               "A": {k: MX.summary(v) for k, v in mb.items() if not k.startswith("_")},
               "B": {k: MX.summary(v) for k, v in mc.items() if not k.startswith("_")},
               "object_identical": bool(np.array_equal(cand.values["__object__"], base.values["__object__"])),
               "nonspine_channel_max_abs": max(float(np.abs(np.asarray(cand.values[c]) - np.asarray(base.values[c])).max()) for c in nons),
               "nonspine_armature_rotation_vs_W150_W_max_deg": nonspine_fid,
               "chord_contract_max_deg": chord,
               "thorax_inside_last_segment_frames": int(cand.chain["thorax_interval_inside_last_segment"].sum()),
               "temporal": {"B_spine_step": MX.summary(cstep), "A_spine_step": MX.summary(bstep), "source_spine_step": MX.summary(sstep),
                            "B_violations_gt_source_plus_1deg": int((cstep > sstep + 1.0).sum()),
                            "A_violations_gt_source_plus_1deg": int((bstep > sstep + 1.0).sum())},
               "twist_local_abs_deg": {b: {"A": MX.summary(np.abs(MX.local_twist(base.values, b))) if b in base.values else None,
                                           "B": MX.summary(np.abs(MX.local_twist(cand.values, b)))} for b in MX.SPINE},
               "w150_blender_attribution_pelvis_to_neck_median": w150_attr[W150_ATTR_KEY[name]]["trunk_from_pelvis"]["median"]}
        row["A_python_reproduces_w150_attribution_deg"] = abs(row["A"]["E_pn"]["median"] - row["w150_blender_attribution_pelvis_to_neck_median"])
        rep["populations"][name] = row
        for k in ("E_pn", "E_shape"):
            pooled["A"].setdefault(k, []).append(mb[k])
            pooled["B"].setdefault(k, []).append(mc[k])
        print(name, "E_pn A/B", round(row["A"]["E_pn"]["median"], 2), round(row["B"]["E_pn"]["median"], 2), "| E_shape",
              round(row["A"]["E_shape"]["median"], 4), round(row["B"]["E_shape"]["median"], 4), "| nonspine", row["nonspine_channel_max_abs"],
              "| chord", chord, "| temporal viol", row["temporal"]["B_violations_gt_source_plus_1deg"], "| inside", row["thorax_inside_last_segment_frames"])
    rep["pooled"] = {c: {k: MX.summary(np.concatenate(v)) for k, v in pooled[c].items()} for c in pooled}
    rep["protected_unchanged"] = protected() == before
    (OUT / "dev.json").write_text(json.dumps(rep, indent=1))
    print("pooled", {c: {k: round(v["median"], 4) for k, v in rep["pooled"][c].items()} for c in rep["pooled"]})


# -------------------------------------------------------------------------------------------------- actions ---
def cmd_actions(a):
    before = protected()
    log = {}
    for name, (sdir, _, _, cname) in DEV.items():
        state_dir = OUT / "states/s1" if sdir == "s1" else sdir
        out = OUT / "actions" / cname
        if out.exists():
            raise SystemExit(f"STOP: {out} exists")
        argv = [sys.executable, "-m", "hmr_native", "animate", "--state", str(state_dir), "--out", str(out), "--scope", "full_chain",
                "--name", cname]
        r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "src;scripts"})
        if r.returncode != 0:
            raise SystemExit(f"STOP: animate {cname}: {r.stderr[-2000:]}")
        log[cname] = {"argv": argv[1:], "stdout": r.stdout.strip()[-500:]}
        print(cname, r.stdout.strip()[-300:])
    log["protected_unchanged"] = protected() == before
    (OUT / "actions/actions_log.json").write_text(json.dumps(log, indent=1))


# --------------------------------------------------------------------------------------------- blender-eval ---
def readback_metrics(rb, st, rig, A, values, Q, chords=None):
    fr = ints(rb)
    if len(fr) != st.frames:
        raise SystemExit("STOP: readback frame count")
    T = len(fr)

    def arm(f, p):
        Mw = np.asarray(f["matrix_world"], float)
        return np.linalg.solve(Mw[:3, :3], np.asarray(p, float) - Mw[:3, 3])

    pts = np.stack([np.stack([arm(f, f["world"]["spine_01"]["head"])] + [arm(f, f["world"][b]["tail"]) for b in MX.SPINE]
                             + [arm(f, f["world"]["neck_01"]["head"])]) for f in fr])
    src = MX.source_positions(st, A, Q)
    sidx = [SMPL24.index(j) for j in MX.SRC_CHAIN]
    out = {"E_pn": vector_angle_deg(pts[:, -1] - pts[:, 0], src[:, sidx[-1]] - src[:, sidx[0]])}
    rr, _ = MX.resample(pts)
    sr, _ = MX.resample(src[:, sidx])
    out["E_shape"] = np.sqrt(np.mean(np.sum((rr - sr) ** 2, axis=-1), axis=1))
    L0 = {b: float(np.linalg.norm(np.asarray(fr[0]["world"][b]["tail"]) - np.asarray(fr[0]["world"][b]["head"]))) for b in fr[0]["world"]}
    blen = max(abs(float(np.linalg.norm(np.asarray(f["world"][b]["tail"]) - np.asarray(f["world"][b]["head"]))) - L0[b]) for f in fr for b in f["world"])
    res = {k: MX.summary(v) for k, v in out.items()}
    res["_E_pn"] = out["E_pn"]
    res["bone_length_max_change_m"] = blen
    if chords is not None:
        res["chord_contract_blender_max_deg"] = max(float(vector_angle_deg(np.stack([arm(f, f["world"][b]["tail"]) - arm(f, f["world"][b]["head"])
                                                                                     for f in fr]), chords[b]).max()) for b in MX.SPINE)
    census = rb["fcurve_census"]
    res.update({"fcurves": census["n_fcurves"], "interpolation": census["interpolation_census_curves"],
                "non_integer_keys": sum(c["non_integer_key_times"] for c in census["fcurves"]),
                "location_keyed": any("location" in c["data_path"] for c in census["fcurves"]), "ownership": rb["ownership"],
                "actions_in_file": rb["actions_in_file"], "frame_mapping_complete": census["key_frame_min"] == 1 and census["key_frame_max"] == T})
    return res, fr


def cmd_blender_eval(a):
    before = protected()
    rig, A = rig_A()
    rep = {"schema": "animcv_w151_blender_eval_v1", "declaration_sha256": sha(DECL), "populations": {}}
    pooled = {"A": [], "B": []}
    for name, (sdir, adir, bname, cname) in DEV.items():
        st = load_dev_state(name)
        base = TR.transfer(st, rig, A, SMPL24_BASERIG_FULL)
        cand = C.chain_transfer(st, rig, A, PROFILE)
        rbA = json.loads((adir / f"{bname}_readback.json").read_text())
        rbB = json.loads((OUT / "actions" / cname / f"{cname}_readback.json").read_text())
        ra, fa = readback_metrics(rbA, st, rig, A, base.values, base.Q)
        rbm, fb = readback_metrics(rbB, st, rig, A, cand.values, base.Q, cand.chain["chords"])
        nons = [c for c in base.values if c != "__object__" and not c.startswith("spine_")]
        stored = max(float(np.abs(np.asarray(x["stored_wxyz"][c]) - np.asarray(y["stored_wxyz"][c])).max()) for x, y in zip(fa, fb) for c in nons)
        basis = {c: xyzw_to_matrix(np.asarray([np.asarray(f["stored_wxyz"][c])[[1, 2, 3, 0]] for f in fb])) for c in PROFILE.channels if c != "__object__"}
        P, _, _ = TR.armature_fk(rig, basis, T=len(fb))
        rec = max(float(geodesic_deg(P[b] @ rig.bones[b]["R"].T @ np.swapaxes(cand.D[b], -1, -2), base.Q[:, SMPL24.index(j)]).max())
                  for b, j, _ in SMPL24_BASERIG_FULL.bones if not b.startswith("spine_"))
        anim = json.loads((OUT / "actions" / cname / "animate.json").read_text())
        rep["populations"][name] = {"A": {k: v for k, v in ra.items() if not k.startswith("_")}, "B": {k: v for k, v in rbm.items() if not k.startswith("_")},
                                    "nonspine_stored_keys_A_vs_B_max_abs": stored, "nonspine_native_recovered_from_B_keys_max_deg": rec,
                                    "B_blender_vs_python_fk_m": anim["blender_vs_python_fk_max_m"], "B_build_equals_readback": anim["action"]["build_equals_readback"],
                                    "B_blend_sha256": anim["action"]["blend_sha256"], "frames": st.frames}
        pooled["A"].append(ra["_E_pn"])
        pooled["B"].append(rbm["_E_pn"])
        print(name, "Blender E_pn A/B", round(ra["E_pn"]["median"], 2), round(rbm["E_pn"]["median"], 2), "stored nonspine", stored, "rec", rec,
              "fk", anim["blender_vs_python_fk_max_m"], "blen", rbm["bone_length_max_change_m"], "fcurves", rbm["fcurves"], rbm["interpolation"])
    rep["pooled_E_pn"] = {c: MX.summary(np.concatenate(v)) for c, v in pooled.items()}
    rep["protected_unchanged"] = protected() == before
    (OUT / "blender_eval.json").write_text(json.dumps(rep, indent=1))
    print("pooled", {c: round(v["median"], 3) for c, v in rep["pooled_E_pn"].items()})


# ------------------------------------------------------------------------------------------------------ edit ---
def cmd_edit(a):
    src = OUT / "actions/fresh_chain/fresh_chain.blend"
    d = OUT / "edit"
    d.mkdir(parents=True, exist_ok=False)
    h0 = sha(src)
    before = protected()
    dst = d / "fresh_chain_disposable.blend"
    shutil.copyfile(src, dst)
    argv = [BLENDER, "-b", "--python-exit-code", "1", "-P", str(ROOT / "scripts/w150_blender_edit.py"), "--", "--blend", str(dst),
            "--report", str(d / "edit.json"), "--bone", "spine_03", "--frame", "100", "--degrees", "15"]
    r = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (d / "edit.log").write_text(r.stdout[-20000:] + r.stderr[-20000:], encoding="utf-8")
    if r.returncode != 0:
        raise SystemExit("edit check failed; see edit.log")
    rep = json.loads((d / "edit.json").read_text())
    rep["original_blend_unchanged"] = sha(src) == h0
    rep["protected_unchanged"] = protected() == before
    AC.run_blender("readback", d / "restored_readback.log", BLENDER, blend=rep["restored_copy"], report=d / "restored_readback.json", subframes="")
    rb_new = json.loads((d / "restored_readback.json").read_text())
    rb_old = json.loads((OUT / "actions/fresh_chain/fresh_chain_readback.json").read_text())
    rep["restored_fresh_readback"] = {"value_digest_equal": rb_new["value_digest"] == rb_old["value_digest"],
                                      "world_max_diff_m": max(float(np.linalg.norm(np.asarray(x["world"][b][q]) - np.asarray(y["world"][b][q])))
                                                              for x, y in zip(ints(rb_new), ints(rb_old)) for b in x["world"] for q in ("head", "tail"))}
    (d / "edit.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("edited", "undo", "restored", "original_blend_unchanged", "restored_fresh_readback")}, indent=1))


# ---------------------------------------------------------------------------------------------- render/compose ---
NON_DEFORM = ("center_of_mass", "interaction")
S1_OFFSET = 78  # W149: Action frame a <-> S1 source frame a + 78


def windows():
    """Declared review windows -> [(source_frame, blender_frame)]."""
    rv = json.loads((W150 / "review/review.json").read_text())["jobs"]
    w = {"fresh": [(f, f + 1) for f in range(0, 450, 4)], "s1": [(b + S1_OFFSET, b) for b in range(150, 241, 3)]}
    for name, key in (("c02", "c02_downtown_rampAndStairs_00"), ("c03", "c03_downtown_runForBus_00"), ("c05", "c05_downtown_sitOnStairs_00"),
                      ("c06", "c06_downtown_walking_00")):
        lo, hi = rv[key]["frames"]
        b0 = rv[key]["action_frames"][0] - lo
        w[name] = [(f, f + b0) for f in range(lo, hi + 1, 2)]
    return w


def cmd_render(a):
    d = OUT / "render"
    d.mkdir(parents=True, exist_ok=True)
    before = protected()
    log = {"schema": "animcv_w151_render_v1", "actions": {}}
    for name, fr in windows().items():
        _, adir, bname, cname = DEV[name]
        rbs = {"A": json.loads((adir / f"{bname}_readback.json").read_text()), "B": json.loads((OUT / "actions" / cname / f"{cname}_readback.json").read_text())}
        P = []
        for rb in rbs.values():
            world = {int(f["blender_frame"]): f["world"] for f in ints(rb)}
            P += [world[b][bone][q] for _, b in fr for bone in world[b] if bone not in NON_DEFORM for q in ("head", "tail")]
        P = np.asarray(P)
        lo, hi = P.min(0), P.max(0)
        c, ext = ((lo + hi) / 2).tolist(), hi - lo
        views = [{"name": "front", "ortho_scale": float(max(ext[0], ext[2]) * 1.15 + 0.4), "centre": c, "offset": [0.0, -6.0, 0.0]},
                 {"name": "side", "ortho_scale": float(max(ext[1], ext[2]) * 1.15 + 0.4), "centre": c, "offset": [6.0, 0.0, 0.0]},
                 {"name": "oblique", "ortho_scale": float(np.linalg.norm(ext) + 0.4), "centre": c, "offset": [4.0, -4.0, 2.5]}]
        jobs = d / f"jobs_{name}.json"
        jobs.write_text(json.dumps({"size": 360, "views": views, "frames": [{"blender_frame": b} for _, b in fr]}))
        for tag, blend in (("A", adir / f"{bname}.blend"), ("B", OUT / "actions" / cname / f"{cname}.blend")):
            out = d / f"{name}_{tag}"
            if out.exists():
                raise SystemExit(f"STOP: {out} exists")
            cmd = [BLENDER, "-b", "-t", "4", "--python-exit-code", "1", "-P", str(ROOT / "src/blender/experimental_action_stage.py"), "--", "render",
                   "--blend", str(blend), "--jobs", str(jobs), "--out-dir", str(out)]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
            (d / f"render_{name}_{tag}.log").write_text(" ".join(cmd) + "\n" + r.stdout[-4000:] + "\n" + r.stderr[-4000:], encoding="utf-8")
            if r.returncode != 0:
                raise SystemExit(f"STOP: render {name} {tag}")
        log["actions"][name] = {"frames": len(fr), "views": views}
        print(name, len(fr))
    log["protected_unchanged"] = protected() == before
    (d / "render_execution.json").write_text(json.dumps(log, indent=1))


def cmd_compose(a):
    import cv2
    import w146b_animation_evidence as EV
    d = OUT / "render"
    H = 300
    s1_frames = EV.source_frames()
    dev = json.loads((OUT / "dev.json").read_text())

    def lab(im, text, col=(255, 255, 255)):
        cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
        cv2.putText(im, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        return im

    def fit(im):
        return cv2.resize(im, (int(round(im.shape[1] * H / im.shape[0])), H), interpolation=cv2.INTER_AREA)

    keys = {"c02": "c02_downtown_rampAndStairs_00", "c03": "c03_downtown_runForBus_00", "c05": "c05_downtown_sitOnStairs_00", "c06": "c06_downtown_walking_00"}

    def source(name, f):
        if name == "s1":
            return fit(s1_frames[f])
        key = "fresh" if name == "fresh" else keys[name]
        return fit(cv2.imread(str(W150 / "review" / key / "source" / f"src_{f:04d}.jpg")))

    E = {}
    rig, A = rig_A()
    for name in DEV:
        st = load_dev_state(name)
        base = TR.transfer(st, rig, A, SMPL24_BASERIG_FULL)
        cand = C.chain_transfer(st, rig, A, PROFILE)
        src = MX.source_positions(st, A, base.Q)
        E[name] = (MX.evaluate(st, rig, A, base.values, src_pos=src)["E_pn"], MX.evaluate(st, rig, A, cand.values, src_pos=src)["E_pn"])

    def tile(name, f, b):
        rows = []
        for tag, col, title in (("A", (120, 200, 255), "A W150 full"), ("B", (140, 255, 140), "B W151 chain")):
            e = E[name][0 if tag == "A" else 1][b - 1]
            r = [lab(source(name, f), f"source {f} / Action {b}") if tag == "A" else np.zeros_like(source(name, f))]
            for v in ("front", "side", "oblique"):
                r.append(lab(fit(cv2.imread(str(d / f"{name}_{tag}" / f"{v}_f{b:04d}.png"))), f"{title} {v}  pelvis-neck err {e:.1f}deg", col))
            rows.append(np.concatenate(r, 1))
        return np.concatenate(rows, 0)

    out = d / "compose"
    out.mkdir(exist_ok=True)
    rep = {"schema": "animcv_w151_compose_v1", "note": "diagnostic orthographic views; identical views for A and B; rotation-only Actions; "
           "error label = Python pelvis->neck transfer error (vs native WHAM chain), not reference accuracy", "videos": {}, "sheets": {}}
    for name, fr in windows().items():
        t0 = tile(name, *fr[0])
        size = (t0.shape[1] // 2 * 2, t0.shape[0] // 2 * 2)
        fps = 30.0 / (fr[1][0] - fr[0][0])
        vid = out / f"w151_{name}_A_vs_B.mp4"
        wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        for f, b in fr:
            wr.write(cv2.resize(tile(name, f, b), size))
        wr.release()
        pick = [fr[int(round(i * (len(fr) - 1) / 4))] for i in range(5)]
        sheet = np.concatenate([tile(name, f, b) for f, b in pick], 0)
        sheet = cv2.resize(sheet, (sheet.shape[1] * 3 // 5, sheet.shape[0] * 3 // 5), interpolation=cv2.INTER_AREA)
        sp = out / f"w151_{name}_sheet.jpg"
        cv2.imwrite(str(sp), sheet, [cv2.IMWRITE_JPEG_QUALITY, 86])
        rep["videos"][name] = {"file": vid.name, "frames": len(fr), "fps": fps}
        rep["sheets"][name] = {"file": sp.name, "source_frames": [f for f, _ in pick]}
        print(name, vid.name)
    (out / "compose.json").write_text(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("authenticate", "controls", "dev", "actions", "blender-eval", "edit", "render", "compose"))
    a = ap.parse_args()
    {"authenticate": cmd_authenticate, "controls": cmd_controls, "dev": cmd_dev, "actions": cmd_actions, "blender-eval": cmd_blender_eval,
     "edit": cmd_edit, "render": cmd_render, "compose": cmd_compose}[a.mode](a)


if __name__ == "__main__":
    main()
