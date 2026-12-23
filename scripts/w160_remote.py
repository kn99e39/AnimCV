#!/usr/bin/env python3
"""W160 source surface / region landmarks (vislab70, CPU only; private outputs).

For every W159 state (clip x group in G30 / Ai / Bi / C30) the neutral SMPL model is posed with the state's own native
rotations and a per-frame shape fitted to the state's own rest skeleton (states do not store betas):

    betas_t = argmin || J_regressor (v_template + shapedirs betas) - rest_joints_t ||   (linear least squares, 24x3 eq.)

and the resulting vertices are placed on the state's pelvis joint.  Only these landmarks are written (camera axes,
metres, same rows as the state):

    face      SMPL vertex 332 (nose tip)
    head_c    centroid of the vertices whose dominant skinning joint is 15 (head)
    hand_c_l  centroid of the vertices whose dominant skinning joint is 20 or 22 (left wrist / hand)
    hand_c_r  centroid of the vertices whose dominant skinning joint is 21 or 23

plus fit diagnostics (rest-joint residual of the shape fit, posed-joint residual vs the state's joints).  Gender:
the 3DPW reference was fitted with gendered models; the neutral model is used for every group (declared limitation).
Each landmark is re-anchored to its own joint of the state (offset in that joint's frame taken from the fitted neutral
model), so landmarks are consistent with the state's joints for every group (posed-joint residual of the neutral fit is
reported: ~0 for HMR / WHAM, 20-33 mm for the gendered GT).

  CUDA_VISIBLE_DEVICES= python w160_remote.py landmarks --states /ssd/nd/animcv-w159/states --out /ssd/nd/animcv-w160/landmarks
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
SMPL_PATH = Path("/home/nd/animcv-w146a.AH3KSpVl/inbox/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl")
SMPL_SHA = "98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42"
GROUPS = ("G30", "Ai", "Bi", "C30")
NOSE = 332
NAMES = ("face", "head_c", "hand_c_l", "hand_c_r")
ANCHOR = (15, 15, 20, 21)      # joint each landmark is rigidly attached to (head, head, left wrist, right wrist)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rest_joints(offsets, parents):
    J = np.zeros_like(offsets)
    for j in range(1, offsets.shape[1]):
        J[:, j] = J[:, parents[j]] + offsets[:, j]
    return J


def cmd_landmarks(a):
    import torch
    from smplx import SMPL
    from hmr_native import state as S
    if sha(SMPL_PATH) != SMPL_SHA:
        raise SystemExit("STOP: SMPL identity")
    torch.set_num_threads(8)
    m = SMPL(str(SMPL_PATH), gender="neutral", create_transl=False).eval()
    vt = m.v_template.numpy()
    sd = m.shapedirs.numpy()[:, :, :10]
    Jr = m.J_regressor.numpy()
    W = m.lbs_weights.numpy()
    parents = m.parents.numpy().copy()
    parents[0] = -1
    dom = W.argmax(1)
    regions = {"head_c": np.where(dom == 15)[0], "hand_c_l": np.where(np.isin(dom, (20, 22)))[0],
               "hand_c_r": np.where(np.isin(dom, (21, 23)))[0]}
    # rest joints as an affine function of betas: J(b) = J0 + Jb @ b, J0 (24,3), Jb (24,3,10); J relative to the pelvis
    J0 = Jr @ vt
    Jb = np.einsum("jv,vkb->jkb", Jr, sd)
    J0r, Jbr = J0 - J0[:1], Jb - Jb[:1]
    Amat = Jbr.reshape(-1, 10)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"schema": "animcv_w160_source_landmarks_v1", "smpl_sha256": SMPL_SHA, "nose_vertex": NOSE,
               "region_sizes": {k: int(len(v)) for k, v in regions.items()}, "groups": list(GROUPS), "clips": {}}
    t0 = time.time()
    for cdir in sorted(Path(a.states).iterdir()):
        for g in GROUPS:
            p = cdir / g
            if not (p / "state.npz").exists():
                continue
            st = S.load(p)
            off = st.arrays["rest_offsets"]
            Jrest = rest_joints(off, parents)                       # (T,24,3) pelvis-relative rest joints
            b, res, *_ = np.linalg.lstsq(Amat, (Jrest - J0r[None]).reshape(len(off), -1).T, rcond=None)
            betas = b.T                                             # (T,10)
            fit_res = np.linalg.norm((J0r[None] + np.einsum("jkb,tb->tjk", Jbr, betas)) - Jrest, axis=-1)
            L = st.arrays["local_rotation"]
            go = st.arrays["root_orientation"]
            lm, jres = [], []
            for s in range(0, len(L), 256):
                e = slice(s, s + 256)
                with torch.no_grad():
                    o = m(betas=torch.tensor(betas[e], dtype=torch.float32),
                          global_orient=torch.tensor(go[e][:, None], dtype=torch.float32),
                          body_pose=torch.tensor(L[e], dtype=torch.float32), pose2rot=False)
                V = o.vertices.numpy().astype(np.float64)
                Jm = o.joints.numpy()[:, :24].astype(np.float64)
                shift = st.arrays["joints"][e][:, :1] - Jm[:, :1]
                V, Jm = V + shift, Jm + shift
                jres.append(np.linalg.norm(Jm - st.arrays["joints"][e], axis=-1).max(1))
                raw = np.stack([V[:, NOSE]] + [V[:, regions[k]].mean(1) for k in NAMES[1:]], 1)
                # anchor each landmark rigidly to its own joint of the STATE: offset in the joint's frame from the fitted
                # neutral model, re-applied at the state's joint (exact for HMR / WHAM, corrects the gendered-GT mismatch)
                G = st.arrays["global_rotation"][e]
                Js = st.arrays["joints"][e]
                fixed = np.empty_like(raw)
                for k, j in enumerate(ANCHOR):
                    off = np.einsum("tji,tj->ti", G[:, j], raw[:, k] - Jm[:, j])
                    fixed[:, k] = Js[:, j] + np.einsum("tij,tj->ti", G[:, j], off)
                lm.append(fixed)
            lm = np.concatenate(lm)
            jres = np.concatenate(jres)
            d = out / cdir.name
            d.mkdir(exist_ok=True)
            np.savez_compressed(d / f"{g}.npz", source_frame=st.arrays["source_frame"], landmarks=lm, names=np.array(NAMES),
                                betas=betas, shape_fit_residual_m=fit_res.max(1), posed_joint_residual_m=jres)
            summary["clips"].setdefault(cdir.name, {})[g] = {
                "rows": int(len(lm)), "shape_fit_residual_mm_max": float(1000 * fit_res.max()),
                "posed_joint_residual_mm_max": float(1000 * jres.max()), "posed_joint_residual_mm_p95": float(1000 * np.percentile(jres, 95)),
                "state_arrays_sha256": st.meta.get("arrays_sha256")}
            print(cdir.name, g, summary["clips"][cdir.name][g], flush=True)
    summary["seconds"] = time.time() - t0
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("landmarks",))
    ap.add_argument("--states", default="/ssd/nd/animcv-w159/states")
    ap.add_argument("--out", default="/ssd/nd/animcv-w160/landmarks")
    a = ap.parse_args()
    {"landmarks": cmd_landmarks}[a.cmd](a)


if __name__ == "__main__":
    main()
