"""Read authentic S1 WHAM predictions as camera-relative W98 anatomical states."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.transform import Rotation
from smplx import SMPL
import torch

from motion.torso_frame import torso_frames
from run_external_hmr2_baseline import CV_TO_CANON, SMPL24_TO_17, smpl24_to_canonical17


# W94 and W98 use these columns to express the AnimCV body axes in SMPL rest axes.
SMPL_BODY = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
SOURCE_INTERVAL = np.arange(79, 319)
M1_CACHE_SHA = "7988bf4da320d4def763c81b9d9210905f70b7854e54d71974482392c2510f51"


def fk_joints(model, axis_angles, betas):
    joints = []
    with torch.no_grad():
        for pose, shape in zip(np.array_split(axis_angles, np.arange(64, len(axis_angles), 64)),
                               np.array_split(betas, np.arange(64, len(betas), 64))):
            result = model(global_orient=torch.as_tensor(pose[:, :3], dtype=torch.float32),
                           body_pose=torch.as_tensor(pose[:, 3:], dtype=torch.float32),
                           betas=torch.as_tensor(shape, dtype=torch.float32))
            joints.append(result.joints[:, :24].numpy())
    return np.concatenate(joints)


def track_state(track, model):
    frame_ids = np.asarray(track["frame_ids"], dtype=int)
    keep = np.isin(frame_ids, SOURCE_INTERVAL)
    frames = frame_ids[keep]
    pose, betas = (np.asarray(track[name])[keep] for name in ("pose", "betas"))
    if not frames.size:
        return None
    joints24 = fk_joints(model, pose, betas)
    joints = smpl24_to_canonical17(joints24)
    translation = np.asarray(track["trans"])[keep]
    matrices = Rotation.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(-1, 24, 3, 3)
    pelvis = CV_TO_CANON @ matrices[:, 0] @ SMPL_BODY
    thorax = np.full_like(pelvis, np.nan)
    for index, skeleton in enumerate(joints):
        frame, _ = torso_frames(skeleton)
        if frame is not None:
            thorax[index] = frame
    valid = np.isfinite(thorax).all(axis=(1, 2))
    relative = pelvis.transpose(0, 2, 1) @ thorax
    return {"source_frame": frames, "source_time_s": frames / 30, "action_frame": frames - 78,
            "pelvis": pelvis, "thorax": thorax, "pelvis_relative_thorax": relative,
            "pelvis_valid": np.ones(frames.size, dtype=bool), "thorax_valid": valid,
            "joints17_pelvis_relative_m": joints, "body_local_rotation_smpl": matrices[:, 1:],
            "shape_betas": betas, "nominal_camera_translation_m": translation @ CV_TO_CANON.T,
            "nominal_camera_joints17_opencv_m": joints24[:, SMPL24_TO_17] + translation[:, None]}


def increments(frames, matrices):
    valid = np.isfinite(matrices).all(axis=(1, 2))
    edges = (np.diff(frames) == 1) & valid[:-1] & valid[1:]
    if not edges.any():
        return {"adjacent_valid_edges": 0}
    previous = matrices[:-1][edges]
    following = matrices[1:][edges]
    step = np.degrees(Rotation.from_matrix(previous.transpose(0, 2, 1) @ following).magnitude())
    return {"adjacent_valid_edges": len(step), "median_deg": float(np.median(step)),
            "p95_deg": float(np.percentile(step, 95)), "max_deg": float(np.max(step))}


def source_motion(state, xy, validity):
    frames = state["source_frame"]
    camera_joints = state["nominal_camera_joints17_opencv_m"]
    depth = camera_joints[..., 2]
    predicted = 800.0 * camera_joints[..., :2] / np.where(depth > 0, depth, np.nan)[..., None]
    observed = xy[frames] * [640., 480.]
    output = {}
    for side, shoulder, wrist in (("left", 11, 13), ("right", 14, 16)):
        keep = validity[frames][:, [0, 8, shoulder, wrist]].all(axis=1)
        keep &= np.isfinite(predicted[:, [0, 8, shoulder, wrist]]).all(axis=(1, 2))
        lengths = [np.linalg.norm(points[:, 8] - points[:, 0], axis=1) for points in (observed, predicted)]
        keep &= (lengths[0] > 0) & (lengths[1] > 0)
        obs, pred = [(points[keep, shoulder, 1] - points[keep, wrist, 1]) / length[keep]
                     for points, length in zip((observed, predicted), lengths)]
        samples = {"paired_frames": len(obs)}
        if len(obs) > 1 and obs.std() > 0 and pred.std() > 0:
            samples["pearson_r"] = float(np.corrcoef(obs, pred)[0, 1])
        output[side] = samples
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", type=Path, required=True)
    parser.add_argument("--smpl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--m1-cache", type=Path)
    args = parser.parse_args()
    execution = json.loads((args.execution / "execution.json").read_bytes())
    if not execution["full_s1"] or execution["input_frames"] != 1631:
        raise RuntimeError("The execution record does not describe full native S1 inference")
    model = SMPL(str(args.smpl), gender="neutral", create_transl=False).eval()
    tracks = joblib.load(args.execution / "S1" / "wham_output.pkl")
    xy = validity = None
    if args.m1_cache:
        if hashlib.sha256(args.m1_cache.read_bytes()).hexdigest() != M1_CACHE_SHA:
            raise RuntimeError("The source-motion check requires the authenticated W126 M1 observations")
        with np.load(args.m1_cache, allow_pickle=False) as m1:
            if not np.array_equal(m1["frame_index"], np.arange(1631)):
                raise RuntimeError("M1 frame IDs differ from the original S1 frame order")
            xy, validity = m1["input_2d"][..., :2], m1["input_valid"]
    args.output.mkdir()
    summary = {"evaluation_regime": "authentic S1 RGB, no independent anatomical reference",
               "camera": execution["camera"], "source_sha256": execution["source_sha256"],
               "reported_frames": len(SOURCE_INTERVAL), "tracks": []}
    for subject, track in sorted(tracks.items()):
        state = track_state(track, model)
        if state is None:
            continue
        frames = state["source_frame"]
        np.savez_compressed(args.output / f"track-{int(subject)}.npz", **state)
        summary["tracks"].append({"upstream_track_id": int(subject), "pelvis_covered": len(frames),
                                  "thorax_covered": int(state["thorax_valid"].sum()),
                                  "missing_source_frames": np.setdiff1d(SOURCE_INTERVAL, frames).tolist(),
                                  "steps": {key: increments(frames, state[key]) for key in
                                            ("pelvis", "thorax", "pelvis_relative_thorax")}})
        if xy is not None:
            summary["tracks"][-1]["projected_wrist_elevation_vs_frozen_m1"] = source_motion(state, xy, validity)
    summary["coverage_order"] = [r["upstream_track_id"] for r in sorted(summary["tracks"],
                                 key=lambda track: (-track["pelvis_covered"], track["upstream_track_id"]))]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
