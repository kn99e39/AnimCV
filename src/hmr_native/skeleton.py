"""Source skeleton identity and hierarchy.  The state is generic over ``SkeletonSpec``; SMPL-24 is the skeleton of the
verified reference backend, not a requirement of the contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SkeletonSpec:
    skeleton_id: str
    joint_names: tuple
    parents: tuple                 # parents[0] == -1; parents[k] < k (topological order)
    rest_frame: str                # what an identity local rotation means
    model_axes: str                # axes of the skeleton's own rest coordinates
    hinge_axes: tuple = ()         # optional ((joint_name, (x, y, z)), ...) native flexion axes in joint frames

    def __post_init__(self):
        if len(self.joint_names) != len(self.parents) or self.parents[0] != -1:
            raise ValueError("skeleton: names/parents mismatch or root parent is not -1")
        if any(not (0 <= p < k) for k, p in enumerate(self.parents) if k):
            raise ValueError("skeleton: parents must be topologically ordered")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("skeleton: duplicate joint names")

    @property
    def n_joints(self):
        return len(self.parents)

    def index(self, name):
        return self.joint_names.index(name)

    def hinge_axis(self, name):
        return dict(self.hinge_axes).get(name)

    def to_dict(self):
        return {"skeleton_id": self.skeleton_id, "joint_names": list(self.joint_names), "parents": list(self.parents),
                "rest_frame": self.rest_frame, "model_axes": self.model_axes,
                "hinge_axes": {k: list(v) for k, v in self.hinge_axes}}

    @staticmethod
    def from_dict(d):
        return SkeletonSpec(d["skeleton_id"], tuple(d["joint_names"]), tuple(d["parents"]), d["rest_frame"], d["model_axes"],
                            tuple((k, tuple(v)) for k, v in d.get("hinge_axes", {}).items()))


SMPL24 = SkeletonSpec(
    "smpl24_v1",
    ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle", "right_ankle",
     "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head", "left_shoulder",
     "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hand", "right_hand"),
    (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21),
    "all joint frames coincide with the model axes at the T-pose (local rotation = identity)",
    "+x subject-left, +y up, +z front (SMPL model axes)",
    # native flexion axes (positive rotation flexes): knees shank backward about +x; elbows forearm forward
    (("left_knee", (1.0, 0.0, 0.0)), ("right_knee", (1.0, 0.0, 0.0)),
     ("left_elbow", (0.0, -1.0, 0.0)), ("right_elbow", (0.0, 1.0, 0.0))))

SKELETONS = {SMPL24.skeleton_id: SMPL24}


def globals_from_locals(parents, root, local):
    """root (T,3,3), local (T,J-1,3,3) -> global (T,J,3,3) in the root's coordinate frame."""
    T, J = len(root), len(parents)
    G = np.zeros((T, J, 3, 3))
    G[:, 0] = root
    for k in range(1, J):
        G[:, k] = G[:, parents[k]] @ local[:, k - 1]
    return G


def locals_from_globals(parents, G):
    L = np.zeros((len(G), len(parents) - 1, 3, 3))
    for k in range(1, len(parents)):
        L[:, k - 1] = np.swapaxes(G[:, parents[k]], -1, -2) @ G[:, k]
    return L


def fk_positions(parents, G, rest_offsets, root_position):
    """J_k = J_parent + G_parent . offset_k ; rest_offsets (T,J,3) are child-minus-parent in the parent's rest frame."""
    T, J = G.shape[:2]
    out = np.zeros((T, J, 3))
    out[:, 0] = root_position
    for k in range(1, J):
        p = parents[k]
        out[:, k] = out[:, p] + np.einsum("tij,tj->ti", G[:, p], rest_offsets[:, k])
    return out


def rest_offsets_from_joints(parents, G, joints):
    """Per-frame rest offsets implied by globals and posed joints (inverse of ``fk_positions``)."""
    off = np.zeros(joints.shape)
    for k in range(1, len(parents)):
        p = parents[k]
        off[:, k] = np.einsum("tji,tj->ti", G[:, p], joints[:, k] - joints[:, p])
    return off
