"""Source-skeleton x target-rig transfer profiles (pairwise; no universal anatomical ontology).

A profile names, for every driven target bone, the source joint whose global rotation drives it and the source child
joint that defines the segment direction (None = upright rest equivalence, D = I).  ``hinge_chains`` declares limb
chains whose rest correspondence is hinge-aligned: (proximal bone, distal bone, source joint carrying the hinge axis).
Profiles are the W149 MATCHED and FULL mappings, unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

BASERIG_ID = "W105_BaseRig_Skinned"


@dataclass(frozen=True)
class TransferProfile:
    profile_id: str
    source_skeleton: str
    target_rig: str
    bones: tuple            # ((bone, source_joint, source_child_or_None), ...) in declaration order
    hinge_chains: tuple     # ((bone, proximal_bone, distal_bone, hinge_source_joint), ...)
    unsupported: tuple      # ((articulation, reason), ...)
    scope_note: str = ""

    @property
    def channels(self):
        return ["__object__"] + [b for b, _, _ in self.bones]

    def mapping(self):
        return {b: (j, c) for b, j, c in self.bones}

    def hinge(self, bone):
        for b, p, d, j in self.hinge_chains:
            if b == bone:
                return p, d, j
        return None

    def to_dict(self):
        return {"profile_id": self.profile_id, "source_skeleton": self.source_skeleton, "target_rig": self.target_rig,
                "bones": [list(x) for x in self.bones], "hinge_chains": [list(x) for x in self.hinge_chains],
                "unsupported": dict(self.unsupported), "scope_note": self.scope_note}


_LIMB_HINGES = (("upperarm_l", "upperarm_l", "lowerarm_l", "left_elbow"), ("lowerarm_l", "upperarm_l", "lowerarm_l", "left_elbow"),
                ("upperarm_r", "upperarm_r", "lowerarm_r", "right_elbow"), ("lowerarm_r", "upperarm_r", "lowerarm_r", "right_elbow"),
                ("thigh_l", "thigh_l", "calf_l", "left_knee"), ("calf_l", "thigh_l", "calf_l", "left_knee"),
                ("thigh_r", "thigh_r", "calf_r", "right_knee"), ("calf_r", "thigh_r", "calf_r", "right_knee"))

_COMMON_UNSUPPORTED = (
    ("root translation", "not keyed: the reference backend's translation is nominal camera-relative, not verified world motion"),
    ("body shape", "target rig proportions are preserved; source shape stays in the backend payload"),
    ("fingers", "SMPL-24 has no finger joints; BaseRig fingers stay at rest (never fabricated)"),
    ("toes", "BaseRig has no toe bones; SMPL left_foot/right_foot (toe) rotations are not transferred"),
)

SMPL24_BASERIG_MATCHED = TransferProfile(
    "smpl24_to_baserig_matched_v1", "smpl24_v1", BASERIG_ID,
    (("spine_01", "spine3", None), ("thigh_l", "left_hip", "left_knee"), ("calf_l", "left_knee", "left_ankle"),
     ("thigh_r", "right_hip", "right_knee"), ("calf_r", "right_knee", "right_ankle"),
     ("upperarm_l", "left_shoulder", "left_elbow"), ("lowerarm_l", "left_elbow", "left_wrist")),
    tuple(h for h in _LIMB_HINGES if h[0] in ("thigh_l", "calf_l", "thigh_r", "calf_r", "upperarm_l", "lowerarm_l")),
    _COMMON_UNSUPPORTED + (
        ("matched scope", "only Object, spine_01, legs and the LEFT arm are driven (W126/W146B/W149 C scope); spine_01 carries "
                          "the whole native thorax because spine_02..05, clavicles, neck, right arm, hands and feet stay at rest"),),
    "W149 C: identical channel scope and data paths to A (W126) and B (W146B)")

SMPL24_BASERIG_FULL = TransferProfile(
    "smpl24_to_baserig_full_v1", "smpl24_v1", BASERIG_ID,
    (("spine_01", "spine1", "spine2"), ("spine_03", "spine2", "spine3"), ("spine_05", "spine3", "neck"),
     ("neck_01", "neck", "head"), ("neck_02", "head", None), ("clavicle_l", "left_collar", "left_shoulder"),
     ("clavicle_r", "right_collar", "right_shoulder"), ("upperarm_l", "left_shoulder", "left_elbow"),
     ("lowerarm_l", "left_elbow", "left_wrist"), ("hand_l", "left_wrist", "left_hand"),
     ("upperarm_r", "right_shoulder", "right_elbow"), ("lowerarm_r", "right_elbow", "right_wrist"),
     ("hand_r", "right_wrist", "right_hand"), ("thigh_l", "left_hip", "left_knee"), ("calf_l", "left_knee", "left_ankle"),
     ("foot_l", "left_ankle", "left_foot"), ("thigh_r", "right_hip", "right_knee"), ("calf_r", "right_knee", "right_ankle"),
     ("foot_r", "right_ankle", "right_foot")),
    _LIMB_HINGES,
    _COMMON_UNSUPPORTED + (
        ("spine 3 -> 5", "SMPL spine1/2/3 drive spine_01/03/05; spine_02 and spine_04 inherit (identity basis)"),
        ("head", "BaseRig has neck_01/neck_02 only; neck_02 carries the SMPL head joint"),
        ("SMPL hand joints (22, 23)", "used only as the wrist segment direction for hand_l/hand_r; no finger articulation"),),
    "W149 C_full: 19 driven bones (supplementary full-body)")

PROFILES = {p.profile_id: p for p in (SMPL24_BASERIG_MATCHED, SMPL24_BASERIG_FULL)}
SCOPES = {"matched": SMPL24_BASERIG_MATCHED, "full": SMPL24_BASERIG_FULL}
