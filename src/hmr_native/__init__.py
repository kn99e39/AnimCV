"""HMR-native reconstruction foundation (W150; experimental, additive, opt-in).

Established Human Motion Recovery -> model-independent Human Motion State -> rotation-aware rig transfer -> editable
Animation Base (Blender Action).  Nothing in the default ``motion-tool`` CLI/GUI imports this package; it is reached only
through ``python -m hmr_native``.

Module ownership
  rotation        rotation conversions and SO(3) utilities (numpy)
  skeleton        source skeleton identity and hierarchy (``SkeletonSpec``; SMPL-24 is one instance, not a requirement)
  state           Human Motion State contract: identity, time, skeleton, rotations, joints, rest offsets, coordinate
                  frames, field status, numerical validity, provenance; native backend payload kept separately
  backends        reconstruction backend boundary (``base``) and the frozen WHAM reference backend (``wham``)
  profiles        source-skeleton x target-rig transfer profiles (SMPL-24 -> W126 BaseRig: matched, full)
  transfer        rotation-aware transfer onto a target rig's own rest frames and parent chain
  action          W116-compatible Animation Base state file + Blender Action build / fresh readback
  cli             opt-in entrypoint: ``reconstruct`` (backend host), ``animate`` (Blender host), ``run`` (both)
"""

SCHEMA = "animcv_human_motion_state_v1"
