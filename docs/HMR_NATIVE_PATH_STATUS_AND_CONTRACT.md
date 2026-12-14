# HMR-native path — status and contract record (living document)

Last updated: **2026-12-14 (W151)**. This page is the living record for the opt-in `src/hmr_native` path. The numbered
worklogs (149, 150, 151) carry the evidence. This page carries the current status and the contract vocabulary. Update
it with a dated note; do not rewrite earlier worklogs.

## 1. Four distinct things (do not conflate)

| Path | Status (2026-12-14) | Entry point | Evidence |
|---|---|---|---|
| **Legacy default Production** | Unchanged default. FramePose/MotionGraph/Blender export path as documented in `Architecture_v3_FramePose.md` and `Architecture_v2.md`. It never imports `hmr_native` (W150 audit). | default CLI / GUI | W150 §3, test `test_default_cli_and_gui_do_not_reach_hmr_native` |
| **Opt-in HMR-native foundation** | EXPERIMENTAL, opt-in. Backend contract → Human Motion State → reusable BaseRig transfer → editable Blender Action. Default scopes are `full` (W150 profile `smpl24_to_baserig_full_v1`) and `matched`. | `python -m hmr_native reconstruct / animate / run` | Worklogs 149, 150 |
| **W151 chain-aware spine candidate** | EXPERIMENTAL candidate, opt-in only via `--scope full_chain`. Not the default; not adopted into the foundation's default profile. | `python -m hmr_native animate --scope full_chain` | Worklog 151 |
| **Future Motion-aware VLM** | Not implemented. W147/W148 were capability audits only. Nothing in the HMR-native path depends on a VLM. | — | Worklogs 147, 148; W150 §14 |

## 2. Layer vocabulary

- **Native source anatomy.** The backend's own skeleton and parametrisation, kept as-is. For WHAM it is SMPL-24:
  parent-relative rotations, the shaped rest skeleton (betas → J_regressor), and a camera-relative root. The source
  rest skeleton is subject-specific. Its spine has 3 joints between pelvis and neck (4 segments).
- **Canonical state (Human Motion State).** `hmr_native.state`. It holds native rotations, rest offsets and joints
  with explicit coordinates, units, time identity and per-field status (OBSERVED / INFERRED_BY_MODEL / DERIVED /
  NOMINAL / IDENTITY / UNAVAILABLE). It is skeleton-agnostic: nothing in it is BaseRig-specific.
- **Transfer profile.** `hmr_native.profiles`. A declared per-bone mapping from source segments to target bones,
  plus the list of things it does not support. W150 `full` maps one source segment to one rig bone and leaves
  `spine_02/04` at identity.
- **Chain constraints (W151, experimental).** `hmr_native.chain`. Used where the source and target chains are not
  isomorphic (SMPL 4 spine segments vs BaseRig 5 spine bones plus a rigid neck attachment). It is declared as:
  - a chain correspondence (anchors, normalised arc-length parametrisation)
  - hard constraints (thorax anchor, chord fidelity, rotation-only)
  - soft objectives (twist rotation field, rest equivalence)

  Everything outside the chain is the W150 transfer.
- **Editable channels.** The Blender Action contains:
  - one object rotation channel
  - one quaternion channel per driven pose bone
  - CONSTANT interpolation, integer keys, no location keys

  `full` keys 19 pose bones (80 fcurves). `full_chain` keys 21 (88 fcurves; adds `spine_02` and `spine_04`). The
  editable values are pose-bone local rotations. A change to a parent's channel moves its children globally (normal
  FK). In `full_chain`, the `spine_05` *local* key therefore differs from W150 while its armature-space rotation is
  identical.

## 3. State-contract concerns (recorded, not fixed; W151 review)

These are documented observations about `src/hmr_native/state.py` and `backends/wham.py` at commit `a9dbd43` and
after. None was changed in W151. None affects the W150/W151 measurements, because those always re-validate inputs
explicitly.

1. **FK consistency is reported, not enforced.** `validate()` checks shapes, finiteness, SO(3), local/global tree
   consistency and time identity. It does not check that `joints` equals FK(`global_rotation`, `rest_offsets`). That
   residual is only reported in `meta.numerical_validity.native_fk_reproduces_joints_max_m`.
2. **Subset metadata can go stale.** `subset()` copies the parent's metadata and adds `time.subset_of`. Several
   fields still describe the parent state:
   - `time.first` / `last` / `count` / `contiguous`
   - `numerical_validity`
   - `arrays_sha256`
3. **Optional field serialisation.** `save()` writes only `COMMON_ARRAYS`. An optional array placed in `arrays`
   (e.g. `per_joint_confidence`) would be dropped silently while its `field_status` could still say "available".
   Today every backend declares optional fields UNAVAILABLE, so nothing is lost yet.
4. **WHAM runtime identity.** What is enforced:
   - `check_available()` pins the four released WHAM payloads and the SMPL model by SHA-256.

   What is not enforced:
   - The WHAM source tree is only checked for `demo.py`; its code version and Python environment are not pinned.
   - `WhamBackend.track_to_state()` (static) accepts any track dict and any SMPL object, and does not re-check the
     model hash. Callers (`w150_remote.model()`, `WhamBackend._model()`) do.
   - Track identity is `TRACK_CONTINUITY_UNVERIFIED`.

## 4. W151 candidate in one paragraph

`smpl24_to_baserig_full_chain_v1` (chain `smpl_spine4seg_to_baserig_spine5_v1`):
- `spine_05` keeps the W150 thorax rotation, so clavicles, neck, head, arms and legs keep their W150 desired rotations.
- `spine_01..04` each span a normalised arc interval of the target chain (spine_01.head → spine tails → neck_01.head)
  and point along the posed source chord over the same interval of the SMPL chain pelvis→spine1→spine2→spine3→neck.
- Twist comes from a slerp rotation field along the source chain.

Measured result (prospective, frozen declaration `w151_declaration.json`):
- Pelvis→neck transfer error: pooled median 17.2° → 1.5° (Python and Blender readback), with the largest drop on
  sitting (28.2° → 0.45°).
- Referenced 3DPW rows, reference-relative pelvis→neck: 19.6° → 4.9°, against 4.5° for WHAM's own SMPL chain.
- Non-spine channels are unchanged.

Not adopted as default. Human acceptance of the animation is pending (`user_eval/W151_chain_spine`).
