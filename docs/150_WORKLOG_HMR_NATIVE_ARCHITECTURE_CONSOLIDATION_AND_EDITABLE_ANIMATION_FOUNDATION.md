# Worklog — HMR-native Architecture Consolidation and End-to-End Editable Animation Foundation (2026-12-14)

Batch 150 ran on branch `Dual_Stage_Generator`.
- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited by W150.
- No model was trained and no model or dataset was acquired. No paid compute was used.
- **Compute, as chosen by the human before the run:**
  - vislab70 RTX 3080 Ti (GPU 1, `CUDA_VISIBLE_DEVICES=1`): the single fresh WHAM inference.
  - vislab70 CPU: SMPL / 3DPW conversion and evaluation.
  - Local Blender 5.1: Actions, readbacks, renders and the editability check.
  - The 3090 (GPU 0, another workload) was not touched. LabServer63 was not used.

[Frozen declaration](../examples/experimental_body_frame/w150_declaration.json) · [Aggregate evidence](../examples/experimental_body_frame/w150_result.json) · evidence script `scripts/w150_evidence.py`

**Overall.**
- **Consolidation:** the W149 experimental state and transfer are now an additive, opt-in package `src/hmr_native`, run as `python -m hmr_native reconstruct | animate | run`. Replaying the frozen W149 S1 state through it reproduces W149 C and C_full bit-for-bit (channel values 0.0; Blender world positions 0.0 m).
- **Numerical control:** the W149 H2(a) miss is caused by the float32 BaseRig rest matrices. Projecting each rest matrix to the nearest rotation (`polar`) gives 8e-15 / 9e-14 reproduction while changing rest frames by only 1.5e-5°. Under the declared adoption rule, `polar` became the consolidated default. The W149 result stays as recorded.
- **Fresh inference:** one genuine WHAM inference on a never-processed 3DPW clip (`outdoors_fencing_01`, 450 frames) and one `animate` call produced a 450-frame editable Action. Blender readback matches Python FK to 1.5e-6 m.
- **Negative finding:** on real 3DPW reference skeletons, the SMPL elbow axis is 2.6–3.9° off the rig's elbow hinge (knee 6.2–6.6°). The declared H3 elbow criterion (≤0.01°) therefore fails. Every other H3 criterion passes with margins of three orders of magnitude or more.
- **Visible-defect attribution:**
  - Individual driven bones are exact (≤7e-4° in Blender world).
  - The largest *transfer-introduced* shape difference is the trunk. The 5-segment BaseRig spine is driven by 3 SMPL spine joints, so `spine_02/04` keep the rig's rest curvature. Pelvis→neck direction differs by a median of 15–28° from the native pose, against 4.9° WHAM reconstruction error for the same chain on the fresh clip.
  - Limb shape differences are mostly reconstruction error (WHAM vs 3DPW: 9–55° per-bone median).

| Hypothesis | Declared verdict | Reading |
|---|---|---|
| H1 Consolidation | **SUPPORTED** | Group A identical for matched and full. Static + runtime import audits clean. Default CLI/GUI never reach `hmr_native`. 40/40 focused tests pass. |
| H2 End-to-end execution | **SUPPORTED** | Real WHAM inference (4 pinned weights loaded, load audit complete, hashed native output, validated state). Real editable Action: 450/450 frames, readback vs FK 1.5e-6 m, provenance and 6 unavailable fields recorded. |
| H3 Generalization of transfer | **NOT SUPPORTED as declared** (6/7 criteria) | Elbow off-hinge on reference motion 3.91° vs ≤0.01°. All finite. Source fidelity ≤5.0e-5°, reference fidelity ≤4.4e-12°, keys→native ≤8.2e-6°, readback ≤1.6e-6 m, bone length ≤4.2e-7 m. |
| H4 Downstream compatibility | **SUPPORTED** | Single ownership, complete frame mapping, CONSTANT integer keys, no location keys. A bounded edit changed one frame only and restoration was exact. Protected files byte-identical. Inventory documented (§13). Disclosure: Blender's undo operator is unavailable in background mode, so restoration used the recorded key values. |

---

## 1. Start / end revisions

- **Start:** `5de0fb9` (W149 commit; recorded as `repository_head_at_freeze` in the declaration).
- **During the run:** the human committed `19a3178` "Automation Stop" at 13:40 KST. It touches only `docs/next_batch.md` and the `third_party/mmpose` gitlink. W150 did not touch either.
- **End:** local commits on top of `19a3178` (no push): `6c6f89e` (code, tests, declaration, aggregate evidence), then this worklog.
- **Declaration:** `w150_declaration.json`, SHA-256 `04d15eaf…b161`. It was frozen before any:
  - numerical control
  - S1 replay
  - referenced or fresh evaluation
  - Blender build, render or edit
- **Amendments:** none.

## 2. Preserved identities

**Historical judgments, unchanged:**
- W149: H1 SUPPORTED; H2 NOT SUPPORTED as declared (2.06e-6 C / 1.24e-5 C_full vs 1e-6); H3 SUPPORTED; H4 SUPPORTED.
- W149 numbers are not recomputed or replaced. The W150 control (§6) explains the W149 miss but does not re-grade it.

**Protected files:** all were byte-identical at every check. Each W150 stage records `protected_unchanged: true`:
- replay, control, actions, edit, render, attribution
- the W126 tree: baseline + accepted `.blend`s

| File | SHA-256 |
|---|---|
| W126 `baseline.blend` (A) | declared |
| W126 `input_manifest.json` | declared |
| W126 S0 cache | declared |
| W146B `action_b.blend` (B) | declared |
| W146B WHAM state `track-0.npz` | declared |
| BaseRig rest JSON | `1dcdc826…` |
| BaseRig FBX | `c2947ba7…` |
| W149 `action_c.blend` | `90f15fbb…` |
| W149 `action_c_full.blend` | `ebc2cfdb…` |
| W149 S1 state | `d4adb7d8…` |

**Frozen backend condition:**

| Item | Value |
|---|---|
| `wham_vit_bedlam_w_3dpw.pth.tar` | `91d250d2…` |
| `hmr2a.ckpt` | `2dcf7963…` |
| `vitpose-h-multi-coco.pth` | `50e33f40…` |
| `yolov8x.pt` | `c4d5a3f0…` |
| SMPL neutral v1.0.0 | `98e65c74…` |
| `demo.yaml` | `290a7f8f…` |
| `demo.py` | `a637abf1…` |
| Settings | `run_global=False`, `run_smplify=False`, default `FLIP_EVAL: True` |

## 3. Architecture and module ownership

`src/hmr_native/` is additive and opt-in. Nothing in `src/` outside it imports it (`test_default_cli_and_gui_do_not_reach_hmr_native`). It imports none of:
- S0, `w102` / `w105` / `w116` / `w121` / `w126` / `w146` / `w149`, `run_*`
- `motion.torso_frame`, `framepose.s0`

This is checked by static AST and runtime `sys.modules` audits. The only shared dependency is the existing `retarget.framepose_fk` for the BaseRig alignment, the same derivation as W146B/W149. All code is Python 3.9 compatible (the WHAM environment).

| Module | Owns |
|---|---|
| `rotation` | rotvec/matrix/quaternion conversions (NaN-propagating), geodesic, `polar_so3`, two-vector rotation, swing–twist |
| `skeleton` | `SkeletonSpec` (names, parents, rest frame, model axes, hinge axes), `SMPL24`, tree FK / inverse, rest offsets |
| `state` | `HumanMotionState` contract `animcv_human_motion_state_v1`: build / validate / save / load / subset, field status, numerical validity |
| `backends.base` | `ReconstructionBackend`, `NativeOutput` (hashed native files), `BackendError` / `BackendUnavailable`, subject selection |
| `backends.wham` | pins, availability check, `infer` (subprocess in the WHAM env), `track_to_state` (shared by fresh inference and frozen replay), native field inventory |
| `backends.wham_runner` | runs inside the WHAM env with cwd = WHAM root: loader audit, upstream demo pipeline, `execution.json` |
| `profiles` | `TransferProfile`; `smpl24_to_baserig_matched_v1` (= W149 C), `smpl24_to_baserig_full_v1` (= W149 C_full, 19 bones); declared unsupported items |
| `transfer` | BaseRig loading (`rest_projection` none / polar), alignment, armature FK, the W149 transport (unchanged), reversibility |
| `action` | W116-compatible Animation State (`w116_animation_state_v1`, content-addressed `state_id`), Blender build / readback through the existing `src/blender/experimental_action_stage.py`, Blender-vs-Python FK |
| `cli` | `python -m hmr_native reconstruct \| animate \| run` |

**Unchanged:** Production MotionGraph, Generator, VLM, Camera Geometry, rig assets and the default CLI/GUI.

## 4. Backend and state contracts

**Backend contract:**
- `check_available()` verifies every pin and raises `BackendUnavailable` with the full missing list. Nothing is downloaded or guessed.
- `infer(video, out)` writes `native_output.json`: backend, directory, SHA-256 of each native file, provenance and tracks. `NativeOutput.verify()` refuses changed files.
- `to_state(native, subject)` builds the state. Subject `"longest"` means the most frames, with ties going to the lowest id. No reference data is consulted. An explicit integer track id is also accepted.
- An unknown backend name raises `BackendUnavailable`.

**State contract (`animcv_human_motion_state_v1`):**
- **Arrays:**
  - `source_frame`, `source_time_s` (= frame / fps)
  - `root_orientation`, `local_rotation`, `global_rotation` (SO(3) matrices)
  - `joints`, `rest_offsets`, `translation` (m)
- **Meta:**
  - time block: fps, rule, first, last, count, contiguous
  - skeleton spec, coordinates, units
  - field status per field (`OBSERVED | INFERRED_BY_MODEL | DERIVED | NOMINAL | IDENTITY | UNAVAILABLE` + verification note + frame)
  - provenance, backend payload reference (SHA-256), numerical validity
- **Validation rejects:**
  - non-finite values
  - non-increasing frames
  - time ≠ frame / fps
  - non-SO(3) rotations
  - globals inconsistent with the tree
  - undeclared optional fields
  - inconsistent availability
  - any calibration claim outside an explicit `calibrated_reliability` field
- **Optional fields must be declared:** `per_joint_confidence`, `per_frame_confidence`, `visibility`, `world_root_motion`, `calibrated_reliability`, `observability`. They default to UNAVAILABLE and are never filled.
- **Save / load:**
  - `save` refuses to overwrite and records `arrays_sha256`.
  - `load` verifies it, plus the backend payload hash when the payload file is present.
- `numerical_validity` states explicitly that it is "NOT reliability, observability or calibrated confidence".

**WHAM mapping (`track_to_state`):**
- Rotations: axis-angle → matrices, 1:1.
- Rest offsets: from SMPL shaped rest joints.
- Joints: SMPL FK + `trans`.
- Translation: NOMINAL ("NOT world root motion"). Subject identity: `TRACK_CONTINUITY_UNVERIFIED`.
- Shape (betas) and rest joints go to a private backend payload (licensed-model derived).

## 5. Native information preservation

- **Preserved 1:1 from WHAM:**
  - root orientation and 23 parent-relative rotations (camera OpenCV axes)
  - shape (payload) and frame ids
  - nominal camera translation (labelled)
- **Derived:** global rotations, joints and rest offsets, each re-checked:
  - fresh state orthonormality 2.1e-15
  - native FK reproduces joints to 4.6e-7 m
  - Group A S1 state: native FK 4.8e-7 m
- **Declared UNAVAILABLE in the state** (never fabricated): per-joint / per-frame confidence, visibility, observability, world root motion, calibrated reliability.
- **Information WHAM produces internally but does not carry into the state.** Found in Phase 9; details in §14.
  - ViTPose 2D keypoint scores (17×3, in `tracking_results.pth`). This is a 2D detector confidence, not a 3D or rotation confidence. The native output files keep it (hashed); the state does not.
  - Foot-contact probabilities (4 per frame). `demo.py` computes and flip-averages them, uses them in trajectory refinement, and drops them from `wham_output.pkl`.
  - `pose_world` / `trans_world`. They exist in the output, but with `run_global=False` they come from a zero-camera-motion rollout, so the state does not treat them as world motion.

## 6. Numerical diagnosis (Phase 3 control)

Identical S1 native state, identical rig geometry and identical transport. Only `rest_projection` differs (W149 `none` vs nearest-SO(3) `polar`). The tolerance stays 1e-6.

| Measure | matched | full |
|---|---|---|
| Rest orthonormality error, none → polar | 4.37e-7 → 1.7e-15 | (same rig) |
| Max rest-frame change none → polar | 1.48e-5° | 1.48e-5° |
| Python FK reproduction, none | **2.06e-6** (W149) | **1.24e-5** (W149) |
| Python FK reproduction, polar | 8.1e-15 | 9.3e-14 |
| Error growth with chain depth (none) | depth 0: 8e-8 → depth 7: 2.06e-6 | depth 8: 1.24e-5 (hand_l) |
| Channel change none → polar | 1.03e-4° | 5.5e-4° |
| Blender readback vs Python FK, polar | 1.55e-6 m | 1.49e-6 m |
| Blender world change none → polar | 6.5e-7 m | 2.7e-6 m |

**Conclusion:** the W149 miss comes from the float32 rest matrices compounding along the chain (`none` errors grow monotonically with depth, while `polar` sits at machine precision). The declared adoption gate (polar ≤1e-6, Blender ≤1e-5 m, rest change ≤1e-4°) holds, so the consolidated default became `polar` (`--rest-projection polar`).
- The BaseRig asset was not modified; projection happens in memory at load.
- With `none`, the W149 contract is still unmet, and that is recorded (`W149_original_contract.still_unmet_with_none`).
- The knee residual (4.40° on the generic skeleton) is unaffected; §7 has real-skeleton values.

**A fix during the run:**
- The first Blender-vs-Python comparison used the unrounded basis and gave 9e-6 m for full scope.
- `action.blender_vs_python` now decodes the basis from the *keyed* quaternions. With that change it gives 1.36e-6 / 1.42e-6 m, which equals W149.
- Group A was re-run from scratch after the fix.

## 7. Transfer results (Groups B and C, full and matched)

All numbers are aggregate. Per-row arrays stay private on vislab70 / `result/w150`.

**Definitions:**
- **Source fidelity:** rig bone axis vs native segment.
- **Reference fidelity:** the same quantity for the 3DPW reference state through the same transfer.
- **Reversibility:** native pelvis-relative rotations recovered from the channels.

| | Group B (4 clips, 14 actor×track groups, 682 rows) | Group C fresh (450 rows) |
|---|---|---|
| All finite | yes | yes |
| Source fidelity C_w (max) | ≤5.0e-5° | 4.5e-5° |
| Reference fidelity C_g (max) | ≤4.4e-12° | 4.2e-12° |
| Reversibility (max) | ≤5e-6° | 4.2e-6° |
| Consolidated vs `scripts/w149_transfer` | 0.0 (all tracks, both scopes) | — |
| polar vs none channel change | ≤5.1e-4° | — |
| **Elbow off-hinge on reference motion (max)** | **2.64–3.83°** | **3.68 / 3.91°** |
| Knee off-hinge on reference motion (max) | 6.24–6.49° | 6.59 / 6.61° |

**Hinge mechanism (not tuned):**
- The BaseRig elbow / knee hinge is perpendicular to the upper-arm / thigh bone by construction.
- The rest correspondence D prioritises bone direction, then aligns the SMPL native hinge axis (knee +x, left elbow −y, right elbow +y) as closely as the bone constraint allows.
- On real fitted SMPL rest skeletons, the native hinge axis is *not* perpendicular to the upper-arm / thigh segment (carrying angle, valgus). The residual is therefore a constant per reference body shape: median = max within each actor, 3.83 / 3.43° for actor 0 and 3.08 / 2.64° for actor 1. It is a property of the source/target skeleton pair, not of the motion.
- The declared H3 elbow gate was set from the generic hand-authored skeleton (0.001°). It fails on real skeletons. Bone directions remain exact.

**Reconstruction accuracy** (reported, not gated). This is C_w vs C_g, i.e. WHAM vs 3DPW native rotations through the same transfer:
- Pooled limb medians:
  - Group B tracks: 8.9–21.3°
  - Fresh: 14.9° (direction 10.9°, twist 7.1°)
- Fresh per-bone full medians:
  - calf_r 9.4°, spine_05 10.2°, spine_01 10.4°
  - thigh_l / thigh_r 13.0°, upperarm_l 14.1°, lowerarm_l 17.8°
  - spine_03 23.4°, hand_l 23.5°
  - lowerarm_r 39.7° (twist 35.3°), hand_r 55.0° (twist 48.5°)
- The right forearm / wrist error is mostly twist.
- MPJPE (pelvis-aligned) / PA-MPJPE medians: Group B 39.6–82.3 / 27.6–60.8 mm; fresh 61.8 / 40.3 mm.

**B (W146B joint-derived adapter) vs C (native rotations)**, matched-scope limb full medians:
- C is lower in 77 of 84 Group B (track, bone) pairs.
- The exceptions are all within 2.3°:
  - c03 actor 1: thigh_l 13.1 vs 13.9, calf_l ×3, calf_r 13.5 vs 14.2
  - c05 actor 1: thigh_r 18.2 vs 18.6
  - c06 actor 0: upperarm_l 12.5 vs 14.3
- Fresh: C is lower on 5 of 6 limb bones (upperarm_l 20.2 → 14.1, lowerarm_l 21.4 → 17.8, calf_r 13.8 → 9.4). The exception is calf_l: B 12.4 vs C 13.4.

## 8. S1 replay (Group A)

The frozen W149 S1 state (W146A/B WHAM, arrays `d4adb7d8…`, 240 frames) went through `hmr_native.transfer` with `rest_projection=none`. New Actions were then built with `hmr_native.action` and read back in a fresh Blender process.

| | matched | full |
|---|---|---|
| Channel values vs W149 (max abs) | **0.0** | **0.0** |
| Blender world positions vs W149 readback | **0.0 m** | **0.0 m** |
| Value digest equal / data paths equal / channels / frames | yes / yes / yes / 240 | yes / yes / yes / 240 |
| Ownership | armature `root`, slot `OBroot` | same |
| Blender vs Python FK | 1.36e-6 m | 1.42e-6 m |

The `state_id` differs from W149 only because the source / op metadata strings differ. The values are identical.

## 9. Referenced non-S1 (Group B)

- **Clips** (chosen by sequence name in the declaration before any W150 outcome): c02 rampAndStairs (178 rows), c03 runForBus (145), c05 sitOnStairs (179), c06 walking (180).
- **Rows:** every W146B phase-4 row with `reference_valid` and a WHAM track, grouped by (actor, track). Frozen W146B WHAM output was used; no inference.
- **Results:** §7.
- **Actions:** one full-scope Action per clip over the contiguous WHAM span of the clip's main track:

| Clip | Span (source frames) | Frames |
|---|---|---|
| c02 | 139–449 | 311 |
| c03 | 486–727 | 242 |
| c05 | 751–1198 | 448 |
| c06 | 150–595 | 446 |

## 10. Fresh execution (Group C, H2)

- **Source:** 3DPW TEST `outdoors_fencing_01`, native frames 0–449.
  - Built from the official JPEGs as a lossless FFV1 video (sha `1159cf29…`, 1920×1080, 30 fps). Its decode equals the JPEG decode.
  - Never processed by WHAM or any AnimCV animation path before.
- **Reconstruct:** `python -m hmr_native reconstruct --video <mkv> --backend wham --device cuda --out <run>`, run in the WHAM env on vislab70 with `CUDA_VISIBLE_DEVICES=1`.
  - Device and cost: RTX 3080 Ti, 106.4 s, peak CUDA 6.39 GB (declared budget 15 min / 10 GB).
  - All 4 pinned weights loaded. Loader audits (Network, TopDown, HMR2) have no missing required keys.
  - One track (id 0, frames 0–449).
  - Native files hashed: `execution.json` `6e33a175…`, `wham_output.pkl` `72352144…`, `tracking_results.pth` `87181a03…`.
  - State arrays `4804adde…`: subject track 0 (`longest`), validated, 6 unavailable fields recorded.
- **Animate:** `python -m hmr_native animate --state <state> --out <dir> --scope full` (and `--scope matched`), run locally.
  - 450 frames; 80 F-curves (full) / 32 (matched); CONSTANT; no location keys.
  - Readback vs Python FK: 1.51e-6 / 1.63e-6 m.
- **Evaluation** (after inference and state construction only):
  - Association to 3DPW actor 0 by the W146B 2D rule: 450/450 frames, no other track assigned.
  - Metrics: §7.
- **Placement limitation (declared):** the Action is rotation-only, with Object orientation but no root translation.
  - It does not reproduce the fencer's steps or the hand-held camera's motion.
  - The rendered world map is exactly `A · CV_TO_CANON · camera` (A = BaseRig alignment, 180° about z with a 2.1° tilt). This is verified per driven bone to ≤7e-4° in Blender world.

## 11. Blender / editability (Phase 7)

**Per-Action audit** (`analyze-actions`, fresh readbacks; 6 Actions: fresh full/matched, c02/c03/c05/c06 full):
- single Action, owned by the armature
- complete frame mapping (Blender frame = source − first + 1)
- all keys at integer frames and CONSTANT; no location keys
- build equals readback
- Blender vs Python FK ≤1.63e-6 m
- bone-length change ≤4.2e-7 m
- source fidelity ≤5.0e-5°
- native rotations recovered from Blender-stored keys ≤8.2e-6°

**Editability** (disposable copy of `fresh_full.blend`; the original's hash was checked before and after):
- `keyframe_insert` of a 20° rotation on `lowerarm_l` at frame 100 changed the value digest.
- FK changed at frame 100 only (max 0.157 m). Only `lowerarm_l`, `hand_l` and the left finger chain moved.
- The key count (36,000) and CONSTANT interpolation were preserved.
- `bpy.ops.ed.undo` is **not available in background mode** ("Undo disabled at startup in background-mode"). Restoration therefore re-inserted the recorded key values. The result: digest equal to the original, FK difference 0.0, and a fresh-process readback of the restored copy with an equal value digest and 0.0 m world difference.
- The original `.blend` is unchanged.

**Renders and review:**
- Orthographic front / side / oblique views; 1,710 renders.
  - fresh full and matched: every 2nd frame of 450.
  - Group B: centred 60-frame window per clip, every 2nd frame.
- Each is composed with the source frame and a native-WHAM-vs-3DPW-reference skeleton panel into review videos and sheets (`user_eval/W150_hmr_native_foundation/`, private).
- Framing was fixed once during the run:
  - The first framing used all bone bounds. Those include the non-skinned helper bones `center_of_mass` / `interaction` near the origin, which pushed the figure off-centre and cropped head and feet on the seated clip.
  - The final framing uses deforming bones × 1.15 + 0.4 m (the mesh extends about 0.15 m past bone tips).
  - All renders were redone; head, hands and feet are visible in every view.
- W126V pins are not inherited and are not claimed. FBX export was not redesigned.

## 12. Reconstruction vs transfer attribution

Composite chains were measured on Blender-read-back world positions. The rig chain is compared with the same native SMPL chain mapped by the exact transfer world map. This isolates what the *target rig* adds: proportions, undriven `spine_02/04`, matched-scope rest bones, and rest hip / shoulder geometry. The fresh native-vs-reference chain gives the *reconstruction* error for comparison.

| Chain (median °) | fresh full | fresh matched | c02 | c03 | c05 | c06 | S1 C_full | S1 C | Reconstruction (fresh, WHAM vs 3DPW) |
|---|---|---|---|---|---|---|---|---|---|
| trunk (spine1→neck) | 9.8 | 1.7 | 13.2 | 11.0 | 12.7 | 11.1 | 14.1 | 3.4 | 5.5 |
| pelvis→neck | 17.4 | 8.9 | 18.1 | 16.5 | 28.2 | 16.2 | 14.9 | 3.9 | 4.9 |
| shoulder line | 1.6 | 1.9 | 1.5 | 1.4 | 1.4 | 1.6 | 1.6 | 1.9 | 5.4 |
| arm_l (shoulder→wrist) | 0.4 | 0.4 | 0.5 | 0.4 | 0.9 | 2.2 | 2.3 | 2.3 | 9.5 |
| arm_r | 0.1 | **66.0** | 0.1 | 0.1 | 0.5 | 0.8 | 0.4 | **77.5** | 10.4 |
| leg_l / leg_r (hip→ankle) | 0.7 / 0.6 | 0.7 / 0.6 | 0.7 / 0.6 | 0.5 / 0.4 | 2.6 / 2.5 | 1.0 / 0.8 | 0.2 / 0.1 | 0.2 / 0.1 | 4.9 / 5.2 |
| hip line | 1.2 | 1.2 | 1.4 | 1.4 | 1.2 | 1.4 | 1.4 | 1.4 | 8.3 |
| pelvis→wrist l / r | 11.9 / 9.3 | 5.8 / 40.4 | 18.8 / 20.0 | 22.0 / 23.4 | 11.5 / 14.1 | 13.3 / 14.8 | 10.7 / 10.7 | 2.4 / 73.2 | 6.5 / 7.8 |
| Per-bone driven direction (max) | 6.5e-4 | 1.1e-4 | 5.9e-4 | 5.6e-4 | 5.7e-4 | 7.4e-4 | 7.9e-4 | 2.1e-4 | — |

**Attribution:**

| Origin | Defects | Evidence |
|---|---|---|
| **Transfer / rig** | Trunk lean and shape in full scope (e.g. fresh frame 0: upright person, rig leaning back about 24°). Hand position relative to pelvis (proportions plus trunk). Rest right arm in matched scope (66–78°, by design of the W126 scope). | Every chain made only of driven, directly connected bones is within about 2.6° (proportion-only). The trunk is not, because `spine_02/04` are undriven. |
| **Reconstruction (WHAM)** | Limb directions and twists, worst at the right forearm / wrist twist (35–49° median) and spine_03 (23°). | Per-bone C_w vs C_g, §7. |
| **Scope / unsupported** | Fingers and toes at rest. No root translation. Head = neck_02 only. | Declared in the profiles. |

**S1 (no reference):**
- The W149 rack-pose / bilateral-hands / trunk observations are consistent with the same transfer-side trunk residual: 14.1° trunk, 14.9° pelvis→neck in C_full.
- Limb chains are exact to ≤2.3° in C_full (proportions).
- S1 has no anatomical reference, so the reconstruction share there cannot be measured.

## 13. Downstream compatibility (Phase 8, documentation only; nothing modified)

| Consumer | Requires | Available from `hmr_native` | Gap |
|---|---|---|---|
| Production MotionGraph (`src/motion/motion_graph.py`: `MotionPoint` = semantic_name, frame_index, **position_2d**, position_3d, **confidence**, **visible**) | per-point 2D image positions, confidence, visibility; no rotations | 3D joints (camera, metres); frame identity; no 2D, confidence or visibility in the state | 2D keypoints and detector scores exist only in WHAM native `tracking_results.pth` (not in the state). Visibility / observability UNAVAILABLE. A MotionGraph adapter would have to label confidence as 2D-detector, not 3D. |
| Animation Base / editing (W116 Animation State, `w116_animation_state_v1`) | per-frame channel quaternions, rig id, content-addressed state id | produced directly (`hmr_native.action.animation_state`) | none for the BaseRig; other rigs need a profile. |
| Reliability (W123 assessor, calibrated sidecars) | per-frame / per-joint reliability, calibration | none; `numerical_validity` is explicitly not reliability | `calibrated_reliability` UNAVAILABLE; no calibration exists for this backend. |
| Camera Geometry (W140–W143) | person exclusion masks in image pixels | none (WHAM `verts` exist in native output; masks not produced) | masks would need rendering of `verts` or a detector; nothing done. |
| Dual-Stage Generator (UniMate / MotionBricks, e.g. `src/app/experimental_unimate.py`) | a BaseRig Action exported via the disclosed world-pose-preserving GLB adapter | BaseRig Actions with the same channel structure (Object + pose-bone quaternions, CONSTANT, frame 1..N) | format-compatible by construction, **not executed in W150**. The Generator's helper-bone pruning (`interaction`, `center_of_mass`) matches. |
| Rig export (`src/blender/export.py`, `keyframe_writer.py`, AnimationClip) | Blender Action on the BaseRig | yes | no FBX path redesigned or tested in W150. |
| World root motion (any consumer) | verified world trajectory | none (`run_global=False`; nominal camera translation only) | no world-root source exists anywhere in the repo's HMR path. |

The default `app.cli` / `app.gui` import nothing from `hmr_native` (tested).

## 14. Future VLM information boundary (Phase 9; source inspection only)

The WHAM source was read on vislab70 (`lib/models/wham.py`, `lib/models/layers/modules.py`, `lib/models/preproc/extractor.py`, `demo.py`, `configs`). Nothing was implemented, trained or probed.

**Inputs per frame:**
- ViTPose 2D keypoints (17×3 with score) and bbox.
- HMR2.0 ViT image feature: **1024-d** (`IMG_FEAT_DIM['vit']`), plus a flipped copy.
- Initial SMPL from HMR2.0 (first frame).
- Camera angular velocity: zero under `run_global=False`.

**Internal states:**
- Motion-encoder context: 512 + 17×3 = 563-d per frame. A recurrent regressor over 2D keypoints also predicts 3D keypoints (17×3, `kp3d_nn`).
- The Integrator fuses the image feature with the context (563-d out, residual).
- The MotionDecoder regresses pose (24×6D), shape, weak camera and **foot contact (4)**.
- The TrajectoryDecoder / Refiner produce root orientation and velocity.

**Released output** (`wham_output.pkl`): pose, trans, pose_world, trans_world, betas, verts, frame_ids. Contact, `kp3d_nn`, contexts and image features are not saved there. Features and keypoints are in `tracking_results.pth`.

**Implications for a future VLM:**
- The interfaces where a VLM-side signal could meet WHAM without retraining are:
  - the per-frame 1024-d image feature (input to the Integrator)
  - the 2D keypoint stream (input to the motion encoder)
  - post-hoc, the released SMPL rotations
- WHAM itself exposes no per-joint 3D uncertainty.
- The only native per-frame probabilities are the 2D detector scores and the dropped contact probabilities.
- No architecture is recommended here.

## 15. Positive and negative findings

**Positive:**
- The consolidation is exact (Group A 0.0 / 0.0 m), and its import boundaries are enforced by tests.
- The W149 numerical miss is fully explained. A nearest-rotation rest projection meets 1e-6 by eight orders of magnitude while moving rest frames 1.5e-5°.
- Genuine fresh WHAM inference → validated state → editable Blender Action through one documented opt-in path, within budget (106 s GPU, 6.4 GB).
- The transfer generalises numerically to 4 new clips and a fresh clip: source fidelity ≤5e-5°, reversibility ≤5e-6°, Blender ≤1.6e-6 m.
- Native rotations beat the joint-derived adapter on 77/84 Group B and 5/6 fresh (bone, track) comparisons.
- Edits on a copy are local and exactly reversible.

**Negative:**
- Elbow (2.6–3.9°) and knee (6.2–6.6°) off-hinge residuals on real reference skeletons. H3 fails as declared. The generic-skeleton gate did not anticipate real-body carrying angles.
- Full-scope trunk shape is visibly wrong by 10–28° median, introduced by the 5↔3 spine mapping with undriven `spine_02/04`. This is larger than WHAM's own trunk error (about 5°).
- WHAM reconstruction error dominates limb shape. It is especially large for right forearm / wrist twist (35–49° median) on the fresh clip.
- Rotation-only placement: steps, lunges and camera motion are not represented.
- Background-mode Blender has no undo operator. Editability was shown by key restoration, not by undo.
- Seven Group B (track, bone) pairs where B beats C (≤2.3°).
- The Generator / rig-export consumption of these Actions was not executed.

## 16. Tests, resources and reproduction

**Focused tests:** `tests/test_w150_hmr_native.py`, 40 tests, **40 passed** (`.venv_build`, Python 3.14). They cover:
- backend registry / unavailability / pins
- subject selection, native-output tamper
- WHAM inventory
- state round-trip / tamper / no-overwrite / payload hash, units / time / coordinates
- 8 validation violations
- unavailable-by-default fields, numerical-validity labelling, subset identity
- rotation round trips, polar projection, skeleton spec
- full and matched transfer fidelity + reversibility
- the world map, none-vs-polar attribution, profile scopes and unsupported list, foreign-skeleton refusal
- static and runtime import audits; default CLI not reaching `hmr_native`; CLI help
- declaration hash
- 8 run-artefact tests (skip without the private `result/w150`; all executed here)

**Legacy regression:** the full `pytest tests` with the same interpreter, run on the W150 working tree and on an exact HEAD baseline (W150's untracked files moved aside, then restored; `git status` identical before and after):

| | passed | failed | errors | skipped |
|---|---|---|---|---|
| HEAD baseline (W150 files parked) | 1720 | 156 | 138 | 70 |
| W150 working tree (before commit) | 1759 | 157 | 138 | 70 |
| After the W150 code commit `6c6f89e` | 1760 | 156 | 138 | 70 |

- **Pre-existing, unchanged** (identical failing IDs in both runs): the 156 failures and 138 errors. They are environment and older-contract problems:
  - this py3.14 venv lacks torch / PIL / joblib / matplotlib
  - encoding and static-contract checks in older framepose / W1xx tests
  - `test_batch_automation`, `test_cli`, the W142 / W143 camera tests
  - `test_experimental_video_action` (2 failures, also at HEAD)
- **The one difference:** `test_w149_hmr_native_state.py::test_no_production_source_changes`. It asserts `git status -- src` is empty, and the not-yet-committed `src/hmr_native` violated that. Re-run after the W150 commit: see the commit-time result below.
- No new regression in any other test.

**Commit-time check** (after code commit `6c6f89e`):
- `tests/test_w149_hmr_native_state.py` + `tests/test_w150_hmr_native.py`: 66 passed, including `test_no_production_source_changes`.
- Full `pytest tests`: 1760 passed, 156 failed, 138 errors, 70 skipped.
- The failing and erroring IDs are **identical** to the HEAD baseline: no new failure and none fixed. All 40 W150 tests are new passes.

**Resources:**

| Resource | Use |
|---|---|
| vislab70 GPU 1 | 106 s inference, 6.4 GB peak |
| vislab70 CPU | about 12 min (Group B, fresh evaluation, review material) |
| vislab70 scratch | 679 MB `/ssd/nd/animcv-w150` (FFV1 video 0.6 GB) |
| Local Blender | about 60 min (6 Actions + readbacks, control, replay, edit, 1,710 renders twice) |
| Local storage | 336 MB `result/w150` (ignored); 26 MB `user_eval/W150_hmr_native_foundation` (ignored) |

Times are approximate (wall-clock from log timestamps). All are within the declared budget (GPU 15 min / 10 GB, CPU 30 min, local Blender 90 min, scratch 2 GB, local 3 GB).

**Reproduction** (`PYTHONPATH="src;scripts"` locally; on vislab70 `PYTHONPATH=src:scripts` with the WHAM env Python):

```text
# vislab70, GPU 1 (fresh inference = H2)
CUDA_VISIBLE_DEVICES=1 python -m hmr_native reconstruct --video fresh/outdoors_fencing_01_f0000-0449.mkv --backend wham \
    --wham-root <wham-source> --wham-python <wham-env>/bin/python --smpl-model <basicModel_neutral...pkl> --device cuda --out fresh/run
# vislab70, CPU
CUDA_VISIBLE_DEVICES= python scripts/w150_remote.py groupb --out groupB
CUDA_VISIBLE_DEVICES= python scripts/w150_remote.py fresh  --run fresh/run --out fresh_eval
CUDA_VISIBLE_DEVICES= python scripts/w150_remote.py review --run groupB --out review          # private review material
# local (states copied to result/w150/states/*)
python -m hmr_native animate --state result/w150/states/fresh --out result/w150/actions/fresh_full --scope full --name fresh_full
python scripts/w150_local.py replay | control | analyze-actions | edit | render | compose | attribution
python -m pytest tests/test_w150_hmr_native.py -q > result/w150/pytest_w150.txt
python scripts/w150_evidence.py            # -> examples/experimental_body_frame/w150_result.json + H1-H4
```

## 17. Separate H1–H4 judgments (against the frozen declaration)

- **H1 Consolidation: SUPPORTED.**
  - Group A reproduces W149 C and C_full exactly in both scopes (values 0.0 ≤1e-12; world 0.0 m ≤1e-9), with frames, channels and ownership identical.
  - Static and runtime audits find no forbidden import.
  - The default CLI/GUI do not reach `hmr_native`.
  - Focused tests 40/40.
- **H2 End-to-end execution: SUPPORTED.**
  - One `reconstruct` performed genuine WHAM inference on the fresh video: 4 pinned weights loaded, complete load audit, hashed native output, validated state bound by SHA-256 to the reconstruct record.
  - One `animate` produced a real editable Action: 450/450 frames, readback vs FK 1.51e-6 m ≤1e-5, provenance and unavailable fields recorded.
  - No cached replay was used for H2.
- **H3 Generalization of transfer: NOT SUPPORTED as declared.**
  - Six of seven criteria hold on every Group B clip and the fresh clip: finite; C_w ≤5.0e-5° ≤0.1; C_g ≤4.4e-12° ≤0.1; keys→native ≤8.2e-6° ≤1e-2; readback ≤1.6e-6 m ≤1e-5; bone length ≤4.2e-7 m ≤1e-6.
  - The elbow off-hinge criterion fails: 3.91° vs ≤0.01°. Knee residual reported: 6.61°.
  - The failure is a constant source/target rest-skeleton mismatch, not a motion- or numerics-dependent error. It is reported, not tuned.
- **H4 Downstream compatibility: SUPPORTED.**
  - (a) Single ownership, complete frame mapping, CONSTANT integer keys, no location keys on all 6 Actions.
  - (b) The bounded edit changed only frame 100. Restoration reproduced the original digest and FK exactly. Disclosure: the undo operator is unavailable in background Blender, so restoration used recorded key values.
  - (c) All protected files byte-identical throughout.
  - (d) Inventory in §13 identifies required vs available fields for every listed consumer; none was modified.
