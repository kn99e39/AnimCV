# Worklog — HMR-native Human Motion State and Rotation-aware Animation Transfer (2026-12-14)

Batch 149 ran on branch `Dual_Stage_Generator`, starting from `d938154`.
- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md` and `scripts/batch_automation.py` were not edited. The external 12:07 KST change to `docs/next_batch.md` is left uncommitted.
- No model was trained. No model or dataset was acquired, and WHAM was not re-run: every WHAM output is the frozen W146A/W146B prediction.
- No GPU was used. Per the human's choice, every computation that needs the licensed SMPL model or 3DPW ran on the **vislab70 CPU** (`CUDA_VISIBLE_DEVICES` empty, ~3 min in total, 18 MB scratch). Blender Actions, readbacks and renders ran on local Blender 5.1 (~40 min, 173 MB under the ignored `result/w149/`). Both are inside the declared budget (1.5 h / 1 h / 500 MB / 2 GB).

[Frozen declaration](../examples/experimental_body_frame/w149_declaration.json) · [Aggregate evidence](../examples/experimental_body_frame/w149_hmr_native_result.json)

**Overall.**
- **Information preservation:** WHAM's native SMPL output (parent-relative rotations, root orientation, shape, kinematic tree) can be carried without re-deriving rotations from joint positions. The adapter reproduces the pinned W146A/B human state to 1e-15 (rotations) and 3e-7 m (joints).
- **Correct transfer:** a rotation-aware transfer onto the *exact* W126 BaseRig is correct for directions, hinges and twist. Bone directions match WHAM's segments to ≤0.066°. Elbow flexion stays on the rig hinge to ≤0.001°, and twist is preserved to ≤6e-6°. Blender's fresh-process readback reproduces the Python FK to 1.4e-6 m.
- **Referenced 3DPW (1,355 rows, 9 clips):** C reduces the pooled limb rotation error against the 3DPW native rotations by **2.9°** (95% clip-bootstrap CI 2.4–3.5) relative to the W146B joint-derived base B. There is **no direction regression** (C 0.21° better). The gain is almost entirely **twist about the bone axis**, largest on the left arm (upper arm 28.9° → 14.9°).
- **Numerical tolerance:** one declared criterion was missed. Python FK reproduction of the desired rotations is 2.1e-6 against the declared 1e-6. The BaseRig rest matrices are float32 with orthogonality errors up to 4.4e-7, which accumulate along the chain.

| Hypothesis | Declared verdict | Reading |
|---|---|---|
| H1 Information preservation | **SUPPORTED** | Pinned state reproduced exactly; native FK 4.8e-7 m; round trips ≤2e-15; every WHAM field preserved or omitted with a reason; confidence, visibility and world motion flagged UNAVAILABLE. |
| H2 Rotation-aware transfer correctness | **NOT SUPPORTED as declared** (5/6 criteria) | Criterion (a) missed: 2.06e-6 vs ≤1e-6 (float32 rest matrices). Blender readback, known poses, S1 directions, object identity and bone lengths all pass. |
| H3 Practical animation utility | **SUPPORTED** | Referenced: +2.9° [2.4, 3.5], no direction regression. S1: 0 extreme steps (B 0), articulation correlation with B 0.999, W144 shoulder steps 4–7 mm. |
| H4 Architectural boundary | **SUPPORTED** | C path imports no S0, W102/W105/W116/W121 adapter or torso decoder (static and runtime audit). `src/` is unchanged. A, B and W126V are byte-identical and their readbacks are identical. |

---

## 0. Revisions disclosed before the freeze

Two design revisions were made before the declaration froze. Both are recorded in the declaration (`pre_declaration_revisions_disclosed`). No parameter, gate or population was changed after the declaration froze.

| # | What | Why | What I had seen |
|---|---|---|---|
| P1 | The rest correspondence changed from swing-only (minimal rotation from the rig bone axis to the SMPL segment) to **two-vector, hinge-aligned**. | A synthetic pure-hinge control showed that the swing-only design maps SMPL elbow flexion 20–60° off the rig hinge and twists the forearm ~40° at SMPL rest. That is an anatomical error, not a preference. | **S1 prototype B-vs-C numbers had been seen** (constant ~43° upper-arm and ~20° forearm twist). The choice was justified by the synthetic control only. No S1 or 3DPW number was used to select it. |
| P2 | The knee source hinge is the SMPL joint-frame +x axis (native convention). | Native SMPL convention. Confirmed afterwards on 3DPW: the knee principal axis is +x with 99.6% of variance explained. | A constant **4.40° knee off-hinge residual** remains. SMPL's rest thigh is not perpendicular to its knee axis (valgus), while the rig's thigh is. Declared and reported, not tuned. |
| P3 | `matrix_to_quat_wxyz` propagates NaN. | A missing synthetic offset had silently become identity. | — |

## 1. Verified current interfaces

- **WHAM per-track output** (frozen W146A S1 pkl `e6119aac…`, execution record `cef59a3b…`): `frame_ids, pose (N,72 axis-angle), betas (N,10), trans (N,3), verts (N,6890,3), pose_world, trans_world`. `run_global=False`, so the camera-local condition applies (nominal zero camera angular velocity).
- **The pkl has no historical hash pin.** I authenticated it by reproducing the pinned W146A/B human state `0ab5338b…` from it: frames equal; local rotations 6.7e-16; W98 pelvis 7.8e-16; betas 0; joints17 2.8e-7 m; translation 0.
- **W126 BaseRig:** rest JSON `1dcdc826…`, FBX `c2947ba7…`, FK calibration `a2b8594d…`. The rig alignment derived via `retarget.framepose_fk` equals W146B's (W102) alignment.
- **W116 state/Blender contract:** `experimental_action_stage.py` modes `build_blend` and `readback`, unchanged. Keying is Object `rotation_quaternion = rest ⊗ q` plus pose-bone quaternions, CONSTANT interpolation, Blender frame = source − 78.

## 2. Native WHAM information availability

| Native information | Available | Status in the W149 state |
|---|---|---|
| 23 parent-relative SMPL rotations | yes | `local_rotation`, 1:1 from axis-angle, INFERRED_BY_MODEL |
| Root orientation (OpenCV axes of the nominal camera) | yes | `root_orientation_cv`, INFERRED_BY_MODEL |
| Shape (10 betas per frame) | yes | `shape_betas` plus the derived per-frame rest skeleton. The per-frame std is up to 0.31, so rest bone lengths vary by ≤2.5 mm. |
| Kinematic tree / joint names / body model | yes (model) | SMPL v1 neutral `98e65c74…` (licensed, not distributed) |
| Camera-relative translation | yes | `nominal_camera_translation_cv_m`, **NOMINAL**, not world motion, not keyed |
| Mesh vertices | yes | OMITTED (deterministic from pose, betas and the model) |
| `pose_world`, `trans_world` | yes | OMITTED (global branch not run; unverified) |
| Per-joint / per-frame confidence, visibility | **no** | UNAVAILABLE; not fabricated (W146A's `pelvis_valid` was a constant True) |
| Subject identity | upstream track id 0 | TRACK_CONTINUITY_UNVERIFIED |

## 3. State contract (`scripts/w149_state.py`, schema `animcv_w149_human_motion_state_v1`)

- **Experimental and isolated.** This is not the Production MotionGraph schema, and that schema is unchanged.
- **Storage:** an `.npz` of float64 arrays plus a `.json` with metadata. `arrays_sha256` is verified on load, so tampering is detected (tested).
- **Arrays:**
  - Identity: `source_frame`, `source_time_s`.
  - Rotations: `root_orientation_cv`, `local_rotation (T,23,3,3)`, `global_rotation_cv (T,24,3,3)`.
  - Shape and skeleton: `shape_betas`, `rest_joints_m`, `rest_offsets_m`, `joints24_camera_cv_m`.
  - Translation: `nominal_camera_translation_cv_m`.
- **Metadata:**
  - skeleton (names, parents, body-model hash, rest frame = identity in SMPL axes)
  - coordinates (OpenCV camera, AnimCV canonical, W94/W98 body axes)
  - per-field status (AVAILABLE / kind / verified)
  - numerical validity (finite, orthonormality 1.9e-15, det 1.8e-15; 240/240 frames numerically valid)
  - provenance (pkl, execution record, source video, checkpoint hashes)
- **What numerical validity means:** it is a numerical check, not a reliability claim. No calibrated confidence exists.

## 4. Information preservation / loss

- **Preserved exactly:** rotations, root, shape and frames. The round trip rotvec→matrix→rotvec is ≤1.1e-15, and global↔local is 1.8e-15.
- **Native FK:** the state's own FK (globals × per-frame rest offsets) reproduces the SMPL model joints to 4.8e-7 m.
- **Lost at the rig (by design, reported):**
  - Per-frame body shape: the rig keeps its proportions.
  - Translation: not keyed.
  - The matched scope uses only 8 of the 24 joints' information, because the right arm, upper spine, neck, wrists and ankles stay at rest as in A/B.
  - Toes and fingers: no source rotation or no target bone.

## 5. Rotation mapping and ownership (`scripts/w149_transfer.py`)

- **Native rotation in armature axes:** Q_k = A·S^T·(G₀^T G_k)·S·A^T. Here A is the frozen W102 rig alignment and S is the W94/W98 SMPL body axes. Q_k is pelvis-relative.
- **Desired armature rotation:** W_b = Q_k · D_b · R_b^rest.
  - D_b is the declared rest correspondence (two-vector).
  - It maps the rig rest bone axis onto the SMPL rest segment direction.
  - Its secondary axis is the flexion hinge for limb chains (rig: y_prox × y_dist; SMPL: knee +x, left elbow −y, right elbow +y). Other bones use forward or up.
  - D = I for spine_01 in the matched scope, which carries the whole native thorax G₀^T G₉, like B's spine_01 convention.
- **Blender channel:** basis_b = R_b^T R_parent^rest W_parent^T W_b, solved against the rig's own parent chain. **SMPL locals are never copied into Blender channels** (tested: the elbow channel differs from the native local).
- **Object (pelvis owner):** A·Rp·A^T with Rp = CV_TO_CANON·G₀·S. This is the same formula and owner as B: identical to |dot| = 1 − 2e-16 in the state, and 3.4e-6° in Blender.
- **Scopes:**
  - **C (matched):** `__object__`, spine_01, thigh/calf ×2, upperarm_l, lowerarm_l. This is exactly A/B's data-path set (32 F-curves).
  - **C_full (supplementary):** 19 bones (80 F-curves). spine_02/04 inherit. neck_02 carries the SMPL head. Fingers and toes stay at rest. Hands and feet carry only the wrist and ankle.

## 6. Synthetic evidence (known poses, generic hand-authored skeleton, no licensed model)

| Control | Result |
|---|---|
| Elbow flexion 30/90/130° (left, right) | Rotation axis vs rig hinge ≤0.0010° / ≤0.0010° |
| Knee flexion 30/90/120° | 4.3987° constant (declared skeleton mismatch), range <1e-5° |
| Forearm twist 60°, thigh twist 40°, upper-arm twist −35° | direction change 0; twist error ≤6e-6° |
| Pelvis yaw 90° | Object rotates 90.000000°; all bones unchanged (≤1e-9) |
| Torso bend 45° + twist 30° (spine1) | spine_01 carries exactly the composed rotation (1e-5); legs unchanged; arm follows its native global |
| Random whole body (20 frames, matched + full) | bone axis = Q_k·r_s to ≤5e-3°; FK = W to ≤5e-5 (chain depth; see H2) |
| Reversibility | Q_k recovered from channels ≤2e-3° (synthetic); from Blender-stored S1 keys 1.1e-4° (C), 7.4e-4° (C_full) |

## 7. Referenced evidence (3DPW TEST, W146B population, aggregate only)

- **Population:** all 1,355 W146B rows with `reference_valid` and an associated WHAM track (of 1,374). All 9 clips. 0 unsupported. No exclusions.
- **Frame:** armature-space, pelvis-relative bone rotations, with the object excluded. The four conditions:
  - **B_w:** W146B joint-derived adapter on WHAM joints.
  - **C_w:** W149 transfer of WHAM native rotations.
  - **B_g:** the B adapter on exact 3DPW joints.
  - **C_g:** W149 transfer of the 3DPW native rotations. C_g is the rig-space reference.
- **How to read the metrics:**
  - **Direction error is transport-independent:** C_g's bone axes equal the reference segment directions.
  - **Twist is relative to the declared correspondence**, so it is partly convention-dependent. That is why B_g (exact input) is reported.

| Pooled limbs (median °) | full | direction | twist |
|---|---|---|---|
| B_w | 14.53 | 8.31 | 9.63 |
| **C_w** | **11.41** | **7.90** | **5.49** |
| B_g (exact input) | 9.54 | 0.87 | 9.30 |

- **Declared H3 gate:** B_w − C_w full = **+2.90° [2.36, 3.52]**. Direction C_w − B_w = −0.21° [−0.43, −0.00]. Every clip improves (+1.1 to +5.1°).
- **Per bone, B_w → C_w full:**
  - spine_01: 11.8 → 9.1 (CI crosses 0)
  - thigh_l: 10.3 → 8.8 (CI crosses 0)
  - calf_l: 13.2 → 11.1
  - thigh_r: 11.2 → 9.3
  - calf_r: 13.0 → 9.9
  - **upperarm_l: 28.9 → 14.9**
  - **lowerarm_l: 32.2 → 23.3**
- **Source fidelity vs reference accuracy:**
  - **Source fidelity** is about following what the model itself produced. On S1, C follows WHAM's own segments to ≤0.066° and its native rotations to 1e-4°.
  - **Reference accuracy** is bounded by WHAM's own rotation error: C_w vs C_g is 7.9° direction and 5.5° twist.
  - B's pathway loses twist even at exact input: B_g still shows 9.3° twist against 0.87° direction.
- **Post-hoc sensitivity** (disclosed, not a gate): this checks whether B's twist error is a constant convention offset rather than information loss.
  - Method: remove B's per-bone median twist offset, measured on the exact reference input.
  - The pooled B_w twist becomes 7.7° vs C_w 5.5°. It does not close the gap.
  - B's exact-input twist spread is large (upper arm std 20°, forearm 36°), and on S1 B's upper-arm twist difference changes sign when the arm goes overhead (~Action 190; `twist_B_vs_C.png`).
- **Convention check on 3DPW reference locals** (principal axis of large rotations; this confirms the declared source hinges):
  - knees +x (99.6%, 99.8% of variance)
  - left elbow −y (80%)
  - right elbow +y (85%)

## 8. Blender A/B/C (S1 Action 1–240 = source 79–318, 30 fps)

- **New files:** `result/w149/s1/action_c.blend` and `action_c_full.blend`, built with `build_blend` (refuses to overwrite). Each has exactly one Action:
  - `AnimCV_EXP W149 C 72d2469ad5e6`
  - `AnimCV_EXP W149 C_full 0c29ecb0cb87`
- **Action properties:** owned by armature `root` (slot `OBroot`); CONSTANT keys on integer frames 1–240; 0 non-integer keys; object location not keyed; build value digest = fresh readback digest.
- **Fresh-process readback vs Python armature FK:** 1.36e-6 m (C) and 1.42e-6 m (C_full). Against the independent W116 Rig FK: 1.40e-6 / 1.63e-6 m. Stored quaternions vs state: 3e-8. Bone lengths constant to 3e-7 m.
- **A and B were never opened for writing.** Fresh read-only readbacks are byte-identical in world positions and value digests to the W146B readbacks. All 8 declared protected hashes, plus every W126 baseline/accepted file, are unchanged before and after every Blender call.

| S1 matched scope | B vs C direction (median / p95 °) | B vs C twist |median| | articulation corr. |
|---|---|---|---|
| spine_01 | 1.38 / 9.8 | 2.1 | 0.924 |
| thigh_l / thigh_r | 0.26 / 0.17 | 5.3 / 6.2 | 1.000 / 1.000 |
| calf_l / calf_r | 0.26 / 0.17 | 1.8 / 4.3 | 0.998 / 0.999 |
| upperarm_l | 2.23 / 2.5 | **41.9** (sign changes ~Action 190) | 1.000 |
| lowerarm_l | 2.33 / 2.6 | 3.5 (p95 38) | 0.999 |

- **Interpretation:** C keeps B's motion (direction differences of a few degrees) and changes mainly the bone-axis twist. The twist is where B's IK-pole reconstruction has no information.
- **Extreme steps:** neither B nor C has a local step >30°/frame; A has 54.
- **W144 events:**

| Event | A | B | C |
|---|---|---|---|
| left-shoulder step 170→171 | 190 mm | 2.3 mm | 4.0 mm |
| left-shoulder step 176→177 | 244 mm | 1.9 mm | 6.7 mm |

- **A vs C:** differs strongly (direction medians 5–26°; articulation correlations −0.07 to 0.75), as already established for A vs B in W146B.
- **Review artifacts:** `user_eval/W149_hmr_native/` (ignored) holds the 30 fps source/A/B/C/C_full video (front and side), 11 sheets for the W144 events and windows, the twist plot and both `.blend` files for F-curve editing. The views are diagnostic orthographic, not source-camera reprojections.

## 9. Supported / unsupported articulation

- **Supported in C (matched):** pelvis owner, whole-thorax spine_01, hips and knees (direction, flexion and twist), left shoulder and elbow (direction, flexion and twist).
- **Supported in C_full only (supplementary):** 3-joint spine to spine_01/03/05, neck and head to neck_01/02, clavicles, right arm, wrists to hands, ankles to feet. Bone directions vs WHAM ≤0.066°.
- **Unsupported (declared):**
  - toes (no BaseRig bone)
  - fingers (no SMPL source)
  - spine_02/04 (inherit; 3 source joints vs 5 bones)
  - separate head bone (none in the rig)
  - root translation
  - per-frame body shape
- **Residual:** knee hinge 4.40° (skeleton mismatch).

## 10. Positive and negative findings

- **Positive:**
  - Native rotations can be carried and transferred without any joint-position re-estimation.
  - Twist is the information B could not reconstruct. C recovers it, most strongly on the arm (referenced upper-arm error halved).
  - The pelvis owner, channel scope, frame mapping and Blender contract are unchanged.
- **Negative / limits:**
  - The declared FK reproduction tolerance was missed (float32 rest).
  - C's referenced accuracy is bounded by WHAM: forearm twist p90 is 41.7°, and limb directions are ~8° off the reference.
  - The twist reference is tied to the declared correspondence.
  - On S1 there is no anatomical reference, so the B vs C S1 differences are not accuracy claims.
  - C's W144 shoulder steps (4–7 mm) are slightly larger than B's (2 mm), though far below A's.

## 11. Dependency boundaries (H4)

- **C path imports:** `w149_state.py` (numpy; torch/smplx only inside the server-side adapter) and `w149_transfer.py` (numpy, `retarget.framepose_fk`, `retarget.framepose_target_rest`).
- **Static and runtime audits:** no `w102/w105/w116/w121/run_*/w146*` module, no `motion.torso_frame`, no S0 cache (`observations_predictions`/`m1s0`).
- **Unchanged:** `src/`, Generator, VLM, Camera Geometry, Production MotionGraph and the rig definitions.
- **Test-harness exception:** `w149_s1.py` uses the W116 state-file writer and Rig FK for building and checking. Those are not in the transfer path.

## 12. Remaining downstream requirements (documented only; nothing implemented)

- **Motion-aware VLM information contract (future; not implemented):** a consumer would receive the state's native rotations plus explicit per-field status. Specifically:
  - root orientation, with the camera condition labelled
  - nominal translation, flagged non-world
  - shape and skeleton identity
  - track identity, flagged unverified
  - no calibrated confidence

  It must not treat numerical validity as reliability, and it must not read camera-relative translation as world motion.
- **Before any Production use:**
  - a world-root source
  - reliability calibration
  - a decision on the BaseRig rest precision (float32) or on the FK tolerance
  - a reference for S1-style videos

## 13. Tests, artifacts, reproducibility

- **Tests:** `tests/test_w149_hmr_native_state.py`, **26 passed**. It covers:
  - serialization and tamper detection
  - unavailable-field flags
  - inventory
  - hierarchy
  - rotation convention and NaN propagation
  - global/local round trip
  - coordinates
  - rest mapping
  - no copy of locals
  - FK/transport (random)
  - pelvis yaw
  - parent composition
  - twist ×3
  - elbow hinge ×3
  - knee residual
  - reversibility
  - reference isolation (AST)
  - static and runtime import audit
  - no `src/` change
  - S1 frame/Action mapping and authentication
  - fresh Blender readback, with historical preservation (the last two run only when the private `result/w149` exists)
- **Code:** `scripts/w149_state.py`, `w149_transfer.py`, `w149_native.py` (vislab70: `s1`, `ref`), `w149_s1.py` (local: `prepare`, `blender`, `analyze`, `render`, `compose`), `w149_evidence.py`.
- **Reproduce:**
  1. `w149_native.py s1|ref --out …` with wham-env Python on vislab70, CPU only.
  2. Copy `s1/` to `result/w149/s1` and `ref/` to `result/w149/ref`.
  3. Run `w149_s1.py prepare → blender → analyze → render`, then `compose` (needs `.venv_build_full` for matplotlib).
  4. Run `w149_evidence.py`.
- **Private, not committed:** the S1 state (SMPL-derived), per-row 3DPW arrays, `.blend` files, renders and the vislab70 scratch `/ssd/nd/animcv-w149`.
- **Committed:** code, tests, declaration, aggregate result JSON and this worklog.

## 14. Separate H1–H4 judgments

- **H1 — SUPPORTED.** All five declared criteria are met. The state preserves every native WHAM per-track field or omits it with a stated reason. Unavailable reliability and world information is flagged, not filled.
- **H2 — NOT SUPPORTED as declared.**
  - Criterion (a), Python FK reproduction of the desired rotations ≤1e-6, measured 2.06e-6 (C) and 1.24e-5 (C_full).
  - The cause is diagnosed: float32 BaseRig rest matrices, accumulating with chain depth. I did not orthonormalize them after the freeze.
  - Criteria (b)–(f) pass: Blender vs Python 1.4e-6 m; known-pose twist and elbow hinge ≤0.001°; S1 directions ≤0.066°; object identical to B; bone lengths 3e-7 m.
- **H3 — SUPPORTED.** The referenced pooled limb improvement is +2.90° [2.36, 3.52] with no direction regression. All S1 conditions are met. The improvement is in twist, and the twist reference uses the declared correspondence. A post-hoc removal of B's constant offset leaves C still better (7.7° vs 5.5°).
- **H4 — SUPPORTED.** The C path has no S0, historical-adapter or torso-decoder dependency. There are no downstream modifications. A, B and W126V are preserved byte-identically.
