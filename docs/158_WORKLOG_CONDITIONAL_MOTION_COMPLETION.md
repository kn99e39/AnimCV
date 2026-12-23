# Worklog — Conditional Motion Completion (2026-12-23)

Batch 158 ran on branch `Dual_Stage_Generator`.

**Constraints kept:**
- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Not touched:
  - production code (`src/`), the `hmr_native` and legacy paths, W151 retargeting;
  - HMR 2.0b and WHAM (no retraining, no parameter change, no new inference);
  - W149–W157 code, caches, heads, checkpoints and results.
- Read only: the W97 HMR 2.0b predictions, the W152 WHAM arrays, the W157 tracks / units / episodes, 3DPW, MPI-INF-3DHP and the AMASS raw corpus already on vislab70.
- No threshold was set after results and no selection used TEST. GT masks were never an inference input.
- 3DPW TRAIN/VAL were used for training under the confirmed non-commercial licence; TEST was evaluation only. Trained weights, predictions and features stay private on vislab70 and are not committed.

**Compute:**
- The human chose vislab70 RTX 3080 Ti (PCI index 1). The RTX 3090 (index 0) and LabServer63 were not used.
- GPU 4,188 s against the 7,200 s cap (15 jobs, logged in `gpu_jobs.jsonl`, including the aborted first pre-training launch).

**Downloads:** none of models, datasets or packages.

Documents:
- [Frozen declaration](../examples/experimental_body_frame/w158_declaration.json). The freeze log (`result/w158/declaration_freeze.txt`, local) holds three hashes:
  - `e10633f6…` initial, 07:13:54Z;
  - `d85f0c06…` amendment 1, 07:30:43Z;
  - `fb6a91b8…` amendment 1 with a UTC typo fixed, 07:31:49Z. The content of the amendment did not change.
- [Aggregate evidence](../examples/experimental_body_frame/w158_result.json): aggregates only, no per-row prediction.
- Scripts:
  - `w158_core.py` (contract, metrics, model);
  - `w158_data.py` (Stage-0 contract, AMASS FK);
  - `w158_train.py` (pre-train, fine-tune, predict, synthetic evaluation);
  - `w158_features.py` (frozen Qwen3-VL features);
  - `w158_eval.py` (baselines, evaluation, bootstrap);
  - `w158_review.py` (qualitative sheets);
  - `w158_evidence.py` (verdicts → result JSON);
  - `w158_posthoc_bias.py`, `w158_posthoc_biasfix.py` (post-hoc diagnostics, never used for verdicts).
- Tests: `tests/test_w158_motion_completion.py`.
- Review: `user_eval/W158_motion_completion/` (private, gitignored).

## Summary

**Question.** Does a learned human-motion prior, given the motion of a real single-frame HMR output, correct its 3D motion? And how much do frozen vision features (C) or a frozen VLM latent (D) add on top of the motion-only model (B)?

**Design:**
- One small Transformer over 16-row windows of root-relative 17-joint motion, at real timestamps.
- Pre-trained on synthetic corruptions of clean motion (AMASS + 3DPW TRAIN GT): this model is `B_syn`.
- Fine-tuned on real HMR 2.0b errors (3DPW VAL_FIT) mixed with synthetic windows: this is `B`.
- C and D add one frozen feature per row through the same projection, with the same data, schedule and selection.
- Baselines: `A0` (HMR 2.0b as is) and `A1` (declared Gaussian smoothing over real time).

**Result on the primary population (P_H/TEST: HMR 2.0b, 3DPW TEST, 24 sequences, 7,076 rows):**

| Question | Comparison | Result | Verdict |
|---|---|---|---|
| Q1 completion | B − A0 | MPJPE −5.69 mm [−8.07, −3.58], limb −2.14° [−2.59, −1.68], preservation holds | **success** |
| Q2 beyond smoothing | B − A1 | MPJPE −5.59 mm [−7.94, −3.58], fast rows −5.60 mm [−10.67, −0.36] | **success** |
| Q3 actual error correction | B on 1,430 erroneous units / 486 episodes | units fixed 44 %, mean −6.8°; episodes corrected 57 % | **success** |
| Q4 synthetic → real | B_syn − A0 | MPJPE +4.68 mm [+2.34, +7.72] | **not supported** |
| Q5 vision | C − B | +0.29 mm [−0.75, +1.19] | **not supported** |
| Q6 VLM latent | D − B | +0.02 mm [−0.72, +0.76] | **not supported** |
| Q7 VLM vs vision | D − C | −0.27 mm [−1.03, +0.59] | unresolved |
| Q8 temporal context | B − B:centre_only | −1.20 mm [−1.56, −0.88] | context used |

CI = 95 % sequence-cluster bootstrap (2,000 resamples).

**Reading:**
- The gain needs real-error fine-tuning. The geometry-only prior (B_syn) makes real HMR rows worse, although it recovers synthetic corruption well.
- What B corrects is largely HMR 2.0b's systematic over-bending of elbows and knees. B goes well beyond a constant angle offset, though: a constant hinge correction fitted on VAL_FIT changes TEST MPJPE by only −0.07 mm.
- B's correction depends on the detector-confidence input. With confidence marked unknown, B falls back to A0 (68.65 mm).
- Neither frozen feature family added anything on TEST. Both had helped on the 3-sequence selection split (C −2.75 mm, D −2.33 mm), and that gain did not transfer.
- The secondary populations do not replicate the gain:
  - WHAM (P_W): B is harmful, +9.26 mm.
  - 3DHP (P_X): B is inert, +0.26 mm.
- Costs: bone lengths flicker more over time (temporal std 2.5 → 9.5 mm), and end-effector motion amplitude is reduced (path ratio 0.917 → 0.839).

## 1. Data and real-error populations (Stage 0)

**Representation contract** (declared and kept):
- 17-joint FrameBank skeleton from the SMPL-family regressor for every source: 3DPW `jointPositions`, AMASS SMPL+H by own forward kinematics, HMR 2.0b `joints24`.
- OpenCV camera frame, metres, root-relative (pelvis = 0). The global root trajectory and the camera are out of scope.
- **This is a joint-position state. It is not the HMR-native rotation state.** No rotation reconstruction or rig export was done.
- Rows sit at real timestamps without resampling. Velocity and acceleration use real gaps; pairs with a gap > 1.5× the nominal period are excluded.
- HMR 2.0b rows are rotated onto the full-camera ray (W157 `est_hmr`).
- Detector confidence comes from the OpenPose output shipped with 3DPW. It is "known" for 12 limb joints; unknown for AMASS and 3DHP.

**Geometry prior data:**
- AMASS full raw SMPL+H corpus, using the subset split of `scripts/prepare_amass.py`:
  - TRAIN: 11 subsets, 10,497 sequences, 3,954,891 frames (36.6 h);
  - VALIDATION: HumanEva + SFU, 72 sequences, 42,694 frames (smoke gate and synthetic evaluation);
  - HOLDOUT: SSM + Transitions, 140 sequences, unused.
- Joint-definition check against the existing prepared corpus (999 clips): rigid MPJPE median 3.0 mm, max 7.0 mm.
- 3DPW TRAIN GT: 34 tracks in 24 sequences. Pre-training batches mix AMASS 0.6 / 3DPW TRAIN 0.4.
- **BEDLAM was not used.** Only SMPL-X GT parameters are on disk, with no rendered images. Its motions are retargeted AMASS, and its SMPL-X regressor differs from the 17-joint contract.

**Real HMR populations** (HMR 2.0b W97 frozen predictions; single-frame model, no 3DPW or AMASS in its training):

| Population | Use | Sequences / tracks | Rows | Row rate | A0 MPJPE | Erroneous units / episodes |
|---|---|---|---|---|---|---|
| P_H/VAL_FIT | fine-tuning | 9 / 11 | 2,721 | 10 fps | 61.3 mm | 541 / 118 |
| P_H/VAL_SELECT | checkpoint and σ selection only | 3 / 5 | 686 | 10 fps | 60.5 mm | 183 / 43 |
| P_H/TEST | primary evaluation | 24 / 37 | 7,076 | 6 fps | 68.9 mm | 1,430 / 486 |
| P_X/TEST (3DHP TS1–6) | descriptive | 6 / 6 | 2,728 | 2.5 / 50 fps | 103.9 mm | 541 units / 174 |
| P_W/TEST (WHAM) | descriptive | 9 / 21 | 4,876 | 30 fps | 52.4 mm | 159 units / 36 |

- VAL_SELECT is the sorted VAL sequence positions 1, 5 and 9: `courtyard_dancing_00`, `courtyard_rangeOfMotions_01`, `outdoors_golf_00`.
- The P_H/TEST erroneous units split by W157 temporal-observability class as A 581, B 150, C_ext 218, C 460, D 21.
- A0 limb error reproduces the W157 units to within 8.7e-6°.
- The HMR 2.0b checkpoint is not on vislab70, so no new HMR rows could be produced. Row rates are therefore those of W97: VAL every 3rd frame, TEST every 5th.
- **Overlap:** 3DPW splits are the official sequence splits. Subjects recur across splits; no subject-disjoint split exists. TEST rows never entered training, selection, thresholds or corruption statistics.
- HMR 2.0b was trained on 3DHP S1–S8, so P_X is partly in-distribution for the estimator. WHAM was trained on 3DPW TRAIN, so P_W is a different error distribution. Neither enters training.

## 2. Model, corruption and schedule

**Completer (B):**
- Input per row: pose and scale, detector confidence × known flag, the known flag, and sinusoidal features of the real time offset (0.25–8 Hz).
- 4-layer pre-norm Transformer encoder (d = 256, 4 heads, FF 512, dropout 0.1) over 16 rows with a padding mask. The window holds the centre at index 7 and at most ±2 s of context.
- Zero-initialised residual head, so the untrained model is exactly the identity.
- **Parameter count correction:** the declaration states 2.56 M. The implemented core has **2,213,427** parameters. The architecture text is otherwise as declared.

**C and D:**
- Same core plus one shared-design `FeatureProj`: LayerNorm(4096) → Linear(4096 → 256) → 1-query attention pool → Linear, with a learned null vector for rows without a feature. 1,386,496 parameters, 3,599,923 in total.
- C: frozen Qwen3-VL vision-encoder tokens (A, 64 × 4096 per row).
- D: frozen Qwen3-VL-8B (NF4) layer-24 hidden states (B24, 24 × 4096 per row).
- Input crop: square with side max(w, h) of the HMR box, resized to 256 px.
- 10,483 rows from 53 tracks; 834 s on the GPU, peak 7.4 GiB. NF4 batch-repeat noise: B24 1.8 %, A 4.3 %.
- **Initialisation note:** `FeatureProj` is not zero-initialised. C and D therefore do not start functionally equal to B: step-0 VAL_SELECT MPJPE is 77.7 / 77.9 mm vs 60.0 mm for B. Both recovered by step 500 (50.3 / 50.1 mm).

**Corruption** of clean GT windows (declared):
- AMASS windows get a random camera view first; 3DPW windows keep their real camera and real confidence.
- 15 % clean windows (jitter only).
- Other windows:
  - global scale and per-bone length noise, low-frequency tilt and wobble, per-joint jitter;
  - 0–2 limb events: depth flip, whole-limb rotation, lower-bone rotation, left-right swap;
  - the event limb is chosen with weight increasing with low detector confidence.
- 10 % context dropout.

**Schedule** (declared, unchanged):

| Stage | Steps | Batch | Learning rate | Data | Checkpoint |
|---|---|---|---|---|---|
| Pre-train → B_syn | 20,000 | 256 | 3e-4 cosine | synthetic | final step, no selection |
| Fine-tune B / C / D | 3,000 | 128 = 64 real + 64 synthetic | 1e-4 constant | real P_H/VAL_FIT windows (stride 1 / 2) + synthetic | min VAL_SELECT MPJPE over 0, 500, …, 3,000 |

- Loss: mean joint distance + 0.5 × consecutive-row displacement difference.
- B, C and D use the same seeds and the same window order. C and D drop the feature on 20 % of real windows.

**Selection** (VAL_SELECT MPJPE, ties → earlier):
- B: step 1,500 (52.07 mm).
- C: step 1,500 (49.33 mm).
- D: step 1,500 (49.74 mm).
- A1: σ = 0.1 s (59.68 mm); A1c, the confidence-weighted variant, σ = 0.067 s (59.73 mm). A1* = A1.

## 3. Smoke gate, amendment 1 and the incident

**Declared gate:** at pre-train step 2,000, on 4,096 fixed AMASS VALIDATION synthetic windows.

| Check | Threshold | Step 2,000 | Step 20,000 |
|---|---|---|---|
| Corrupted MPJPE reduction vs identity | ≥ 0.25 | 0.169 ✗ | 0.339 ✓ |
| Event-joint error reduction | ≥ 0.30 | 0.089 ✗ | 0.452 ✓ |
| Clean-window MPJPE increase | ≤ 2.0 mm | 1.43 ✓ | −0.51 ✓ |
| Centre-only / full-context event error | ≥ 1.10 | 1.067 ✗ | 1.58 ✓ |
| Clean bone-length error increase | ≤ 1.0 mm | 0.34 ✓ | −0.17 ✓ |

- A CPU diagnosis at step 2,000 found no implementation fault. The model had so far learned mostly global tilt and scale: MPJPE 39.7 → 32.8 mm, but PA-MPJPE only 21.7 → 21.0 mm.
- **Amendment 1:** the human chose "선언된 20k까지 재판정" ("re-judge at the declared 20k").
  - The same gate (thresholds, windows, seed) was re-evaluated at the end of the already-declared 20,000-step schedule.
  - Training resumed from the step-2,000 state with optimizer and RNG restored.
  - It was decided after seeing only the step-2,000 synthetic AMASS result: no real HMR row, no TEST row, no output on any 3DPW population.
  - **This is a post-hoc change of the gate checkpoint and is reported as such.** At step 20,000 the gate passed.
- **Incident:** the first pre-training launch exhausted the server's 30 GB CPU RAM. `gt_store` re-read an npz member for every clip.
  - I killed my own process after SSH timeouts. No other user's long-running process was affected; the GPU was idle at 4 MiB.
  - Fix: read each member once (peak 2.4 GB).
  - The aborted job's 652 s are counted against the GPU cap.

## 4. Learning and recovery on synthetic corruption

All numbers are centre-row MPJPE in mm on 4,096 fixed windows.

| Model | AMASS VAL all | AMASS VAL event joints | AMASS VAL clean | 3DPW TEST GT all | 3DPW TEST GT event joints | 3DPW TEST GT clean |
|---|---|---|---|---|---|---|
| identity | 39.8 | 201.1 | 4.3 | 41.0 | 227.4 | 4.3 |
| B_syn | 26.1 | 112.4 | 3.8 | 42.8 | 117.1 | **31.0** |
| B_syn centre-only | 31.9 | 174.3 | 4.6 | 42.3 | 161.5 | 27.3 |
| B | 27.4 | 116.1 | 4.2 | — | — | 36.7 |

- **The prior learns and uses time** on its own training domain (AMASS validation). Corrupted error drops by a third, event joints by 44 %, and clean windows are untouched. Removing context costs 62 mm on event joints.
- **Negative: clean 3DPW TEST GT windows are distorted** (4.3 → 31.0 mm), while 3DPW TRAIN GT clean windows stay at 3.3 mm. A post-hoc check found that marking confidence unknown brings clean TEST GT back to 6.2 mm.
- The known-confidence channel therefore behaves partly as a "3DPW TRAIN" domain flag, learned from only 34 tracks. Synthetic recovery is never counted as real improvement (declared).

## 5. Real correction (P_H/TEST, natural distribution)

**Whole-population metrics:**

| Metric | A0 | A1 | B | C | D |
|---|---|---|---|---|---|
| MPJPE (mm) | 68.85 | 68.76 | **63.16** | 63.45 | 63.18 |
| PA-MPJPE (mm) | 51.5 | 51.4 | 44.3 | — | — |
| limb error (°) | 13.2 | 13.2 | 11.0 | — | — |
| elbow / knee angle error (°) | 15.2 | 15.3 | 10.2 | — | — |
| arms / legs / torso-head (mm) | 96.7 / 104.0 / 46.0 | — | 92.0 / 93.7 / 41.4 | — | — |
| velocity error (mm/s) | 169 | — | 151 | — | — |
| acceleration error (mm/s²) | 1,347 | — | 1,159 | — | — |
| discontinuity unit rate | 0.0032 | 0.0011 | 0.0019 | — | — |
| end-effector path ratio (1 = kept) | 0.917 | 0.711 | 0.839 | — | — |
| bone error (mm) | 14.0 | 14.8 | 15.4 | — | — |
| bone-length temporal std (mm) | 2.47 | — | **9.49** | — | — |
| fast rows MPJPE (mm, GT speed ≥ p90) | 68.8 | 69.9 | 64.4 | — | — |

- A1 does almost nothing to MPJPE (−0.10 mm [−0.29, +0.14]) and loses motion amplitude (path ratio 0.711).
- B improves position, pose shape, articulation and velocity / acceleration error together.
- B also reduces amplitude relative to A0 (0.917 → 0.839) and makes bone lengths unstable over time. The amplitude loss comes with temporal context: B:centre_only keeps a path ratio of 0.972. Declared reading: lower jitter alone never counts as better motion.

**Error correction** (W157 units = row × limb; erroneous = A0 ≥ 30°):
- Erroneous units (1,430):
  - fixed below 30°: 44.1 %; to normal below 15°: 9.8 %;
  - mean Δ −6.80° (41.1 → 34.3°); improved ≥ 5°: 51.1 %; worsened ≥ 5°: 4.9 %.
- Episodes (486): corrected 57.2 % (A1: 13.4 %); improved 63.8 %; worsened 3.3 %.

**By W157 class:**

| Class | Episodes | Corrected | Mean Δ | Unit Δ, B | Unit Δ, B:centre_only |
|---|---|---|---|---|---|
| A (visible in centre) | 219 | 69 % | −10.0° | −8.20° | −7.37° |
| B (hidden in centre, visible in context) | 66 | 58 % | −9.5° | −8.27° | −6.13° |
| C_ext (evidence only within ±2 s) | 78 | 49 % | −8.8° | −7.81° | −5.13° |
| C (no evidence) | 113 | 41 % | −6.6° | −4.09° | −2.88° |
| D (reference doubtful) | 10 | 40 % | −7.5° | −6.41° | — |

Context helps more for B and C_ext than for A, in the direction W157's observability classes predict. Corrections still happen in class C, where W157 found no context evidence. That part must come from the prior or the systematic-bias correction (§7), not from observed context.

**Preservation** (on A0-normal units; contract declared before results, holds):
- New major error ≥ 30°: 0.03 % (limit 1 %).
- Worsened ≥ 10°: 1.03 % (limit 3 %).
- Worsened ≥ 5°: 7.6 %.
- Rows worsened ≥ 5 mm: 23.5 %, vs improved ≥ 5 mm: 48.4 %. Mean worsening of the worsened rows 15.6 mm; Δ p95 +21.1 mm.

**Temporal context (Q8),** B minus each degraded input:

| Control | MPJPE | Erroneous rows | Fast rows |
|---|---|---|---|
| centre only | −1.20 mm [−1.56, −0.88] | −1.72 mm | −1.63 mm |
| duplicate centre | −1.85 mm | — | — |
| shuffled context | −1.15 mm | — | — |

Most of B's gain over A0 (−5.7 mm) is available from the centre row alone (B:centre_only 64.36 mm). Context adds about a fifth.

## 6. Synthetic vs real, and pre-training

- **B_syn on real HMR is harmful** (Q4 not supported): MPJPE +4.68 mm [+2.34, +7.72], limb +0.34°.
  - Rows improved ≥ 5 mm: 6.4 %; worsened: 25.2 %.
  - On erroneous units it barely moves anything: 8 % fixed, mean −0.33°. The declared actual-correction sub-reading for B_syn is "partial".
  - With confidence unknown, B_syn is neutral (68.80 mm). Its harm comes from the same 3DPW-TRAIN regime as the clean-window distortion in §4.
- **Pre-training helps the fine-tuned model:** B_scratch, the same fine-tune from the identity initialisation, scores 64.94 mm.
  - B − B_scratch −1.78 mm [−2.67, −0.96].
  - B_scratch − A0 −3.91 mm [−6.23, −1.93].
  - Most of B's real gain is reachable with real-error fine-tuning alone. Geometry pre-training accounts for about 30 % of B's gain over A0.
- B_scratch was added after results as a diagnostic and was not used for any verdict.

## 7. Post-hoc diagnostics (added after results; never used for verdicts)

**Detector confidence:**
- B with every confidence marked unknown scores 68.65 mm on P_H/TEST, ≈ A0. B − B:conf_unknown = −5.49 mm [−7.87, −3.40].
- B's real correction needs the shipped OpenPose confidence as an input. This is a legitimate inference input (detector output, not GT).
- The experiment cannot separate "B uses where the detector is uncertain" from "the known flag switches B into the regime learned on 3DPW".

**Systematic bias.** Mean signed elbow / knee interior-angle error (L elbow, R elbow, L knee, R knee; + = straighter than GT):

| Population | Method | Signed bias (°) | Median bone-length ratio |
|---|---|---|---|
| P_H/VAL_FIT | A0 | −7.0, −9.1, −7.1, −6.6 | 1.01 |
| P_H/TEST | A0 | −12.6, −8.4, −12.4, −13.4 | 0.99 |
| P_H/TEST | B | −5.7, −2.4, −2.5, −4.7 | 0.96 |
| P_H/TEST | D | −5.3, −2.1, −2.4, −4.6 | 0.95 |
| P_W/TEST | A0 | −6.1, −0.9, −4.9, −3.7 | 0.99 |
| P_W/TEST | B | −1.0, **+4.8**, +0.7, −1.0 | — |

- HMR 2.0b over-bends elbows and knees; B removes much of that bias.
- On WHAM, which is less biased, B over-straightens (R elbow +4.8°). B also shrinks bones (ratio 0.96).

**Constant hinge-bias correction:** rotate each lower bone by the VAL_FIT mean bias, then evaluate.

| Population | Constant-bias Δ MPJPE | Angle error | Erroneous fixed |
|---|---|---|---|
| VAL_SELECT | −0.12 mm [−2.59, +1.08] | 16.7 → 12.5° | 16 % |
| TEST | −0.07 mm [−0.47, +0.39] | 15.2 → 12.9° | 23 % |

B on TEST: −5.69 mm, angle error 10.2°, 44 % fixed. A constant offset explains part of B's angle correction but almost none of its position gain.

## 8. Vision and VLM contributions (Stage 2)

The Stage-2 gate was met: the smoke gate passed, B was trained and every P_H row had features. C and D ran with the same core, data, schedule, seeds and selection as B.

**P_H/TEST, MPJPE (mm):**

| Model | matched | feature removed | wrong frame (same actor, \|Δt\| ≥ 2 s) | centre only | conf unknown |
|---|---|---|---|---|---|
| B | 63.16 | — | — | 64.36 | 68.65 |
| C (vision) | 63.45 | 62.77 | 63.99 | — | 67.54 |
| D (VLM L24) | 63.18 | 63.22 | 63.12 | — | 68.48 |

**Verdicts:**
- **Q5 C − B:** +0.29 mm [−0.75, +1.19], **not supported**.
  - matched − wrong frame −0.54 mm [−0.90, −0.19]: resolved in sign, but smaller than the declared 1.0 mm.
  - matched − removed +0.69 mm [−0.26, +1.53]: removing the feature is not worse. On limb error, matched is worse than removed (+0.49° [0.36, 0.64]).
- **Q6 D − B:** +0.02 mm [−0.72, +0.76], **not supported**. Neither counterfactual is resolved (wrong +0.07, removed −0.04 mm).
- **Q7 D − C:** −0.27 mm [−1.03, +0.59], unresolved.

**Selection-split gains did not transfer.** On VAL_SELECT (3 sequences, 5 tracks):
- C − B = −2.75 mm [−4.01, −0.83];
- D − B = −2.33 mm [−4.62, −1.85];
- feature removal cost C 1.7 mm and D 1.7 mm.

The 3-sequence selection split was too small to predict TEST behaviour of the feature paths. The 1,500-step checkpoint was chosen on that split for every model.

**Attribution:**
- On this data and budget, the measurable gain comes from motion and detector confidence (B).
- The frozen vision and VLM features add no TEST-measurable information beyond that.
- This does not show that the features lack the information. A projection trained on 2,721 real rows from 11 tracks may simply not extract it.

## 9. Secondary populations (descriptive)

| Population | A0 | A1 | B_syn | B | B_scratch | B − A0 |
|---|---|---|---|---|---|---|
| P_W/TEST (WHAM) | 52.42 | 52.93 | 57.62 | 61.69 | 64.86 | **+9.26 [+3.25, +15.08]** |
| P_X/TEST (3DHP) | 103.92 | 103.63 | 106.84 | 104.18 | 104.64 | +0.26 [−0.22, +0.76] |

**WHAM:** B is harmful.
- On WHAM's few erroneous units it still helps: 46.5 % fixed, mean −4.3°.
- But it damages normal units: worsened ≥ 5° 18.5 %, new ≥ 15° 8.2 %. This is the bias over-correction of §7.
- **The preservation contract would fail on WHAM.** B learned HMR 2.0b's error distribution, not a general correction.

**3DHP:** B is close to the identity (erroneous units −0.1°). 3DHP has no detector confidence, so every joint is "unknown" — the regime in which B does little (§7). P_X therefore says nothing about whether B transfers across datasets.

## 10. Qualitative review

`user_eval/W158_motion_completion/` (private) holds 12 declared cases from P_H/TEST, each as a PNG sheet and a GIF:
- the 3 episodes most improved by B, the 3 most worsened, 2 A0-normal rows most worsened, the 2 fastest-motion rows, and 2 random episodes (seed 158);
- PNG sheet: 9 consecutive rows on one time axis. Rows are the source crop, then front and side views of A0, A1, B, C and D;
- GIF: ±12 rows (±2 s) at the real 6 fps;
- GT is drawn in green under every method skeleton (red), not as a separate row. All methods ran, so no `NOT RUN` mark appears.

What the agent checked: on sheet 00 (`walkBridge_01`), B, C and D are visibly closer to GT than A0 and A1, most clearly in the side (depth) view. The other sheets and the GIFs are for human review. Questions are listed in the folder's README.

## 11. Positive, negative and uncertain findings

**Positive:**
- A small learned completer fine-tuned on about 2,700 real HMR rows reduces HMR 2.0b TEST error by 5.7 mm MPJPE and 7.2 mm PA-MPJPE. It also corrects 57 % of limb-error episodes, with only 0.03 % new major errors on normal units.
- It beats declared smoothing on all rows and on fast rows.
- Temporal context is used (−1.2 mm), and it helps more in the W157 classes where context holds evidence.
- Geometry pre-training adds −1.8 mm over the same fine-tune from scratch.

**Negative:**
- The synthetic-only prior does not transfer to real errors (+4.7 mm).
- B is harmful on WHAM (+9.3 mm) and inert on 3DHP.
- B makes bone lengths flicker (temporal std ×3.8), shrinks bones by about 4 % and reduces motion amplitude relative to A0.
- Clean 3DPW TEST GT windows are distorted by B_syn and B.
- Vision and VLM features add nothing measurable on TEST, despite a gain on the selection split.
- The smoke gate failed at its declared checkpoint and was re-judged at 20k by amendment.

**Uncertain:**
- How much of B's gain is "motion prior" vs a learned, confidence-gated correction of HMR 2.0b's systematic bias. Bias correction alone is not enough (§7), but the two are entangled.
- Whether the known-confidence flag acts as information or as a domain switch.
- Whether features would help with more real training data or a different projection.
- Subject overlap across 3DPW splits may make HMR 2.0b's per-subject errors partly shared between VAL_FIT and TEST.

## 12. Limits and alternative explanations

- **One estimator.** All real training and the primary evaluation use HMR 2.0b W97 rows at 6–10 fps. The model learned that estimator's error distribution. WHAM shows it does not carry over.
- **Fixed rows.** No new HMR rows could be produced (checkpoint absent), so the row rate and population size are fixed by W97.
- **No error-free reference regime.** Gains are measured against 3DPW GT. Class D episodes (GT doubtful) are only 10.
- **Selection split.** VAL_SELECT has 3 sequences. All selections fell at step 1,500, and the C/D selection gains did not transfer.
- **Post-hoc elements:** amendment 1, B_scratch, conf_unknown and the bias diagnostics. None changes a verdict.
- **Declaration errata:** the parameter count was 2.21 M, not 2.56 M. C/D used a non-identity feature-projection initialisation.
- **Representation.** Joint positions only; nothing here addresses the rotation state used by rigs.

## 13. Tests, resources, reproduction

**Tests:**
- `tests/test_w158_motion_completion.py`, 14 tests:
  - contract vs W157 and the AMASS adapter, coordinates, FK;
  - windows, velocity / acceleration, the VAL split;
  - identity at init and eval determinism, gradient flow, pre-trained state loading into the feature model;
  - corruption, counterfactual modes, correction / bootstrap, smoothing selection, PA invariance.
- Focused run with the W155–W157 suites: `56 passed`.
- The full regression suite was not run, because no production code changed.

**GPU (vislab70 RTX 3080 Ti, index 1), 4,188 s of 7,200 s:**

| Job | Seconds |
|---|---|
| pretrain (aborted, OOM on CPU) | 652 |
| pretrain to step 2,000 | 120 |
| feature smoke | 59 |
| pretrain resume to 20,000 | 911 |
| finetune B | 413 |
| finetune B_scratch | 348 |
| finetune C | 362 |
| finetune D | 403 |
| features | 834 |
| predict and synthetic evaluation | 86 |

**Reproduction on vislab70** (WHAM env python, work dir `/ssd/nd/animcv-w158`, GPU jobs via `run_gpu.sh` pinned to index 1):
1. `w158_data.py contract | amass_full | amass_check`
2. `w158_train.py pretrain --steps 20000 --gate_at 2000`, resumed with `--resume` per amendment 1
3. `w158_features.py`
4. `w158_train.py finetune --variant B|C|D` (and `--init none --tag scratch` for B_scratch)
5. `w158_train.py predict --variant …` and `w158_train.py synth`
6. `w158_eval.py baselines`, then `w158_eval.py evaluate`
7. `w158_review.py`
8. Locally: `w158_evidence.py` reads `result/w158/*` and writes the result JSON.
