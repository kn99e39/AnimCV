# Worklog — Reconstruction Error-Grounded Semantic Understanding (2026-12-22)

Batch 156 ran on branch `Dual_Stage_Generator`.

- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Not touched or retuned: production code, WHAM (checkpoint and state), `hmr_native`, legacy reconstruction, W151 retargeting and its parameters, and W152–W155 code, results, caches and checkpoints. W152 arrays, W153 plan/uv, the W155 latent cache and the W154 LoRA checkpoint were mounted read only.
- HMR was not retrained. No production integration was made.
- **Compute:**
  - vislab70 RTX 3080 Ti (device index 1) only, for every GPU job. Total GPU wall time was 4,187 s against a 7,200 s cap. Stage 2 used 720 s against its declared 2,500 s.
  - vislab70 CPU (WHAM env) for the census, data, analysis and review renders.
  - The RTX 3090 (device 0) and LabServer63 were not used.
- No model or dataset was downloaded and no paid compute was used.
- 3DPW TRAIN/VAL was used for head training, selection and the Stage-2 gate (authorized, non-commercial). TEST (EVAL_FRESH + HIST_DEV) was used for evaluation only, never for training, selection, thresholds or gates.

Frozen declarations:
- [Stage 0](../examples/experimental_body_frame/w156_declaration_stage0.json), sha256 `98a6e489…dcb73`, frozen 09:10:51Z before any census result.
- [Stage 1/2](../examples/experimental_body_frame/w156_declaration_stage1.json), sha256 `d59c280d…4a74`, frozen 09:19:19Z before any feature extraction, head training or native scoring. It holds the Stage-2 conditions and plan.
- `amendments: []` in both.

Other files:
- [Aggregate evidence](../examples/experimental_body_frame/w156_result.json).
- Scripts: `w156_semantics.py`, `w156_census.py`, `w156_data.py`, `w156_latent.py`, `w156_analyze.py`, `w156_review.py`, `w156_evidence.py`.
- Tests: `tests/test_w156_error_grounded.py`.
- Review: `user_eval/W156_error_grounded_orientation/` (private, gitignored).

## Summary

The question was which VLM semantic information can reduce **real** reconstruction errors. "Real" means errors WHAM actually makes on 3DPW, not synthetic perturbations. The work also located where any VLM deficiency lies, and tested whether targeted adaptation fixes it.

**Stage 0** (real error census):
- Real WHAM errors on 3DPW are rare. On TRAIN+VAL (4,635 frames, 35 sequences):
  - MPJPE median 43 mm.
  - Torso direction error median 6.9°.
  - Erroneous (≥ 30°) rates: limbs 0.1–3.4 %, torso 0.4 %.
- Most erroneous limbs are not visible in the image: 79 % hard to observe, 10 % the reference disagrees with the image, and only 12 % observable.
- Retargeting adds its own torso error, and that error is not a VLM failure. W151 A transfer gives median 17.8° pelvis→neck error; B gives 1.5°.
- Selected family: **F2, upper/lower-body facing orientation.** It was the only family that passed the declared oracle rule:
  - observable catch 0.47;
  - precision 0.64;
  - FP on normal reconstructions 0.0005.
- The catch comes from only **2 independent facing-flip episodes**, both in multi-person dancing scenes.

**Stage 1** (frozen comparisons, TEST 2,856 frames, 9 sequence clusters):
- An orientation head on frozen features reads facing **partially** (Q1 PARTIAL for every head):
  - upper-body 8-bin accuracy 0.49–0.61, against prior 0.26;
  - front/back accuracy 0.89–0.95.
- The native letter answer is ABSENT by the declared rule:
  - NB bin accuracy 0.39, front/back 0.81;
  - ND (W154 LoRA) 0.47 / 0.91.
- Layer comparison:
  - The vision encoder (O_A) beats the LM layer-24 path (O_B24) by 0.076 [0.017, 0.127].
  - W154 fine-tuning adds nothing measurable (O_C24 − O_B24 +0.044, CI includes 0).
  - Genuine 512-px resolution helps the vision path (+0.063 [0.012, 0.124]).
- **Real-error utility is INCONCLUSIVE.** TEST contains 1 erroneous torso unit from 1 episode; the declared minimum was 20 units from 3 episodes. On normal TEST reconstructions:
  - At the primary 45° rule, heads raise false flags on 9–19 % of frames.
  - At the 135° secondary rule, false flags fall to 1–3 %. O_A, O_B24 and both 512 px heads then catch none of the 4 real VAL flip units (one dancing episode); NB/ND catch 2 and O_C24 catches 3.

**Stage 2** (human-approved, declared plan): LoRA q/v r16 on LM layers 1–24, trained through the orientation-head loss.
- It **failed the declared pilot gate.** VAL upper-bin accuracy at step 300 was 0.415, against a threshold of 0.448 (frozen O_B24 0.418 + 0.03).
- Training stopped as declared. No TEST prediction was made from the adapted model.

**Correction made during the batch:**
- The first Stage-1 run wrote all decoder-head predictions with head dropout active. `fit()` left the net in train mode after its train-accuracy call.
- Checkpoint selection was unaffected, because it ran in eval mode.
- The saved heads were re-predicted in eval mode without retraining (53 s GPU). Every Stage-1 number below is the corrected one.
- One verdict changed: Q5 went from NOT GROUNDED to PARTIAL (O_B24 both-within-45 0.598 → 0.602 against a 0.60 bar).
- The first-run values are kept in the evidence under `correction_stage1_head_dropout`.

| Item | Verdict |
|---|---|
| Error census and attribution | done; WHAM errors rare and mostly unobservable; retarget error separated |
| Family selection / oracle utility (Stage 0) | **F2 selected, gate PASS**, but 2 independent episodes |
| Q1 capability extracted | heads **PARTIAL**; NB / ND **ABSENT** |
| Q2 latent vs native (O_B24 − NB) | **NONE** (+0.094 [0.019, 0.166], below the 0.10 bar) |
| Q3 LM path (O_B24 − O_A) / W154 FT (O_C24 − O_B24) | **unclear / unclear** (the vision encoder is significantly better than the LM path) |
| Q4 resolution (side ≥ 512 px) | vision **HELPS**; LM path **NO GAIN** |
| Q5 source grounding (O_B24) | **PARTIAL** |
| Q6 real-error utility | **INCONCLUSIVE** (1 unit, 1 episode) |
| Stage 2 targeted adaptation | **NOT SUPPORTED**; pilot gate failed (0.415 < 0.448) |

## 1. Data, populations, error contract

- **Plan**: the W153 sample plan, unchanged.
  - TRAIN_ADAPT: 42 actor windows, 3,980 frames, 30 sequences.
  - VAL_SELECT: 7 windows, 655 frames, 5 sequences.
  - TEST: EVAL_FRESH (6 windows, 831 frames, 4 sequences) and HIST_DEV (2,025 planned frames from 15 windows, 5 sequences).
  - Every input is a 256 px person crop, or a 512 px re-crop of the same frame (§4).
- **Reconstruction**: W152 paired arrays.
  - WHAM local pose with WHAM rest skeleton, against 3DPW reference pose with the reference rest skeleton.
  - Both are put through the same FK in a root-relative camera frame.
  - Nothing was re-run or tuned.
- **Note on held-out status**: the WHAM release was trained with 3DPW TRAIN, so TRAIN errors are not held out. VAL and TEST errors are.
- **Error contract** (Stage-0 declaration):
  - A unit is *erroneous* at ≥ 30° direction error and *normal* below 15°.
  - Limb units: upper arm/forearm, thigh/shin. Torso unit: pelvis→neck plus the shoulder axis.
- **Attribution classes** for each erroneous limb unit:
  - observable and the reference agrees with the image (W153 GT uv versus COCO keypoints);
  - hard to observe (out of crop, low keypoint confidence, or occluded);
  - reference/observation mismatch.
- **Retargeting** errors are reported from the historical W151 aggregates. They are never counted as VLM failures.
- **Body frame** (OpenCV camera):
  - x = left hip − right hip.
  - y = pelvis→neck, orthogonalized.
  - z = x × y (front).
  - yaw = atan2(z_x, −z_z): 0 = facing the camera, + = toward the image right.
  - pitch = asin(−y_z): + = top of the torso toward the camera.
  - twist = yaw_upper − yaw_lower. The upper frame uses the shoulders.
- **F2 flag**: the facing bins (8 × 45°) differ and |Δyaw| ≥ 45° (upper or lower), or the decisive pitch (±15°) or twist (±20°) is opposite.

## 2. Stage 0: real error census and family selection

**Distribution:**

| Population | Frames / seq | MPJPE median | Torso err median | Erroneous rate: L arm / R arm / L leg / R leg / torso |
|---|---|---|---|---|
| TRAIN_ADAPT | 3,980 / 30 | 42 mm | 6.9° | 3.7 % / 1.7 % / 0.1 % / 0.1 % / 0.38 % |
| VAL_SELECT | 655 / 5 | 46 mm | 6.8° | 1.2 % / 0.5 % / 0 % / 0.15 % / 0.61 % |
| TEST: EVAL_FRESH + HIST_DEV (all 4,045 HIST frames) | 4,876 / 9 | 57 mm | 7.6° | 0.7 % / 1.1 % / 0.8 % / 0.8 % / 0.02 % |

**Attribution** of the erroneous limb units:
- TRAIN+VAL, 238 units: observable 12 %, hard to observe 79 %, reference/observation mismatch 10 %. Left/right limb swaps: 4 units, all in VAL.
- TEST, 159 units: 15 % / 74 % / 11 %.
- Erroneous torso units: TRAIN+VAL 19, of which 18 are observable. TEST has 1.

**Retargeting** (W151 referenced, 2,033 TEST rows, pelvis→neck direction):

| Path | A (W150 full) | B (W151 chain) |
|---|---|---|
| Transfer only | 17.8° median | 1.5° median |
| Final rig | 19.6° | 4.9° |

- WHAM SMPL alone measures 4.5° on the final-rig scale.
- So under A, most torso direction error at the rig comes from retargeting, not reconstruction. B removes it. This error is not a VLM target.

**Fencing lean** (HIST_DEV `outdoors_fencing_01`, 225 frames):
- Camera-frame torso pitch: WHAM 18.9°, reference 13.2°, difference +6.0°. Torso error median 9.3°.
- The visible "leaning back" in earlier rig reviews is therefore mostly retarget/rig, with a small reconstruction part below the 15° "normal" bound.

**Oracle per family** (GT-derived flag on WHAM, TRAIN+VAL pooled, 95 % sequence-cluster CI):

| Family | Observable catch S | Precision | FP on normal | Eligible (FP ≤ 0.05, precision ≥ 0.5) |
|---|---|---|---|---|
| F1 placement / L-R | 0.021 [0, 0.074] | 0.15 | 0.009 | no |
| **F2 orientation** | **0.474 [0, 0.90]** | **0.64** | **0.0005** | **yes** |
| F3 articulation / bend | 0.076 [0.013, 0.21] | 0.49 | 0.0 | no (precision 0.49) |
| F5 motion phase / direction | 0.020 [0, 0.055] | 0.06 | 0.028 | no |
| F4 support / contact | NOT EVALUATED (no reliable contact GT in 3DPW) | | | |

Other values:
- The frequency prior's FP on normal units is 0.43–0.81 for every family.
- VAL check for F2: S 0.75, precision 1.0, FP 0.0.
- **Gate: PASS** (S ≥ 0.15, VAL S ≥ 0.10).

Effective-sample audit (recorded in the Stage-1 declaration before any model ran):
- 19 erroneous torso units come from 5 pairs.
- The F2-flagged ones are 2 facing-flip episodes: VAL `courtyard_dancing_00` (3 frames) and TRAIN `courtyard_dancing_01` (6 frames). Both are two-person dancing with heavy overlap.
- The utility is real but rests on 2 episodes.
- Because of this, the declaration required asking the human before Stage 2. The human approved.

TEST oracle (descriptive, not used for selection):
- F2: 1 erroneous torso unit.
- F3: recall 0.63, FP 0, precision 0.27.

## 3. Stage 1 conditions

| Condition | Input (source only) | Output |
|---|---|---|
| PRIOR | none (TRAIN mode bins) | constant facing |
| NB / ND | frozen Qwen3-VL-8B / + W154 LoRA, native letter answer to an 8-option image-relative facing question; rotated option order; every 2nd planned frame (1,759 items) | upper-body facing only |
| O_A | frozen vision-encoder tokens (64), 256 px | orientation head |
| O_B24 | frozen VLM layer-24 joint-marker hidden states, 256 px | orientation head |
| O_C24 | same with the W154 LoRA loaded (frozen) | orientation head |
| O_A512p / O_B24_512 | the same on a 512 px re-crop (256 tokens, 2×2-pooled to 64) | orientation head |
| ORACLE | reference orientation | upper bound |

**Head** (declared recipe):
- Architecture: W155 FrameEnc, then mean pool, then an MLP.
- Outputs: upper and lower 8-bin logits, plus 6 regression targets (sin/cos yaw upper/lower, pitch/45, twist/45).
- Loss: CE + CE + 2·L1.
- Training: 2,000 steps, batch 64, AdamW 3e-4.
- Checkpoint by VAL mean bin accuracy at 25/50/75/100 %.
- The heads overfit TRAIN: train bin accuracy 0.85–0.96, VAL 0.37–0.55.

**Features**:
- W156 re-extraction is identical to the W155 cache (hid_rel 0.0, vis_rel 0.0).
- HIST_DEV and mirrored VAL/FRESH crops were extracted new, with identical batching.
- The base digest was unchanged after every job.

## 4. Stage 1 results (TEST, corrected eval-mode predictions)

**Extraction** (upper-body 8-bin accuracy with 95 % CI, front/back accuracy, median upper-yaw error):

| Condition | VAL bin | TEST bin [CI] | TEST front/back | TEST median err | − PRIOR [CI] | Q1 |
|---|---|---|---|---|---|---|
| PRIOR | 0.221 | 0.259 [0.097, 0.431] | 0.662 | 50.0° | — | — |
| NB | 0.290 | 0.394 [0.334, 0.475] | 0.805 | 28.7° | +0.136 [−0.065, 0.359] | ABSENT |
| ND | 0.271 | 0.472 [0.367, 0.605] | 0.910 | 24.3° | +0.213 [−0.029, 0.447] | ABSENT |
| O_A | 0.547 | 0.568 [0.499, 0.644] | 0.938 | 18.5° | +0.310 [0.113, 0.492] | PARTIAL |
| O_B24 | 0.418 | 0.492 [0.434, 0.546] | 0.911 | 22.6° | +0.234 [0.060, 0.395] | PARTIAL |
| O_C24 | 0.369 | 0.537 [0.401, 0.693] | 0.894 | 19.8° | +0.278 [0.063, 0.493] | PARTIAL |
| O_A512p | 0.505 | 0.606 [0.538, 0.683] | 0.953 | 16.8° | +0.348 [0.172, 0.526] | PARTIAL |
| O_B24_512 | 0.478 | 0.591 [0.480, 0.726] | 0.907 | 18.4° | +0.333 [0.111, 0.542] | PARTIAL |

Notes on the table:
- NB/ND rows cover the 1,431 native-item TEST frames; their VAL column covers 328 items.
- O_A512p and O_B24_512 miss EXTRACTED only on the CI rule (lo 0.17 and 0.11, against a required 0.20).
- Within-45° accuracy: O_A 0.87, O_A512p 0.90, O_B24 0.82.
- Lower-body bins are easier than upper-body bins (O_A 0.655 vs 0.568).
- Pitch and twist are hardly readable: pitch BA 0.46–0.56, twist BA 0.33–0.40 (chance 0.33).

**Differences** (TEST, sequence-cluster bootstrap):

| Contrast | Δ upper-bin accuracy [95 % CI] | Verdict |
|---|---|---|
| O_B24 − NB (native items) | +0.094 [0.019, 0.166] | Q2 NONE (< 0.10) |
| O_A − NB | +0.171 [0.086, 0.273] | (descriptive) |
| ND − NB | +0.078 [−0.031, 0.229] | (descriptive) |
| O_B24 − O_A | −0.076 [−0.127, −0.017] | Q3 unclear (vision better) |
| O_B24 − O_A, front/back | −0.027 [−0.064, −0.002] | |
| O_C24 − O_B24 | +0.044 [−0.057, 0.172] | Q3 unclear |
| O_A512p − O_A, side ≥ 512 (1,847 frames) | +0.063 [0.012, 0.124] | Q4 HELPS |
| O_B24_512 − O_B24, side ≥ 512 | +0.051 [−0.025, 0.121] | Q4 NO GAIN |
| O_A512p − O_A, upsampled (side < 512, 1,009 frames) | −0.008 [−0.032, 0.054] | upsampling adds nothing, as expected |
| O_B24_512 − O_B24, upsampled | +0.186 [−0.003, 0.329] | training variance between two separately trained heads, not resolution (the vision path shows no such effect) |

512 px re-crops:
- Median native crop side on TEST is 682 px. 75 % of EVAL_FRESH frames and 60 % of HIST_DEV frames have side ≥ 512.
- The mean absolute difference between the 512 crop downscaled and the 256 crop is 3–6 grey levels.

**Counterfactuals** (TEST):

| Condition | Same person, different facing: changed / both within 45° | Source swap, different facing: agreement | Source swap, same facing: agreement | Mirror consistency |
|---|---|---|---|---|
| NB | 0.95 / 0.51 | 0.93 | 0.71 | — |
| ND | 0.93 / 0.38 | 0.93 | 0.84 | — |
| O_A | 0.94 / 0.73 | 0.97 | 0.84 | 0.71 |
| O_B24 | 0.93 / 0.60 | 0.98 | 0.80 | 0.67 |
| O_C24 | 0.83 / 0.43 | 0.95 | 0.78 | 0.59 |
| O_A512p | 0.95 / 0.69 | 0.98 | 0.86 | — |
| O_B24_512 | 0.93 / 0.77 | 0.98 | 0.88 | — |

- Predictions follow the image. Different facing of the same person changes the prediction 83–95 % of the time.
- A blank grey image gives a near-frontal answer for every head. Accuracy-if-blank is 0.300, against the prior's 0.259 (+0.05 bound 0.309).
- Mirror consistency stays below the 0.80 bar for every source. A horizontally flipped crop should negate yaw, and does so only 59–71 % of the time.
- **Q5 (O_B24) PARTIAL**: (a) 0.602 ≥ 0.60 passes; mirror 0.67 < 0.80 fails; blank passes.

**Real-error detection (Q6)**:
- TEST has 2,856 torso units: 1 erroneous (36°, `downtown_rampAndStairs_00`, 1 episode), 2,734 normal and 121 in the 15–30° band.
- **Q6 INCONCLUSIVE** by the declared sample rule (≥ 20 units from ≥ 3 episodes).
- The descriptive numbers below cannot decide Q6.

| Condition | FP on normal, primary 45° rule (TEST / VAL) | Secondary threshold (first ≤ 0.05 VAL FP from {45, 67.5, 90, 135}) | FP on normal, secondary (TEST / VAL) | Real VAL flips caught (4 units) | Synthetic yaw-180 catch / yaw-90 catch (TEST, secondary) |
|---|---|---|---|---|---|
| PRIOR | 0.59 / 0.79 | 135 (not met) | 0.22 / 0.47 | 0.5 | 0.43 / 0.25 |
| NB | 0.31 / 0.35 | 135 | 0.045 / 0.044 | 0.5 | 0.69 / 0.10 |
| ND | 0.20 / 0.39 | 135 (not met) | 0.048 / 0.067 | 0.5 | 0.80 / 0.06 |
| O_A | 0.13 / 0.24 | 135 | 0.015 / 0.040 | 0.0 | 0.92 / 0.05 |
| O_B24 | 0.17 / 0.33 | 135 (not met) | 0.026 / 0.114 | 0.0 | 0.90 / 0.06 |
| O_C24 | 0.19 / 0.34 | 135 (not met) | 0.028 / 0.074 | 0.75 | 0.89 / 0.08 |
| O_A512p | 0.12 / 0.21 | 135 | 0.010 / 0.040 | 0.0 | 0.93 / 0.04 |
| O_B24_512 | 0.09 / 0.29 | 135 (not met) | 0.006 / 0.108 | 0.0 | 0.95 / 0.07 |
| ORACLE | 0 / 0 | 45 | 0 / 0 | 0.75 | 1.0 / 1.0 |

What the detection table shows:
- At the primary rule, every model flags 9–31 % of normal TEST reconstructions. That is far above the oracle's 0 and the 0.05 utility bound.
- At 135°, the heads' FP falls to 1–3 %. They then catch 89–95 % of synthetic 180° flips and only 4–8 % of synthetic 90° flips.
- At 135°, the real VAL dancing flips (86–138°, two people overlapping) are caught by NB/ND (2 of 4) and by O_C24 (3 of 4), but not by O_A or O_B24.
- Synthetic results are kept separate and never decide anything.
- Per sequence, the O_B24 TEST flag rate at the primary rule ranges from 0.0 (`flat_guitar_01`) and 0.01 (`sitOnStairs`) to 0.47 (`outdoors_fencing_01`).

**Stage-2 condition 2** (VAL only):
- The best frozen head is O_A: VAL upper-bin 0.547, front/back 0.928.
- Both are below the declared targets of 0.85 and 0.97, so a deficiency is present.

## 5. Stage 2: targeted adaptation (human-approved)

Conditions:
1. Oracle utility PASS, with the 2-episode caveat. The human was asked and approved.
2. Deficiency: true.
3. Data: TRAIN_ADAPT, source-disjoint from VAL and TEST.
4. Budget: 3,414 + 2,500 ≤ 7,200.

**Run** (declared plan; `w156_latent.py train_lora`):
- LoRA r16, α 32, dropout 0.05, on q_proj/v_proj of LM layers 1–24. 5,111,808 parameters; 0 base parameters require grad.
- The forward stops after layer 25, so that `hidden_states[24]` stays the un-normalized residual used by the cached features. Depth 25 with zero-initialized LoRA reproduces the cache exactly (rel 0.0).
- The head is O_B24, initialized from the frozen-run checkpoint.
- Optimizer: AdamW 1e-4 for both LoRA and head, 50 warm-up steps, then cosine over 1,000 steps.
- Batch 8 TRAIN_ADAPT 256 px crops, seed 156. Gradient checkpointing; peak 7.5 GiB.
- Step-0 VAL with the LoRA in place: upper 0.4168. The frozen O_B24 measures 0.4183; the gap is 1 of 655 frames, from live-batch NF4 numerics versus the cache.
- The LoRA gradient was nonzero at step 1.

**Pilot gate** at step 300, VAL only:

| | Upper bin | Lower bin | Mean |
|---|---|---|---|
| step 0 (= frozen) | 0.417 | 0.427 | 0.422 |
| step 300 | **0.415** | 0.447 | 0.431 |
| gate: frozen O_B24 VAL + 0.03 | **≥ 0.448** | | |

- **Gate FAIL. Training stopped as declared.**
- No full run, no TEST prediction, no mirror or blank pass from the adapted model.
- The base digest was unchanged (`5cd0fe76…`).
- The pilot LoRA stays private on vislab70 as `stage2/best.pt`, unused.
- GPU: stage2 517 s, smoke 160 s, a feature-equivalence debug job 43 s. Total 720 s, against the declared 2,500 s.

**Training signal:**
- The initialized head already fits TRAIN (train bin accuracy 0.86), so the step-1 loss was low (0.64).
- The loss then fluctuated between 0.5 and 2.2 at batch 8 (logged every 25 steps).
- There was no VAL gain on the upper body. The lower body gained +0.020, but the gate is on the upper body.

## 6. Completion questions

1. **Which VLM semantic information is useful for reducing real reconstruction errors?**
   - Only body facing orientation (F2) passed the GT-oracle utility test. It flags WHAM facing flips with almost no false positives, given perfect orientation.
   - Articulation, placement and motion phase fail on precision or FP, even as oracles. Their real errors are mostly unobservable in the image.
   - Even F2's utility rests on 2 real flip episodes in multi-person scenes.
   - With the learned readers available today, utility on real errors cannot be shown: INCONCLUSIVE (1 TEST unit). On normal reconstructions their false-flag rate is 9–31 % at the primary rule.
2. **Where is the deficiency?**
   - The information is partly present: every frozen head extracts facing above the prior.
   - It is best read from the vision encoder, not from the language model's layer 24 (−0.076 for B24).
   - The native letter answer loses it further (O_A − NB +0.171).
   - So the deficiency lies at three points: the language-model path (vision > LM), the output interface (latent > native letters), and input resolution (512 px helps the vision path).
   - What remains is weak mirror consistency (0.59–0.71) and coarse 45° precision: 0.57–0.61 bin accuracy against an oracle's 1.0. This is a representation-level limit that no frozen reader overcame.
3. **Can targeted adaptation improve it?**
   - Not supported by this run. The declared Stage-2 adaptation through the orientation loss did not move VAL upper-body accuracy by step 300 (0.417 → 0.415). Training stopped at the gate.
   - W154's multiple-choice fine-tuning also gives no measurable gain on the latent (O_C24 − O_B24 +0.044, CI includes 0). ND's native gain over NB (+0.078) is not significant.

## 7. Alternative explanations and limits

- **Sample size of real errors.** 3DPW is a domain where WHAM rarely fails on the torso. The F2 oracle result and every real-error statement rest on 2 VAL/TRAIN episodes and 1 TEST unit. A dataset with more real facing flips (crowded, multi-person, back-facing) would be needed to decide Q6; this batch does not recommend one.
- **TRAIN errors are not held-out errors.** WHAM was trained on 3DPW TRAIN, so its TRAIN errors understate held-out error. The second episode (dancing_01) is on TRAIN.
- **Reference noise.** 3DPW reference orientation carries its own error, and 10–11 % of erroneous limbs disagree with the image. The facing labels for overlapping dancers are the most exposed.
- **Head overfitting.** All heads overfit 42 TRAIN windows (train 0.85–0.96 against VAL 0.37–0.55). VAL ranks heads differently from TEST (O_C24 is lowest on VAL but third on TEST). Some head differences are training variance; the B24 upsampled +0.186 is the clearest case.
- **Stage-2 design.**
  - The head was initialized from an already overfit frozen head (declared). Gradients on TRAIN were therefore small relative to the noise at batch 8.
  - A fresh head, a larger batch or a longer pilot might behave differently. None of these was declared, and none was run.
  - The gate measures VAL upper bin only, with 655 frames from 5 sequences.
- **Native item format.** NB/ND answer an 8-option image-relative question with a rotated order. The top token was a letter 84 % of the time (frozen) and 100 % (ft). A differently phrased question could score differently.
- **Mirror and blank checks** are simple counterfactuals. They show partial grounding, not the cause of the remaining errors.
- **First-run dropout bug.** Corrected before any interpretation or Stage-2 decision. It changed one verdict (Q5) and moved head accuracies by ≤ 0.011. The gate threshold uses the corrected O_B24 VAL value.

## 8. Tests, resources, reproduction

**Tests**: `tests/test_w156_error_grounded.py`, 16 passed (`.venv_build_full`).

| Contract | Test |
|---|---|
| Body frame, facing, yaw signs | `test_body_frame_facing_and_yaw` |
| Limb error / status / bend classes | `test_limb_error_status_and_bend` |
| Body-frame families invariant to camera rotation | `test_rotation_invariant_body_frame_families` |
| F1 placement flip and L-R swap | `test_f1_placement_flip_and_lr_swap` |
| F5 motion flags | `test_f5_motion_flags` |
| Visibility and GT-observation agreement | `test_visibility_and_gt_agreement` |
| Detection arithmetic (precision / recall / FP / catch) | `test_detection_arithmetic` |
| Stage-0 declaration fields | `test_stage0_declaration` |
| Synthetic rotation and F2 flag rules | `test_synthetic_rotation_and_flag_rules` |
| Native option-order mapping, episode counting | `test_native_option_order_mapping_and_episodes` |
| Bootstrap rate / diff | `test_bootstrap_rate_and_diff` |
| Head gradient, TRAIN/VAL-only training, heads never call the backbone, source-only inputs | `test_orientation_head_gradient_and_contracts` |
| Stage-1 declaration (Q6 sample rule, human ask, VAL-only condition 2) | `test_stage1_declaration` |
| Eval-mode prediction (dropout regression) | `test_predict_runs_head_in_eval_mode` |
| Stage-2 declared values, gate arithmetic, LoRA zero-init identity, gradient only to A/B, TRAIN-only gradients, VAL-only gate, no TEST in the loop | `test_stage2_lora_contract_and_gate` |
| Committed evidence: hashes = frozen, GPU ≤ cap, Stage 2 ≤ 2,500 s, base unchanged, gate-fail ⇒ no TEST predictions, aggregate only | `test_result_evidence_contract` |

Checked on the server rather than in pytest:
- W156 re-extraction equals the W155 cache (0.0).
- Depth-25 + zero-LoRA + gradient checkpointing equals the cache (0.0). Eval-mode head on live features equals the cached-feature prediction (0.0°).
- Step-0 Stage-2 predictions equal the corrected O_B24 predictions (max 8e-5°).
- Base digest unchanged after every job.
- The 512 re-crop index matches the planned frames.

Not run:
- Full production regression. No production code changed.
- Real 3DPW arrays inside pytest (private on vislab70).
- The Stage-2 full run and the TEST evaluation of the adapted model, which the declared gate stopped.

**GPU** (vislab70 RTX 3080 Ti, device 1):

| Job | s |
|---|---|
| check (cache identity, 512 timing) | 95 |
| extract_hist (HIST_DEV base + ft) | 380 |
| smoke_train_manual (head pipeline, run outside `run_gpu.sh`, estimated) | 40 |
| extract_mirror (VAL + FRESH flipped, base + ft) | 296 |
| extract_hr (512 px, all roles) | 1,430 |
| train (5 heads) | 742 |
| native (1,759 items × frozen / ft) | 431 |
| stage2_smoke | 160 |
| stage2_debug_features | 43 |
| repredict (eval-mode correction) | 53 |
| stage2 (pilot, gate fail) | 517 |
| **total** | **4,187 / 7,200** |

**Reproduction** (vislab70 `/ssd/nd/animcv-w156`):
- WHAM env for CPU steps.
- `run_gpu.sh` = Qwen container on device 1, mounting `/w152`–`/w155` read only. A `SCRIPT` env override was added for the one debug job.

```
python w156_census.py census --roles TRAIN_ADAPT,VAL_SELECT --ci --out census_trainval.json
python w156_census.py census --roles EVAL_FRESH,HIST_DEV --prior census_trainval.json --out census_test.json
python w156_data.py crops512 ; python w156_data.py native
./run_gpu.sh check extract --part check ; ./run_gpu.sh extract_hist extract --part hist
./run_gpu.sh extract_mirror extract --part mirror ; ./run_gpu.sh extract_hr extract --part hr
./run_gpu.sh train train --sources A,B24,C24,A512p,B24_512 --steps 2000 --out /w/train ; ./run_gpu.sh native native
./run_gpu.sh repredict repredict
./run_gpu.sh stage2 train_lora --frozen-val-upper 0.4183206106870229 --steps 1000 --budget-s 1750 --out /w/stage2
python w156_analyze.py analyze ; python w156_review.py
python scripts/w156_evidence.py                                # local, from result/w156/
```

Private on vislab70, not committed:
- crops (256 and 512), latent caches and native items/answers/scores;
- head checkpoints and predictions (eval mode, with first-run train-mode copies under `train/train_mode/`);
- the Stage-2 pilot LoRA;
- review renders (current and `review_trainmode_heads/`).

**Visual review**: `user_eval/W156_error_grounded_orientation/` has 12 sheets:
- the one real TEST torso error;
- two VAL dancing facing flips;
- two O_B24 false positives on normal reconstructions;
- two cases where the native answer is wrong and O_B24 right;
- two O_B24 large errors;
- two back-facing boundary cases and one side-on case.

Each sheet shows the crop with the reference 2D, a top view with the reference and WHAM skeletons and every model's facing arrow, a side view, and a table of yaw/pitch/twist and F2 flags.
