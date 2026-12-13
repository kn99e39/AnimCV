# Worklog — 3D Grounded Motion Understanding: Capability Benchmark, Frozen VLM Evaluation and Conditional Adaptation Pilot (2026-12-14)

Batch 147 runs on branch `Dual_Stage_Generator`, starting from `313f404` (W146B). No branch, worktree or push operation was performed. No Production, Camera Geometry, Generator, rig, WHAM, S0, automation (`docs/next_batch.md`, `scripts/batch_automation.py`) or historical evidence file was edited. W146/W146A/W146B source, Worklogs and evidence are byte-unchanged (tested). [Frozen declaration](../examples/experimental_body_frame/w147_declaration.json) · [Aggregate evidence](../examples/experimental_body_frame/w147_capability_result.json)

**Overall.**
- **Frozen model (Qwen3-VL-8B-Instruct, NF4):** it recovered one source relation (trunk upright/bent) but could not do source-conditioned 3D motion discrimination. Its pair answers were dominated by a candidate-position bias: it chose X in 6% of answers, and 91% of order-reversed pairs were inconsistent.
- **One bounded LoRA pilot (19 min):** it removed most of that position bias and raised order-consistent pair accuracy on the held-out TEST population from **5.5% to 29.7%**. The declared H3 gate passes.
- **The gain does not depend on the source.** The counterfactual source-swap control shows that the adapted decisions on alternative-motion pairs mostly do not follow the video. The same candidate was chosen under both the true and the swapped source in 53 pairs, and the choice followed the source in only 5.
- **Real hypotheses:** the adapted model ranked the actual S0/HMR 2.0b/WHAM hypotheses worse than a fixed source preference. Used as a selector, it increased the mean pelvis error by 9.5°.
- **Candidate-set ceiling:** the candidate set itself offers little to recover. The evaluation-only oracle beats fixed WHAM by only 0.84° pelvis error and 2.0 mm MPJPE.

| Hypothesis | Declared gate | Evidential reading |
|---|---|---|
| H1 Visual Motion Grounding | **PARTIAL** (1/6 fields) | Trunk tilt is grounded. Left/right identity, hand depth, facing, turn and twist are not read out above chance. Hidden-state probes recover some left/right information. |
| H2 Cross-modal Motion Discrimination | **NOT SUPPORTED** | No source-conditioned discrimination; position bias dominates. |
| H3 Adaptation Feasibility | **SUPPORTED** (as declared) | The behavioural gain is real. Its dependence on the source video is **not demonstrated**: the swap control contradicts it. |
| H4 Practical Prior Potential | frozen **PARTIAL** (WHAM tie-fallback only); adapted **NOT SUPPORTED** | No VLM decision improved selection over fixed WHAM. |

## 1. Actual available data and usage-rights inventory

| Source | Location | What is actually present | Reference kind | Predictions | Used in W147 |
|---|---|---|---|---|---|
| 3DPW (official full release) | vislab70 `/ssd/nd/animcv-data/datasets/3dpw` | RGB, 61 sequences, 4.6 GB. Sequence pickles 650 MB: train 24 / validation 12 / test 24 | **Fitted SMPL reference** (IMU + video), camera poses, `campose_valid`. The shipped OpenPose 2D is detector output. | S0 (test 7,076 / validation 3,407 rows); HMR 2.0b (test 7,076 / validation 3,407); WHAM (W146B, 9 TEST clips) | Yes: all splits |
| MPI-INF-3DHP test | vislab70 `mpi_inf_3dhp_test` (6.7 GB) | TS1–TS6 image sequences plus `annot_data.mat` | **Measured mocap GT** (17 joints in mm, universal skeleton) | HMR 2.0b on 2,728 historical rows | No. It has no per-segment world-up or rotation reference matched to the field contract and has no S0/WHAM pairs; it was kept out to stay within budget. |
| BEDLAM | vislab70 `bedlam/labels`, `ground_truth` (18 GB) | Labels and SMPL-X GT only; **no rendered images** | Synthetic GT | none | No (no source video) |
| AMASS | vislab70 `amass/raw` (18 GB) and prepared sets | Motion only, no video | Mocap-fitted SMPL-H | none | No (no source video) |
| Historical prediction caches | vislab70 `/ssd/nd/animcv-w146b.BUyoeMHV/historical-inputs` | W97 bank (21,817 rows), `hmr_pred_full.npz`, S0 test/validation | — | — | Yes; hash-pinned (`hmr` `fc5d3305…`, `s0_test` `4357c7bd…`, bank `6fe13cdc…`/`909090f7…`); S0 validation recorded |
| Historical failed outputs | W144 S0 Action A events; W146B false-rotation events | Unreferenced (S1) or aggregate only | S1 has **no 3D reference** | — | Not used as supervised samples; **S1 is not a GT sample** |
| Synthetic controls | — | None suitable with source video | — | — | W147 generated its own controlled perturbations (C) of the 3DPW reference |

**Rights.**
- **3DPW:** the license grants use "for the sole purpose of performing non-commercial scientific research" and forbids reproduction, modification or third-party availability without MPG permission. It does **not** distinguish evaluation from training and does not mention ML training. AnimCV historically trained S0 on the 3DPW train split.
- **How W147 used 3DPW:** the pilot was run on that research-use grant. The adapter, crops and renders stay on private lab servers and in the git-ignored `user_eval`, and nothing derived from 3DPW is committed. **Whether training falls within the grant is the agent's reading and needs the licensee's confirmation before any reuse of the adapter.**
- **Qwen3-VL-8B-Instruct:** Apache-2.0.
- **No restricted asset was added to the repository.**

## 2. Paired reference/prediction population

The splits were fixed per official 3DPW sequence **before** any derived sample was built (builder seed 147).

| Split | Role | Sequences | Segments | Items |
|---|---|---|---|---|
| TRAIN | adaptation only | 24 official train | 221 | 1,157 |
| VAL_ADAPT | adaptation only (adds actual S0 vs HMR 2.0b pairs) | 6 validation (seeded) | 81 | 537 |
| VAL_CHECK | validation reporting only | other 6 validation | 76 | 510 evaluated |
| TEST | held-out only | the 9 preserved W146B clips | 104 | 2,280 |

- **Segments:** a segment has 6 panels 15 native frames apart, spanning 2.5 s. Fifteen is a common multiple of the historical bank strides (TEST 5, VALIDATION 3), so every TEST and VAL panel is an exact historical prediction row.
- **Sample types:**
  - **A:** the source strip with reference relations.
  - **B:** actual S0/HMR 2.0b/WHAM hypotheses. There are 229 TEST pair families; 91 are determined and 138 are marked UNDETERMINED by the reference. On TEST, 74 segments have all three models.
  - **C:** controlled perturbations: depth reflection, ±60° yaw, left/right label swap, time reversal, turn-freeze and ±8° yaw.
  - **D:** the most similar other-sequence motion from the same split, with visible distance ≥ 0.12 m.
  - **E:** genuine turns of ≥ 45° (18 TEST segments). These are always paired with a turn-freeze alternative, so a real turn must be preferred to a smooth no-turn motion.
  - **F:** ±8° yaw pairs, undetermined real pairs and undetermined field labels.
- **Real-pair label rule:** one candidate is better only if its visible pelvis-frame error is lower by at least 5° **and** its visible MPJPE is lower by at least 15 mm; otherwise the pair is UNDETERMINED.
- **Determined TEST winners:** WHAM 63, HMR 27, S0 1. S0 is therefore *not* negative by fiat. It loses on the reference measures in all but one case.
- **Order balance:** across splits, X targets equal Y targets exactly.

## 3. Capability and label contracts

All answers are one strict JSON object. Every field allows `UNDETERMINED`, and anything that is not exact JSON is scored INVALID (counted wrong, never repaired). Labels are computed in a gravity-levelled camera frame: the camera's world-up rotated to +Z, the same rotation for every candidate of a sample.

| Field (capability) | Time | Rule |
|---|---|---|
| `left_hand_side` (1 anatomical identity) | panel 3 | left − right wrist image-x: ≥ +0.10 m → IMAGE_RIGHT, ≤ −0.10 m → IMAGE_LEFT |
| `closer_hand` (2 relative depth) | panel 3 | wrist depth difference ≥ 0.10 m |
| `facing` (3 orientation) | panel 3 | pelvis forward: ±30° toward, ≥ 150° away, 60–120° side |
| `trunk` (3 tilt) | panel 3 | pelvis→thorax vs up: ≤ 15° UPRIGHT, ≥ 35° BENT |
| `turn` (5 temporal) | panels 1→6 | pelvis heading change ≥ 45° left/right, ≤ 15° NO_TURN |
| `twist` (4 ownership) | panels 1→6 | whole-body vs torso-only rotation (40/15/20/10° rules) |
| `match` (6 correspondence, 7 uncertainty) | panels 1→6 | which candidate matches the source; UNDETERMINED when the reference cannot separate them |

The tasks are general 3DPW motions: walking, sitting, stairs, running, shopping, packing and so on. No task was built around Kettlebell Press.

## 4. Split and leakage controls

The following were tested; all 18 dataset and unit tests pass on vislab70 against the built dataset.
- **One split per sequence**, with the TEST population restricted to the W146B clips.
- **Split-local donors:** every donor comes from the same split as its target.
- **No shared images:** no image file is shared across splits, and no TRAIN or VAL_ADAPT item references a TEST image.
- **Opaque names:** image names are random 16-hex strings, and prompts contain no model, source, dataset or sequence identity.
- **Order randomization:** every pair appears in both orders, and the primary order is seeded at 50%.
- **Labels reproducible:** labels re-derive exactly from the stored geometry.
- **Panel frames** are exact 15-frame grids.
- **Identity pins:** historical input hashes and the W146B population hash (`533895c9…`) are verified by the builder, which STOPs on a mismatch.

**Fingerprint check (geometry probe, leave-one-sequence-out):**
- **Predictions vs reference:** the visible template skeletons of predictions cannot be told from the reference (S0 54%, HMR 51%, WHAM 53% vs 50%).
- **S0 vs HMR 2.0b:** these can be told apart at 67% (majority 51%), a weak fingerprint.
- **Fixed source preference:** WHAM > HMR > S0 alone would score 95.6% on determined real pairs. Every real-pair result below is reported against that baseline.

## 5. Representation feasibility results

- **Representations, chosen beforehand:**
  - **R1 render:** 6 columns × 2 rows. The top row is an orthographic camera view; the bottom row is a top view enlarged 1.8×, with a camera marker. Left side red, right side blue, a chest-facing tick, a fixed template skeleton, and spine/neck/head hidden.
  - **R2 numeric:** integer centimetres of the same 14 template joints per panel.
- **Information removed before the VLM sees it:**
  - root translation
  - bone lengths
  - spine/neck/head articulation
  - native-rate timing (only 6 samples per 2.5 s)
  - depth in the camera row (depth is visible only in the top view)
- **Label preservation:** template normalisation keeps the reference labels for 90–97% of segments (trunk 0.90, the others 0.95–0.97).
- **Single-candidate cues (probe, no source):**
  - L/R swap detectable at 77%, depth reflection at 72%: these are candidate-only shortcuts.
  - Yaw, reverse and turn-freeze sit at 50–58%.
- **Known-geometry controls (F):** the frozen model read *neither* representation. Answers on the reference render were essentially constant: IMAGE_LEFT 94/94, AWAY 83/84, BENT 90/90, TURN_RIGHT 88/88. On the numeric representation, `closer_hand` was RIGHT 75/75 and `twist` was TORSO_ONLY 67/67. The only field above chance on the reference render was `closer_hand` (balanced accuracy 0.68).

| Field: balanced accuracy, TEST frozen | A source video | F render | F numeric | chance |
|---|---|---|---|---|
| left_hand_side | 0.38 | 0.50 | 0.52 | 0.50 |
| closer_hand | 0.48 | 0.68 | 0.50 | 0.50 |
| facing | 0.44 | 0.27 | 0.26 | 0.25 |
| trunk | **0.85** [0.76, 0.92] | 0.50 | 0.61 | 0.50 |
| turn | 0.31 | 0.33 | 0.44 | 0.33 |
| twist | 0.11 | 0.33 | 0.33 | 0.33 |

Failures here combine information that the representation removes or makes hard to read (depth only in the top view) with information that is available but not used: the numeric coordinates fully determine every field. The constant answers point to a readout or coordinate-understanding failure, not to missing information.

## 6. Selected VLM and actual inference configuration

**Model and runtime**
- **Model:** `Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` (Apache-2.0). It was the only already-available authorized multi-image VLM with a validated local path (W67/W68/W92), and no other model was run.
- **Runtime:** image `animcv-qwen3vl:cu124` (torch 2.4.1+cu124, transformers 4.57.6, bitsandbytes 0.45.5) on the LabServer63 RTX 3080 Ti.
- **Quantization and decoding:** NF4 4-bit with bf16 compute and no double quantization; greedy decoding, batch 4, left padding, `HF_HUB_OFFLINE=1`.
- **Weights:** the pretrained weights are loaded unchanged, so this is genuine pretrained inference.

**Inputs and output**
- **Images:** a 1152×192 source strip and 960×320 renders, fed at their stored size. Prompt length is about 1,070 tokens for a source + 2-candidate pair.
- **Output:** `max_new_tokens` 16 (pair) or 112 (fields).
- **Contract:** frozen in the declaration (sha `b9745521…`) before Stage 1. Stage 0 looked only at latency, token counts and parse validity on 32 TRAIN/VAL_CHECK items: 32/32 parsed, 0.46 s per pair item, 1.6–2.4 s per fields item, 7.6 GiB peak.

## 7. Frozen VLM evaluation (TEST, 2,280 items, 0 INVALID)

Pair metric: in an *order-consistent* family, the same candidate is chosen in both orders.
- **Uniform random answering:** 0.25.
- **A fixed-position policy:** 0.
- **A consistent but source-blind chooser:** 0.50 in expectation.

| Family set (C = source + candidates) | Families (determined) | Order-consistent accuracy | X-answer rate | Inconsistent |
|---|---|---|---|---|
| All synthetic (C+D kinds) | 208 (182) | **0.055** [0.00, 0.14] | 0.06 | 0.91 |
| alt_motion | 104 | 0.077 | 0.04 | 0.91 |
| depth_flip / yaw60 / lr_swap / reverse | 19 / 17 / 20 / 6 | 0.00 / 0.00 / 0.05 / 0.00 | ≤ 0.14 | ≥ 0.88 |
| turn_freeze (E, genuine turns) | 16 | 0.063 | 0.08 | 0.83 |
| real S0/HMR/WHAM | 229 (91) | 0.011 [0.00, 0.05] | 0.02 | 0.98 |

- **UNDETERMINED:** never answered (abstention 0% on 16 tiny-yaw and 138 undetermined real families).
- **Per sequence:** order-consistent accuracy was 0.00 in 6 of 9 sequences, and at most 0.46 (flat_packBags_00).
- **Validation:** VAL_CHECK showed the same pattern (synthetic 0.18, real 0.00).

## 8. Source and geometry dependence

**Frozen model (TEST)**
- **Candidate-only (B), plausibility prompt:** synthetic order-consistent 0.18, *higher* than with the source (C: 0.055). Paired C − B = −0.12 [−0.24, +0.02]. Adding the video did not help, and the position bias was even stronger with three images.
- **Source swap (D, donor video, same candidates):** only 2 donor-consistent decisions out of 104.
- **Cross-tab, same pair under its own vs the donor source:** 1 tracked the source, 4 kept the same candidate, 99 were undecided.

**Adapted model (TEST)**
- **C vs B:** C = 0.297 vs B = 0.071, paired C − B = +0.23 [+0.09, +0.39]. The B prompt asks a *plausibility* question the pilot never trained on, and its position bias stayed (X rate 0.06). So C − B mixes source use with prompt-format learning.
- **Source-swap cross-tab (alt_motion):**

| Decision under own source vs donor source | Count |
|---|---|
| Tracks the source (own → donor) | **5** |
| Same candidate under both sources | **53** (26 own, 27 donor) |
| Anti-source | 1 |
| Not decided in both | 45 |

The adapted alt_motion accuracy was 0.38 with the true source and 0.40 with the swapped source; both are below the 0.50 expected from a consistent source-blind chooser. Its order-consistent decisions therefore depend mainly on candidate geometry, not on the source video. Geometry dependence does exist: the adapted model abstains on 87.5% of ±8° yaw pairs and 81% of undetermined synthetic families, which shows a sensitivity to visible candidate similarity.

## 9. Conditional adaptation eligibility

| Condition | Status |
|---|---|
| Suitable authorized training data | 3DPW train + VAL_ADAPT under the non-commercial research grant; training not explicitly addressed (§1), so licensee confirmation is pending |
| Train/evaluation isolation | Established and tested (§4) |
| Label reliability | Rule-derived from the fitted SMPL reference, reproducible; undetermined cases kept |
| Reproducible frozen baseline | Complete: 2,790 frozen responses hashed |
| Budget | Fits (§15) |

**Frozen pilot plan** (declaration):
- **Objective:** answer-token cross-entropy on pair decisions and source fields, `UNDETERMINED` included.
- **LoRA:** rank 16, α 32, dropout 0.05, on q/v projections of all 36 language layers. That is 7,667,712 trainable parameters; vision tower and merger frozen.
- **Optimizer and schedule:** AdamW, lr 1e-4, warmup 10, linear decay; 250 steps × grad-accum 4 = 1,000 samples, under 1 epoch of 1,694 items.
- **Ceiling and checkpoint:** 1,500 s ceiling; seed 147; final checkpoint (no selection).

## 10. Adaptation results

**Training**
- **Completion:** the schedule finished: 250 steps in 1,142 s, 8.9 GiB peak.
- **Answer-token loss:** 0.195 at step 1, then 0.123 (step 25), 0.085 (100), 0.077 (250).

**Held-out TEST, identical items**

| | Frozen | Adapted |
|---|---|---|
| Synthetic C order-consistent accuracy | 0.055 | **0.297** [0.17, 0.46] |
| Paired gain | | **+0.24** [+0.13, +0.38] |
| X-answer rate (C) | 0.06 | 0.39 |
| Inconsistent families (C) | 0.91 | 0.39 |
| Abstention on undetermined synthetic | 0.00 | 0.81 |
| turn_freeze (E) | 0.06 | 0.25 |
| alt_motion on E segments | 0.06 | 0.78 |
| Real pairs, order-consistent accuracy (91 determined) | 0.011 | 0.088 [0.01, 0.17] |
| Real pairs, wrong decisions | 0 | **35** (vs 8 correct) |
| Real pairs vs source-preference baseline | 0.956 | 0.956 |

**Per perturbation kind (adapted, C):** alt_motion 0.38, reverse 0.33, turn_freeze 0.25, yaw60 0.18, depth_flip 0.16, lr_swap 0.15. The relations a monocular source should decide (depth reflection, left/right identity, yaw) gained least.

**Field relations from the source (balanced accuracy, frozen → adapted)**

| Field | Frozen | Adapted |
|---|---|---|
| left_hand_side | 0.38 | 0.53 |
| closer_hand | 0.48 | 0.52 |
| facing | 0.44 | 0.50 |
| trunk | 0.85 | 0.85 |
| turn | 0.31 | 0.46 |
| twist | 0.11 | 0.34 |

No field degraded. Some became less biased, but none passed the grounding threshold after adaptation (trunk's interval widened to [0.58, 1.00]).

**Known-geometry controls after adaptation:** still near-constant on the render and numeric conditions, which the pilot did not train on.

**Validation (VAL_CHECK):** synthetic C rose from 0.18 to 0.52. The in-distribution gain is larger than the held-out TEST gain.

**Real pairs per part:** adapted decisions agreed with the better-pelvis candidate in 24% of 50 decisions and the better-articulation candidate in 18% of 60.

**Declared H3 gate:** gain ≥ 0.10 with CI > 0 ✔; adapted C − B ≥ 0.15 ✔; adapted swap consistency ≥ frozen (0.128 vs 0.125) ✔; no field drop > 0.10 ✔ → **SUPPORTED**. The swap condition is met only nominally. The swap cross-tab (§8) is the more direct test of the required source dependence, and it does not support it.

## 11. Reconstruction-hypothesis selection utility (74 TEST segments, 9 sequences, all three hypotheses)

Per segment, each selector picks one hypothesis for the whole 2.5 s window. Errors use the independent W146B measures over every historical row in the window.

| Selector | Pelvis ° | Thorax ° | MPJPE mm | Δ pelvis vs WHAM [CI95] | Picks (S0/HMR/WHAM) | Improved / regressed vs WHAM |
|---|---|---|---|---|---|---|
| Fixed WHAM | 8.80 | 8.03 | 52.5 | — | 0/0/74 | — |
| Geometry-only (smoothness) | 9.19 | 8.59 | 58.2 | +0.39 [−0.24, 1.17] | 0/17/57 | 5 / 12 |
| Frozen VLM (Copeland) | 9.18 | 8.09 | 53.3 | +0.38 [0.00, 1.32] | 1/2/71 (71 tie → WHAM) | 0 / 3 |
| Frozen VLM, candidate-only | 9.61 | 8.61 | 57.1 | +0.80 [−0.04, 1.54] | 6/5/63 | 3 / 8 |
| Adapted VLM | 18.33 | 12.65 | 79.3 | **+9.52** [3.95, 14.91] | 32/3/39 | 2 / 33 |
| Adapted VLM, candidate-only | 9.07 | 8.50 | 55.5 | +0.27 [0.03, 0.55] | 3/1/70 | 1 / 3 |
| Random (seeded draw) | 18.52 | 13.29 | 81.0 | +9.72 | 29/21/24 | 6 / 44 |
| Random (expectation) | 16.19 | 11.67 | 77.3 | — | — | — |

**H4 verdicts:**
- **Frozen: PARTIAL**, by the declared rule (better than the random expectation). This comes **entirely** from the WHAM tie-fallback in 71 of 74 segments. The VLM's own non-WHAM picks only regressed.
- **Adapted: NOT SUPPORTED.** It preferred S0 over WHAM in 32 segments, and its selection was no better than random.

## 12. Oracle recoverability ceiling

The evaluation-only oracle never entered any selector (tested).
- **Pelvis oracle:** 7.96°, a gain of **0.84°** [0.18, 1.54] over WHAM in 21 of 74 segments. MPJPE rose 6.5 mm.
- **MPJPE oracle:** 50.5 mm, a gain of **2.0 mm**.
- **Large gains are rare:** only **3** segments have a hypothesis ≥ 5° better than WHAM in pelvis error, and **0** are better by both ≥ 5° and ≥ 15 mm.
- **Implication:** with S0, HMR 2.0b and WHAM as the only hypotheses, even perfect selection gains little over fixed WHAM. No VLM selector approached the oracle (oracle-pick agreement: frozen 0.68, which is mostly WHAM fallback; adapted 0.41).

## 13. Demonstrated strengths and limitations

**Strengths**
- The frozen model reads coarse trunk posture from video (0.85 balanced accuracy).
- Its last-token states at layer 24 linearly encode image-side left/right hand position: 84% probe accuracy vs 63% majority, leave-one-clip-out. Its own readout was 39%.
- The pipeline is deterministic, strictly parsed and fully reproducible: 0 INVALID outputs in 5,580 evaluated answers.
- A 19-minute LoRA pilot changed decision behaviour substantially: lower position bias, learned abstention on near-identical candidates, and better order consistency.

**Limitations**
- **H2 failures (frozen):** no source-conditioned 3D discrimination, including on the relations a monocular source fixes (left/right, yaw, reversal) and on genuine turns.
- **Known-geometry controls fail:** the model does not interpret the skeleton render or numeric coordinates even when they fully determine the answer.
- **Adapted decisions ignore the source:** they track the video in only 5 of 59 decided alt_motion swap pairs.
- **Real hypotheses:** the adapted model ranks them systematically worse.
- **Probes:** they found no linearly recoverable "which candidate matches" signal (C pairs 0.42–0.49 frozen and 0.48–0.50 adapted, vs 0.50).
- **Statistics:** TEST has only 9 sequences, so cluster intervals are wide.

## 14. Alternative explanations

- **Representation, not capability:** the render hides depth in the camera row and gives only 6 samples per 2.5 s. *Against:* the numeric condition carries full 3D coordinates and failed equally. The reference-render control fails even for facing and trunk, which the camera row shows directly. → a readout and coordinate-understanding failure is at least as likely as information loss.
- **Prompt and format, not 3D:** the dominant frozen failure is positional (Y-preference), and the pilot's main effect was to remove it. Part of the H3 gain is therefore format or calibration learning, and the source-swap control shows it is not grounding.
- **Learning budget:** 1,000 samples under one epoch, LoRA only on q/v, with frozen vision. A weak source-dependence result is consistent with insufficient training, an unsuitable objective, or the frozen visual representation. **This pilot does not establish architectural impossibility.**
- **Label noise:** labels come from the fitted SMPL reference (not measured GT) through thresholds. Template normalisation keeps 90–97% of labels, and borderline cases are UNDETERMINED.
- **Real-pair asymmetry:** WHAM wins 63 of 91 determined pairs. A fingerprint-style shortcut would score high, but none of the VLM conditions exploited one (all far below 0.956).
- **Domain:** TEST contains walking-heavy downtown sequences; TRAIN contains courtyard/outdoor sequences. The VAL_CHECK gain (0.52) exceeds the TEST gain (0.30), so part of the adaptation may be domain-specific.
- **Not established:** whether the layer-24 left/right probe signal reflects grounded anatomy or image-side heuristics.

## 15. Tests, resource use and reproducibility

**Tests**
- `tests/test_w147_capability.py` has 19 tests: 18 passed on vislab70 with `W147_DATASET`, plus the baseline-preservation test passed locally.
- **Coverage:** coordinate semantics; label rules (frontal, away, side, turn direction, torso-only twist, bent trunk); levelling; perturbation semantics; template normalisation; render and numeric correctness; prompt identity-freedom; strict parsing; position-free family accounting; Copeland ties and abstention; oracle/selector separation (including an AST check that inference never touches targets or metrics); ridge probe; split isolation; frame correspondence; opaque naming; order balance; label reproduction from stored geometry; W146B evidence hashes; no imports of reconstruction, Generator or Production code.

**GPU time (LabServer63 RTX 3080 Ti, ceiling 7,200 s)**

| Stage | Wall time |
|---|---|
| Stage 0 | ≈ 150 s |
| Frozen evaluation | 1,850 s |
| Pilot training | 1,175 s |
| Adapted evaluation | 1,903 s |
| **Total** | **≈ 5,078 s (85 min)** |

- No unrelated job was touched, and no paid compute was used. The vislab70 3080 Ti was used only for CPU dataset building.

**Storage and artifacts**
- **Scratch:** vislab70 `/ssd/nd/animcv-w147` 310 MB; LabServer63 `/home/nd/animcv-w147` 475 MB (dataset, responses, probe states, 30.7 MB adapter).
- **Local (ignored):** `result/w147`.
- **Downloads:** none of models or datasets.

**Reproduce**
1. `w147_build.py` on vislab70 → manifest `bd9afc15…`, geometry `8e6ef703…`.
2. `w147_vlm.py infer|train` in the pinned image.
3. `w147_analyze.py` and `w147_representation.py`.

**Recorded identities:** the response, probe and declaration hashes are in the evidence JSON.

**Review material:** example sheets (positive, negative and ambiguous) are in the git-ignored `user_eval/W147_motion_vlm/`.

## 16. Separate H1 / H2 / H3 / H4 judgments

- **H1 — Visual Motion Grounding: PARTIAL (weak).**
  - **Recovered:** trunk tilt from the source video.
  - **Not recovered in the model's own decisions:** left/right identity, relative hand depth, facing, turn and twist.
  - **Probe:** some left/right image-side information is linearly present in the hidden state.
  - **Reading:** information is present in the learned representation but unused by the readout, for at least one relation.
- **H2 — Cross-modal Motion Discrimination: NOT SUPPORTED.**
  - **Frozen behaviour:** the model did not discriminate source-consistent 3D motion from plausible alternatives in any perturbation family, on genuine turns, or on actual reconstruction hypotheses.
  - **Cause:** order dependence dominated, and the source swap had no effect.
- **H3 — Adaptation Feasibility: SUPPORTED by the declared gate; source-grounded improvement NOT demonstrated.**
  - **Shown:** targeted supervision with the existing representation changed decisions measurably on held-out sequences: order consistency, abstention, and a +0.24 accuracy gain.
  - **Not shown:** the counterfactual source-swap shows the adapted decisions mostly do not follow the video. The required evidence that the improvement depends on the source is therefore not met in substance.
  - **Scope:** a single short pilot; this result is not evidence of impossibility.
- **H4 — Practical Prior Potential: NOT SUPPORTED.**
  - **Decisions:** no VLM decision improved hypothesis selection over fixed WHAM. The frozen model's PARTIAL rating is a WHAM-fallback artefact, and the adapted model regressed by 9.5°.
  - **Ceiling:** the candidate set {S0, HMR 2.0b, WHAM} offers an oracle ceiling of only 0.84° and 2.0 mm over fixed WHAM, which bounds what any selector could achieve here.

**Evidence that decides the open questions.** Grounding is the weak point, and the swap cross-tab is the direct measure of it:
- The frozen model shows no grounded readout on the controls where the information is fully provided (F render and numeric) or where the source alone decides the relation (A).
- The adapted model's gain is not source-dependent (D swap cross-tab).
- The candidate set has little headroom (oracle).
- A linear left/right signal exists in the hidden states without a matching readout (probe).
