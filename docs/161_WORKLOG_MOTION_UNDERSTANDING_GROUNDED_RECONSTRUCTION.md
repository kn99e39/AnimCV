# Worklog — Motion Understanding and Semantics-grounded Motion Reconstruction (2026-12-25)

Batch 161 ran on branch `Dual_Stage_Generator` (local commits, no push).

**Constraints kept:**
- No branch, worktree, history-rewrite or push operation. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py`, `third_party/mmpose/`, production code in `src/`, the BaseRig asset and earlier declarations were not edited.
- 3DPW TEST was used for evaluation only. Trained weights and 3DPW-derived data stay private (vislab70 `/ssd/nd/animcv-w161`, local `result/w161/` and `user_eval/`). Only aggregates are committed.
- Label definitions, thresholds, strata, endpoints and decision rules were not changed after any TEST output.

**Compute (human choice):** vislab70 RTX 3080 Ti only, plus CPU on that server and locally.

## Summary

**Question.** Can a learned model understand the spatial and temporal relations of a motion in video, and use that to reconstruct a more faithful, animation-ready motion than WHAM?

**What was built.** A 6-block spatio-temporal transformer (RGM) corrects WHAM. It receives video evidence for the selected person (35 body, face and hand keypoints, mask and depth) and predicts which hand-body relations are active. Three arms separate the causes:

| arm | video evidence | predicted relations fed back |
|---|---|---|
| M0 | no | no |
| NOR | yes | no |
| FULL | yes | yes |

Each arm was trained with 3 seeds. TEST was run once. The primary stratum, TEST_U, has 13 sequences not used in the design.

**Result: the central claim is not supported.**
- **Hand error on all frames is worse than WHAM:** FULL − WHAM +1.63 cm [0.95, 2.58].
- **On relation-active frames it is slightly better:** −0.65 cm [−1.35, −0.04]. The arm without video, M0, does at least as well (−0.92 [−1.94, 0.23]).
- **Video evidence did not help:** NOR − M0 is +0.55 cm [0.30, 0.79] on all frames and +0.09 [−0.29, 0.48] on active frames.
- **Feeding relations did not help:** FULL − NOR is +0.18 cm [−0.37, 0.62] on active frames.
- **On the real rig,** the full path lowers the relation deviation by 6.5 percentage points of arm length on TEST_U, which meets the declared rule. The arm without video gives the same gain (−6.7), and the gain does not appear on the 11 inspected sequences (+0.35 [−1.84, 2.79]).

What improved comes from a learned motion prior, not from understanding the video.

| hypothesis | status |
|---|---|
| H_A subject grounding | Partially Supported |
| H_B relations | Not Supported |
| H_C temporal | Partially Supported (motion prior only) |
| H_D relation interface | Partially Supported (capped by declaration) |
| H_E causal utility | Not Supported |
| H_F animation on the rig | Supported by the declared TEST_U rule; not attributable to video |

## A. Architecture

**Data flow**
1. **WHAM** (unchanged) runs on full sequences; all tracks are kept.
2. **Subject.** SAM 2.1 follows the person from one box at the first valid frame. Each frame takes the WHAM track whose keypoints lie inside that mask; the result is "WHAM-stitched". The box comes from the GT projection and simulates one user click.
3. **Evidence.** DWPose-l whole-body keypoints reduced to 35 (body 17, feet 6, face 6, three per hand), each with box-relative position, camera ray, score, in-mask flag, near-other-person flag, Depth Anything V2 sample and presence flag.
4. **RGM.** 24 joint tokens (WHAM rotation, position, availability) and 35 evidence tokens per frame; 96-frame windows at 30 fps; width 256; spatial and temporal attention alternate.
5. **Relation head.** For each hand and seven references (face, head, neck, own shoulder, other shoulder, chest, other hand): active probability, and phase (none, approach, hold, release).
6. **Second pass (FULL only).** The predicted relations are added to the arm and hand tokens, and the same trunk runs again.
7. **Output.** Residual rotations on WHAM with WHAM's bone lengths, then the unchanged W159 transfer (A0) and W160 relation solver. A1L uses the predicted relation probabilities as solver weights.

**Rationale**
- A failure census on the 12 W159 clips showed that WHAM's hand errors are almost all in the arm chain: depth-axis errors, undetected wrists, a second person, and missing tracks.
- In W147–W156, frozen and fine-tuned VLMs did not give reliable 3D relations. The design therefore uses pixel-aligned geometric evidence and explicit relation labels.
- M0, NOR and FULL share architecture, data and losses, so each contrast isolates one information source.

**Relation labels.** Computed from GT meshes: distance under 3 cm for at least 3 frames, or under 10 cm for at least 0.3 s at low relative speed. They are a kinematic proxy, not intent, and there is no finger, clothing or object contact.

## B. Learning

**Data**

| set | content | use |
|---|---|---|
| AMASS (11 subsets) | 66,769 windows, synthetic evidence and synthetic WHAM errors | pretraining, half of each fine-tuning batch |
| 3DPW TRAIN | 24 sequences, real evidence, synthetic WHAM errors | fine-tuning, a quarter |
| 3DPW VAL_FIT | 8 sequences, real evidence and real WHAM output | error bank; fine-tuning, a quarter |
| 3DPW VAL_SELECT | 3 sequences | dry run of the evaluation code |
| 3DPW TEST_U / TEST_I | 13 uninspected / 11 inspected sequences | one evaluation |

**Losses.** Rotation, joint and landmark position, velocity, relation (focal), phase, hand position relative to the active reference, visibility, and uncertainty.

**Scale and convergence**
- Per run: 2,087 pretraining steps (batch 64) and 6,000 fine-tuning steps (batch 32). 9 runs, no failure; the final checkpoint is always used.
- Pretraining loss fell from about 2.9–4.4 to 1.1–1.5. Fine-tuning ended at 0.86–1.13. The pilot below shows that pretraining had not converged at this length.
- **Length pilot (amendments A4 and A5, before TEST).** VAL_SELECT and synthetic diagnosis showed that the evidence arms hardly used their evidence. NOR seed 0 was therefore pretrained for 10,000 more steps, with a criterion fixed beforehand: removing the evidence must raise the hand error by at least 2.0 cm on synthetic holdout.

| additional steps | 0 | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 |
|---|---|---|---|---|---|---|
| gain from evidence (cm) | −0.11 | 0.04 | 0.38 | 0.55 | 0.60 | 0.57 [0.40, 0.76] |

The criterion was not met, so nothing was retrained and TEST used the original weights. More steps lowered the synthetic hand error (12.2 cm at 2,000 steps, 9.1 cm at 10,000), but hardly through the evidence.

**GPU time (RTX 3080 Ti):** WHAM 3.6 h; training 14.4 h; pilot 2.4 h; TEST inference 7 min. Segmentation, keypoints and depth took about 4.5 h by file times. Rendering: 19 min for 218 Blender jobs (52,212 frames).

## C. Capability evidence

All intervals are 95 % sequence-bootstrap intervals with 10,000 resamples.

**Checks before training** (all declared gates passed)

| gate | result |
|---|---|
| association identity accuracy, VAL | 0.9995 |
| association coverage vs longest track | 0.9330 vs 0.9312 (thin margin) |
| nose / hand-centre 2D error (box scale) | 0.022 / 0.067 |
| depth sign accuracy (where WHAM is wrong) | 0.75 (0.83) |
| label precision by the agent's viewing, TRAIN/VAL | 0.90 |
| the same on TEST_U (descriptive) | 0.70 |
| synthetic vs real evidence, classifier AUC (descriptive) | 0.97, clearly distinguishable |

**Subject grounding** (13 two-actor sequences)
- The evidence belongs to the right person on 96.3 % of GT-valid frames. WHAM's longest track gives 33.1 % and WHAM-stitched 87.8 %.
- When the prompt names the other person, the output is closer to that person on 93.7 % of frames.
- On frames where the two people overlap, the hand error is higher than WHAM with GT association: 16.9 vs 13.0 cm, +3.87 [1.11, 7.62].
- The right person is therefore found, but not better reconstructed. The coverage gain comes from the mask tracker and detector, not from the trained model.

**Spatial relations** (macro average precision, nine classes with enough support)

| NOR | M0 | label rule on FULL output | FULL | label rule on WHAM |
|---|---|---|---|---|
| 0.645 | 0.614 | 0.577 | 0.568 | 0.549 |

- FULL − M0 is −0.046 [−0.074, 0.059]; FULL − rule on WHAM is +0.019 [−0.055, 0.121]; FULL − NOR is −0.077 [−0.142, −0.005].
- Face and head relations of the left hand are detected well (0.90 and 0.95), equally well by M0 (0.91 and 0.93). WHAM's pose already contains that information.
- Under the strict and loose label variants, FULL is again not better than M0 (−0.025 and −0.054).
- Event F1 is 0.23 for FULL, 0.26 for NOR and 0.23 for M0.
- Pose-matched pairs with different labels: only 112 pairs from few sequences. FULL does not beat M0 consistently.

**Temporal** (artificial gaps; hand error inside the gap, cm)

| gap | interpolation | M0 | FULL | FULL − interpolation | FULL − M0 |
|---|---|---|---|---|---|
| 15 frames | 16.6 | 15.0 | 15.2 | −1.45 [−3.56, 0.78] | +0.15 [−0.52, 0.92] |
| 45 frames | 20.8 | 18.0 | 18.0 | −2.82 [−4.92, −0.99] | −0.07 [−0.52, 0.48] |
| 90 frames | 24.4 | 21.6 | 22.2 | −2.24 [−4.49, 0.12] | +0.60 [−0.18, 1.27] |

- At the end of the gaps FULL beats interpolation by 6.4, 8.4 and 15.6 cm (all intervals below zero). M0 matches it.
- Approach and release phases inside gaps are practically never recovered (accuracy 0–2 %).
- Only 3–5 sequences contain still gaps of 15 or 45 frames, and none of 90 frames, so the still / moving split is weak.
- Synthetic pairs with the same start and different continuations (128 pairs): with WHAM removed after the prefix, evidence lowers the joint error slightly (NOR − M0 −0.62 cm). Only 2 real pairs exist, too few to judge.

**Relation input as a control interface** (evidence fixed)

| relation input | hand-to-reference distance | note |
|---|---|---|
| GT relations | −2.47 cm [−3.99, −1.15] | expected direction; hand error −0.69 [−1.27, −0.02] |
| relations of another window | +0.64 cm [0.40, 0.92] | expected direction |
| zero | −1.16 cm [−1.82, −0.58] | opposite to expectation |

Non-arm joints change by at most 0.45°. This shows an interface, not semantic understanding.

**Not established:** intent, object or strap contact, fingers, language, and any relation outside the 14 hand classes.

## D. Reconstruction utility

**Hand-centre error in the chest frame, TEST_U, same frames (cm)**

| frames | WHAM-stitched | M0 | NOR | FULL | FULL − WHAM |
|---|---|---|---|---|---|
| all (13 sequences, 14,126 frames) | 10.48 | 11.75 | 12.26 | 12.10 | +1.63 [0.95, 2.58] |
| relation-active (8 sequences, 839 frames) | 10.59 | 9.68 | 9.78 | 9.95 | −0.65 [−1.35, −0.04] |

- All three seeds agree in sign for both contrasts.
- TEST_I (inspected): +1.48 [0.96, 1.95] on all frames and +0.47 [−0.19, 1.12] on active frames.
- The 12 W159 clips at 6 fps, wrist error: HMR 2.0b 11.7 cm, + W158-B 11.7, WHAM 8.6, FULL 9.7. The new model beats HMR 2.0b but not WHAM.

**A correct input is not preserved.** With GT motion and clean evidence the model still moves the hand by 5.8 cm (criterion: below 2 cm). The correction is as large on good inputs (6.6 cm) as on bad ones (6.3 cm), and its correlation with the actual input error is 0.10.

**Large WHAM errors by cause (hand error, cm)**

| cause | sequences | interpolated WHAM | FULL | FULL with GT initial pose |
|---|---|---|---|---|
| depth axis | 11 | 29.2 | 30.9 | 8.8 |
| wrist undetected | 5 | 36.2 | 36.2 | 8.2 |
| second person overlaps | 3 | 36.0 | 38.1 | 9.8 |
| relation missed | 5 | 30.1 | 28.7 | 10.8 |
| missing track | 3 | 38.3 | 40.5 | 6.9 |

No category improves reliably. The size of WHAM's error decides the result.

**On the real BaseRig** (relation deviation from GT on GT-active frames, % of arm length)

| | WHAM A0 | WHAM A1 | FULL A0 | FULL A1L | GT A0 | GT A1 |
|---|---|---|---|---|---|---|
| TEST_U (7 sequences, 248 frames) | 27.7 | 26.1 | 24.6 | 21.2 | 12.3 | 1.9 |
| TEST_I (8 sequences) | 19.2 | 18.2 | 20.7 | 19.6 | 13.4 | 2.8 |

A0 is rotation transfer, A1 the W160 proximity relations, A1L the learned relation weights.

- FULL A1L − WHAM A0: −6.46 points [−9.04, −3.86] on TEST_U, all seeds negative; +0.35 [−1.84, 2.79] on TEST_I.
- The own-shoulder guard holds (−1.2 points against FULL A0), but only one TEST_U sequence contains such a relation. On four TEST_I sequences it also holds (−1.6).
- **Attribution of the remaining error.** With GT motion the solver leaves 1.9 %. With reconstructed motion 21–28 % remains even when GT relation labels are used as weights. The remaining error is in the reconstruction, not in the rig stage.
- Rig validity: bone lengths, untouched channels and solved residuals are exact to numerical precision in 629 runs. In Blender, all 36 checked FULL actions match the Python bone vectors within 7e-7 m, and three exported FBX files re-import within 2.3e-6 m.

## E. Causal attribution

**Is the video evidence used?** It changes the output, but in the wrong direction or not usefully.
- Replacing it with evidence from another clip, another time or shuffled frames raises the error by 0.6–1.6 cm (active frames) against matched evidence, so the model does react to it.
- Removing it leaves NOR and FULL no worse on active frames, and 0.35–0.45 cm better on all frames.
- The declared residual-gain test cannot support a benefit, because matched evidence gives none.

**Prior or understanding?** On TEST_U, every gain over WHAM also appears in M0, which sees no video: active-frame hand error, gap filling and the rig deviation. On the rig, FULL A1L − M0 A1L is +0.27 points [−0.76, 1.25]. The M0 rig run was added after TEST and is **exploratory**.

**One exception, exploratory.** On frames without a WHAM track, the video arm has a lower wrist error on TEST_I: FULL − M0 is −1.2 cm [−2.8, −0.2] over 9 sequences. Most of it comes from `downtown_bar_00`, where the drinking hand is raised toward the face without any WHAM input (right wrist 11 cm, against 29 cm for M0, in clip k02, seed 0). On TEST_U there is no such effect (+0.6 [−0.8, 1.7], 4 sequences).

**Replacing one component by GT (FULL, all frames, change in cm)**

| initial pose | 2D keypoints | association | relations |
|---|---|---|---|
| −6.50 [−8.51, −4.86] | −1.03 [−1.64, −0.60] | −0.85 [−2.50, 0.01] | −0.28 [−0.58, −0.06] |

**Alternative explanations of the negative result.** None was isolated by a dedicated experiment.
- **Error-size mismatch.** The synthetic initial errors average 16.0 cm, against about 10.5 cm for real WHAM hands. A model trained on larger errors may correct too much. This agrees with the 5.8 cm change of correct input.
- **Evidence is optional during training.** The initial pose already explains most of the loss. The pilot suggests that longer training alone does not change this.
- **Synthetic-to-real gap** in the evidence (AUC 0.97) and real keypoint noise. Clean 2D keypoints recover about 1 cm.
- **Few real WHAM errors** in training: about ten tracks from 8 sequences.

These explanations concern this model and training. The result does not show that video evidence cannot help in general.

## F. Reproducibility

- **Declaration:** `examples/experimental_body_frame/w161_declaration.json`, amendments A1–A5, all written before any TEST output of a trained arm:
  - A1: one corrupt 3DPW VAL sequence excluded.
  - A2: training settings and temporally correlated synthetic noise.
  - A3: evaluation code corrected toward the declared rules after the VAL_SELECT dry run.
  - A4: length pilot. It was chosen after seeing VAL_SELECT results and is a development decision.
  - A5: pilot outcome.
- **Committed evidence:** `examples/experimental_body_frame/w161_result.json` (aggregates, hash-linked to the declaration).
- **Checkpoints (private):** vislab70 `/ssd/nd/animcv-w161/ckpt/`, 18 files with `ckpt_sha256.txt`, verified before TEST. Pilot weights are in `pilot/`.
- **Environment:** Docker `animcv-w161:cu124`; Blender 5.1.0 in `animcv-blender51:w160`.
- **Commands on vislab70** (`drun.sh` runs a script in the container):
  1. `w161_perceive.py`, `w161_assoc.py`, `w161_labels.py`, `w161_data.py`, `w161_synth.py`
  2. `w161_train.py pretrain | finetune`, `w161_evidence_use.py`
  3. `test_run.sh`: `w161_eval.py infer` for 16 conditions, then `metrics`, `endpoints`, `endpoints2`, `endpoints3`, `probes`, `rigexport`
- **Commands locally:** `w161_rig.py run | summary | secondary`; `w161_render.py prep`, Blender jobs on the server, `w161_render.py check | compose`; `w161_evidence.py`.
- **Tests:** `python -m pytest tests/test_w161_core.py tests/test_w161_rig.py` → 28 passed. The W149, W150, W151, W158, W159 and W160 test files → 136 passed.
- **One-off scripts (private, `result/w161/diag/`):** TEST run script, TEST_U window selection, strict / loose labels, per-seed gap values, and the exploratory M0 rig run.
- **Videos:** `user_eval/W161_motion_understanding/` (private). 12 W159/W160 clips and 6 TEST_U windows. The TEST_U windows were chosen from GT relations only, before any TEST metric was read. Seed 0 is shown.

## G. Hypothesis status

| hypothesis | status | deciding evidence |
|---|---|---|
| H_A subject grounding | **Partially Supported** | coverage +63 points over the longest track [56, 71]; swap follow 0.937; overlap error worse by 3.87 cm |
| H_B relations | **Not Supported** | no gain in average precision over M0, WHAM geometry or own geometry |
| H_C temporal | **Partially Supported** | beats interpolation at 45 frames and at gap ends; never beats M0; phases not recovered |
| H_D relation interface | **Partially Supported** (cap) | GT and swapped relations act as expected; zero relations do not |
| H_E causal utility | **Not Supported** | NOR − M0 harmful on all frames; FULL − NOR not different from zero |
| H_F animation | **Supported** (TEST_U rule) | −6.46 points [−9.04, −3.86]; same gain without video; not repeated on TEST_I |

**Not verified, and why**
- Object, strap and finger contact: not present in 3DPW labels.
- Real matched-prefix pairs (2) and own-shoulder relations on TEST_U (1 sequence): too little support.
- Overlap and missing-track categories: 3 sequences each.
- Short-armed subjects: no TEST_U actor falls into the lowest arm-length tertile that was computed.
- People new to WHAM: 3DPW subjects recur across the official splits, and WHAM was trained on 3DPW TRAIN.
- The SAM 2 prompt box cuts the head of some actors.
- Human judgement of the videos is pending.

## Answers to the completion questions

1. **Does the model understand key spatial and temporal relations beyond a set of joints?** Not shown. It detects hand-to-face relations well, but a model without video does so equally well from WHAM's pose. Temporal phases are not recovered.
2. **Does that understanding causally help 3D reconstruction?** No. Neither the video evidence nor the predicted relations lowers the hand error.
3. **What improved for hand position, person confusion, occlusion and missing motion?**
   - Person confusion: the right person's evidence is found on 96 % of frames, through mask tracking.
   - Missing motion: gaps are filled better than by interpolation, through the motion prior.
   - Hand position: 0.65 cm better on relation-active frames, 1.63 cm worse overall.
   - Occlusion by a second person: worse than WHAM with correct association.
4. **Does it give a more faithful animation on the project's rig?** On relation-active TEST_U frames the deviation falls from 27.7 to 21.2 % of arm length. It does not on TEST_I, the hands are worse over all frames, and the gain does not depend on the video.
5. **Does the representation show potential as the core of agentic animation authoring?** Only its interface does: explicit relations can be given to the model and to the rig solver, and correct relations move the hands in the right direction. The understanding needed to infer them from video was not demonstrated.
