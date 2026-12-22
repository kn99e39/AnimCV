# Worklog — Targeted VLM Fine-tuning for Temporal Spatial Understanding (2026-12-22)

Batch 154 ran on branch `Dual_Stage_Generator`.

- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Production code, WHAM, `hmr_native`, HumanMotionState / SMPL-24, the camera pipeline, retargeting/export and W151 `full_chain` were not touched. W147–W153 results and checkpoints were not edited (W153 predictions were read only).
- **Compute:**
  - vislab70 RTX 3080 Ti (device index 1) only, for every GPU job. Total GPU wall time was 5,565 s against a 7,200 s cap.
  - vislab70 CPU for labels, analysis and review renders.
  - The RTX 3090 (device 0) and LabServer63 were not used.
- No model or dataset was downloaded and no paid compute was used. Qwen3-VL-8B-Instruct revision `0c351dd0…` came from the existing private cache.
- 3DPW TRAIN/VAL was used for training and model selection (authorized, non-commercial). TEST was used for evaluation only.

[Frozen declaration](../examples/experimental_body_frame/w154_declaration.json) (sha256 `d44359e7…07fc`, frozen 05:10Z before any frozen or fine-tuned accuracy existed) · [Aggregate evidence](../examples/experimental_body_frame/w154_result.json) · scripts `w154_qa.py`, `w154_data.py`, `w154_model.py`, `w154_analyze.py`, `w154_evidence.py`, `w154_review.py` · tests `tests/test_w154_motion_qa.py` · review `user_eval/W154_motion_qa_finetune/` (private, gitignored)

## Summary

The question was whether LoRA fine-tuning of the native Qwen3-VL-8B answer path, supervised with reference-motion QA, closes the W153 temporal gap. The test is whether the model answers "what changed between frame 1 and frame 2" from the two images. A dataset prior, static pose recognition, answer format or a fixed reversal rule does not count.

**Verdict (declared rule): PARTIAL.**

| Criterion (declared) | Result | Value (95% sequence-cluster CI) |
|---|---|---|
| S1: paired fwd/rev correctness, D − B ≥ 0.10 **and** D − prior ≥ 0.05 | **not met** | D − B **+0.251** [0.169, 0.362]; D − A **−0.018** [−0.046, 0.012] |
| S2: BA D − B ≥ 0.05 in ≥ 2 of C_dist / C_flex / C_motion | **met (3/3)** | +0.178 / +0.073 / +0.110 (all CI > 0) |
| S3a: unseen interval (far pair) macro BA D − B ≥ 0.05 | **met** | +0.142 [0.075, 0.187] |
| S3b: needs the second image (matched fwd acc − blank agreement ≥ 0.10) | **not met** | +0.013 [−0.024, 0.090] |

One-line reading:
- The fine-tuned model D answers 3D change questions better than frozen B: macro BA 0.308 → 0.431, and paired correctness 0.064 → 0.315.
- Almost all of the gain is the "no clear change" class. D has none-recall 0.70 where B has 0.04.
- On items whose answer has a direction, D gets both forward and reversed right on 3–13 % of pairs. W153's static-difference diagnostic gets 59–60 %.
- D is as accurate when its second image is blank grey as when it sees the real second frame.
- The one clear second-image effect is that identical frames make D answer "no change" 95 % of the time.

## 1. Data, rights, populations

All populations come from 3DPW with reference SMPL joints. Labels come only from reference joints and 2D projections. Images are 256 × 256 person crops, two per question. No WHAM output, pose error, metadata or camera pose reaches the model.

| Population | Source | Pairs | Sequences | Items | Use |
|---|---|---|---|---|---|
| TRAIN_ADAPT | W153 TRAIN temporal pairs (t, t+8), online sampling | 1,799 | TRAIN | ~10,400 drawn (1,300 × 8) | LoRA training |
| VAL_SELECT | W153 VAL pairs, every 5th t | 122 | 5 | 976 (primary fwd/rev) | Stage 2 gate and checkpoint choice only |
| EVAL_FRESH | W153 EVAL pairs, every 4th t (same 4 TEST sequences as W153) | 196 | 4 | 7,989 (full battery) | Verdict and controls |
| EVAL_UNUSED | 8 TEST sequences never used by W149–W153 or any motion question. 11 actor windows of 150 frames; crops from the 3DPW OpenPose box × 1.25 with 9-frame median smoothing | 142 | 8 | 2,556 (primary + 2D: fwd/rev/dup) | Verdict (pooled), generalization |

The verdict population is EVAL_FRESH + EVAL_UNUSED pooled (12 sequence clusters) for primary, 2D and duplicate items. The other controls use EVAL_FRESH only.

Population separation:
- Sequences are disjoint across TRAIN, VAL and TEST by 3DPW split.
- Items and answers are stored in separate files. The model jobs never read the answer files, except VAL answers during training for the declared VAL metric.
- The prior is computed on TRAIN only.

## 2. QA contract (`w154_qa.py`)

| Family | Question | Classes | Bands (declared) |
|---|---|---|---|
| A_lr / A_depth / A_flex (static) | Is X image-left of Y; is X closer than Y; is joint bent | 2 | W153 bands |
| B_mot2 (2D temporal) | Image-plane movement of X relative to the pelvis | right / left / down / up / none | ≥ 8 px dominant axis; none < 3 px |
| B_dist2 (2D temporal) | Image distance X–Y | increased / decreased / none | ≥ 8 px; none < 3 px |
| **C_dist** (3D, primary) | Normalized 3D distance X–Y | increased / decreased / none | ≥ 0.03; none < 0.01 |
| **C_flex** (3D, primary) | Flexion change | more / less / none | ≥ 5°; none < 2° |
| **C_motion** (3D, primary) | Body-relative movement direction of X | ±x subject-left/right, ±y up/down, ±z front/back, none | ≥ 3 cm; none < 1.5 cm |
| **C_depth** (3D camera space, primary) | X moved closer / farther vs Y | closer / farther / none | ≥ 5 cm; none < 2 cm |
| D_limb (whole body) | Which body part moved most | 5 limbs / no clear | top ≥ 3 cm and margin ≥ 2 cm |

- Items between the "none" band and the directional band are ambiguous and are never asked.
- Camera-space depth (C_depth) and body-relative motion (C_motion) are separate families.
- Labels describe net change between the two frames, not the trajectory.

Presentations:
- `fwd` (t, t+8).
- `rev` (t+8, t), with the label mapped by `REVERSE`.
- `dup` (t, t), with label = none.
- `blank` (t, grey image), which has no label.
- `fwd_heldout` / `rev_heldout`: a third phrasing never used in training.
- `far` (t, t′): the W153 same-actor partner about 75 frames away.
- Static anchors on both frames.

Option letters A–G follow a seeded permutation per (item group, family, subject). The permutation is the same across presentations, so a letter-position habit cannot help.

Classes are balanced per pair: the sampler draws a class uniformly among those present, then a subject.

**Scoring.**
- The prediction is the argmax of the next-token log-probabilities over the option letters after `<|im_start|>assistant\n`.
- Every 40th item is also greedy-decoded and parsed with the strict regex `^\s*\(?([A-G])\)?(?:[.):\s]|$)`, so format can be measured separately from judgment.

## 3. Models and controls

| | Model | Notes |
|---|---|---|
| A | Order-blind prior | Per (family, subject) TRAIN majority over fwd + rev. Paired directional = 0 by construction |
| B | Frozen Qwen3-VL-8B (NF4) | Same items, same scoring |
| C | W153 temporal readout | EVAL_FRESH directional C_dist / C_flex / C_motion, forced directional choice |
| diag | W153 static-difference | W153 per-frame static readout at t and t+8, differenced, forced directional |
| **D** | B + LoRA r16 / α32 / dropout 0.05 on q_proj and v_proj of all 36 LLM layers | 7,667,712 parameters |

Training of D:
- Cross-entropy on the answer letter, primary families only.
- Batch = 4 source pairs × (fwd, rev).
- AdamW lr 1e-4 with 10-step warm-up, then constant. Weight decay 0, gradient clip 1.0, seed 154.
- No new encoder, no geometry input, no architecture change.

Integrity checks:
- `base_params_requiring_grad = 0`.
- The base-weight digest was unchanged after both training segments and after the frozen evaluation.

## 4. Stages, gate, budget

| Job | GPU s | Outcome |
|---|---|---|
| Stage 0 (native capability, contract checks) | 111 | Letters A–G are single tokens. Parse 32/32, scored-vs-generated agreement 0.97, letter mass 0.99999. LoRA gradients non-zero |
| Frozen evaluation (VAL, EVAL_FRESH, EVAL_UNUSED) | 1,141 | Baseline (section 5) |
| Stage 1 pilot, 400 steps | 1,018 | VAL mean BA: frozen 0.297 → 0.345 (step 200) → 0.382 (step 400) |
| Gate (declared: best mark − frozen ≥ 0.03) | — | +0.084 → extend to min(1300, budget formula) = 1,300 steps |
| Stage 2 extension, steps 400–1300 | 2,065 | VAL 0.405 (700), **0.406 (1000)**, 0.385 (1300). Step 1000 was selected as D |
| Fine-tuned evaluation (D = ckpt 1000) | 1,154 | Section 6 onward |
| Review raw responses (16 groups, B and D) | 75 | Qualitative review only |
| **Total** | **5,565** | Cap 7,200 |

Training curve (`result/w154/train_report.json`):
- Loss per 100-step window went from 1.63 to about 1.1.
- Training accuracy (last 10 steps of the letter argmax) went from 0.38 to 0.43–0.51 and never rose above about 0.5.

## 5. Native capability before training (frozen B)

| | Value |
|---|---|
| Parse success (264 generated) | 1.00 |
| Top token is a letter | 1.00 |
| Parsed = scored answer | 0.995 (EVAL_FRESH), 0.97 (EVAL_UNUSED) |
| Pooled 3D macro BA | 0.308 [0.294, 0.322] (prior A 0.312) |
| Pooled 3D macro paired | 0.064 [0.049, 0.084] (prior A 0.334) |
| 2D macro paired | 0.038 (prior A 0.385) |
| Same answer for fwd and rev | C_dist 0.90, C_flex 0.73, C_motion 0.78, C_depth 0.84 |
| "None" answers on duplicated frames | 0.177 |
| Matched fwd acc − blank agreement | −0.005 [−0.027, 0.034] |
| Static BA (A_lr / A_depth / A_flex) | 0.481 / 0.551 / 0.561 |

The native model answers in the required format, so format was never the bottleneck. Its temporal judgment is at chance, it almost never says "no change", and it ignores the second image. W153 found the same thing with readouts (H3 Not Supported). W154 confirms it through the native answer path.

## 6. What fine-tuning changed (pooled 12 sequences, fwd + rev)

| Family | BA B | BA D | D − B BA | Paired B | Paired D | Paired, directional B → D | Paired, none B → D | Forced directional acc B → D | Same answer fwd/rev D |
|---|---|---|---|---|---|---|---|---|---|
| C_dist | 0.328 | 0.506 | +0.178 [0.124, 0.239] | 0.033 | 0.411 | 0.058 → 0.134 | 0.006 → 0.699 | 0.497 → 0.517 | 0.79 |
| C_flex | 0.393 | 0.466 | +0.073 [0.037, 0.109] | 0.157 | 0.296 | 0.189 → 0.137 | 0.103 → 0.563 | 0.542 → 0.521 | 0.69 |
| C_motion | 0.160 | 0.270 | +0.110 [0.086, 0.152] | 0.009 | 0.157 | 0.004 → 0.033 | 0.029 → 0.647 | 0.178 → 0.304 | 0.76 |
| C_depth | 0.351 | 0.484 | +0.133 [0.086, 0.190] | 0.056 | 0.396 | 0.096 → 0.090 | 0.017 → 0.692 | 0.518 → 0.506 | 0.80 |
| B_mot2 (2D) | 0.197 | 0.304 | +0.107 [0.062, 0.147] | 0.021 | 0.216 | 0.027 → 0.018 | 0.009 → 0.595 | 0.266 → 0.245 | 0.72 |
| B_dist2 (2D) | 0.337 | 0.481 | +0.144 [0.094, 0.179] | 0.056 | 0.376 | 0.093 → 0.128 | 0.018 → 0.633 | 0.500 → 0.520 | 0.75 |

Pooled macro:
- Paired: D 0.315 [0.230, 0.433] vs B 0.064 vs prior A 0.334.
- BA: D 0.431 [0.399, 0.461].
- 2D macro paired D − B: +0.257 [0.161, 0.380].

Where the gain comes from (post hoc, not part of any verdict; `post_hoc` in the evidence):

| Pooled primary fwd + rev | A (prior) | B | D |
|---|---|---|---|
| None-recall | 0.85 | 0.04 | 0.70 |
| "None" answered on directional labels | 0.63 | 0.02 | 0.21 |
| Accuracy on directional labels | 0.13 | **0.40** | **0.34** |
| Agreement with the prior's answer | 1 | 0.12 | 0.48 |
| Forced directional paired (macro), D − B | | | +0.047 [0.023, 0.072] |

- D learned to say "no change". It is right on most none-labeled items and over-uses the class on directional ones.
- On directional labels D is *less* accurate than frozen B (0.34 vs 0.40), because it now answers "none" on 21 % of them.
- When D is forced to pick a direction, its paired correctness rises by 0.047 over B, with a CI above zero. That is the only direction-specific gain.
- That gain leaves D's paired directional correctness at 0.04–0.21. Even an independent random pick would reach 0.25, and the W153 static-difference diagnostic reaches 0.59–0.60.

## 7. Forward / reverse and source dependence

| Probe | B | D |
|---|---|---|
| Duplicated frames → "none" (pooled primary) | 0.177 [0.132, 0.224] | **0.951** [0.924, 0.975] |
| Duplicated frames → "none" (EVAL_UNUSED only) | 0.197 | 0.954 |
| Blank second image → "none" | 0.10 | 0.45 |
| Matched fwd acc − blank agreement with fwd label | −0.005 | +0.013 [−0.024, 0.090] (S3b not met) |
| — on items whose fwd label is none: blank agree / matched correct | 0.09 / 0.02 | 0.71 / 0.68 |
| — on items whose fwd label has a direction: blank agree / matched correct | 0.37 / 0.41 | 0.33 / 0.37 |
| Blank answer = matched answer | 0.66 / 0.62 | 0.73 / 0.66 |
| Same answer for fwd and rev (C families) | 0.73–0.90 | 0.69–0.80 |

D does use the second image in one way: identical frames almost always give "none". Otherwise it decides "no change" about as well, and the direction about as poorly, with a grey second image as with the real one. Its "no change" decisions therefore track how likely a subject is to stay still in a pose, not a comparison of the two frames. D agrees with the order-blind prior on 48 % of items, while B agrees on 12 %.

## 8. Static, 2D and 3D — and W153 controls

**Static retention.**
- D − B BA: A_lr +0.007 [−0.037, 0.062], A_depth −0.033 [−0.076, 0.019], A_flex −0.003 [−0.045, 0.055].
- No regression under the declared rule (drop ≥ 0.05 with CI hi < 0).
- A_depth raw accuracy fell from 0.643 to 0.557 on EVAL_FRESH.

**2D vs 3D, on the same linked subjects** (EVAL_FRESH fwd):

| | 2D correct | 3D correct | 3D correct given 2D right | 3D correct given 2D wrong |
|---|---|---|---|---|
| B: B_dist2 vs C_dist | 0.28 | 0.22 | 0.33 | 0.17 |
| D: B_dist2 vs C_dist | 0.59 | 0.60 | 0.78 | 0.34 |
| B: B_mot2 vs C_motion | 0.18 | 0.14 | 0.21 | 0.13 |
| D: B_mot2 vs C_motion | 0.38 | 0.46 | 0.66 | 0.34 |

After fine-tuning, the 2D and 3D answers move together: when D is right in 2D it is mostly right in 3D. The 2D and 3D gains have the same "none-class" make-up (section 6). This evidence does not show a 3D gain beyond the 2D one.

**Static anchors vs change** (D):
- C_depth change was correct on 0.50 of items where both static depth anchors were correct, and on 0.58 where they were not.
- For C_flex the figures are 0.47 and 0.55.
- Correct static recognition does not make the change answer more likely to be correct.

**W153 controls** (EVAL_FRESH directional items, forced directional choice; forced accuracy / paired with 95 % CI):

| | C_dist (100 pairs) | C_flex (130) | C_motion (155) |
|---|---|---|---|
| W153 temporal readout | 0.535 / 0.140 | 0.481 / 0.023 | 0.368 / 0.065 |
| W153 static-difference diagnostic | 0.600 / **0.600** [0.44, 0.73] | 0.592 / **0.592** [0.55, 0.68] | — |
| A prior | 0.500 / 0 | 0.500 / 0 | 0.313 / 0 |
| B frozen | 0.490 / 0.070 | 0.531 / 0.192 | 0.206 / 0.006 |
| D fine-tuned | 0.505 / 0.160 | 0.504 / 0.200 | 0.310 / 0.045 |

Per-frame geometry is present in the frozen vision-language features: differencing W153's per-frame readouts gets direction right and reversal-consistent on about 60 % of pairs. The native answer path does not use that information to compare two frames, either frozen or after this fine-tuning.

## 9. Whole-body coverage and regions

D_limb ("which part moved most"; not trained) on EVAL_FRESH:
- BA: A 0.200, B 0.283, D 0.311.
- Fwd and rev both correct: B 0.285, D 0.292.
- D gives the same answer for fwd and rev on 0.76 of pairs. This question is direction-free, so the answers should match.

Per region (pooled, BA B → D; declared breakdown, `pooled_primary.by_region`):

| C_dist | arm–arm 0.37 → 0.41 | arm–head 0.37 → 0.52 | arm–leg 0.32 → 0.51 | head–leg 0.33 → 0.56 | leg–leg 0.30 → 0.52 |
|---|---|---|---|---|---|
| **C_flex** | elbow 0.33 → 0.40 | hip 0.39 → 0.49 | knee 0.45 → 0.55 | shoulder 0.34 → 0.46 | trunk **0.53 → 0.34** |
| **C_motion** | arm 0.14 → 0.24 | head 0.03 → 0.15 | leg 0.17 → 0.21 | | |
| **C_depth** | arm–arm **0.35 → 0.31** | arm–head 0.33 → 0.50 | arm–leg 0.35 → 0.50 | head–leg 0.36 → 0.46 | leg–leg 0.36 → 0.54 |

- The gain is spread over regions.
- Trunk flexion and arm–arm depth got worse.
- Per-sequence C_dist and C_depth BA for D ranges from 0.33 to 0.97. The two highest are downtown_bar_00 (0.88 / 0.97) and flat_guitar_01 (0.62 / 0.94); the others lie between 0.33 and 0.63.

## 10. Generalization

| | D − B |
|---|---|
| EVAL_UNUSED only (8 unused TEST sequences), macro paired | +0.250 [0.139, 0.380] |
| Held-out phrasing (EVAL_FRESH), macro paired | +0.226 [0.105, 0.437] (seen phrasing, same groups: +0.253) |
| Far pair (~75 frames, unseen interval), macro BA | +0.142 [0.075, 0.187]; D far BA 0.440 (C_dist 0.57, C_motion 0.30) |
| VAL_SELECT (selection population) mean BA | frozen 0.297 → D 0.406 |

What D learned carries over to unseen sequences, unseen phrasing and a longer interval, with about the same size of gain. Section 6 shows what that learned behaviour is.

## 11. Limits and alternative explanations

- **Optimization vs architecture.** These cannot be separated with this evidence.
  - Training accuracy on the training distribution itself plateaued around 0.45–0.50 for 1,300 steps × 8 items. The model is under-fitting, not memorizing. VAL peaked at step 1000 and fell at 1300.
  - Only one configuration was run, as declared: LoRA r16 on q/v, lr 1e-4, 256 px crops, letter cross-entropy. Some other untested setting could fit better.
  - What the evidence does show: the information needed for direction exists per frame (section 8), the native path's direction-specific improvement is small (+0.047 forced paired), and duplicate detection is learned easily (0.95).
- **Label difficulty.** Directional thresholds are small: 3 cm, 0.03 normalized distance, 5°. Many directional items show little visible change at 256 px (see the review sheets). The "none" class is the easiest learnable signal, and it is partly predictable from the pose and the subject alone.
- **Prior control.** A's paired score (0.334) comes entirely from none-labeled pairs, so the S1 comparison D − A asks whether D beats "always say no change where it is usual". It does not.
- **Population.** The 12 TEST clusters are small; the CIs are sequence-cluster bootstraps. EVAL_UNUSED crops come from OpenPose boxes, not the W152 crop rule. Its contact sheet was checked before freeze.
- **Not measured.**
  - A different-person (or different-sequence) second-image counterfactual was not declared and not run. Source dependence was probed with reversed, duplicated, blank and far presentations.
  - Per-side (left/right) accuracy was not broken out. The L/R identity contract is unit-tested.
- **Analysis added after the results.**
  - `post_hoc` (where the gain comes from, blank breakdown, forced directional paired D − B) was added after the fine-tuned results and does not enter any verdict.
  - `by_region` implements a breakdown named in the declaration (metrics.family "per subject / body region") that the first analysis run had omitted.
  - The review generation job (75 s) was not in the declared budget plan. It stayed within the cap and feeds only the review sheets.

## 12. Completion questions

1. **Does targeted fine-tuning of the native VLM close the W153 temporal gap?**
   - Partly. On every declared generalization axis, D beats frozen B on BA and on paired fwd/rev correctness. The axes are unused TEST sequences, held-out phrasing and a longer interval.
   - The gain does not beat the order-blind prior on paired correctness (D − A −0.018).
   - It does not survive removing the second image (S3b).
   - The gap W153 identified, direction of change under reversal, remains: paired directional 0.03–0.14.
2. **Does the VLM learn source-dependent temporal change beyond static pose and the prior?**
   - Mostly no.
   - The one reliable source-dependent behaviour is identical frames → "no change" (0.95, vs 0.45 with a blank second image and 0.23–0.52 "none" rate per family on real pairs).
   - The forced-direction paired gain is +0.047, with a CI above zero but small.
   - D's accuracy on directional labels fell from 0.40 to 0.34.
   - Its answers agree with the prior 48 % of the time, against 12 % before.
3. **What motion understanding can fine-tuning alone, with the architecture unchanged, provide?**
   - Answer format, which was already present (parse 1.00).
   - Detection of "no change" when frames are identical.
   - A calibrated "no change" answer that matches the subject/pose prior.
   - A small reversal-consistent direction gain, about +0.05 forced paired, mainly in C_dist and C_flex.
   - Similar changes in 2D image-plane questions.
4. **What is still missing, and how far can architecture limits and under-training be told apart?**
   - Missing:
     - Direction of 3D change that flips correctly when the frames are reversed.
     - Body-relative motion direction (C_motion forced paired 0.045).
     - Use of the second frame beyond spotting duplicates.
   - What the current evidence separates:
     - Per-frame geometry is in the frozen features: W153's static-difference diagnostic gets about 60 % paired.
     - The native answer path does not compare frames, frozen or fine-tuned.
     - The model under-fits its own training data, at about 0.5 training accuracy.
   - What it cannot separate: whether this native-path limit comes from the architecture (how two images are encoded and attended) or from this one training configuration.

## 13. Tests, resources, reproduction

**Tests**: `tests/test_w154_motion_qa.py` (14 passed, `.venv_build_full`). They cover:
- Label numerics against the W153 relation contract.
- Reversal mapping and duplicate = none.
- Flexion, motion, depth and 2D semantics on a constructed pose.
- Static L/R and joint identity.
- A camera rotation is not body motion.
- Option permutation, and no numbers, metadata or labels in the item text.
- Class-balanced sampling.
- The native parse regex.
- The paired metric's resistance to an order-blind or reverse rule.
- BA and CI arithmetic.
- Evaluation never reads answers, and training reads only TRAIN plus VAL answers.
- Item records carry no label, subject or family.
- LoRA targets, trainable parameters and gradient path (CPU stand-in).
- Frozen declaration fields.

Checked on the server rather than in pytest:
- Real-model gradients (Stage 0: LoRA gradients non-zero, base parameters requiring grad 0).
- Base digest unchanged after training and evaluation.

Not run:
- Production regression. Not required for a diagnostic batch, and no production code changed.
- Label checks on real 3DPW arrays inside pytest. The data is private on vislab70; the EVAL_UNUSED overlay sheet was checked visually before freeze.

**Reproduction** (vislab70; `/ssd/nd/animcv-w154`, WHAM env for CPU steps, `run_gpu.sh` = Qwen container on device 1):
```
python w154_data.py fresh / items / prior
./run_gpu.sh stage0 stage0 ...
./run_gpu.sh eval_frozen eval --items /w/items --pops VAL_SELECT,EVAL_FRESH,EVAL_UNUSED --out /w/eval_frozen
./run_gpu.sh pilot  train --steps 400  --marks 200,400 --seed 154 ...
python w154_analyze.py gate ...            # -> extend_to_steps 1300
./run_gpu.sh extend train --steps 1300 --marks 700,1000,1300 --resume /w/train/ckpt_400.pt ...
./run_gpu.sh eval_ft eval --lora /w/train/ckpt_1000.pt --out /w/eval_ft ...
python w154_analyze.py analyze --ft /ssd/nd/animcv-w154/eval_ft --val ... --trainlog ... --out analysis.json
python w154_review.py select / render ;  ./run_gpu.sh gen_review_{ft,frozen} gen --ids /w/review_ids.json ...
python scripts/w154_evidence.py            # local, from result/w154/
```

Peak GPU memory: evaluation 6.9 GiB, training 7.6 GiB allocated.

Private on vislab70, not committed: items and answers, crops, scores, generations, LoRA checkpoints (`train/ckpt_{200,400,700,1000,1300}.pt`) and review renders.

**Visual review**: `user_eval/W154_motion_qa_finetune/`. It has 16 sheets: 8 EVAL_FRESH, 8 EVAL_UNUSED, two per primary family. Each sheet shows:
- the frame pair, with the reference skeletons and the asked joints' change;
- the question and options;
- the reference answers for fwd / rev / dup / blank;
- the raw responses and scored answers of B and D;
- the fwd/rev comparison.

Paired correct on these directional groups: B 0/16, D 1/16.
