# Worklog — Source-grounded Whole-body Spatial and Motion Understanding (2026-12-22)

Batch 153 ran on branch `Dual_Stage_Generator`.

- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Production code, WHAM, `hmr_native`, the camera pipeline, retargeting/export and W151 `full_chain` were not touched. W152 artifacts were not edited.
- **Compute** (the batch states "W152와 동일한 vislab70의 RTX 3080 Ti(device 1)"):
  - vislab70 RTX 3080 Ti (device index 1) only, for every GPU job.
  - vislab70 CPU for labels, analysis and review renders.
  - The RTX 3090 (device 0) and LabServer63 were not used.
- No model or dataset was downloaded and no paid compute was used. Qwen3-VL-8B-Instruct revision `0c351dd0…` came from the existing private cache.

[Frozen declaration](../examples/experimental_body_frame/w153_declaration.json) (sha256 `f6ea9488…cf5f`) · [Aggregate evidence](../examples/experimental_body_frame/w153_result.json) · scripts `w153_relations.py`, `w153_data.py`, `w153_model.py`, `w153_analyze.py`, `w153_evidence.py`, `w153_review.py` · tests `tests/test_w153_relations.py` · review `user_eval/W153_source_grounded_relations/` (private, gitignored)

## Summary

The question was whether a VLM can read whole-body 3D relations and motion from the source image alone, as distinct from the dataset prior and from 2D recognition.

| Hypothesis | Verdict (declared rule, EVAL_FRESH) | One line |
|---|---|---|
| H1 anatomical grounding (uv, image L/R, image up/down) | **Supported** (D 3/3; C 2/3) | `v` passes only for D on EVAL_FRESH, at the threshold, and does not replicate on VAL_SELECT or HIST_DEV |
| H2 whole-body 3D (camera depth + body-relative) | **Supported** (C: depth + 4 body-relative) | Depth replicates on all populations. `front` does not replicate (fails on VAL_SELECT and HIST_DEV). Body-relative swap effects are small |
| H3 temporal motion | **Not Supported** (0/3) | Temporal outputs barely react to frame order |
| H4 VLM value over vision encoder | **Not Supported** (1/4 families) | B ≈ C ≈ D on depth |
| H4 adaptation (D vs C) | **Not Supported** (1/4 families) | LoRA gains are ≤ 0.033 BA |
| H5 WHAM complementarity | **Partially Supported** | It detects where WHAM's image L/R relation is likely wrong (AUC +0.12 to +0.19 over the prior). It does not get WHAM-wrong cases right more often than the prior. Overrides would break 13–16× more than they fix |
| H6 pose consistency | **Supported** (3/3) | GT ranks above a same-actor other pose 0.79 and above a 2D-identical depth flip 0.92 (prior 0.46 / 0.82). It ranks WHAM above GT 63% of the time |

- Static relations are source-grounded.
  - Same-actor, different-pose swaps move the predictions toward the new frame's relations.
  - Different-sequence and blank sources drop to or below chance.
  - Effect sizes are moderate.
    - Depth balanced accuracy is 0.76–0.77 against a 0.50 prior.
    - The same-actor follow rate is 0.61–0.65.
    - For the continuous families, the model shifts only 15–38% of the real change between the two frames.
- **Most of the readable signal is already in the frozen vision encoder (B).** Neither the language model (C) nor LoRA (D) adds a robust increment.
- Temporal: the two-frame models are essentially order-blind.
  - Reversing the frame order flips at most 17% of change predictions (dchange, C model; B model 3%).
  - For motion direction, the reversed run predicts the *same* direction 83% of the time.
- Reconstruction relevance: WHAM already gets 96% of decisive depth relations right. The model does not add a correction signal, and confident disagreements with WHAM are mostly model errors.

## 1. Data, rights, populations

- **Rights.**
  - 3DPW TRAIN/VALIDATION training is authorised by the licensee (2026-12-21, non-commercial). TEST was used for evaluation only.
  - All arrays, the 12 GB feature cache, checkpoints and predictions stay on vislab70.
  - The repository holds only code, the declaration and the aggregate JSON.
- **Populations.** These are the W152 paired arrays, unchanged: same splits, windows, crops and association.

  | Population | Pairs | Sequences | Static frames | Temporal pairs (t, t+8) |
  |---|---|---|---|---|
  | TRAIN_ADAPT | 42 | 30 | 3,980 | 1,799 (every 2nd t) |
  | VAL_SELECT | 7 | 5 | 655 | 596 |
  | EVAL_FRESH | 6 | 4 | 831 | 775 |
  | HIST_DEV | 15 | 5 | 2,025 (every 2nd frame) | — |

- **Integrity (checked by the analysis, PASS).**
  - Sequence overlap between populations is empty.
  - EVAL_FRESH = {downtown_car_00, downtown_walkUphill_00, downtown_warmWelcome_00, flat_guitar_01}.
  - Every prediction file has exactly the planned row count, with pairs only from its own population.
  - Feature caches contain only `t`, `hid`, `vis`.
  - The reference camera-frame joints reproduce the W152 `ref_rr` exactly (max diff 0.0 m).
- **History, not untouched.**
  - EVAL_FRESH was evaluated in W152 with geometry-input models and probed by a frozen VLM in W148.
  - HIST_DEV was examined in W146B/W150/W152.
  - The frozen WHAM used for comparison was trained with 3DPW TRAIN.
  - EVAL_FRESH has only 4 sequence clusters. Its bootstrap intervals are coarse and probably too narrow (§10).
- **Label census** (EVAL_FRESH; full table in the result JSON).
  - Decisive fractions: depth 0.86, image-h 0.87, image-v 0.95, front 0.54.
  - Depth bands: boundary (< 5 cm) 14%, moderate 26%, clear (≥ 15 cm) 60%.
  - Collapsed-2D (image separation < 5 cm with clear depth): 0.46% of depth labels.
  - 0.5% of projected joints fall outside the crop, mostly the feet (left foot 12%).
  - Temporal decisive fractions: dchange 0.19, flexchange 0.48, moving joints 0.47.
  - Imbalance: v is 58% positive overall but nearly constant per label (anatomy), and front is 84% positive. Hence balanced accuracy macro-averaged over labels that have ≥ 5 of each class.
  - Occlusion labels do not exist in 3DPW and were not invented. Truncation (projection outside the crop) is reported instead.

## 2. Relation contract (`w153_relations.py`)

- **Camera space** (root-relative 3DPW camera frame, OpenCV axes; +y down, +z away):
  - depth = z_i − z_j for all 276 joint pairs;
  - h / v = orthographic x / y differences;
  - uv = perspective projection with the official intrinsics into the crop frame.
- **Body frame** (from the joints): x = L_hip − R_hip, y = neck − pelvis orthogonalised, z = x × y.
  - 23 bone directions and their front sign;
  - 9 flexion angles (knees, elbows, hips, shoulders, trunk);
  - pair distance normalised by body size.
  - All are invariant to camera rotation (tested to 1e-9).
- **Temporal** (first presented frame a → second b, Δt = 8 frames):
  - distance change, flexion change;
  - per-joint body-relative displacement in each frame's own body frame, classified into 6 directions when ≥ 3 cm.
  - Camera motion therefore does not read as body motion (tested). World root translation is out of scope.
- **Unsupported DOFs.** All 24 joint positions are supported. No relation uses leaf rotations (toes, hands).
- **Bands.** Declared before any result and never changed: depth 5 cm (clear 15 cm), h/v 3 cm, front 0.25, dchange 0.03, flexchange 5°, motion 3 cm.
- A GT relation is a geometric fact of the reference skeleton. It is not claimed to be human-observable.

## 3. Models and the source-only contract

- **Input.** The 256×256 person crop(s) only, the same crop as W152. Never given: reference or WHAM geometry, pose error, camera pose, labels.
- **Prompt.** The text lists the 24 joint names as `<|object_ref_start|>name<|object_ref_end|>` and contains no numbers.
- **The four models:**
  - **A prior:** per-label TRAIN frequency or mean.
  - **B vision:** frozen Qwen3-VL vision-encoder tokens (64 per image) → 24 learned queries → shared heads (3.71 M parameters).
  - **C frozen VLM:** hidden states at the 24 joint-marker positions of Qwen3-VL-8B (NF4) → readout (3.17 M). The layer is selected by VAL loss: **24** for both static and temporal (12: 2.346 / 24: 2.239 / 36: 2.301).
  - **D adapted VLM** (Stage 2): C + LoRA r16/α32 on q/k/v/o of layers 0–23 (10.2 M parameters), initialised from C's readout.
- **Shared heads** for all models: uv, pair depth/h/v/dist(/dchange), bone direction + front, flexion(/flexchange), motion.
- **Temporal models** see (frame a, frame b). They are trained on both presentation orders with labels relative to the presentation.
- **Stage 0** (108.7 s):
  - 24 markers; image grid 1×16×16.
  - Sequence lengths 221 (static) / 300 (temporal).
  - Cache cost 0.072 / 0.101 s per sample.
  - LoRA step 1.76 / 1.22 / 0.68 s at depth 36 / 24 / 12.
  - Mean absolute change of the joint-marker hidden states: 0.43 for a blank source, 0.067 when the frame order is swapped.
- **Instrumentation error, disclosed.**
  - Stage 0 reported `base_digest_unchanged_after_lora_steps: false`. The final digest had been taken with the model truncated to 12 layers, which hides layers 12–35 from the parameter listing. Base parameters requiring grad = 0.
  - Fixed before any further run. In the LoRA job the full-depth digest was unchanged (`5cd0fe76…` before and after, `base_unchanged: true`).
- **Readout training.** AdamW 3e-4, 2,000 steps, checkpoint by VAL loss at 25/50/75/100%.
  - B selected step 500 for both static and temporal. Its VAL loss rose afterwards (overfit).
  - C selected steps 1,000–2,000.

## 4. Gates, budget, Stage 2

- **Declaration timing.** The declaration was frozen after the label census, Stage 0 and the cache, and before any readout training or prediction (`result/w153/declaration_freeze.txt`, 03:50 UTC).
  - Two clarifications were added before that time, both before any result existed: the pose-consistency protocol (hypotheses, scoring set, prior/oracle baselines) and the motion order-use operationalisation.
  - No band, metric or criterion was changed after results.
- **Stage 2 gate** (VAL_SELECT only, no EVAL metric computed): run D because:
  - frozen C lacked source-grounded success on front, bone_dir and dist;
  - there was a learning signal (C depth BA 0.707 ≥ 0.52);
  - 4,896 s of budget remained (≥ 2,200).
- **D settings** (declared): layer 24; steps = min(1000, ⌊1500 / 1.22⌋) = 1,000.
  - VAL loss 2.262 / 2.320 / 2.265 / **2.208** at 250 / 500 / 750 / 1000 → step 1000 selected.
- **GPU wall time:**

  | Job | Seconds |
  |---|---|
  | stage0 | 108.7 |
  | cache | 1,340.6 |
  | readout | 854.8 |
  | lora | 1,687.3 |
  | **Total** | **3,991.3 of 7,200** |

## 5. Anatomical grounding (family A; H1)

EVAL_FRESH; brackets = 95% sequence-bootstrap CI; prior BA = 0.50.

| | B | C | D |
|---|---|---|---|
| image L/R (`h`) BA | 0.790 [0.753, 0.795] | 0.794 [0.725, 0.817] | 0.827 [0.788, 0.848] |
| `h` same-actor follow rate | 0.791 | 0.718 | 0.819 |
| `h` on the 9 left/right joint pairs | 0.847 | 0.808 | — |
| image up/down (`v`) BA | 0.583 | 0.585 | 0.601 |
| `v` follow rate | 0.532 | 0.591 | 0.601 [0.554, 0.602] |
| uv error, px (prior 26.0) | 20.7 | 20.2 | 17.6 |

- Image left/right is well grounded. The anatomical L/R pairs reach 0.78–0.90 per pair for C (hips, collars 0.90; ankles 0.63).
- `v` barely exceeds the prior: accuracy 0.96 vs prior 0.96. Most vertical relations are fixed by anatomy for upright people, and the model does not track the few that change.
- uv error is largest at the extremities: hands and wrists 29–36 px, feet 27–33 px, against 10–13 px for the trunk.
- **H1 by the declared rule:** D passes uv, h and v → Supported. C passes uv and h only.
  - D's `v` follow rate sits at the 0.60 threshold, with a 4-cluster CI.
  - D's `v` is not grounded on VAL_SELECT (follow 0.52) or HIST_DEV.
  - So the vertical component is the weakest and is not robust.
- **W148 link.** W148's frozen-VLM text answers did not ground image-plane relations reliably. Its ridge probes recovered image L/R +0.15 above baselines. With a trained readout on the same frozen model, image L/R reaches BA ≈ 0.79.

## 6. 3D spatial (family B; H2)

| EVAL_FRESH | B | C | D |
|---|---|---|---|
| camera depth BA | 0.751 | 0.762 [0.617, 0.838] | 0.768 [0.638, 0.849] |
| depth follow rate (prior 0.51) | 0.590 | 0.607 [0.525, 0.690] | 0.650 [0.532, 0.747] |
| depth, clear band: accuracy − prior | +0.151 | +0.117 [0.033, 0.191] | +0.133 |
| depth, moderate band: accuracy − prior | +0.089 | +0.055 | — |
| depth, collapsed-2D stratum (n = 1,053) | +0.144 [−0.06, 0.35] | +0.085 [−0.12, 0.32] | +0.113 [−0.12, 0.38] |
| front-sign BA | 0.562 | 0.617 [0.555, 0.714] | 0.618 |
| front follow rate | 0.571 | 0.619 [0.600, 0.633] | 0.567 |
| bone direction error (prior 22.6°) | 19.6° | 17.4° | 17.1° |
| flexion error (prior 27.0°) | 16.9° | 14.5° | 14.4° |
| normalised distance error (prior 0.059) | 0.050 | 0.042 | 0.041 |

- **Depth per sequence (C).** car 0.55, walkUphill 0.54, warmWelcome 0.78.
  - flat_guitar_01 has no depth label with ≥ 5 of each class, because the seated pose barely changes.
  - Most of the aggregate comes from one sequence.
- **Depth by pair type (C).** Within-region 0.82, torso–limb 0.81, cross-limb 0.68, left/right joint pairs 0.63.
- **The collapsed-2D stratum** — the only one where 2D layout cannot give the answer — is too small and too uncertain to show depth understanding beyond 2D cues. Verdict for that stratum: **Inconclusive**.
- **Front by limb (C).** 0.56–0.67, no torso labels. Flexion is best at the hips (12° vs prior 31°) and worst at the right knee (20°).
- **Same-actor swap of continuous families (C, EVAL).** The error against frame t rises by +2.6° bone, +2.9° flexion and +0.008 distance. The references themselves differ by 18.1°, 14.3° and 0.041. **The predictions move only ~15–20% of the way the body moved.** uv moves ~28–38% of the way.
- **H2 by the declared rule:** C grounds depth, the clear band is above the prior, and 4 body-relative families are grounded → Supported.
- **Replication** (source-grounded families, `uv h v depth front bone dist flex`):

  | | EVAL_FRESH | VAL_SELECT | HIST_DEV |
  |---|---|---|---|
  | C | `YY.YYYYY` | `YY.Y...Y` | `YY.Y.YYY` |
  | D | `YYYY.YYY` | `YY.Y...Y` | `YY.Y.YYY` |
  | B | `YY...YYY` | `YY.....Y` | `YY.Y.YYY` |

  - Depth, uv, h and flex replicate everywhere.
  - Front never replicates outside EVAL_FRESH.
  - Bone/dist swap effects are not significant on VAL_SELECT.
  - The H2 "Supported" rests partly on EVAL_FRESH-only results with 4 clusters. The robust part is camera-space depth plus flexion.
- **W148 link.** W148's probes found depth relations no better than the majority baseline. Here a trained readout (B or C) reads depth at BA 0.75–0.77, in the same direction on all three populations.

## 7. Temporal (family C; H3)

EVAL_FRESH, forward + reversed pooled; an order-blind model scores exactly 0.5 accuracy on each fwd/rev pair.

| | B temporal | C temporal |
|---|---|---|
| distance-change BA | 0.503 | 0.519 [0.513, 0.526] |
| flip rate under reversal (≥ 0.60 needed) | 0.027 | 0.165 [0.111, 0.214] |
| flexion-change BA / flip | 0.501 / 0.007 | 0.509 / 0.099 |
| motion BA (chance 0.167, prior 0.219) | 0.261 | 0.263 |
| reversed predicts the opposite / same direction | 0.012 / 0.969 | 0.096 / 0.829 |
| duplicated frames (t, t): confidence vs forward | identical | 0.066 vs 0.080 |

- Motion BA above chance comes from which joints move along which axis — a pose prior — not from the direction of time.
- **Multi-frame vs single-frame static relations (same frames).** Depth 0.725 vs 0.765, h 0.772 vs 0.800. The second frame does not help static relations and slightly hurts them.
- **Static outputs under reversal** follow the first presented frame (depth 0.73 vs that frame's labels), so frame identity is respected.
- Consistent with the Stage 0 measurement: swapping the order changes the joint-marker hidden states 6× less than a blank image does.
- **H3: Not Supported.**

## 8. Source dependence (6.3)

All values are on EVAL_FRESH, model C; the readout predictions, not hidden states, are scored.

- **Matched vs same-actor different pose.**
  - Depth: follow 0.607; predictions change on 42% of changed labels; the prior's follow rate is 0.513.
  - h: 0.718 / 53%.
- **Different sequence** (predictions taken from another EVAL_FRESH sequence): BA against the true labels is depth 0.35, h 0.48, front 0.44. These are at or below chance.
- **Blank grey crop.**
  - Binary predictions agree with the prior majority on 78–96% of labels.
  - Continuous outputs are worse than the prior (uv 36 px vs 26; flexion 31° vs 27°). The readout is not calibrated to fall back to the prior on an empty image.
- **Static vs temporal expectation.** Static outputs switch with the presented frame (§7). Temporal outputs should flip under reversal but do not.

## 9. Frozen vs adaptation, vision encoder vs VLM (H4)

- **C − B** (paired BA difference, EVAL_FRESH; criterion ≥ 0.03 with CI > 0 on ≥ 2 of depth, front, dchange, flexchange):
  - depth +0.010 [−0.016, 0.087]
  - **front +0.055 [0.018, 0.083]** (D − B +0.056 [−0.008, 0.083])
  - dchange +0.016
  - flexchange +0.009
  - → 1 of 4 families. **VLM value: Not Supported.**
- **D − C:**
  - depth +0.007
  - **h +0.033 [0.004, 0.063]**
  - v +0.016
  - front +0.001
  - → 1 of 4. **Adaptation: Not Supported.**
  - D lowers the continuous errors slightly (uv 17.6 vs 20.2 px). D's own VAL loss improved only from 2.239 (C) to 2.208.
- The per-joint depth accuracy of B, C and D is nearly identical (review `per_joint.png`). On this data and readout, the language model contributes little beyond the vision encoder's tokens.

## 10. WHAM complementarity and regression risk (6.4; H5)

WHAM relations are computed from its FK joints with the same contract. They are never an input.

| EVAL_FRESH, C | depth | h | v | front |
|---|---|---|---|---|
| WHAM accuracy | 0.961 | 0.976 | 0.995 | 0.989 |
| WHAM right & model wrong | 21.1% | 20.0% | 3.5% | 4.1% |
| WHAM wrong & model right | 1.3% | 1.2% | 0.3% | 0.5% |
| P(model right given WHAM wrong) − prior | −0.24 | −0.23 | +0.04 | −0.01 |
| WHAM-error detection AUC (prior) | 0.63 (0.72) | **0.74 (0.62)** | 0.95 (0.95) | **0.94 (0.89)** |
| Confident disagreements: fixes / breaks | 1,072 / 16,709 | 1,059 / 16,887 | 501 / 3,420 | 46 / 236 |

- **Complementarity: none.** Where WHAM is wrong, the model is right *less* often than the prior majority.
- **Detection: partial.**
  - h AUC +0.115 [0.067, 0.210] (C) and +0.185 [0.098, 0.287] (D) over the prior.
  - front AUC +0.050 [0.001, 0.252] (C).
  - The model's uncertainty marks near-ambiguous image-plane relations, which is where WHAM errs.
- **Regression risk is high.**
  - Replacing WHAM's sign wherever the model is ≥ 80% confident and disagrees would break 13–16× more relations than it fixes.
  - Confident-wrong rate given WHAM right: 8.8% (depth).
- **Continuous families.** The model is better than WHAM on 2% (distance), 4% (bone direction) and 7% (flexion) of frames. Errors correlate 0.69, 0.49 and 0.15.
- **H5: Partially Supported.** Detection is present; complementary correctness is absent. The declaration names the conjunction as Supported; "partial" for one of the two components was not spelled out in advance.
- **HIST_DEV** shows detection AUC +0.16 to +0.25 over the prior on depth/h for C and D. Only D on h has a CI above 0 (lower bound +0.009).

## 11. Offline pose consistency (H6)

- **Method.** Score of a pose = mean log-probability, under the model's relation predictions for the source, of that pose's decisive depth/h/v/front signs. Both hypotheses are scored on the union of their decisive relations.
- **Population.** All 831 EVAL_FRESH frames (each has a same-actor partner).

| GT preferred over … | C | D | prior | relation oracle |
|---|---|---|---|---|
| upside-down (obvious error) | 1.00 | 1.00 | **1.00** | 1.00 |
| one limb mirrored in depth (identical 2D) | 0.916 [0.82, 0.98] | 0.954 | 0.819 | 1.00 |
| same actor, other frame's pose | 0.785 [0.67, 0.92] | 0.798 | 0.462 | 0.994 |
| WHAM's pose | 0.372 | 0.366 | 0.684 | 0.982 |
| cross-source: both (P_t\|S_t) and (P_t′\|S_t′) right | 0.548 [0.33, 0.80] | 0.619 | 0.000 | 0.981 |

- **The obvious error is rejected equally by the source-blind prior.** Detecting absurd skeletons is not evidence of source understanding.
- The depth-flip test is partly solved by the prior (0.82). The model improves on it (0.92–0.95).
- The other-pose and cross-source tests require the source, and the model passes both on EVAL_FRESH.
  - HIST_DEV replicates other-pose (0.63) and depth-flip (0.89).
  - HIST_DEV does **not** replicate cross-source (0.31–0.35 against the 0.40 threshold).
- The model prefers WHAM's pose over the reference in 63% of frames. Its relation predictions agree more with WHAM than with the reference, which is consistent with §10.
- The relation oracle separates every hypothesis, so the contract itself is sufficient; the limit is the model's readout.
- **H6: Supported** by the declared rule on EVAL_FRESH. The cross-source part is not replicated on HIST_DEV.

## 12. Limits and alternative explanations

- **Four EVAL clusters.**
  - Several CIs (e.g. front follow [0.600, 0.633]) are implausibly narrow for 4 resampled sequences.
  - One sequence (warmWelcome) carries much of the depth result, and flat_guitar_01 contributes no depth labels.
  - Wherever an EVAL verdict did not replicate on VAL_SELECT or HIST_DEV, this worklog says so.
- **Prior exposure.** EVAL_FRESH and HIST_DEV are not untouched (§1).
- **Readout capacity.** One fixed readout schedule, no sweeps. Absence of temporal signal under this readout is not proof of absence in the model.
- **2D vs 3D.** Most depth relations co-vary with 2D layout and body orientation. The only 2D-independent stratum (collapsed-2D) is inconclusive. The confident failures (`car_00` a1) look like whole-body front/back inversions (depth accuracy 0.23 while confident), i.e. orientation ambiguity rather than per-limb depth reasoning.
- **No occlusion labels.** Truncation is the only observability stratum besides the depth bands.
- **Calibration.** ECE is 0.07–0.10 for depth and ≤ 0.03 for v/front. Blank-image outputs are not prior-like for continuous heads.

## 13. Tests, resources, reproduction

- **Tests.** `tests/test_w153_relations.py`: **23 passed**, synthetic only. They cover:
  - skeleton identity with W152;
  - L/R pair and region identity;
  - camera-axis signs;
  - exact relation values;
  - body-relative invariance;
  - bands;
  - crop projection;
  - temporal reversal and duplicate;
  - camera motion ≠ body motion;
  - motion classes;
  - the depth flip preserving 2D and bone lengths;
  - flip-limb choice;
  - the oracle preferring the truth;
  - BA and bootstrap arithmetic;
  - histogram AUC vs exact;
  - order-blind models capped at 0.5;
  - source-only inputs (feature loader keys, cache and LoRA inputs read only crops, no digits in prompts);
  - label-batch agreement with the contract;
  - shared readout contract;
  - the sample rules and far-partner distance;
  - overlap detection;
  - declaration fields.
- The analysis was also run on synthetic "good" and "source-independent" predictions: all hypotheses pass and fail respectively.
- **Review.** `user_eval/W153_source_grounded_relations/`. It shows relation-coloured whole-body skeletons (reference vs WHAM vs model):
  - rule-selected confident successes, confident failures and ambiguous frames;
  - same-actor source swaps;
  - temporal order cases;
  - per-joint depth accuracy for B/C/D.
- **Reproduction** (vislab70):
  - `w153_data.py uv | plan | census`, then `run_gpu.sh` with `w153_model.py stage0 | cache | readout | lora --layer 24 --steps 1000 --init readout/C_static.pt`.
  - `w153_analyze.py gate`, then `w153_analyze.py analyze --lora lora`.
  - `w153_review.py`; locally, `w153_evidence.py`.
  - Seed 153 throughout.
- **Resources.** GPU 3,991 s (device 1). Peak 8.2 GiB (cache), 7.6 GiB (LoRA). Private run tree `/ssd/nd/animcv-w153` (cache 12 GB).
