# Worklog — Latent Semantic Decoding & Temporal Information Attribution (2026-12-22)

Batch 155 ran on branch `Dual_Stage_Generator`.

- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Production code, WHAM, `hmr_native`, the camera pipeline and retargeting/export were not touched. W152–W154 code, results, checkpoints and worklogs were not edited. The W153 cache and the W154 LoRA checkpoint were read only.
- No VLM, LoRA or vision-encoder weight was updated. No new backbone or motion encoder was trained. Only small decoders on frozen features were trained.
- **Compute:**
  - vislab70 RTX 3080 Ti (device index 1) only, for every GPU job. Total GPU wall time was 3,502 s against a 7,200 s cap.
  - vislab70 CPU for labels, analysis and review renders.
  - The RTX 3090 (device 0) and LabServer63 were not used.
- No model or dataset was downloaded and no paid compute was used.
- 3DPW TRAIN/VAL was used for decoder training and selection (authorized, non-commercial). TEST was used for evaluation only.

[Frozen declaration](../examples/experimental_body_frame/w155_declaration.json) (sha256 `36b1597b…8d981`, frozen 07:36Z before any decoder training, decoder prediction or new native answer) · [Aggregate evidence](../examples/experimental_body_frame/w155_result.json) · scripts `w155_decode.py`, `w155_data.py`, `w155_latent.py`, `w155_analyze.py`, `w155_evidence.py`, `w155_review.py` · tests `tests/test_w155_latent_decoding.py` · review `user_eval/W155_latent_decoding/` (private, gitignored)

## Summary

The question was whether spatial and motion relations can be read more reliably from the model's latents, frame by frame, than from its native letter answers. A second question was whether W154's fine-tuning improved those latents.

Representations:
- **A**: frozen vision-encoder tokens.
- **B24**: frozen base VLM joint-marker hidden states at layer 24.
- **C24**: the same with the W154 LoRA (step 1000) loaded and frozen.
- **B36 / C36**: final layer, as a limited diagnostic.
- **NB / ND**: native answers (frozen / LoRA).

Decoders:
- Per-frame spatial readout.
- **T0**: explicit static difference of two readouts.
- **T1**: ordered latent decoder.
- **T1single**: T1 without the second frame.
- **J_B24**: W153 two-image joint-input diagnostic.

**Verdicts (declared rules):**

| Question | Verdict | Deciding values (95 % sequence-cluster CI, 12 TEST sequences) |
|---|---|---|
| Q1 W154 fine-tuning improved the latents (C24 vs B24) | **FAILURE** (maintained) | FDIR T0 +0.001 [−0.038, 0.040], T1 +0.019 [−0.030, 0.079]; BA T0 +0.009, T1 +0.005; S_BIN −0.007 [−0.014, 0.001] |
| Q2 language-model path needed (B24 vs A) | **NOT NEEDED (FAILURE)** | FDIR T0 +0.005 [−0.047, 0.051]; T1 −0.052 [−0.104, −0.016] (A better) |
| Q3 static difference (T0_B24) | **PARTIAL** | FDIR 0.084 [0.068, 0.110] (> 0, < 0.10); BA_macro 0.382 vs ND 0.431 |
| Q4 learned decoder over static difference (T1_B24 − T0_B24) | **PARTIAL** | BA +0.049 [0.009, 0.087]; FDIR −0.008 [−0.050, 0.021]; SWAP +0.001; GROUND 0.030 [−0.004, 0.054] |
| Q5 latent decoding over native (T0_B24 vs ND) | **PARTIAL** | FDIR +0.038 [0.021, 0.058] (< 0.10); FPAIR +0.366 [0.348, 0.385] (structural); BA −0.050 |
| Q6 source-grounded comparison (T1_B24) | **FAILURE** | GROUND 0.030 [−0.004, 0.054]; SWAP − ND +0.033 [−0.011, 0.064]; dup "none" 0.54 |

One-line reading:
- Per-frame 3D spatial state reads out well from every representation.
  - Static S_BIN 0.84–0.85.
  - Flexion error 17–21°.
  - Body-frame joint error 13–15 cm.
  - The readouts answer the W154 static anchor items at 0.73–0.79, against native 0.49–0.56.
- Change between two frames is small relative to these errors.
  - On the clarified-flexion items the mean true change is 10.8° (flexion), 7.6 cm (depth) and 9.4 cm (motion).
  - T0's change error is 1.2–1.4× that.
- So every latent decoder reaches direction only slightly above chance: FDIR 0.06–0.13 against 0.5 or 1/6 chance. This holds whatever the source, layer, fine-tuning or decoder.
- T0 gets forward/reverse consistency and swap sensitivity for free, by construction, and the native model lacks both.
- T1 recovers the "none" class, which T0 lacks, but adds no direction and little dependence on the second frame.
- The vision encoder is as good as the LM hidden states for change. Fine-tuning did not change what is decodable.

## 1. Data, populations, labels

- **Training** (TRAIN_ADAPT, 42 actor windows, 3,980 frames):
  - Readouts use the frames.
  - T1 uses ordered pairs (t, t+d), d ∈ ±[4..16]: 91,384 presented pairs.
- **Selection** (VAL_SELECT, 7 windows, 655 frames):
  - Readout checkpoints by VAL loss.
  - T1 checkpoints by VAL macro BA on (t, t±8), at 25/50/75/100 %.
  - T0 "none" threshold τ per (source, family) from {0.2…1.0} × directional band. For B24: C_dist 0.4, C_flex 0.6, the others 1.0.
- **Evaluation**: the W154 EVAL_FRESH items (4 TEST sequences) and EVAL_UNUSED items (8 TEST sequences, now historical), unchanged. Variants: fwd / rev / dup / blank / far.
  - Verdicts use the pooled 12 sequence clusters.
  - Each population is also reported (§9).
- **Swap** (new, 898 items):
  - Fixed: the first frame t and the asked joint.
  - The second frame u comes from the same actor window, with |u − t| ∈ [4, 16] and u ≠ t+8.
  - Each u has a label different from the matched (t, t+8) label.
  - Contrast priority: opposite > moving-vs-still > other direction.
  - The same question text and option order as the matched W154 fwd item.
- **Clarified flexion** (new, 676 native items): the W154 C_flex fwd/rev groups re-asked with explicit angle semantics. Reported separately from the historical W154 result.
- **Labels**: the W154 QA contract, unchanged.
  - Primary families: C_dist / C_flex / C_motion / C_depth.
  - 2D control: B_dist2 / B_mot2.
  - Plus continuous root-relative camera depth (zcam) and body-frame joints for the readouts.
- **Check**: T0 on reference readouts reproduces all 6,529 directional labels exactly (`test_t0_on_reference_reproduces_labels`).

## 2. Representations and Stage 0

- A, B and C were re-extracted in **one job with identical batching**: 16 consecutive frames of one actor window, the W153 static prompt listing the 24 joints, and 256 px crops.
  - The first re-extraction of B differed from the W153 cache by 2.1 % relative (min cos 0.999), and the vision tokens by 2.8 %. The cause was batch composition in NF4 kernels.
  - So B and C share batching exactly. The W153 cache was used only for the identity check, the J_B24 diagnostic and the W153 reproduction.
  - Repeat noise within the W155 extraction is 0.0.
- **LoRA**:
  - `/w154/train/ckpt_1000.pt`, q/v r16, 7,667,712 parameters, 0 trainable after load.
  - Vision tokens are identical with and without it (max diff 0.0).
  - It changes the joint hidden states by 0.20 relative norm at L24 and 0.54 at L36.
  - The base digest was unchanged after extraction and native scoring.
- **Extraction**: 6,708 frames × {base, ft} in 1,189 s; 7.7 GiB peak.
- **W153 reproduction (CPU)**: the static-difference forced paired on EVAL_FRESH was C_dist 0.600 (100 pairs) and C_flex 0.592 (130 pairs), exactly the W153/W154 values.

## 3. Decoders

All decoders were trained identically per source (seed 155).

| Decoder | Design | Params | Selected step (A / B24 / C24) |
|---|---|---|---|
| Spatial readout S | W153 encoder: A = 24 learned joint queries over 64 vision tokens; B/C = LN + Linear(4096→256) + identity embedding + 2-layer encoder. W153 static heads + zcam + body heads. 2,000 steps. | 3.2–3.7 M | 500 / 2000 / 1000 (B36 2000, C36 1000) |
| T0 | readout difference; "none" if \|value\| < τ | 0 | — |
| T1 | shared frame encoder, order embeddings, 2-layer encoder over 48 joint tokens, relation MLP on [z₁, z₂, z₂ − z₁], QA heads with "none". 3,000 steps. | 5.3–5.8 M | 1500 / 750 / 2250 |
| T1single | T1 with the second frame replaced by a learned "absent" token set | same | 750 / 750 / 750 |
| J_B24 | W153 two-image joint-input L24 states → same relation MLP + heads; TRAIN (t, t+8) fwd/rev | 3.6 M | 750 |

- T1 selection at 25 % for B24 shows the decoders fit the training actors quickly.
- All decoder training took 1,766 s of GPU, at a 0.8 GiB peak.

## 4. Static preservation (§7.1; per-frame, EVAL_FRESH + EVAL_UNUSED, 2,073 frames)

| | S_BIN | depth BA | uv px | flex ° | zcam m | body m | bone dir ° | joint identity |
|---|---|---|---|---|---|---|---|---|
| A | 0.837 | 0.682 | 23.5 | 20.6 | 0.132 | 0.148 | 22.0 | 0.390 |
| B24 | 0.851 | 0.732 | 20.8 | 17.2 | 0.119 | 0.129 | 19.2 | 0.439 |
| C24 | 0.844 | 0.703 | 22.1 | 17.6 | 0.120 | 0.130 | 18.4 | 0.410 |
| B36 | 0.846 | 0.736 | 21.5 | 18.3 | 0.120 | 0.135 | 20.0 | 0.415 |
| C36 | 0.848 | 0.736 | 22.1 | 16.9 | 0.120 | 0.137 | 19.2 | 0.416 |

- **B24 − A**: errors are 10–17 % lower (flex −3.4° [−4.6, −2.1], body −1.9 cm [−2.4, −1.4], joint identity +0.049 [0.011, 0.086]). S_BIN +0.014 [−0.003, 0.033] is not significant.
- **C24 − B24**: S_BIN −0.007 [−0.014, 0.001]. Depth BA −0.030 [−0.052, −0.004], flex +0.45° [0.12, 0.79] and joint identity −0.029 [−0.049, −0.006] are small but significant losses. This is below the declared "reduction" bar (S_BIN CI hi < −0.02).
- **C36 − B36**: no S_BIN change. Flex −1.3° [−2.2, −0.7].
- **L36 − L24 (B)**: S_BIN −0.005, body +0.7 cm. The final layer holds slightly less geometry.
- **Depth BA by region pair (B24)**: arm-arm 0.73, arm-leg 0.66, leg-torso 0.83. Cross-limb depth is the weakest.
- **W154 static anchor items** (readout vs native):

  | | A_lr | A_depth | A_flex |
  |---|---|---|---|
  | readout A | 0.79 | 0.68 | 0.63 |
  | readout B24 | 0.77 | 0.72 | 0.73 |
  | readout C24 | 0.74 | 0.73 | 0.75 |
  | NB | 0.48 | 0.55 | 0.56 |
  | ND | 0.49 | 0.52 | 0.56 |

## 5. Temporal relations (§7.2; pooled 12 sequences, fwd + rev)

| Model | BA_macro | FDIR | FPAIR | paired | dir-only | SWAP | swap changed | dup none | blank none | none P / R | same answer fwd/rev |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T0_A | 0.395 | 0.079 | 0.495 | 0.416 | 0.333 | 0.109 | 0.56 | 1.00 | 0.08 | 0.56 / 0.56 | 0.40 |
| T0_B24 | 0.382 | 0.084 | 0.500 | 0.402 | 0.343 | 0.092 | 0.56 | 1.00 | 0.08 | 0.50 / 0.50 | 0.39 |
| T0_C24 | 0.391 | 0.085 | 0.502 | 0.429 | 0.315 | 0.097 | 0.55 | 1.00 | 0.11 | 0.52 / 0.59 | 0.45 |
| T0_B36 | 0.363 | 0.061 | 0.478 | 0.391 | 0.302 | 0.086 | 0.54 | 1.00 | 0.07 | 0.50 / 0.53 | 0.42 |
| T0_C36 | 0.353 | 0.066 | 0.483 | 0.391 | 0.278 | 0.094 | 0.52 | 1.00 | 0.09 | 0.47 / 0.55 | 0.46 |
| T1_A | 0.444 | 0.127 | 0.460 | 0.401 | 0.424 | 0.112 | 0.46 | 0.58 | 0.14 | 0.64 / 0.55 | 0.37 |
| T1_B24 | 0.431 | 0.075 | 0.386 | 0.427 | 0.380 | 0.093 | 0.40 | 0.54 | 0.21 | 0.69 / 0.64 | 0.46 |
| T1_C24 | 0.436 | 0.094 | 0.453 | 0.431 | 0.370 | 0.104 | 0.44 | 0.67 | 0.30 | 0.62 / 0.64 | 0.42 |
| T1single_A | 0.385 | 0.046 | 0.094 | 0.181 | 0.421 | 0 | 0 | 0.20 | 0.25 | 0.75 / 0.37 | 0.76 |
| T1single_B24 | 0.411 | 0.046 | 0.088 | 0.254 | 0.364 | 0 | 0 | 0.36 | 0.39 | 0.67 / 0.60 | 0.77 |
| T1single_C24 | 0.392 | 0.027 | 0.062 | 0.236 | 0.348 | 0 | 0 | 0.35 | 0.39 | 0.65 / 0.58 | 0.79 |
| NB | 0.308 | 0.017 | 0.088 | 0.064 | 0.428 | 0.028 | 0.18 | 0.18 | 0.10 | 0.59 / 0.05 | 0.81 |
| ND | 0.431 | 0.045 | 0.135 | 0.315 | 0.352 | 0.060 | 0.29 | 0.95 | 0.45 | 0.67 / 0.70 | 0.76 |
| PRIOR | 0.312 | 0.039 | 0 | 0.334 | 0.122 | 0 | 0 | 0.72 | 0.73 | 0.44 / 0.80 | 1.00 |

**Metric definitions:**
- **FDIR**: forced directional accuracy minus family chance (0.5; C_motion 1/6), macro over the primary families.
- **FPAIR**: forced direction correct on both fwd and rev.
- **SWAP**: matched (t, t+8) and swapped (t, u) both correct.
- **dup none**: rate of "none" when the first frame is shown twice.
- **blank none**: rate of "none" with a grey second image.

**Per family** (BA / FDIR):

| Model | C_dist | C_flex | C_motion | C_depth | B_dist2 | B_mot2 |
|---|---|---|---|---|---|---|
| T0_B24 | 0.47 / 0.08 | 0.43 / 0.11 | 0.23 / 0.05 | 0.40 / 0.10 | 0.45 / 0.13 | 0.31 / 0.14 |
| T1_A | 0.54 / 0.13 | 0.51 / 0.17 | 0.25 / 0.14 | 0.47 / 0.08 | 0.56 / 0.20 | 0.31 / 0.15 |
| T1_B24 | 0.48 / 0.04 | 0.51 / 0.12 | 0.26 / 0.15 | 0.48 / −0.01 | 0.51 / 0.16 | 0.29 / 0.15 |
| ND | 0.51 / 0.02 | 0.47 / 0.02 | 0.27 / 0.14 | 0.48 / 0.01 | 0.48 / 0.02 | 0.30 / −0.01 |
| PRIOR | 0.37 / 0 | 0.37 / 0 | 0.18 / **0.16** | 0.34 / 0 | 0.35 / 0 | 0.21 / 0.12 |

- **C_motion**: the order-blind prior already reaches FDIR 0.16. T1 and ND reach 0.14–0.15, and T0 reaches 0.05. Body-frame motion direction above the prior is **not** shown by any model.
- **C_depth** (camera convention) is the hardest of the binary families for T1_B24.

**Magnitude bins** (forced directional accuracy by |reference change| / directional band):

| Model, family | 1–2 bands | 2–4 bands | > 4 bands |
|---|---|---|---|
| T0_B24, C_dist | 0.53 | 0.61 | 0.80 (30 items) |
| T1_A, C_flex | 0.59 | 0.68 | 0.76 |
| T1_B24, C_depth | 0.52 | 0.52 | 0.41 |
| ND, C_dist | 0.48 | 0.57 | 0.53 |

- Latent decoders improve with change magnitude on C_dist / C_flex. The native model barely does.
- Most directional items are in the 1–2-band bin: 200 of 344 for C_dist.

**Continuous T0 change error** (clarified-flexion item set, 676 items):

| Family | Mean true change | Error (B24) | Error (A) | Error (C24) | Sign agreement (B24) |
|---|---|---|---|---|---|
| C_dist | 0.035 | 0.041 | 0.041 | 0.041 | 0.53 |
| C_flex | 10.8° | 12.2° | 12.3° | 12.1° | 0.55 |
| C_depth | 7.6 cm | 10.3 cm | 10.0 cm | 9.8 cm | 0.59 |
| C_motion | 9.4 cm | 11.2 cm | 11.9 cm | 11.2 cm | — |

**Region**: T0_A C_flex BA ranges from shoulder/trunk 0.33–0.34 to elbow/hip/knee 0.40–0.42; C_motion head 0.16 vs arm/leg 0.27–0.28. Per-region tables are in the evidence JSON.

## 6. Counterfactuals (§7.3)

- **Forward/reverse**:
  - T0 is antisymmetric by construction. FPAIR 0.50 equals its forced accuracy and is **structural**; it is not counted as learned knowledge.
  - T1 learns order without being forced to: FPAIR 0.39–0.46. Its fwd/rev same-answer rate of 0.37–0.46 is far below ND 0.76 and NB 0.81.
  - T1single, which cannot see the second frame, gives the same answer to fwd and rev 0.76–0.79 of the time, as the native model does.
- **Duplicate**: T0 says "none" on every duplicate (structural). ND says "none" 0.95. T1 says it only 0.54–0.67, because T1 does not compare identical inputs exactly.
- **Blank**: shown, never decisive. T1single and ND call blank "none" 0.39–0.45. T0 rarely does (0.08), because a grey image produces a confident wrong readout.
- **Same first frame, different second frame (swap, the key control)**:
  - The prediction changes on 0.56 of swap groups for T0, 0.40–0.46 for T1, 0.29 for ND and 0.18 for NB. The ideal is 1.0, since every swap label differs.
  - Both matched and swapped are correct on 0.09–0.11 (T0/T1), 0.06 (ND) and 0.03 (NB).
  - By contrast type (T0_B24, C_dist): "opposite" both-correct 0.17, forced both-correct 0.28; "moving vs still" 0.19.
- **GROUND** = FDIR(T1) − FDIR(T1single):

  | Source | GROUND | GROUND on BA |
  |---|---|---|
  | A | 0.081 [0.054, 0.126] | 0.059 [0.029, 0.095] |
  | B24 | 0.030 [−0.004, 0.054] | 0.019 [−0.013, 0.042] |
  | C24 | 0.067 [0.023, 0.127] | 0.044 [0.009, 0.087] |

  - T1 uses the second frame, but only a little. The B24 decoder's dependence is not established.
  - T1single_B24 alone reaches BA 0.411. Most of T1's BA comes from the first frame and the prior.
- **Longer interval (far)**: BA T0_B24 0.40, T1_B24 0.45, ND 0.44. There is no interval-specific gain.

## 7. Information attribution by layer (§7.4)

| Step | Static (per-frame) | Temporal (T0 FDIR) | Temporal (T1 FDIR) |
|---|---|---|---|
| Vision tokens (A) | S_BIN 0.837, flex 20.6°, body 14.8 cm | 0.079 | 0.127 |
| LM L24 (B24) | 0.851, 17.2°, 12.9 cm (better) | 0.084 (+0.005) | 0.075 (−0.052, CI < 0) |
| LM L36 final (B36) | 0.846, 18.3°, 13.5 cm | 0.061 (−0.023 vs L24) | — |
| + W154 LoRA (C24) | 0.844, 17.6°, 13.0 cm | 0.085 | 0.094 |
| Native answer (ND / NB) | anchors 0.49–0.56 | FDIR 0.045 / 0.017 | |
| Two-image joint input (J_B24, EVAL_FRESH) | — | — | FDIR 0.056, FPAIR 0.131, dup none 0.62 |

- The LM adds modest **static** precision over the vision tokens. It adds no **change** information.
- The final layer is slightly worse than layer 24 for both static and change information.
- From latent to native letter answer, direction information is lost: FDIR 0.08 → 0.045 for ND (T0_B24 − ND +0.038 [0.021, 0.058]). Static information is also lost (anchors 0.73 → 0.52).
- When both images go through the LM together (J_B24), the decoded relation behaves like the native answer: FPAIR 0.13 vs ND 0.13 and T1_B24 0.39. Separate per-frame encoding is what gives T0/T1 their order sensitivity.

## 8. Native comparison and clarified question (§7.5)

- **T0_B24 − ND**: FDIR +0.038 [0.021, 0.058]; FPAIR +0.366 (structural); SWAP +0.032 [0.007, 0.053]; BA −0.050 [−0.082, −0.021]. T0 loses on the "none" class.
- **T1_B24 − ND**: BA −0.001; FDIR +0.030 [−0.012, 0.062]; FPAIR +0.251 [0.202, 0.284]; paired +0.112 [0.073, 0.138]; dup none −0.42.
- **T1_A − ND**: FDIR +0.082 [0.046, 0.116]; BA +0.013 [−0.009, 0.030]; SWAP +0.052 [0.007, 0.084].
- **Clarified flexion question** (explicit angle wording; separate from the historical W154 result):

  | | BA clarified / original | directional acc | "none" rate | agreement clarified vs original |
  |---|---|---|---|---|
  | NB | 0.339 / 0.393 | 0.51 / 0.53 | 0.004 / 0.07 | 0.54 |
  | ND | 0.449 / 0.466 | 0.38 / 0.39 | 0.39 / 0.38 | 0.73 |

  Clearer wording did not help. The native flexion answers are not limited by question ambiguity.

## 9. Generalization and populations

| Population | T0_B24 BA / FDIR | T1_A BA / FDIR | T1_B24 BA / FDIR | ND BA / FDIR |
|---|---|---|---|---|
| EVAL_FRESH (4 seq) | 0.371 / 0.077 | 0.442 / 0.111 | 0.443 / 0.077 | 0.424 / 0.038 |
| EVAL_UNUSED (8 seq, historical) | 0.398 / 0.094 | 0.448 / 0.149 | 0.417 / 0.073 | 0.441 / 0.057 |

The ranking is the same in both populations.

## 10. Limits and alternative explanations

- **Training diversity**:
  - Decoders see 42 TRAIN actor windows.
  - T1 selection at 25 % (B24) and the gap between VAL BA (0.47) and TEST BA (0.43) suggest the decoders overfit the training actors.
  - A larger TRAIN set could raise T1. This batch cannot tell that apart from a representation limit.
- **Label scale**:
  - Most directional labels are 1–2 bands, i.e. 3–6 cm, 5–10° or 0.03–0.06.
  - At 256 px person crops these changes are a few pixels.
  - The readout errors (13 cm, 17°) exceed them, so low FDIR may come largely from measurement resolution in the crop rather than missing semantics.
  - Larger changes decode better (§5, magnitude bins).
- **Reference noise**: 3DPW reference joints have their own error. The directional band was set in W154 and not re-tuned.
- **T0 is a fixed rule**:
  - Its fwd/rev and duplicate behaviour is structural.
  - Its "none" class depends on τ, chosen on VAL from a 5-value grid.
  - Its BA is capped by how well |readout difference| ranks against τ.
- **Swap construction**:
  - Swaps come from the same actor window, so the background, person and clothing match. Only pose differs.
  - A different-person swap was not used.
  - Because a label difference was required, contrast types are not balanced across families. They are reported per type.
- **J_B24**: B only, EVAL_FRESH fwd/rev/dup only, reusing the W153 cache (declared). No A/C joint-input diagnostic was run.
- **Bootstrap**: 12 sequence clusters. CIs on per-family and per-population values are wide.
- **C_motion**: the prior is strong (FDIR 0.16), so above-chance motion direction is not evidence of motion understanding.

## 11. Completion questions

1. **Did W154 fine-tuning improve directly usable latent representations, not just the native answer?**
   - No.
   - Same decoders, C24 vs B24: temporal FDIR, BA and SWAP unchanged (all CIs include 0).
   - T1 FPAIR +0.067 [0.019, 0.123] and dup "none" +0.13 are the only gains, and they are not in the declared rule.
   - Static depth BA (−0.03) and joint identity (−0.03) dropped slightly.
   - The LoRA changed hidden states by 20 % (L24) without changing what a decoder can read from them.
2. **Does a latent-based semantic decoder beat the native output on real spatial/motion relation understanding?**
   - Partly.
   - Static relations: clearly (anchors 0.73–0.79 vs 0.49–0.56).
   - Temporal direction: slightly. FDIR +0.03–0.08 over ND, still near chance in absolute terms.
   - Forward/reverse consistency: by a large margin, but for T0 that is by construction.
   - BA: no gain, because ND's "none" calibration matches T1 and beats T0.
3. **Does explicit temporal comparison relieve the W153/W154 ordering and grounding problems?**
   - Ordering: yes. Per-frame encoding plus an explicit comparison removes the "same answer regardless of order" failure. Same-answer rate falls from 0.76 to 0.37–0.46 (T1), and to 0.39 (T0, structural).
   - Grounding: only partly.
     - Swap-induced change rises from 0.29 (ND) to 0.40–0.56, but both-correct swap is about 0.1.
     - T1_B24's second-frame dependence is not established (GROUND CI includes 0).
     - On the vision tokens it is small but positive (0.08).
4. **Does a learned decoder add real value over simple static difference?**
   - Limited.
   - T1 adds the "none" class (BA +0.049 [0.009, 0.087]). It adds no direction (FDIR −0.008) and no swap correctness (+0.001).
   - It loses T0's structural fwd/rev and duplicate behaviour (FPAIR −0.115, dup none −0.46).
5. **Is the VLM's language-model path needed for these results?**
   - Not for change. T0 B24 ≈ A; T1 A is better than B24 by 0.052 FDIR.
   - The LM path gives slightly more precise per-frame geometry (errors −10 to −17 %). That gain does not carry into change decoding at the current change scale.

## 12. Tests, resources, reproduction

**Tests**: `tests/test_w155_latent_decoding.py` (14 passed, `.venv_build_full`; W153/W154 tests also re-run, 50 passed in total). Coverage against the §11 contracts:

| Contract | Test |
|---|---|
| T0 difference on reference readouts reproduces every directional label | `test_t0_on_reference_reproduces_labels` |
| Vectorised T0 equals scalar T0 | `test_vectorised_equals_scalar` |
| T0 reversal antisymmetry and duplicate = none | `test_t0_reversal_and_duplicate_structure` |
| Frame / joint / subject identity layout | `test_subject_layout_and_index` |
| GT relation numerics: camera depth vs body frame (a camera rotation is not body motion) | `test_aux_targets_camera_vs_body` |
| Family chance levels | `test_chance_levels_differ` |
| Forced direction excludes "none" | `test_forced_from_scores_excludes_none` |
| Decoder gradient path, frame-order sensitivity, single-frame control | `test_t1_gradient_order_and_single_control` |
| Readout outputs and loss | `test_spatial_readout_outputs_and_loss` (CUDA locally) |
| Frozen VLM / LoRA, decoders never call the backbone, no labels in queries, source-only inputs (no WHAM, reference or uv in features), TRAIN/VAL-only training | `test_frozen_backbone_and_source_only_contracts` |
| BA and bootstrap arithmetic | `test_bootstrap_and_ba_arithmetic` |
| Swap contrast typing | `test_swap_contrast` |
| Frozen declaration fields | `test_declaration` |
| Committed evidence: hash = frozen, GPU ≤ cap, LoRA frozen, repeat noise 0, aggregate only | `test_result_evidence_contract` |

Checked on the server rather than in pytest:
- Cache feature identity and checkpoint provenance (Stage 0).
- Repeat-extraction noise 0.0.
- Base digest unchanged.
- A query-frame presence check in `w155_latent.py` that fails if any evaluation frame is missing from the cache.

Not run:
- Production regression. Not required for this diagnostic batch, and no production code changed.
- Label and feature checks on real 3DPW arrays inside pytest. The data is private on vislab70.
- The joint-input diagnostic for A and C24, and for EVAL_UNUSED / swap. Declared B-only, reusing the W153 two-image cache.
- A different-person swap. The declared swap is same actor, which isolates the second frame's pose.

**GPU** (vislab70 RTX 3080 Ti, device 1):

| Job | s |
|---|---|
| stage0 | 88 |
| extract (base + ft, 6,708 frames each) | 1,194 |
| smoke (decoder pipeline, discarded) | 58 |
| train (5 readouts, 6 T1/T1single, J_B24) | 1,766 |
| native (swap + clarified flexion, frozen + ft) | 396 |
| **total** | **3,502 / 7,200** |

Peak memory: extraction 7.7 GiB, native 6.9 GiB, decoders 0.8 GiB allocated.

**Reproduction** (vislab70 `/ssd/nd/animcv-w155`; WHAM env for CPU steps; `run_gpu.sh` = Qwen container on device 1, mounts `/w152`, `/w153`, `/w154` read-only):
```
python w155_data.py labels / swap / flexc / queries
./run_gpu.sh stage0  stage0 ...
python w155_analyze.py stage0                                  # W153 static-difference reproduction
./run_gpu.sh extract extract --layers 24,36 --batch 16 --lora /w154/train/ckpt_1000.pt
./run_gpu.sh train   train --groups B,C,A --parts spatial,t1,joint
./run_gpu.sh native  native --sets swap,flexc
python w155_analyze.py analyze --train train --native native --out analysis.json
python w155_review.py --train train --native native --out review
python scripts/w155_evidence.py                                # local, from result/w155/
```

Private on vislab70, not committed: latent caches (8.2 GB), labels, swap/flexc items, decoder checkpoints and predictions, native scores and generations, review renders.

**Visual review**: `user_eval/W155_latent_decoding/`. It has 12 sheets, three per primary family: T1_B24 right on both matched and swapped, wrong on both, and a 1–2-band boundary case. Each sheet shows:
- the first frame, matched second frame and swapped second frame, with reference skeletons and the asked joints;
- body-frame side and front views with the reference joints and the T0_B24 readout of the asked joints (3D changes invisible in 2D);
- a table of the reference answer and value, NB / ND native answers, T0_A / B24 / C24 decoded values (vision vs VLM vs fine-tuned), T1_A / B24 / C24 probabilities and T1single_B24, for both matched and swapped frames.
