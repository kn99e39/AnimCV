# Worklog — Geometry-aware Motion VLM: Explicit Anatomical Tokens and Source-grounded Motion Learning (2026-12-21)

Batch 152 ran on branch `Dual_Stage_Generator`.

- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- **Compute, as chosen by the human before the run** ("다음 작업은 70번 서버 3080ti에서 진행해줘"):
  - vislab70 RTX 3080 Ti (device index 1) only, for every GPU job.
  - vislab70 CPU for data building and analysis.
  - The RTX 3090 (device 0) and LabServer63 were not used.
- No model or dataset was downloaded and no paid compute was used.
  - Qwen3-VL-8B-Instruct revision `0c351dd0…` came from the existing private cache.
  - WHAM, SMPL and 3DPW were already on vislab70.

[Frozen declaration](../examples/experimental_body_frame/w152_declaration.json) (LF sha256 `3d7bb85d…e82e`) · [Aggregate evidence](../examples/experimental_body_frame/w152_result.json) · scripts `w152_geometry.py`, `w152_data.py`, `w152_model.py`, `w152_analyze.py`, `w152_evidence.py` · tests `tests/test_w152_geometry_vlm.py`

**Overall.**

- **What was built.** One experimental Geometry-aware VLM.
  - Input: a HumanMotionState window.
  - A learned encoder turns it into 24 joint tokens plus 1 whole-body token.
  - A projector maps these into the frozen Qwen3-VL-8B embedding space at dedicated placeholder positions, together with 25 query tokens.
  - The source person crop enters through Qwen's own visual path.
  - A readout uses only the VLM hidden states at the query positions. It predicts a per-joint SO(3) correction plus grounding readouts.
  - Trainable parts: 6.70 M parameters (encoder, projector, readout). No LoRA, nothing unfrozen.
- **Integrity holds (G1 PASS, 13/13 checks).**
  - Placeholders are consumed exactly. Every geometry/query token has its own position.
  - Gradients reach only the trainable modules. The frozen model's parameter digest is unchanged after Stage 0 and after 1,500 training steps.
  - Before training, the VLM hidden states respond to geometry, source and joint order.
  - The geometry contract is exact to float precision on real windows.
- **Learning does not deliver the hypothesised capabilities.**
  - **Geometry grounding through the VLM is weak.** The D readout recovers its own input root-relative positions at 45.9 mm median. The geometry-only control B reaches 8.0 mm. Fails G2 (≤ 30 mm).
  - **No cross-modal correction.** On known synthetic 15–60° joint errors, where only the image can reveal the error, D removes 0.03° of 37.7°. B removes 2.1°. Fails G3.
  - **No source dependence.** Swapping or blanking the source changes D's authentic error by ≤ 0.03°. The same holds for C with WHAM's own image features.
- **Small authentic gain, shared by all learned models.**
  - On EVAL_FRESH authentic errors (831 samples, 4 sequences), every learned model lowers the mean supervised rotation error of frozen WHAM by 0.6–0.8°: A 12.43° → D 11.83°, B 11.71°, C 11.66°.
  - Most of the gain is at the wrists. It looks like a learned systematic offset, not an image-grounded correction.
  - Root-relative MPJPE does not move (D − A −0.10 mm, CI [−0.47, +0.15]).
  - D is significantly worse than B and C on rotation (+0.12° / +0.17°). Fails G4 and G5.
- Phase 8 (Animation) was not run. It was declared conditional on G4.

| Hypothesis | Declared verdict | Reading |
|---|---|---|
| H1 Geometry grounding | **NOT SUPPORTED** | G1 PASS, G2 FAIL. Input-position readout 45.9 mm median (B 8.0 mm; mean-pose baseline 193.6 mm). Depth-sign accuracy 0.989. |
| H2 Cross-modal correspondence | **NOT SUPPORTED** | G3 FAIL. Synthetic perturbed-joint error: D − B = +2.11° [+1.75, +2.39] (D worse). Source swap − matched = +0.01° [−0.01, +0.02]. |
| H3 Source-conditioned adaptation | **NOT SUPPORTED** | Authentic swap-source − matched −0.00° [−0.01, +0.00]. Blank − matched +0.03° [−0.02, +0.07]. Neither lower bound > 0. |
| H4 Reconstruction utility | **NOT SUPPORTED** | G4 FAIL: D − A rotation −0.60° [−0.79, −0.34] misses the declared −1.0°; MPJPE CI crosses 0. G5 FAIL: D − B +0.12° [+0.01, +0.22], D − C +0.17° [+0.02, +0.25]. |

All intervals are 95% sequence-level cluster-bootstrap intervals on EVAL_FRESH unless stated otherwise. They rest on **4 sequences**; see §2.

---

## 1. Data and rights (Phase 0)

- **3DPW.** On 2026-12-21 the human, as licensee, confirmed training on the official TRAIN and VALIDATION splits for non-commercial research.
  - TEST is evaluation only.
  - Trained weights, paired arrays, crops and predictions stay private on vislab70 (`/ssd/nd/animcv-w152`).
  - None of it is committed. `result/w152/` holds aggregate JSON copies only and is gitignored.
- **SMPL v1.0.0 neutral** (sha `98e65c74…`): used only in the data build, in the WHAM env on the server. It never entered the Qwen container or the repository.
- **Qwen3-VL-8B-Instruct:** existing private cache, `HF_HUB_OFFLINE=1`. Nothing was acquired.
- **Not used:**
  - MPI-INF-3DHP: no SMPL rotations or WHAM pairs.
  - BEDLAM: no images on the server.
  - AMASS: no video.
  - The W147 adapter.
- **Disclosed in the declaration:**
  - The frozen WHAM release `wham_vit_bedlam_w_3dpw.pth.tar` was trained with 3DPW TRAIN. WHAM's errors on the 24 TRAIN sequences in TRAIN_ADAPT are therefore not authentic held-out errors.

## 2. Populations (Phase 1)

The rule is deterministic, seed 152, and uses metadata only. It is recorded in `population.json` (sha `543ad7fe…`) and `wham_plan.json` (sha `0201b4a0…`).

| Role | Rule | Effective after build |
|---|---|---|
| TRAIN_ADAPT | 24 official TRAIN + 6 seeded VALIDATION sequences; centred 100-frame windows | 42 (actor, track) pairs, 3,980 samples, 30 sequences |
| VAL_SELECT | Other 6 VALIDATION sequences; centred 100-frame windows; checkpoint choice only | 7 pairs, 655 samples, 5 sequences |
| EVAL_FRESH | 6 seeded W148-NEW TEST sequences (outdoors_fencing_01 excluded); centred 150-frame windows | 6 pairs, **831 samples, 4 sequences**: downtown_car_00, downtown_walkUphill_00, downtown_warmWelcome_00, flat_guitar_01 |
| HIST_DEV | Existing frozen WHAM outputs: W146B Group B (rampAndStairs, runForBus_00, sitOnStairs, walking) + W150 fresh fencing | 12 pairs, 4,045 samples, 5 sequences; reported separately, never used for selection |

- **Sample definition.** One sample is a (reference actor, associated WHAM track, frame) where:
  - WHAM output is present for the frame;
  - association to that actor holds; association is `w146b_evaluate.associate`, i.e. projected reference joints vs ViTPose keypoints with Hungarian matching, and is bookkeeping only;
  - 3DPW `campose_valid` is true.
- **Losses, all recorded before the declaration was frozen and none replaced:**
  - **downtown_stairs_00 (EVAL).** Frozen WHAM produced no temporal track (`NO_VALID_TRACK`).
  - **downtown_bus_00 (EVAL).** Both actors are campose-invalid throughout the centred window [1014, 1163], so there is no reference-valid sample.
  - **outdoors_crosscountry_00 (VAL).** No track associated to the actor for ≥ 20 frames.
- **Consequence.** EVAL_FRESH sequence-level intervals rest on 4 clusters. They are wide, and they are coarse because only 4 clusters are resampled.
- **History.**
  - EVAL_FRESH sequences were probed by the frozen VLM in W148 (about 7 targets each). No WHAM reconstruction outcome was examined there.
  - HIST_DEV WHAM outcomes were examined in W146B/W150.
  - No TEST sequence is completely untouched.
- **Separation.**
  - Training samples only from TRAIN_ADAPT.
  - Checkpoint choice only from VAL_SELECT.
  - No TEST frame entered training or selection.
  - Synthetic samples carry their perturbed-joint list and form a separate evaluation population.

## 3. Geometry representation (Phase 2)

The contract lives in `scripts/w152_geometry.py` (numpy only) and is frozen in the declaration.

- **Skeleton.** SMPL-24. `PARENTS` is identical to `hmr_native.skeleton.SMPL24.parents` (tested). Rest pose = identity.
- **Rotations.**
  - `local[0]` is the root orientation in the camera frame, OpenCV axes. For WHAM this is its camera-local `global_orient`. For 3DPW it is `Rwc @ global_orient`, as in W150.
  - `local[k>0]` are SMPL parent-relative rotations.
  - Tokens carry them as 6D (first two columns).
- **Positions.**
  - Root-relative joints in the camera frame are recomputed by FK from the rotations and the hypothesis' own rest offsets (WHAM-shaped SMPL).
  - They are never copied from the backend's joint array.
  - **No translation of any kind is an input.** `tokens(local_win, rest_c, ok)` has no translation argument (tested).
- **Time.**
  - A 9-frame window is centred on the target frame.
  - Missing or edge neighbours are replaced by the nearest valid window frame and flagged invalid.
  - Temporal identity is the fixed slot order.
- **Identity.** Token index plus learned joint-identity and parent-identity embeddings.
- **Token sizes.**
  - Joint token: 9 × (6D rotation, 3D position, flag) + rest offset = 93.
  - Global token: 9 × (6D root increment R_cᵀR_t, flag) + body scale = 64.
- **Discrepancy.**
  - ΔR = R_inᵀ R_ref and R_corr = R_in ΔR, with ΔR in SO(3) through Gram–Schmidt.
  - Supervised joints: 0–9 and 12–21.
  - Toes (10, 11) and hands (22, 23) are reference-unsupported leaf DOFs. They are never supervised and never changed (tested).

**Verification before learning** (integrity.json):

| Check | Result |
|---|---|
| 3DPW reference FK (reference locals + reference rest offsets) vs official camera-frame joints, 70 pairs | max 3.9e-15 m |
| WHAM FK (WHAM locals + shaped rest offsets) vs WHAM's SMPL joints, root-relative | max 5.8e-7 m (float32) |
| Token decode on real EVAL_FRESH WHAM windows: rotations / FK positions / rest offsets | 3.4e-8 / 4.9e-8 m / 1.5e-8 m |

## 4. Architecture (Phase 3)

- **D (candidate).**
  - **Encoder:** Linear (93 / 64 → 256) + identity and parent embeddings + 2-layer pre-norm Transformer (d 256) over 25 tokens.
  - **Projector:** LN → 256→1024 → GELU → 1024→4096.
    - Per-token RMS is fixed to the median Qwen text-embedding RMS (0.0218).
    - 25 learned query vectors pass through the same projector.
  - **Injection:** a forward hook on the frozen `embed_tokens` writes the 25 geometry tokens at `<|quad_start|>` placeholders and the 25 query tokens at `<|quad_end|>` placeholders.
    - `input_ids`, MRoPE positions and image masks are untouched.
    - The hook raises if the placeholder count differs from the injected count.
  - **Prompt:** chat template with the image, then geometry, then queries. Total sequence 146 tokens.
  - **Source:** the RGB crop around WHAM's bbox (side = 200 × scale) at 256×256 gives image grid 1×16×16, i.e. 64 visual tokens, including deepstack.
  - **VLM:** NF4 (bnb 0.45.5, bf16 compute), all 36 decoder layers and the final norm, gradient checkpointing.
  - **Readout:** last hidden state at the 25 query positions only → LN → 4096→256 → 256→256 → per-joint heads (ΔR 6D, input position, input rotation 6D, depth sign).
    - The ΔR head is zero-initialised to the identity, so step 0 equals control A.
    - There is no encoder skip path.
- **B and C** share the encoder and heads; only the core differs.
  - B: a 6-layer Transformer (d 256, ff 1024) on geometry only.
  - C: B plus two tokens from WHAM's own HMR2 image feature (1024) and ViTPose keypoints (17×3, bbox-normalised) of the source frame.
- **A:** frozen WHAM, i.e. identity correction.
- **Headroom:** the reference correction, evaluation only.
- **Stage 0 layer rule.** Declared in code before measurement: take the largest K in (36, 24, 18) with a training step ≤ 2.0 s.
  - Measured on the 3080 Ti at batch 8: 1.28 s (K = 36), 0.87 s (24), 0.66 s (18).
  - Result: **K = 36, 1,500 steps** = min(1500, ⌊2000 / 1.28⌋).
  - The 2000 s training allocation replaced 2400 s before Stage 0 ran, once the WHAM wall time was known (§17).

## 5. Parameters, token budget, gradient path (contracts)

| Item | Value |
|---|---|
| Trainable D | 6,703,376 (encoder 1,107,968; projector + queries 4,468,480; readout 1,126,928) |
| Trainable B / C | 5,982,736 / 6,258,960 |
| Frozen parameters requiring grad / holding grad | 0 / 0 |
| Gradient norms at Stage 0 (encoder / projector / readout) | 0.97 / 5.14 / 6.55 |
| Frozen digest (sha256 over every parameter, buffer and NF4 absmax) | unchanged in Stage 0 and after D training |
| Tokens | 146 total: 64 image + 25 geometry (contiguous) + 25 queries (contiguous, after geometry) + template |
| Query-hidden change when geometry swaps / source blanks / joint order permutes (untrained) | 0.126 / 0.338 / 0.109 mean abs |
| Memory | Training peak allocated 7.04 GiB (reserved 11.1 GiB). Loading peaked at 10.9 GiB allocated. |

The readout's only input is the query hidden state. A test checks `read(hidden) == forward` on a stand-in frozen model.

## 6. Information preservation

- **Contract level:** exact (§3).
- **Through the VLM:** lossy. These are D's grounding readouts on EVAL_FRESH matched samples, regime: authentic WHAM inputs.

| Readout | D (through frozen VLM) | B (geometry only) | C | Mean-pose baseline |
|---|---|---|---|---|
| Input root-relative position, median per joint | **45.9 mm** | 8.0 mm | 8.4 mm | 193.6 mm |
| Same, mean | 70.5 mm | 12.4 mm | 12.8 mm | — |
| Camera-depth sign vs pelvis (\|z\| > 5 cm) | 0.989 | 1.000 | 1.000 | — |

- Geometry does pass through the frozen VLM: D sits 4× below the mean-pose baseline.
- It is clearly degraded relative to a small geometry-only network with similar parameter count.
- Training losses agree. D's final auxiliary position loss is 22.5 mm L1, against 6.5 mm for B and C.
- G2 (≤ 30 mm median and ≥ 0.90 depth sign) fails on the position criterion.

## 7. Synthetic grounding

EVAL_FRESH synthetic population:
- the reference geometry window;
- 1–3 supervised joints rotated 15–60°, constant over the window, with a seeded perturbation per sample;
- the hypothesis' own rest offsets;
- the true source crop.

831 samples. Errors are on the perturbed joints.

| | Input error | After correction | Reduction | Unperturbed joints after correction (input 0°) |
|---|---|---|---|---|
| B | 37.68° | 35.54° | +2.14° [+1.71, +2.44] | 2.38° |
| C | 37.68° | 36.03° | +1.65° [+1.36, +1.84] | 2.38° |
| D | 37.68° | 37.65° | **+0.03° [−0.05, +0.07]** | 1.76° |

- No model learned to undo known synthetic errors.
- D, the only model whose source is the actual pixels through a VLM, learned nothing on this population.
- In training the chordal ΔR loss of all three models fell only from about 0.113 to about 0.10 over 1,500 steps. The mixed stream was 50% authentic, 40% synthetic, 10% correct.

## 8. Learned capabilities (what training produced)

- **Systematic offset correction.** All models learned a small, nearly input-independent shift.
  - On exactly correct inputs (the reference geometry with its true source) they introduce 1.75° (D), 2.35° (B) and 2.38° (C) of mean supervised error.
  - That matches their mean correction magnitude on authentic inputs: 1.79° / 2.87° / 2.80°.
- **Per-joint authentic gain is concentrated at the wrists and ankles.** Values are mean error A → D:

  | Joint(s) | A → D | B |
  |---|---|---|
  | Wrists (20, 21) | 16.9 → 12.8° and 11.0 → 8.6° | 12.3° / 8.7° |
  | Ankles (7, 8) | 8.2 → 7.2° and 8.7 → 7.9° | — |
  | Elbows (18, 19) | 27.8 → 27.7° and 24.1 → 24.2° | — |
  | Root (0) | 7.9 → 8.0° | — |

  - The largest residual errors, at the elbows, are untouched.
- **Grounding readouts.** Learned well by B and C, partially by D (§6).

## 9. Controls (Phase 5)

- **Training parity.**
  - Same data stream, seed 152, batch 8, 1,500 steps.
  - AdamW lr 3e-4, weight decay 0.01, 50-step warm-up and cosine schedule, gradient clip 1.0.
  - Same loss and checkpoint rule.
  - One schedule each, no sweep.
- **Checkpoint rule.** VAL_SELECT authentic error at 25/50/75/100% of steps. All three models selected step 1500.

| | VAL_SELECT error (375 / 750 / 1125 / 1500) | Training wall |
|---|---|---|
| D | 11.46 / 11.27 / 11.24 / **11.12°** | 1,963 s (incl. model load and digests) |
| B | 11.39 / 10.92 / 10.81 / **10.69°** | 87 s |
| C | 11.43 / 10.95 / 10.88 / **10.72°** | 90 s |

- Frozen WHAM's VAL_SELECT error was not computed. It is not part of the selection rule.

## 10. Source and geometry dependence (Phase 6)

Counterfactuals use every 3rd EVAL_FRESH sample (277). "− matched" values are paired on identical samples.

| Condition | D: change vs matched | C: change vs matched |
|---|---|---|
| Same geometry, source from ≥ 45 frames away (same track) | −0.00° [−0.01, +0.00] | +0.02° [+0.00, +0.03] |
| Same geometry, source from another sequence (street scenes, same broad action class) | +0.01° [−0.00, +0.02] | +0.01° [+0.00, +0.02] |
| Same geometry, blank source / zero features | +0.03° [−0.02, +0.07] | +0.02° [−0.02, +0.05] |
| Synthetic geometry, swapped source (perturbed joints) | +0.01° [−0.01, +0.02] | +0.01° [−0.00, +0.02] |
| Same source, geometry from ≥ 45 frames away | Error 20.19° vs uncorrected 20.69°: reduction +0.50° | +0.75° (B +0.74°) |
| Correct hypothesis (reference geometry, true source) | Introduces 1.75° | 2.38° (B 2.35°) |

- Before training, D's query hidden states did change with the source (Stage 0, 0.338).
- After training, D's corrections are effectively independent of the source. C likewise ignores WHAM's image feature.
- When the geometry is replaced by a pose from 1.5 s away, no model moves it toward the pose in the image. The 0.5–0.75° "reduction" is the same unconditional offset as in §8.
- Comparison with B, which by construction cannot depend on the source: D's behaviour is indistinguishable from a geometry-only correction.

## 11. Temporal

Consecutive EVAL_FRESH frames.

| | Angular-velocity error, supervised joints (deg/frame) | Root-relative jitter (mm/frame²) |
|---|---|---|
| A frozen WHAM | 1.194 | 5.11 |
| B | 1.197 (B − A +0.00 [−0.00, +0.02]) | 5.10 |
| C | 1.198 (+0.00) | 5.14 (+0.02 [+0.00, +0.05]) |
| D | 1.193 (−0.00 [−0.01, +0.00]) | 5.18 (+0.07 [+0.05, +0.10]) |
| 3DPW reference | — | 6.18 |

- No temporal degradation beyond a small jitter increase for D (+0.07 mm/frame²).
- Removing temporal context changes D by −0.00° [−0.00, −0.00] and B by +0.03° [+0.00, +0.07]. The 9-frame window is not used in a way that matters.

## 12. Authentic-error utility (Phase 7)

**Application.** The predicted ΔR is applied once to an isolated copy, on supervised joints only. Shape, rest offsets, timestamps and root translation are unchanged. FK consistency of the corrected states is 0.0 m.

EVAL_FRESH authentic (831 samples, 4 sequences):

| | Rotation mean | Median | p90 | p99 | MPJPE (own shape) | Pose-only MPJPE | Bone direction | Depth order |
|---|---|---|---|---|---|---|---|---|
| A frozen WHAM | 12.43° | 9.32° | 24.99° | 49.5° | 62.83 mm | 59.43 mm | 9.69° | 0.96 |
| B | 11.71° | 8.60° | 23.38° | 51.4° | 62.56 | 59.44 | 9.58° | 0.96 |
| C | 11.66° | 8.56° | 23.34° | 51.3° | 62.63 | 59.42 | 9.53° | 0.96 |
| D | 11.83° | 8.73° | 23.71° | 50.5° | 62.73 | 59.36 | 9.52° | 0.96 |
| Headroom (reference correction, evaluation only) | 0 | 0 | 0 | 0 | 20.22 mm | 0 | 0 | 1.00 |

**Paired differences vs A:**

| | Rotation | MPJPE | Pose-only MPJPE | Bone direction |
|---|---|---|---|---|
| B − A | −0.72° [−1.00, −0.34] | −0.27 mm [−0.87, +0.27] | — | — |
| C − A | −0.77° [−1.00, −0.36] | −0.20 mm [−0.72, +0.22] | — | — |
| D − A | **−0.60° [−0.79, −0.34]** | **−0.10 mm [−0.47, +0.15]** | −0.07 mm [−0.37, +0.16] | −0.17° [−0.28, −0.05] |

- **Regions, A → D:** root 7.95 → 8.01°, spine/head 7.95 → 7.76°, legs 9.88 → 9.52°, arms 17.70 → 16.59°.
- **Tails.** All learned models make the p99 slightly worse, e.g. D 49.5 → 50.5°.
- **Strata.** Evaluation-only rules, declared beforehand.

| Stratum | n | A | D − A | D − B | D − C |
|---|---|---|---|---|---|
| Near-correct (WHAM ≤ 10.22° tercile) | 277 | 8.96° | −0.62° [−0.83, −0.48] | +0.02° | +0.12° |
| Ambiguous (crop inside < 0.9 or keypoint score < 0.6) | 311 | 12.01° | −0.73° | +0.17° | +0.23° |
| Unusual (top 20% distance to TRAIN poses) | 167 | 18.67° | −0.27° | +0.08° | +0.03° |

- **HIST_DEV** (separate population, 4,045 samples, 5 sequences): A 11.50°.

  | | Rotation | Rotation − A | MPJPE − A |
  |---|---|---|---|
  | B | 10.61° | — | — |
  | C | 10.63° | — | — |
  | D | 10.84° | −0.66° [−0.86, −0.47] | +0.09 mm [−0.60, +0.77] |

  The same pattern holds there.
- **G4.** The rotation CI excludes 0 but the mean misses the declared −1.0°, and the MPJPE CI crosses 0 → **FAIL**.

## 13. Synthetic versus real

| Regime | D | B |
|---|---|---|
| Synthetic perturbations (large, sparse, known) | 0.1% of the error removed | 5.7% |
| Authentic WHAM errors | 4.8% (0.60° of 12.43°) | 5.8% |

- The authentic gain does not come from detecting errors; synthetic errors of 15–60° go undetected.
- It comes from the systematic offset in §8, which is the same for correct and incorrect inputs.
- Synthetic results therefore do not transfer to a claim about authentic correction, and vice versa.

## 14. VLM-specific value

- **On rotation D is worse than both learned controls:**
  - EVAL_FRESH: D − B +0.12° [+0.01, +0.22], D − C +0.17° [+0.02, +0.25].
  - HIST_DEV: D 10.84° vs B 10.61°.
- **On MPJPE the differences are not significant:**
  - D − B +0.17 mm [−0.11, +0.38].
  - D − C +0.10 mm [−0.07, +0.23].
- D also costs:
  - about 22× the training wall time (1,963 s vs 87 s);
  - about 39× the evaluation time (502 s vs 13 s);
  - about 7 GiB of GPU memory.
- Within this design the frozen VLM adds no measurable value over a small geometry network or over a network using WHAM's own image feature. G5 **FAIL**.

## 15. Preservation and regressions

- **Unsupported DOFs (toes, hands)** are unchanged by construction (tested). Shape, rest offsets, timestamps and translation are unchanged.
- **Regression rate:** share of joints under 10° whose error grows by more than 5°.

  | | Rate |
  |---|---|
  | A | 0 |
  | B | 0.59% |
  | C | 0.27% |
  | D | 0.00% |

- **Near-correct stratum.** The corrections lower the error there (D − A −0.62°) rather than regressing it.
- **Correct hypotheses.** Exactly correct inputs are moved by 1.75–2.38°. The models do not preserve a correct state; they apply their offset regardless.
- **Infrastructure.** The protected files and the frozen VLM digest are unchanged.

## 16. Animation (Phase 8)

Not run. The declaration made Phase 8 conditional on G4, and G4 failed. W151 `full_chain` was not touched.

**Review material (added after delivery, at the human's request; not a gate input).** `scripts/w152_review.py` (vislab70 CPU) renders stored EVAL_FRESH predictions into the gitignored `user_eval/W152_geometry_vlm/`. No inference was run.

- Per-pair skeleton videos and sheets: source crop, front and side views; reference, A and D overlaid.
- A source-swap sheet: D with the true source vs a swapped source.
- A per-joint chart.
- One extra aggregate from it: across the 20 supervised joints, D's mean correction angle on WHAM inputs vs on exactly correct inputs has correlation **0.999** (1.79° vs 1.75° mean). This is a further indication that the correction does not depend on whether the input is wrong.

## 17. Resources, tests, reproduction

**GPU budget.** Ceiling 7,200 s. Wall time of each GPU job counts, including model loading and CPU work inside the job. Total used **5,860 s**:

| Job | Wall time | Notes |
|---|---|---|
| WHAM | 3,066 s | Cumulative inference 2,377 s; 41/42 clips PASS, 0 NOT_RUN under the 2,400 s cap |
| Stage 0 | 124 s | |
| Train D / B / C | 1,963 / 87 / 90 s | |
| Eval D / B / C | 502 / 13 / 15 s | |

- **Allocation change.** The initial D-training allocation of 2,400 s was lowered to 2,000 s before Stage 0, once WHAM's wall time was visible.
- **CPU work on vislab70:**
  - data build: main and HIST_DEV;
  - integrity check and analysis: `wham-env`, `CUDA_VISIBLE_DEVICES` empty.
- **Changes made after the declaration was frozen, recorded here:**
  - `w152_model eval` gained a `--hist-data` option so HIST_DEV runs in the same process (before any evaluation).
  - The analysis' synthetic "unperturbed-joint" metric summed NaNs. It was fixed with zero-masking and the analysis was re-run. No prediction changed and no gate depends on it.
- **Tests.** `tests/test_w152_geometry_vlm.py`: 18 passed.
  - Covered: skeleton identity and supervision split; FK equality with `hmr_native`; token information preservation and layout; no translation input; 6D/SO(3); ΔR algebra with unsupported joints untouched; synthetic perturbation known and flagged; window identity; torch/numpy geometry equality; identity initialisation equals A; explicit joint identity; gradient path and parameter budget of B/C; candidate readout sees only query hidden states (stand-in VLM) with RMS-fixed tokens; loss zero at perfect correction; counterfactual construction (frames ≥ 45 apart, other sequence, seeded reproducibility, correct-hypothesis identity, no-temporal flags); analysis identity/oracle and bootstrap; declaration and result consistency.
  - The real Qwen path is exercised only by Stage 0 on the authorised GPU.
- **Reproduction (vislab70).** The Qwen container is always run through `run_gpu.sh` with `--gpus device=1`.

```
python w152_data.py plan --out plan                     # WHAM env
CUDA_VISIBLE_DEVICES=1 python w152_data.py wham --plan plan/wham_plan.json --plan-sha256 0201b4a0… \
    --wham <wham-source> --out wham --cap-s 2400
python w152_data.py build --population plan/population.json --wham-run wham --out data   # CPU
python w152_data.py hist --out data_hist                                                    # CPU
./run_gpu.sh stage0 stage0 --image /img/courtyard_box_00/image_00500.jpg --out /w/stage0.json
./run_gpu.sh train_D train --kind D --data /w/data --out /w/ckpt/D --steps 1500 --layers 36   # B, C: --kind B|C
./run_gpu.sh eval_D eval --kind D --data /w/data --hist-data /w/data_hist --ckpt /w/ckpt/D/best.pt \
    --out /w/pred/D --roles EVAL_FRESH --layers 36
python w152_analyze.py integrity …;  python w152_analyze.py run …                          # CPU
python scripts/w152_evidence.py                                                             # local
```

## 18. Separate H1–H4 judgments (against the frozen declaration)

- **H1 geometry grounding: NOT SUPPORTED.**
  - G1 passes: the representation, placeholder consumption, identities, gradient path and frozen invariance all hold.
  - G2 fails: the VLM path preserves geometry only to 45.9 mm (median input-position readout), against ≤ 30 mm declared. Depth sign 0.989 meets its part.
- **H2 cross-modal correspondence: NOT SUPPORTED.**
  - G3 fails on both criteria.
  - D does not correct known synthetic errors at all: +0.03° reduction, D − B +2.11° (worse).
  - Swapping the source does not change its synthetic result: +0.01° [−0.01, +0.02].
- **H3 source-conditioned adaptation: NOT SUPPORTED.**
  - Authentic same-sequence source swap: −0.00° [−0.01, +0.00].
  - Blank source: +0.03° [−0.02, +0.07].
  - Neither lower bound exceeds 0. D beats A, but not in a source-conditioned way.
- **H4 reconstruction utility over frozen WHAM and learned controls: NOT SUPPORTED.**
  - G4 fails: D − A rotation −0.60° [−0.79, −0.34] is significant but below the declared −1.0°, and MPJPE −0.10 mm [−0.47, +0.15] is not significant.
  - G5 fails: D is worse than B (+0.12°) and C (+0.17°) on rotation.

## 19. Alternatives and limitations

**Population and history**
- **4 evaluation clusters.** EVAL_FRESH lost 2 of 6 sequences to a WHAM track failure and to reference invalidity. Intervals rest on 4 sequences. HIST_DEV (5 sequences) shows the same ordering, but it is historical development data.
- **WHAM trained on 3DPW TRAIN.** 24 of the 30 TRAIN_ADAPT sequences carry optimistic WHAM errors. The authentic training signal is weaker and less representative than on held-out data, which plausibly limits what any model learns about authentic errors.
- **Prior exposure.** EVAL_FRESH sequences had been probed by a frozen VLM in W148. HIST_DEV outcomes were known.

**Design choices not tested** (single declared schedule, no sweep)
- A single crop of the centre frame is the only visual input; there are no visual temporal tokens.
- The 256×256 crop gives only 64 visual tokens.
- Prompt wording was fixed.
- The VLM stays frozen with no adapter, by the batch constraints.
- Training is 1,500 steps of batch 8 over about 4,000 authentic samples. That is small relative to the 6.7 M trainable parameters routed through an 8 B frozen model.
- Loss weights, synthetic error range (15–60°, 1–3 joints) and mixing ratio were fixed. Whether a different schedule would change the outcome was not measured.

**Metric scope**
- The synthetic population uses reference poses with WHAM rest offsets and a perturbation constant over the window. It is a probe of cross-modal correction, not a model of WHAM's error distribution.
- Headroom is large: the reference correction removes all 12.43° of supervised rotation error and brings MPJPE to 20.22 mm. The remainder is shape and leaf DOFs.
- The learned models recover about 5% of the rotation headroom and none of the MPJPE headroom.
- Strata rules use the reference (near-correct, unusual) and WHAM's own keypoint scores (ambiguous). They are evaluation-only.

**Not done**
- No Animation review (Phase 8 conditional).
- Human visual review of the skeleton comparison material (§16) is pending; nothing in W152 changes a delivered animation path.
- `hmr_native` defaults are untouched.
