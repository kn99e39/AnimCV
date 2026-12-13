# Worklog — WHAM Native-Rate 3DPW Benchmark and Actual Blender A/B (2026-12-13)

Batch 146B continues W146/W146A on branch `Dual_Stage_Generator`. Its starting checkout was `1a6aca006e3a439cdd0d3eb1e06c1eb35f8a9d0e`, aligned with origin. W146 and W146A source, evidence and Worklogs are unchanged. No Production, Camera Geometry, Generator, automation (`docs/next_batch.md`, `scripts/batch_automation.py`) or historical contract file was edited. No branch, worktree or push operation was performed. [W146](146_WORKLOG_TEMPORAL_RGB_RECONSTRUCTION_QUALIFICATION_BLOCKED.md) · [W146A](146A_WORKLOG_WHAM_ASSET_RECOVERY_AND_S1_EXECUTION.md)

**Overall: PARTIALLY SUPPORTED.** The native-rate benchmark was executed. On 1,325 rows of 3DPW TEST data common to all three models (16 sequence-actors, 9 clips), the frozen WHAM had the lowest anatomical orientation error. Its pelvis error was **8.56°**, against **12.18°** for single-frame HMR 2.0b and **25.86°** for S0. Every paired sequence-actor cluster-bootstrap interval excludes zero in WHAM's favour for pelvis and thorax.
- **H1 vs S0: PASS.**
- **H1 vs HMR 2.0b: PARTIAL.** The tail gate failed on a single WHAM false large pelvis rotation, where HMR 2.0b had none.

WHAM's performance relied heavily on image features. Removing the context beyond one second had no detectable effect.

The declared rule made Action B eligible, so a WHAM-derived Animation Base was built on the exact W126 BaseRig and checked in fresh Blender processes. Its pelvis-owner rotation per frame was at most **4.58°**, against **76.4°** for A. The historical W144 shoulder events dropped from 244–550 mm to 2–15 mm, and the press and rack articulation stayed visible. S1 has no anatomical reference, so B's S1 accuracy is not established. Human acceptance is pending. [Result evidence](../examples/experimental_body_frame/w146b_benchmark_result.json) · [Frozen declaration](../examples/experimental_body_frame/w146b_declaration.json)

## 1. Revisions

- **Start:** `1a6aca0` (`assets: add verified SMPL v1 neutral model`). That commit is already on the remote. Remediating the restricted model in it is the licensee's decision and was not touched here.
- **End:** the local W146B commit that contains this Worklog, which was not pushed.
- **Remote host instruments:** git-archive copies of HEAD paths plus the uncommitted W146B instruments. Their final text is what is committed.

## 2. Preserved W146A execution evidence

The W146A scratch `/home/nd/animcv-w146a.AH3KSpVl` was copied from LabServer69 to vislab70 at the identical absolute path.
- **Why the host changed:** the human instructed it ("70번에서 W146B 이어서 진행해. GPU는 3080ti를 쓰도록 하렴"), and the native-rate 3DPW asset is on vislab70.
- **Copy method:** `rsync -aH`, followed by a full checksum dry run with **zero** itemized differences. The W146 scratch (`animcv-w146.ufm2KlwK`) was copied the same way.
- **Pinned files:** the WHAM source `2b54f779`, the four release weights (hashes re-verified before every GPU run), the SMPL neutral model `98e65c74…`, and the S1 human state `track-0.npz` (`0ab5338b…`) were reused unchanged.
- **Byte-cache side effect:** importing modules once before the copy finished wrote Python byte-cache files into the copied environment. All later runs used `PYTHONDONTWRITEBYTECODE=1`.
- **Not repeated:** the S1 inference and checkpoint qualification.

## 3. Native-rate benchmark asset acquisition

- **What was used:** the official 3DPW `sequenceFiles` and `imageFiles`, which the licensee had downloaded to vislab70 `/ssd/nd/animcv-data/datasets/3dpw` (5,440,586,342 B extracted).
- **Pickles:** all 36 historical raw pickles are hash-identical to the W101 transfer manifest.
- **Images:** all 9,251 historical sampled images are byte-identical to their native-rate counterparts. This confirms that the W97 rows are exact frames of the native sequences.
- **Interpolation:** none was used.
- **Clip videos:** each clip's contiguous native JPEG frames were decoded with OpenCV and written as a temporary lossless FFV1 30 fps video. Every decoded video frame was checked equal to the JPEG decode before WHAM ran, and each video was deleted after its clip.

## 4. Dataset rights and storage accounting

3DPW is used for non-commercial research under its license. No benchmark images, reference poses, population rows or WHAM predictions are committed; only aggregate metrics and hashes are.

| Category | Location | Bytes |
| --- | --- | ---: |
| Retained historical scratch (W146A environment, host-change copy) | vislab70 `/home/nd/animcv-w146a.AH3KSpVl` | 14,868,915,127 |
| Retained historical scratch (W146) | vislab70 `/home/nd/animcv-w146.ufm2KlwK` | 326,186,719 |
| New temporary dataset storage (3DPW, extracted) | vislab70 `/ssd/nd/animcv-data/datasets/3dpw` | 5,440,586,342 |
| New W146B benchmark evidence (population, frozen run 1.29 GB, attribution 0.33 GB, historical input copies, source, pytest) | vislab70 `/ssd/nd/animcv-w146b.BUyoeMHV` | 1,850,515,698 |
| New Blender A/B evidence (B blend, readbacks, 960 renders, video) | Windows `result/w146b` (ignored) | 165,958,874 |

New W146B evidence totals about 2.0 GB, within the declared 5 GB new-scratch limit. The environment copy duplicates existing W146A scratch and only changes the host. The 3DPW download is dataset staging done separately at the human's request.

## 5. Prospective evaluation population

The population is deterministic and was fixed before any prediction was read (`w146b_core.SELECTION_RULE`, `scripts/w146b_population.py`):
- **Rows:** W97 TEST rows only (population `533895c9…`).
- **Clips:** 450-native-frame windows at a 150-frame stride, with a 30-frame lead-in and one clip per sequence.
- **Selection:** a cohort pass followed by a fill pass. This produced **9 clips, 1,374 scored rows, 16 sequence-actors and 4,230 native input frames** (population `0f69aabf…`, plan `da45a710…`).
- **Cohort rows:** rapid turn 111, gradual turn 121, side-facing 299, partial occlusion 205, waist bend 113, seated/crouched 462, independent pelvis/torso 223, moving camera 414, stable orientation with limb articulation 32. The last cohort has 26 common rows and is reported as descriptive only.

Scored rows are the W97 rows sampled every fifth native frame, the only rows with frozen S0/HMR 2.0b predictions. WHAM received every native frame. Temporal step metrics use a fixed time base of 5 native frames, so neighbouring video frames are never treated as independent samples.

Two corrections were made before inference, and both are recorded in the declaration:
- **Occlusion rule.** 3DPW `poses2d` joints 14–17 (eyes and ears) have zero confidence in every frame. The first labelling therefore marked 1,336 of 1,374 rows as occluded. The rule was restricted to body joints 0–13 and selection was rerun.
- **Flip policy text.** The first frozen declaration said flip evaluation was off. W146A's `demo.yaml` has `FLIP_EVAL: True`. The text was corrected to the actual, unchanged W146A policy.

The original W146 gate text was not found in any accessible record. The gates below were declared prospectively for W146B and frozen at `c497d0d3…` before inference.

## 6. Known training-data overlap

- **WHAM** `wham_vit_bedlam_w_3dpw` was fine-tuned on 3DPW **train** and evaluates on 3DPW **validation** during training.
- **S0** was trained on 3DPW train.
- **HMR 2.0b** has no 3DPW data (W97).

Only TEST is used. WHAM's and S0's 3DPW-domain exposure, which HMR 2.0b lacks, is a confound for the WHAM-vs-HMR 2.0b comparison. It is not a TEST leak.

## 7. Matched S0 / HMR 2.0b / WHAM conditions

All three sources are scored on the identical declared rows against the 3DPW SMPL reference: `R_smpl = CV·R_wc·R_go·S`, valid where `campose_valid` holds.

| Source | What is scored |
| --- | --- |
| S0 | Frozen `prediction_test.npy` (`4357c7bd…`) through the W93 joint frames (`A_S0`). Its pelvis is a cross-definition. |
| HMR 2.0b | Frozen W97 `pred_full.npz` (`fc5d3305…`), crop camera. |
| WHAM | Frozen W146A condition: `demo.yaml`, flip evaluation on, no Temporal SMPLify, `run_global=False`, nominal intrinsics, zero camera angular velocity. |

- **Pelvis:** `R_p = CV_TO_CANON·G·SMPL_BODY` for SMPL sources.
- **Thorax:** `torso_frames(j17)[0]` for every source.
- **Joint-defined pelvis frame:** a common-definition pelvis comparison for all three sources.
- **World facing:** uses the reference camera rotation for evaluation only.
- **Translation:** WHAM camera-relative translation is not scored and is not presented as world root motion.

## 8. Actual WHAM benchmark inference

The run used the RTX 3080 Ti on vislab70 (`CUDA_VISIBLE_DEVICES=1`, PCI bus order) and produced **9/9 PASS**. The inference plan carries only sequence names and native intervals; a test enforces that the inference instrument reads no reference, cohort or historical data.

| Clip | WHAM s | Tracks | Peak allocated |
| --- | ---: | ---: | ---: |
| downtown_arguing_00 | 411.4 | 7 | 6.42 GB |
| downtown_cafe_00 | 249.0 | 5 | 6.33 GB |
| downtown_rampAndStairs_00 | 256.4 | 4 | 6.51 GB |
| downtown_runForBus_00 | 726.7 | 41 | 6.70 GB |
| downtown_runForBus_01 | 257.7 | 5 | 6.26 GB |
| downtown_sitOnStairs_00 | 879.8 | 19 | 6.70 GB |
| downtown_walking_00 | 330.6 | 5 | 6.42 GB |
| downtown_windowShopping_00 | 205.6 | 3 | 6.67 GB |
| flat_packBags_00 | 199.1 | 1 | 6.42 GB |

- **Totals:** **3,516.4 s** of WHAM time and 4,489 s wall clock including lossless video builds. Peak allocated memory was 6.70 GB.
- **Load audit:** every clip's audit saw all four pinned weights.
- **Freeze:** outputs were frozen in `freeze_manifest.json` (`4e3474f0…`) and made read-only before scoring. The evaluator refuses to run on any hash mismatch.
- **Runtime comparability:** runtimes come from a different GPU model and a shared CPU, so they are not compared with W146A's.

## 9. Independent anatomical orientation accuracy

Results are on all-model common rows (n = 1,325, 16 sequence-actors). CIs are sequence-actor cluster bootstrap 95% intervals (2,000 resamples).

| Metric (deg) | S0 mean / p95 | HMR 2.0b mean / p95 | WHAM mean / p95 | WHAM−S0 [CI] | WHAM−HMR [CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pelvis geodesic | 25.86 / 59.31 | 12.18 / 23.27 | **8.56 / 15.73** | −17.30 [−25.06, −10.53] | −3.63 [−5.56, −1.75] |
| W98 thorax | 15.87 / 36.94 | 10.33 / 20.35 | **7.70 / 17.44** | −8.17 [−10.81, −5.86] | −2.63 [−4.39, −0.44] |
| Pelvis-relative thorax | 21.37 / 46.62 | 8.71 / 15.28 | **8.62 / 16.74** | −12.75 [−19.91, −6.04] | −0.09 [−1.00, 0.99] |
| Joint-defined pelvis frame | 15.42 / 32.34 | 11.70 / 22.59 | **7.70 / 15.73** | −7.72 [−9.91, −5.81] | −4.00 [−6.07, −1.52] |
| World facing | 11.76 / 27.34 | 8.76 / 21.68 | **4.34 / 10.78** | −7.42 [−9.48, −5.34] | −4.42 [−6.39, −2.65] |

- **Medians:** pelvis 22.14 / 11.48 / 8.04 (S0 / HMR 2.0b / WHAM).
- **Pelvis up axis:** WHAM is not distinguishable from HMR 2.0b (−0.56 [−2.00, 0.93]).
- **Pelvis forward axis:** WHAM improves (−3.27 [−5.24, −1.44]).
- **Secondary metrics:** MPJPE / PA-MPJPE are 104.4 / 88.7 (S0), 72.4 / 55.8 (HMR 2.0b) and 52.0 / 38.7 mm (WHAM). WHAM's limb direction errors are the lowest on every limb.
- **Per sequence-actor:** WHAM has the lowest pelvis error for 13 of 16. The exceptions are all HMR 2.0b: `rampAndStairs_00:actor0` (HMR 7.3 vs WHAM 8.7), `sitOnStairs_00:actor0` (5.5 vs 5.8) and `sitOnStairs_00:actor1` (12.3 vs 15.5). `cafe_00:actor1` is near-equal (HMR 11.0 vs WHAM 10.7).
- **Cohorts:** WHAM has the lowest pelvis mean in every cohort. Against HMR 2.0b, the paired pelvis CI includes zero for waist bend (−5.6 [−8.3, 0.5]) and seated/crouched (−1.2 [−4.1, 0.9]).

## 10. False branches and genuine turns

| Temporal (5-native-frame time base) | S0 | HMR 2.0b | WHAM |
| --- | ---: | ---: | ---: |
| False large pelvis rotations (>45° while the reference turns <15°) | 7 | **0** | 1 |
| False large thorax rotations | 4 | 0 | 0 |
| Persistent wrong-facing rows (>60°, ≥25 frames) | 0 | 0 | 0 |
| Pelvis increment error median / p95 | 5.69 / 18.56 | 3.16 / 10.23 | **2.60 / 7.72** |
| Reference turns preserved (24 events) | 16/24 | 13/24 | **21/23** |
| Turn end facing error median | 7.84 | 8.30 | **4.72** |
| Half-turn lag median (frames) | 0 | 0 | 0 (mean 1.5) |

- **WHAM's false large rotation:** 46.2° between native frames 139 and 144, while the reference rotated 2.4°.
- **Unevaluable turn:** one WHAM turn event was unevaluable because of missing association.
- **Turns not preserved by WHAM:** a `runForBus_00:actor1` turn (recovered fraction 0.65) and a `rampAndStairs_00:actor1` event. In the latter, the reference yaw changes 359° within 2 s. That is probably a reference-side branch, but it was kept, because the gates are not edited after outcomes.

## 11. Coverage and identity failures

- **Row coverage:** WHAM 1,355/1,374 rows (0.986), S0 1,344 (W93 validity), HMR 2.0b 1,374. WHAM had 19 rows without an associated track.
- **Native-rate association:** evaluation-only and post-freeze. Over 6,877 scored-interval native frames it left **99 unmatched frames and 11 track switches**, concentrated in `cafe_00`, `runForBus_00/01` and `rampAndStairs_00`.
- **Clip failures:** none. No clip was NOT EVALUABLE.

## 12. Pelvis/torso articulation accuracy

- **vs S0:** WHAM's pelvis-relative thorax error is 8.62°, a large improvement (−12.75 [−19.91, −6.04]).
- **vs HMR 2.0b:** WHAM is **non-inferior but not better** (−0.09 [−1.00, 0.99]).
- **Independent pelvis/torso cohort:** WHAM vs HMR 2.0b pelvis is −4.3 [−7.3, −1.2], and relative thorax is 7.6° vs 10.3°.

So WHAM's articulation advantage is decisive over S0 but statistically flat against single-frame HMR 2.0b on the full population.

## 13. Temporal / visual mechanism attribution (H2, bounded)

The frozen WHAM network was replayed through the unchanged upstream `demo.run` path, using the frozen `tracking_results`. A one-frame lossless video served only as fps/size metadata. The detector and tracker were not rerun.

- **Full-context replay:** reproduced every frozen output exactly (max |Δpose| = 0.0 rad, 9/9 clips).
- **Target segment:** the second half of each scored interval, 674 associated rows.

| Condition vs frozen (target rows) | Δ pelvis [CI] | Δ thorax [CI] | Δ relative thorax [CI] | Δ MPJPE mm [CI] |
| --- | ---: | ---: | ---: | ---: |
| Context truncated to 30 frames before the segment (initial pose recomputed upstream-style) | +0.16 [−0.24, 0.54] | +0.02 [−0.30, 0.35] | +0.24 [−0.05, 0.53] | −0.33 [−1.20, 0.67] |
| Image features zeroed over the segment (**OUT-OF-DISTRIBUTION stress**) | +7.91 [3.26, 13.83] | +6.26 [3.87, 9.62] | +8.34 [3.45, 14.03] | +107.4 [80.7, 135.5] |

- **Long-range context:** context beyond one second has no detectable contribution on this population.
- **Image features:** WHAM's per-frame image features contribute strongly. Zeroed features are an OOD input, though, so this bounds reliance rather than isolating a mechanism.
- **Not tested:** the contribution of the short-range (≤1 s) temporal context.

**H2: PARTIALLY SUPPORTED** for visual information use; **NOT SUPPORTED** for long-range temporal context.

## 14. Authentic S1 frozen-state review

The frozen W146A WHAM state was compared with frozen S0 over the eight mandatory Action windows (source = Action + 78; `scripts/w146b_s1_review.py`). S1 has no anatomical reference, so this is qualitative only, and the S0 pelvis is a cross-definition. Window summaries are in the [result evidence](../examples/experimental_body_frame/w146b_benchmark_result.json); the plot is in `user_eval/W146B_wham_benchmark/`.

- **WHAM:** pelvis and thorax camera-frame facing stays within about −75° to −85° across all 240 frames, which is consistent with the side-view source. Its largest frame-to-frame pelvis step is 4.6°.
- **S0:** shows the historical abrupt changes. Maximum per-frame steps are pelvis 73.3° and thorax 39.9° in window 11–22, pelvis 76.4° and thorax 80.6° in 21–27, and pelvis 64.4° in 168–180. The 176→177 step is 19.2°. WHAM's maximum step in every window is ≤1.5°.
- **WHAM–S0 disagreement:** pelvis median 43.9° in 135–146 (a cross-definition comparison) and thorax median 20.2°. Over the whole interval the medians are pelvis 20.5° and thorax 13.9°.
- **Articulation:** WHAM's projected wrist elevation still tracks the frozen M1 observations (W146A: r = 0.930 / 0.951). The Blender B readback keeps the left-hand elevation range (−0.53 to +0.53 m) and the trunk hinge (up to 69°). Both correlate with A (r = 0.90 and 0.94).
- **What this does not show:** accurate S1 3D facing or accurate bending/pelvis-tilt separation. The visible source is consistent with WHAM's stable side facing, and A's large flips are inconsistent with it.

## 15. Action B eligibility

The declared rule was S0 verdict PASS **and** WHAM−HMR 2.0b pelvis CI upper bound < 2.0°. The CI upper bound was −1.75°, so **ELIGIBLE**. H1 against HMR 2.0b is PARTIAL rather than PASS. Eligibility follows the prospectively frozen rule, which was required because the original W146 eligibility text is unavailable.

## 16. Actual Blender A/B

`scripts/w146b_action_b.py` · `scripts/w146b_animation_evidence.py` · Blender 5.1.0, fresh processes.

**How A and B were built:**
- **A:** the authenticated W126 original `baseline.blend` (`0803ab2b…`). The unchanged W121 `fixed_slot` adapter reproduced A's channel values from the frozen S0 cache (`7988bf4d…`) with **zero** difference.
- **B:** the same adapter computation, with only the anatomical inputs replaced.
  - Joints: WHAM pelvis-relative 17 joints.
  - **Rp:** WHAM's SMPL root in the W98 convention, not the shared trunk-up S0 decoder.
  - **Rt:** W98 thorax from the WHAM joints.
  - `spine_01`, the thighs, the calves and the left upper/lower arm are **recomputed** by the unchanged W102/W105 functions against the new parent.
  - Result: B state `acc6138c…`, all 240 frames supported, nothing filled.

**Scope and placement:**
- **Driven channels:** identical to A (Object rotation, `spine_01`, both legs, left arm).
- **Placement:** no Object location is keyed. A's convention is kept: the character rotates in place at the origin, and WHAM translation is unused.
- **B's status:** a separate new Animation Base. It is not an edit of A or W126V.
- **Constraints that do not carry over:** W126V's user world pins and accepted-edit constraints belong only to the historical accepted edit. They were not applied to B and are not claimed for it.

| Verification | Result |
| --- | --- |
| Rig/rest identity | rest snapshot `8519d243…` identical to A; same bones, scale 0.01, rest rotation; rig files hash-identical to W126 |
| Frame/timestamp mapping | 240 frames, Action = source − 78, 30 fps, 32 F-curves keyed 1–240, CONSTANT, 0 non-integer keys, data paths equal to A |
| Build vs independent readback | blend hash, value digest and per-frame world state identical |
| Python FK vs Blender | max 1.35 µm (gate 10 µm) |
| Bone lengths | max change 0.34 µm (A 0.33 µm) |
| Anatomical transfer | B Object step median / p95 / max = 0.144 / 1.162 / 4.576°, equal to WHAM's direct pelvis increments (W146A 0.144 / 1.162 / 4.576°) |
| A preservation | fresh A readback equals the historical W126 readback; 13 protected A/W126V/manifest files byte-identical before and after every Blender run |
| Reversibility | B lives in a separate ignored blend; A and W126V are untouched, so discarding B restores the prior state |

## 17. Positive and negative animation findings

The comparison video is 30 fps, 240 frames: source | A front | A side | B front | B side, with aspect-preserved source. It sits in `user_eval/W146B_wham_benchmark/` together with comparison sheets for the W144 events and the seven windows, and the A/B Object trajectories. The views are orthographic diagnostic views, not calibrated reprojections.

| Rig world behaviour | A | B |
| --- | ---: | ---: |
| Object rotation per frame, median / p95 / max | 2.84 / 26.96 / 76.42° | 0.14 / 1.16 / 4.58° |
| Left-shoulder steps >100 mm / >50 mm | 30 / 63 | 6 / 9 |
| W144 26→27 left shoulder | 549.8 mm | 15.2 mm |
| W144 22→23 | 515.5 mm | 6.6 mm |
| W144 170→171 | 189.7 mm | 2.3 mm |
| W144 176→177 (historical 244 mm reproduced) | 244.0 mm | 1.9 mm |

**Positive:**
- **Model orientation:** improved on 3DPW (sections 9–10).
- **Rig orientation:** B's pelvis owner holds the source's side facing, while A flips by up to 76° at Action 21–27 and 170–180.
- **Visible animation:** at the overhead lockout (Action 228–240), B's left arm is extended overhead as in the source, while A's stays near shoulder height. At the rack (25–28), B keeps the side pose while A rotates toward the camera.

**Negative / uncertain:**
- **Hinge (Action 10–16):** both A and B under-represent the source's forward trunk lean. The upper spine is outside the driven scope, and WHAM's own lean is modest.
- **B's six >100 mm shoulder steps** sit at Action 4–6, where WHAM's pelvis increments peak (4.6°). Whether this is genuine source motion is unresolved.
- **Reduced motion vs accuracy:** B's smoothness could in principle be reduced motion. Against that, the hand-elevation and trunk-lean ranges are kept or larger, and they correlate with A and with WHAM's wrist track.
- **Accuracy:** no S1 reference exists. The improvement over A is in rig orientation stability and agreement with the visible source; S1 accuracy is not established.

Human acceptance of B is separate from this Agent review and is pending.

## 18. Tests, resources and reproducibility

**Tests:** `tests/test_w146b_benchmark.py` has 18 tests. They cover:
- coordinate semantics, Rodrigues and the world round trip;
- the shared thorax definition;
- persistent branches, false rotations, turn preservation and timing;
- one-to-one association and identity switches;
- the confidence-limited association cost and the clustered bootstrap;
- deterministic population selection;
- GT isolation of the inference instrument and plan-field rejection;
- row unwrapping, the attribution segment and track slicing, and S1 window mapping;
- Action B adapter identity and parent-ownership recomputation.

**Test runs:**
- **RUN / PASS 18/18** in the W146A environment on vislab70.
- In the local Windows build venv, the two Action B tests pass. Two other tests fail there only because that venv has no `torch`.

| Resource | Amount |
| --- | --- |
| Primary GPU compute | inference 3,516.4 s + attribution replay 204.5 s = **3,720.9 s** |
| Cumulative with W146A (689.04 s) | 4,409.9 s of the 7,200 s budget |
| CPU evaluation | about 170 s (Phase 4) and about 130 s (Phase 5 scoring) |
| Blender | local, under 15 min |
| Paid compute, training, GVHMR, new candidates | none |

**Reproduction:**
- Frozen inputs, outputs and hashes are in the declaration and in `w146b_benchmark_result.json`.
- Private scratch on vislab70 `/ssd/nd/animcv-w146b.BUyoeMHV` holds the population, plan, frozen run, evaluation rows and attribution outputs.
- Windows `result/w146b` holds the B blend, readbacks and renders.

## 19. Separate judgments

- **H1 — comparative anatomical capability: PARTIAL.**
  - **vs S0: PASS** on all six gates.
  - **vs HMR 2.0b: PARTIAL.** Pelvis, thorax, turns and coverage improve. Relative thorax is non-inferior. The tail gate fails on 1 vs 0 false large pelvis rotations.
- **H2 — spatiotemporal information use: PARTIALLY SUPPORTED.** The bounded evidence shows strong dependence on visual features (an OOD stress result) and no detectable contribution from context beyond one second.
- **H3 — actual-rig utility: SUPPORTED at the Agent-review level for transfer and stability; UNRESOLVED for S1 accuracy and human acceptance.**
  - B transfers WHAM's state into the exact BaseRig with verified FK, ownership, scope and preservation.
  - It removes A's large false rotations while keeping the visible exercise articulation.

## 20. Overall W146 hypothesis verdict

**PARTIALLY SUPPORTED.**

Supported:
- The already executable WHAM candidate gives a clearly more accurate and more temporally reliable anatomical Human State than AnimCV's S0 on native-rate 3DPW TEST.
- It improves pelvis, thorax, facing and turn preservation over single-frame HMR 2.0b.
- Its stability on S1 transfers into the actual editable Animation Base without breaking rig contracts.

Not established:
- Strict superiority over HMR 2.0b in tails.
- Better pelvis-relative torso articulation than HMR 2.0b.
- A temporal (as opposed to visual) mechanism.
- S1 3D accuracy.
- Human acceptance of B.

The WHAM-vs-HMR 2.0b comparison also carries WHAM's 3DPW-train exposure as a disclosed confound. No subsequent batch, model choice or architecture change is recommended here.
