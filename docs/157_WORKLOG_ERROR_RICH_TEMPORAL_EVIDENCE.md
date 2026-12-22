# Worklog — Error-Rich Temporal Evidence and Semantic Encoder Feasibility (2026-12-23)

Batch 157 ran on branch `Dual_Stage_Generator`.

**Constraints kept:**
- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Not touched:
  - production code;
  - WHAM (checkpoint, outputs, Human Motion State);
  - legacy and `hmr_native` paths and W151 retargeting;
  - W149–W156 code, caches, heads, checkpoints and results.
- Read only: the W152 paired arrays, the W97 HMR 2.0b predictions, the W98 bank and the 3DPW / MPI-INF-3DHP data.
- No baseline was retrained and no threshold was fitted to TEST.

**Compute:**
- The human chose vislab70 RTX 3080 Ti (device index 1).
- No GPU job ran, because the declared Stage-0 rule stopped the batch before feature extraction. GPU 0 s against the 7,200 s cap.
- All work ran on vislab70 CPU (WHAM env). The RTX 3090 (device 0) and LabServer63 were not used.

**Downloads:** none of models, datasets or packages. The 3DHP MATLAB v7.3 annotations were converted to npz with the local h5py and copied back to vislab70.

Documents:
- [Frozen declaration](../examples/experimental_body_frame/w157_declaration_stage0.json). The freeze log holds three hashes:
  - `7c211ce9…` initial, 18:23Z;
  - `8ba6eaed…` amendment 1, 18:28Z;
  - `2b924501…` amendment 2, 18:34Z.
- [Aggregate evidence](../examples/experimental_body_frame/w157_result.json).
- Scripts: `w157_semantics.py`, `w157_census.py`, `w157_review.py`, `w157_evidence.py`.
- Tests: `tests/test_w157_temporal_evidence.py`.
- Review: `user_eval/W157_temporal_observability/` (private, gitignored).

## Summary

**Question.** Can neighbouring frames of the same actor provide valid extra evidence for spatial / motion relations that the centre frame hides, and does that help on real HMR errors?

**Stage 0** was built to answer this before any learning:
- an error-rich real-error census across estimators and datasets;
- a per-episode temporal-observability class (A / B / C / D);
- an oracle comparison, "centre truth only" vs "centre or nearest observable context truth".

The declared selection rule then decided whether Stage 1 would run.

**Result:**
- **The error population is no longer the bottleneck.** HMR 2.0b (single frame, no 3DPW in training) on 3DPW VAL gives 161 independent limb-error episodes from 12 sequences. 3DPW TEST gives 486 more, and MPI-INF-3DHP 174. WHAM's errors stay rare (W156).
- **Temporal evidence exists for a minority of real errors.**
  - Of the TRAIN/VAL limb-error episodes: 34 % are observable in the centre frame (A), and 12 % are hidden in the centre but visible in a context frame (±0.67 s) in a similar configuration (B).
  - Another 37 % have no such frame (C_ext 7 %, C 30 %), and 16 % have reference/observation mismatch (D).
  - TEST is similar: A 43 %, B 12 %, C_ext + C 42 %. 3DHP has almost no B (2 %).
- **Errors concentrate where context does not help.** The per-unit limb error rate (TRAIN/VAL) climbs with how long the limb stays hidden:

  | Class | Limb error rate |
  |---|---|
  | A | 1.0 % |
  | B | 3.3 % |
  | C_ext | 5.1 % |
  | C | 16.4 % |
  | D | 14.1 % |

- **Even a perfect neighbour-truth oracle is a poor error detector at the natural error rate.** Temporal-oracle precision on TRAIN/VAL:
  - relation (R) 0.11;
  - articulation / L-R (J) 0.23;
  - motion discontinuity (M) 0.02;
  - orientation (O) 0.65, but O has only 17 independent episodes (rule: 20).
- **When the oracle borrows a context frame, the borrowed relation is usually not the centre's.** Corrective rate from context: R 0.08, J 0.73, O 0.5.
- **No family was eligible.** By the declared rule, Stage 1 (frozen vision / VLM features and temporal readouts) and Stage 2 were **not run**.

| Required evidence | Verdict |
|---|---|
| 1. Real error causes and population | **Success.** Error-rich real population established: HMR 2.0b 3DPW + 3DHP, WHAM 3DPW. Synthetic-rendered estimator errors NOT EVALUATED (no rendered BEDLAM images on disk). |
| 2. Centre / clip observability | **Partial.** B (context-recoverable) 12 % of limb-error episodes; C + C_ext 37 %; geometry-based, with 26 review sheets for human confirmation. |
| 3. Feature-wise semantic recoverability | **Not run** (declared stop). |
| 4. Causal utility of temporal context | **Not supported** at the oracle level for R / J / M (low precision, low corrective rate). **Inconclusive** for O (17 < 20 episodes). Learned-reader causality not tested. |
| 5. Discrimination of real errors | **Not supported** for oracles and HMR quality cues: oracle precision ≤ 0.23 except O; HMR 2.0b cue A1 recall 0.06–0.12 for limb errors at its VAL-chosen threshold. |
| 6. Corrective evidence | **Partial.** Context-borrowed labels are correct for articulation (0.73–0.83), not for relation (0.08–0.29). |
| Completion: do neighbouring frames give valid extra evidence for real HMR errors? | **Not supported** for limb relation, articulation and motion discontinuity in these populations. **Inconclusive** for body orientation. |

## 1. Populations, identity and overlap

| ID | Estimator (frozen) | Data | Rows | Role | Training overlap |
|---|---|---|---|---|---|
| P_W | WHAM (W146A: `wham_vit_bedlam_w_3dpw`, camera-local) | 3DPW, W152 windows, every frame | TRAIN 3,980 / VAL 655 / TEST 4,876 | selection (TRAIN, VAL), descriptive TEST | 3DPW TRAIN is in WHAM's training data, so TRAIN errors are not held out |
| P_H | HMR 2.0b (W97, 4D-Humans `efe18def`, single frame) | 3DPW VAL (every 3rd frame), TEST (every 5th) | VAL 3,407 / TEST 7,076 | selection (VAL), descriptive TEST | none listed for 3DPW |
| P_X | HMR 2.0b | MPI-INF-3DHP test TS1–TS6, official valid rows (TS1–4 25 fps every 10th frame, TS5–6 50 fps every frame) | 2,728 | descriptive TEST only | HMR 2.0b trained on 3DHP train S1–S8 (same studio as TS1–4); TS actor identity vs S1–S8 not stated |

Not evaluable:
- **Real estimator errors on a synthetic-rendered dataset.** BEDLAM on vislab70 has labels/GT only and no rendered images, and downloading was not authorized.
- **The legacy S0 lifter.** It is excluded: it is a 2D→3D lifter, not an RGB HMR.
- **New WHAM inference.** None was run; it costs ~0.5 s/frame.
- **Synthetic perturbations.** None were used.

**Integrity** (all declared checks passed; `integrity.json` on vislab70):
- **3DPW reference** (sequence-file `jointPositions` → camera via `cam_poses` → 17 joints):
  - Equals the W98 bank `target_3d` exactly on 3,000 random rows (max joint difference 0.0 m).
  - Equals the W152 FK reference to 5e-8 m on 12,087 frames.
- **Actor identity:**
  - Bank `input_2d` equals the sequence-file `poses2d` of the same actor to 2e-4 px.
  - All 13,211 HMR rows match their bank sample (sequence, actor, frame).
- **Frame / camera correspondence:**
  - The reference projection agrees with confident shipped OpenPose detections: median distance 1.6 % of person size; 0.9 % of joints exceed 10 %.
  - Image count equals the frame count for all 60 sequences.
- **3DHP:**
  - A per-sequence pinhole fit to `annot2` / `annot3` leaves a 0.04–0.12 px median residual.
  - Row → image mapping follows the W83-resolved offsets (TS3 −1).
- **HMR 2.0b camera alignment:** crop-camera joints are rotated onto the full-camera ray through the box centre. This lowered the VAL median torso error from 11.2° to 10.1° (declared check: must not increase).
- **Amendment 1** (before any census result):
  - The declared check "3DPW `img_frame_ids` == 0..T−1" was a misreading of the data format. The ids are 60 Hz frame ids (steps 2–3).
  - Four sequences have one larger gap (22–66 at 60 Hz): `downtown_car_00`, `downtown_bus_00`, `outdoors_climbing_02`, `outdoors_crosscountry_00`.
  - The check became: image count == frames, plus reference-projection agreement.

## 2. Contract

- **Skeleton:** 17-joint FrameBank, camera frame, root-relative.
- **Units:** limb (mean segment-direction error) and torso (hip-frame geodesic). ERRONEOUS ≥ 30°, NORMAL < 15° (W156).
- **Motion unit:** the estimator's segment-direction change minus the reference change over dt. dt is 0.2 s for 3DPW, 0.4 s for 3DHP TS1–4 and 0.2 s for TS5–6.
- **Families** (W156 bands):
  - R relation: placement signs in the body frame;
  - O orientation: facing bins, pitch, twist;
  - J articulation: bend class or L-R swap;
  - M motion: end-effector displacement.
- **Episodes:** erroneous units of one population, actor track and unit, joined by single linkage when ≤ 0.5 s apart. Adjacent frames are never counted as independent cases.
- **Observability** (GT geometry, detector independent; never a model input):
  - A joint is hidden when a body-segment capsule of the same or another annotated actor lies in front of it by more than the capsule plus joint radius, or when the joint projects outside the image.
  - Limb observable = its three joints visible.
  - Torso observable = at least 3 of 4 torso joints in the image and not hidden by another actor.
  - Agreement with the shipped-detector cue (OpenPose conf ≥ 0.3) is 0.81–0.89. Confidence alone never decides.
- **Classes:** A / B / C_ext / C / D as in the summary.
  - Context = 8 offsets of ±1/6 … ±4/6 s, the planned Stage-1 window.
  - Similar = both body-frame segments within 20° (torso: body-frame geodesic ≤ 20°).
  - D = a confidently detected (≥ 0.5) limb joint more than 10 % of person size from the reference projection. Not assessable on 3DHP.
- **Oracles:**
  - Centre: the reference label, only when the unit is observable in the centre frame.
  - Temporal: the centre reference label if observable, else the label of the nearest observable context frame. It never uses centre similarity.
  - Unrestricted: the centre reference regardless of observability; descriptive only.
- **Selection** (TRAIN/VAL pooled; TEST and P_X not read):
  - Eligible = temporal precision ≥ 0.5, FP on normal ≤ 0.05, and ≥ 20 episodes from ≥ 5 sequences.
  - Score = episodes caught by the temporal oracle.
  - Stage-1 temporal gate = ≥ 5 temporal-only episodes and episode catch ≥ 0.15.
  - No eligible family ⇒ stop: no feature extraction and no decoder training.

## 3. Error population and diversity

| Population | Frames / seq | MPJPE median | Torso median | Erroneous rate: L arm / R arm / L leg / R leg / torso | Limb-error episodes (seq) | Torso episodes |
|---|---|---|---|---|---|---|
| P_W TRAIN | 3,980 / 30 | 37 mm | 6.9° | 3.7 / 1.7 / 0.1 / 0.1 / 0.4 % | 30 (10) | 4 |
| P_W VAL | 655 / 5 | 42 mm | 6.8° | 1.2 / 0.5 / 0 / 0.2 / 0.6 % | 4 (1) | 1 |
| P_H VAL | 3,407 / 12 | 56 mm | 10.1° | 7.8 / 9.9 / 1.5 / 2.0 / 1.1 % | 161 (12) | 12 |
| **TRAIN/VAL pooled** | 8,042 / 36 | 46 mm | 8.1° | 5.3 / 5.1 / 0.7 / 0.9 / 0.7 % | **195 (20)** | **17 (8)** |
| P_W TEST (descriptive) | 4,876 / 9 | 52 mm | 7.6° | 0.7 / 1.1 / 0.8 / 0.8 / 0.0 % | 36 (6) | 1 |
| P_H TEST (descriptive) | 7,076 / 24 | 64 mm | 10.4° | 7.1 / 6.6 / 3.3 / 3.2 / 0.7 % | 486 (23) | 31 |
| P_X 3DHP (descriptive) | 2,728 / 6 | 100 mm | 12.6° | 7.3 / 9.6 / 1.3 / 1.6 / 4.8 % | 174 (6) | 48 |

Notes:
- Arms dominate the limb errors.
- The 3DHP torso rate is inflated by the joint-definition difference (3DHP hip/neck landmarks vs SMPL joints). The 3DHP limb metrics are the reliable ones.
- Motion-discontinuity episodes: TRAIN/VAL 41 (11 sequences), 3DPW TEST 59, 3DHP 24.

## 4. Temporal observability

**Limb-error episodes by class:**

| Population | A | B | C_ext | C | D |
|---|---|---|---|---|---|
| TRAIN/VAL (195) | 67 (34 %) | 24 (12 %) | 13 (7 %) | 59 (30 %) | 32 (16 %) |
| 3DPW TEST (522) | 225 (43 %) | 65 (12 %) | 85 (16 %) | 133 (25 %) | 14 (3 %) |
| 3DHP (174) | 68 (39 %) | 3 (2 %) | 34 (20 %) | 69 (40 %) | n/a |

**Limb error rate per class** (erroneous units / all units of the class):

| Population | A | B | C_ext | C | D |
|---|---|---|---|---|---|
| TRAIN/VAL | 1.0 % (24,298) | 3.3 % (2,850) | 5.1 % (1,611) | 16.4 % (2,538) | 14.1 % (871) |
| HMR 2.0b VAL | 2.2 % | 5.8 % | 11.6 % | 25.9 % | 16.4 % |
| 3DPW TEST | 1.6 % | 4.5 % | 8.8 % | 23.0 % | 14.2 % |
| 3DHP | 3.3 % | 10.7 % | 9.2 % | 10.2 % | n/a |

What the tables show:
- Among all centre-hidden limb units, 41 % (TRAIN/VAL) and 42 % (3DPW TEST) are B. In 3DHP, 9 % are.
- So context evidence is common for hidden limbs in general. The real errors, however, sit mostly in the long-hidden C units: 43 % of erroneous limb units on TRAIN/VAL, against 8 % of all units.
- Body orientation: 17 TRAIN/VAL episodes (A 11, B 2, C 4). 3DPW TEST has 32 (A 30, B 2). 3DHP has 48, all A.

## 5. Oracle utility: centre vs temporal (TRAIN/VAL pooled, natural error rate)

| Family | Oracle | Precision | Precision vs normal | Recall | FP on normal | Episodes caught (of) | Temporal-only episodes (B) |
|---|---|---|---|---|---|---|---|
| R relation | centre | 0.10 | 0.17 | 0.10 | 0.018 | 45 (195) | |
| | temporal | **0.11** | 0.17 | 0.24 | 0.041 | 93 | 48 (12) |
| J articulation | centre | 0.27 | 1.00 | 0.16 | 0.000 | 69 | |
| | temporal | **0.23** | 0.43 | 0.32 | 0.015 | 105 | 36 (10) |
| O orientation | centre | 0.62 | 0.68 | 0.22 | 0.0008 | 5 (17) | |
| | temporal | **0.65** | 0.71 | 0.26 | 0.0008 | 6 | 1 (1) |
| M motion | centre | 0.003 | 0.003 | 0.03 | 0.025 | 2 (41) | |
| | temporal | **0.02** | 0.02 | 0.28 | 0.038 | 13 | 11 (5) |

- **Selection:** no family eligible.
  - R, J and M fail on precision.
  - O fails on episodes (17 < 20; 8 sequences).
  - The conclusion does not depend on the precision definition. Against normal units only, the temporal precision of R / J / M is 0.17 / 0.43 / 0.02.
- **Sequence-cluster 95 % CI of temporal precision:** R [0.05, 0.16], J [0.15, 0.30], M [0.005, 0.035], O [0.20, 1.0].
- **Temporal-only catches are mostly not B:**
  - R: of 48, only 12 are B. 23 are C, where no similar observable frame exists, so the borrowed label is from a different configuration.
  - J: 10 of 36 are B.
- **Corrective rate:** among erroneous units the temporal oracle flagged, how often the borrowed label equals the centre reference label.

  | Family | From context (TRAIN/VAL) | From context (3DPW TEST) | Centre-sourced |
  |---|---|---|---|
  | R | 0.08 | 0.28 | 1.0 by construction |
  | J | 0.73 | 0.77 | 1.0 by construction |
  | O | 0.5 (2 units) | | |

- **3DPW TEST (descriptive)** repeats the pattern. Temporal precision: R 0.13, J 0.19, M 0.009, O 0.73 (32 episodes, FP 0.0001).
- **3DHP (descriptive):** temporal precision R 0.16, J 0.48 (FP 0.004), O 0.25.

## 6. Condition A: existing HMR quality cues (no learning)

- **A1, the estimator's own instability:** change to its ±dt neighbouring samples. The threshold was chosen on each population's VAL as the smallest of {15…90}° with FP ≤ 0.05: limbs 45°, torso 30°.
- **A2, shipped-detector low confidence** (3DPW only).

| Population / family | A1 precision / recall / FP | A2 precision / recall / FP |
|---|---|---|
| HMR 2.0b VAL, limb (R/J units) | 0.16 / 0.12 / 0.032 | 0.22 / 0.47 / 0.060 |
| HMR 2.0b VAL, motion | 0.07 / 0.84 / 0.032 | 0.02 / 0.58 / 0.096 |
| HMR 2.0b TEST, limb | 0.26 / 0.06 / 0.007 | 0.17 / 0.52 / 0.077 |
| HMR 2.0b TEST, motion | 0.23 / 0.79 / 0.007 | 0.02 / 0.78 / 0.13 |
| WHAM TRAIN, limb | 0.05 / 0.25 / 0.057 | 0.08 / 0.86 / 0.11 |
| 3DHP, limb | 0.10 / 0.36 / 0.16 (VAL τ transferred) | n/a |

- Instability does find discontinuities, as it measures nearly the same quantity.
- It finds few static limb errors.
- Low detector confidence covers about half of the limb errors at a 6–11 % false-flag rate.

## 7. Completion questions

1. **Does information from neighbouring frames provide valid additional evidence for real HMR errors?**
   - **Limb relation, articulation / L-R and motion discontinuity: not supported here.**
     - Context evidence exists for about 12 % of real limb-error episodes.
     - Even perfect knowledge of the nearest observable reference flags errors with precision ≤ 0.23 at the natural error rate.
     - For relation, the borrowed label matches the hidden centre relation in only 8–28 % of flagged cases.
   - **Body orientation: inconclusive.** Precision 0.65–0.73 and FP ≈ 0.001, but 17 TRAIN/VAL episodes, below the declared 20. Context adds one episode over the centre oracle.
2. **Where can the current limit be attributed?**
   - **Source observability: the largest identified share.**
     - 37 % (TRAIN/VAL), 42 % (3DPW TEST) and 59 % (3DHP) of limb-error episodes have no observable similar configuration within ±0.67 s.
     - Their error rate is 16–23 % per unit (3DPW), against 1–2 % for observable units.
     - Reference uncertainty (D) adds 16 % on TRAIN/VAL; it is mostly HMR 2.0b VAL, 3 % on TEST.
   - **Error / label definition** also limits utility. Most J / R oracle flags fall in the 15–30° intermediate band (J centre precision 0.27 against 1.00 vs normal units).
   - **Feature representation, temporal processing, decoder and training/data generalization: not assessable in W157.**
     - Stage 1 was not run, so no learned reader was measured on these populations.
     - Historical W155/W156 results remain the only evidence on those factors: vision features ≥ VLM latent, readers overfitting a small TRAIN set. W157 neither confirms nor revises them.

## 8. Limits and alternative explanations

- **Geometric observability is a proxy.**
  - Capsules model the annotated actors only. They miss clothing, objects (benches, chairs in 3DHP) and un-annotated passers-by.
  - Agreement with the detector cue is 0.81–0.89.
  - The 26 review sheets are for human confirmation and have not yet been reviewed.
- **3DHP:**
  - Annotation rows outside `valid_frame` were used only as observability evidence frames. Their pose statistics match the valid rows.
  - No detector exists for D.
  - Joint definitions differ from SMPL, which affects the torso.
  - TS1–4 estimates are 0.4 s apart.
- **HMR 2.0b sampling.** VAL rows are every 3rd frame and TEST rows every 5th. Episodes are joined over ≤ 0.5 s, so a long error is one episode however many rows it spans.
- **Error thresholds** (30° / 15°) and family bands are W156's and were not retuned. A different definition would change the precision figures. The selection outcome holds under the normal-only precision as well.
- **Oracles bound what perfect evidence could do.** They do not measure a learned reader. A learned temporal reader could still differ, but it could not exceed the information the temporal oracle had, except through motion inference across frames. That inference was not tested.
- **The O family's sample** is 17 TRAIN/VAL episodes in 8 sequences, mostly multi-person and dancing scenes. 3DPW TEST has 32 more episodes, but TEST cannot be used for selection.

## 9. Tests, resources, reproduction

**Tests:** `tests/test_w157_temporal_evidence.py`, 12 passed. The W156 suite still passes (28 with W157).

| Contract | Test |
|---|---|
| Body frame, yaw, torso error | `test_body_frame_and_yaw` |
| Limb error, L-R swap, relation labels | `test_limb_errors_swap_and_relation` |
| Discontinuity and motion flags | `test_discontinuity_and_motion_status` |
| Geometric occlusion (self, other actor, out of image) | `test_geometric_occlusion` |
| A/B/C_ext/C/D class and episode linkage | `test_temporal_class_and_episodes` |
| Label propagation (centre first, nearest context next, no centre similarity) | `test_label_propagation_prefers_centre_then_nearest` |
| Crop-camera → full-camera ray rotation | `test_camera_ray_rotation` |
| SMPL / 3DHP / OpenPose joint maps, bank axis conversion | `test_joint_maps` |
| Selection eligibility and Stage-1 gate arithmetic | `test_selection_rule_and_gate` |
| Episodes not frames; class of the largest-error unit; oracle counts | `test_family_report_counts_episodes_not_frames` |
| Condition-A threshold rule | `test_condition_a_tau_rule` |
| Committed evidence: final declaration = last freeze, amendments before TEST, integrity checks, stop follows the rule, GPU 0, aggregates only | `test_result_evidence_contract` |

Not run:
- Training contracts (gradient, frozen parameters, eval mode, checkpoint selection): no training took place.
- Full production regression: no production code changed.
- Real 3DPW / 3DHP arrays inside pytest: private on vislab70.

**Resources:**
- GPU 0 s.
- CPU on vislab70:
  - reference tracks + integrity ~2 min;
  - TRAIN/VAL census ~3 min (×2, the second with the amendment-2 additions; the selection was identical);
  - TEST census ~15 min;
  - review renders ~12 min.

**Reproduction** (vislab70 `/ssd/nd/animcv-w157`, WHAM env python):

```
python w157_census.py gt                     # tracks + integrity.json
python w157_census.py cross                  # cross checks (bank / HMR rows / W152 / projection)
python w157_census.py census --part trainval # selection (TEST not read)
python w157_census.py census --part test     # descriptive, after the stop (amendment 2)
python w157_review.py                        # review sheets
python scripts/w157_evidence.py              # local, from result/w157/
```

**Private on vislab70, not committed:**
- reference tracks;
- per-unit tables (`units_*.npz`);
- full census JSONs with episode lists;
- the converted 3DHP annotations;
- review renders.

**Visual review:** `user_eval/W157_temporal_observability/`, 26 sheets.
- 15 TRAIN/VAL and 11 TEST.
- Classes A / B / C_ext / C / D across R / J / O / M.
- Each sheet shows 9 consecutive source frames (±0.67 s) with reference and estimate overlays, GT-geometry visibility per frame, shipped detections, and front / side skeletons of the centre frame.
