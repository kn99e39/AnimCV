# Worklog — Holistic Spatiotemporal Human Understanding: Whole-body VLM Capability Audit and HMR Complementarity (2026-12-14)

Batch 148 ran on branch `Dual_Stage_Generator`, starting from `50db127` (W147).
- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md` and `scripts/batch_automation.py` were not edited by this batch. `docs/next_batch.md` was changed during the session (12:07 KST, to "Currently Not Using Automation."). That change is not this batch's and is left uncommitted.
- Pretrained weights are unchanged. Nothing was trained apart from diagnostic ridge probes, and the W147 adapter was not used.

[Frozen declaration](../examples/experimental_body_frame/w148_declaration.json) · [Aggregate evidence](../examples/experimental_body_frame/w148_capability_result.json)

**Overall.**
- **Whole-body structure:** the frozen Qwen3-VL-8B-Instruct (NF4) does not read out whole-body human structure from a single 512×512 RGB crop.
  - Its own 2D skeletons score **PCK@0.10 0.32 on NEW**. That is *below* a constant mean-pose baseline (0.49).
  - Left/right assignments are at chance (**swap rate 0.48**).
  - Its 3D skeletons are nearly image-independent templates: 99.5% place both ankles above the pelvis.
- **Pair relations are not interpretable, even with geometry supplied:** answers are dominated by a few fixed codes (`LUD` alone is 35% of 10,922 answers). Accuracy stays at or below chance under every input condition, including explicit oracle 3D numbers (D). The result is therefore a readout failure that no input condition removes; it cannot be read as evidence about perception.
- **Orientation:** facing is at the 8-sector chance level. Knee flexion is the only field clearly above chance (0.65–0.70 on NEW).
- **Temporal direction:** the model does not respond to frame order. Reversing the 5 frames changed 1.4% of answers correctly; 84% stayed identical.
- **Probes on frozen hidden states:** these recover image-plane left/right relations above the pixel baselines (+0.15). They recover depth relations, facing, localization and root-relative depth no better than the majority, position-only or mean baselines under the declared probe family.
- **WHAM/HMR complementarity:** this was not measurable at the declared power. WHAM was wrong on only 11 determined DEV relations (declared minimum 30). Where HMR 2.0b was wrong on NEW (90 relations), the VLM was right on 19%.

| Hypothesis | Declared verdict | Reading |
|---|---|---|
| H1 Whole-body joint grounding | **NOT SUPPORTED** | Every component fails. Localization is below a mean-pose baseline, and left/right is at chance. |
| H2 Relational / 3D / temporal understanding | **NOT SUPPORTED** (0/5 components) | Readout is degenerate under all input conditions. Explicit 3D does not rescue it. |
| H3 Latent recoverability (probes) | **NOT SUPPORTED** (0/3 families) | Only image-plane L/R exceeds the pixel baselines, and it is not a declared family. Localization margin over the pixel probe is uninformative (see §16). |
| H4 WHAM/HMR complementarity | **NOT SUPPORTED** (underpowered) | 11 WHAM-wrong relations, below n ≥ 30. The F condition harms more WHAM-correct relations than it fixes. |

---

## 1. Revisions to the declared plan (all disclosed)

| # | When | What changed | Effect on evaluation |
|---|---|---|---|
| R1 | Stage 0 (PROBE only; 72 items, before any evaluation item) | SK2D and SK3D answers were cut at the 300/330-token caps (7/8 and 4/8), so the caps were raised. Recorded in the declaration's `preflight_corrections`. | None on labels, prompts or populations. |
| R2 | In-run, after 185/3,365 responses (302 s), before any response was compared with a label | Text-only D answers were multi-line JSON truncated at 110 tokens. All caps were raised (SK2D 450, SK3D 520, REL 200, ORI 220, TEMP 220, MATCH 64, REGION 40). The 31 capped responses were discarded and re-run; 154 uncapped ones were kept (greedy, so a larger cap leaves them unchanged). Recorded in the declaration amendment: first freeze `af603e61…`, amended `99dd4bf5…`. | `items_eval` hash changed to `4e9a5501…`. Nothing else changed. |
| R3 | After 3,362/3,365 responses | **The human stopped the run on LabServer63.** The Qwen image and HF snapshot were migrated to vislab70 and verified there: RootFS layer digests are identical, and an rsync dry run found 0 differing files. The last 3 responses (TEMP items), the feature capture and the probes then ran on vislab70. | Same GPU model on both hosts (RTX 3080 Ti); same image, snapshot and code (md5 identical). The 3 TEMP responses come from a different host, which is disclosed. Greedy decoding on a different driver/host may differ in rare tokens. |
| R4 | Feature cache | The declaration names LabServer63 as the cache location. The cache was actually written to vislab70 `/ssd/nd/animcv-w148/feat`. | Location only. The cache is private and not committed. |
| R5 | **After** the official outcomes were inspected | Added `scripts/w148_posthoc.py`, which reports REL slot-letter usage, answer diversity and SK3D per-axis correlation. | **Post-hoc exploratory.** No metric, threshold, parser, prompt, population or judgment was changed. |

No model, prompt, threshold, input condition, population, probe capacity, counterfactual or acceptance criterion was changed after outcomes were seen.

## 2. Preserved evidence

- W146B and W147 declaration and result files are pinned by SHA-256 (`c497d0d3…`, `756d3821…`, `b9745521…`, `8922e6e9…`). `test_historical_evidence_preserved` passes locally.
- No historical Worklog, evidence file or Production, Camera Geometry, Generator, rig, WHAM or S0 source was edited.

## 3. Data and rights

| Source | Use in W148 | Rights note |
|---|---|---|
| 3DPW (official full release, vislab70) | NEW (15 unused TEST sequences), DEV (W146B clips), PROBE (train + validation) | Non-commercial scientific research. **Diagnostic probe fitting was authorised by the human on 2026-12-14** for 3DPW and MPI-INF-3DHP. Probe weights and features stay private. |
| MPI-INF-3DHP test (TS1–TS6) | HDHP (48 targets) | Research use. Measured mocap GT; no thorax joint. |
| WHAM outputs (W146B) | DEV comparison and the F condition | Run in W146B; no WHAM run in W148. |
| HMR 2.0b historical predictions | Secondary comparison on NEW and DEV | Historical cache, hash-pinned in W146B. |
| Qwen3-VL-8B-Instruct | Frozen evaluation | Apache-2.0. |
| YOLOv8x (frozen, from the WHAM release) | Runtime person crops | Used as-is. Reference IoU association is evaluation-only. |

- **Committed:** code, the declaration and an aggregate evidence JSON. The evidence JSON has no item ID, sequence name, image, reference coordinate, feature, probe weight or model asset (checked by grep).
- **Review sheets:** in the git-ignored `user_eval/W148_wholebody_vlm/`.
- **Open question carried from W147:** whether 3DPW permits model training. W148 performed no adaptation.

## 4. Contract

The full contract is frozen in the declaration and implemented in `scripts/w148_contract.py`.
- **Joints:** 17 joints in W93 order (3DPW via the SMPL24 mapping; 3DHP via the 17-joint universal skeleton, where spine is mid-spine and thorax is unavailable).
- **Pairs:** all 136 unordered joint pairs in five categories: adjacent 16, symmetric 6, cross-body 30, upper–lower 36, other 48. Joints fall into six body regions.
- **Coordinates:** canonical camera frame (X right, Y depth away, Z up). Prompt view axes are x right, y up, z toward the camera; the model answers in cm, and supplied numbers are in mm. 2D is 0–1000 inside the crop.
- **Labels:** relations are H (image left/right), V (up/down) and Z (nearer/farther), with tolerance bands that make a relation **undetermined** when too close to call: image-plane 0.03 × extent, depth 60 mm, view-3D 50 mm. Undetermined references are scored only for abstention.
- **Orientation:** 8 facing sectors (margin 7.5°) for hips and chest. Lean (upright < 15°, bent > 30°), twist (none < 8°, turned ≥ 20°), elbow and knee flexion (straight ≤ 20°, bent ≥ 45°), and wrist/ankle front/back (±0.10 m).
- **Temporal:** per-joint movement (0.10 m move / 0.04 m still), turn (25° / 8°), and wrist pattern over a 5-frame, 0.8 s window.
- **Parsing:** strict. Malformed slots are INVALID and never repaired (tested).

## 5. Coverage

| Readout × condition | Responses | Parse status |
|---|---|---|
| SK2D A (NEW / HDHP / DEV) | 105 / 48 / 64 | all VALID |
| SK3D A, C | 105 + 48 + 64; 105 + 48 | all VALID |
| ORI (A, A_mirror, B, C, D, F) | 856 | 854 VALID, 2 PARTIAL |
| REL A NEW | 105 | 14 VALID, 66 PARTIAL, 25 INVALID |
| REL D NEW | 105 | **0 VALID**, 59 PARTIAL, 46 INVALID |
| TEMP B / G_reversed / G_static | 105 each | 97 / 97 / 105 VALID |
| MATCH E | 608 | all VALID |
| REGION F_alt | 173 | all VALID |

- **Totals:** 3,365 responses (3,855 items including 490 PROBE feature-only targets).
- **Populations:** NEW 105 targets / 15 sequences; HDHP 48 / 6; DEV 64 / 9; PROBE 490 / 35.
- **Why REL is often PARTIAL or INVALID:** the depth slot. See §15.

## 6. Representation audit (pre-registered, input side)

From `result/w148/representation.json` (aggregate in the evidence):
- **Joints inside the crop:** NEW 0.985, HDHP 1.00, DEV 0.994. Median person extent is ≈ 670/1000 of the crop.
- **Token resolution:** a 512 px crop becomes a 16×16 grid of 256 LLM tokens of 32 px each, verified at the patch embedding (6/6). The median separation between the joints of a pair is 3.6 tokens. Bilateral joints rarely share a token cell (hips 24% on NEW, other joints ≤ 8%).
- **Other people:** 44% of NEW crops contain another person (HDHP 0%).
- **Determinate reference fraction (NEW):** H 0.82, V 0.95, Z 0.79. Facing is 0.65 (hips) and 0.59 (chest). On 3DHP, lean is never determinate (0.00).
- **Condition B:** its crop is 1.05× the A crop scale.

**Reading:** the visual tokenisation does not, by itself, prevent per-joint readout. Most joints are in view, and pairs are several tokens apart.

## 7. Population and split limitations

| Limitation | Type |
|---|---|
| NEW has only 15 sequences and 105 targets. Cluster-bootstrap intervals are wide, e.g. SK2D PCK@0.10 0.32 [0.27, 0.37]. | measurement |
| 3DPW references are **fitted SMPL** (IMU + video), not measured GT. 3DHP is measured mocap but lacks a thorax joint and a usable lean reference. | measurement |
| 44% of NEW crops contain another person. Target identity is judged by an evaluation-only IoU association. | raw observation |
| DEV are the 9 W146B clips: development data that earlier batches already inspected. | supervision / measurement |
| PROBE has 490 frames from 35 sequences. That is a small fitting set for 256-dimensional ridge probes, and 10 selected frames had no detection. | supervision |
| WHAM was correct on 963 of 974 determined DEV relations, so only 11 WHAM-wrong cases exist for H4. | measurement |

## 8. Frozen VLM configuration

- **Model:** `Qwen/Qwen3-VL-8B-Instruct` at revision `0c351dd0…`, NF4 4-bit weights, bf16 compute, transformers 4.57.6, greedy decoding.
- **Image:** `animcv-qwen3vl:cu124` (torch 2.4.1+cu124, bitsandbytes 0.45.5), offline HF cache.
- **Processor:** Qwen2VLImageProcessorFast with patch 16 and merge 2. A 512² crop gives 256 visual tokens in raster order.
- **Batching:** batch 8 for single-image items and 4 for multi-image items. Multi-image prompts interleave `Frame k:`.
- **Prompts:** each prompt states the anatomical left/right convention explicitly ("a person facing the camera has their left side on the image right"). Every task prompt is frozen in `w148_contract.py`.

## 9. Input-condition results (REL, NEW unless noted)

Balanced accuracy counts INVALID answers as wrong. Selective accuracy covers answered relations only. Both are given against determined references; coverage = share answered.

| Condition | H bal / sel | V bal / sel | Z bal / sel (coverage) |
|---|---|---|---|
| A — RGB | 0.38 / 0.42 | 0.41 / 0.51 | 0.28 / 0.51 (0.55) |
| A_mirror | 0.40 / 0.45 | 0.41 / 0.48 | 0.26 / 0.51 (0.52) |
| B — 5 frames | 0.41 / 0.44 | 0.42 / 0.52 | 0.29 / 0.51 (0.58) |
| C — RGB + oracle 2D | 0.48 / 0.54 | 0.45 / 0.50 | 0.18 / 0.53 (0.33) |
| D — oracle 3D numbers, no image | 0.50 / 0.57 | 0.34 / 0.48 | 0.16 / 0.49 (0.34) |
| F — RGB + WHAM 3D (DEV) | 0.45 / 0.52 | 0.48 / 0.53 | 0.15 / 0.51 (0.30) |
| Blind label prior (majority per pair) | 0.60 | 0.96 | 0.66 |

- The blind per-pair prior beats every input condition on every axis.
- Supplying exact 2D (C) or exact 3D (D) moves H from 0.38 to about 0.50. It does not move V above chance; V is nearly always determined by the oracle numbers.
- HDHP and DEV follow the same pattern (evidence JSON `analysis.rel`).

Orientation, 8-sector facing (chance 0.125; majority-prior balanced 0.12):

| Condition | hips facing | chest facing | lean | twist | knees (l/r) |
|---|---|---|---|---|---|
| A NEW | 0.15 | 0.17 | 0.58 | 0.50 | 0.65 / 0.69 |
| B NEW | 0.24 | 0.31 | 0.57 | 0.42 | 0.67 / 0.68 |
| C NEW | 0.26 | 0.26 | 0.47 | 0.50 | 0.60 / 0.62 |
| D NEW (oracle 3D + native rotations) | 0.20 | 0.19 | **0.04** | 0.31 | 0.50 / 0.50 |
| F DEV | 0.22 | 0.31 | 0.37 | 0.44 | 0.53 / 0.52 |

## 10. Joint localization and identity

**SK2D (condition A)**

| | NEW | HDHP | DEV |
|---|---|---|---|
| PCK@0.05 / 0.10 / 0.20 | 0.11 / **0.32** / 0.68 | 0.11 / 0.34 / 0.70 | 0.09 / 0.28 / 0.62 |
| Mean-pose baseline PCK@0.10 | **0.49** | 0.38 | 0.39 |
| Left/right swap rate | 0.48 | 0.49 | 0.62 |
| Target identity in multi-person crops | 0.91 (n = 46) | — | 1.00 (n = 35) |

- **By region (NEW, PCK@0.10):** legs 0.49 / 0.57; head and neck 0.28; trunk 0.24; arms 0.20 / 0.15. Spine and thorax score 0.08, which is partly a definition mismatch with SMPL spine3 (measurement).
- **Visibility:** joints are flagged visible 99% of the time, including 88% of out-of-crop joints. The flag is uninformative.
- **Identity:** the model keeps to the target person (0.91), but it does not localize that person's joints.

**SK3D**

| | NEW | HDHP | DEV |
|---|---|---|---|
| A: MPJPE / scale-fitted MPJPE (mm, median) | 584 / 378 | 739 / 378 | 545 / 385 |
| C (oracle 2D supplied): scale-fitted | 307 | 363 | — |

- **Best-fit scale is negative:** the median is −0.50 on NEW (see §15).
- **Bilateral symmetry error is 0:** the output skeletons are perfectly symmetric templates.
- **Depth relations derived from the model's own 3D:** coverage 0.22, selective accuracy 0.58.

## 11. Pairwise relation matrices

- **Where:** joint × joint and region × region matrices for every condition and population are in `analysis.rel_matrices`.
- **Region cells on NEW A:** balanced accuracy ranges 0.00–0.58 (H), 0.12–0.55 (V) and 0.12–1.00 (Z). The Z = 1.00 cell is head_neck × head_neck with very few determined pairs.
- **No region pair is reliably read out.** Supplying oracle 3D (D) raises some within-limb H cells (left_lower 0.88, left_upper 0.79). It lowers most Z cells (0.04–0.33, apart from tiny-n cells).
- **By category (A, H):** adjacent 0.44, symmetric 0.38, cross-body 0.37, upper–lower 0.39, other 0.40. Symmetric pairs, the left/right test proper, are not better than the rest.

## 12. Global consistency

| Measure (NEW A) | H | V | Z | Declared requirement |
|---|---|---|---|---|
| Antisymmetry (A–B vs B–A consistent) | 0.41 (n = 95) | 0.14 (77) | 0.09 (56) | ≥ 0.90 |
| Cyclic-triangle rate | 0.14 (306) | 0.20 (274) | 0.17 (196) | ≤ 0.05 |
| Direct REL vs relations derived from the model's own SK2D/SK3D | 0.67 | 0.50 | 0.49 | (reported) |

**Reading:** the model's answers are not one coherent body hypothesis. Asking the same pair in reverse order gives a contradiction most of the time. Its skeleton and pair answers disagree with each other about as often as chance.

## 13. Rotation and articulation

- **Facing:** at chance under every condition (§9). The facing field is not read out from RGB, 2D or 3D.
- **Elbow and knee flexion:** knees 0.56–0.70 and elbows 0.51–0.80 (A, by population) under RGB. Flexion is the only articulation family consistently above chance. Under text-only D these fields fall to exactly 0.50: the model gives one answer for every item.
- **Lean under D is 0.04.** The model reports the opposite class almost always when given levelled 3D numbers and native vectors. This is consistent with the vertical-axis convention inversion in §15.
- **Reference sensitivity:** labels derived from joints agree with labels from native SMPL rotations at 0.85 (hips facing), 0.91 (chest facing) and 0.79 (twist). Native labels are primary; the gap is a measurement limitation of the joint-derived fields.

## 14. Temporal

| | B (forward) | G_reversed | G_static |
|---|---|---|---|
| Mean balanced accuracy over fields | 0.37 | 0.37 | correct rate 0.92 |

- **Reversal response (n = 1,058 field instances):** 15 changed correctly (1.4%). 890 stayed identical (84%), and 60 changed the wrong way.
- **G_static:** the high score mostly reflects the model's default "still" or "no turn" answers, not motion detection, since B is near chance.
- **Sampling audit:** labels at the 0.2 s sampled frames equal labels from the native rate for h, v, z and turn (1.00). For the wrist pattern they agree on 0.81–0.82: some patterns are aliased by 5-frame sampling (measurement).

## 15. Readout limitations (post-hoc exploratory, R5)

These diagnostics describe the raw outputs. **They were computed after outcome inspection and change no verdict.**

- **Depth slot:** of 10,922 three-letter REL codes, 56% put a letter outside the declared depth vocabulary in the third slot, almost always `D` (6,116). That is the vertical letter, though the prompt defines the slot as N/F/?. This is why REL is mostly PARTIAL and why Z coverage is 0.30–0.58.
- **Fixed codes:** the top code `LUD` covers 35% of all codes, and the top three cover 70%. The share of distinct answers per 13-pair response is 0.27–0.32 in every condition, D included.
- **Vertical axis of 3D outputs:** SK3D outputs put both ankles above the pelvis in 99.5% of responses. That is the image (y-down) convention, despite the prompt's "y up". The per-axis correlation with the reference is X −0.23, depth +0.03, up −0.28. Even with the vertical sign flipped, the up-axis correlation would be only +0.28.
- **Left side placed at image left:** the model systematically puts `l_` joints at negative x (image left). This matches the near-chance swap rate on camera-facing subjects, despite the explicit anatomical-convention sentence.
- **MATCH yes-bias:** the model accepted 72% of correct, 71% of left/right-swapped, 71% of front/back-reversed and 69% of different-pose oracle 3D supplies. When it rejects, it always names "left_right_swapped".
- **F_alt:** the model never answered "none" for an unchanged supply (0/60). It almost always named `right_leg` or `right_arm`.

## 16. Probes (frozen features, ridge, fitted on PROBE only)

Results are on NEW, then HDHP / DEV. Primary feature locations were declared: `pool_L24` for global probes and `T24` tokens for localization.

| Target | Primary probe | Pixel 24×24 | Random-ReLU pixels | Majority / position / mean control | Model's own A readout |
|---|---|---|---|---|---|
| rel H (balanced) | **0.69** (0.59 / 0.71) | 0.54 | 0.53 | 0.58 | 0.38 |
| rel V | 0.95 | 0.93 | 0.93 | 0.95 | 0.41 |
| rel Z | 0.66 (0.61 / 0.65) | 0.61 | 0.63 | 0.66 | 0.28 |
| facing (8-sector accuracy) | 0.21 (0.15 / 0.35) | 0.07 | 0.09 | 0.26 | 0.15 (balanced) |
| root-relative depth MAE (mm) | 117 | 115 | 115 | 115 | — |
| localization PCK@0.10 (T24) | 0.51 (0.50 / 0.55) | per-token pixels 0.03 | 0.04 | position-only 0.49 | 0.32 |

- **Image-plane left/right (H):** recovered 0.15 above the pixel baselines. The gain is largest for symmetric (0.75) and cross-body (0.72) pairs. This is the only target where the hidden state carries information beyond pixels and priors.
- **Depth relations, facing and root depth:** no better than the majority or mean control. This holds under this capacity (PCA-256 ridge, 490 frames). Absence under a small linear probe is not proof of absence.
- **Localization:** T24 is only 0.02 above the position-only prior (V0 is 0.36). The declared per-token pixel control scored 0.03, far below the position prior. **That control is degenerate**, so the declared "+0.10 over the pixel probe" margin is uninformative. Position-only is the meaningful comparison (measurement limitation).
- **Non-primary locations** (reported, not used for judgment, no post-hoc layer selection): `last_L24` reaches rel H 0.77 and facing 0.24.
- **Readout gap:** for rel H, the probe (0.69) exceeds the model's own answers (0.38) by 0.31. Information the readout does not use exists in the representation for this relation.

## 17. Counterfactuals

**Mirror (A vs A_mirror, labels transformed)**
- **REL:** among labels that the mirror changes, the answer changed correctly in 4.7% of cases. 593 answers were source-invariant.
- **ORI:** among labels the mirror changes, 0.6% changed correctly. Facing answers mostly stayed the same (hips: 65 source-invariant versus 10 anti-source and 1 correct counterfactual).

**Within-actor orientation changes**
- Across frames of the same actor with different reference labels, the answer followed the change in 11.6% of cases (594 of 928 were source-invariant).

**MATCH (E):** accepting the correct supply while rejecting both mirrored supplies happened 0.04 of the time on NEW and 0.00 on HDHP (§15 yes-bias).

**F_alt region detection**
- **Hit rate on altered supplies:** 0.13, versus 0.17 chance.
- **Detectability:** an oracle relation-compatibility check would refute 96% of the alternatives. The alterations change a median of 15 determined depth relations, so a grounded comparer could detect them. The model did not.

## 18. Uncertainty and observability

- **Abstention:** the model almost never abstains on determined relations (H 1%). On undetermined references it abstains at 3% (H), 32% (V) and 0.4% (Z). The `?` option is rarely used where it is the correct answer.
- **Out-of-crop joints:** the visibility flag does not separate in-crop from out-of-crop joints (0.99 vs 0.88).
- **Reference observability:** 18–21% of NEW relations and 35–41% of facing labels are undetermined by the reference itself (§6). Those are excluded from accuracy and scored for abstention only.
- **Confidence:** no confidence output was requested or available. The model emits no usable uncertainty signal for downstream reliability gating.

## 19. WHAM / VLM complementarity matrix

Primary relations are Z pair relations plus ORI fields. "HMR" means WHAM on DEV and HMR 2.0b on NEW and DEV.

| | DEV WHAM | NEW HMR 2.0b | DEV HMR 2.0b |
|---|---|---|---|
| HMR correct / wrong / undetermined | 963 / **11** / 153 | 1,522 / 90 / 369 | 945 / 35 / 225 |
| HMR accuracy (determined) | 0.989 | 0.944 | 0.964 |
| P(VLM correct given HMR wrong) | 0.18 [0.00, 0.36], 5 sequences | 0.19 (17/90), 14 sequences | 0.11 |
| … same, answered only | 0.33 | 0.28 | 0.21 |
| P(VLM wrong given HMR correct) | 0.27 | 0.33 | 0.25 |
| Complementary coverage | 0.002 | 0.011 | 0.004 |
| F: P(correct given WHAM wrong) / P(wrong given WHAM correct) | 0.18 / **0.26** | — | — |

- **H4 underpowered:** WHAM rarely errs on these relations, so H4 has fewer than the declared 30 instances.
- **Where errors exist** (HMR 2.0b on NEW), the VLM corrects about one in five and breaks one in three correct relations.
- **F hurts:** supplying WHAM 3D to the VLM harms more WHAM-correct relations (26%) than it repairs.
- **Including image-plane relations** (secondary) does not change the picture: P(VLM correct given HMR wrong) is 0.21 / 0.22 / 0.11.

## 20. Interface inventory (descriptive; no design)

This read-only audit at HEAD `50db127` covers what the current code would accept from a VLM-like or HMR-like source.
- **MotionGraph** (`src/motion/motion_graph.py`) has positions, confidence and visibility, but **no rotation field**, and `position_3d` units are mixed.
- **WHAM state** (W146A/B): `body_local_rotation_smpl`, `shape_betas` and nominal translation are produced but **consumed nowhere**. `pelvis_valid` is hard-coded True, and there is no per-joint or per-frame reliability.
- **Object/pelvis ownership:**
  - The full 3D pelvis owner exists only in `scripts/` (W98/W102/W105 slot code).
  - `src/retarget/framepose_object_owner.py` is yaw-only.
  - Limb twist has no source channel; IK uses zero twist.
- **Hooks that already exist:**
  - FramePose optional `image_tokens` and discrete `sign_fields`.
  - Advisors: `sign_advisor`, `vlm_depth_advisor` (near/far) and `vlm_heading_sign_advisor` (KEEP/MIRROR/ABSTAIN), plus `reliability_advisor`.
  - Reliability fields: `runtime_heading`, `ObservationReliability`.
  - Generator keep masks.
- **Mismatches:** the S1 path takes only M1/S0 npz keys, and Action B was built by a standalone script. The camera reference is not integrated, and gravity is absent.

## 21. Positive and negative findings

**Positive (measured)**
- The model stays on the target person in multi-person crops (0.91 NEW, 1.00 DEV).
- Knee flexion is read above chance from RGB (0.65–0.70 NEW).
- Frozen hidden states carry image-plane left/right pair information beyond pixel baselines (+0.15). It is concentrated in symmetric and cross-body pairs.
- The tokenisation keeps most joints in view and pairs several tokens apart, so the input representation is not the binding constraint for per-joint readout.

**Negative (measured)**
- Own 2D skeleton is below a mean-pose baseline; left/right is at chance; the 3D skeleton is a template with an inverted vertical axis.
- Pair relations are degenerate fixed codes. Supplying exact 2D or 3D does not fix them.
- No antisymmetry or cycle consistency; answers from the skeleton and from the pair questions disagree.
- Facing is at chance under all inputs; there is no frame-order sensitivity; mirror and within-actor changes are mostly ignored.
- MATCH is a yes-bias; F_alt is below chance.
- Depth, facing and root depth are not linearly recoverable above priors under the declared probes.
- No usable complementarity with WHAM, and F (with WHAM geometry) harms more than it fixes.

## 22. Alternative explanations

| Observation | Alternative explanation | Status | Type |
|---|---|---|---|
| REL near chance | Parser too strict | Strictness is declared. Even selective accuracy on answered slots is 0.42–0.57. | readout |
| REL near chance | Prompt too long or complex (13 pairs per prompt) | Possible. Answer diversity of 0.27–0.32 suggests the model gives up per-pair processing. Not tested (no prompt tuning allowed). | readout / unresolved |
| D (oracle 3D) fails | The model cannot do arithmetic on 51 numbers | Possible. This is a readout or grounding failure of the language side, not a perception failure. | readout |
| SK2D below mean pose | NF4 quantisation degrades spatial output | Not tested (no bf16 run, to stay within budget). | unresolved |
| SK3D inverted vertical | The model uses an image convention for "y" | Supported post-hoc (99.5% ankles up). Correcting it would still give only +0.28 correlation. | readout |
| L/R swap ≈ 0.5 | Viewer-centric left/right in pretraining data | Consistent with systematic `l_` at image left (post-hoc). | grounding |
| Facing at chance | Facing is ambiguous from a crop | Reference is undetermined for 35–41% of NEW frames and excluded; determined frames have a clear facing margin (7.5°). | grounding / raw observation |
| Probe failures | Probe capacity or data too small (490 frames) | Possible. Linear absence is not proof of absence. | supervision / measurement |
| Localization H3 margin | Degenerate per-token pixel control | Yes, so the position-only prior is used for interpretation. | measurement |
| H4 not supported | WHAM is already almost always right on determined relations | Yes: 11/974 wrong, so H4 is underpowered. | measurement / observability |
| Temporal failure | 0.2 s sampling hides motion | The sampling audit matches native labels for 4/6 fields. The reversal test does not depend on sampling. | temporal |
| 3 TEMP items on a different host | Host or driver nondeterminism | Same GPU model, image and code; 3/3,365 responses. Negligible for any aggregate. | measurement |

## 23. Tests, resources and reproduction

**Tests:** `tests/test_w148_wholebody.py` has 18 tests. With `W148_DATASET`, all 18 pass locally. Without the dataset, 15 pass and 3 dataset-gated tests are skipped.
- **Coverage:** joint hierarchy and pair accounting; view-axis round trip and depth sign; facing, twist and flexion semantics; mirror transforms of relations, orientation and temporal labels; cycle and antisymmetry measures; strict parsers never repair.
- **Checks on prompts and the runner:** source-only prompts carry no answers, and the VLM runner never reads labels or references (AST check).
- **Further checks:** complementarity partition accounting; mirror counterfactual categories; probes train only on PROBE; W146B/W147 evidence preserved; split integrity and identity; no reference leakage into source-only items; token mapping and all-pair labels.

**GPU time (RTX 3080 Ti; ceiling 7,200 s)**

| Stage | Host | Seconds |
|---|---|---|
| YOLO detection | vislab70 | 78 |
| Token check ×2 | LabServer63 | ≈ 70 |
| Stage 0 | LabServer63 | 154 |
| Evaluation run 1 (aborted, R2) | LabServer63 | 302 |
| Evaluation run 2 (until stopped, R3) | LabServer63 | ≈ 5,560 |
| Evaluation resume (3 items) | vislab70 GPU 1 | 66 |
| Feature prefill (707 items) | vislab70 GPU 1 | 206 |
| **Total** | | **≈ 6,436** |

- **Probes:** ≈ 460 s on the vislab70 CPU.
- **No paid compute; no model or dataset was downloaded.** The only install was a private h5py wheel to read 3DHP files.

**Storage (private, not committed)**
- vislab70 `/ssd/nd/animcv-w148`: dataset 116 MB, responses, logs, features 2.9 GB, probe results.
- Local `result/w148` (git-ignored).
- The LabServer63 copies were deleted after migration.

**Reproduce**
1. On vislab70, `code/run_build.sh select|materialize` (`w148_build.py`) builds the dataset; hashes are in the declaration.
2. `w148_items.py` writes the item files.
3. `code/run_vlm70.sh infer dataset/items_eval.json eval` and `… feat dataset/items_feat.json feat` run inference and feature capture (`w148_vlm.py` in `animcv-qwen3vl:cu124`, GPU index 1).
4. `w148_probe.py --dataset dataset --feat feat --out probe` fits the probes (CPU).
5. Locally: `w148_analyze.py --dataset … --responses … --probes … --out analysis.json`, `w148_representation.py`, `w148_examples.py` and `w148_posthoc.py`.

The evidence JSON holds every aggregate cited here.

**Review material:** 22 sheets (reference vs VLM 2D skeleton, orientation and pair comparison) are in the git-ignored `user_eval/W148_wholebody_vlm/`.

## 24. Separate H1 / H2 / H3 / H4 judgments

- **H1 — Whole-body joint grounding: NOT SUPPORTED.**
  - Validity passes (all SK2D valid), and target identity passes on NEW (0.91).
  - PCK@0.10 is 0.32 on NEW and 0.34 on HDHP, below the 0.70 per-region criterion. It is even below the 0.50 needed for PARTIAL, and below a mean-pose baseline.
  - Left/right swap is 0.48–0.49 against a required ≤ 0.10.
- **H2 — Relational, 3D and temporal understanding: NOT SUPPORTED (0/5 components).**
  - **Image-plane:** H and V are 0.30–0.46 per category (requirement ≥ 0.80).
  - **Monocular depth:** Z is 0.24–0.41 (requirement ≥ 0.70).
  - **Explicit 3D:** D REL is ≤ 0.50 and D facing ≤ 0.20 (requirements ≥ 0.90 and ≥ 0.70).
  - **Consistency:** antisymmetry is 0.09–0.41 and the cyclic rate 0.14–0.20.
  - **Temporal:** 0.37, with 1.4% correct reversal flips.
  - The dominant attributed cause is **readout** (fixed codes, slot misuse, axis convention). It persists when geometry is supplied explicitly, so W148 cannot separate perception from readout for these relations.
- **H3 — Latent recoverability: NOT SUPPORTED (0/3 declared families).**
  - **Localization:** 0.51, below 0.70. It is +0.02 over the position prior; the pixel control is degenerate.
  - **Depth relations:** 0.66, below 0.70 and only +0.05 over pixels.
  - **Facing:** 0.21, below 0.50 and below majority.
  - Outside the declared families, image-plane left/right **is** recoverable above pixel baselines (+0.15), and the model's readout does not use it (gap 0.31).
  - Within the declared probe family and data size, this is a negative result. It is not proof that the information is absent.
- **H4 — WHAM/HMR complementarity: NOT SUPPORTED, and underpowered.**
  - On DEV, WHAM erred on 11 determined relations, below the declared 30, and the VLM was right on 2 (0.18; bound 0.36).
  - The F condition repaired 0.18 of WHAM errors while breaking 0.26 of WHAM-correct relations (requirements ≥ 0.30 and ≤ 0.10).
  - On the independent NEW/HMR 2.0b secondary, the VLM was right on 0.19 of HMR errors and wrong on 0.33 of HMR-correct relations.
