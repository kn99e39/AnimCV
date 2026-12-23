# Worklog — Rig-Aware Motion Reconstruction and Spatial Relation Preservation (2026-12-24)

Batch 160 ran on branch `Dual_Stage_Generator`. Before work started, the local branch was fast-forwarded to `origin/Dual_Stage_Generator` (762628a, which adds `docs/AGENTIC_ANIMATION_AUTHORING_PLAN.md`). That was a pointer move only: no merge commit and no rewrite.

**Constraints kept:**
- No branch, worktree, history-rewrite or push operation. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Not touched:
  - production code (`src/`: `hmr_native`, the W151 chain transfer, `blender/export.py` and exporter defaults);
  - `BaseRig_Skinned.fbx` and its rest JSON (sha pins unchanged; the inspection after the batch matches);
  - HMR 2.0b / W158-B / WHAM outputs, the W159 states and the W159 A0 channel values;
  - historical worklogs and declarations.
- No training. No VLM, text, decoder or semantic-authoring component. No per-clip parameter, and no parameter changed after results.
- Population B never takes GT as input. GT is used only as Population A (oracle input) and as a diagnostic reference.
- 3DPW-derived data stays private: local `result/w160/` and `user_eval/` (both gitignored) and vislab70 `/ssd/nd/animcv-w160`. Only aggregates are committed.

**Compute (human choices):**
- SMPL vertex landmarks: vislab70 CPU, 48 states in 16 s.
- Solving and metrics: local CPU, realize 210 s.
- Blender:
  - The plan was the local RTX 5080 with ReST-GI priority. One local build (k00 G30 A0) ran after an idle check. The next check found the GPU busy, and ReST-GI could not promise a window.
  - The human then chose **vislab70 RTX 3080 Ti (index 1) only**. Blender 5.1.0 linux-x64 (official, sha256 7f247599…, the same version as local) runs in a Docker container (base `python:3.10-bookworm` plus X11 / EGL / GBM libraries) with headless NVIDIA EGL.
  - The container sees only the 3080 Ti: `--gpus device=1`, `/dev/dri/card0` and `renderD128` = PCI 02:00.0.
  - Driver 550 needs `libnvidia-gpucomp`, which the host container toolkit does not inject, so it is bind-mounted. Software (Mesa) fallback was detected and eliminated before any production render.
  - Server renders of a W159 blend vs the W159 local Windows renders: max 3/255 per channel. The W159 A0 `src/side/q34` renders are therefore reused.
  - Totals: 285 jobs, 6,718 job-seconds across 4 workers, ≈ 28 min wall. Breakdown: build 405 s, render 5,636 s (86,522 frames), inspect 128 s, export 52 s, re-import 499 s. The k00 G30 A0 blend from the local call was discarded and rebuilt on the server.
  - The RTX 3090 (another user's job was running there) and LabServer63 were not used.

## Summary

**Problem (W159 human review).** Rotation-only transfer keeps each joint rotation but not where the hands end up relative to the body. On BaseRig (clavicle +36 %, neck −51 % of leg length vs SMPL), hands miss the face and drift from a strap at the shoulder.

**Candidate A1.**
- Representation: egocentric relations of each wrist / ankle to body landmarks (shoulders, neck, thorax, pelvis, head centre, face, other hand / foot). Offsets are scaled by the limb-length ratio and weighted by source proximity (τ = 0.2 limb length).
- Realization: an exact two-bone solve on the actual rig, starting from W159 (A0), with fixed bone lengths. It keeps the A0 elbow/knee swivel, the A0 hand / foot orientation and every other channel bit-identically.
- Infeasibility is reported explicitly per frame, with per-relation residuals.

**Declared verdict (Population A, known source motion): NOT SUPPORTED.**
- Active hand relations: A1 − A0 = −2.56 pct-points of arm length, clip-bootstrap 95 % CI [−6.01, +1.66] (7 clips).
- Two opposite effects make up this mean:
  - Hand-to-face/head and hand-to-hand improve strongly and consistently (2–15× lower deviation).
  - Hand-to-own-shoulder, already preserved by A0 (1.7–2.9 %), gets worse (5.1–6.4 %).
- One clip (k08, running) has more steps > 1000 °/s.

**Population B (real reconstructions).**
- Against each path's own source, A1 − A0 is significant for all paths: HMR 2.0b −4.0, +W158-B −3.6, WHAM −4.7 pct-points.
- Against GT relations the change is small (HMR 2.0b 20.7 → 19.5 %; WHAM 24.9 → 24.9 %). Reconstruction error dominates.

**Rig validity.** Exact in Python (5e-14) and in Blender (bone vectors 7e-7 m). Skin deformation is at A0 level. The simplify-0 export re-imports within 4.4e-6 m (bones) and 9.6e-6 m (vertices).

**Human review.** Final judgement on animation quality is the human's, from `user_eval/W160_rig_aware_realization/`. GT-selected events there include the two W159 review scenes (k05 frame 130: hand to nose; k05 frame 214 / k04: strap).

## Common input and baseline identity

- **Inputs:** the unchanged W159 Human Motion States, 12 3DPW TEST clips (k00–k11), with W159 intervals, timestamps, coverage and held / gap flags:
  - G30: 3DPW reference, 30 fps, invalid frames absent;
  - Ai: HMR 2.0b, 6 fps keys slerp-displayed;
  - Bi: + W158-B;
  - C30: WHAM, tracked frames only.
- **Baseline A0:** the W159 channel values (`result/w159/states/<clip>/<g>/rig_values.npz`; hmr_native `chain_transfer('full_chain', polar)`). They are loaded as-is, not re-derived. The A1 output keeps the same 21 keyed channels plus the object channel.
- **Target:** BaseRig_Skinned.fbx sha c2947ba7… with rest JSON sha 1dcdc826…, never edited.

## A. What was implemented

**Rig inspection (Stage 0).** Blender 5.1 dump in `result/w160/rig/riginfo.{json,npz}`:
- 51 bones. Roots: `spine_01`, `thigh_l`, `thigh_r`. Units cm, armature scale 0.01. Chains are connected, and heads are consistent with lengths.
- Mesh: 698 vertices, 842 polygons, 49 vertex groups, one Armature modifier; every vertex weighted.
- Lengths (cm): upperarm 27.77, lowerarm 27.25 (arm 55.02); thigh 43.34, calf 42.22; clavicle 17.81; neck_01 / neck_02 5.11 each.
- Proportions per leg length (rig vs SMPL): clavicle 0.208 / 0.153; neck 0.060 / 0.123; upper arm 0.325 / 0.304; forearm 0.319 / 0.315.
- Asset ambiguities, reported and not changed:
  - The foot bone length equals the calf (42.22 cm), and its tail lies below the floor.
  - The head is one `neck_02` region with no modelled nose.

**Three layers** (`examples/experimental_body_frame/w160_declaration.json`).
- Frozen 2026-12-23 23:57 (sha 52f8f8d4…). Amendments AM1–AM3 at 00:03, from synthetic controls only, before any real-clip realization (sha a8682fef…). Log: `result/w160/declaration_freeze.txt`.

**A. Source-native.** The state, plus surface landmarks from SMPL vertices (`scripts/w160_remote.py`, vislab70 CPU):
- `face` = vertex 332;
- `head_c` = centroid of the head-dominant vertices;
- `hand_c_l/r` = centroids of the hand-dominant vertices.

They use the neutral model with per-frame least-squares betas from the state's own rest skeleton and are re-anchored rigidly to their joint. For GT (3DPW gendered models), the posed-joint fit residual is 20–33 mm before re-anchoring; for HMR / WHAM it is < 0.001 mm.

**B. Transferable (`scripts/w160_core.py`).**
- Frame: pelvis-relative armature axes, exactly the hmr_native mapping `p = A·Bxᵀ·G0ᵀ·(x − x0)`.
- Joint landmarks correspond to bone heads. The thorax uses the W151 arc-length correspondence. Target surface landmarks are rigid offsets in the anchor bone's frame, taken from the actual skin (head region 61 vertices; face = the most forward head vertex).
- The interface is `Relation(effector, ref, offset, weight, origin)`. Any producer can supply relations; the source producer is one of them.
  - `offset = k·(e_s − L_s(r))` with k = target / source limb length.
  - `weight = softmax(−d_r/τ)`, with d_r the source distance in limb lengths and τ = 0.2.
- References:
  - wrists: own shoulder, other shoulder, neck, thorax, pelvis, head_c, face, other wrist;
  - ankles: own hip, other hip, pelvis, other ankle.

**C. Realization (`realize`).**
- The desired effector position is the weighted sum of `L_t(ref) + offset` over A0 target landmarks.
- The left/right partner reference is solved in closed form: `x_e = (u_e + a_e·u_f) / (1 − a_e·a_f)` (AM1).
- Each chain is then solved by closed-form two-bone IK with the target's own lengths:
  - the pole is the A0 elbow / knee;
  - the upper and lower bones get minimal swings from A0;
  - the hand / foot keep the A0 armature rotation;
  - flexion is limited to 150° (W116 constant) and full reach is clamped at (1 − 1e-4).
- Statuses: SOLVED / UNREACHABLE / FLEX_LIMIT / POLE_FALLBACK / DEGENERATE_PAIR, plus per-relation residuals. All other channels are copied bit-identically from A0 (AM2).
- There is no temporal filter.
- **Rationale:**
  - It is the smallest change to A0 that can move an end-effector while keeping lengths, rest and bind fixed.
  - The A0 swivel and hand orientation keep W159's twist behaviour.
  - Closed form means deterministic output with exact infeasibility.

**Attribution control A1c.** The same solver with the own chain root as the only reference: the scaled limb vector.

**Variants (Population C).** `make_variant` on the rest JSON produces synthetic variants, not real assets:
- V1: arms ×1.25;
- V2: arms ×0.8, neck ×2, clavicles ×0.75;
- V3: spine_02 / spine_04 merged, giving a 3-bone spine. A0 for V3 comes from `chain_transfer` with a 3-bone ChainSpec.

**Drivers.**
- `scripts/w160_local.py`: select / realize / variants / evidence / remote_prep / remote_eval / compose.
- `scripts/w160_srv_runner.py`: vislab70 job runner.
- `scripts/w160_events.py`: per-event numbers.
- `scripts/w160_blender.py`: riginfo.
- Blender modes are reused unchanged from `scripts/w159_blender.py`.

## B. Established by controlled numerical tests

`tests/test_w160_rig_aware.py` has 19 tests, all passing:

| control | result |
|---|---|
| mapping | Source landmarks = 100 × FK of the native pelvis-relative rotations (1e-6 cm). A0 limb directions follow the Source segments (< 8°). |
| C1 identical structure | The source is generated by the target itself (AM3). A1 = A0 = source on all-SOLVED frames (1e-6 cm). From a perturbed baseline, effectors are recovered to 1e-6 cm. This test exposed the 2-pass coupling error that led to AM1. |
| V1–V4 | Bone lengths exact (1e-9 rel). Non-chain channels bit-identical. Rotations orthonormal. Hand / foot keep the A0 rotation. Solver = FK. |
| C2 explicit relation edit | A user relation "right wrist 4 cm in front of the face" (`origin="user_edit"`) is realized exactly; only the three right-arm channels change. |
| C4 infeasible | Beyond reach: clamped at full reach, flagged 100 %. Too close: clamped at the 150° flexion limit, flagged. Output finite. |
| C5 conflict | Two equal-weight incompatible relations are realized at their midpoint, and both residuals (> 2 cm) are reported. |
| C3 proportions | V1 / V2 rigs: A1 reduces the hand–face deviation vs rotation-only A0. Lengths are the variant's. |
| C6 topology | A 3-bone spine variant runs with the same code; validity holds. |
| temporal | Smooth input gives no step > 33°/frame. Effector paths stay smooth. |
| partner pair | Closed-form joint solve is exact; a purely mutual pair is flagged DEGENERATE_PAIR. |
| landmarks | Rest-pose surface landmarks reproduce their rest points. The BaseRig face lies in front of the head. |
| evidence | The committed `w160_result.json` is aggregate-only and hash-linked to the declaration. |

On real motion (G30, 12 clips), the identical-structure control S reproduces A0 to ≤ 1.4e-12 cm on solved rows (94.6–100 % of rows). The unsolved rows are near-straight limbs clamped at (1 − 1e-4) reach and move ≤ 1.39 cm.

**Bug found during the real evaluation (disclosed).**
- The first real run used `Target.landmarks` with `H + P·Rᵀ·off` instead of `H + P·off`, which placed the rig face / head_c / hand_c behind the head.
- The synthetic tests had built the source and target with the same function, so they could not catch it.
- The run-1 values were observed and are kept in `result/w160/metrics_run1_landmark_bug.json`.
- After the fix and two new tests, everything was rerun. No declared parameter, tolerance or acceptance rule changed.

## C. Established with known source motion (Population A: G30 input)

**Case selection.** GT only, before any A0 / A1 metric (`result/w160/cases.json`). There are 10 events in 7 clips:
- hand-to-head: k00 L 0.23, k02 R 0.22, k05 R 0.29, k11 L 0.27;
- hand-to-shoulder: k00 R 0.31, k04 L 0.31 and R 0.23, k05 L 0.31 and R 0.30, k06 R 0.31.

The same metrics are reported for every clip:

| clip | A0 | A1 | A1c | active relations |
|---|---|---|---|---|
| k00 | 7.8 | 1.5 | 9.0 | hands together, L hand–face |
| k02 | 9.6 | 3.1 | 11.5 | R hand–head / face |
| k03 | 9.2 | 0.6 | 10.3 | hands together |
| k04 | 1.8 | 5.3 | 0.1 | hand–own shoulder |
| k05 | 2.9 | 5.4 | 1.6 | hand–own shoulder + R hand–face |
| k06 | 1.7 | 5.6 | 0.0 | hand–own shoulder |
| k11 | 10.4 | 3.8 | 11.6 | L hand–face |

Values are % of arm length, mean normalised offset deviation over active frames (source distance < 0.35) of the hand pairs.

**By relation type (G30):**
- hand–face / head: 12.2 → 4.1, 12.2 → 5.6, 8.2 → 1.9, 8.4 → 1.3, 10.4 → 3.8;
- hand–hand: 7.7 → 0.4, 9.2 → 0.6;
- hand–own shoulder: 2.8 → 4.5, 2.4 → 5.3, 1.7 → 5.3, 2.4 → 5.1, 1.7 → 6.4, 1.7 → 5.6.

**Aggregates and declared checks:**
- Over all frames and hand pairs, A1 lowers the mean in 8 of 12 clips and raises it in k00, k01, k07 and k10 (by ≤ 0.6).
- Declared checks:
  - relation_gain: CI crosses 0 → fails;
  - attribution: |A1c − A0| = 0.13 ≤ 20 % of 2.56 → holds;
  - step preservation: total 10 → 15 steps > 1000 °/s, only k08 increases → fails;
  - path ratio: |ratio − 1| 0.014 → 0.018 (≤ +0.10) → holds;
  - flexion limit: 0 rows beyond → holds;
  - unchanged channels: exact → holds.
- **Verdict by the declared rule: NOT SUPPORTED.**

**Declared investigation, done because relation_gain failed:**
- **Conflict (main cause).** Hand-to-own-shoulder relations are preserved exactly by rotation transfer: the limb-internal relation comes with the rotation. A1 blends them with neck / thorax / pelvis offsets, and on this rig those disagree with the own-shoulder offset because the clavicle is longer and the neck shorter. A single fixed τ cannot both let the face dominate near-face frames and leave the own-shoulder relation alone.
- **Reachability.**
  - Wrists are UNREACHABLE in 19.7 % of G30 rows (straight hanging arms; blended targets slightly beyond reach are clamped). The figure is 0.6 % for HMR 2.0b and 2.3 % for WHAM.
  - Inside GT event windows, clamping occurs only for G30: k05 hand-head 17/76 rows, k06 hand-shoulder 49/91, k05 3/91, k04 1/58.
- **Correspondence.** After the bug fix, face − head_c and head_c − neck differ between rig and source by 5–6 % of arm length (smaller rig head, shorter neck). This bounds joint-level matching near the face.

## D. Established with actual reconstructed motion (Population B)

| path | A1 − A0 vs own source | clusters | A1c − A0 | vs GT relations A0 → A1 | steps > 1000 °/s A0 → A1 |
|---|---|---|---|---|---|
| HMR 2.0b (Ai) | −4.01 [−5.95, −1.52] | 7 | −0.15 | 20.7 → 19.5 | 29 → 31 (k00) |
| +W158-B (Bi) | −3.63 [−6.46, −0.28] | 5 | −0.32 | 21.9 → 21.6 | 20 → 20 (k09 +1) |
| WHAM (C30) | −4.65 [−7.70, −0.05] | 4 | −0.69 | 24.9 → 24.9 | 4 → 3 |

**Distinguishing source error from rig-realization error.**
- A1 brings the realization close to each path's own source relations (e.g. k02 HMR hand-head 7.2 → 1.1 %).
- Measured against GT relations, very little changes, because the reconstructed relations themselves differ from GT by 20–25 % of arm length.
- **Example (k00 frame 810, hand to face):**
  - GT: the hand comes to 0.23 arm lengths from the face.
  - The HMR 2.0b source only comes to 0.39, so A0 and A1 both leave the hand away from the face; A1 only fixes the direction (11.6 → 2.7 %).
  - WHAM has no track there.
- The own-shoulder degradation appears on every path (k04: 1.0 → 4.4, 1.1 → 3.9, 2.4 → 4.8).

**W158 / W159 properties.**
- The W158-B advantage over HMR 2.0b survives A1. Limb direction vs the GT realization, B − A, is −2.21° under A0 and −2.12° under A1, with B better in 11 of 12 clips under both. C − A is −4.13° → −3.74°.
- A1 raises the absolute limb-direction error vs GT by 0.6–1.0° on average (A 15.3 → 16.0°, B 13.1 → 13.8°, C 11.2 → 12.2°): the pose trade-off of moving effectors.
- Effector path ratio deviation drops (Ai 0.024 → 0.016, Bi 0.022 → 0.017, C30 0.023 → 0.017).
- Timestamps, keys, held and gap flags, interpolation and coverage are unchanged (same frames; channels per frame).

## E. Established across different rig configurations (Population C, synthetic)

| variant | arm (cm) | A1 − A0 | A1c − A0 | steps A0 → A1 |
|---|---|---|---|---|
| V1 arms ×1.25 | 68.8 | −5.91 [−13.0, +1.88] | +0.13 | 10 → 13 |
| V2 arms ×0.8, neck ×2, clavicle ×0.75 | 44.0 | −3.34 [−7.47, +1.48] | −0.31 | 10 → 21 |
| V3 spine 5 → 3 bones | 55.0 | −2.58 [−6.03, +1.65] | +0.13 | 10 → 16 |

- Lengths are exact (5e-14 relative). Unchanged channels are bit-identical. Solved residual ≤ 1.7e-12 cm.
- The gain on hand-face / hand-hand grows with the mismatch (V1 k03 22.0 → 0.9 %, k00 16.5 → 2.4 %). The own-shoulder degradation persists (V1 k04 1.8 → 6.9 %). No CI excludes zero.
- These rigs are synthetic rest edits sharing the BaseRig's mesh-derived surface offsets. No second real skinned humanoid rig exists in the project, so real-asset cross-rig evidence is **unavailable** (missing population).

## F. Established on the actual skinned mesh

All 48 clip × path A1 Actions were checked, every keyed frame (`result/w160/check.json`):
- Blender readback vs Python FK bone vectors: ≤ 7.1e-7 m (tolerance 1e-4; V6 pass, all 48).
- Rest bone lengths in Blender match the rig.
- Evaluated-skin edge strain p99 max for A1 ranges 0.28–0.55; A1 − A0 per group is −0.017 to +0.022 (mean −0.0007, 39 groups with a W159 reference). This is the asset's own deformation level; A1 neither improves nor degrades skinning.
- Editable Action: the same 21 pose-bone channels + object rotation, CONSTANT keys at the W159 times (built with the unchanged W116 / W159 keying).
- Export, using the verified W159 simplify-0 configuration (no change to the existing exporter): review set k00 / k01 / k04 / k08 / k10 × HMR 2.0b / +W158-B / WHAM.
  - The skinned FBX re-imports within 4.4e-6 m (bones) and 9.6e-6 m (vertices).
  - The animation-only FBX, bound with the W159 engine-equivalent method, re-imports within 4.4e-6 m.
- No engine interoperability claim is made.

**Qualitative package:** `user_eval/W160_rig_aware_realization/`, plus an index row in `user_eval/README.md`.
- 46 primary videos (Source + GT relation plot | three paths × A0 top / A1 bottom). Views src / side / q34 / cu upper-body close-up; k00 src + cu only.
- 24 oracle videos (G30 A0 vs A1, src + cu).
- 20 event clips (±1.5 s, cu + src) for every GT-selected event.
- 30 FBX.
- Labels: HELD, NO DATA (track gap / 3DPW invalid), UNREACHABLE / FLEX LIMIT on the A1 wrist, GT event window, native frame and time.
- The Korean README covers five points per case (scene, GT relation, A0, A1, remaining problem), the failures and the missing populations.

**Representative outcomes.**
- Successes:
  - k02 frame 1105, drinking: the A0 forearm passes through the face; A1 puts the hand next to the mouth.
  - k05 frame 130, hand to nose while walking.
  - k11 frame 330.
- Failures:
  - k04 / k05 / k06, strap and handrail: A1 moves the hand away from the own shoulder.
  - k00 frame 810: the source itself is wrong.
  - Locked-straight arms in G30 hanging-arm frames.

## G. Unsupported or uncertain

- **H2 (relation preservation) as declared:** not supported on Population A (CI crosses zero). It is supported for hand-face/head and hand-hand relations taken separately; that breakdown was not a declared acceptance criterion and is reported as observed.
- **Own-shoulder relations:** degraded by the multi-reference blend on every path and rig variant.
- **Pose trade-off:** limb directions move 0.6–1.0° further from GT on average.
- **Near-extension amplification:** more steps > 1000 °/s in k08 (G30) and k00 (HMR 2.0b). Wrist clamping in 19.7 % of G30 rows.
- **Not represented:** surface contact (palm on face, fingers on strap), hand orientation (kept from A0), fingers, root translation, ground contact, world / gravity. Everything stays camera-relative, with no upright correction.
- **Landmarks:** the face point on the mannequin is approximate. The source landmarks for GT use the neutral SMPL model.
- **Corpus coverage:** small. 7 clips have active hand relations, and many clusters are small for Population B (4–7). There is no phone-at-ear or sustained strap-at-shoulder (< 0.2) event.
- **Cross-rig:** only synthetic variants of one rig. No real second rig, no non-humanoid topology, no IK-constrained production rig.

## Answers to the batch questions

1. **Can source-relative relationships be preserved despite anatomical differences?**
   - Partly. Relations between a hand and the face / head or the other hand are preserved to within 0.4–4 % of arm length on known motion, on BaseRig and on three synthetic variants, with exact bone lengths and explicit infeasibility.
   - A single global relation blend does not preserve hand-to-own-shoulder relations as well as rotation transfer already does.
   - Overall, the declared aggregate is not supported.
2. **Does the candidate improve recognisable action fidelity, not merely joint error?**
   - Numerically yes for hand-to-face actions (drinking, touching the nose) and hand-together actions; numerically no for strap / handrail holding.
   - Whether the action reads better on the skinned mesh is for the human review (event clips 1–6 in the package).
3. **Are W158 / W159 properties preserved?**
   - Timing, keys, coverage, held and gap labels, non-limb channels, rig structure and skinning: yes, exactly.
   - The W158-B gain over HMR 2.0b is retained (−2.21° → −2.12°, 11 of 12 clips).
   - Limb directions lose 0.6–1.0° vs GT. There are a few more discontinuity steps near full extension.
4. **Is the improvement maintained with real reconstruction errors?**
   - Relative to each path's own source, yes (all three CIs below zero).
   - Relative to the true relations, almost not, because reconstruction error (20–25 %) dominates. The candidate realises the reconstructed relations faithfully, including the wrong ones.
5. **Is the behaviour attributable to the relation-aware mechanism?**
   - Yes. The own-root control A1c (same solver, same IK, same scaling) changes the hand relations by only −0.7…+0.13 pct-points on every population and variant.
   - Both the improvements and the own-shoulder regressions come from the multi-landmark relation blend.
6. **Has the mechanism been demonstrated on an actual rig sufficiently to support future semantic conditioning?**
   - The interface (explicit `Relation` objects from any producer, exact realization with fixed rig geometry, per-relation residuals and infeasibility) is demonstrated on the real skinned BaseRig in Blender, including a user-edit relation (C2) and export.
   - It does not yet resolve competing relations by intent: weighting is by proximity alone, which is exactly where it fails (strap / shoulder).
7. **What is the demonstrated scope of cross-rig applicability?**
   - Humanoid targets with two-bone limbs and named landmark correspondences: the real BaseRig plus synthetic length changes (arms ±25 %, neck ×2, clavicles ×0.75) and a 5 → 3 bone spine, with the same code.
   - Not demonstrated: other real assets, different limb topology (e.g. twist bones in the limb chain), finger / surface contact, non-humanoid rigs.

## Tests, reproduction, resources

- Tests: `PYTHONPATH="src;scripts" python -m pytest tests/test_w149_hmr_native_state.py tests/test_w150_hmr_native.py tests/test_w151_chain.py tests/test_w158_motion_completion.py tests/test_w159_rigged_animation.py tests/test_w160_rig_aware.py` → 136 passed (W160: 19).
- Reproduction:
  1. `python scripts/w160_remote.py landmarks` (vislab70 CPU).
  2. `python scripts/w160_local.py select` → `realize` → `variants` → `remote_prep`.
  3. Upload `result/w160/{actions,remote,check/*/*/frames.json}`, then on vislab70 run `python w160_srv_runner.py 4` (Docker image `animcv-blender51:w160`, `drun.sh`).
  4. Collect the outputs, then `python scripts/w160_local.py remote_eval` → `compose`; `python scripts/w160_events.py`; `python scripts/w160_local.py evidence`.
- Committed evidence: `examples/experimental_body_frame/w160_result.json` (aggregates, hash-linked to the declaration).
- Private: `result/w160/` locally, `/ssd/nd/animcv-w160` on vislab70 (states-derived renders, blends, FBX, landmarks, container files).
