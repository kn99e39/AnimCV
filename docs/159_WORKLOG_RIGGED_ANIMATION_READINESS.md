# Worklog — Rigged Animation Readiness (2026-12-23)

Batch 159 ran on branch `Dual_Stage_Generator`.

**Constraints kept:**
- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited.
- Not touched: production code (`src/`, including `hmr_native`, `blender/export.py` and the W151 chain retargeting), the skeletal mesh asset, the W97 HMR 2.0b predictions, the W158 checkpoints / predictions, W149–W158 code, caches and results.
- No training, no VLM, no threshold set after results. GT (3DPW reference) was never an input and never appears in a primary video.
- W158-B was not applied to WHAM.
- 3DPW-derived states, renders, crops, videos and FBX assets stay private (local `result/w159/`, `user_eval/`, both gitignored; vislab70 `/ssd/nd/animcv-w159`). Only aggregates are committed.

**Compute (human choices):**
- WHAM inference: vislab70 RTX 3080 Ti (PCI index 1), 3,319.5 s wall for 12 clips (`gpu_jobs.jsonl`). The RTX 3090 (index 0) and LabServer63 were not used.
- Blender 5.1 on the local PC (RTX 5080), only after the ReST-GI WL141 session reported the GPU free (21:56) and after an idle check (median of 3 samples, utilisation ≤ 10 %) before every Blender call; 1,463 s over 269 calls (build 68 s, inspect 53 s, export 50 s, re-import 230 s, render 1,062 s for 49,927 frames). No concurrent use; the GPU was handed back by message when rendering ended.
- Peak memory was **not** logged (the declaration said it would be); only wall time and the GPU reading before each call are recorded.

**Downloads:** none.

Documents:
- [Declaration](../examples/experimental_body_frame/w159_declaration.json), sha256 `962a9e69…`. The freeze log (`result/w159/declaration_freeze.txt`, local) records three deviations, listed in §9.
- [Aggregate evidence](../examples/experimental_body_frame/w159_result.json).
- Scripts:
  - `w159_core.py` (position→rotation contract, interpolation, metrics);
  - `w159_remote.py` (vislab70: clip plan, states for A/B/D/C/G, source crops);
  - `w159_local.py` (transfer + rig metrics, Stage 0, build, check, render, compose);
  - `w159_blender.py` (Blender side: build, inspect, export, re-import / bind, render);
  - `w159_evidence.py` (aggregates → result JSON).
- Tests: `tests/test_w159_rigged_animation.py`.
- Review: `user_eval/W159_rigged_animation/` (private).

## Summary

- **W158-B's limb-direction gain survives onto the rig unchanged.** The rig-level limb-bone direction error vs the reference rig is B − A = **−1.80°** [−3.06, −0.95] (12 clips, clip-cluster bootstrap), identical to the state level. Retained fraction 1.000 → declared "retained"; Stage 2 was not triggered. This is partly by construction (see §3): the conversion makes every observable segment direction equal to B's, and the W151 transfer reproduces limb directions exactly. What B gains is limb **direction**; what the rig cannot carry is B's **bone-length variation** (std 7.7–15.8 mm per bone over time), which the fixed-length rig discards and which shows up as a 12–32 mm mean position residual.
- **Smoothing (D) brings no direction gain** (D − A +0.08° [−0.06, 0.30]) but shrinks motion: end-effector path ratio vs reference 0.56–1.57 (lowest of the four groups in 11 of 12 clips; k02 B is lower).
- **WHAM native (C) is better than both on most clips** at the same rows: C6 − A −4.39° [−5.88, −3.42]; root orientation C6 − A −2.47° [−4.07, −0.60] while B − A root is −0.49° [−2.3, 1.2] (not different). C has a larger limb-direction error than A only on k08 (run, 16.9° vs 15.9°); its root orientation is worse than A on k02, k08 and k09 (partial WHAM track coverage or fast motion).
- **Rig integrity is equal across groups.** Bone lengths fixed (≤ 2e-15 m), no twist > 90°, hyperextension ≤ 1.1 % of rows in any clip (GT itself up to 2.2 %), mesh strain similar for all groups and for the GT rig (an asset property). One WHAM artefact: 4 right-forearm steps > 1000 °/s in k00.
- **Stage 0 verdict: FAIL** under the declared tolerance, for the existing exporter only. `src/blender/export.py` uses the FBX exporter's default curve simplification. Re-import deviation: 1.6 mm on 6 fps keys (Stage 0), **up to 35 mm** on the 30 fps display Actions (review set). With simplification off the deviation is ≤ 0.004 mm. The human chose to record FAIL and continue; both FBX variants are provided.
- Human review (primary criterion) is pending: 34 primary videos + 4 diagnostic videos.

## 1. Assets

- Skeletal mesh: `examples/skinned_mannequin/BaseRig_Skinned.fbx` (sha `c2947ba7…`): 51-bone BaseRig, 698-vertex skin, 49 vertex groups. It is the only skinned mesh in the project and the `hmr_native` default target (`transfer.BASERIG_FBX`). Rest JSON `examples/e2e_demo/baserig_blender_rest.json`.
- The same asset, rest, bind pose, weights and bone lengths for every group; nothing is edited per group (tested: rig bone-length deviation ≤ 2e-15 m in every group and clip).
- No temporary meshes were made.

## 2. Paths

| Group | Input | Rate | Path |
|---|---|---|---|
| A | HMR 2.0b W97 predictions (frozen), native SMPL rotations; root rotated onto the box ray (W157 `est_hmr`) | 6 fps keys (TEST rows = every 5th frame) | state → `chain_transfer('full_chain', polar)` → Action on BaseRig_Skinned |
| B | A + W158-B positions (step-1500 checkpoint, `preds/B.pkl`) via `w159_swing_on_native_v1` | 6 fps | same |
| D | A + W158 A1 smoothing (σ 0.1 s) via the same conversion | 6 fps | same |
| C | WHAM native, fresh inference under the frozen W146A/W152 condition, actor associated by `w146b_evaluate.associate` (dominant track) | 30 fps | `WhamBackend.track_to_state` → same transfer |
| C6 | C at the HMR rows (rate-matched control for metrics) | 6 fps | same |
| G | 3DPW reference SMPL (diagnostic only) | 30 fps | same |

Full path exercised: reconstruction → completion (B) / smoothing (D) → rotation state → retargeting → Skeletal Mesh Action (Blender) → FBX export (existing armature-only exporter + skinned variant) → stock re-import, plus binding of the armature-only FBX to the skinned asset → playback renders.

No root motion or camera is generated: the Object rotation is the camera-relative root orientation; translation is not keyed (contract).

## 3. Contracts

- **Position → rotation (`w159_swing_on_native_v1`).** Start from A's native rotations and apply minimal swings so every segment direction observable in the 17-joint B / A1 output equals the target:
  - pelvis by Kabsch on pelvis→{hips, spine1};
  - spine1 by the spine1→spine3 chord;
  - spine3 by Kabsch on {neck, shoulders};
  - thighs, shanks, upper arms, forearms and neck→head by swing.
  - Kept native (not observable from 17 joints): axial twist of every bone, spine2, collars, feet, hands, head roll, all bone lengths.
  - Direction residual after conversion ≤ 7e-13°.
  - Identity: own-FK targets leave rotations unchanged (tested exactly). On the real data the A-positions run changes rotations by ≤ 1.03e-6, not < 1e-9 as declared; cause: W158 X is float32 joints24 (2.7e-7 m from the state's FK).
- **Retargeting:** unchanged `hmr_native` `chain_transfer` (`full_chain` profile, polar rest projection, `rig_alignment`).
- **Sampling.** A/B/D/C6 keys sit at their real rows (6 fps, real gaps kept). C and G are 30 fps. Blender frame = native frame − clip first + 1 at 30 fps for every group.
  - The review videos show A/B/D slerp-interpolated to 30 fps (root + locals). Key gaps longer than 15 frames are held and labelled "HELD".
  - This is display interpolation, not recovered 30 fps motion. Held frame share for A: 0–30 % per clip (k00 30 %, k02 24 %, k09 20 %, k04 16 %, k08 8 %).
  - A stepped (CONSTANT-key) A/B video for k01 is a separate diagnostic.
- **Bone length.** No bone is scaled. B's target bone lengths fluctuate over time (std 7.7–15.8 mm per bone per clip; D 1.9–10.0; the A state itself 1.1–2.4 mm from per-frame betas). On the rig every length is fixed, so the jitter is discarded and B's joint positions are reproduced only up to a mean 12–32 mm residual (D 0.8–6.2 mm).

## 4. Quality comparison (secondary and tertiary metrics)

**Rig-level limb direction error vs the G rig (°) at HMR rows:**

| Clip | Kind | A | B | D | C6 |
|---|---|---|---|---|---|
| k00 bus_00 a1 | long (2,178 frames) | 17.7 | 16.2 | 17.6 | 13.6 |
| k01 walkBridge_01 | W158 B improved | 16.3 | 10.3 | 16.3 | 6.8 |
| k02 bar_00 | B improved | 20.1 | 14.7 | 19.9 | 17.1 |
| k03 packBags_00 | B improved | 13.4 | 9.1 | 13.5 | 8.2 |
| k04 crossStreets_00 | B worsened | 12.7 | 12.5 | 12.8 | 8.2 |
| k05 walking_00 | B worsened | 13.5 | 13.4 | 13.5 | 9.9 |
| k06 rampAndStairs_00 a0 | normal worsened | 10.1 | 10.2 | 10.5 | 6.4 |
| k07 rampAndStairs_00 a1 | normal worsened | 10.2 | 10.5 | 10.3 | 7.6 |
| k08 runForBus_01 | fast | 15.9 | 13.9 | 16.9 | 16.9 |
| k09 phoneCall_00 | random | 16.4 | 13.4 | 16.3 | 9.0 |
| k10 cafe_00 a1 | turning (GT yaw range 449°) | 11.5 | 8.5 | 11.4 | 6.1 |
| k11 sitOnStairs_00 | already good | 9.5 | 8.9 | 9.7 | 6.0 |

Pooled differences (clip-cluster bootstrap, 2,000 resamples, seed 159):

| Comparison | Δ (°) | 95 % CI |
|---|---|---|
| B − A (rig) | −1.80 | [−3.06, −0.95] |
| B − A (state) | −1.80 | [−3.06, −0.95] |
| D − A | +0.08 | [−0.06, 0.30] |
| B − D | −1.88 | [−3.17, −1.07] |
| C6 − A | −4.39 | [−5.88, −3.42] |
| B − A root orientation (post hoc) | −0.49 | [−2.3, 1.2] |
| C6 − A root orientation (post hoc) | −2.47 | [−4.07, −0.60] |

**State-level 17-joint MPJPE (mm, root-relative, HMR rows), with the W158-B positions for comparison:**

| Clip | A | B (rig-ready) | B positions (W158) | D | C6 |
|---|---|---|---|---|---|
| k00 | 74.5 | 70.6 | 72.9 | 74.2 | 59.8 |
| k01 | 90.0 | 57.1 | 54.5 | 89.9 | 42.0 |
| k02 | 85.9 | 69.6 | 66.8 | 85.6 | 84.8 |
| k03 | 64.8 | 55.1 | 54.5 | 64.6 | 42.2 |
| k04 | 60.7 | 59.4 | 63.0 | 60.8 | 59.2 |
| k05 | 70.7 | 75.8 | 78.3 | 70.5 | 55.1 |
| k06 | 71.0 | 67.3 | 69.6 | 71.7 | 53.5 |
| k07 | 59.9 | 87.8 | 89.4 | 60.3 | 53.6 |
| k08 | 104.9 | 88.0 | 91.9 | 107.9 | 103.3 |
| k09 | 81.2 | 82.3 | 81.4 | 80.5 | 76.1 |
| k10 | 53.4 | 51.1 | 49.1 | 52.6 | 37.8 |
| k11 | 42.7 | 45.6 | 43.5 | 43.2 | 30.5 |

Conversion to fixed-length rotations changes B's MPJPE by −3.9 to +2.8 mm. It is not systematically worse; in k00 and k04–k08 the rig-ready B is closer than B's own positions.

**Motion amplitude:** end-effector (hands, feet) path length relative to the pelvis, divided by the reference rig's path.

| Clip | A | B | D | C6 |
|---|---|---|---|---|
| k00 | 1.21 | 1.04 | 1.01 | 1.13 |
| k01 | 0.88 | 0.92 | 0.72 | 0.86 |
| k02 | 1.99 | 1.40 | 1.57 | 2.03 |
| k03 | 1.03 | 0.92 | 0.79 | 0.91 |
| k04 | 1.12 | 1.12 | 0.90 | 1.20 |
| k05 | 0.81 | 0.80 | 0.66 | 0.83 |
| k06 | 0.78 | 0.78 | 0.59 | 0.98 |
| k07 | 0.74 | 0.80 | 0.56 | 1.03 |
| k08 | 0.82 | 0.80 | 0.56 | 0.94 |
| k09 | 1.04 | 1.05 | 0.91 | 1.06 |
| k10 | 1.08 | 1.00 | 0.92 | 1.00 |
| k11 | 0.91 | 0.85 | 0.77 | 0.96 |

Values above 1 at 6 fps mostly reflect jitter between keys (k02 A 1.99).

**Temporal (limb-bone world angular speed, mean of per-clip p95, °/s):**

| | A6 | B6 | D6 | C6 | C30 | G6 | G30 |
|---|---|---|---|---|---|---|---|
| speed p95 | 195 | 174 | 152 | 190 | 223 | 200 | 245 |
| mean angular acceleration (°/s²) | 499 | 434 | 336 | 513 | 1,187 | 532 | 1,902 |

- B is slightly smoother than A and keeps more speed than D.
- Steps > 1000 °/s: none, except C30 on k00 (4 steps, right forearm, native frames 1606 and 2079–2098, consecutive frames, i.e. WHAM rotation jumps rather than track gaps).

## 5. Does the W158 benefit survive the rig? (declared Q2)

- **Retained:** retained fraction 1.000 ≥ 0.8. Per clip, B's gains on k01 (−6.0°), k02 (−5.4°), k03 (−4.3°), k09 (−3.0°) and k10 (−3.0°) appear unchanged on the rig.
- Where W158 had worsened things (k05, k06, k07) the rig shows the same small or no change in direction error, plus higher root error in k07 (B 19.4° vs A 11.6°).
- The survival is guaranteed for limb directions by the contract. It is therefore a statement that **nothing in rotation, retargeting, skinning or export removes the gain**, not independent evidence that the gain looks better.

## 6. Mechanisms

- **Direction vs length.** B's improvement is in limb directions. Its bone-length jitter, which W158 had flagged (2.5 → 9.5 mm), cannot pass to a fixed-length rig: the jitter disappears and is paid for as position residual, not as a visible artefact.
- **Twist and unobservable parts.** Kept native from HMR in A, B and D, so B cannot fix forearm or shank twist, foot or hand orientation, or spine2. Distal twist p95 is 13–36° for all groups. No row exceeds 90°.
- **Smoothing.** D removes jitter and amplitude together. Low speed and acceleration, lowest path ratio in 11 of 12 clips, no direction gain.
- **Root.** B changes root orientation only through the pelvis Kabsch. No pooled gain. Worse in k07, better in k01 and k03.
- **WHAM.** Video-temporal and 30 fps, so its directions and root are usually better. Its weaknesses are partial tracking (k00 39 %, k02 54 %, k08 42 %, k04 52 % of the clip frames associated) and fast motion (k08).

## 7. Rig integrity

| Check | Result |
|---|---|
| Blender vs Python FK (bone vectors, Stage 0) | 6.2e-7 m |
| Bone lengths on the rig | constant (≤ 2e-15 m) in every group |
| Hyperextension rows (max over clips) | A 0, B 1.0 %, D 0, C6 1.1 %, G6 2.2 % |
| Distal twist > 90° rows | 0 everywhere |
| Mesh edge strain p99 (per clip max, mean over clips) | Ai 0.40, Bi 0.38, Di 0.39, C30 0.39; GT rig 0.32–0.45 |
| Frames with a collapsed triangle (area < 0.25 × rest) | Ai 20 %, Bi 17 %, Di 21 %, C30 16 % of frames; GT 0.3–2 % |
| Frames with an inflated triangle (> 4 × rest) | ≤ 1 % except GT k07 / k08 (30 % / 21 %) |

- Strain above 0.3 occurs in every frame of every group, including GT. It is a property of the low-poly 698-vertex linear-blend skin at the joints, not of any method.
- Collapsed triangles are more frequent for the estimated groups than for GT. The likely cause is joint configurations GT does not reach (deep elbow / knee folds). This was not traced to a single bone.

**Export / re-import:**

| Action | Existing exporter (default simplification) | Simplification off |
|---|---|---|
| Stage 0, A6 6 fps keys, k01 | bones 1.56 mm, vertices 1.78 mm | 1.1e-6 m |
| Review set, 30 fps display Actions (20 Actions) | bones 1.6–34.8 mm, vertices 2.0–36.4 mm (k00 largest) | ≤ 4e-6 m |

- Armature-only FBX bound to the skinned asset: identical deviation to the skinned FBX, when bound the way an engine applies an animation-only file (each bone's parent-relative transform by name).
- Naive Blender Action reassignment of the imported armature-only Action is off by 0.66 m. The imported armature has 66 bones (15 leaf bones added) and rests differing up to 0.23 m in the fingers.
- Re-imported scene: 30 fps, mesh and 49 vertex groups present.
- **Stage 0 verdict FAIL** (declared stop condition: export > 1 mm). The tolerance was not changed. The human decided to record FAIL and continue.

## 8. Videos and assets (private)

`user_eval/W159_rigged_animation/` (index row in `user_eval/README.md`):
- 34 primary videos: 11 clips × {source camera, side, 3/4}, plus k00 source camera only. Panels: Source | A | B | C | D, same mesh, scale, lights and camera, 30 fps = real time, rates labelled per panel. "NO DATA (track gap)" marks frames WHAM did not track; "HELD" marks 6 fps key gaps > 0.5 s.
- 4 diagnostic videos (separate folder): GT reference rig next to A/B/C/D for k01, k07, k08; stepped 6 fps keys vs slerp display for k01.
- FBX assets for k00, k01, k04, k08, k10 × {A, B, C, D}: armature-only and skinned, each from the existing exporter and with simplification off.
- No user-video A/B/D: the HMR 2.0b checkpoint is not available, so new HMR inference (fencing, S1) was impossible. Those groups would be NOT RUN.

**View note:** orientations are camera-relative (no gravity), so the camera's own pitch appears as body lean in the side and 3/4 views. The grid is the camera's horizontal plane, not the ground. The source-camera view was checked numerically (feet point along the camera forward when the subject walks away, cos 0.85–0.97).

## 9. Deviations from the declaration (disclosed, declaration not edited)

1. Real-data identity check 1.03e-6 instead of the declared < 1e-9 (float32 W158 inputs; the exact no-op is covered by tests).
2. Root and thorax orientation errors were added after the first transfer, as post-hoc diagnostics only.
3. Stage 0 export tolerance failed. The human decided to continue. The bind check uses an engine-equivalent per-bone bind; naive reassignment is reported.
4. Peak memory was not logged.
5. GT rig (G30) mesh check and diagnostic renders were added to `check` / `render` for reference; G is never in primary videos.

## 10. Tests, reproduction, resources

- `tests/test_w159_rigged_animation.py` — 15 tests:
  - joint mapping and profile bones;
  - asset and code pins;
  - rest / bind consistency;
  - swing no-op, direction match, kept lengths and unobservable locals, pure swing;
  - min_rot / Kabsch;
  - no-op giving identical rig channels;
  - rig bone lengths under fluctuating targets;
  - slerp keys / midpoints / holds and recomputable display flags;
  - timestamps / playback rate;
  - angular speed and path ratio;
  - Stage 0 evidence (FK pass, attribution run within 1e-5 m, no missing bones);
  - aggregate-only evidence.
- Synthetic contract tests are separate from the real-video evaluation. Non-regression: W149 / W150 / W151 suites (see the commit).
- Reproduction:
  - vislab70: `w159_remote.py plan`, WHAM via `w152_data.py wham` with `plan/wham_plan.json`, then `w159_remote.py states` and `crops`.
  - Local:
    - `PYTHONPATH="src;scripts" .venv_build_full/Scripts/python.exe scripts/w159_local.py transfer`;
    - then `smoke`, `build`, `render`, `check` and `compose`;
    - then `scripts/w159_evidence.py`.
- Resources: WHAM 3,319.5 s (vislab70 3080 Ti); Blender 1,463 s (local RTX 5080, sequential, after ReST-GI); CPU for states, transfer and compose.

## 11. Scope and uncertainty

- 12 clips from 3DPW TEST, 12 clusters. The intervals are wide (B − A CI spans 2°).
- Direction-error survival is guaranteed by the contract. The only open question it leaves is whether the motion **looks** better on the rig, and that is the pending human review.
- The 6 fps groups are shown interpolated. Visual smoothness of A/B/D partly comes from slerp, not from the method. C is shown at its real 30 fps.
- Twist, hands, feet and spine2 are unobservable for B / D and stay HMR-native. Any twist problem is shared by A, B and D.
- Camera-relative orientation without gravity. No root motion. Foot contact and ground cannot be judged.
- The mesh is a low-poly mannequin. Skin quality on a production character was not tested.
- The C6 comparison uses only frames where WHAM tracked the actor (coverage 39–100 %).

## 12. Human review (2026-12-23, after the report)

**Finding (human):** the rigged poses do not match the source. Examples:
- a man walking who brings his hand to his nose: the rig's hand does not get near the nose;
- a man walking while holding his bag strap: the rig's hand stays well away from the shoulder.

**Diagnosis (human):** the path copies only joint rotations, so the result reproduces the source only if every bone length (and proportion) is identical. Keeping the rig's bone lengths fixed so the result is usable as an animation therefore loses where the hand lands relative to the body.

**Measurements added after the review (descriptive, not a verdict):**
- **Rotation transfer per bone.** After removing one global rotation, the angle between each rig bone and its SMPL segment is:
  - 0.5–3.5° for limbs, hands, feet, neck and clavicles (k01 G / A, k08 G / C);
  - 5–48° for `spine_01` / `spine_03`, from the W151 chain mapping of 3 SMPL spine segments onto 5 rig bones.
  - So the rotations are carried; the mismatch is not a broken transfer.
- **Proportions** (segment / leg length, k01 subject vs BaseRig):

  | Segment | Subject | Rig |
  |---|---|---|
  | upper arm | 0.304 | 0.325 |
  | forearm | 0.315 | 0.319 |
  | clavicle | 0.153 | 0.208 (+36 %) |
  | neck→head | 0.123 | 0.060 (half) |
  | shoulder width | 0.468 | 0.444 |

  Each subject also has their own betas, while the rig is the same for everyone.
- **Hand–body relations, GT motion through the same retargeting** (no estimation error; joint level):
  - wrist-to-head distance changes by p95 7–18 % of leg length (≈ 6–15 cm) between the subject's skeleton and the rig;
  - wrist-to-same-shoulder distance changes by 1–5 % (≈ 1–4 cm).
- **Not measured: surface contact.** Joint distances cannot show whether the hand touches the nose or the strap at the shoulder surface. The mannequin's body and head surface differ from the subject's, and the hand and finger rotations are HMR's own (W159 contract: not observable from 17 joints).
- **Estimation error adds to this.** A / B / C differ from G at the same frames (e.g. k03 right wrist-head closest approach: G 36 cm, A 25 cm).

These measurements do not change the declared verdicts in §5 (limb **directions** survive). They do bound what those verdicts mean: preserving directions with fixed bone lengths does not preserve where hands and feet land relative to the body, and the review rejects the result on that ground.
