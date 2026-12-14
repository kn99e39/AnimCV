# Worklog — Chain-aware Anatomical Retargeting: Preserving Whole-body Geometry Across Skeletons (2026-12-14)

Batch 151 ran on branch `Dual_Stage_Generator`.

- No branch, worktree, history-rewrite or push operation was performed. Automation stays paused.
- `docs/next_batch.md`, `scripts/batch_automation.py` and `third_party/mmpose/` were not edited. Their hashes are in the protected set and were checked before and after every stage.
- No model was trained or acquired. No GPU inference and no paid compute were used.
- **Compute, as chosen by the human before the run** ("70 CPU + 로컬 Blender"):
  - vislab70 CPU (`CUDA_VISIBLE_DEVICES=` empty): SMPL / 3DPW referenced evaluation.
  - Local CPU and Blender 5.1: everything else.
  - LabServer63 was not used.

[Frozen declaration](../examples/experimental_body_frame/w151_declaration.json) · [Aggregate evidence](../examples/experimental_body_frame/w151_result.json) · [Living path-status / contract page](HMR_NATIVE_PATH_STATUS_AND_CONTRACT.md) · evidence script `scripts/w151_evidence.py`

**Overall.**
- **Mechanism.** The W150 trunk distortion is a property of the transfer correspondence, not of WHAM or the camera.
  - The error is present at the source **rest** pose: 13.4° pelvis→neck on the real fresh subject, 12.4° on the generic skeleton.
  - It is invariant to root orientation to 4e-14°.
  - It remains 10.8° median when the 3DPW reference drives the transfer instead of WHAM.
- **Candidate.** One candidate, `smpl24_to_baserig_full_chain_v1`, selectable only via `--scope full_chain`.
  - Pelvis→neck transfer error: pooled median **17.2° → 1.5°** in Python and in Blender readback (2137 frames, 6 motions).
  - Normalised trunk-shape RMS: **18.8% → 2.0%** of chain length.
  - Every non-spine channel is unchanged: Blender stored keys identical, Python ≤1e-13.
- **Referenced 3DPW rows (2033, including 901 held-out rows):**
  - Reference-relative pelvis→neck error: **19.6° → 4.9°**. WHAM's own SMPL chain is at 4.5° against the same reference.
  - What remains after B is mostly reconstruction error.
- **What W151 does not fix:**
  - **Whole-body backward lean** of the upright fencing start pose (side view). It is identical in A and B, because the legs lean with the trunk. Its cause was not measured here.
  - **Pelvis→wrist direction** keeps 6.7–9.4° residuals on stairs/running. The arms are W150's.
  - **Chain floor:** a ~1.5° pelvis→neck residual remains, set by the rigid neck attachment and the chord-vs-arc discretisation.

| Hypothesis | Declared verdict | Reading |
|---|---|---|
| H1 Mechanism | **SUPPORTED** (4/4) | Root invariance 4.7e-14°. Reference-input baseline 10.8° = 0.61 × WHAM-input 17.8°. The straight-spine arc controls still show 1.2° / 3.3° baseline error with no WHAM and no camera. Python baseline reproduces the W150 Blender attribution within 4e-5°. |
| H2 Chain fidelity | **SUPPORTED** (4/4) | Dev pooled E_pn 17.23° → 1.55° (0.090×). B better in 6/6 dev populations and on held-out (21.5° → 1.45°). Referenced WHAM-input 0.085×, reference-input 0.131×. E_shape 0.106×. |
| H3 Anatomical preservation | **SUPPORTED** (8/8) | Object channel array-equal. Non-spine Python ≤9.4e-14, Blender stored keys 0.0. Thorax/neck/head anchors 0.0°. Chord contract 4.2e-13° (Python), 1.5e-4° (Blender float32). Twist controls monotone with terminal 45° ± 4e-13. Zero temporal violations. Bone length ≤4.4e-7 m, readback vs FK ≤1.7e-6 m. Non-spine native recovery from keys ≤8.2e-6°. |
| H4 Actual animation | **SUPPORTED** (4/4) | 6 candidate Actions, 88 CONSTANT fcurves, integer keys, single ownership, no location keys. Blender readback E_pn 17.23° → 1.55°, B better in 6/6. Disposable edit + exact restore. Identical-view A/B renders, protected files unchanged. Human acceptance is separate and pending. |

---

## 1. Mechanism (Phase 1)

**Start / end revisions.**
- **Start:** `a9dbd43` (W150 worklog). Recorded as `repository_head_at_freeze`.
- **End:** `be43d22` (code, tests, declaration, evidence, docs), then this worklog. Local commits only.
- **Declaration:** frozen before any measurement. SHA-256 of the working copy is `4aab6087…257e`; every W151 output records it. The LF-normalised hash is `faa288f9…ff39`.

**W150 transfer of the spine.**
- `smpl24_to_baserig_full_v1` drives spine bones one-to-one: SMPL `spine1→spine2` → `spine_01`, `spine2→spine3` → `spine_03`, `spine3→neck` → `spine_05`.
- Desired rotation: `W = Q·D·R_rest`, where `D` is the rest correspondence (rig rest axis → source rest segment direction).
- `spine_02` and `spine_04` get identity basis, so they keep the rig's rest geometry relative to their parents.

**The two chains do not have the same structure:**

| | segments | lengths | rest geometry |
|---|---|---|---|
| SMPL (fresh subject) | pelvis→spine1→spine2→spine3→neck | 11.5 / 14.6 / 6.2 / 22.5 cm | 14° back, —, 21° forward, 13° back (curved) |
| BaseRig | spine_01..05 + rigid spine_05.tail→neck_01.head | 6.8 / 7.2 / 8.5 / **19.4** / 7.9 + 4.2 cm | rest y-dir −0.19 … +0.29 (curved the other way) |

Normalised breakpoints: source ≈ [0, .21, .48, .59, 1], target ≈ [0, .126, .26, .417, .777, .923, 1].

**Why this produces the trunk error:**
- Under one-to-one rest correspondence, `spine_03` (8.5 cm) takes the direction of the *short, 21°-forward* SMPL segment.
- The long `spine_04` (19.4 cm, 36% of the chain) is not driven at all.
- The resulting polyline mixes source rest directions with rig rest directions. Its pelvis→neck direction is wrong already at the rest pose.

**Evidence (all prospective, under the frozen declaration):**
- The error exists without any motion and without WHAM. In the synthetic neutral pose (identity rotations), baseline pelvis→neck error is:
  - 13.39° on the real fresh-subject rest skeleton
  - 12.42° on the generic W149 skeleton
  - 1.14° on a straight-spine skeleton

  So the **curved source rest chain mapped bone-by-bone** is the dominant term.
- The error is root/camera invariant. Random root orientations change baseline E_pn by ≤3.2e-14° (fresh, 60 frames) and ≤2.8e-14° (synthetic).
- The error is not WHAM's. On the same 2033 referenced rows, baseline E_pn is:
  - WHAM input: 17.76°
  - 3DPW reference input: 10.80° (ratio 0.61)

  The reference input drives the same distorting transfer. The lower value reflects the reference subjects' gender-specific rest skeletons and poses.
- The Python baseline reproduces the W150 Blender attribution (`trunk_from_pelvis` median) within 4e-5° in all six populations: fresh 17.41, c02 18.15, c03 16.51, c05 28.17, c06 16.20, S1 14.92.

## 2. Constraints (frozen before evaluation)

**Correspondence.**
- Source chain: pelvis → spine1 → spine2 → spine3 → neck. Segment owners: pelvis (Q = I, pelvis-relative), spine1, spine2, spine3.
- Target chain: spine_01.head → spine_01..05 tails → neck_01.head.
- Both chains are parametrised by normalised arc length (rest lengths).
- Anchors: spine_01.head ≡ pelvis (u = 0), neck_01.head ≡ neck (u = 1).

**Hard constraints.**
1. Object channel identical to W150.
2. `spine_05` keeps the W150 desired rotation (thorax anchor). Hence clavicles, neck, head, arms and legs keep their W150 desired rotations.
3. `spine_01..04`: the bone axis equals the posed source chord over the same normalised interval (chord fidelity).
4. Rotation only: no location keys and no bone-length change.

**Soft objectives.**
- Twist of `spine_01..04` follows a geodesic rotation field along the source chain. Knots sit at source segment arc midpoints, carrying the segment owners' rotations; the field is clamped at the ends.
- Rest equivalence: at the source rest pose the target spine takes the source *rest* chord directions. This is the same convention W150 uses for every driven bone.

**Feasibility (reported, not forced).**
- The end anchor (neck_01.head direction) is not a hard constraint. With rigid target lengths, a hard thorax anchor and exact chord matching, the target polyline is the source polyline resampled at the target breakpoints. Its segments have arc length, not chord length.
- The final 4.2 cm attachment is rigid in the `spine_05` frame. The residual pelvis→neck error is therefore a chain-discretisation floor, measured at about 1.4–1.6°. No constraint was relaxed or tuned to remove it.
- The thorax interval [v₄, v₅] = [.777, .923] lies inside the last source segment (u₃ ≈ .59) on every frame of every population (2137/2137 dev, all referenced rows). The thorax anchor and the chord rule therefore never conflict on `spine_05`.

## 3. Candidate (Phase 2, one candidate)

- **Profile:** `src/hmr_native/chain.py`, `smpl24_to_baserig_full_chain_v1` with chain `smpl_spine4seg_to_baserig_spine5_v1`.
- **Base transfer:** runs `transfer()` from W150 unchanged, then overrides `W` for `spine_01..04`:

  ```
  chord_j  = P_src(v_j) − P_src(v_{j−1})                  (posed source polyline, armature axes)
  D_j      = two-vector rest correspondence (rig rest y → source REST chord_j; forward secondary)
  W0_j     = Field((v_{j−1}+v_j)/2) · D_j · R_rest_j       (slerp field of segment-owner rotations)
  W_j      = MinRotation(y(W0_j) → chord_j) · W0_j
  ```

- **Basis:** solved along `rig.order` as in W150.
- **Channels:** W150 `full` plus `spine_02` and `spine_04` (21 pose bones, 88 fcurves).
- **Selection:** `python -m hmr_native animate --scope full_chain`. `--scope` default stays `full`. `hmr_native.profiles.SCOPES` and `transfer.py` are byte-identical to `6c6f89e`.
- **Hashes:** candidate `chain.py` `a1a3d541…` and `cli.py`, plus all instruments, pinned in the declaration.
- **Amendment 1** (before any measurement): `authenticate` now compares the committed W150 result JSON with CRLF→LF normalisation. `core.autocrlf=true` makes the working copy CRLF; `git status` reports it unchanged. No metric, gate, population or candidate change.

## 4. Synthetic controls (`result/w151/controls.json`)

Pelvis→neck E_pn (deg) and normalised shape RMS (% of chain), A = W150 full, B = candidate:

| control | A E_pn | B E_pn | A shape | B shape |
|---|---|---|---|---|
| real fresh subject, neutral | 13.39 | 1.54 | 13.6 | 1.8 |
| real fresh subject, bend forward 30° | 15.57 | 1.52 | 17.3 | 1.3 |
| real fresh subject, lateral 30° | 13.58 | 1.60 | 13.9 | 2.1 |
| generic W149, neutral | 12.42 | 1.51 | 12.6 | 1.6 |
| straight spine, neutral | 1.14 | 1.44 | 2.5 | 0.8 |
| straight spine, arc 30° (discretisation-only) | 1.18 | 1.40 | 3.3 | 1.1 |
| straight spine, arc 60° | 3.33 | 1.42 | 8.2 | 1.9 |
| unequal lengths, bend back 20° | 3.10 | 1.46 | 5.3 | 1.0 |

The full table covers 4 skeletons × {neutral, bend ±, lateral, twist 45°, bend+twist} plus 2 arcs.

**Reading:**
- On curved-rest skeletons, B removes 88–90% of the pelvis→neck error.
- On a **straight** source spine, the baseline is already small (1.1–3.3°). There B's E_pn is **slightly worse** at neutral and arc 30° (1.44 vs 1.14, 1.40 vs 1.18), because of the ~1.4° floor from the rigid neck attachment. B's shape RMS is still 2–4× lower everywhere.
- Real SMPL subjects have curved rest spines, so this case does not occur in the referenced data. It is recorded as a negative.

**Twist.** Pure 45° axial twist (15° at each of spine1/2/3), measured about the source vertical:

| | spine_01 | spine_02 | spine_03 | spine_04 | spine_05 |
|---|---|---|---|---|---|
| A (W150) | 15.0 | 15.0 | 30.0 | 30.0 | 45.0 |
| B | 0.0 | 5.5 | 14.7–14.9 | 33.7–34.4 | 45.0 |

- B is monotone on all 4 skeletons. Terminal error vs 45° is ≤4e-13°.
- B puts no twist in `spine_01`, because its interval lies inside the pelvis segment (Q = I).
- With bend + twist, the terminal is 45.9°. That is the bend's contribution about the vertical axis; it is not gated.

## 5. Referenced A/B (`result/w151/referenced/referenced.json`, vislab70 CPU, 28 s)

**Populations (rows):**
- Group B: 682, same selection as W150.
- Fresh: 450.
- Held-out: 901, from W146B clips c00, c01, c04, c07 and c08, none used by W150/W151.
  - Frames: f % 3 == 1 in the scored interval, excluding the 225 candidate frames that are W146B phase-4 rows. The exclusion is asserted.
  - Reference valid, with the WHAM track associated by `w146b_evaluate.associate`.
  - The row count is slightly above the declared ~400–900 estimate (c00 240, c01 192, c04 228, c07 121, c08 120).

**Pelvis→neck median (deg):**

| population | WHAM input A → B | reference input A → B | final (rig from WHAM vs reference) A → B | WHAM SMPL vs reference (no retarget) |
|---|---|---|---|---|
| Group B | 17.36 → 1.55 | 9.02 → 1.46 | 17.23 → 4.24 | 4.22 |
| fresh | 17.41 → 1.48 | 10.88 → 1.40 | 20.21 → 5.80 | 4.90 |
| held-out | 21.49 → 1.45 | 13.02 → 1.38 | 20.81 → 4.99 | 4.48 |
| **all** | **17.76 → 1.51** | **10.80 → 1.42** | **19.62 → 4.89** | **4.52** |

- The source-transfer error (rig vs its own input) and the final reference-relative error are kept separate.
- Final error p90: A 28.3° → B 10.3°.
- Shape RMS, all rows: WHAM input 19.9% → 2.0%; reference input 15.7% → 1.5%; final 23.1% → 6.2% (WHAM SMPL alone 5.3%).

## 6. Trunk / orientation / twist (development populations, Python = Blender)

| | S1 | fresh | c02 | c03 | c05 sitting | c06 |
|---|---|---|---|---|---|---|
| E_pn A median | 14.92 | 17.41 | 18.15 | 16.51 | 28.17 | 16.20 |
| E_pn B median | 1.57 | 1.48 | 1.60 | 1.55 | 0.45 | 1.56 |
| E_pn B max | 1.63 | 1.55 | 1.61 | 1.58 | 0.77 | 1.59 |
| shape A / B (%) | 14.6 / 2.0 | 20.0 / 2.0 | 19.3 / 2.2 | 18.0 / 1.8 | 34.4 / 3.9 | 17.5 / 1.7 |
| pelvis→head A / B | 12.7 / 1.0 | 13.0 / 0.8 | 13.5 / 0.6 | 12.5 / 0.6 | 21.2 / 1.8 | 12.7 / 0.7 |
| pelvis→shoulder L A / B | 14.3 / 2.7 | 16.1 / 1.6 | 17.8 / 1.1 | 15.7 / 1.0 | 30.2 / 4.9 | 14.9 / 1.1 |
| pelvis→wrist L A / B | 10.7 / 2.7 | 11.9 / 3.4 | 18.8 / 9.2 | 22.0 / 6.7 | 11.5 / 6.2 | 13.4 / 3.2 |

- **Thorax, neck and head** orientation: identical to W150 (anchor geodesic 0.0° on every frame). The trunk *position* of shoulders and head improves because the chain beneath them changed.
- **Twist:** local twist about each spine bone's own axis (p99, deg). B spreads twist over `spine_02..04` (fresh p99 5.5 / 9.7 / 10.7). A concentrated it in `spine_01/03` (12.3 / 9.0). B's `spine_01` has 0.0 twist. Not gated; reported.
- **Wrist residuals** remain 6–9° on stairs/running/sitting. These are not trunk errors: the arm chain is W150's, and the rig shoulder offsets and proportions differ from SMPL. Not addressed (out of scope, no limb corrections).

## 7. Descendants (Phase 3)

- **Python:**
  - Every non-spine channel `|B − A|` ≤ 9.4e-14 (float accumulation through the changed parents).
  - Object channel array-equal.
- **Blender:**
  - Stored non-spine keys of the B Actions are byte-identical to the A Actions (max |Δ| = 0.0).
  - Native SMPL rotations recovered from B's keys match the source within 8.2e-6°. That is the arccos floor of `geodesic_deg`, which reads ~2e-6° for numerically identical rotations.
- **`spine_05`:** its local key differs from A (its parent `spine_04` changed). Its armature rotation equals the W150 `W` exactly. This is the expected parent-child composition and is covered by a test.
- **Temporal continuity:**
  - Zero transitions where B's max spine-bone step exceeds the source's max spine-segment step + 1°, in all 2137 frames.
  - B's max step equals A's (e.g. c02 7.61°, source 7.58°). c05: B 0.94° vs A 1.18° (source 1.05°).

## 8. Blender (Phase 5)

**Six candidate Actions**, built by the real CLI (`python -m hmr_native animate --scope full_chain`, 17.6 s total):
- S1 (240 frames; the W149 S1 state saved as a common state; arrays_sha256 `f850348e…`), fresh 450, c02 311, c03 242, c05 448, c06 446.
- Each has 88 fcurves, all CONSTANT, integer keys, no location keys, and a single Action on the armature object (`root`). Object-level path is `rotation_quaternion` plus 21 pose-bone paths. Frame mapping is complete.

**Readback** (fresh Blender process; world → armature via `inv(matrix_world)`):
- pelvis→neck pooled median A 17.23° → B 1.55°, identical to Python. Per motion it equals the §6 table.
- Chord contract ≤1.5e-4° (float32).
- Bone length change ≤4.4e-7 m.
- B readback vs Python FK ≤1.7e-6 m. Build equals readback.

**Edit / restore.** A disposable copy of `fresh_chain.blend` had `spine_03` edited by 15° at frame 100, then was restored from the recorded key values.
- Digest equal; fresh-process readback digest equal; world difference 0.0 m; original file unchanged.
- Blender's undo operator is unavailable in background mode, as in W150, so it was not used.

**A/B renders.**
- Identical front / side / oblique orthographic views for A and B, framed from the union of A and B deforming-bone bounds.
- Frames: fresh 113, S1 31, c02/c03/c05/c06 30 each. 1584 PNGs, 24 s. Composed into `user_eval/W151_chain_spine`.

**Agent's own visual reading** (not a substitute for human acceptance):
- **Sitting (c05):** A's trunk folds forward at mid-spine; B's trunk is straight above the pelvis, like the source.
- **Fencing lunge / reach:** B's trunk is a smooth curve where A shows a kink.
- **Upright fencing start (frame 0, side view):** A's trunk curves; B's is straight. **The whole body still leans backward in both A and B.** The legs lean with the trunk, so this is not a spine-correspondence effect. W150's user_eval note attributed this lean to the spine mismatch; W151 shows that the trunk curvature part was spine-related but the whole-body lean is not. Its cause (root orientation, camera frame vs gravity, or other) was **not measured** in W151.

## 9. Supported / unsupported

**Supported** (measured, prospective, frozen gates):
- The W150 trunk distortion is a correspondence effect: present at rest, root-invariant, present with reference input.
- One chain-aware candidate removes ~91% of it in the source-transfer metric and ~75% of the final reference-relative error, down to WHAM's own error level.
- The improvement holds on held-out clips and on all six motion types.
- Thorax, neck, head, arms and legs are preserved exactly.
- The result is a real editable Blender Action.

**Not claimed:**
- That B is the animation a human prefers (pending `user_eval`).
- That B is the HMR-native default: it is not adopted, and the default scope stays `full`.
- That the remaining ~1.5° floor or the wrist residuals are solved.
- Anything about root motion or the whole-body lean.
- Anything about non-SMPL sources or non-BaseRig targets: the chain spec is general, but only this pair was evaluated.

## 10. Negatives and limitations

1. **Discretisation floor:** about 1.4–1.6° pelvis→neck. On a straight source spine B is slightly worse than A in E_pn (1.44 vs 1.14 at neutral). Not tuned away.
2. **Whole-body backward lean** in the upright fencing start pose is unchanged and was not measured. This corrects the W150 user_eval wording as far as the *whole-body* lean is concerned.
3. **Pelvis→wrist:** 6.7–9.4° residual on stairs/running (W150 arm chain, rig proportions).
4. **Twist distribution is a soft design choice.**
   - B puts zero twist in `spine_01`, because that interval lies inside the pelvis segment.
   - A human may prefer some lumbar twist.
   - It is monotone and anchored, but no anatomical twist ground truth exists here.
5. **Held-out scope:** the held-out rows are *frames* of W146B clips that W150/W151 never used. They are not new subjects or new capture conditions. Their neighbouring frames were W146B phase-4 rows.
6. **Metric precision:** `geodesic_deg` (arccos of the trace) has a ~2e-6° floor near identity. Declared ≤1e-6° gates were evaluated on values that were exactly 0.0. The tests use matrix residuals for near-identity checks; 4 test assertions were tightened that way after a first run (test code only; no instrument or gate change).
7. **Undo:** Blender's undo is unavailable in background mode; restoration uses recorded key values (as in W150).

## 11. Tests, resources and reproduction

**Tests.**
- `tests/test_w151_chain.py`: 22 tests. Covers:
  - correspondence and breakpoints; non-parent chains rejected
  - min-rotation / slerp
  - chord + thorax anchor + non-spine identity on generic / straight / unequal skeletons
  - SO(3) / FK / bone lengths; parent-child composition
  - rest equivalence; twist monotone with terminal 45°; forward / back / lateral bends
  - root invariance; temporal continuity and quaternion hemisphere
  - default scopes unchanged / opt-in; CLI help; frozen declarations + historical preservation
  - Blender Action contract and edit / restore (run artefacts)
- **Pre-commit working tree, full `pytest tests`** with the W150 interpreter (`.venv_build`, py3.14): 1777 passed, 161 failed, 138 errors, 70 skipped. Against W150's post-commit failing IDs, the only differences were:
  - `test_w149_hmr_native_state.py::test_no_production_source_changes`: uncommitted `src` changes, expected before commit, as in W150.
  - 4 W151 tests: the arccos-floor tolerance, fixed in the test code.
- **Commit-time check (after `be43d22`):**
  - `test_w149_hmr_native_state.py` + `test_w150_hmr_native.py` + `test_w151_chain.py`: 88 passed, including `test_no_production_source_changes`.
  - Full `pytest tests`: 1782 passed, 156 failed, 138 errors, 70 skipped. 1782 = W150's 1760 + the 22 new W151 tests.
  - The failing and erroring IDs are **identical** to W150's post-commit run (`result/w150/pytest_full_after_commit.ids`). No new regression and nothing fixed. The pre-existing failures are environment or older-contract problems, as listed in Worklog 150 §16.

**Resources.**
- vislab70 CPU: 28 s for the referenced run (948 MB RSS), plus a silent 3-frame smoke run.
- Local CPU: under 1 min total for controls, dev and evidence.
- Local Blender: about 1 min (Actions 17.6 s, readback eval 3 s, edit 2.3 s, renders 24 s).
- Storage: `result/w151` 212 MB, `user_eval/W151_chain_spine` 11 MB, vislab70 `/ssd/nd/animcv-w151` 3.5 MB.
- All well within the declared 30 min CPU / 60 min Blender / 1 GB budget. Nothing restricted was committed: no SMPL model or arrays, no 3DPW per-frame data, no `.blend`, renders or states.

**Reproduction.**
```
PYTHONPATH="src;scripts" python scripts/w151_chain.py authenticate
PYTHONPATH="src;scripts" python scripts/w151_chain.py controls
PYTHONPATH="src;scripts" python scripts/w151_chain.py dev
# vislab70 (CPU), repo synced to /ssd/nd/animcv-w151/repo:
CUDA_VISIBLE_DEVICES= <wham-env python> scripts/w151_remote.py referenced --out /ssd/nd/animcv-w151/referenced --declaration-sha256 <sha>
PYTHONPATH="src;scripts" python scripts/w151_chain.py actions        # = python -m hmr_native animate --scope full_chain ×6
PYTHONPATH="src;scripts" python scripts/w151_chain.py blender-eval
PYTHONPATH="src;scripts" python scripts/w151_chain.py edit
PYTHONPATH="src;scripts" python scripts/w151_chain.py render
PYTHONPATH="src;scripts" python scripts/w151_chain.py compose        # needs cv2 (.venv_build_full)
PYTHONPATH="src;scripts" python scripts/w151_evidence.py
python -m pytest tests/test_w151_chain.py -q
```

## 12. Separate H1–H4 judgments (against the frozen declaration)

- **H1 Mechanism: SUPPORTED.**
  - (a) Root invariance ≤4.7e-14° (≤1e-9).
  - (b) Reference/WHAM baseline ratio 0.61 (≥0.5).
  - (c) Straight-spine arc baselines 1.18° / 3.33° (≥1°).
  - (d) W150 attribution reproduced within ≤3.9e-5° (≤0.2°).
- **H2 Chain fidelity: SUPPORTED.**
  - (a) Dev pooled E_pn ratio 0.090 (≤0.5).
  - (b) B better in 6/6 dev populations and on held-out.
  - (c) Referenced ratios 0.085 (WHAM input) and 0.131 (reference input).
  - (d) E_shape ratio 0.106.
- **H3 Anatomical preservation: SUPPORTED.**
  - (a) Object channel equal.
  - (b) Non-spine 9.4e-14 / Blender 0.0.
  - (c) Anchors 0.0°.
  - (d) Chord 4.2e-13° / 1.5e-4°.
  - (e) Twist monotone, terminal ≤4e-13°.
  - (f) 0 temporal violations.
  - (g) Bone length 4.4e-7 m, FK 1.7e-6 m.
  - (h) Non-spine native recovery 8.2e-6°.
  - Shoulder and wrist relations are reported, not gated.
- **H4 Actual animation utility: SUPPORTED.**
  - (a) 6/6 Actions valid.
  - (b) Blender pooled ratio 0.090; 6/6 motions better.
  - (c) Edit / restore exact.
  - (d) Identical-view renders; protected files unchanged.
  - Human acceptance is a separate judgment and is **pending**.

The W150 verdicts are untouched. W150 H3 stays NOT SUPPORTED as declared (elbow off-hinge 3.91° vs ≤0.01°). W151 did not change the limb or hinge handling.

## 13. Documentation changes (Phase 6)

- **New living page** [HMR_NATIVE_PATH_STATUS_AND_CONTRACT.md](HMR_NATIVE_PATH_STATUS_AND_CONTRACT.md). It contains:
  - The four-way distinction: legacy default Production / opt-in HMR-native foundation / experimental W151 candidate / future Motion-aware VLM.
  - The layer vocabulary: native source anatomy / canonical state / transfer profile / chain constraints / editable channels.
  - The review's state-contract concerns, **recorded, not fixed**, and verified in code. No narrow fix was needed for W151, because its instruments re-validate inputs explicitly:
    - FK consistency is reported but not enforced by `validate()`.
    - `subset()` keeps stale parent time and validity metadata.
    - `save()` writes only common arrays, so optional arrays would be dropped silently.
    - WHAM runtime identity: weights and SMPL are pinned, but the WHAM code version and the model passed to `track_to_state` are not.
- **`Architecture_v3_FramePose.md`:** a dated status note (2026-12-14) with the four-way table and a link. FramePose contracts are unchanged.
- **`docs/README.md`:** a dated W151 entry and the path distinction.
- **`user_eval/W151_chain_spine/`:** Korean README, review questions and index row (gitignored).
- `PRODUCT_VISION.md` is unchanged; no human architecture decision was made in W151.
