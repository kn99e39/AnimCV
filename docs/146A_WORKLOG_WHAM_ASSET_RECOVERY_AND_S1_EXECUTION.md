# Worklog — WHAM Asset Recovery and S1 Execution (2026-12-07)

Batch 146A continues the W146 experiment on `LabServer69`. Its starting checkout was `Dual_Stage_Generator` at `868fcb7cb31e38c10c5cc84fe37845a91cca2857`, aligned with origin. The original W146 Worklog and its `QUALIFICATION_BLOCKED` preflight record are preserved. No Production, Camera Geometry, Generator, automation or historical contract files were edited. [W146](146_WORKLOG_TEMPORAL_RGB_RECONSTRUCTION_QUALIFICATION_BLOCKED.md)

**PARTIAL EVIDENCE.** WHAM is **TECHNICALLY EXECUTABLE**. The recovered licensed SMPL model and released WHAM weights ran on authentic S1, producing a complete camera-relative anatomical track for the scored 240 frames. A matched 3DPW accuracy result, causal mechanism result and Blender A/B remain unavailable. [S1 execution evidence](../examples/experimental_body_frame/w146a_s1_execution_result.json)

## Asset recovery

- The historical LabServer63 neutral SMPL directory still lacked the binary and provenance. Its named AnimCV images were still listed and the W97 Dockerfile installs code and dependencies without bundling the body model. Targeted checks covered the named AnimCV checkouts and cache on LabServer63, the Mac's AnimCV artifact roots, the Windows W10x data roots and the preserved LabServer69 scratch. The directory state is consistent with cleanup. The exact deletion event remains unverified. [W97](Summary_1_140/97_WORKLOG_EXTERNAL_RGB_BODY_STRONG_BASELINE.md) · [W97 Dockerfile](../scripts/w97_hmr2.Dockerfile)
- The licensee downloaded the official SMPLify archive. Safari expanded it and the ZIP bytes were unavailable for historical hash comparison. The extracted `basicModel_neutral_lbs_10_207_0_v1.0.0.pkl` measured 39,001,280 bytes and SHA-256 `98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42`, consistent with W97. The existing structural test passed on Mac and LabServer69. The model has 6,890 vertices, 24 joints, 10 shape components, 207 pose blend shapes, a 2 × 24 kinematic tree and a 24 × 6,890 joint regressor. The authenticated source was installed in private W146A scratch under the name expected by WHAM. [Official SMPLify download](https://smplify.is.tue.mpg.de/download.php) · [SMPLify terms](https://smplify.is.tue.mpg.de/license.html) · [Recovery record](../examples/experimental_body_frame/w146a_asset_recovery.json)
- The automatic approval review first rejected the cross-host transfer pending explicit authorization. The licensee authorized the private research-server installation, the retry succeeded and the receiving SHA-256 matched. A GitHub query reported `kn99e39/AnimCV` as `PUBLIC`. The binary remains under the checkout's ignored `result/w146a/assets/` path and in server scratch. Only verification metadata went into local commit `c2bb413`. The branch was not pushed.
- The Mac's `~/animcv-local-data/w97` contained the exact W97 predictions and population, and `w100` contained the frozen S0 checkpoint. These three hashes were verified again after staging copies on LabServer69. The existing W98 rerun report was recovered. The exact historical S0 TEST and VALIDATION predictions remain authenticated by W146 on LabServer63. The Windows W102 `data` directory yielded 36 raw reference pickles, their source-byte manifest, and the 9,251-image archive `w102_all_images.zip`, whose hash matches W102. The inspected `courtyard_basketball_01` images are spaced three source frames apart. This recovered archive does not qualify as the original native-rate input population. The official full 3DPW files reported 4,610,672,154 bytes (RGB) and 277,814,416 bytes (references) over HTTP HEAD. No new dataset payload was downloaded. [W102](Summary_1_140/102_WORKLOG_SAME_ENV_REAL_OBSERVATION_ESTIMATOR.md) · [3DPW distribution](https://virtualhumans.mpi-inf.mpg.de/3DPW/license.html)
- The Windows `C:/Users/dna10/animcv-w126/runs/S1_replay` directory supplied the exact W126 Action A, frozen M1/S0 cache, W126V protected Action and associated sidecar and manifest. The W143 camera estimate and evidence manifest matched their published hashes, and the W144 evidence manifest and W145 assessment on Windows matched their Worklogs. On LabServer69, all 240 decoded S1 frame hashes matched the original intake manifest, with 0 ms maximum container timestamp difference. The recovered cache frame/timestamp arrays and Action mapping agreed. Original files remained in place. [W144](144_WORKLOG_SCENE_ANCHORED_S1_ROOT_TORSO_SHOULDER_ATTRIBUTION.md) · [W145](145_WORKLOG_SOURCE_CONDITIONED_BODY_FRAME_SENSITIVITY_AND_S0_ATTRIBUTION.md)

## Selected release and execution environment

The official primary candidate WHAM remained eligible after SMPL recovery. The source is `2b54f7797391c94876848b905ed875b154c4a295`, with ViTPose submodule `d5216452796c90c6bc29f5c5ec0bdba94366768a`. The official research distribution supplied the checkpoint, detector, RGB initializer and auxiliary regressors. The table records local payload identities from the official URLs. An independent author-supplied checksum was not found. The WHAM source uses MIT terms. This experimental use relies on the official research release and the separately obtained noncommercial SMPLify model, with no commercial or redistribution determination. GVHMR was not run. [WHAM official distribution script](https://github.com/yohanshin/WHAM/blob/2b54f7797391c94876848b905ed875b154c4a295/fetch_demo_data.sh) · [WHAM paper](https://arxiv.org/abs/2312.07531) · [WHAM source license](https://github.com/yohanshin/WHAM/blob/2b54f7797391c94876848b905ed875b154c4a295/LICENSE)

| Official payload | SHA-256 |
| --- | --- |
| `wham_vit_bedlam_w_3dpw.pth.tar` | `91d250d2d298b00f200aa39df36253b55ca434188c2934d8e91e5e0777fb67fd` |
| `hmr2a.ckpt` | `2dcf79638109781d1ae5f5c44fee5f55bc83291c210653feead9b7f04fa6f20e` |
| `vitpose-h-multi-coco.pth` | `50e33f4077ef2a6bcfd7110c58742b24c5859b7798fb0eedd6d2215e0a8980bc` |
| `yolov8x.pt` | `c4d5a3f000d771762f03fc8b57ebd0aae324aeaefdd6e68492a9c4470f2d1e8b` |
| `body_models.tar.gz` (auxiliary regressors) | `533a8b6b05ba3bc3d35c1dcaec757a4164a669625116a16d30d7642f3b200c8c` |

The private W146A environment used Python 3.9.25, PyTorch 1.11.0+cu113, torchvision 0.12.0+cu113, NumPy 1.22.3, SciPy 1.10.1, OpenCV 4.9.0 and MMCV 1.3.9. Legacy `mmcv` and `chumpy` builds required the pinned setuptools and pip in the isolated build environment. ViTPose required `json-tricks` from its runtime list. The RGB initializer's transfer was resumed through the official distribution client. Neither DPVO nor training dependencies were installed for this camera-local condition. No global system dependencies or other jobs were modified.

The CPU load check initially hit CUDA deserialization from the release's saved storage tags. Mapping those storages to CPU allowed the upstream loader to consume the same checkpoint bytes. All 83 required WHAM model parameter keys matched. The only reported missing keys were `smpl.betas`, `smpl.global_orient`, `smpl.body_pose` and `smpl.J_regressor_eval`. The authorized local SMPL model and released auxiliary data supply those body fields. No unexpected keys were reported. Neutral FK produced finite output with 6,890 vertices and 31 upstream regressed joints. This check contains no video prediction.

## Stage 1 — Actual pretrained smoke inference

**RUN / PASS.** The recorded smoke run inspected technical outputs only. The input was source frames 0–119, losslessly decoded and re-encoded at 30 fps. Decoded BGR equality was checked on every frame before WHAM. The upstream local path used nominal image-derived intrinsics, its default flip evaluation and no Temporal SMPLify, with camera angular velocity assumed zero. No 3DPW reference, S1 detector cache, Action or camera estimate was passed into candidate inference. CPU execution took **353.44 s** and exercised preprocessing, HMR2 RGB extraction, sequence construction and camera-relative SMPL prediction. No GPU memory was allocated by this run. [Frozen declaration](../examples/experimental_body_frame/w146a_s1_declaration.json) · [Execution instrument](../scripts/w146a_wham_smoke.py)

All four expected checkpoint reads were observed. WHAM had 83/83 required parameter keys, ViTPose had 397/397 and HMR2 had 500/500. The 73 extra HMR2 checkpoint keys consisted of 62 `discriminator.*`, ten `smpl.*` and the `initialized` flag. These keys belong to components outside this encoder/initializer implementation. No required parameter was missing. The official YOLO checkpoint was loaded as a serialized model and exercised in the video detector path. Track 0 contained all 120 frames and 120 RGB feature rows. Track frame IDs matched the detector stage exactly, all reported SMPL poses and translation/shape values were finite and all 6,890 posed vertices per frame were finite. This establishes technical pretrained execution on a real S1 prefix.

## Stage 2 — Authentic S1 Human State

**RUN / PASS for execution and coverage.** On the RTX 3090, the unchanged condition consumed the entire native video. Track 0 contained 1,631 consecutive source frames and 1,631 RGB feature rows. The same four checkpoint reads and complete trainable parameter audits passed again. The reported interval is source 79–318, Action 1–240, at 30 fps. All 240 records have direct SMPL pelvis orientation, independently derived W98 thorax and the pelvis-relative thorax product. The private result also contains local body rotations, shape, pelvis-relative 17-joint geometry, nominal camera-relative translation, frame timestamps and validity flags. Camera-relative translation uses WHAM's nominal model and intrinsics. W143 still supplies the earlier uncalibrated camera observation with unresolved scene translation. [W98](Summary_1_140/98_WORKLOG_EXTERNAL_BODY_ORIENTATION_RIG_HANDOFF.md) · [W143](143_WORKLOG_DECOUPLED_ORIENTATION_TRANSLATION_OBSERVABILITY_PARTIALLY_SUPPORTED.md) · [Human State adapter](../scripts/w146a_wham_state.py)

| Orientation, 239 consecutive edges | Median increment | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Direct pelvis | 0.144° | 1.162° | 4.576° at Action 5→6 |
| W98 thorax | 0.176° | 2.004° | 8.222° at Action 4→5 |
| Pelvis-relative thorax | 0.100° | 1.500° | 3.829° at Action 4→5 |

The source contact sheet contains one foreground lifter in all eight sampled frames. It shows an early hinge, a rack position and a later overhead press. As a post-inference view-space check, the unshifted per-frame wrist elevation relative to the corresponding shoulder was normalized by projected trunk length. WHAM's nominal projection was compared with the frozen, valid M1 observations. Pearson `r` was **0.930** for 240 left-wrist pairs and **0.951** for 214 right-wrist pairs. This is evidence of visible motion timing in the shared view. It establishes no metric correctness for occluded limbs, depth or 3D facing. Small orientation increments alone also leave persistent incorrect branches untested. Track 0 contains no missing orientation in the reported interval, and the Stage 2 detector observations were read only after WHAM's predictions had been written.

The CPU fixture that changes thorax articulation with fixed pelvis passed. It produced **14.67°** of pelvis-relative thorax change while holding direct pelvis orientation. The two separate CPU extractions from the same S1 prediction agreed exactly at the pelvis and within `1.34e-7` in rotation matrix elements at the thorax. The known-pose fixture exercises adapter semantics. The S1 observations establish coverage and motion correspondence under the candidate's nominal camera. [S1 execution evidence](../examples/experimental_body_frame/w146a_s1_execution_result.json)

## Tiers and remaining evidence

| Tier / stage | Readiness and result |
| --- | --- |
| A / Stages 0–2 | **PASS.** Authorized body model, official released parameters, companion model loads, compatible isolated runtime, checked RGB feature path, smoke inference and complete authentic S1 Human State. |
| B / Stage 3 | **BLOCKED for the declared native-rate benchmark.** Historical predictions, population and sampled Windows RGB/reference material were recovered. The original 3DPW native surrounding frames were not staged. The two full official archives plus the retained run occupied an estimated 19.87 GB before extraction, near the 20 GB ceiling. No native input sequence, source-disjoint population or matched orientation errors were scored this session. |
| D / Stage 4 | **NOT RUN.** The plumbing shows real temporal batches and RGB features. There is no matched temporal/appearance intervention with independent orientation evidence. |
| C / Stage 5 | **NOT RUN.** Action A, its S1 cache and the protected accepted Action were recovered. The original W146 eligibility still requires independent evidence of useful orientation recovery and preservation of genuine motion. No Action B was built, and no actual-Blender A/B or editability claim follows. |

**H1 BLOCKED** for comparative anatomical capability, with standalone authentic S1 execution established. **H2 UNRESOLVED** for causal use of spatiotemporal signals. **H3 BLOCKED** for historical actual-rig utility. H1's missing prerequisite is authorized native-rate 3DPW input aligned to the exact scored frames and independent references. No further human action is required for the verified S1 installation or inference.

## Resources, reproduction and commits

The full S1 run took **335.60 s** and used 7.28 GiB peak PyTorch allocated VRAM (7.73 GiB reserved). Combined smoke and full primary execution consumed **689.04 s**. The final retained scratch used 14,984,007,680 bytes, and the largest sampled allocation during downloads was about 18.14 GB. The full Production suite and historical 53-test suite were not repeated. Focused checks covered original source identity, licensed model structure, released weight coverage, neutral FK, known-pose W98 mapping, true RGB/track correspondence, finite output and all 240 S1 frame identities.

Private raw evidence and logs remain on `LabServer69` under `/home/nd/animcv-w146a.AH3KSpVl`. The two execution records are `smoke-cpu/execution.json` and `authentic-s1/execution.json`. `human-state-review/track-0.npz` contains the extracted state and `human-state-review/summary.json` contains the motion audit. The report in Git records their SHA-256 identities and contains no model binary or raw Human State payload. To rerun the verified condition in fresh output folders on that server, use the retained environment and source.

```bash
w="$HOME/animcv-w146a.AH3KSpVl"
old="$HOME/animcv-w146.ufm2KlwK"
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 \
  "$w/wham-env/bin/python" "$w/instruments/scripts/w146a_wham_smoke.py" \
  --wham "$w/wham-source" --source "$old/source-video/S1.webm" \
  --output "$w/reproduce-smoke" --device cpu
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  "$w/wham-env/bin/python" "$w/instruments/scripts/w146a_wham_smoke.py" \
  --wham "$w/wham-source" --source "$old/source-video/S1.webm" \
  --output "$w/reproduce-s1" --device cuda --full-s1
CUDA_VISIBLE_DEVICES= PYTHONPATH="$old/animcv-source/src:$old/animcv-source/scripts" \
  "$w/wham-env/bin/python" "$w/instruments/scripts/w146a_wham_state_review.py" \
  --execution "$w/reproduce-s1" \
  --smpl "$w/inbox/basicModel_neutral_lbs_10_207_0_v1.0.0.pkl" \
  --m1-cache "$w/historical-S1/perception/m1s0/observations_predictions.npz" \
  --output "$w/reproduce-state"
```

The recovered asset identities are in `c2bb4137fbb86140836896bf5fc0165123a646c7`. The closing local commit records this Worklog, the prospective declaration, both scripts and the S1 execution result. The work uses the original revision and isolated experiment instruments. [Asset recovery](../examples/experimental_body_frame/w146a_asset_recovery.json) · [Execution evidence](../examples/experimental_body_frame/w146a_s1_execution_result.json)
