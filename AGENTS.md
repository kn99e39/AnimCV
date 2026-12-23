# Working on this repo

## Product north star — mandatory for all agents

Read [PRODUCT_VISION.md](PRODUCT_VISION.md) §4.2 and [docs/AGENTIC_ANIMATION_AUTHORING_PLAN.md](docs/AGENTIC_ANIMATION_AUTHORING_PLAN.md) **before** proposing architecture changes or the next Worklog batch.

**AnimCV is an animation creation framework, not a pose-estimation research project.** Video motion reconstruction is an input capability; the enduring product goal includes **reconstructing expressive animation style, transferring/changing style, and directly authoring editable rig animation from user intent**. Do not let a reconstruction-only research loop displace those goals.

In planning and reviewing:
- Evaluate practical **rig animation quality, editability, user control, and end-to-end usability**, not just MPJPE or isolated pose/temporal metrics.
- Clearly distinguish **implemented capability**, **experimental integration**, and **future product goal**; never claim style authoring is already implemented.
- **Heuristics are permitted** when a bounded A/B shows real benefit and acceptable trade-offs; they are not prohibited by research-purity principles.
- Preserve historical checkpoints/Worklogs and GT-free runtime contracts; compare real rig outputs when animation quality is at issue.
- When a narrow technical diagnostic stops informing useful product progress, reconsider priority rather than endlessly patching the same mechanism.
- Do not automatically initiate a large generative/style subsystem: each step still needs explicit scope, control and acceptance.
- 2026-12-23 confirmed priority: design for iterative Agentic Animation Authoring; establish a bounded rig-independent motion / rig-aware realization foundation first, then multimodal Motion Grounding, conditional Motion Editing, and interactive authoring integration. Do not equate rotation transfer with preserved body-relative/end-effector relations; actual rig/mesh and user intent matter.
- Treat shared video/text/motion semantic intelligence with a specialized motion decoder/solver as the target hypothesis, not a demonstrated VLM ability or an authorization to train. Preserve modality-specific detail and manual bone/keyframe edit context.
- Use evidence-driven staged compute investment; do not impose arbitrary fixed GPU-time caps by default. Preserve explicit server/device constraints and meaningful stop conditions; longer training requires evidence of value, not an artificial time limit.

## Multiple machines, same branch

This project is actively worked on from more than one machine (at least
one macOS session and one Windows session), historically often both against the
`On_Work` branch. Nothing enforces that only one of them is active at a
time.

**Before starting any work session on a branch, run `git fetch` and
compare against the remote** (e.g. `git log HEAD..origin/<branch>`) —
don't assume your local branch is current. If the remote has moved,
pull/merge before making new changes, not after. Skipping this doesn't
usually cause conflicts within a single edit, but it lets the two
sessions' histories diverge silently, which then surfaces as a merge
(possibly with real conflicts, e.g. this has already happened once on
`src/pose/mmpose_adapter.py`, which both a macOS and a Windows session
modified independently for unrelated reasons) the next time either side
pushes.

Corollary: don't assume a stale mental model of "what's on this branch"
from earlier in a conversation is still accurate if meaningful time has
passed — re-check `git log`/`git status` against the remote rather than
trusting a summary from a previous turn.

## Architecture precedence

`Architecture_v3_FramePose.md` is normative for AnimCV's perception stage:
perception ownership, 2D pose observation (the Geometry Observation Layer
is the abstraction; MMPose + RTMDet is its current Real AnimCV backend, and
a 2D one), frame-pose learning, the role of temporal lifting, and
visual/VLM evidence fusion. Where it and
`Architecture_v2.md` disagree on those subjects, v3 wins and v2 is
historical.

`Architecture_v2.md` remains authoritative, unchanged, for everything v3
does not replace: video intake, rig parsing and RigProfile, bone mapping,
Motion Graph, keyframe collapse, the Blender isolation boundary, and
retargeting/downstream animation contracts.

Results are labelled by evaluation regime, and never compared without the
label: `oracle_geometry` (annotated/projected GT or synthetic projection —
no detector error), `benchmark_detector_observation` (a benchmark's own
shipped detector keypoints, e.g. 3DPW — detector error already present),
`real_animcv_observation` (AnimCV's own MMPose + RTMDet sensor). A
benchmark detector is not an oracle. Everything measured so far is
`benchmark_detector_observation`.

A Real AnimCV (MMPose) observation cache identity must bind the SHA-256 of
the exact image bytes; building one without it is refused. Visual feature
caches are keyed to a `visual_input_fingerprint` binding image bytes, bank
geometry, the crop contract and backbone preprocessing.
Historical v1 caches recorded none of that and are readable only with an
explicit legacy flag, labelled `historical_v1`.

Canonical pose mathematics (bone/torso/hinge geometry, similarity
alignment, root-yaw and bend-direction metrics) is owned by
`src/common/canonical_pose.py`. Both the Frame Pose Core and the Legacy
Temporal Pose Baseline consume it; neither owns it. Its formulas are
pinned bitwise by `tests/test_canonical_pose_parity.py` because A9-A16 and
F0-F2 are defined by exactly those expressions — do not "clean up" one.

## Branch layout (2026-12-23 status; 2026-11-08 history retained)

- `main`: intentionally lean; not the active research branch.
- `On_Work`: earlier full development branch and preserved history, **not** the current active branch despite prior text.
- `arch/single_frame_first`: prior human-confirmed research and development branch as of 2026-11-08; preserve its history.
- `Dual_Stage_Generator`: existing active development context for W139–W159 and the 2026-12-23 agentic transition plan. Documentation reflects that branch, not authorization to create/switch branches.
- Do **not** create, switch, delete, merge, rebase, reset or force-push branches without explicit human approval. This branch confirmation is not permission for future branch operations. Always inspect the remote HEAD and concurrent worker changes before a write.

## Architecture decision and milestone documentation

- When the human confirms a **major architecture decision**, update the appropriate normative/central document **before** treating it as an implementation baseline. Product purpose/system direction belongs in `PRODUCT_VISION.md`; FramePose perception contracts belong in `Architecture_v3_FramePose.md`; surviving legacy downstream contracts remain in `Architecture_v2.md`. Coordinate semantics belong in `COORDINATE_CONVENTIONS.md`.
- When a **meaningful milestone** is reached, refresh `docs/AGENTIC_ANIMATION_AUTHORING_PLAN.md` and the documentation index as applicable. The earlier `00_마스터_플랜.md` and `01_프레임워크_현황.md` are historical snapshots in `docs/Summary_1_140/`. Keep a dated evidence/status distinction: implemented module vs scratch experiment vs Production integration vs product goal.
- Never rewrite an old Worklog, CASE, frozen evaluation, model/checkpoint or existing experiment to make the roadmap appear current. Amend living documents with dated supersession/precedence notes and cite the Worklog evidence.
- If the proposed documentation would contradict an unresolved human decision or observed code behavior, flag the conflict for the human; do not silently select a new policy. Documentation synchronization is not authorization to implement downstream systems.
- The current approved *directional* flow is in `PRODUCT_VISION.md` §4.2 and the Agentic Animation Authoring plan; §4.1 records the historical W123-era direction. W123's learned uncertainty hypothesis is bounded scratch evidence, not permission to implement the future Conditional Motion Generator or modify Production schema. No Batch is issued by the new plan; automation remains paused.

## Worklog conventions

`docs/` is the base location for human-readable worklogs — Korean or English
narrative explaining a JSON result's purpose, verdict and limits.
Machine-reproducible verdicts and pipeline input/output stay in JSON; a
worklog is not a place to paste one wholesale (an agent once filed
`docs/44` as raw JSON — recognize that as a mistake, not a pattern to repeat).

History is one numbered worklog per session, never a single mutable
handoff doc that gets overwritten (the old `docs/11_SESSION_HANDOFF_*.md`
pattern was retired 2026-08-24 for exactly that reason):

- Find the highest-numbered file already in `docs/` and use the next
  integer, even if that file doesn't otherwise look like a normal worklog
  (wrong extension, missing `_WORKLOG_` infix, JSON instead of Markdown) —
  fix that file's own format if asked to, but don't reuse its number.
- Name the file for what the session actually did, not its date —
  `docs/12_WORKLOG_YAW_TAIL_ATTRIBUTION_AND_A11.md`, not
  `docs/12_WORKLOG_2026-08-25.md`. Every worklog filename carries
  `_WORKLOG_` as an infix. The date belongs inside the document, on its
  title line (`# Worklog — <Descriptive Name> (<date>)`), not primarily in
  the filename.
- Never edit or delete a previous worklog to "update" it. A worklog is
  append-only; a correction to an earlier one's claims is a new worklog
  that says so explicitly (e.g. docs/38 correcting docs/37's wording,
  docs/40 correcting docs/39's), not a silent rewrite.
- Scope a worklog to session narrative: what was done, why, which commits,
  what's still open. Durable facts that keep being updated over many
  sessions — experiment tables, data-contract fingerprints, gate
  definitions, environment/server setup — belong in their own living
  document instead of being duplicated into every worklog that touches
  them (`docs/10_TEMPORAL_LIFTER_IMPROVEMENT_ABLATION.md` for the lifter
  ablation table, `docs/06_SERVER_AI_AGENT_TRAINING_RUNBOOK.md` for server
  setup) — reference it, don't repeat it.
- A worklog is bound by the same discipline as everything else here: label
  every result by evaluation regime and never compare across regimes
  without the label, and never state a gate/case verdict stronger than what
  was actually measured that session.

## OS-specific scripts

Windows-only and macOS-only scripts live under `windows/` and `mac/`
respectively (not mixed at the repo root), so it's never ambiguous which
one to run on which machine. Each script hops back to the project root
itself on startup (`cd /d "%~dp0.."` / `cd "$(dirname "${BASH_SOURCE[0]}")/.."`),
so it works the same whether invoked from the repo root or by
double-clicking inside the subfolder.
