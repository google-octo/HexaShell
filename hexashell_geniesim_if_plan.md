# Plan: HexaShell with Gemini 4 (`google/gemini-4-carbon`) on GenieSim Instruction Following (`--robot=g2op --category=if`)

Based on the local HexaShell checkout (`/usr/local/google/home/sugnet/HexaShell`), [hexashell_paper.pdf](file:///usr/local/google/home/sugnet/HexaShell/hexashell_paper.pdf) (Sec. 2.4, p. 6; App. E.6, p. 35), [skills/README.md](file:///usr/local/google/home/sugnet/HexaShell/skills/README.md), the generalized skill exemplar [clean_the_desktop_generalized.md](file:///usr/local/google/home/sugnet/HexaShell/skills/geniesim/clean_the_desktop_generalized.md), the prior Manipulation (`g2op_manip`) plan & report (`hexashell_geniesim_plan.md`, `hexashell_agibot_summary.md`), the GenieSim 3.5 / 3.6 evaluation stack on `sugnet-dm05-genie-vm` (`us-central1-b`), and the official LeRobot v2.1 `task_suite/instruction_and_robust` (`10 folders × 500 eps = 5,000 eps`) training dataset on `sugnet-go1-genie-vm` (`europe-west1-b`).

> [!IMPORTANT]
> **Strict Train / Held-Out Test Isolation & Agent-Observable Generalizability Mandate:**
> 1. **Zero Test-Split Contamination:** Held-out `test` instances (`159` of `309` instances across the 10 `g2op_if_*` tasks, `seed=1`) are **100% off-limits** during infrastructure bring-up, baseline diagnosis, demonstration staging, skill authoring, and skill revision. All `skills/geniesim/<if_sub_task>.md` SHA-256 digests MUST be frozen in `skills/geniesim/manifest.json` and attested in `runs/geniesim_if_manifest_freeze.json` **before** any `SPLIT=test` episode is executed.
> 2. **100% Agent-Observable Skills:** Every Instruction Following skill may contain **only** information observable to the live policy (`robot.task.instruction`, RGB-D camera views, `robot.find()` / `robot.measure()` outputs, proprioceptive joint/TCP states, and empirical behaviors from `instruction_and_robust` training demos and `SPLIT=train` rollouts). Zero simulator-read `scene.usda` positions, zero internal USD prim identifiers, zero evaluator checker class names or `problems.json`/`instructions.json` thresholds, and zero hardcoded episode-specific world `(x, y, z)` or pixel `(u, v)` coordinates are permitted.
> 3. **Immutable Manipulation Visualizer:** A separate Instruction Following visualizer (`runs/if_episode_explorer.html` + `runs/if_episodes_catalog.json`) is built and served on `http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html`, leaving Manipulation's existing `runs/episode_explorer.html` (`SHA-256: 9cc1f08e0d6d68e4595c85fc79513d4416e2e9e454fac0104a2add237cd6f751`) and `runs/episodes_catalog.json` (`SHA-256: e32f65fe91fbee8af1993597b55686aaba77f9e91ca5678142d8812bfa0c7aa3`) byte-for-byte untouched.

## Overview & Short Answers

| Question | Answer |
|---|---|
| **What is the target benchmark & embodiment?** | **AgiBot GenieSim 3.5 / 3.6 Instruction Following (`--robot=g2op --category=if`, `g2op_if_*`)** on the dual-7-DoF-arm + 5-DoF-waist `G2_omnipicker` humanoid: **10 tasks**, **309 evaluation instances** (`19`, `20`, `25`, or `50` instances per task), and **5,000 official training demonstrations** (`10 folders × 500 eps`) in `GenieSim3.0-Dataset/task_suite/instruction_and_robust`. |
| **Which VLM & runtime configuration are used?** | **Gemini 4 Carbon (`google/gemini-4-carbon`)** via the Vertex AI OpenAI-compatible endpoint configured in `/mnt/disks/agibot/src/HexaShell/config/geniesim_vertex.yml` (`GOOGLE_APPLICATION_CREDENTIALS=/mnt/disks/agibot/src/HexaShell/octo-physical-ai-1c2d3bb209eb.json`), with `thought_signature` round-tripping, OAuth token auto-refresh, and tight multi-turn image payload caps (`HEXASHELL_IMAGES_BYTES_MAX=180000 HEXASHELL_IMAGES_MAX=6 HEXASHELL_IMAGES_LOW=4 HEXASHELL_JPEG_QUALITY=65`) preventing 90 s Vertex `ReadTimeout` stalls. |
| **How does this build on Manipulation (`g2op_manip`) while improving rigor?** | Manipulation (`g2op_manip`) validated the G2 7-DoF IK, capsule depth self-mask, SAM 3 RGB-D perception, and `corobot` WebSocket/MsgPack bridge—lifting training E2E success from **36.4% (`skills=false`) to 63.6% (`skills=true`, `+27.3 pp`)** (and matching paper-wide skill gains of **+14.6 to +26.3 pp** across RoboDojo, RoboCasa365, LIBERO-PRO, and RoboTwin 2.0). For Instruction Following, we retain the verified G2 control/perception stack while upgrading three areas: (1) **observable-only skill induction** modeled on `clean_the_desktop_generalized.md` (sanitizing demo keyframes to strip world XYZ coordinates and auditing skills via `scripts/audit_if_skills.py`), (2) **per-GPU sibling container isolation (`geniesim3_if_gpu2..7`)** eliminating shared `<eval_task>` (`table_task_0_g2_op`, `table_task_1_g2_op`) `saved_task` & `evaluate_ret_00.json` collisions without `chmod 777`, and (3) **cryptographic pre-test `manifest.json` freezing** (`runs/geniesim_if_manifest_freeze.json`) with fail-closed `GenieSimSession.skill()` verification. |
| **How are Training, Validation, and Held-Out Test splits structured?** | Every task's `0..N-1` instances are partitioned across both first-half (`0 .. N//2 - 1`) and second-half (`N//2 .. N - 1`) blocks—preserving left-arm, right-arm, and instruction-attribute balance—into **75 `train` (`seed=100`)**, **75 `val` (`seed=200`)**, and **159 held-out `test` (`seed=1`)** instances (`75 + 75 + 159 = 309`, 100% disjoint). Online evaluations run stratified **20-episode passes (`2` instances/task × `10` tasks)**: `train` (`skills=false` & `skills=true`) for skill development/validation, followed—strictly post-freeze—by paired held-out `test` (`skills=false` vs. locked `skills=true`). |

---

## 1. Complete 10-Task GenieSim Instruction Following (`g2op_if_*`) Inventory & Dataset Mapping

Unlike Manipulation (`g2op_manip`), where each task had its own scene layout and 10 or 20 instances, the 10 Instruction Following (`g2op_if_*`) tasks span **4 instance-count tiers (`19`, `20`, `25`, `50`, totaling `309` instances)**, share just **2 `<eval_task>` scene configurations** (`table_task_0_g2_op` across 7 tasks and `table_task_1_g2_op` across 3 tasks), default `record: false` in 9 of 10 benchmark YAMLs, and exhibit two upstream dataset directory naming quirks in `task_suite/instruction_and_robust`:
- `g2op_if_pick_billiards_color` maps to dataset folder **`pick_billards_color_500`** *(spelled without the second `i`, plus `_500` suffix)*.
- `g2op_if_pick_follow_logic_or` maps to dataset folder **`pick_follow_logic_(or)_500`** *(literal parentheses `(or)` requiring shell quoting or Python list-argv execution, plus `_500` suffix)*.

| # | Canonical CLI Task (`g2op_if_*`) | `<eval_task>` | `<sub_task>` | Dataset Folder (`instruction_and_robust`) | Demos | Eval Instances (`0..N-1`) | YAML Default `record` | Observable `step_limit` | Core Instruction Following Challenge |
|---|---|---|---|---|---:|---:|---|---:|---|
| 1 | `g2op_if_pick_billiards_color` | `table_task_1_g2_op` | `pick_billiards_color` | `pick_billards_color_500` | 500 | 25 (`0..24`) | `false` | 1200 | Parse instructed arm & billiard ball color; prevent spherical ball roll on contact. |
| 2 | `g2op_if_pick_block_color` | `table_task_1_g2_op` | `pick_block_color` | `pick_block_color_500` | 500 | 20 (`0..19`) | `false` | 1200 | Disambiguate target block color among multi-colored tabletop distractors with instructed arm. |
| 3 | `g2op_if_pick_block_number` | `table_task_0_g2_op` | `pick_block_number` | `pick_block_number_500` | 500 | 19 (`0..18`) | `false` | 1200 | Read printed digit/number on top faces via `head`/wrist crop before grasping with instructed arm. |
| 4 | `g2op_if_pick_block_shape` | `table_task_0_g2_op` | `pick_block_shape` | `pick_block_shape_500` | 500 | 20 (`0..19`) | `false` | 1200 | Distinguish 3D geometric block shapes (cube, cylinder, triangular/hexagonal prism, arch) visually. |
| 5 | `g2op_if_pick_block_size` | `table_task_1_g2_op` | `pick_block_size` | `pick_block_size_500` | 500 | 50 (`0..49`) | `false` | 1200 | Compare relative 3D `.size` / footprint across candidate blocks of identical color/shape (`largest` vs. `smallest`). |
| 6 | `g2op_if_pick_common_sense` | `table_task_0_g2_op` | `pick_common_sense` | `pick_common_sense_500` | 500 | 25 (`0..24`) | `false` | 1200 | Map functional/commonsense descriptions (e.g. hydration, fruit, hygiene, tool use) to visible objects. |
| 7 | `g2op_if_pick_follow_logic_or` | `table_task_0_g2_op` | `pick_follow_logic_or` | `pick_follow_logic_(or)_500` | 500 | 50 (`0..49`) | `false` | 1200 | Evaluate disjunctive `A or B` object/attribute predicates against visible tabletop inventory and pick a valid match. |
| 8 | `g2op_if_pick_object_type` | `table_task_0_g2_op` | `pick_object_type` | `pick_object_type_500` | 500 | 25 (`0..24`) | `false` | 1200 | Ground superordinate category prompts (beverage, toy, tableware, stationery) to the matching tabletop instance. |
| 9 | `g2op_if_pick_specific_object` | `table_task_0_g2_op` | `pick_specific_object` | `pick_specific_object_500` | 500 | 25 (`0..24`) | `true` | 1200 | Fine-grained brand/variant recognition among visually similar packaged household items. |
| 10 | `g2op_if_straighten_object` | `table_task_0_g2_op` | `straighten_object` | `straighten_object_500` | 500 | 50 (`0..49`) | `false` | 1200 | Detect tilted/toppled object, grasp along stable axis, reorient upright onto supporting surface, and release cleanly. |
| **Total** | **10 `g2op_if_*` tasks** | **2 `<eval_task>`s** | **10 `<sub_task>`s** | **10 `*_500` folders** | **5,000** | **309** | **1 `true` / 9 `false`** | **1200 (`40 s`)** | **Language-grounded visual disambiguation + dexterous G2 execution** |

### Protocol, Task Card, & Fail-Closed Loader Extensions (`hexashell/benches/geniesim/`)
1. **Task Registry (`protocol.py`)**:
   - Preserves all 10 existing `g2op_manip_*` tasks (`P.MANIP_TASKS`) unchanged and registers all 10 `g2op_if_*` tasks (`P.IF_TASKS`) in `P.TASKS` (`20` tasks total) with `"category": "if"`, `"eval_task"`, `"sub_task"`, exact `"dataset"` (`*_500`), `"num_instances"`, observable `"step_limit": 1200` (`40 s` @ 30 Hz, never read from `problems.json`), and explicit per-task `"splits"` (`IF_SPLIT_INSTANCES_{19,20,25,50}`).
   - Updates `P.resolve_task(name)` to resolve `"g2op_manip_<sub_task>"`, `"g2op_if_<sub_task>"`, and bare `"<sub_task>"` so `server.py:is_probe_payload()` routes all 10 IF tasks into real `GenieSimSession` episodes while still catching synthetic `pick_object_absolute_position` health probes.
   - Updates `P.allowed_instances(task, split)` to consult `meta.get("splits")` first (preventing `19`/`25`/`50`-instance IF tasks from falling into `SPLIT_INSTANCES_10`) and rejects `bool` values in `instance_split` / `assert_split_allowed`.
2. **Observable-Only Task Card & Fail-Closed Manifest Verification (`session.py`)**:
   - Guards `GenieSimSession.card()` so IF tasks (which omit `problems_step_out` and `instructions_step_out`) render an observable-only step budget line (`Step budget: up to 1200 steps at 30 Hz (40 s simulated time). The episode ends automatically when all task conditions are satisfied or the simulator step window expires.`) with zero references to `problems.json`, `instructions.json`, or `StepOut`, while keeping Manipulation's `# Task card` output byte-identical.
   - Hardens `session.skill(task)` so whenever `skills/geniesim/manifest.json` exists, `if expected != actual: raise RuntimeError(...)` fails closed both on hash mismatch **and** when `expected is None` (un-manifested skill file), formatting `expected[:12] if isinstance(expected, str) else "MISSING"` cleanly.

---

## 2. Disjoint Stratified Train / Validation / Held-Out Test Splits (`309` Total) & 20-Episode Stratified Evaluation Passes

### 2.1 Stratified Split Rationale & Tier Definitions
In GenieSim's `llm_task/<sub_task>/<instance_id>/` layouts, active arm assignments (`left` vs. `right`) and target object/instruction blocks are systematically grouped between the first half (`0 .. N//2 - 1`) and second half (`N//2 .. N - 1`) of `scene_instance_id`s (just as `place_block_into_box` assigned left-arm episodes to `0..9` and right-arm episodes to `10..19` in Manipulation). A contiguous split would starve `train` or `test` of one arm or instruction half. We therefore stratify **every** instance-count tier symmetrically across both halves:

| Instance Tier | Tasks in Tier | `train` (`seed=100`) | `val` (`seed=200`) | Held-Out `test` (`seed=1`) | Stratified Eval Pass IDs (`train` / `test`, 2/task) |
|---|---|---|---|---|---|
| **19 instances** (`0..18`) | `pick_block_number` (1) | `0, 1, 2, 10, 11` (**5**) | `3, 4, 12, 13, 14` (**5**) | `5, 6, 7, 8, 9, 15, 16, 17, 18` (**9**) | `train: (0, 10)` / `test: (5, 15)` |
| **20 instances** (`0..19`) | `pick_block_color`, `pick_block_shape` (2) | `0, 1, 2, 10, 11` (**5**) | `3, 4, 12, 13, 14` (**5**) | `5, 6, 7, 8, 9, 15, 16, 17, 18, 19` (**10**) | `train: (0, 10)` / `test: (5, 15)` |
| **25 instances** (`0..24`) | `pick_billiards_color`, `pick_common_sense`, `pick_object_type`, `pick_specific_object` (4) | `0, 1, 2, 12, 13, 14` (**6**) | `3, 4, 5, 15, 16, 17` (**6**) | `6..11, 18..24` (**13**) | `train: (0, 12)` / `test: (6, 18)` |
| **50 instances** (`0..49`) | `pick_block_size`, `pick_follow_logic_or`, `straighten_object` (3) | `0..5, 25..30` (**12**) | `6..11, 31..36` (**12**) | `12..24, 37..49` (**26**) | `train: (0, 25)` / `test: (12, 37)` |
| **All 10 IF Tasks (`309`)** | **10 `g2op_if_*` tasks** | **`5 + 2×5 + 4×6 + 3×12 =` 75** | **`5 + 2×5 + 4×6 + 3×12 =` 75** | **`9 + 2×10 + 4×13 + 3×26 =` 159** | **20 `train` eps / 20 `test` eps** |

### 2.2 Per-Task Split & Stratified Pass Table (`P.IF_STRATIFIED_EVAL_INSTANCES`)

| # | Task (`g2op_if_*`) | Total | `train` (`seed=100`) | `val` (`seed=200`) | Held-Out `test` (`seed=1`) | Train Pass (`2`/task) | Held-Out Test Pass (`2`/task) |
|---|---|---:|---|---|---|---|---|
| 1 | `g2op_if_pick_billiards_color` | 25 | `0,1,2,12,13,14` (6) | `3,4,5,15,16,17` (6) | `6..11, 18..24` (13) | `[0, 12]` | `[6, 18]` |
| 2 | `g2op_if_pick_block_color` | 20 | `0,1,2,10,11` (5) | `3,4,12,13,14` (5) | `5..9, 15..19` (10) | `[0, 10]` | `[5, 15]` |
| 3 | `g2op_if_pick_block_number` | 19 | `0,1,2,10,11` (5) | `3,4,12,13,14` (5) | `5..9, 15..18` (9) | `[0, 10]` | `[5, 15]` |
| 4 | `g2op_if_pick_block_shape` | 20 | `0,1,2,10,11` (5) | `3,4,12,13,14` (5) | `5..9, 15..19` (10) | `[0, 10]` | `[5, 15]` |
| 5 | `g2op_if_pick_block_size` | 50 | `0..5, 25..30` (12) | `6..11, 31..36` (12) | `12..24, 37..49` (26) | `[0, 25]` | `[12, 37]` |
| 6 | `g2op_if_pick_common_sense` | 25 | `0,1,2,12,13,14` (6) | `3,4,5,15,16,17` (6) | `6..11, 18..24` (13) | `[0, 12]` | `[6, 18]` |
| 7 | `g2op_if_pick_follow_logic_or` | 50 | `0..5, 25..30` (12) | `6..11, 31..36` (12) | `12..24, 37..49` (26) | `[0, 25]` | `[12, 37]` |
| 8 | `g2op_if_pick_object_type` | 25 | `0,1,2,12,13,14` (6) | `3,4,5,15,16,17` (6) | `6..11, 18..24` (13) | `[0, 12]` | `[6, 18]` |
| 9 | `g2op_if_pick_specific_object` | 25 | `0,1,2,12,13,14` (6) | `3,4,5,15,16,17` (6) | `6..11, 18..24` (13) | `[0, 12]` | `[6, 18]` |
| 10 | `g2op_if_straighten_object` | 50 | `0..5, 25..30` (12) | `6..11, 31..36` (12) | `12..24, 37..49` (26) | `[0, 25]` | `[12, 37]` |
| **Sum** | **10 tasks** | **309** | **75** | **75** | **159** | **20 episodes** | **20 episodes** |

### 2.3 Four Stratified Online Evaluation Passes & Split Isolation Flow
1. **`runs/geniesim_if_train_noskills/` (M1)**: 20 stratified `SPLIT=train` episodes (`seed=100`, `HEXASHELL_SKILLS=false`) — establishes zero-skill training baseline and reveals VLM perception/control failure modes.
2. **`runs/geniesim_if_train_skills/` (M2)**: 20 stratified `SPLIT=train` episodes (`seed=100`, `HEXASHELL_SKILLS=true`) — validates authored observable skills prior to freezing `skills/geniesim/manifest.json` (with non-test `SPLIT=val`, `seed=200` available if targeted disambiguation is needed before freeze).
3. **`runs/geniesim_if_test_noskills/` (M3, strictly post-freeze)**: 20 stratified Held-Out `SPLIT=test` episodes (`seed=1`, `HEXASHELL_SKILLS=false`, `--allow-test`).
4. **`runs/geniesim_if_test_skills/` (M3, strictly post-freeze)**: 20 paired Held-Out `SPLIT=test` episodes (`seed=1`, `HEXASHELL_SKILLS=true`, `--allow-test`) on the **exact same `(task, scene_instance_id, seed)` pairs** as `geniesim_if_test_noskills`, using the frozen read-only `manifest.json`.

```mermaid
flowchart TB
  subgraph TrainDev["Strictly Non-Test Training Domain (M1 & M2 — Zero Held-Out Test Access)"]
    demos["sugnet-go1-genie-vm: instruction_and_robust<br/>5,000 LeRobot v2.1 Training Demos<br/>→ Sanitized Observable Keyframes (zero XYZ)<br/>+ 40 H.264 3-Camera Mosaic MP4s"]
    train_ns["M1 Train Baseline: geniesim_if_train_noskills<br/>20 Stratified SPLIT=train Eps (seed=100, skills=false)"]
    demos --> author["M2 Observable Skill Authoring<br/>skills/geniesim/&lt;if_sub_task&gt;.md (10 files)"]
    train_ns --> author
    author --> gates["Automated Linter + Observability Audit<br/>lint_skills.py + audit_if_skills.py (0 errors)"]
    gates --> train_sk["M2 Train Validation: geniesim_if_train_skills<br/>20 Stratified SPLIT=train Eps (seed=100, skills=true)"]
    train_sk --> freeze["Cryptographic Pre-Test Freeze Gate<br/>skills/geniesim/manifest.json +<br/>runs/geniesim_if_manifest_freeze.json"]
  end
  subgraph HeldOutTest["Strictly Held-Out Test Domain (M3 — Read-Only Skills)"]
    test_ns["geniesim_if_test_noskills<br/>20 Paired SPLIT=test Eps (seed=1, skills=false)"]
    test_sk["geniesim_if_test_skills<br/>20 Paired SPLIT=test Eps (seed=1, locked skills=true)"]
  end
  freeze ==> test_ns
  freeze ==> test_sk
  test_ns --> m4["M4 Separate IF Visualizer (runs/if_episode_explorer.html)<br/>& Quantitative Report (hexashell_geniesim_if_report.md)"]
  test_sk --> m4
```

---

## 3. Three-Tier Execution Infrastructure, Per-GPU Container Isolation (`geniesim3_if_gpu2..7`), & Operational Constraints

### 3.1 Local Control, Authoring, & Live HTTP Gallery Tier (`ski-sugnet.c.googlers.com`)
- Workspace `/usr/local/google/home/sugnet/HexaShell`, Python venv `/usr/local/google/home/sugnet/HexaShell/.venvs/hexashell/bin/python`, local `ffmpeg` / `ffprobe` `9.0.2`.
- Live HTTP 200/206 Range gallery server (`serve_gallery.py`) serving `/usr/local/google/home/sugnet/HexaShell/runs/` at `http://ski-sugnet.c.googlers.com:18765/`.

### 3.2 Simulator Evaluation Tier (`sugnet-dm05-genie-vm`, `us-central1-b`)
- **GPU Allocation Safety**: 8 × NVIDIA RTX PRO 6000 Blackwell (98 GB). **GPU 0** runs `sam3_server.py` (`http://127.0.0.1:18300`) and **GPU 1** is reserved; **only GPUs 2–7** are used (`6` parallel workers on host ports `8972..8977`), and existing container `geniesim3`, `octo-physical-ai-1c2d3bb209eb.json`, and Manipulation `runs/` remain untouched.
- **Vertex AI Multi-Turn Payload Overrides**: Every `hexashell.benches.geniesim.server` launch sets:
  ```bash
  HEXASHELL_IMAGES_BYTES_MAX=180000 HEXASHELL_IMAGES_MAX=6 HEXASHELL_IMAGES_LOW=4 HEXASHELL_JPEG_QUALITY=65
  ```
  alongside `--poll-s 95.0` so multi-turn `google/gemini-4-carbon` tool histories stay compact and never trigger 90 s Vertex AI `ReadTimeout` errors or 120 s CoRobot socket timeouts.
- **Git LFS 3D Asset Materialization (`scripts/pull_if_assets.py`)**:
  - `table_task_0_g2_op.json` and `table_task_1_g2_op.json` specify leading-slash paths (`"/background/home/home_b_aligned/background.usda"`). `scripts/pull_if_assets.py` strips leading slashes before joining onto `/mnt/disks/agibot/assets/GenieSimAssets`, traverses `@...@` asset references across all `402` USDAs (`98` globs, `2,058` files) **without reading object poses**, pulls all `491` Git LFS pointer stubs via `git lfs pull`, and verifies `stub_count == 0`.
- **Dual Container Concurrency Hazards & Per-GPU Sibling Isolation (`scripts/setup_if_containers.sh`)**:
  - *Hazard A*: `EvaluationSummary` writes `/workspace/output/benchmark/<eval_task>/<sub_task>/evaluate_ret_00.json` and `{head,hand_left,hand_right}.webm` — concurrent runs of the same `<eval_task>/<sub_task>` in one container overwrite verdicts and videos.
  - *Hazard B*: All 10 `g2op_if_*` tasks share only **2** `<eval_task>` names (`table_task_0_g2_op` [7 tasks] and `table_task_1_g2_op` [3 tasks]), and `TaskGenerator.generate_tasks` runs `shutil.rmtree("saved_task/<eval_task>")` at episode startup — so running *any* two tasks sharing `table_task_0_g2_op` or `table_task_1_g2_op` inside a single container races on `saved_task/`!
  - *Zero-`chmod-777` Sibling Container Solution*: `scripts/setup_if_containers.sh` creates `/mnt/disks/agibot/if_workers/gpu{2..7}/{output,saved_task,omni_logs}` via `sudo install -d -o 1005 -g 1006 -m 0755` (**never running `chmod 777`**) and sequentially boots 6 sibling containers `geniesim3_if_gpu2` .. `geniesim3_if_gpu7` (`registry.agibot.com/genie-sim/geniesim3:latest`, `--gpus '"device=K"'`, `--network host`, `--shm-size=8g`, `-e HOST_UID=1005 -e HOST_GID=1006`, waiting for `GENIESIM_READY` on each container to avoid `/workspace` `.egg-info` races).
  - *Single-Episode Execution & Verdict/Video Harvesting (`scripts/run_geniesim_if_eval.py`)*:
    1. Each container runs **at most 1 episode at a time**, omitting `-e CUDA_VISIBLE_DEVICES=$K` (since `--gpus '"device=K"'` maps physical GPU `K` to CUDA ordinal `0` inside the container).
    2. Every `geniesim benchmark run` passes `-e GENIESIM_KEEP_EPISODE_VIDEOS=1` and `--benchmark.record=true --benchmark.record_world_camera=true` after cleaning `/workspace/output/benchmark/<eval_task>/<sub_task>` and `saved_task/<eval_task>`.
    3. Immediately upon completion, `details[-1]` of `evaluate_ret_00.json` is merged into `<ep_dir>/result.json` (`success = bool(e2e >= 0.99)`, `progress`, `verdict = {code, msg, e2e, progress, step_scores, steps_list, duration}`), and `head.webm -> <ep_dir>/head.webm`, `hand_left.webm -> <ep_dir>/left_wrist.webm`, `hand_right.webm -> <ep_dir>/right_wrist.webm` are copied directly into `<ep_dir>/` (preventing `render_episode_videos.py`'s `genie_out.glob` fallback from cross-contaminating the 2 instances per task), followed by `scripts/render_episode_videos.py` rendering `640×702` H.264 `yuv420p` `+faststart` `rollout_tiled.mp4`.

### 3.3 Training Dataset Tier (`sugnet-go1-genie-vm`, `europe-west1-b`) & SPOT-Immune Local Staging (`scripts/stage_if_demos.py`)
- `sugnet-go1-genie-vm` (`europe-west1-b`, SPOT VM with persistent 1000 GB disk `sugnet-go1-genie-disk` mounted at `/mnt/disks/agibot`) holds `/mnt/disks/agibot/datasets/instruction_and_robust` (`10 folders × 500 eps`, LeRobot v2.1 `109-D` `observation.state` + 3 HEVC camera streams).
- In M1, `sugnet-go1-genie-vm` is started to stage two sanitized local artifacts under `/usr/local/google/home/sugnet/HexaShell/runs/`, then cleanly stopped (`TERMINATED`) so M2–M5 and `:18765` have zero SPOT preemption dependency:
  1. **`runs/geniesim_if_demo_keyframes/` (`index.json` + 10 `<dataset>_keyframes.json`)**: Extracts `meta/info.json["high_level_instruction"]`, `active_arm_counts`, wrist `(pitch, yaw, roll)` `angles_deg`, `waist_angles_deg`, normalized gripper `min_opening_stats`, scalar vertical lift deltas (`lift_dz_m` / `dz_from_lowest_m`), frame/duration ranges, and `runs/`-relative mosaic video paths—enforcing a recursive pre-write check that **bans `wrist_xyz`, `tcp_xyz`, `grasp_tcp`, `z_range`, and all world `(x, y, z)` coordinates**.
  2. **`runs/geniesim_if_demo_videos/<dataset>/episode_XXXXXX_mosaic.mp4`**: Transcodes `>= 4` stratified demos per task (`40` MP4s `>= 30` total, balancing left-arm, right-arm, and instruction variants) from raw HEVC (`H.265`) into browser-playable 3-camera vertical mosaics (`top_head` `640×400` on top + `hand_left | hand_right` `320×264` below = **`640×664`**, `h264`, `yuv420p`, `30/1` fps, `-movflags +faststart`).

---

## 4. Generalizable, Agent-Observable Skill Development & Pre-Test `manifest.json` Freeze Gate

Following [hexashell_paper.pdf](file:///usr/local/google/home/sugnet/HexaShell/hexashell_paper.pdf) (Sec. 2.4, p. 6), [skills/README.md](file:///usr/local/google/home/sugnet/HexaShell/skills/README.md), and [skills/geniesim/clean_the_desktop_generalized.md](file:///usr/local/google/home/sugnet/HexaShell/skills/geniesim/clean_the_desktop_generalized.md), M2 synthesizes 10 task skills (`skills/geniesim/<if_sub_task>.md`) exclusively from `instruction_and_robust` training demos (`(N demos)`) and `SPLIT=train` HexaShell rollouts (`(N eps)`).

### 4.1 Strict Allowed vs. Forbidden Skill Content Boundary

| Permitted (100% Agent-Observable & Generalizable) | Strictly Forbidden (Zero Tolerance — Enforced by `lint_skills.py` & `audit_if_skills.py`) |
|---|---|
| • Dynamic parsing of active arm (`"left"` / `"right"`) and target color, number, shape, size, category, commonsense role, or `A or B` clause from `robot.task.instruction`.<br>• Live visual/3D localization via `robot.find(prompt, cam=...)` + `robot.measure()` + `robot.look()` crops, expressing grasp/lift/place targets as **relative offsets** from live `.center`, `.top`, `.on_z`, `.size`, and `.grip_yaw`.<br>• Observable kinematic priors from training demos (`(N demos)`): top-down vs. angled wrist `(pitch, yaw, roll)`, gripper close thresholds, relative lift height `dz` (`+0.15..+0.22 m` above `.top` / `.on_z`), waist angles, and horizon step counts.<br>• Failure recovery rules from `SPLIT=train` rollouts (`(N eps)`): SAM 3 prompt phrasing, 2-camera wrist depth cross-checking, avoiding premature `finish()`, and clearing arm occlusion. | • Any access to, citation of, or learning from held-out `SPLIT=test` episodes (`seed=1`).<br>• Any position or transform read from simulator `scene.usda` files.<br>• Internal USD/simulator asset or prim names (`geniesim_2025_*`, `benchmark_*`, `/World/...`, `Aligned.usda`, `ml_body_*`, `sft_*`, `iros_*`).<br>• Evaluator checker class names (`Follow`, `PickUpOnGripper`, `Upright`, `Inside`, `InBBox`, `LiftUp`, `PushPull`, `RelativePositionChecker`, `StepOut`, `ActionSetWaitAny`) or raw `problems.json` / `instructions.json` thresholds (note: `result.json["verdict"]` stage names are stripped before any M2 skill prompt).<br>• Hardcoded episode-specific world `(x, y, z)` object/goal coordinates or fixed pixel `(u, v)` coordinates that overfit training layouts. |

### 4.2 Planned Observable Skill Focus Across All 10 `g2op_if_*` Tasks

| # | Skill File (`skills/geniesim/`) | Analogous HexaShell Exemplars | Core Generalizable Observable Strategy to Induce from Train Demos & Train Rollouts |
|---|---|---|---|
| 1 | `pick_billiards_color.md` | `clean_the_desktop_generalized.md`, `pack_objects_into_box.md` | Parse active arm + target color from `robot.task.instruction`; segment matching billiard ball via `robot.find("<color> ball")`, refine center with wrist `look()` + `to_world()`, descend vertically (`pitch=90`) centered over `.center` to avoid rolling sphere, close gripper firmly, and hold steady after `by=(0,0,+0.18)` lift. |
| 2 | `pick_block_color.md` | `clean_the_desktop_generalized.md`, `classify_objects.md` | Parse active arm + color from instruction; verify candidate RGB hue in `head`/wrist crop when SAM 3 returns multiple blocks, align yaw to `.grip_yaw`, grasp below `.top`, and lift cleanly without calling `finish()` prematurely. |
| 3 | `pick_block_number.md` | `BreadSelection.md`, `PackIdenticalLunches.md` | Parse active arm + target digit; detect all tabletop blocks via `robot.find("block")` and inspect zoomed `head`/wrist crops (`robot.look(..., crop=...)`) to read top-face digits before executing top-down grasp + lift on the verified block. |
| 4 | `pick_block_shape.md` | `place_block_into_box.md`, `insert_tubes.md` | Parse active arm + geometric shape; combine `robot.find` candidates with zoomed visual crop inspection and `.size` aspect ratios to separate cylinders, cubes, arches, and prisms before grasping along narrow axis. |
| 5 | `pick_block_size.md` | `BreadSelection.md`, `clean_the_desktop_generalized.md` | Parse active arm + size modifier (`largest`/`big` vs. `smallest`/`small`) + optional color/shape filter; measure **all** matching blocks via `robot.measure()` and rank observable `.size` volume/width dynamically rather than guessing from perspective. |
| 6 | `pick_common_sense.md` | `PackIdenticalLunches.md`, `organize_table.md` | Inspect initial `head` image to inventory visible tabletop objects first, map the commonsense query in `robot.task.instruction` to the concrete visible object noun, localize with `robot.find(<concrete_noun>)`, and grasp + lift with instructed arm. |
| 7 | `pick_follow_logic_or.md` | `classify_objects.md`, `clean_the_desktop_generalized.md` | Parse both disjuncts (`A` or `B`) and active arm from `robot.task.instruction`; check visible tabletop inventory against `A` first and `B` second, pick whichever valid target is present and reachable with clean clearance, and hold lifted. |
| 8 | `pick_object_type.md` | `organize_table.md`, `put_bottles_dustbin.md` | Inspect `head` view to translate category-level instruction (`drink`, `toy`, `fruit`, `container`) into a specific visible object query for `robot.find()`, adapt grasp height/yaw to tall bottle vs. flat item `.size`, and lift cleanly. |
| 9 | `pick_specific_object.md` | `take_wrong_item_shelf.md`, `BreadSelection.md` | Use high-resolution `head` / wrist crop inspection to verify label, brand graphics, and packaging geometry among visually similar containers before committing to grasp + lift with instructed arm. |
| 10 | `straighten_object.md` | `stock_and_straighten_shelf.md`, `clean_the_desktop_generalized.md` | Identify tilted/lying target object from `robot.task.instruction` + `head` view, measure `.center`, `.top`, `.on_z`, and major-axis orientation, grasp securely, lift clear of table (`on_z + ...`), rotate wrist to upright orientation, set gently onto table (`z = on_z + half_height`), open gripper, and retract arm clear. |

### 4.3 Structural Linter, Observability Auditor, & Cryptographic Pre-Test Freeze Gate
Before M2 exits and before **any** M3 `SPLIT=test` command runs:
1. **Structural Linter (`scripts/lint_skills.py skills/geniesim --write-manifest` & `--check-manifest`)**: Must exit `0` across all 21 `.md` files in `skills/geniesim/` (`11` existing Manipulation files + `10` new IF files): `<= 45` lines, `<= 100` chars/line, `# <sub_task>` H1, exact 5 `##` sections (`## Judging`, `## Flow`, `## Verified parameters`, `## Common failures and fixes`, `## Typical step costs`), non-empty bodies and valid `(N eps)` / `(N demos)` provenance citations in the last 4 sections, zero ```` ``` ```` fenced code blocks, zero forbidden USD/threshold tokens, and exact SHA-256 digests in `skills/geniesim/manifest.json`.
2. **Independent Observability & Anti-Overfitting Audit (`scripts/audit_if_skills.py`)**: Must exit `0`, programmatically verifying zero hardcoded world `(x, y, z)` coordinates, zero fixed pixel `(u, v)` coordinates, zero checker class names or raw thresholds, zero internal USD prim names, and strictly bounded train-only `(N eps <= train_eps)` / `(N demos <= 500)` provenance citations.
3. **Training-Split With-Skills Validation (`runs/geniesim_if_train_skills/`)**: Execute the 20-episode stratified `SPLIT=train` (`seed=100`, `HEXASHELL_SKILLS=true`) pass on `sugnet-dm05-genie-vm` to confirm positive skill lift and zero runtime/syntax regressions.
4. **Pre-Test Cryptographic Freeze (`runs/geniesim_if_manifest_freeze.json`)**: Sync frozen `skills/geniesim/` to `sugnet-dm05-genie-vm` and write `runs/geniesim_if_manifest_freeze.json` recording `frozen_at_utc`, `manifest_sha256`, all 10 `if_skill_sha256` digests, and `local_test_runs_before_freeze: []` / `vm_test_runs_before_freeze: []`. No edits to `skills/geniesim/*.md` or `manifest.json` are permitted afterward; M3 verifies post-test SHA-256 identity of `manifest.json` and the injected `## Notes for this task` block inside every `<ep_dir>/prompt.md`.

---

## 5. Separate Instruction Following Visualizer (`runs/if_episode_explorer.html`) & Manipulation Immutability

Implemented in M4 via dedicated builder `/usr/local/google/home/sugnet/HexaShell/scripts/build_if_episode_explorer.py`, writing `/usr/local/google/home/sugnet/HexaShell/runs/if_episode_explorer.html` and `/usr/local/google/home/sugnet/HexaShell/runs/if_episodes_catalog.json` (served live at `http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html` with HTTP `200 OK` and `206 Partial Content` byte-range video streaming):
1. **Training Demonstrations & Train Rollouts View (`SPLIT: TRAIN`)**: Displays the 40 H.264 3-camera mosaic training demo videos (`geniesim_if_demo_videos/<dataset>/episode_XXXXXX_mosaic.mp4`), observable demo kinematic summaries (`geniesim_if_demo_keyframes/`), and the 20-episode `SPLIT=train` HexaShell rollouts both without skills (`geniesim_if_train_noskills`) and with skills (`geniesim_if_train_skills`).
2. **Held-Out Test Paired Comparison View (`SPLIT: TEST`)**: Side-by-side synchronized comparison of all 20 paired held-out test episodes (`geniesim_if_test_noskills` vs. `geniesim_if_test_skills`, `seed=1`, `rollout_tiled.mp4` `640×702` H.264), surfacing E2E pass/fail badges, subtask stage progress, step/turn counts, and natural-language instructions across all 10 `g2op_if_*` tasks.
3. **Full Skill Text & Manifest Inspector**: Displays the complete verbatim Markdown text, line count, and locked `manifest.json` SHA-256 digest of all 10 `skills/geniesim/<if_sub_task>.md` skills alongside the `runs/geniesim_if_manifest_freeze.json` pre-test freeze timestamp.
4. **Cell-by-Cell REPL & Perception Debugger**: Inspects per-turn Python tool calls (`cells.jsonl`), stdout/tracebacks, SAM 3 overlays (`pictures/*.jpg`), and post-cell camera frames (`frames/*.jpg`).
5. **Manipulation Visualizer Immutability**: `scripts/build_episode_explorer.py`, `runs/episode_explorer.html` (`9cc1f08e0d6d68e4595c85fc79513d4416e2e9e454fac0104a2add237cd6f751`), and `runs/episodes_catalog.json` (`e32f65fe91fbee8af1993597b55686aaba77f9e91ca5678142d8812bfa0c7aa3`) are never modified or regenerated.

---

## 6. Quantitative Benchmark Comparison Report Design (`hexashell_geniesim_if_report.md`) & Phased Execution Plan

### 6.1 Benchmark Report Specification (`/usr/local/google/home/sugnet/HexaShell/hexashell_geniesim_if_report.md`)
Modeled on `hexashell_agibot_summary.md` and programmatically cross-checked against `runs/geniesim_if_*/**/result.json` via `scripts/verify_if_report_metrics.py`:
1. **Executive Summary, Split Protocol, & Pre-Test Freeze Attestation**: Documents the `75 / 75 / 159` (`309`) stratified split, `geniesim3_if_gpu2..7` container isolation, observable skill methodology, and cryptographic freeze digest (`runs/geniesim_if_manifest_freeze.json`).
2. **Aggregate Performance Comparison Tables (`skills=false` vs. Locked `skills=true`)**:
   - Primary **Held-Out Test Split (`SPLIT=test`, `20` paired episodes, `seed=1`)** scoreboard + secondary **Training Split (`SPLIT=train`, `20` paired episodes, `seed=100`)** scoreboard reporting E2E solve rate (`k / 20`, `%`, `Δ pp`), Mean Subtask Stage Progress (`%`, `Δ pp`), mean simulator steps, mean LLM turns, and termination reason breakdown.
3. **Per-Task 10-Task Breakdown Table (`g2op_if_*`)**: Paired `skills=false` vs. `skills=true` E2E solve counts/rates, stage progress, mean steps/turns, and behavioral root-cause analysis for every task on Held-Out Test (and Train).
4. **Synthesized Observable Skills Inventory**: Table of all 10 `skills/geniesim/<if_sub_task>.md` files, line counts (`<= 45`), `manifest.json` SHA-256 digests, provenance counts, and key generalizable behaviors learned.

### 6.2 Phased End-to-End Execution Plan (`M1` – `M5`)

| Milestone | Scope & Concrete Deliverables | Verifiable Exit Criteria |
|---|---|---|
| **M1: Plan, Protocol/Infra Setup, Demo Staging, & Train Baseline (`skills=false`)** | Author `hexashell_geniesim_if_plan.md`; extend `protocol.py` & `session.py` + `tests/test_geniesim_if.py` and sync to `sugnet-dm05-genie-vm`; pull `491` LFS 3D assets (`scripts/pull_if_assets.py`) & boot `geniesim3_if_gpu2..7` (`scripts/setup_if_containers.sh`, zero `chmod 777`); stage observable demo keyframes (`runs/geniesim_if_demo_keyframes/`, zero XYZ) + `40` H.264 mosaic MP4s (`runs/geniesim_if_demo_videos/`) from `sugnet-go1-genie-vm` (`scripts/stage_if_demos.py`) and stop `go1`; run 20-ep `SPLIT=train` `skills=false` baseline (`scripts/run_geniesim_if_eval.py`) + `rollout_tiled.mp4` into `runs/geniesim_if_train_noskills/`. | `pytest tests/test_geniesim.py tests/test_geniesim_if.py` 100% green; `stub_count=0` on `dm05`; `geniesim3_if_gpu2..7` healthy (`0755 1005:1006`); `11` sanitized demo JSONs + `40` `h264`/`yuv420p` mosaic MP4s; `20` `SPLIT=train` `skills=false` episodes with synced `verdict` & `640×702` `rollout_tiled.mp4`; zero `SPLIT=test` runs; `episode_explorer.html` untouched. |
| **M2: Observable Skill Authoring, Audit, Train Validation, & `manifest.json` Freeze** | Author all 10 `skills/geniesim/<if_sub_task>.md` skills exclusively from `instruction_and_robust` demos + `SPLIT=train` runs; implement `scripts/audit_if_skills.py` & `tests/test_if_skills_audit.py`; validate `skills=true` on 20-ep `SPLIT=train` (`runs/geniesim_if_train_skills/`); lock `skills/geniesim/manifest.json`, sync to `dm05`, and write `runs/geniesim_if_manifest_freeze.json`. | `lint_skills.py skills/geniesim --check-manifest` (`21` files, `0` errors) + `audit_if_skills.py` (`0` errors); `20` complete `SPLIT=train` `skills=true` episodes + videos; `geniesim_if_manifest_freeze.json` written with zero `SPLIT=test` episodes in existence. |
| **M3: Strictly Held-Out Test Split Paired Evaluation (`skills=false` vs. Locked `skills=true`)** | With `skills/geniesim/` & `manifest.json` strictly frozen, execute paired 20-ep `SPLIT=test` (`seed=1`, `--allow-test`) runs on `dm05` for `skills=false` (`runs/geniesim_if_test_noskills/`) and `skills=true` (`runs/geniesim_if_test_skills/`), sync `evaluate_ret_00.json` verdicts, and render all `40` `640×702` H.264 `rollout_tiled.mp4` videos. | `20` + `20` paired held-out test episodes with synced verdicts & H.264 videos; `manifest.json` SHA-256 and `<ep_dir>/prompt.md` skill blocks verified 100% identical to `geniesim_if_manifest_freeze.json`. |
| **M4: Separate Instruction Following Visualizer & Quantitative Report** | Implement `scripts/build_if_episode_explorer.py` -> `runs/if_episode_explorer.html` + `runs/if_episodes_catalog.json` on `:18765`; author `hexashell_geniesim_if_report.md` + `scripts/verify_if_report_metrics.py`. | HTTP `200`/`206` verified on `http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html` & all embedded MP4s; `verify_if_report_metrics.py` exits `0`; `runs/episode_explorer.html` SHA-256 unchanged (`9cc1f08e...`). |
| **M5: Full E2E Acceptance Suite (Tiers 1–4) & Tier 5 Adversarial Hardening** | Run full opaque-box E2E suite (`tests/e2e_if/` with `GENIESIM_IF_E2E_REQUIRE_LIVE=1`) and execute Tier 5 white-box adversarial test-coverage hardening. | 100% pass across all E2E & unit tests, linter, observability auditor, and live HTTP checks. |
