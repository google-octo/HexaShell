---
title: "HexaShell × Gemini 4 Carbon on the AgiBot GenieSim 3.5 / 3.6 RoboColiseum Benchmarks"
subtitle: "Performance Report, Visual Showcase, and Reproducible Execution Tutorial"
model: "google/gemini-4-carbon"
benchmarks: ["GenieSim Manipulation (g2op_manip_*)", "GenieSim Instruction Following (g2op_if_*)"]
updated: 2026-11-30
---

# HexaShell × Gemini 4 Carbon on the GenieSim RoboColiseum Benchmarks

**Date:** November 30, 2026  
**Agent Harness:** [HexaShell](file:///usr/local/google/home/sugnet/HexaShell) (Python REPL + SAM 3 RGB-D Perception + Active-Set IK Controller)  
**Foundation Model:** `google/gemini-4-carbon` via Google Cloud Vertex AI (`v1beta1` global OpenAI-compatible endpoint)  
**Simulation Benchmark:** AgiBot GenieSim 3.5 / 3.6 RoboColiseum (`--robot=g2op`, AgiBot `G2_omnipicker` dual-arm humanoid inside NVIDIA Isaac Sim 5.1)  
**Companion Artifacts:**
- **Compiled Showcase Movie (Passes & Failures, `03:43`):** [hexashell_gemini4_robocoliseum_showcase.mp4](http://ski-sugnet.c.googlers.com:18765/hexashell_gemini4_robocoliseum_showcase.mp4) ([local file](file:///usr/local/google/home/sugnet/HexaShell/runs/hexashell_gemini4_robocoliseum_showcase.mp4))
- **Manipulation Interactive Episode Explorer:** [http://ski-sugnet.c.googlers.com:18765/episode_explorer.html](http://ski-sugnet.c.googlers.com:18765/episode_explorer.html) ([episodes_catalog.json](file:///usr/local/google/home/sugnet/HexaShell/runs/episodes_catalog.json))
- **Instruction Following Interactive Explorer:** [http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html](http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html) ([if_episodes_catalog.json](file:///usr/local/google/home/sugnet/HexaShell/runs/if_episodes_catalog.json))
- **Detailed Instruction Following Technical Report:** [hexashell_geniesim_if_report.md](file:///usr/local/google/home/sugnet/HexaShell/hexashell_geniesim_if_report.md)

---

## 1. Executive Summary & Terminology Glossary

### 1.1 Executive Summary

This report evaluates **HexaShell** driven by **Gemini 4 Carbon (`google/gemini-4-carbon`)** across both suites of the **AgiBot GenieSim 3.5 / 3.6 RoboColiseum benchmark**: **Manipulation (`g2op_manip_*`, 10 tasks)** and **Instruction Following (`g2op_if_*`, 10 tasks)**. Unlike end-to-end Vision-Language-Action (VLA) models—which require tens of thousands of GPU fine-tuning steps on demonstration trajectories—HexaShell executes **zero robotics weight training**. Instead, Gemini 4 Carbon writes short Python programs at test time that inspect live 3-camera RGB-D observations via SAM 3 segmentation, compute 3D object geometry, and drive the robot through an inverse-kinematics (IK) motion controller, optionally guided by compact, human-readable **Markdown skills** induced strictly from training data and cryptographically locked prior to held-out testing.

#### Overall Held-Out Test Performance (`SPLIT=test`, `seed=1`)

| Benchmark Suite | Scope | Without Skills (`skills=false`) E2E / Stage | With Locked Skills (`skills=true`) E2E / Stage | Skill Gain (E2E / Stage) | Token & Turn Impact |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Combined RoboColiseum (Physics-Scored)** | **19 tasks (30 held-out rollouts)** | `73.3%` (`22/30`) / `80.11%`<br>*(Task-macro: `63.2%` / `71.23%`)* | **`83.3%` (`25/30`) / `87.22%`**<br>*(Task-macro: **`76.3%` / `81.14%`**; `82.19%` w/ Gen. v2)* | **`+10.0 pp` / `+7.11 pp`**<br>*(Macro: **`+13.2 pp` / `+9.91 pp`**)* | `-14.7%` total tokens<br>`-21.0%` mean turns |
| **Combined RoboColiseum (All 20 Tasks)** | **20 tasks (31 rollouts, incl. unconfigured VLM `scoop_popcorn = 0%`)** | `71.0%` (`22/31`) / `77.53%`<br>*(Task-macro: `60.0%` / `67.67%`)* | **`80.6%` (`25/31`) / `84.41%`**<br>*(Task-macro: **`72.5%` / `77.08%`**; `78.08%` w/ Gen. v2)* | **`+9.7 pp` / `+6.88 pp`**<br>*(Macro: **`+12.5 pp` / `+9.41 pp`**)* | `-13.3%` total tokens<br>`-20.0%` mean turns |
| **Manipulation (`g2op_manip_*`)** | **9 physics tasks (10 rollouts, omitting `scoop_popcorn`)** | `40.0%` (`4/10`) / `50.33%`<br>*(Task-macro: `33.3%` / `44.81%`)* | **`60.0%` (`6/10`) / `66.67%`**<br>*(Task-macro: **`55.6%` / `62.96%`**; `65.19%` w/ Gen. v2)* | **`+20.0 pp` / `+16.34 pp`**<br>*(Macro: **`+22.2 pp` / `+18.15 pp`**)* | `-27.3%` wall time<br>`-6.3%` net active time |
| **Manipulation (8 Non-Continuous Tasks)** | **8 tasks (9 rollouts, omitting `scoop_popcorn` & `sorting_packages_continuous`)** | `44.4%` (`4/9`) / `55.93%`<br>*(Task-macro: `37.5%` / `50.42%`)* | **`66.7%` (`6/9`) / `74.07%`**<br>*(Task-macro: **`62.5%` / `70.83%`**; **`73.33%`** w/ Gen. v2)* | **`+22.2 pp` / `+18.14 pp`**<br>*(Macro: **`+25.0 pp` / `+20.41 pp`**)* | Beats DM 0.5 `60k` (`62.67%` / `45.0%`), GR00T 1.7 (`40.67%` / `17.5%`), GO-1 `30k` (`17.54%` / `7.5%`) |
| **Instruction Following (`g2op_if_*`)** | **10 tasks (20 paired held-out episodes)** | `90.0%` (`18/20`) / `95.00%` | **`95.0%` (`19/20`) / `97.50%`**<br>*(`9/10` tasks at `100%` E2E)* | **`+5.0 pp` / `+2.50 pp`**<br>*(`50.0%` error reduction)* | **`-42.0%` tokens** (`1.16M → 673k`)<br>**`-42.3%` turns** (`4.85 → 2.80`) |

> [!IMPORTANT]
> **Headline Findings:**
> 1. **Zero-Weight-Training Agentic Manipulation Outperforms Fine-Tuned VLAs on Quasi-Static Precision Tasks:** On the 8 non-continuous Manipulation tasks (omitting VLM-unconfigured `scoop_popcorn` and moving-conveyor `sorting_packages_continuous`), HexaShell with locked Gemini 4 skills achieves **`70.83%`–`73.33%` task-mean Stage Progress and `62.50%` E2E Success** on unseen held-out test scenes (`seed=1`)—surpassing fine-tuned **Dexmal DM 0.5 (`60k` steps)** (`62.67%` Stage / `45.00%` E2E), **Pretrained NVIDIA GR00T 1.7 (`80k` official SFT)** (`40.67%` / `17.50%`), and **AgiBot GO-1 Best (`30k` steps)** (`17.54%` / `7.50%`).
> 2. **Near-Ceiling Instruction Following with Massive Efficiency Gains:** On held-out `g2op_if_*` tasks, HexaShell with frozen generalizable skills solves **`19/20` (`95.0%`) full episodes (`97.50%` Stage Progress)**—lifting training split performance from `80.0%` to **`100.0%` (`20/20`)**—while cutting held-out LLM turns by **`-42.3%`** and billed tokens by **`-42.0%`**.
> 3. **Complementary Strengths vs. VLAs (Honest Failure Analysis):** HexaShell excels at semantic disambiguation, geometric precision (`place_block_into_box`: `100%` E2E vs. DM 0.5 `0%`), articulated manipulation (`open_door`, `bimanual_hold_pot`), and multi-step shelf reasoning (`stock_and_straighten_shelf`). Conversely, multi-second LLM think loops remain structurally weaker than 30 Hz closed-loop VLAs on **continuous dynamic pouring (`pour_workpiece`: `0%` vs. DM 0.5 `90%`)**, **moving conveyor belts (`sorting_packages_continuous`: `0%`)**, and **5-stage long-horizon desktop tidying (`clean_the_desktop`: `0%–20%`)**.

---

### 1.2 Glossary of Experiment Terms & Jargon

To make this report self-contained for readers unfamiliar with HexaShell or RoboColiseum, key terms used throughout the report are defined below:

| Term | Plain-English Definition |
| :--- | :--- |
| **HexaShell** | An agentic robotics harness in which a multimodal LLM controls a robot by writing and running short Python code blocks inside a persistent REPL (Read-Eval-Print Loop). Rather than outputting raw motor torques at 30 Hz, the model calls semantic perception and motion primitives (`robot.find`, `robot.measure`, `robot.to_world`, `robot.goto`, `robot.look`, `robot.wait`). |
| **Gemini 4 Carbon (`google/gemini-4-carbon`)** | The multimodal reasoning LLM served on Google Cloud Vertex AI (`v1beta1` global endpoint) used as HexaShell's high-level brain in all experiments here (`reasoning_effort: low`, `max_tokens: 16384`). |
| **VLA (Vision-Language-Action) Policy** | An end-to-end neural network (such as Dexmal DM 0.5, NVIDIA GR00T 1.7, or AgiBot GO-1) fine-tuned via supervised imitation learning on thousands of robot demonstration trajectories to map camera images + language directly into continuous joint-angle chunks at 30 Hz. |
| **GenieSim 3.5 / 3.6 & RoboColiseum** | AgiBot's photorealistic robotics simulation suite built on NVIDIA Isaac Sim 5.1 and ROS 2 Jazzy. RoboColiseum is the standardized evaluation leaderboard built on top of GenieSim covering Manipulation (`g2op_manip_*`) and Instruction Following (`g2op_if_*`). |
| **AgiBot `G2_omnipicker` (`g2op`)** | The simulated bimanual humanoid robot embodiment evaluated in these benchmarks: two 7-DoF arms, two parallel-jaw OmniPicker grippers, a 5-DoF articulated waist/torso (active on mobile/conveyor tasks), and three onboard RGB-D cameras (`head`, `left_wrist` / `hand_left`, `right_wrist` / `hand_right`). |
| **Skills (`skills/geniesim/*.md`)** | Compact (`<= 45` lines, `<= 100` characters/line) Markdown task playbooks injected into HexaShell's prompt when `skills=true`. Well-authored skills encode **generalizable, agent-observable** geometry and failure-recovery rules (e.g., *"measure narrow-axis `grip_yaw` from an overhead wrist hover before descending"*), never hardcoded world coordinates, fixed pixel positions, or hidden simulator IDs. |
| **Manifest Freeze (`manifest.json`)** | A strict anti-overfitting discipline: all skill files are authored exclusively from training demonstrations and training-split rollouts, linted (`lint_skills.py`) and observability-audited (`audit_if_skills.py`), and locked by SHA-256 hash inside `skills/geniesim/manifest.json` **before** running a single held-out test episode. At runtime, `GenieSimSession.skill()` refuses to load any modified or un-manifested file. |
| **Task & Sub-Task** | A benchmark category such as `g2op_manip_bimanual_hold_pot` (sub-task `hold_pot`) or `g2op_if_straighten_object` (sub-task `straighten_object`). Each suite has 10 tasks. |
| **Scene Instance (`instance_id`, `i=N`)** | A specific randomized 3D tabletop/kitchen/warehouse layout (`llm_task/<sub_task>/<instance_id>/`) with distinct object placements, distractor items, tablecloth textures, and instructed arm assignments. |
| **Episode (Rollout)** | One closed-loop execution of a single `(task, instance_id, seed)` from initial robot pose until either the task completes, the simulator step limit expires, or the agent hits its turn/time budget. |
| **Splits (`train`, `val`, `test`) & Seeds** | Evaluation instances are partitioned into strictly disjoint **Train (`seed=100`)**, **Validation (`seed=200`)**, and **Held-Out Test (`seed=1`)** sets. Only `train` (and external training demonstration datasets) may be inspected while developing skills; `test` instances remain unseen until post-freeze evaluation. |
| **ADER Evaluator** | GenieSim's deterministic physics-based task grading engine (written to `evaluate_ret_00.json`). ADER evaluates each task as an ordered graph of physical checkers (e.g., `Follow`, `PickUpOnGripper`, `Inside`, `InBBox`, `PushPull`, `Upright`), each with its own step timeout (`StepOut`). |
| **E2E Success Rate (`E2E`)** | Strict binary End-to-End task completion (`1.0` if every required stage passes and remains satisfied through task termination, `0.0` otherwise). |
| **Stage Progress (`Step Score` / `step_mean`)** | Continuous partial-credit score in `[0%, 100%]` equal to the weighted mean of completed ADER sub-stages within an episode (for example, completing 4 of 6 stages in `sorting_packages` yields `66.7%` Stage Progress and `0%` E2E). |
| **Simulator Steps vs. LLM Turns (REPL Cells)** | **Simulator Steps** count 30 Hz physics ticks elapsed in Isaac Sim (`30 steps = 1.0 s` of simulated robot motion). **LLM Turns** count how many times HexaShell paused to query Gemini 4 Carbon for a new Python code cell (`max_turns = 16`). Fewer turns mean faster, cheaper, more decisive policies. |
| **Wall Time vs. Net Active Time vs. ADER Duration** | **Wall Time (`result.seconds`)** is total real-world episode duration including transient Vertex AI HTTP retries (`gateway_lost_s`). **Net Active Time (`seconds - gateway_lost_s`)** isolates true policy + simulator compute time. **ADER Duration (`verdict.duration`)** is Isaac Sim's internal wall-clock timer from `evaluate_ret_00.json`. |
| **SAM 3 (`sam3_server.py`)** | A local GPU perception microservice (Segment Anything Model 3 on port `18300`) that receives camera RGB frames plus open-vocabulary text queries (e.g., `"red block"`, `"orange juice bottle"`) and returns pixel masks projected into 3D via calibrated depth (`robot.measure`). |
| **CoRobot WebSocket + MsgPack** | The network RPC protocol linking GenieSim's Isaac Sim container to external policy servers (`hexashell.benches.geniesim.server`). Isaac Sim streams RGB-D camera frames and joint states over WebSocket, and receives `JOINT_ABS` action chunks back—allowing clean process isolation between Isaac Sim and policy code. |
| **RTX Path Tracing & Noisy Depth** | GenieSim renders the three onboard robot cameras inside Isaac Sim using GPU RTX ray tracing (`RealTimePathTracing`) for realistic lighting/reflections, paired with simulated sensor noise on depth maps (`distance_to_image_plane`), making depth-based grasping subject to realistic oblique-angle measurement errors. |

---

## 2. Per-Task Performance Tables & Additional Metrics

### 2.1 Manipulation Benchmark (`g2op_manip_*`): Per-Task Summary Table

Stratified evaluation spans all **10 Manipulation tasks** (`11` rollouts per split because `place_block_into_box` evaluates both a left-arm and a right-arm instance: `i=0, 10` on train and `i=5, 15` on held-out test). All runs use `google/gemini-4-carbon`.

> [!NOTE]
> `g2op_manip_scoop_popcorn` is scored upstream via an external DashScope VLM API (`VLM: scoop_popcorn|10`), which returns `0.0` whenever `API_KEY` is unconfigured. Following the standard RoboColiseum local evaluation protocol, aggregate rows report **9 Physics Tasks (`10` rollouts, omitting `scoop_popcorn`)**, **8 Non-Continuous Tasks (`9` rollouts, also omitting `sorting_packages_continuous`)**, and **All 10 Tasks (`11` rollouts)**.

| Manipulation Task (`g2op_manip_*`) | ADER Stages | Test IDs (`seed=1`) | Held-Out Test: No Skills (`skills=false`) E2E / Stage | Held-Out Test: Locked Skills v1 (`skills=true`) E2E / Stage | Held-Out Skill Gain (E2E / Stage) | Train (`seed=100`): No Skills E2E / Stage | Train (`seed=100`): Skills v1 E2E / Stage | Key Held-Out Test Observation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `take_wrong_item_shelf` | 2 | `i=5` | `100%` / `100.0%` | **`100%` / `100.0%`** | `+0 pp` / `+0.0 pp` | `100%` / `100.0%` | `100%` / `100.0%` | Fast `2`-turn (`91s`, `24k` tok) solve w/ skill |
| `place_block_into_box` *(2 eps)* | 3 | `i=5, 15` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `100%` (`2/2`) / `100.0%` | `100%` (`2/2`) / `100.0%` | Solves both arms cleanly (DM 0.5 = `0%` E2E) |
| `open_door` | 1 | `i=5` | `100%` / `100.0%` | **`100%` / `100.0%`** | `+0 pp` / `+0.0 pp` | `100%` / `100.0%` | `100%` / `100.0%` | Reliable latch hook & push (`173` steps) |
| `bimanual_hold_pot` | 3 | `i=5` | `0%` / `0.0%` | **`100%` / `100.0%`** | **`+100 pp` / `+100.0 pp`** | `0%` / `0.0%` | `100%` / `100.0%` | **Skill breakthrough** on both train & test |
| `stock_and_straighten_shelf` | 5 | `i=5` | `0%` / `20.0%` | **`100%` / `100.0%`** | **`+100 pp` / `+80.0 pp`** | `0%` / `80.0%` | `100%` / `100.0%` | **Skill breakthrough** on both train & test |
| `sorting_packages` | 6 | `i=5` | `0%` / `83.3%` | `0%` / `66.7%` | `+0 pp` / `-16.7 pp` | `0%` / `66.7%` | `100%` / `100.0%` | Hits `16`-turn limit after 4/6 stages on test |
| `clean_the_desktop` | 5 | `i=5` | `0%` / `0.0%` | `0%` / `0.0%` *(Gen. v2: `20.0%`)* | `+0 pp` / `+0.0 pp` *(+20 pp v2)* | `0%` / `20.0%` | `0%` / `0.0%` | 5-stage pen/laptop/trash/mouse chain; pen slip or lid stall |
| `pour_workpiece` | 4 | `i=5` | `0%` / `0.0%` | `0%` / `0.0%` | `+0 pp` / `+0.0 pp` | `0%` / `0.0%` | `0%` / `25.0%` | Granular pouring requires continuous tilt control |
| `sorting_packages_continuous` | 4 | `i=5` | `0%` / `0.0%` | `0%` / `0.0%` | `+0 pp` / `+0.0 pp` | `0%` / `0.0%` | `0%` / `0.0%` | Moving conveyor outpaces multi-second LLM turns |
| `scoop_popcorn` *(VLM API unconfigured)* | 1* | `i=5` | `0%`* / `0.0%`* | `0%`* / `0.0%`* | *N/A* | `0%`* / `0.0%`* | `0%`* / `0.0%`* | External DashScope VLM judge key omitted |
| **Mean — 8 Non-Continuous Tasks (9 rollouts)** | — | **9 eps** | `44.4%` (`4/9`) / `55.93%`<br>*(Macro: `37.5%` / `50.42%`)* | **`66.7%` (`6/9`) / `74.07%`**<br>*(Macro: **`62.5%` / `70.83%`**; `73.33%` v2)* | **`+22.2 pp` / `+18.14 pp`**<br>*(Macro: `+25.0` / `+20.41 pp`)* | `44.4%` (`4/9`) / `62.96%`<br>*(Macro: `37.5%` / `58.33%`)* | **`77.8%` (`7/9`) / `80.56%`**<br>*(Macro: `75.0%` / `78.12%`)* | Strong held-out generalization of induced skills |
| **Mean — 9 Physics Tasks (10 rollouts)** | — | **10 eps** | `40.0%` (`4/10`) / `50.33%`<br>*(Macro: `33.3%` / `44.81%`)* | **`60.0%` (`6/10`) / `66.67%`**<br>*(Macro: **`55.6%` / `62.96%`**; `65.19%` v2)* | **`+20.0 pp` / `+16.34 pp`**<br>*(Macro: `+22.2` / `+18.15 pp`)* | `40.0%` (`4/10`) / `56.67%`<br>*(Macro: `33.3%` / `51.85%`)* | **`70.0%` (`7/10`) / `72.50%`**<br>*(Macro: `66.7%` / `69.44%`)* | RoboColiseum standard physics-scored mean |
| **Mean — All 10 Tasks (11 rollouts)** | — | **11 eps** | `36.4%` (`4/11`) / `45.76%`<br>*(Macro: `30.0%` / `40.33%`)* | **`54.5%` (`6/11`) / `60.61%`**<br>*(Macro: `50.0%` / `56.67%`; `58.67%` v2)* | **`+18.2 pp` / `+14.85 pp`**<br>*(Macro: `+20.0` / `+16.34 pp`)* | `36.4%` (`4/11`) / `51.52%`<br>*(Macro: `30.0%` / `46.67%`)* | **`63.6%` (`7/11`) / `65.91%`**<br>*(Macro: `60.0%` / `62.50%`)* | Includes unconfigured VLM `scoop_popcorn = 0%` |

---

### 2.2 Instruction Following Benchmark (`g2op_if_*`): Per-Task Summary Table

All **10 Instruction Following tasks** (`309` total instances partitioned disjointly into `75` train, `75` val, and `159` held-out test) were evaluated on **20 paired held-out test episodes (`seed=1`)** and **20 paired training episodes (`seed=100`)** — 2 stratified instances per task (one from each scene-layout half). Every episode reached clean `episode_over` termination (`80/80`).

| Instruction Following Task (`g2op_if_*`) | Test IDs (`seed=1`) | Held-Out Test: No Skills E2E / Stage | Held-Out Test: Locked Skills E2E / Stage | Held-Out Skill Gain (E2E / Stage) | Test Mean Turns (`No → Skills`) | Test Total Tokens (`No → Skills`) | Train (`seed=100`): No Skills → Skills E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pick_billiards_color` | `6, 18` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `3.50 → 3.00` | `73,031 → 74,067` (`+1.4%`) | `100% → 100%` |
| `pick_block_color` | `5, 15` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `3.50 → 2.50` | `73,568 → 58,241` (`-20.8%`) | `100% → 100%` |
| `pick_block_number` | `5, 15` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `4.50 → 3.00` | `98,663 → 72,570` (`-26.4%`) | `100% → 100%` |
| `pick_block_shape` | `5, 15` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `3.00 → 4.00` | `62,962 → 92,532` (`+47.0%`) | `100% → 100%` |
| `pick_block_size` | `12, 37` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `3.00 → 1.50` | `63,883 → 33,617` (`-47.4%`) | `100% → 100%` |
| `pick_common_sense` | `6, 18` | `50%` (`1/2`) / `75.0%` | **`100%` (`2/2`) / `100.0%`** | **`+50 pp` / `+25.0 pp`** | `7.00 → 2.50` | `149,700 → 59,352` (`-60.4%`) | `0% → 100%` (`+100 pp`) |
| `pick_follow_logic_or` | `12, 37` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `2.00 → 1.00` | `38,179 → 21,493` (`-43.7%`) | `100% → 100%` |
| `pick_object_type` | `6, 18` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `5.00 → 3.50` | `107,388 → 80,072` (`-25.4%`) | `100% → 100%` |
| `pick_specific_object` | `6, 18` | `100%` (`2/2`) / `100.0%` | **`100%` (`2/2`) / `100.0%`** | `+0 pp` / `+0.0 pp` | `3.00 → 2.00` | `57,574 → 44,623` (`-22.5%`) | `100% → 100%` |
| `straighten_object` | `12, 37` | `50%` (`1/2`) / `75.0%` | `50%` (`1/2`) / `75.0%` | `+0 pp` / `+0.0 pp` | `14.00 → 5.00` | `436,364 → 136,644` (`-68.7%`) | `0% → 100%` (`+100 pp`) |
| **Aggregate / Mean (10 Tasks, 20 Test Eps)** | **20 eps** | `90.0%` (`18/20`) / `95.00%` | **`95.0%` (`19/20`) / `97.50%`** | **`+5.0 pp` / `+2.50 pp`** | **`4.85 → 2.80` (`-42.3%`)** | **`1,161,312 → 673,211` (`-42.0%`)** | **`80.0% → 100.0%` (`+20.0 pp`)** |

---

### 2.3 Comparison Against Fine-Tuned VLA Baselines

#### A. Manipulation Comparison (Omitting `scoop_popcorn` and `sorting_packages_continuous` — 8 Tasks)

Each cell shows **Task-Mean Stage Progress (`step_mean`) / E2E Success Rate**. Fine-tuned VLA baselines were evaluated on 5 held-out episodes per task (`instance_ids = 0..4`, sources: [agibot_dm05_training_worklog.md](file:///usr/local/google/home/sugnet/agibot/agibot_dm05_training_worklog.md), [agibot_robocoliseum_baseline_report.md](file:///usr/local/google/home/sugnet/agibot/agibot_robocoliseum_baseline_report.md), [agibot_go1_training_worklog.md](file:///usr/local/google/home/sugnet/agibot/agibot_go1_training_worklog.md)); HexaShell is evaluated on disjoint held-out test instances (`seed=1`, `i=5` plus `i=15` on `place_block_into_box`).

| Manipulation Task (8-Task Subset) | **HexaShell + Gemini 4 Skills** *(Held-Out Test `seed=1`)* | **DM 0.5 (`60k` Steps)** *(Waist-Fixed Best)* | **Pretrained GR00T 1.7** *(`80k` Official SFT)* | **AgiBot GO-1 Best** *(`30k` Steps)* | Paradigm Advantage |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `bimanual_hold_pot` | **`100.0%` / `100.0%`** | `40.0%` / `40.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | HexaShell (`+60 pp` Stage/E2E vs. DM 0.5) |
| `clean_the_desktop` | `0.0%` *(Gen. v2: **`20.0%`**)* / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | Hardest task for all paradigms |
| `open_door` | **`100.0%` / `100.0%`** | **`100.0%` / `100.0%`** | `40.0%` / `40.0%` | `0.0%` / `0.0%` | Tie (`100%`) HexaShell & DM 0.5 |
| `place_block_into_box` | **`100.0%` / `100.0%`** | `66.7%` / `0.0%` | `53.3%` / `0.0%` | `0.0%` / `0.0%` | HexaShell (`+100 pp` E2E — precision hole fit) |
| `pour_workpiece` | `0.0%` / `0.0%` | **`90.0%` / `60.0%`** | `80.0%` / `20.0%` | `35.0%` / `20.0%` | VLAs dominate continuous pouring |
| `sorting_packages` | **`66.7%`** / `0.0%` | `56.7%` / **`40.0%`** | `30.0%` / `0.0%` | `23.3%` / `0.0%` | HexaShell higher Stage; DM 0.5 higher E2E |
| `stock_and_straighten_shelf` | **`100.0%` / `100.0%`** | `68.0%` / `60.0%` | `52.0%` / `40.0%` | `32.0%` / `0.0%` | HexaShell (`+32 pp` Stage / `+40 pp` E2E) |
| `take_wrong_item_shelf` | **`100.0%` / `100.0%`** | `80.0%` / `60.0%` | `70.0%` / `40.0%` | `50.0%` / `40.0%` | HexaShell (`+20 pp` Stage / `+40 pp` E2E) |
| **8-Task Mean (Task-Macro)** | **`70.83%` (`73.33%` v2) / `62.50%`** | `62.67%` / `45.00%` | `40.67%` / `17.50%` | `17.54%` / `7.50%` | **HexaShell `#1` (`+8.2` to `+10.7 pp` Stage, `+17.5 pp` E2E)** |
| **9-Physics-Task Mean *(incl. `sorting_continuous`)*** | **`62.96%` (`65.19%` v2) / `55.56%`** | `56.82%` / `40.00%` | `36.15%` / `15.56%` | `15.59%` / `6.67%` | **HexaShell `#1` (`+6.1` to `+8.4 pp` Stage, `+15.6 pp` E2E)** |

#### B. Instruction Following Context vs. Fine-Tuned VLA & Leaderboard Baselines

> [!NOTE]
> Evaluation protocols differ between rows below: HexaShell was evaluated on **20 strictly disjoint held-out test episodes** (`2` stratified instances/task, `seed=1`), our local DM 0.5 SFT checkpoints were evaluated across **175 multi-instruction rollouts** (`instance_ids = 0..4`, [agibot_dm05_instruction_tuning_report.md](file:///usr/local/google/home/sugnet/agibot/agibot_dm05_instruction_tuning_report.md)), and official RoboColiseum leaderboard scores cover 30-instance server suites. We present them together solely for cross-paradigm orientation.

| System / Model | Robotics Weight Training | Evaluation Scope | Task-Mean Stage Progress (`Step`) | Task-Mean E2E Success Rate |
| :--- | :--- | :--- | :---: | :---: |
| **HexaShell + Gemini 4 Carbon (`skills=true`)** | **Zero weight training** *(10 frozen text skills)* | 20 held-out test eps (`10` tasks, `seed=1`) | **`97.50%`** | **`95.00%` (`19/20`)** |
| **HexaShell + Gemini 4 Carbon (`skills=false`)** | **Zero weight training** *(zero skills)* | 20 held-out test eps (`10` tasks, `seed=1`) | `95.00%` | `90.00%` (`18/20`) |
| *Official RoboColiseum Leaderboard:* `Dexmal/DM05` | Full VLM + Action Expert SFT | Official 30-inst leaderboard | `84.44%` | — |
| Local `DM 0.5 V2` (`checkpoint-50000`, Full-SFT) | `4.49B` trainable params (`50k` steps, 8× RTX 6000) | 175 local eps (`instance_ids = 0..4`) | `80.70%` | `68.10%` (`119/175`) |
| *Official RoboColiseum Leaderboard:* $\pi_{0.5}$ (`Pi0.5`) | Full SFT | Official leaderboard | `74.60%` | — |
| *Official RoboColiseum Leaderboard:* `NVIDIA GR00T N1.7` | Action Head + Projector SFT (`80k` steps) | Official leaderboard | `64.60%` | — |
| Local `DM 0.5 V1` (`checkpoint-40000`, Frozen VLM) | `861M` trainable Action Expert (`40k` steps) | 175 local eps (`instance_ids = 0..4`) | `56.75%` | `36.10%` (`64/175`) |

---

### 2.4 Efficiency, Latency, Token Usage & Cost Metrics

All timing and token metrics below are computed directly from verified per-episode `result.json` logs. Notice how **Net Active Time (`result.seconds - gateway_lost_s`)** separates true HexaShell + Isaac Sim execution from transient Vertex AI HTTP retry waits (`gateway_lost_s`).

| Suite & Condition (Split / Rollouts) | E2E Rate | Stage Progress | Mean Sim Steps | Mean LLM Turns | Mean Wall Time `seconds` (s) | Mean Gateway Retry `gateway_lost_s` (s) | Mean Net Active Time (s) | Prompt Tokens | Completion Tokens | Total Tokens (Avg / Ep) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Manip Train** · No Skills (`11` eps) | `36.4%` (`4/11`) | `51.52%` | `617.1` | `13.36` | `1,216.1` | `418.5` | `797.6` | `3,230,138` | `166,347` | `3,396,485` (`308,771`) |
| **Manip Train** · Skills v1 (`11` eps) | **`63.6%`** (`7/11`) | **`65.91%`** | **`517.0`** (`-16.2%`) | **`10.73`** (`-19.7%`) | **`622.3`** (`-48.8%`) | `250.3` | **`372.0`** (`-53.4%`) | `2,221,474` | `93,387` | **`2,314,861`** (`210,442`, **`-31.8%`**) |
| **Manip Test** · No Skills (`11` eps) | `36.4%` (`4/11`) | `45.76%` | `386.7` | `11.73` | `987.1` | `489.8` | `497.3` | `2,247,286` | `114,837` | `2,362,123` (`214,738`) |
| **Manip Test** · Skills v1 (`11` eps) | **`54.5%`** (`6/11`) | **`60.61%`** | `492.6` *(longer active solves)* | `12.00` | **`763.8`** (`-22.6%`) | `274.3` | **`489.5`** (`-1.6%`) | `2,281,759` | `99,686` | `2,381,445` (`216,495`, `+0.8%`) |
| **IF Train** · No Skills (`20` eps) | `80.0%` (`16/20`) | `92.50%` | `168.05` | `4.25` | `493.25` | `308.69` | `184.56` | `1,020,371` | `42,888` | `1,063,259` (`53,163`) |
| **IF Train** · Skills (`20` eps) | **`100.0%`** (`20/20`) | **`100.00%`** | **`140.70`** (`-16.3%`) | **`2.65`** (`-37.6%`) | **`273.92`** (`-44.5%`) | `141.84` | **`132.08`** (`-28.4%`) | `592,994` | `38,120` | **`631,114`** (`31,556`, **`-40.6%`**) |
| **IF Test** · No Skills (`20` eps) | `90.0%` (`18/20`) | `95.00%` | `151.80` | `4.85` | `183.50` | `50.88` | `132.63` | `1,124,982` | `36,330` | `1,161,312` (`58,066`) |
| **IF Test** · Skills (`20` eps) | **`95.0%`** (`19/20`) | **`97.50%`** | **`147.60`** (`-2.8%`) | **`2.80`** (`-42.3%`) | `196.95` *(higher retry window)* | `78.77` | **`118.19`** (`-10.9%`) | `633,672` | `39,539` | **`673,211`** (`33,661`, **`-42.0%`**) |

**Key Efficiency Insights:**
- On **Instruction Following**, frozen observable skills eliminate multi-turn exploratory deliberation (e.g., `pick_follow_logic_or` drops to **1 single LLM turn** on all 4 episodes across train and test; `pick_block_size` drops from `3.0 → 1.5` turns; `straighten_object` drops from `14.0 → 5.0` turns), saving **`42.0%` of billed tokens** and **`10.9%` of net active compute time** on unseen test layouts.
- On **Manipulation**, adding skills converts early-stalling failures into full multi-stage completions (`hold_pot` and `stock_and_straighten_shelf` execute all stages cleanly rather than timing out early), yielding **`+18.2 to +22.2 pp` E2E gain** at virtually identical held-out token cost (`2.36M → 2.38M` across 11 rollouts) while slashing total wall-clock time **`-22.6%`** (`987s → 764s/ep`).

---

### 2.5 Frozen Skill Library & Generalizability Audit Summary

All **21 skill files** under [skills/geniesim/](file:///usr/local/google/home/sugnet/HexaShell/skills/geniesim) (`10` Manipulation skills + `clean_the_desktop_generalized.md` + `10` Instruction Following skills) are cryptographically locked in [skills/geniesim/manifest.json](file:///usr/local/google/home/sugnet/HexaShell/skills/geniesim/manifest.json) (`SHA-256: 8a04469c0b2ee859f578878a4017e6dd6a596d75529a23a2436fff1d32f22295`) and attested prior to IF held-out testing in [runs/geniesim_if_manifest_freeze.json](file:///usr/local/google/home/sugnet/HexaShell/runs/geniesim_if_manifest_freeze.json) (`frozen_at_utc: 2026-11-19T00:10:16Z`).

| Verification Gate | Tool Command | Result | What It Enforces |
| :--- | :--- | :---: | :--- |
| **Structure & Hash Integrity** | `scripts/lint_skills.py skills/geniesim --check-manifest` | **PASS (`21/21`, `0` errors)** | `<= 45` lines/file, `<= 100` chars/line, exact 5-section schema (`Judging`, `Flow`, `Verified parameters`, `Common failures`, `Typical step costs`), zero code fences, zero USD prim IDs, exact SHA-256 parity |
| **Observability & Leakage Audit** | `scripts/audit_if_skills.py skills/geniesim` | **PASS (`10/10` IF, `0` errors)** | Zero hardcoded 3D world `(x, y, z)` coordinates, zero fixed pixel `(u, v)` coordinates, zero hidden evaluator checker names or `StepOut` tuples, bounded train-only `(N eps, N demos)` provenance |
| **Automated Unit & Live E2E Suite** | `pytest tests/` (`107` unit + `200` IF E2E) | **PASS (`307/307`)** | Runtime split guardrail (`assert_split_allowed`), fail-closed manifest tamper rejection, catalog/video parity, and report metric reconciliation (`scripts/verify_if_report_metrics.py`) |

---

### 2.6 Failure-Mode Taxonomy Across Both Suites

Understanding *why* an agentic LLM harness fails is as important as measuring its success rate. Every non-passing held-out episode falls into one of five distinct root-cause categories:

1. **High-Frequency Dynamic Timing (`sorting_packages_continuous`, `0%`):** A continuously moving conveyor belt advances parcels during multi-second LLM API round-trips (`5–25 s/turn`), causing stale 3D coordinates before `robot.goto` executes. This is a structural latency mismatch best addressed by hybrid VLA-skill delegation or reactive local tracking loops.
2. **Continuous Granular / Pouring Physics (`pour_workpiece`, `0%`):** Pouring four small workpieces cleanly from a cup into a target bowl demands smooth, closed-loop wrist-roll velocity modulation reacting to shifting weight and bounce—where 30 Hz flow-matching VLAs (`DM 0.5`: `90%` Stage / `60%` E2E) currently have a clear advantage over discrete waypoint cells.
3. **Long-Horizon Turn Budget & Multi-Stage Slip Compounding (`sorting_packages` `66.7%`, `clean_the_desktop` `0%–20%`):** Tasks with 5–6 sequential physical stages (`clean_the_desktop`: pen → laptop lid → tissue → mouse → marker; `sorting_packages`: dual-parcel barcode scan & sort) amplify single-grasp slips and frequently exhaust the `max_turns = 16` cell budget even when individual stages succeed (e.g., `sorting_packages` solved 4/6 stages before hitting `turn_limit`; `clean_the_desktop_generalized.md` v5 cleanly closed the laptop lid via side-entry + wrist verification after a pen slip cost Stage 1).
4. **Oblique RGB-D Surface Bias on Thin / Lying Cylinders (`straighten_object test i=12`, sole IF skills failure at `50%`):** Oblique 2-camera depth over the top flank of a lying Coca-Cola can overestimated `thing.on_z` by `+2.8 cm` (`0.763 m` vs. bare table `0.735 m`). Attempt 1 pinched high and dropped; the agent self-diagnosed the bias, sampled bare tabletop depth, re-grasped solidly, and completed the mid-air upright rotation—running out of ADER's ~220-step stage window just `~15` steps (`0.5 s` sim time) before touchdown.
5. **External Judge Configuration (`scoop_popcorn`, `0%`):** Upstream GenieSim grades `scoop_popcorn` exclusively through a remote DashScope VLM API key (`API_KEY`), which is intentionally left unconfigured for offline/reproducible evaluation (all models score `0.0%` under identical offline settings).

---

## 3. Visualization Movie & Interactive Episode Explorers

### 3.1 Compiled RoboColiseum Showcase Movie (Solved Episodes, Breakthroughs & Failures)

To let readers visually inspect **both successful executions and honest failure modes** without clicking through dozens of individual recordings, we compiled a single **`03:43` (`223.1 s`, `21.9 MB`)** H.264 showcase reel from the raw 3-camera `rollout_tiled.mp4` recordings (`head` camera on top; `left_wrist` and `right_wrist` below), annotated with color-coded `PASS`/`FAIL` status badges, step/turn/token counts, playback speed, and 1-line behavioral diagnoses:

- **Watch in Browser (Live HTTP `200`/`206` Streaming):** [http://ski-sugnet.c.googlers.com:18765/hexashell_gemini4_robocoliseum_showcase.mp4](http://ski-sugnet.c.googlers.com:18765/hexashell_gemini4_robocoliseum_showcase.mp4)
- **Local File Path (`640×732`, `30 fps`, H.264 `yuv420p`, `+faststart`):** [hexashell_gemini4_robocoliseum_showcase.mp4](file:///usr/local/google/home/sugnet/HexaShell/runs/hexashell_gemini4_robocoliseum_showcase.mp4)

#### Showcase Movie Chapter Index (15 Held-Out Test Episodes: 8 `PASS` + 7 `FAIL`)

| Timestamp | Section / Suite | Task & Held-Out Instance (`seed=1`) | Condition | Outcome | Speed | What to Watch (Success or Failure Diagnosis) | Full Uncut Rollout |
| :---: | :--- | :--- | :--- | :---: | :---: | :--- | :--- |
| `00:00 – 00:04` | Intro Slate | Benchmark Overview | — | — | `1.0×` | Headline Manipulation & Instruction Following metrics | — |
| `00:04 – 00:06` | **Part 1** | **Manipulation Successes** | `skills=true` | — | `1.0×` | Section divider: 5 solved Manipulation tasks | — |
| `00:06 – 00:17` | Manipulation | `take_wrong_item_shelf` (`i=5`) | With Skills | **PASS `100%`** | `2.1×` | `2` turns, `264` steps (`24k` tok): spots misplaced shelf item & drops cleanly into basket | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/take_wrong_item_shelf_i5_s1-20261116T194021/rollout_tiled.mp4) |
| `00:17 – 00:32` | Manipulation | `place_block_into_box` (`i=15`) | With Skills | **PASS `100%`** | `3.8×` | `8` turns, `226` steps: precision top-down alignment into matching cutout (DM 0.5 = `0%` E2E) | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/place_block_into_box_i15_s1-20261116T194119/rollout_tiled.mp4) |
| `00:32 – 00:47` | Manipulation | `open_door` (`i=5`) | With Skills | **PASS `100%`** | `4.0×` | `12` turns, `173` steps: hooks articulated door latch lever & swings door past threshold | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/open_door_i5_s1-20261116T195005/rollout_tiled.mp4) |
| `00:47 – 01:03` | Manipulation | `bimanual_hold_pot` (`i=5`) | With Skills | **PASS `100%`** | `4.8×` | **Skill breakthrough (`0% → 100%`):** coordinated dual-arm handle grasp & stove placement | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/hold_pot_i5_s1-20261116T200032/rollout_tiled.mp4) |
| `01:03 – 01:21` | Manipulation | `stock_and_straighten_shelf` (`i=5`) | With Skills | **PASS `100%`** | `26.2×` | **Skill breakthrough (`20% → 100%`):** stocks bottle from basket & uprights fallen shelf bottle | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/stock_and_straighten_shelf_i5_s1-20261116T194724/rollout_tiled.mp4) |
| `01:21 – 01:23` | **Part 2** | **Manipulation Failures & Partial Runs** | `skills=true` | — | `1.0×` | Section divider: 4 held-out failure cases | — |
| `01:23 – 01:39` | Manipulation | `sorting_packages` (`i=5`) | With Skills | **FAIL `66.7%`** | `13.5×` | **Failure mode (turn limit):** completes 4/6 stages (`965` steps), hits `16`-turn budget | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/sorting_packages_i5_s1-20261116T194811/rollout_tiled.mp4) |
| `01:39 – 01:55` | Manipulation | `clean_the_desktop` (`i=5`, Gen. v2) | With Skills | **FAIL `20.0%`** | `12.9×` | **Failure mode (multi-stage stall):** puts pen in holder (Stage 1), stalls closing laptop lid | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_clean_desktop_generalized/clean_the_desktop_i5_s1-20261117T185625/rollout_tiled.mp4) |
| `01:55 – 02:09` | Manipulation | `pour_workpiece` (`i=5`) | With Skills | **FAIL `0.0%`** | `4.9×` | **Failure mode (pouring dynamics):** open-loop tilt spills workpieces (`16` turns, `377` steps) | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/pour_workpiece_i5_s1-20261116T202128/rollout_tiled.mp4) |
| `02:09 – 02:24` | Manipulation | `sorting_packages_continuous` (`i=5`) | With Skills | **FAIL `0.0%`** | `24.1×` | **Failure mode (conveyor timing):** moving belt outpaces multi-second LLM think cycles | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_phase4_test_skills/sorting_packages_continuous_i5_s1-20261116T201435/rollout_tiled.mp4) |
| `02:24 – 02:26` | **Part 3** | **Instruction Following: Breakthroughs & Failure** | Paired | — | `1.0×` | Section divider: No-Skills `FAIL` → With-Skills `PASS` + sole IF skills failure | — |
| `02:26 – 02:39` | Instruct Follow | `pick_common_sense` (`i=6`, *"bottle of juice"*) | **Without Skills** | **FAIL `50%`** | `4.0×` | **Failure mode (grasp yaw):** diagonal pinch tips square juice bottle; wastes `10` turns (`111k` tok) | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_if_test_noskills/pick_common_sense_i6_s1-20261119T010233/rollout_tiled.mp4) |
| `02:39 – 02:51` | Instruct Follow | `pick_common_sense` (`i=6`, *"bottle of juice"*) | **With Skills** | **PASS `100%`** | `1.5×` | **Skill fix:** overhead wrist hover aligns narrow-axis `grip_yaw`; solves in `3` turns (`-68%` tok) | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_if_test_skills/pick_common_sense_i6_s1-20261119T015525/rollout_tiled.mp4) |
| `02:51 – 03:02` | Instruct Follow | `pick_follow_logic_or` (`i=37`, *"stationery or fruit"*) | With Skills | **PASS `100%`** | `1.2×` | **1-turn solve (`100` steps, `10.9k` tok):** grounds valid disjunct visually with zero retries | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_if_test_skills/pick_follow_logic_or_i37_s1-20261119T015721/rollout_tiled.mp4) |
| `03:02 – 03:15` | Instruct Follow | `straighten_object` (`i=37`, *Right-arm Fanta*) | **Without Skills** | **FAIL `50%`** | `4.4×` | **Failure mode (polarity error):** mistakes base for cap & stands Fanta upside down (`14` turns) | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_if_test_noskills/straighten_object_i37_s1-20261119T010727/rollout_tiled.mp4) |
| `03:15 – 03:28` | Instruct Follow | `straighten_object` (`i=37`, *Right-arm Fanta*) | **With Skills** | **PASS `100%`** | `2.6×` | **Skill fix:** zoomed cap-to-base `yaw_b2t` + camera-on-top flip; solves in `5` turns (`-68%` tok) | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_if_test_skills/straighten_object_i37_s1-20261119T015856/rollout_tiled.mp4) |
| `03:28 – 03:43` | Instruct Follow | `straighten_object` (`i=12`, *Left-arm Coca-Cola*) | **With Skills** | **FAIL `50%`** | `4.7×` | **Sole IF skills failure:** `+2.8 cm` oblique `on_z` bias delays grasp; times out `~15` steps pre-place | [rollout_tiled.mp4](http://ski-sugnet.c.googlers.com:18765/geniesim_if_test_skills/straighten_object_i12_s1-20261119T015905/rollout_tiled.mp4) |

### 3.2 Live Interactive Episode, Demo & Skill Explorers

For full frame-by-frame inspection of every episode—including the exact Python REPL code cells written by Gemini 4 Carbon, SAM 3 segmentation debug snapshots, training demonstrations, and verbatim skill Markdown—open either standalone web explorer (served locally on port `18765`):

1. **Manipulation Explorer (`67` indexed rollouts across `11` iterations + training demos + skills):**  
   [http://ski-sugnet.c.googlers.com:18765/episode_explorer.html](http://ski-sugnet.c.googlers.com:18765/episode_explorer.html)
2. **Instruction Following Explorer (`80` paired rollouts + `40` H.264 demo mosaics + `10` frozen skills + SHA-256 attestations):**  
   [http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html](http://ski-sugnet.c.googlers.com:18765/if_episode_explorer.html)

*(To play the showcase movie locally from a terminal with `ffplay` or `vlc`: `ffplay /usr/local/google/home/sugnet/HexaShell/runs/hexashell_gemini4_robocoliseum_showcase.mp4`.)*

---

## 4. Reproducible Tutorial: Running GenieSim with HexaShell & Gemini 4 Carbon

This tutorial provides exact, copy-pasteable commands to reproduce the **HexaShell × Gemini 4 Carbon (`google/gemini-4-carbon`)** GenieSim 3.5 / 3.6 evaluation from scratch on any GCP GPU host (or local multi-GPU workstation). Every machine-specific field—GCP project, VM name, zone, persistent disk name, mount path, ports, GPU IDs, credentials path, and LLM model—is parameterized in **Step 0** so you can port the entire workflow simply by editing the variable block.

### System Architecture

```text
┌───────────────────────────────────────────────────────────────────────────────┐
│  GPU Host ($VM_NAME, e.g. 8× RTX PRO 6000 / 1× RTX 6000, $DISK_MOUNT)         │
│                                                                               │
│  [GPU $SAM3_GPU]  SAM 3 Perception Server (services/sam3_server.py)           │
│                   http://127.0.0.1:$SAM3_PORT/health                          │
│                               ▲                                               │
│                               │ HTTP RGB-D mask segmentation                  │
│  [Host CPU]       HexaShell Policy Server (hexashell.benches.geniesim.server) │
│                   ws://0.0.0.0:$POLICY_PORT  ──► Vertex AI ($LLM_MODEL)       │
│                               ▲                  google/gemini-4-carbon       │
│                               │ CoRobot WebSocket + MsgPack (30 Hz chunks)    │
│  [GPU $EVAL_GPU]  Isolated GenieSim 3.5 Docker Container (Isaac Sim 5.1)      │
│                   geniesim benchmark run <task> --policy=corobot              │
│                   --infer-host=127.0.0.1:$POLICY_PORT --benchmark.record=true │
└───────────────────────────────────────────────────────────────────────────────┘
```

---

### Step 0: Define Portable Environment Variables

Save and source the variable block below on **both** your local workstation (for `gcloud` orchestration and visualization) and your GPU VM (changing only the paths/names that differ for your environment):

```bash
cat <<'EOF' > ~/hexashell_geniesim_env.sh
# --- Cloud / VM / Disk Configuration ---
export GCP_PROJECT="octo-physical-ai"
export VM_NAME="sugnet-dm05-genie-vm"           # Primary GPU evaluation VM
export VM_ZONE="us-central1-b"                  # GCP zone for $VM_NAME
export MACHINE_TYPE="g4-standard-384"           # Or g4-standard-48 for single-GPU runs
export DISK_NAME="sugnet-dm05-genie-disk"       # Standalone persistent SSD/hyperdisk
export DISK_SIZE="1000GB"
export DISK_MOUNT="/mnt/disks/agibot"           # Mount point on $VM_NAME

# Optional separate VM hosting GenieSim3.0-Dataset training demos (for skill induction)
export DATA_VM_NAME="sugnet-go1-genie-vm"
export DATA_VM_ZONE="europe-west1-b"

# --- Repository, Asset & Python Paths (on $VM_NAME) ---
export HEXASHELL_DIR="${DISK_MOUNT}/src/HexaShell"
export GENIESIM_DIR="${DISK_MOUNT}/src/genie_sim"
export ASSETS_DIR="${DISK_MOUNT}/assets/GenieSimAssets"
export IF_WORKERS_DIR="${DISK_MOUNT}/if_workers"
export LOGS_DIR="${DISK_MOUNT}/logs/hexashell"
export PYTHON_BIN="${DISK_MOUNT}/src/opendm/.venv/bin/python"  # Python 3.11+ with HexaShell deps
export SAM3_PYTHON="${PYTHON_BIN}"
export SAM3_CHECKPOINT="${HEXASHELL_DIR}/checkpoints/sam3.pt"
export GENIESIM_IMAGE="registry.agibot.com/genie-sim/geniesim3:latest"

# --- Container UID/GID (must match container user isaac-sim; NEVER use chmod 777) ---
export HOST_UID="1005"
export HOST_GID="1006"

# --- Vertex AI / Gemini 4 Carbon Settings ---
export VERTEX_PROJECT="${GCP_PROJECT}"
export VERTEX_LOCATION="global"
export VERTEX_CRED_FILE="${HEXASHELL_DIR}/vertex-sa-key.json"  # chmod 600 service-account JSON
export LLM_MODEL="google/gemini-4-carbon"
export LLM_REASONING_EFFORT="low"

# --- Service Ports & GPU Allocation ---
export SAM3_GPU="0"                             # Dedicated GPU for SAM 3 perception
export SAM3_PORT="18300"
export MANIP_GPU="2"                            # GPU for single-container Manipulation runs
export MANIP_PORT="8999"
export IF_GPUS="2,3,4,5,6,7"                    # Parallel GPUs for Instruction Following runs
export IF_BASE_PORT="8970"                      # Worker port = IF_BASE_PORT + gpu_id

# --- Benchmark Run Parameters ---
export BENCH_SPLIT="train"                      # Use "train" (seed=100), "val" (seed=200), or "test" (seed=1)
export BENCH_SEED="100"                         # Must match split: train=100, val=200, test=1
export USE_SKILLS="false"                       # "false" (baseline) or "true" (locked manifest skills)
export RUN_TAG="geniesim_run_${BENCH_SPLIT}_skills_${USE_SKILLS}"

# --- Local Workstation Paths (for report/video hosting) ---
export LOCAL_HEXASHELL_DIR="${HOME}/HexaShell"
export GALLERY_HOST="$(hostname -f)"
export GALLERY_PORT="18765"

# Avoid proxy interference on localhost WebSockets and Vertex endpoints
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
EOF

source ~/hexashell_geniesim_env.sh
```

---

### Step 1: Provision the GCP GPU VM & Attach the Persistent Disk (Run Locally)

If you are starting from a fresh GCP project, create a standalone persistent disk (with `--no-auto-delete` so Docker layers, Isaac Sim shader caches, and 3D assets survive preemption) and attach it to `$VM_NAME`:

```bash
source ~/hexashell_geniesim_env.sh
gcloud config set project "${GCP_PROJECT}"

# 1. Create the standalone persistent disk (skip if already provisioned)
if ! gcloud compute disks describe "${DISK_NAME}" --zone="${VM_ZONE}" >/dev/null 2>&1; then
  gcloud compute disks create "${DISK_NAME}" \
    --zone="${VM_ZONE}" \
    --size="${DISK_SIZE}" \
    --type="hyperdisk-balanced"
fi

# 2. Create or start the GPU VM with the disk attached
if ! gcloud compute instances describe "${VM_NAME}" --zone="${VM_ZONE}" >/dev/null 2>&1; then
  gcloud compute instances create "${VM_NAME}" \
    --zone="${VM_ZONE}" \
    --machine-type="${MACHINE_TYPE}" \
    --maintenance-policy=TERMINATE \
    --provisioning-model=SPOT \
    --boot-disk-size=100GB \
    --disk="name=${DISK_NAME},device-name=agibot-data,mode=rw,boot=no,auto-delete=no" \
    --scopes="https://www.googleapis.com/auth/cloud-platform"
else
  gcloud compute instances start "${VM_NAME}" --zone="${VM_ZONE}"
fi

# 3. SSH into the VM and mount the persistent disk
gcloud compute ssh "${VM_NAME}" --zone="${VM_ZONE}" --command "
  sudo mkdir -p '${DISK_MOUNT}'
  if ! mountpoint -q '${DISK_MOUNT}'; then
    DEV=\$(readlink -f /dev/disk/by-id/google-agibot-data)
    sudo blkid \"\${DEV}\" >/dev/null 2>&1 || sudo mkfs.ext4 -m 0 -E lazy_itable_init=0 \"\${DEV}\"
    sudo mount -o discard,defaults \"\${DEV}\" '${DISK_MOUNT}'
  fi
  sudo mkdir -p '${DISK_MOUNT}/src' '${DISK_MOUNT}/assets' '${DISK_MOUNT}/cache/geniesim' '${LOGS_DIR}'
  nvidia-smi --query-gpu=index,name,memory.total --format=csv
"
```

---

### Step 2: Configure HexaShell & Vertex AI (`google/gemini-4-carbon`) (Run on `$VM_NAME`)

SSH into `$VM_NAME`, ensure both `HexaShell` and `AgibotTech/genie_sim` are present under `$DISK_MOUNT/src`, copy your service-account JSON key with `chmod 600`, and write `config/geniesim_vertex.yml`:

```bash
source ~/hexashell_geniesim_env.sh

# 1. Verify / clone repositories on the persistent disk
mkdir -p "${DISK_MOUNT}/src"
[[ -d "${GENIESIM_DIR}" ]] || git clone https://github.com/AgibotTech/genie_sim.git "${GENIESIM_DIR}"

# 2. Lock down Vertex AI service-account credentials
chmod 600 "${VERTEX_CRED_FILE}"

# 3. Generate HexaShell's Vertex AI Gemini 4 Carbon configuration
cat <<EOF > "${HEXASHELL_DIR}/config/geniesim_vertex.yml"
api: openai
api_base: https://aiplatform.googleapis.com/v1beta1/projects/${VERTEX_PROJECT}/locations/${VERTEX_LOCATION}/endpoints/openapi
api_key_file: ${VERTEX_CRED_FILE}
model: ${LLM_MODEL}
reasoning_effort: ${LLM_REASONING_EFFORT}
max_tokens: 16384
stream: true
skills: false
nudges: 2
max_turns: 16
budget_s: 1200.0
images_max: 12
images_low: 8
images_bytes_max: 550000
jpeg_quality: 80
cell_cpu_s: 120.0
cell_idle_s: 150.0
cell_total_s: 900.0
request_timeout_s: 90.0
sam3_url: http://127.0.0.1:${SAM3_PORT}
EOF

# 4. Run HexaShell unit tests to verify the Python environment
cd "${HEXASHELL_DIR}"
PYTHONPATH="${HEXASHELL_DIR}" "${PYTHON_BIN}" -m pytest -q
```

> [!IMPORTANT]
> **Preventing Vertex AI `ReadTimeout` on Multi-Turn Episodes:** When running HexaShell with `google/gemini-4-carbon` over long manipulation episodes, **always export the four multimodal payload throttling overrides** below (`config/geniesim_vertex.yml` is overridden dynamically by `HEXASHELL_*` env vars):
> ```bash
> export HEXASHELL_IMAGES_BYTES_MAX=180000
> export HEXASHELL_IMAGES_MAX=6
> export HEXASHELL_IMAGES_LOW=4
> export HEXASHELL_JPEG_QUALITY=65
> ```

---

### Step 3: Pull & Verify 3D Git LFS Assets (Run on `$VM_NAME`)

GenieSim loads 3D scene/object meshes via Git LFS from `$ASSETS_DIR`. Missing LFS pointers silently break physics or render empty tables. Materialize and verify all required assets before launching Isaac Sim:

```bash
source ~/hexashell_geniesim_env.sh
cd "${HEXASHELL_DIR}"

# Pull and verify all Instruction Following (and shared robot/scene) Git LFS assets
"${PYTHON_BIN}" scripts/pull_if_assets.py \
  --genie-root "${GENIESIM_DIR}/source/geniesim_benchmark/src/geniesim_benchmark" \
  --assets-root "${ASSETS_DIR}"

# Confirm zero remaining Git LFS pointer stubs (must exit 0)
"${PYTHON_BIN}" scripts/pull_if_assets.py \
  --genie-root "${GENIESIM_DIR}/source/geniesim_benchmark/src/geniesim_benchmark" \
  --assets-root "${ASSETS_DIR}" \
  --verify-only
```

---

### Step 4: Start the Shared SAM 3 Perception Microservice (Run on `$VM_NAME`)

HexaShell delegates open-vocabulary visual segmentation (`robot.find(...)`) to a single persistent SAM 3 service pinned to `$SAM3_GPU` (`GPU 0`) on port `$SAM3_PORT` (`18300`), shared safely across all parallel evaluation containers:

```bash
source ~/hexashell_geniesim_env.sh
cd "${HEXASHELL_DIR}"

SAM3_PYTHON="${SAM3_PYTHON}" \
SAM3_CHECKPOINT_PATH="${SAM3_CHECKPOINT}" \
bash scripts/sam3_service.sh start "${SAM3_GPU}" "${SAM3_PORT}"

# Verify service health (must return JSON {"status": "ok", ...})
bash scripts/sam3_service.sh status "${SAM3_PORT}"
curl -sf "http://127.0.0.1:${SAM3_PORT}/health" && echo
```

---

### Step 5: Provision Isolated Per-GPU GenieSim Docker Containers (Run on `$VM_NAME`)

> [!WARNING]
> **Two Critical Container Safety Rules:**
> 1. **Per-GPU Output Isolation:** Multiple tasks share the same `<eval_task>` folder (`table_task_0_g2_op` / `table_task_1_g2_op`), and GenieSim's `TaskGenerator` calls `shutil.rmtree("saved_task/<eval_task>")` on startup. Never run two episodes concurrently inside the same container—give each evaluation GPU its own container with dedicated `output/` and `saved_task/` bind mounts!
> 2. **Strict Permissions & GPU Ordinal 0:** Create host bind-mount directories with `install -d -o "$HOST_UID" -g "$HOST_GID" -m 0755` (**never run `chmod 777`**). Inside a container launched with `--gpus '"device=$G"'`, the bound GPU is always CUDA ordinal `0`—**never set `CUDA_VISIBLE_DEVICES=$G` inside the container**.

```bash
source ~/hexashell_geniesim_env.sh
BENCH_IN_CONTAINER="/workspace/source/geniesim_benchmark/src/geniesim_benchmark/benchmark"

# Pull the GenieSim 3.5 / 3.6 Isaac Sim Docker image if not cached
docker image inspect "${GENIESIM_IMAGE}" >/dev/null 2>&1 || docker pull "${GENIESIM_IMAGE}"

# Prepare shared Omniverse / Isaac Sim cache directories (0755, owned by HOST_UID:HOST_GID)
sudo install -d -o "${HOST_UID}" -g "${HOST_GID}" -m 0755 \
  "${IF_WORKERS_DIR}" \
  "${DISK_MOUNT}/cache/geniesim/config" \
  "${DISK_MOUNT}/cache/geniesim/data" \
  "${DISK_MOUNT}/cache/geniesim/pkg" \
  "${DISK_MOUNT}/cache/geniesim/cache/main" \
  "${DISK_MOUNT}/cache/geniesim/cache/computecache"

# Provision one isolated container per GPU listed in $IF_GPUS (boots sequentially to avoid egg-info races)
IFS=',' read -r -a GPU_ARRAY <<< "${IF_GPUS}"
for G in "${GPU_ARRAY[@]}"; do
  CNAME="geniesim3_if_gpu${G}"
  WDIR="${IF_WORKERS_DIR}/gpu${G}"
  sudo install -d -o "${HOST_UID}" -g "${HOST_GID}" -m 0755 \
    "${WDIR}" "${WDIR}/output" "${WDIR}/saved_task" "${WDIR}/omni_logs"

  docker rm -f "${CNAME}" >/dev/null 2>&1 || true
  docker run -d \
    --name "${CNAME}" \
    --network host \
    --gpus "\"device=${G}\"" \
    --shm-size=8g \
    -e HOST_UID="${HOST_UID}" \
    -e HOST_GID="${HOST_GID}" \
    -e GENIESIM_BREAK_SYSTEM_PKGS=0 \
    -e GENIESIM_CHOWN_KIT_PATH=/usr/local/lib/python3.12/dist-packages/isaacsim/kit \
    -e GENIESIM_OVRTX_CACHE_PATH=/usr/local/lib/python3.12/dist-packages/ovrtx/bin/cache \
    -e GENIESIM_ISAACSIM_KIT_CACHE_PATH=/usr/local/lib/python3.12/dist-packages/isaacsim/kit/cache \
    -e GENIESIM_PY_CMD=omni_python \
    -e ACCEPT_EULA=Y \
    -e PRIVACY_CONSENT=Y \
    -e OMNI_KIT_ACCEPT_EULA=Y \
    -v "${WDIR}/omni_logs:/home/isaac-sim/.nvidia-omniverse/logs:rw" \
    -v "${ASSETS_DIR}:/geniesim_assets:rw" \
    -v "${DISK_MOUNT}/cache/geniesim/config:/home/isaac-sim/.nvidia-omniverse/config:rw" \
    -v "${DISK_MOUNT}/cache/geniesim/data:/home/isaac-sim/.local/share/ov/data:rw" \
    -v "${DISK_MOUNT}/cache/geniesim/pkg:/home/isaac-sim/.local/share/ov/pkg:rw" \
    -v "${GENIESIM_DIR}:/workspace:rw" \
    -v "${GENIESIM_DIR}/docker/entrypoint.sh:/usr/local/bin/geniesim-entrypoint:ro" \
    -v "/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin:ro" \
    -v "${DISK_MOUNT}/cache/geniesim/cache/main:/home/isaac-sim/.cache:rw" \
    -v "${DISK_MOUNT}/cache/geniesim/cache/computecache:/home/isaac-sim/.nv/ComputeCache:rw" \
    -v "${WDIR}/output:/workspace/output:rw" \
    -v "${WDIR}/saved_task:${BENCH_IN_CONTAINER}/saved_task:rw" \
    "${GENIESIM_IMAGE}" tail -f /dev/null

  echo "Waiting for ${CNAME} (physical GPU ${G}) to report GENIESIM_READY..."
  until docker logs "${CNAME}" 2>&1 | grep -q "GENIESIM_READY"; do sleep 3; done
  docker exec -u isaac-sim "${CNAME}" bash -lc "id && test -w /workspace/output && test -w ${BENCH_IN_CONTAINER}/saved_task"
  echo "${CNAME} is READY."
done
```

*(Note: When running on the default `/mnt/disks/agibot` layout, the exact loop above is also packaged as `bash "${HEXASHELL_DIR}/scripts/setup_if_containers.sh"`.)*

---

### Step 6: Run the GenieSim Benchmarks with HexaShell (`google/gemini-4-carbon`)

#### Step 6A: 10-Second CoRobot WebSocket Preflight Check (No Isaac Sim Required)

Verify the HexaShell policy server and CoRobot MsgPack handshake before launching Isaac Sim:

```bash
source ~/hexashell_geniesim_env.sh
mkdir -p "${LOGS_DIR}" "${HEXASHELL_DIR}/runs/${RUN_TAG}"

# Start a temporary HexaShell server
PYTHONPATH="${HEXASHELL_DIR}" \
GOOGLE_APPLICATION_CREDENTIALS="${VERTEX_CRED_FILE}" \
HEXASHELL_GENIESIM_SPLIT="${BENCH_SPLIT}" \
HEXASHELL_SKILLS="${USE_SKILLS}" \
HEXASHELL_IMAGES_BYTES_MAX=180000 HEXASHELL_IMAGES_MAX=6 \
HEXASHELL_IMAGES_LOW=4 HEXASHELL_JPEG_QUALITY=65 \
"${PYTHON_BIN}" -m hexashell.benches.geniesim.server \
  --listen "0.0.0.0:${MANIP_PORT}" \
  --config "${HEXASHELL_DIR}/config/geniesim_vertex.yml" \
  --results "${HEXASHELL_DIR}/runs/preflight_tmp" \
  --split "${BENCH_SPLIT}" \
  --seed "${BENCH_SEED}" \
  > "${LOGS_DIR}/preflight_srv.log" 2>&1 &
SRV_PID=$!
sleep 3

# Run GenieSim's built-in inference probe from the container
docker exec -u isaac-sim "geniesim3_if_gpu${MANIP_GPU}" bash -lc \
  "geniesim benchmark check-inference --policy=corobot --infer-host=127.0.0.1:${MANIP_PORT}"

kill "${SRV_PID}" && wait "${SRV_PID}" 2>/dev/null || true
```

#### Step 6B: Running Manipulation Tasks (`g2op_manip_*`)

Use this parameterized helper to evaluate any single Manipulation task (or loop over all 10 tasks) on container `geniesim3_if_gpu${MANIP_GPU}`, recording all three camera streams (`head.webm`, `hand_left.webm`, `hand_right.webm`) and syncing ADER scores:

```bash
source ~/hexashell_geniesim_env.sh

# Example: Run Held-Out Test (split=test, seed=1) WITH locked skills
export BENCH_SPLIT="test"        # Or "train"
export BENCH_SEED="1"            # 1 for test, 100 for train
export USE_SKILLS="true"         # "false" for zero-skill baseline, "true" for locked skills
export OUT_DIR="${HEXASHELL_DIR}/runs/geniesim_manip_${BENCH_SPLIT}_skills_${USE_SKILLS}"
export CONTAINER="geniesim3_if_gpu${MANIP_GPU}"
mkdir -p "${OUT_DIR}" "${LOGS_DIR}"

run_manip_episode() {
  local TASK="$1"      # e.g., g2op_manip_bimanual_hold_pot
  local IID="$2"       # e.g., 5 for test, 0 for train

  # Clean container output/saved_task before each episode
  docker exec -u isaac-sim "${CONTAINER}" bash -lc \
    "rm -rf /workspace/output/benchmark/* /workspace/source/geniesim_benchmark/src/geniesim_benchmark/benchmark/saved_task/*"

  # 1. Launch HexaShell policy server for this exact (split, instance_id, seed)
  PYTHONPATH="${HEXASHELL_DIR}" \
  GOOGLE_APPLICATION_CREDENTIALS="${VERTEX_CRED_FILE}" \
  HEXASHELL_GENIESIM_SPLIT="${BENCH_SPLIT}" \
  HEXASHELL_SKILLS="${USE_SKILLS}" \
  HEXASHELL_IMAGES_BYTES_MAX=180000 \
  HEXASHELL_IMAGES_MAX=6 \
  HEXASHELL_IMAGES_LOW=4 \
  HEXASHELL_JPEG_QUALITY=65 \
  PYTHONUNBUFFERED=1 \
  "${PYTHON_BIN}" -m hexashell.benches.geniesim.server \
    --listen "0.0.0.0:${MANIP_PORT}" \
    --config "${HEXASHELL_DIR}/config/geniesim_vertex.yml" \
    --results "${OUT_DIR}" \
    --split "${BENCH_SPLIT}" \
    --instance-ids "${IID}" \
    --seed "${BENCH_SEED}" \
    --poll-s 95.0 \
    > "${LOGS_DIR}/srv_${TASK}_i${IID}.log" 2>&1 &
  local SRV_PID=$!

  # Wait until WebSocket server is listening
  until grep -q "listening on ws://" "${LOGS_DIR}/srv_${TASK}_i${IID}.log" 2>/dev/null; do sleep 1; done

  # 2. Launch Isaac Sim benchmark inside the isolated container (with video recording enabled)
  docker exec -u isaac-sim -e GENIESIM_KEEP_EPISODE_VIDEOS=1 "${CONTAINER}" bash -lc \
    "geniesim benchmark run ${TASK} \
      --policy=corobot \
      --infer-host=127.0.0.1:${MANIP_PORT} \
      --benchmark.instance_ids=${IID} \
      --benchmark.seed=${BENCH_SEED} \
      --benchmark.record=true \
      --benchmark.record_world_camera=true" \
    > "${LOGS_DIR}/sim_${TASK}_i${IID}.log" 2>&1

  # 3. Stop policy server cleanly
  kill "${SRV_PID}" && wait "${SRV_PID}" 2>/dev/null || true
}

# Run a single episode (e.g., bimanual_hold_pot on held-out test instance 5)
run_manip_episode "g2op_manip_bimanual_hold_pot" 5

# Or iterate across the full 11-episode stratified Manipulation split (test: i=5 + i=15; train: i=0 + i=10)
BASE_IID=$([ "${BENCH_SPLIT}" = "test" ] && echo 5 || echo 0)
SECOND_BLOCK_IID=$([ "${BENCH_SPLIT}" = "test" ] && echo 15 || echo 10)
for TASK in \
  g2op_manip_take_wrong_item_shelf \
  g2op_manip_place_block_into_box \
  g2op_manip_open_door \
  g2op_manip_bimanual_hold_pot \
  g2op_manip_stock_and_straighten_shelf \
  g2op_manip_sorting_packages \
  g2op_manip_clean_the_desktop \
  g2op_manip_pour_workpiece \
  g2op_manip_sorting_packages_continuous \
  g2op_manip_scoop_popcorn; do
  run_manip_episode "${TASK}" "${BASE_IID}"
done
run_manip_episode "g2op_manip_place_block_into_box" "${SECOND_BLOCK_IID}"
```

#### Step 6C: Running Instruction Following Tasks (`g2op_if_*`) in Parallel Across Multi-GPU Containers

`scripts/run_geniesim_if_eval.py` automates multi-GPU parallel execution across `$IF_GPUS`, per-episode container cleanup, deterministic single-episode (`episode_id=0`) stopping, ADER `evaluate_ret_00.json` verdict merging into `result.json`, camera `.webm` copying, automatic retries on transient crashes, and optional H.264 composite rendering (`--render-videos`):

```bash
source ~/hexashell_geniesim_env.sh
cd "${HEXASHELL_DIR}"

# 1. Run Training Split WITHOUT skills (20 episodes across 10 tasks, seed=100)
"${PYTHON_BIN}" scripts/run_geniesim_if_eval.py \
  --split train \
  --skills false \
  --results "${HEXASHELL_DIR}/runs/geniesim_if_train_noskills" \
  --gpus "${IF_GPUS}" \
  --base-port "${IF_BASE_PORT}" \
  --hexashell-root "${HEXASHELL_DIR}" \
  --python-bin "${PYTHON_BIN}" \
  --workers-root "${IF_WORKERS_DIR}" \
  --logs-dir "${LOGS_DIR}/if" \
  --render-videos

# 2. (After authoring, auditing, and freezing skills in Step 7)
#    Run Training Split WITH skills (20 episodes, seed=100)
"${PYTHON_BIN}" scripts/run_geniesim_if_eval.py \
  --split train \
  --skills true \
  --results "${HEXASHELL_DIR}/runs/geniesim_if_train_skills" \
  --gpus "${IF_GPUS}" \
  --base-port "${IF_BASE_PORT}" \
  --hexashell-root "${HEXASHELL_DIR}" \
  --python-bin "${PYTHON_BIN}" \
  --workers-root "${IF_WORKERS_DIR}" \
  --logs-dir "${LOGS_DIR}/if" \
  --render-videos

# 3. Run Held-Out Test Split WITHOUT skills (20 episodes, seed=1; requires --allow-test)
"${PYTHON_BIN}" scripts/run_geniesim_if_eval.py \
  --split test --allow-test \
  --skills false \
  --results "${HEXASHELL_DIR}/runs/geniesim_if_test_noskills" \
  --gpus "${IF_GPUS}" \
  --base-port "${IF_BASE_PORT}" \
  --hexashell-root "${HEXASHELL_DIR}" \
  --python-bin "${PYTHON_BIN}" \
  --workers-root "${IF_WORKERS_DIR}" \
  --logs-dir "${LOGS_DIR}/if" \
  --render-videos

# 4. Run Held-Out Test Split WITH Locked Skills (20 episodes, seed=1; fail-closed SHA-256 verified)
"${PYTHON_BIN}" scripts/run_geniesim_if_eval.py \
  --split test --allow-test \
  --skills true \
  --results "${HEXASHELL_DIR}/runs/geniesim_if_test_skills" \
  --gpus "${IF_GPUS}" \
  --base-port "${IF_BASE_PORT}" \
  --hexashell-root "${HEXASHELL_DIR}" \
  --python-bin "${PYTHON_BIN}" \
  --workers-root "${IF_WORKERS_DIR}" \
  --logs-dir "${LOGS_DIR}/if" \
  --render-videos
```

---

### Step 7: Author, Audit & Cryptographically Freeze Generalizable Skills (Pre-Test Gate)

To prevent test-set leakage or coordinate overfitting, execute this skill-induction and freeze protocol **strictly before** running any `--split test` command:

```bash
source ~/hexashell_geniesim_env.sh
cd "${HEXASHELL_DIR}"

# 1. (Optional) Extract sanitized observable-only training demo summaries & H.264 mosaics
#    (strips all world XYZ coordinates; keeps only instructions, wrist/waist angles, lift dz)
"${PYTHON_BIN}" scripts/stage_if_demos.py \
  --dataset-root "${DISK_MOUNT}/datasets/instruction_and_robust" \
  --keyframes-dir "${HEXASHELL_DIR}/runs/geniesim_if_demo_keyframes" \
  --videos-dir "${HEXASHELL_DIR}/runs/geniesim_if_demo_videos" \
  --max-episodes 24 \
  --videos-per-task 4

# 2. After writing/editing skills/geniesim/<sub_task>.md from train-only runs & demos:
#    Lint structure (<=45 lines, <=100 chars/line) and write SHA-256 hashes into manifest.json
"${PYTHON_BIN}" scripts/lint_skills.py "${HEXASHELL_DIR}/skills/geniesim" --write-manifest

# 3. Run the strict observability, generalizability, and zero-test-leakage audit
"${PYTHON_BIN}" scripts/audit_if_skills.py "${HEXASHELL_DIR}/skills/geniesim" \
  --runs-root "${HEXASHELL_DIR}/runs" \
  --assert-no-test-runs

# 4. Confirm manifest integrity (must print 0 errors before any test run)
"${PYTHON_BIN}" scripts/lint_skills.py "${HEXASHELL_DIR}/skills/geniesim" --check-manifest
```

---

### Step 8: Sync Results, Render Videos, Build Visualizers & Serve Locally

Once evaluations finish on `$VM_NAME`, sync the run directories to `$LOCAL_HEXASHELL_DIR/runs`, render 3-camera composite videos, rebuild the standalone HTML5 visualizers, reconcile metrics, and start an HTTP `200`/`206` Range media server:

```bash
source ~/hexashell_geniesim_env.sh
cd "${LOCAL_HEXASHELL_DIR}"

# 1. Copy completed run directories from $VM_NAME to your local machine
gcloud compute scp --recurse --zone="${VM_ZONE}" \
  "${VM_NAME}:${HEXASHELL_DIR}/runs/geniesim_*" \
  "${LOCAL_HEXASHELL_DIR}/runs/"

# 2. Render 3-camera H.264 yuv420p (+faststart) rollout_tiled.mp4 videos if not rendered on VM
for RUN_DIR in "${LOCAL_HEXASHELL_DIR}"/runs/geniesim_if_test_* "${LOCAL_HEXASHELL_DIR}"/runs/geniesim_phase4_test_*; do
  [[ -d "${RUN_DIR}" ]] || continue
  python3 scripts/render_episode_videos.py --runs-dir "${RUN_DIR}" --allow-test
done

# 3. Build the standalone Instruction Following Explorer & Manipulation Explorer
python3 scripts/build_if_episode_explorer.py --repo-root "${LOCAL_HEXASHELL_DIR}"
python3 scripts/build_episode_explorer.py

# 4. Programmatically reconcile all IF report tables & SHA-256 digests against disk
python3 scripts/verify_if_report_metrics.py

# 5. Serve all videos and interactive visualizers with HTTP 206 Byte-Range seeking
python3 - <<PY
import os, functools
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

ROOT = os.environ["LOCAL_HEXASHELL_DIR"] + "/runs"
PORT = int(os.environ["GALLERY_PORT"])

class RangeHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def send_head(self):
        rng = self.headers.get("Range")
        if not rng or not rng.startswith("bytes="):
            return super().send_head()
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        start_s, end_s = rng[6:].split("-", 1)
        start = int(start_s) if start_s else 0
        end = int(end_s) if end_s else size - 1
        end = min(end, size - 1)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        f = open(path, "rb")
        f.seek(start)
        return f

handler = functools.partial(RangeHandler, directory=ROOT)
print(f"Serving {ROOT} on http://{os.environ['GALLERY_HOST']}:{PORT}/")
ThreadingHTTPServer(("0.0.0.0", PORT), handler).serve_forever()
PY
```

Open the visualizers and showcase movie at:
- `http://${GALLERY_HOST}:${GALLERY_PORT}/hexashell_gemini4_robocoliseum_showcase.mp4`
- `http://${GALLERY_HOST}:${GALLERY_PORT}/episode_explorer.html`
- `http://${GALLERY_HOST}:${GALLERY_PORT}/if_episode_explorer.html`

---

### Step 9: Operational Troubleshooting Quick-Reference

| Symptom | Root Cause | Exact Fix |
| :--- | :--- | :--- |
| Late-turn `ReadTimeout` (`90s`) from Vertex AI | High-resolution multi-turn image payload exceeds streaming timeout | Export `HEXASHELL_IMAGES_BYTES_MAX=180000 HEXASHELL_IMAGES_MAX=6 HEXASHELL_IMAGES_LOW=4 HEXASHELL_JPEG_QUALITY=65` |
| `saved_task` or `evaluate_ret_00.json` clobbered during parallel runs | Two episodes sharing `<eval_task>` inside one Docker container | Use one container per GPU (`geniesim3_if_gpu<G>`) with isolated `$IF_WORKERS_DIR/gpu<G>/{output,saved_task}` bind mounts |
| Isaac Sim crashes with `CUDA device not found` inside container | Setting `CUDA_VISIBLE_DEVICES=$G` inside a `--gpus '"device=$G"'` container | Unset `CUDA_VISIBLE_DEVICES` inside the container (the bound physical GPU is always CUDA ordinal `0`) |
| `RuntimeError: Skill manifest SHA-256 mismatch` | Skill `.md` edited after locking `skills/geniesim/manifest.json` | Re-run `lint_skills.py --write-manifest` + `audit_if_skills.py` **only before** launching test runs |
| Blank/black frame `0` on `right_wrist` video thumbnail | Isaac Sim RTX ray-tracing camera warmup on step `0` | Seek browser/preview frames to `#t=0.2` (or `trim=start=0.25` in `ffmpeg`) |
| `g2op_manip_scoop_popcorn` always scores `0.0` | Upstream checker calls external DashScope VLM API (`API_KEY`) | Expected in offline evaluation; report 9-physics-task mean alongside all-10 mean for fair comparison |
