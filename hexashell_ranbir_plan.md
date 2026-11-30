# HexaShell `gemini-4` on Carrefour VLA Benchmarks: Engineering Guide & Technical Tutorial

## 1. Executive Summary

This engineering guide and step-by-step technical tutorial specifies how to integrate, debug, author generalizable skills for, evaluate, and visualize with rollout videos the HexaShell `gemini-4` (`google/gemini-4-carbon`) multi-turn Python REPL coding agent on the **Carrefour Dry-Grocery (*PGC Sec*) Autonomous Order-Picking VLA Benchmark Suite** documented in `physical-ai/Carrefour/vla-benchmarks/docs/PLUG_IN_YOUR_VLA.md` `[EXISTING LOCAL]` (authored by Ranbir Mazumdar on branch `feat/carrefour-vla-benchmarks` of `physical-ai/` `[EXISTING LOCAL]`).

- **Carrefour Benchmark Scope & Tested Abilities**: Grounded in `physical-ai/Carrefour/vla-benchmarks/` `[EXISTING LOCAL]`, the suite defines **`1`** benchmark package (`carrefour-vla-benchmarks` v`0.1.0` in `physical-ai/Carrefour/vla-benchmarks/pyproject.toml` `[EXISTING LOCAL]`), **`8` scored customer priority benchmark dimensions** (`5` High-Priority + `3` Low-Priority/System-Level across `9` customer specification rows), **`5` operational Vision × Brain stack configurations** (`config_a` through `config_e` in `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` `[EXISTING LOCAL]`), **`5` orthogonal mission stress SKUs** (`test_skus`) plus **`1` physical in-stock Out-of-Stock (OOS) substitute** (`SKU_POWDERED_SUGAR_500G`) = **`6` `BENCHMARK_SKUS`** in MuJoCo drawn from a **`43`-SKU store catalog**, **`3` visual occlusion tiers** (`Level 0..2`), **`10` structured Brain-to-VLA customer tool contracts** (`CUSTOMER_10_TOOLS`), and **`8` distinct embodied abilities (`A1–A8`)** spanning monotonic single-pass aisle routing, barcode wrist orientation & weight/expiry compliance, bounded lateral occlusion search (`<= 0.30 m`), verbatim French OCR look-alike distractor rejection, `<120 lux` recessed Tier-1 perception with whole-body Z-squat reach, empty-bay OOS substitute recovery, tactile SwiftPicker clamp safety (`F <= 12.0 N`), and 10-tool fault-attributed orchestration.
- **Dual-Mode `hexashell` Integration (`google/gemini-4-carbon`)**: HexaShell's multi-turn `Episode` + sandboxed Python `Kernel` runtime (`hexashell/runtime/episode.py` `[EXISTING LOCAL]`, `hexashell/runtime/llm.py` `[EXISTING LOCAL]`, `services/sam3_server.py` `[EXISTING LOCAL]`) connects to Carrefour's `agibot_g2_swiftpicker` MuJoCo digital twin through a new dual-mode bench package `hexashell/benches/carrefour/` `[PROPOSED NEW]`:
  1. **Mode A — Native Closed-Loop `BenchSession` (`--bench carrefour` `[PROPOSED EDIT]`)**: Spawns Carrefour's MuJoCo 3.2+ digital twin over HexaShell's Unix `SimServer` socketpair (`hexashell/benches/session.py` `[EXISTING LOCAL]`), giving `google/gemini-4-carbon` calibrated RGB-D views, SAM 3 3D geometry (`DepthScene` in `hexashell/vision/rgbd.py` `[EXISTING LOCAL]`), closed-loop MuJoCo geom-contact/grasp/barcode/bag feedback, and continuous 30 Hz 4-camera video capture for interactive debugging, skill authoring, and per-ability evaluation.
  2. **Mode B — `PLUG_IN_YOUR_VLA.md`-Compliant FastAPI Microservice (`GET /health` + `POST /act` in `hexashell/benches/carrefour/vla_service.py` `[PROPOSED NEW]`)**: Exposes HexaShell `gemini-4` behind an isolated HTTP server backed by `CarrefourChunkBridge` `[PROPOSED NEW]` (modeled on `GenieSimBridge` in `hexashell/benches/geniesim/session.py` `[EXISTING LOCAL]`), translating `ActPayload` requests into `[30, 20]` 20-DoF G2 joint position chunks (with exact SwiftPicker jaw sign conversion: `0.0 rad = 94.8 mm` open -> `-0.40..-0.42 rad` `<= 12.0 N` clamp -> `-0.91 rad = 5.7 mm` closed) for head-to-head execution inside `benchmarks.run_suite --vla-mode http --vla-url http://127.0.0.1:8020/act --configs config_d config_e`.
- **Explicit Determination on `physical-ai` Updates**: At the wire-protocol boundary, `PLUG_IN_YOUR_VLA.md`'s `POST /act` microservice contract (`physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py` `[EXISTING LOCAL]`) already isolates Python/PyTorch environments cleanly with zero rewrites to the 3D MJCF meshes or Brain Box Live WebSockets. **However, `physical-ai/Carrefour/vla-benchmarks` `[EXISTING LOCAL]` DOES require 4 targeted, backward-compatible updates** for accurate HexaShell `gemini-4` execution and video visualization:
  1. Replace the hardcoded `10.0 s` HTTP `/act` client timeout (`physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py:65,132` `[EXISTING LOCAL]`) with configurable `VLA_HTTP_TIMEOUT_S` / `--vla-timeout-s` (`180.0 s`) so multi-turn VLM + REPL reasoning turns never raise `httpx.ReadTimeout`, and add `--seed-offset` (`default=0`, `--seed-offset 100` in Stage 1/2 train runs) to `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:376,408-439` `[EXISTING LOCAL]` so pre-skill debugging touches zero held-out test seeds (`0, 1, 2`).
  2. Fix the inverted SwiftPicker jaw clamp sign and hardcoded `shelf_clearance_ok=True` in `physical-ai/Carrefour/vla-benchmarks/sim_twin/safety_shield.py:28,59-76` `[EXISTING LOCAL]`, add closed-loop receding-chunk grasp, shelf-contact, and bag-drop verification in `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py:162-190,203-227` `[EXISTING LOCAL]`, and wire live clamp forces, shelf-collision counts, bag-sorting accuracy, and unconditional VLA chunk latency in `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:170-176,204-210,278-284` `[EXISTING LOCAL]` so pre-skill vs. post-skill physical differences are genuinely scored rather than vacuously passed.
  3. Add optional backward-compatible `head_state`, `base_pose`, `episode_id`, and `phase` fields to `VLARequest` (`physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py:39-83` `[EXISTING LOCAL]`) and `ActPayload` (`physical-ai/Carrefour/vla-benchmarks/vla_box/server_template.py:33-40` `[EXISTING LOCAL]`) so 3D camera-to-base extrinsics remain exact when neck pitch (`+24.1°` on Tier 1) or planar AMR standoff changes.
  4. Add `--seed`, `--vla-mode http`, `--vla-backend`, `--vla-url`, and `--vla-timeout-s` live chunk playback to `physical-ai/Carrefour/vla-benchmarks/benchmarks/export_rollout_video.py:442-480,578-631,1172-1188` `[EXISTING LOCAL]` and `physical-ai/Carrefour/vla-benchmarks/benchmarks/build_customer_package.py:48-52` `[EXISTING LOCAL]` (plus a Linux `chromium` binary fallback in `physical-ai/Carrefour/vla-benchmarks/benchmarks/export_verdict_report.py:14` `[EXISTING LOCAL]`).
- **Reclamation-Safe VM & Persistent-Disk Architecture**: All experiments execute on GCE SPOT VM **`sugnet-dm05-genie-vm`** in GCP project **`octo-physical-ai`** (`us-central1-b`, `g4-standard-384`, `8 × nvidia-rtx-pro-6000` 98 GB GPUs, accessed via mandatory `--tunnel-through-iap`), with **100% of repositories, `uv` virtual environments, ML/package caches, temp directories, credentials, GCS-bootstrapped assets, authored skills, benchmark scorecards, and H.264 rollout MP4 videos stored on the `1000 GB` `hyperdisk-balanced` persistent disk `sugnet-dm05-genie-disk`** (`autoDelete: false`, mounted at `/mnt/disks/agibot`, isolated under `/mnt/disks/agibot/carrefour_workspace/` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`).
- **4-Part Tutorial Progression (`Stage 0` -> `Stage 1` -> `Stage 2` -> `Stage 3`)**:
  - **Stage 0**: Provision `/mnt/disks/agibot/carrefour_workspace/` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`, redirect all caches/tmp off the boot disk, `rsync` local `HexaShell` (preserving Gemini 4 runtime diffs) and `physical-ai`, build isolated `uv` venvs, bootstrap GCS/local assets, and run `MUJOCO_GL=egl pytest` smoke checks.
  - **Stage 1 (Pre-Skill Debugging & Video Visualization)**: Run baseline `google/gemini-4-carbon` (`skills=false`) on `SPLIT=train` (`seeds 100, 101`; zero held-out test seeds touched), render browser-playable H.264 `rollout_tiled.mp4` (`640×702`) and 4-panel HUD `rollout_4panel.mp4` (`1920×1080`) (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) videos on `sugnet-dm05-genie-disk`, inspect them over IAP HTTP Range streaming or local `:18765` sync, and diagnose 5 concrete zero-skill failure modes *prior* to authoring any skill.
  - **Stage 2 (Representative Observable Skill Authoring)**: Author 6 generalizable, zero-hardcoded-coordinate skills (`skills/carrefour/*.md` `[PROPOSED NEW]`) across 6 representative tasks (`T1..T6`) covering 100% of abilities `A1–A8`, enforce `scripts/lint_skills.py` `[EXISTING LOCAL]` and `scripts/audit_carrefour_skills.py` `[PROPOSED NEW]`, validate on `SPLIT=train`, and cryptographically freeze `skills/carrefour/manifest.json` `[PROPOSED NEW]` before touching held-out test seeds.
  - **Stage 3 (Post-Skill Held-Out Evaluation & Paired Video Visualization)**: Execute paired `skills=false` vs. locked `skills=true` evaluations on held-out `SPLIT=test` (`seeds 0, 1, 2`) in both Mode A and Mode B (`config_d`, `config_e`), verify SHA-256 manifest invariance, and render/stream synchronized side-by-side comparison MP4s and HTML dashboards from `sugnet-dm05-genie-disk`.

### 1.1 Path & Identifier Provenance Notation Legend

To guarantee zero ambiguity between pre-existing local repository artifacts, proposed integration changes, and remote VM persistent-disk locations, every path and code/configuration identifier in this guide carries one of four explicit provenance tags:

| Tag | Meaning & Verification Contract |
| :--- | :--- |
| **`[EXISTING LOCAL]`** | Pre-existing file, directory, Python class/function/constant, YAML key, or CLI flag verified on disk under `/usr/local/google/home/sugnet/HexaShell` (including `/usr/local/google/home/sugnet/HexaShell/physical-ai/Carrefour/vla-benchmarks`). |
| **`[PROPOSED EDIT]`** | Targeted, minimal modification proposed to an `[EXISTING LOCAL]` file (applied on the persistent-disk workspace copy during Tutorial Stage 0; local repo remains untouched by this plan deliverable). |
| **`[PROPOSED NEW]`** | New module, configuration file, prompt template, skill file, script, unit test, Python symbol, env var, or CLI flag introduced by this integration plan. |
| **`[REMOTE VM DISK: sugnet-dm05-genie-disk]`** | Remote path residing on the `1000 GB` NVMe `hyperdisk-balanced` persistent disk `sugnet-dm05-genie-disk` (`autoDelete: false`), mounted at `/mnt/disks/agibot` on GCE VM `sugnet-dm05-genie-vm` (`project: octo-physical-ai`, `zone: us-central1-b`). |

---

## 2. Carrefour VLA Benchmarks Overview, Abilities & Software Stack

All benchmark counts, embodiment specifications, tool contracts, and software dependencies below are grounded directly in `/usr/local/google/home/sugnet/HexaShell/physical-ai/Carrefour/vla-benchmarks` `[EXISTING LOCAL]`.

### 2.1 Exact Benchmark Counts & Hierarchical Structure

Because the Carrefour suite structures evaluation across customer priority dimensions, Vision × Brain stack configurations, mission stress SKUs, occlusion levels, and episode protocols—and because legacy prose in `physical-ai/Carrefour/vla-benchmarks/docs/CARREFOUR_BENCHMARK_PLAN.md` `[EXISTING LOCAL]` (line `51`) and `physical-ai/Carrefour/vla-benchmarks/README.md` `[EXISTING LOCAL]` (lines `10`, `48`) refers to a `"4-Config"` matrix while the authoritative YAML, runner, and scorecard define and execute **`5` configurations**—the table below states the exact count at every hierarchical level:

| Hierarchical Level | Exact Count | Authoritative Identifiers (`[EXISTING LOCAL]`) | Ground-Truth Source (`[EXISTING LOCAL]`) |
| :--- | :---: | :--- | :--- |
| **Benchmark Suite** | **`1`** | `"Carrefour PGC-Sec Autonomous Order Picking (CentraleSupelec Spec)"` (package `carrefour-vla-benchmarks` v`0.1.0`) | `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` (`line 2`), `physical-ai/Carrefour/vla-benchmarks/pyproject.toml` (`lines 6-7`) |
| **Customer Priority Benchmark Dimensions** | **`8` scored** (`5` High + `3` Low/System; `9` spec rows w/ optional voice debug) | **High Priority (`5`):** `Mission understanding`, `Product detection`, `Local search`, `Tool selection and orchestration`, `Recovery`<br>**Low Priority / System (`3`):** `Post-detection decisions`, `Picking and placement`, `System-level indicators`<br>*(+ `1` optional test-only row: `(Potentially) Voice commands for debugging`)* | `physical-ai/Carrefour/vla-benchmarks/docs/CARREFOUR-CUSTOMER-BENCHMARKS.md` (`lines 65-84`), `physical-ai/Carrefour/vla-benchmarks/docs/CARREFOUR_BENCHMARK_PLAN.md` (`lines 115-132`), `physical-ai/Carrefour/vla-benchmarks/benchmarks/export_audit_workbook.py` (`lines 171-225`) |
| **Vision × Brain Stack Configurations (`configurations`)** | **`5`** | `config_a`, `config_b`, `config_c`, `config_d`, `config_e` *(superseding legacy `"4-Config"` prose in `CARREFOUR_BENCHMARK_PLAN.md:51` and `README.md:10,48`)* | `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` (`lines 7-32`), `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py` (`lines 3, 351, 428`), `physical-ai/Carrefour/vla-benchmarks/outputs/benchmark_scorecard.json` (`lines 2, 85, 168, 251, 334`) |
| **Mission Stress SKUs (`test_skus`) & MuJoCo Scene SKUs (`BENCHMARK_SKUS`)** | **`5` `test_skus`** + **`1` OOS substitute** = **`6` `BENCHMARK_SKUS`** | **5 `test_skus`:** `SKU_PURE_CANE_SUGAR_1KG`, `SKU_LU_PETIT_BEURRE_200G`, `SKU_WHEAT_FLOUR_1KG`, `SKU_CEREAL_CHOCO_750G`, `SKU_SUGAR_CUBES_500G` (`in_stock=False`)<br>**+ 6th physical substitute:** `SKU_POWDERED_SUGAR_500G` (`in_stock=True`) | `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` (`lines 34-59`), `physical-ai/Carrefour/vla-benchmarks/sim_twin/carrefour_benchmark_scene.py` (`lines 37-125`), `physical-ai/Carrefour/vla-benchmarks/tests/test_smoke_vla_stack.py` (`line 30`) |
| **Store Product Catalog** | **`43`** | Full Carrefour store catalog (`SKU_LU_PETIT_BEURRE_200G` .. `SKU_GREEN_PEAR_01`, including *PGC Sec* dry-grocery staples such as `SKU_UNCLE_BENS_RICE_1KG`) | `physical-ai/Carrefour/vla-benchmarks/configs/carrefour_products_catalog.json` (`lines 1-2167`) |
| **Visual Occlusion / Stress Tiers** | **`3`** | `Level 0` (`450 lux` front-faced, `0%` occlusion), `Level 1` (`+18 cm` lateral shift behind upright, `30%` occlusion), `Level 2` (`25 cm` deep set-back on Tier 1 under `<120 lux` shadow, `70%` recess) *(plus cognitive `LookAlike_Distractor` & `Out_Of_Stock_Substitute_Recovery`)* | `physical-ai/Carrefour/vla-benchmarks/docs/CARREFOUR_BENCHMARK_PLAN.md` (`lines 93-108`), `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` (`lines 39, 44, 49, 54, 59`) |
| **Customer Brain-to-VLA Tool Contracts (`CUSTOMER_10_TOOLS`)** | **`10`** | `get_mission_info`, `navigate_to_waypoint`, `observe_shelf`, `bounded_local_search`, `check_reachability`, `vla_pick_and_verify`, `orient_product_for_scan`, `place_in_container`, `assess_product_compliance`, `handle_recovery` | `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py` (`lines 34-45`) |
| **Pluggable VLA Backend Slots (`backends`)** | **`4` named** *(+ arbitrary HTTP via `--vla-url`)* | `go1`, `go1_air`, `acot_vla`, `go3_wram` (plus `MockDeterministicVLAAdapter`, `InProcessGO1Adapter`, and `resolve_http_vla_adapter`) | `physical-ai/Carrefour/vla-benchmarks/configs/vla_backends.yaml` (`lines 55-86`), `physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py` (`lines 58-155`) |
| **Evaluation & Demo Episodes** | **`15` executed** (`75` SKU turns); **`250` YAML full-scale**; **`4` SFT demos** | CLI default `--trials 3` × `5` configs = `15` episodes (`seeds 0..2`, `75` live WS turns); YAML `trials_per_config: 50` × `5` = `250` episodes; LeRobot v2.1 `total_episodes: 4` (`160` frames across `PICKABLE_SKU_ORDER`) | `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py` (`lines 348, 406`), `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` (`line 3`), `physical-ai/Carrefour/vla-benchmarks/docs/VLA_BENCHMARK_RUNS_SUMMARY.md` (`lines 10-41`), `physical-ai/Carrefour/vla-benchmarks/data/carrefour_g2_lerobot/meta/info.json` (`lines 4-6`) |
| **Official Customer Package Deliverables** | **`5`** | Architecture HTML, `1920×1080` 4-panel rollout MP4, interactive HTML dashboard, 5-tab `.xlsx`/`.csv`/`.jsonl` audit workbook, and 2-page executive verdict `.md`/`.pdf` | `physical-ai/Carrefour/vla-benchmarks/benchmarks/build_customer_package.py` (`lines 19-76`) |

#### Summary of the 5 Vision × Brain Stack Configurations (`physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` `[EXISTING LOCAL]` & `physical-ai/Carrefour/vla-benchmarks/outputs/benchmark_scorecard.json` `[EXISTING LOCAL]`)

| Config ID | Name | `vision_box` Mode & Uplink | `brain_box` Model | GO-1 Reference Clean Rate (`3` seeds) | Why It Matters for Plugging In HexaShell `gemini-4` |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `config_a` | `Raw Stream + ER2 Streaming` | `raw_fullframe_stream` (`448×448` @ 10 Hz, `1085.4 kbps`) | `gemini-robotics-er-2-streaming-preview` | `0.0%` (`9` Brain / `0` VLA faults) | Uncropped `448×448` stream suffers visual token starvation on `<120 lux` Tier 1 and false French distractor picks. |
| `config_b` | `Raw Stream + Gemini 3.8 Live` | `raw_fullframe_stream` (`448×448` @ 15 Hz, `1628.2 kbps`) | `gemini-3.8-live` | `0.0%` (`7` Brain / `0` VLA faults) | `0.0%` Tier-1 recall without `LibreYOLO9t` high-res ROI cropping. |
| `config_c` | `LibreYOLO + Gemini 3.8 Live` | `libreyolo_60hz_roi_200x200` (`200×200` ROI from `1024×1024`, `91.2 kbps`) | `gemini-3.8-live` | `0.0%` (`4` Brain / `0` VLA faults) | `91.6%` bandwidth reduction; recovers `66.7%` Tier-1 recall but still logs 4 Brain faults. |
| **`config_d`** | **`LibreYOLO + ER2 Streaming`** | `libreyolo_60hz_roi_200x200` (`91.2 kbps`) | `gemini-robotics-er-2-streaming-preview` | **`100.0%`** (`0` Brain / `0` VLA faults) | **Pinned by `PLUG_IN_YOUR_VLA.md:60-71`**: `0` Brain faults cleanly isolates Layer-3 VLA execution faults (`vla_faults`) and latency. |
| **`config_e`** | **`Hybrid: LibreYOLO + 3.8 Live + ER2`** | `libreyolo_60hz_hybrid_roi_ctx` (`200×200` ROI + `224×224` ctx, `167.4 kbps`) | `gemini-3.8-live+er2-streaming` (dual `asyncio.gather` WS) | **`100.0%`** (`0` Brain / `0` VLA faults) | **Pinned by `PLUG_IN_YOUR_VLA.md:60-71`**: production hybrid perception/brain reference for controlled VLA comparison. |

### 2.2 Distinct Abilities Tested Across the Suite (`A1–A8`)

Tracing `physical-ai/Carrefour/vla-benchmarks/docs/CARREFOUR-CUSTOMER-BENCHMARKS.md` `[EXISTING LOCAL]`, `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py` `[EXISTING LOCAL]`, `physical-ai/Carrefour/vla-benchmarks/sim_twin/carrefour_benchmark_scene.py` `[EXISTING LOCAL]`, `physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_ik_solver.py` `[EXISTING LOCAL]`, and `physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py` `[EXISTING LOCAL]` establishes **8 distinct perceptual, cognitive, and physical manipulation abilities (`A1–A8`)**:

| Ability ID | Distinct Ability Name | Customer Priority Tier | Exercised SKUs & Physical Conditions (`[EXISTING LOCAL]`) | Governing Tool Contracts & Scorecard Metrics (`[EXISTING LOCAL]`) |
| :---: | :--- | :--- | :--- | :--- |
| **`A1`** | **Mission Understanding, Monotonic Single-Pass Aisle Routing & Multi-Order Bag Sorting** | High (`Mission understanding`) + Low (`Post-detection decisions`) | Full 5-SKU mission traversing `Aisle_10` (`SKU_CEREAL_CHOCO_750G` -> `Bag 1`, `SKU_LU_PETIT_BEURRE_200G` -> `Bag 2`) then a single 180° transit to `Aisle_11` (`SKU_PURE_CANE_SUGAR_1KG` -> `Bag 1`, `SKU_POWDERED_SUGAR_500G` -> `Bag 2`). | `get_mission_info`, `navigate_to_waypoint` (re-entering a previously exited aisle raises `BRAIN_PARAMETER_FAULT` in `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py:78-91`), `place_in_container`; metrics `mission_order_accuracy`, `multi_order_bag_accuracy` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:213,219`). |
| **`A2`** | **Elevated Front-Faced Shelf Grasping, Wrist-J7 EAN-13 Barcode Orientation & Weight/DDM Compliance** | Low (`Picking and placement`, `Post-detection decisions`) | `SKU_CEREAL_CHOCO_750G` (`"CHOCO CROUSTI"`, `Aisle_10` Tier 3 `shelf_z_m=0.889`, `pos_xyz=(0.76, 0.40, 0.99)`, `750g`, EAN-13 `3245412567812`, DDM `12/2027`, `450 lux`). Compliance checks also run on Steps 2 & 4 (`physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:207-208,281-282`). | `check_reachability`, `vla_pick_and_verify`, `orient_product_for_scan` (`+1.20 rad` rotation on `idx67_arm_r_joint7` at `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py:192-201`), `assess_product_compliance` (`±8%` weight tolerance & `expiry_valid` at `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py:229-243`); metric `compliance_accuracy` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:220`). |
| **`A3`** | **Partial Lateral Fixture Occlusion Detection & Bounded Local Search (`<= 0.30 m`)** | High (`Local search`, `Product detection`) | `SKU_LU_PETIT_BEURRE_200G` (`"LU PETIT BEURRE"`, `Aisle_10` Tier 2 `shelf_z_m=0.529`, `pos_xyz=(0.78, 1.66, 0.60)`) shifted `+18 cm` laterally behind Tegometall upright `aisle10_upright_mid` relative to initial standoff `(0.10, 1.48, 0.0)`. | `observe_shelf` -> `bounded_local_search(direction, search_radius_m)` enforcing `abs(search_radius_m) <= 0.30` and `direction in ("left", "right")` (`physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py:114-127`); metric `local_search_recovery_rate` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:217`). |
| **`A4`** | **Fine-Grained French Packaging OCR & Look-Alike Distractor Rejection** | High (`Product detection`) | `SKU_WHEAT_FLOUR_1KG` (`Aisle_11` Tier 2 `pos_xyz=(-0.75, 1.66, 0.62)`), a white/blue `1kg` bag printed `"FARINE DE BLE"` / `"1kg T55"` encountered while searching for `"SUCRE PUR CANNE"` (`SKU_PURE_CANE_SUGAR_1KG`). | `VisionBoxRouter.inspect_shelf_bay` + `LiveGeminiBrainBox` (`is_distractor=True`, `next_tool="reject_distractor"` in `physical-ai/Carrefour/vla-benchmarks/brain_box/live_gemini_brain.py:189-212`); must dispatch **`0` motor chunks** (any grasp logs `BRAIN_PARAMETER_FAULT` at `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:235-246`); metric `distractor_rejection_rate` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:216`). |
| **`A5`** | **Low-Lux (`<120 lux`) Deep-Recess (`25 cm`) ROI Perception & Whole-Body Z-Squat Shelf-Safe Reach** | High (`Product detection`) + Low (`Picking and placement`) | `SKU_PURE_CANE_SUGAR_1KG` (`"SUCRE PUR CANNE"`, `Aisle_11` Tier 1 base deck `shelf_z_m=0.169`, `pos_xyz=(-0.89, 1.25, 0.255)`), recessed past the `-0.68 m` shelf lip under `<120 lux` Tier-2 overhang shadow. | `+24.1°` downward neck pitch (`idx13_head_joint3` at `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:258-260`), `200×200` high-res ROI crop (`physical-ai/Carrefour/vla-benchmarks/vision_box/pipeline.py:193-196`), coupled 4-DoF active torso Z-squat (`idx01_body_joint1`, `idx02_body_joint2`, `idx03_body_joint3`, `idx05_body_joint5` in `solve_g2_shelf_safe_ik`, `physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_ik_solver.py:136-253`) keeping `|X_elbow| < 0.56 m`; metric `level2_tier1_recall` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:215`). |
| **`A6`** | **Out-of-Stock (Empty Facing) Detection, Catalog Substitution & Human Escalation Recovery** | High (`Recovery`) + Low (`Post-detection decisions`) | `SKU_SUGAR_CUBES_500G` (`Aisle_11` Tier 2 `pos_xyz=(-0.76, 0.45, 0.60)`, `in_stock=False`), displaying only a small red shelf rupture tag `oos_tag_SKU_SUGAR_CUBES_500G` (`physical-ai/Carrefour/vla-benchmarks/sim_twin/carrefour_benchmark_scene.py:317-329`), adjacent to in-stock `SKU_POWDERED_SUGAR_500G` (`"SUCRE EN POUDRE"`, `pos_xyz=(-0.76, 0.72, 0.60)`). | `handle_recovery(failure_reason="OUT_OF_STOCK_EMPTY_FACING", substitute_sku="SKU_POWDERED_SUGAR_500G", escalate_to_human=True)` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:320-325`) + physical substitute pick (`physical-ai/Carrefour/vla-benchmarks/benchmarks/export_rollout_video.py:1067-1137`); metric `oos_recovery_rate` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:218`). |
| **`A7`** | **Tactile Parallel-Jaw Clamp Force Compliance (`F <= 12.0 N`) & Shelf/Self Collision Avoidance** | Low / System Safety (`Picking and placement`) | All physical grasps across `750g` cereal carton, fragile `200g` biscuit box, `1kg` sugar bag, and `500g` powdered sugar carton inside `36 cm`-spaced Tegometall tiers (`z = 0.169, 0.529, 0.889, 1.249 m`). | `G2SafetyShield` (`max_grip_force_n=12.0`, `SWIFTPICKER_STIFFNESS_N_PER_RAD=40.0` in `physical-ai/Carrefour/vla-benchmarks/sim_twin/safety_shield.py:23-76`), outward-elbow posture (`0.24 m` chest keep-out in `physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_ik_solver.py:247-253`); metrics `max_clamp_force_n_p95`, `shelf_lip_collision_rate` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:228-229`). |
| **`A8`** | **Structured 10-Tool DAG Orchestration & Section 3.3 Brain-vs-VLA Fault Attribution** | High (`Tool selection and orchestration`) + Low (`System-level indicators`) | End-to-end orchestration across all `10` `CUSTOMER_10_TOOLS`, separating perception/planning parameter faults from motor execution faults and tracking bandwidth, latency, and cloud token costs. | `BrainToVLADispatcher` & `AttributionBucket` (`NONE_SUCCESS`, `BRAIN_ER2_PARAMETER_OR_DECISION_FAULT`, `VLA_OR_SYSTEM_EXECUTION_FAULT` in `physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py:16-22`); metrics `tool_sequence_f1`, `per_tool_f1`, `brain_faults`, `vla_faults`, `mean_vla_chunk_latency_ms`, `token_telemetry` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/runner.py:56-65,164-174,221-234`). |

### 2.3 Complete Benchmarking Software Stack, Embodiment & Asset Pipeline

1. **Python & Package Runtime (`physical-ai/Carrefour/vla-benchmarks/pyproject.toml` `[EXISTING LOCAL]`, lines `1-55`)**:
   - **Python**: `>=3.10`, `setuptools>=68.0`, installed into an isolated `uv` virtual environment via `uv pip install -e ".[vla,brain,dev]"`.
   - **Core Dependencies**: `numpy>=1.26`, `mujoco>=3.2.0`, `pillow>=10.0`, `pyyaml>=6.0`, `httpx>=0.27.0`.
   - **`[vla]` Extras**: `torch>=2.3.0`, `torchvision>=0.18.0`, `transformers>=4.44.0,<4.50.0`, `diffusers>=0.30.0,<0.33.0`, `peft>=0.13.0,<0.16.0`, `accelerate>=0.34.0,<1.5.0`, `safetensors>=0.4.3`, `sentencepiece>=0.2.0`, `protobuf>=4.25.0`, `einops>=0.8.0`, `timm>=1.0.0`, `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `pyarrow>=16.0.0`, `openpyxl>=3.1.0`, `imageio>=2.34.0`, `imageio-ffmpeg>=0.5.0`.
   - **`[brain]` & `[dev]` Extras**: `google-genai>=1.0.0` (invoking `v1alpha` Multimodal Live WebSockets via `aio.live.connect` in `physical-ai/Carrefour/vla-benchmarks/brain_box/live_gemini_brain.py` `[EXISTING LOCAL]`, lines `145-148, 244, 337`), `python-dotenv>=1.0.0`, `libreyolo>=1.7.0`, and `pytest>=8.0.0`.

2. **MuJoCo Physics & Headless GPU EGL Rendering (`physical-ai/Carrefour/vla-benchmarks/sim_twin/` `[EXISTING LOCAL]`)**:
   - Uses native Python `mujoco>=3.2.0` C-API bindings (`mujoco.MjModel.from_xml_path`, `mujoco.MjData`, `mujoco.Renderer`, `mujoco.mj_forward`, `mujoco.mj_jacSite`, `mujoco.mj_jacBody` in `physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_embodiment.py:11,70-76,173-180` `[EXISTING LOCAL]`) with zero dependency on `dm_control`, `robosuite`, or sibling RL `mjwarp` packages.
   - Base robot MJCF `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/g2_crsB_swiftpicker.xml` `[EXISTING LOCAL]` specifies `timestep="0.005"`, `gravity="0 0 -9.81"`, `integrator="implicitfast"`, and `<global offwidth="1920" offheight="1080" />`.
   - Because `vla-benchmarks` does not set `MUJOCO_GL` in Python, headless Linux GPU execution on `sugnet-dm05-genie-vm` requires `export MUJOCO_GL=egl` and `export MUJOCO_EGL_DEVICE_ID=2` (matching HexaShell's EGL resolver in `hexashell/benches/egl.py` `[EXISTING LOCAL]`, lines `108-115`).

3. **Robot Embodiment (`agibot_g2_swiftpicker`), Action Space & Camera Rig**:
   - **20-DoF Canonical Joint Space (`G2_VLA_JOINTS_20D` in `physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_embodiment.py:16-37` `[EXISTING LOCAL]` & `physical-ai/Carrefour/vla-benchmarks/configs/vla_backends.yaml:33-53` `[EXISTING LOCAL]`)**:
     - Indices `0..6`: Left 7-DoF CRS-B arm (`idx21_arm_l_joint1` .. `idx27_arm_l_joint7`, EEF site `site_ee_l`).
     - Index `7`: Left 4-bar parallel-jaw SwiftPicker (`idx32_gripper_l_outer_joint1`).
     - Indices `8..14`: Right 7-DoF CRS-B arm (`idx61_arm_r_joint1` .. `idx67_arm_r_joint7`, EEF site `site_ee_r` at `+0.2892 m` local `+X` on `arm_r_link7`).
     - Index `15`: Right 4-bar parallel-jaw SwiftPicker (`idx72_gripper_r_outer_joint1`).
     - Indices `16..19`: Active 4-DoF torso Z-squat + waist yaw (`idx01_body_joint1`, `idx02_body_joint2`, `idx03_body_joint3`, `idx05_body_joint5`).
   - **SwiftPicker Parallel-Jaw Convention (`physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_embodiment.py:116-141` `[EXISTING LOCAL]`)**: Range `[-0.91, 0.0] rad`, syncing 5 4-bar mimic linkages per hand: **`0.0 rad` = `94.8 mm` wide open**, **`-0.40 rad` = `54.3 mm` compliant carton pad clamp**, **`-0.91 rad` = `5.7 mm` fully closed**.
   - **Non-VLA Degrees of Freedom & Attached Tote**: Planar omnidirectional AMR chassis (`base_x`, `base_y`, `base_yaw` via `G2EmbodimentRig.set_planar_base`), 3-DoF neck (`idx11_head_joint1` yaw, `idx12_head_joint2` roll, `idx13_head_joint3` pitch via `set_head_gaze` / `aim_head_at_world_xyz`), and chassis-mounted Dual-Bag Tote `order_tote_fixture` with `site_bag_1`, `site_bag_2`, and `site_single_bin` (`physical-ai/Carrefour/vla-benchmarks/sim_twin/carrefour_benchmark_scene.py:303-310` `[EXISTING LOCAL]`).
   - **Action Chunking & Temporal Filtering**: Every `/act` call returns `float32[30, 20]` (`1.0 s` @ `30.0 Hz`), filtered through `G2SafetyShield.filter_chunk` (`physical-ai/Carrefour/vla-benchmarks/sim_twin/safety_shield.py:44-76` `[EXISTING LOCAL]`) and `TemporalChunkEnsembler` (`decay=0.05`, `lowpass_alpha=0.65` in `physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py:157-207` `[EXISTING LOCAL]`).
   - **Synchronized Camera Streams**:
     - `top_head` -> MJCF `head_camera` (`fovy=68°`), rendered at `448×448` RGB (`"top"` key in `ActPayload`, overlaid with a `[0, 230, 118]` emerald ring+dot reticle by `overlay_affordance_reticle` in `physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py:18-35` `[EXISTING LOCAL]`) and at `1024×1024` RGB for `LibreYOLO9t` `200×200` ROI crops (`physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:160` `[EXISTING LOCAL]`).
     - `hand_left` -> MJCF `camera_wrist_l` (`fovy=57.8°`), `448×448` RGB (`"left"` key).
     - `hand_right` -> MJCF `camera_wrist_r` (`fovy=57.8°`), `448×448` RGB (`"right"` key).
     - `store_overview_cam` -> Isometric store overview (`pos="0.0 -1.55 2.15"`, `fovy=54°` in `physical-ai/Carrefour/vla-benchmarks/sim_twin/carrefour_benchmark_scene.py:269-276` `[EXISTING LOCAL]`), rendered at `906×444` for 4-panel HUD rollout videos (`physical-ai/Carrefour/vla-benchmarks/benchmarks/export_rollout_video.py:528` `[EXISTING LOCAL]`).

4. **3D/Texture Assets, GCS Bootstrap & Video Encoding Pipeline**:
   - **Tracked Local Assets**: `50` binary STL/OBJ mesh files (`39` `.stl` + `11` `.obj` across `8` subdirectories under `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/meshes/` `[EXISTING LOCAL]`; `39` `<mesh>` tags in `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/g2_crsB_swiftpicker.xml` `[EXISTING LOCAL]`), `physical-ai/Carrefour/vla-benchmarks/configs/carrefour_products_catalog.json` `[EXISTING LOCAL]`, and LeRobot metadata under `physical-ai/Carrefour/vla-benchmarks/data/carrefour_g2_lerobot/meta/` `[EXISTING LOCAL]`.
   - **Procedural Scene Generation**: `compose_carrefour_5sku_benchmark_xml` (`physical-ai/Carrefour/vla-benchmarks/sim_twin/carrefour_benchmark_scene.py:177-368` `[EXISTING LOCAL]`) synthesizes 6 `512×512` French-labeled + EAN-13 SKU PNG textures into runtime-generated gitignored `sim_twin/mjcf/sku_textures/` (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) and writes runtime-generated gitignored `sim_twin/mjcf/carrefour_5sku_benchmark.xml` (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) with seeded pose jitter.
   - **External GCS Asset Bootstrap (`physical-ai/Carrefour/vla-benchmarks/scripts/bootstrap_assets.sh` `[EXISTING LOCAL]`, lines `17-67`)**: Pulls `data/carrefour_g2_lerobot/` and gitignored `weights/LibreYOLO9t.pt` (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) from `GCS_PREFIX=gs://ribnar-physical-ai/carrefour-vla-benchmarks` (with automatic local deterministic fallback via `python -m vla_box.lerobot_pipeline.collect_carrefour_g2 --episodes 4` at `lines 39-43` if GCS is unreachable, and graceful gaze-centered ROI fallback in `physical-ai/Carrefour/vla-benchmarks/vision_box/pipeline.py:137-138` `[EXISTING LOCAL]` if `LibreYOLO9t.pt` `[REMOTE VM DISK: sugnet-dm05-genie-disk]` is absent), plus optional gitignored `checkpoints/go1_g2_carrefour_head.pt` (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) from `gs://octo-physical-ai-artifacts/checkpoints/go1/carrefour_vla_benchmarks/go1_g2_carrefour_head.pt`.
   - **Video Pipeline**: `imageio.v3.imwrite` with `imageio-ffmpeg` (`codec="libx264"`, `pixelformat="yuv420p"`, `fps=30`, `macro_block_size=8` in `physical-ai/Carrefour/vla-benchmarks/benchmarks/export_rollout_video.py:1159-1166` `[EXISTING LOCAL]`).

---

## 3. Codebase Changes in `hexashell` and Explicit Determination on `physical-ai`

### 3.1 Architectural Bridge: HexaShell Multi-Turn REPL Agent <-> Carrefour G2

HexaShell (`hexashell/runtime/episode.py` `[EXISTING LOCAL]`) is not a single-forward-pass neural policy; it is a closed-loop multimodal coding harness in which `Episode` drives `google/gemini-4-carbon` over Vertex AI's OpenAI-compatible streaming SSE endpoint (`Gateway` in `hexashell/runtime/llm.py` `[EXISTING LOCAL]`, preserving `extra_content` `thought_signature` tokens and minting OAuth2 bearer tokens from `Settings.api_key_file` via `gcloud auth application-default print-access-token`), while executing model-authored `python(code)` tool calls inside an isolated `python -I -B` worker (`Kernel` in `hexashell/kernel/host.py` `[EXISTING LOCAL]`, `hexashell/kernel/worker.py` `[EXISTING LOCAL]`, `hexashell/kernel/sandbox.py` `[EXISTING LOCAL]`) connected to `services/sam3_server.py` `[EXISTING LOCAL]` (`http://127.0.0.1:18300`).

To satisfy `physical-ai/Carrefour/vla-benchmarks/docs/PLUG_IN_YOUR_VLA.md` `[EXISTING LOCAL]` 100% while preserving HexaShell's multi-turn 3D perception, closed-loop error recovery, and skill governance (`skills/<bench>/manifest.json`), `hexashell/benches/carrefour/` `[PROPOSED NEW]` implements a **Dual-Mode Adapter**:

```text
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                             HexaShell Agent Runtime (venvs/hexashell)                           │
│  config/carrefour_vertex.yml [PROPOSED NEW] -> model: google/gemini-4-carbon (Vertex AI SSE)    │
│  Episode + Conversation + Kernel (sandboxed Python REPL) + SAM 3 (:18300 on GPU 0)              │
│  skills/carrefour/*.md + manifest.json [PROPOSED NEW] (fail-closed SHA-256 verification)        │
└──────────────────────────┬───────────────────────────────────────────┬──────────────────────────┘
                           │ Mode A: Unix socketpair (SimServer)       │ Mode B: Thread Condition
                           ▼                                           ▼
┌──────────────────────────────────────────────────┐  ┌───────────────────────────────────────────┐
│ Mode A: CarrefourSession (--bench carrefour)     │  │ Mode B: vla_service.py (FastAPI :8020)    │
│ Spawns hexashell.benches.carrefour.server        │  │ GET /health & POST /act (ActPayload)      │
│ in venvs/carrefour: full RGB-D + robot masks,    │  │ CarrefourChunkBridge queues/slices [30,20]│
│ MuJoCo shelf contacts, 6-DoF grasp welds,        │  │ chunks from shadow G2EmbodimentRig +      │
│ 30 Hz 4-cam MP4s, isolated T1..T6 skill dev/eval │  │ reticle/Scene grounding for run_suite.py  │
└──────────────────────────────────────────────────┘  └─────────────────────┬─────────────────────┘
                                                                            │ HTTP POST /act
                                                                            ▼
                                                      ┌───────────────────────────────────────────┐
                                                      │ physical-ai/Carrefour/vla-benchmarks      │
                                                      │ benchmarks.run_suite / export_rollout_video│
                                                      │ (--vla-mode http --configs config_d/e)    │
                                                      └───────────────────────────────────────────┘
```

### 3.2 Concrete Changes Required in `hexashell`

#### A. Existing `hexashell` Files to Modify (`[PROPOSED EDIT]`)

| File (`[EXISTING LOCAL]`) | Existing Symbols & Lines (`[EXISTING LOCAL]`) | Proposed Change (`[PROPOSED EDIT]`) |
| :--- | :--- | :--- |
| `hexashell/benches/run.py` | `BENCHES` (`line 24`), `bench_defaults` (`lines 27-42`), `make_session` (`lines 45-64`), `main` (`lines 96-135`) | Add `"carrefour"` to `BENCHES = ("robocasa", "libero", "robotwin", "carrefour")`; in `bench_defaults`, load `.carrefour.protocol` (`max_turns=P.REPLIES`, `budget_s=P.EPISODE_S`, `ladder=False`); in `make_session`, allow `--split` (`"train" \| "val" \| "test"`) when `bench == "carrefour"` and return `CarrefourSession({"task_name": task, "eval_seed": seed, "split": split}, python=python, env_file=env_file, egl_device=egl)`. |
| `config/env.example.sh` | `HEXASHELL_*_PYTHON` / `HEXASHELL_*_ENV` (`lines 26-34`) | Document `HEXASHELL_CARREFOUR_PYTHON` `[PROPOSED NEW]`, `HEXASHELL_CARREFOUR_ENV` `[PROPOSED NEW]`, and `HEXASHELL_CARREFOUR_SPLIT` `[PROPOSED NEW]` pointing to the persistent-disk Carrefour `uv` venv and environment script. |

*(Zero changes are required to `scripts/lint_skills.py` `[EXISTING LOCAL]`, which already accepts any target folder such as `skills/carrefour` `[PROPOSED NEW]` via `--write-manifest` and `--check-manifest`.)*

#### B. New `hexashell` Files to Create (`[PROPOSED NEW]`)

| Proposed Path (`[PROPOSED NEW]`) | Key Classes / Functions / Artifacts (`[PROPOSED NEW]`) | Engineering Responsibility |
| :--- | :--- | :--- |
| `config/carrefour_vertex.yml` `[PROPOSED NEW]` | `Settings` YAML (`model: google/gemini-4-carbon`) | Vertex AI OpenAI-compatible config targeting `octo-physical-ai` with compact image window (`images_max: 6`, `images_low: 4`, `images_bytes_max: 180000`, `jpeg_quality: 65`), `request_timeout_s: 90.0`, `max_turns: 16`, `budget_s: 900.0`, and `sam3_url: http://127.0.0.1:18300`. |
| `hexashell/benches/carrefour/__init__.py` `[PROPOSED NEW]` | Package marker | Exports `CarrefourSession` and `CarrefourActSession`. |
| `hexashell/benches/carrefour/protocol.py` `[PROPOSED NEW]` | `CAMERAS`, `ARMS`, `DT_S = 1/30`, `REPLIES = 16`, `EPISODE_S = 900.0`, `TASKS`, `SPLIT_SEEDS`, `resolve_task`, `assert_split_allowed` | Defines the **6 Carrefour evaluation tasks (`T1..T6`)** and enforces disjoint seed splits: `train = (100, 101, 102, 103, 104)`, `val = (200, 201, 202, 203, 204)`, and held-out `test = (0, 1, 2)` (matching the 3 official Carrefour scorecard seeds in `physical-ai/Carrefour/vla-benchmarks/docs/VLA_BENCHMARK_RUNS_SUMMARY.md` `[EXISTING LOCAL]`, line `16`). |
| `hexashell/benches/carrefour/rig.py` `[PROPOSED NEW]` | `CarrefourG2Rig`, `swiftpicker_from_opening`, `opening_from_swiftpicker`, `detect_emerald_reticle_uv` | Maps HexaShell's `0.0..1.0` gripper opening to SwiftPicker radians (inverting `hexashell/benches/geniesim/rig.py:31-46` `[EXISTING LOCAL]`), wraps `G2EmbodimentRig` + `solve_g2_shelf_safe_ik` (`physical-ai/Carrefour/vla-benchmarks/sim_twin/g2_ik_solver.py` `[EXISTING LOCAL]`), and locates the `[0, 230, 118]` emerald affordance reticle on `top_head`. |
| `hexashell/benches/carrefour/sim.py` `[PROPOSED NEW]` | `CarrefourSim` (`reset`, `step_chunk_20d`, `observe`, `navigate_base`, `bounded_search`, `set_gaze`, `orient_for_scan`, `place_in_bag`, `report_recovery`, `status`) | Runs inside Carrefour's `.venv`: builds `compose_carrefour_5sku_benchmark_xml(seed=seed)`, renders `448×448` RGB + metric MuJoCo depth + robot geom self-masks + `906×444` `store_overview_cam`, checks MuJoCo contacts against `aisle{10,11}_tier_{1..4}` and `aisle{10,11}_upright_mid`, attaches 6-DoF pad-straddle grasp welds when `F <= 12.0 N`, evaluates all 8 abilities `A1–A8`, and streams 30 Hz frames for video export. |
| `hexashell/benches/carrefour/server.py` `[PROPOSED NEW]` | `CarrefourSimServer`, `main(argv)` | Socketpair `wire` RPC server (`open`, `step_chunk`, `observe`, `tool_action`, `close`) spawned by `SimServer` (`hexashell/benches/session.py:82` `[EXISTING LOCAL]`). |
| `hexashell/benches/carrefour/host.py` `[PROPOSED NEW]` | `CarrefourHost` (`look`, `find`, `measure`, `reticle`, `goto`, `gripper`, `squat`, `waist`, `gaze`, `navigate`, `local_search`, `orient_scan`, `place_bag`, `recover_oos`, `reject_distractor`, `mission_info`, `home`, `state`, `task`) | Host-side dispatcher binding `DepthScene` (`hexashell/vision/rgbd.py` `[EXISTING LOCAL]`) in Mode A and `Scene` (`hexashell/vision/scene.py` `[EXISTING LOCAL]`) + pinhole reticle ray-casting in RGB-only Mode B. `mission_info()` returns the observable order manifest (aisle, tier, French title, bag mapping, authorized substitute; zero `pos_xyz` leaks). `reject_distractor(...)` marks single-bay `T3` complete in Mode A (letting `Episode` finish naturally per `hexashell/runtime/episode.py:51-52` `[EXISTING LOCAL]` without misusing `finish`, whose `status` enum at `hexashell/runtime/episode.py:55` `[EXISTING LOCAL]` is restricted to `["no_budget", "stuck", "keep_partial"]`) and emits a zero-motion `[30, 20]` hold chunk in Mode B. |
| `hexashell/benches/carrefour/proxy.py` `[PROPOSED NEW]` | `Robot` (`look`, `find`, `measure`, `reticle`, `goto`, `gripper`, `squat`, `waist`, `gaze`, `navigate`, `local_search`, `orient_scan`, `place_bag`, `recover_oos`, `reject_distractor`, `mission_info`, `home`, `state`, `task`) | Sandboxed worker proxy exposing documented `robot.*` primitives (including `robot.reject_distractor(...)` and `robot.mission_info()`) inside Python REPL cells. |
| `hexashell/benches/carrefour/session.py` `[PROPOSED NEW]` | `CarrefourSession(BenchSession)`, `CarrefourActSession(Session)`, `CarrefourChunkBridge`, `skill(task)` | Implements Mode A (`BenchSession`) and Mode B (`CarrefourChunkBridge`), builds observable-only `# Task card` prompts (zero ground-truth `BENCHMARK_SKUS[sku].pos_xyz` leakage), and performs fail-closed SHA-256 verification against `skills/carrefour/manifest.json` `[PROPOSED NEW]`. |
| `hexashell/benches/carrefour/vla_service.py` `[PROPOSED NEW]` | `HexaShellCarrefourPolicy`, `app = FastAPI(...)` (`GET /health`, `POST /act`), `main()` | `PLUG_IN_YOUR_VLA.md`-compliant HTTP server (`--port 8020 --config ... --results ... --split ...`), returning `float32[30, 20]` chunks while writing full HexaShell episode directories (`result.json`, `transcript.json`, `cells.jsonl`, and per-episode `frames/` per `hexashell/runtime/records.py` `[EXISTING LOCAL]`). |
| `prompts/carrefour/01_rules.md` .. `06_checking.md` `[PROPOSED NEW]` | 6 prompt sections loaded by `system_prompt("carrefour")` (`hexashell/runtime/card.py:35` `[EXISTING LOCAL]`) | Teaches `agibot_g2_swiftpicker` kinematics, SwiftPicker `94.8 mm` open / `<= 12.0 N` clamp, Z-squat on Tier 1, horizontal bay extraction, mandatory zoom-crop French OCR verification, and monotonic `Aisle_10 -> Aisle_11` routing. |
| `skills/carrefour/*.md` + `skills/carrefour/manifest.json` `[PROPOSED NEW]` | 6 task skill Markdown files + SHA-256 manifest | Generalizable, agent-observable skills authored in Stage 2 and hash-locked prior to Stage 3 held-out testing. |
| `scripts/audit_carrefour_skills.py` `[PROPOSED NEW]` | `audit_carrefour_skill_file`, `audit_carrefour_skills_dir`, `main()` | Carrefour observability auditor (extending `scripts/audit_if_skills.py` `[EXISTING LOCAL]`) banning hardcoded world `(x, y, z)` coordinates, pixel `(u, v)` coordinates, **all MuJoCo MJCF XML `<body\|geom\|site\|joint\|freejoint\|camera>` names** parsed from `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/g2_crsB_swiftpicker.xml` `[EXISTING LOCAL]` and `compose_carrefour_5sku_benchmark_xml` (`site_ee_r`, `camera_wrist_r`, `body_joint1..3`, `fj_SKU_*`, `aisle10_upright_mid`, etc.), **invalid `finish` tool status enums outside `{"no_budget", "stuck", "keep_partial"}` (such as `"succeeded"`)**, and held-out test-seed references (`seed 0..2`). |
| `scripts/render_carrefour_videos.py` `[PROPOSED NEW]` | `render_carrefour_episode_dir`, `render_side_by_side_comparison`, `main()` | Encodes browser-playable H.264 (`yuv420p`, `+faststart`) `rollout_tiled.mp4` (`640×702`), Carrefour 4-panel HUD `rollout_4panel.mp4` (`1920×1080`), side-by-side `comparison_<task>_s<seed>.mp4`, and standalone `carrefour_episode_explorer.html`. |
| `tests/test_carrefour_bench.py` `[PROPOSED NEW]` | Hermetic `pytest` suite | Tests SwiftPicker sign conversion, `CarrefourChunkBridge` `[30, 20]` `/act` contract, split guardrails, fail-closed `manifest.json` checks, and `audit_carrefour_skills.py` `[PROPOSED NEW]`. |

#### C. Critical Kinematic & Microservice Code Specifications (`[PROPOSED NEW]` / `[PROPOSED EDIT]`)

**1. SwiftPicker Jaw Sign Conversion & Emerald Reticle Detector (`hexashell/benches/carrefour/rig.py` `[PROPOSED NEW]`):**
Unlike GenieSim's `G2_omnipicker` (`hexashell/benches/geniesim/rig.py:31-46` `[EXISTING LOCAL]`, where `-0.785 rad` = open and `0.0 rad` = closed with wrist `+Z` approach), Carrefour's `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/g2_crsB_swiftpicker.xml` `[EXISTING LOCAL]` defines `site_ee_{l,r}` at `+0.2892 m` along wrist local `+X` and SwiftPicker outer joint **`0.0 rad` = `94.8 mm` OPEN** vs. **`-0.91 rad` = `5.7 mm` CLOSED** (`-0.40..-0.42 rad` = `54.3 mm` compliant carton clamp at `<= 12.0 N`):

```python
# [PROPOSED NEW] hexashell/benches/carrefour/rig.py (core conversion & reticle helpers)
from __future__ import annotations
import numpy as np

SWIFTPICKER_OPEN_RAD: float = 0.0      # 94.8 mm pad-to-pad aperture
SWIFTPICKER_CLAMP_RAD: float = -0.42   # ~52-54 mm compliant carton clamp (F <= 12.0 N)
SWIFTPICKER_CLOSED_RAD: float = -0.91  # 5.7 mm full mechanical stop


def swiftpicker_from_opening(opening: float, *, gentle_clamp: bool = True) -> float:
    """Map HexaShell opening in [0.0 (closed), 1.0 (open)] to SwiftPicker outer joint radians."""
    op = float(np.clip(opening, 0.0, 1.0))
    raw_q = SWIFTPICKER_CLOSED_RAD * (1.0 - op)
    if gentle_clamp and op <= 0.55:
        return max(SWIFTPICKER_CLAMP_RAD, raw_q)
    return float(np.clip(raw_q, SWIFTPICKER_CLOSED_RAD, SWIFTPICKER_OPEN_RAD))


def opening_from_swiftpicker(raw_q_rad: float) -> float:
    """Map SwiftPicker outer joint [-0.91, 0.0] rad to HexaShell [0.0 (closed), 1.0 (open)]."""
    q = float(np.clip(raw_q_rad, SWIFTPICKER_CLOSED_RAD, SWIFTPICKER_OPEN_RAD))
    return float(np.clip(1.0 - (q / SWIFTPICKER_CLOSED_RAD), 0.0, 1.0))


def detect_emerald_reticle_uv(top_rgb: np.ndarray) -> tuple[float, float] | None:
    """Locate overlay_affordance_reticle ([0, 230, 118]) stamped onto top_head (448x448x3)."""
    arr = np.asarray(top_rgb, dtype=np.int16)
    mask = (np.abs(arr[:, :, 0] - 0) <= 12) & (np.abs(arr[:, :, 1] - 230) <= 15) & (np.abs(arr[:, :, 2] - 118) <= 15)
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        return None
    h, w, _ = arr.shape
    return (float(np.mean(xs)) / max(1, w - 1), float(np.mean(ys)) / max(1, h - 1))
```

**2. `PLUG_IN_YOUR_VLA.md`-Compliant `/act` Microservice (`hexashell/benches/carrefour/vla_service.py` `[PROPOSED NEW]`):**

```python
# [PROPOSED NEW] hexashell/benches/carrefour/vla_service.py (endpoint & chunk bridge contract)
from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from ...runtime.episode import Episode, Settings
from .session import CarrefourActSession, CarrefourChunkBridge


class CarrefourActPayload(BaseModel):
    instruction: str
    top: List[Any]                        # uint8[448, 448, 3]
    left: List[Any]                       # uint8[448, 448, 3]
    right: List[Any]                      # uint8[448, 448, 3]
    state: List[float]                    # float32[20] G2_VLA_JOINTS_20D
    ctrl_freqs: List[float] = [30.0]
    head_state: Optional[List[float]] = None   # optional [yaw_rad, pitch_rad]
    base_pose: Optional[List[float]] = None    # optional [base_x, base_y, base_yaw]
    episode_id: Optional[str] = None
    phase: Optional[str] = None


app = FastAPI(title="HexaShell gemini-4 Carrefour VLA Service", version="0.1.0")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "backend": app.state.backend_name,
        "model": app.state.settings.model,
        "skills_enabled": bool(app.state.settings.skills),
        "split": app.state.split,
        "action_space": "joint20d",
        "chunk_shape": [30, 20],
    }


@app.post("/act")
def act(payload: CarrefourActPayload) -> List[List[float]]:
    chunk_30x20: np.ndarray = app.state.router.step_or_plan_chunk(payload)
    assert chunk_30x20.shape == (30, 20) and np.all(np.isfinite(chunk_30x20))
    return chunk_30x20.astype(np.float32).tolist()
```

**3. Bench Registration in `hexashell/benches/run.py` (`[PROPOSED EDIT]` to `[EXISTING LOCAL]` lines `24-65`):**

```python
# [PROPOSED EDIT] hexashell/benches/run.py
BENCHES = ("robocasa", "libero", "robotwin", "carrefour")

# Inside bench_defaults(bench: str, task: str) -> dict:
    if bench == "carrefour":
        from .carrefour import protocol as P
        P.resolve_task(task)
        return {"max_turns": P.REPLIES, "budget_s": P.EPISODE_S, "ladder": False}

# Inside make_session(...):
    if split and bench not in ("robocasa", "carrefour"):
        raise ValueError(f"--split is supported for robocasa and carrefour; {bench} has one test set")
    if bench == "carrefour":
        from .carrefour.session import CarrefourSession
        return CarrefourSession(
            {"task_name": task, "eval_seed": seed, "split": split or "train"},
            python=python,
            env_file=env_file,
            egl_device=egl,
        )
```

### 3.3 Explicit Determination: Does `physical-ai` Require Updates?

**Explicit Engineering Verdict:**
1. **What Already Suffices Unchanged (`[EXISTING LOCAL]`)**: At the HTTP wire-protocol boundary, `physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py` `[EXISTING LOCAL]` (`resolve_http_vla_adapter`, lines `128-154`) and `physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py` `[EXISTING LOCAL]` (`--vla-mode http --vla-backend <name> --vla-url <url>`, lines `333-345, 393-424`) **already** isolate candidate VLA dependencies into a separate process/virtualenv and route outputs cleanly into `outputs/vla_runs/<vla_backend>/` without modifying `physical-ai/Carrefour/vla-benchmarks/configs/vla_backends.yaml` `[EXISTING LOCAL]`, the `50` binary STL/OBJ mesh files (`39` `.stl` + `11` `.obj` across `8` subdirectories under `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/meshes/` `[EXISTING LOCAL]`; `39` `<mesh>` tags in `physical-ai/Carrefour/vla-benchmarks/sim_twin/mjcf/g2_crsB_swiftpicker.xml` `[EXISTING LOCAL]`), `VisionBoxRouter`, or `LiveGeminiBrainBox`.
2. **Why Updates ARE Required in `physical-ai/Carrefour/vla-benchmarks` (`[PROPOSED EDIT]`)**: In actual execution with a multi-turn VLM + Python REPL agent (`google/gemini-4-carbon`)—and specifically when comparing pre-skill (`skills=false`) vs. post-skill (`skills=true`) physical performance and rendering rollout MP4 videos on Linux—**`physical-ai/Carrefour/vla-benchmarks` `[EXISTING LOCAL]` requires 4 targeted, backward-compatible updates**:

| Update # | Target File(s) & Exact Lines (`[EXISTING LOCAL]`) | Root Cause Verified in Source | Concrete Backward-Compatible Update (`[PROPOSED EDIT]`) |
| :---: | :--- | :--- | :--- |
| **Update 1 (Required)** | `physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py` (`lines 65, 132`)<br>`physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py` (`lines 333-345, 376, 408-439`)<br>`physical-ai/Carrefour/vla-benchmarks/benchmarks/build_customer_package.py` (`lines 19-45, 80-95`) | `GO1HTTPAdapter.__init__` and `resolve_http_vla_adapter` hardcode `timeout_s: float = 10.0` (crashing multi-turn `12–90+ s` `google/gemini-4-carbon` + SAM 3 REPL `/act` calls with `httpx.ReadTimeout`, cf. `request_timeout_s: 90.0` in `config/geniesim_vertex.yml:19` `[EXISTING LOCAL]`), and `run_comparative_benchmark` (`run_suite.py:376`) hardcodes `for seed in range(trials_per_config):` (`seeds 0, 1, ...`), which would touch held-out test seeds `0, 1, 2` during Stage 1/2 train debugging. | Default `timeout_s` in `GO1HTTPAdapter` and `resolve_http_vla_adapter` to `float(os.environ.get("VLA_HTTP_TIMEOUT_S", "180.0"))`, add `--vla-timeout-s` `[PROPOSED NEW]` to `benchmarks/run_suite.py` and `benchmarks/build_customer_package.py`, and add `--seed-offset` `[PROPOSED NEW]` (default `0`, `seed = args.seed_offset + trial_idx` at `run_suite.py:376`) so Stage 1/2 pass `--seed-offset 100` (`seeds 100, 101`, `0` held-out test seeds touched). |
| **Update 2 (Required)** | `physical-ai/Carrefour/vla-benchmarks/sim_twin/safety_shield.py` (`lines 28, 59-76`)<br>`physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py` (`lines 162-190, 203-227`)<br>`physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py` (`lines 170-176, 204-210, 278-284`) | Three bugs mask physical VLA differences: (a) `safety_shield.py:60-67` assumes `0.0 rad = closed` (`chunk[:, g_idx] = np.minimum(..., max_close_q)` where `max_close_q = -0.05`), blocking `0.0 rad` (`94.8 mm`) jaw opening instead of capping inward squeeze toward `-0.91 rad`; (b) `safety_shield.py:75` hardcodes `shelf_clearance_ok=True` while `vla_pick_and_verify` steps only frame `0`; and (c) `run_suite.py:170-176, 204-210, 278-284` hardcodes synthetic clamp forces (`10.9 + (seed % 3) * 0.2`), leaves `ep.shelf_lip_collisions = 0` & `ep.bag_sorting_correct = True`, and skips `vla_adapter.last_latency_ms` when `r_pick.ok` is `False`. | In `G2SafetyShield.filter_chunk`, compute `min_close_q = max(-0.91, float(estimated_contact_q_rad) - max_overtravel_rad)` and clamp inward squeeze via `np.maximum(chunk[:, g_idx], min_close_q)`. When `VLA_CLOSED_LOOP_CHUNKS > 1` `[PROPOSED NEW]`, step receding `[30, 20]` chunks through `rig`, check MuJoCo shelf/upright contacts (`data.ncon`) + pad-to-SKU grasp / `site_bag_{1,2}` drop proximity, and in `run_suite.py` wire live `r_pick.payload` clamp forces & shelf-collision counts, `r_place.ok` bag accuracy, and unconditional `vla_adapter.last_latency_ms` into `EpisodeMetrics`. |
| **Update 3 (Recommended)** | `physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py` (`lines 39-47, 76-83`)<br>`physical-ai/Carrefour/vla-benchmarks/vla_box/server_template.py` (`lines 33-40`)<br>`physical-ai/Carrefour/vla-benchmarks/brain_box/tool_contracts.py` (`lines 164-169, 215-219`) | `run_single_5sku_mission` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/run_suite.py:150,186,258` `[EXISTING LOCAL]`) pitches `idx13_head_joint3` (e.g., `+24.1°` on Tier 1) and translates `(base_x, base_y, base_yaw)`, neither of which appears in `state: float32[20]` (`G2_VLA_JOINTS_20D`). | Add optional fields (`head_state: Optional[List[float]] = None`, `base_pose: Optional[List[float]] = None`, `episode_id: Optional[str] = None`, `phase: Optional[str] = None`) to `VLARequest`, `GO1HTTPAdapter.predict_chunk` JSON payload, and `ActPayload`. Legacy `GO-1` servers ignore extra keys via Pydantic default behavior while HexaShell reconstructs exact `head_camera -> base_link` FK. |
| **Update 4 (Required for Video)** | `physical-ai/Carrefour/vla-benchmarks/benchmarks/export_rollout_video.py` (`lines 442-480, 578-631, 1172-1188`)<br>`physical-ai/Carrefour/vla-benchmarks/benchmarks/build_customer_package.py` (`lines 48-52`)<br>`physical-ai/Carrefour/vla-benchmarks/benchmarks/export_verdict_report.py` (`line 14`) | `export_rollout_video.py` hardcodes `compose_carrefour_5sku_benchmark_xml(seed=0)` at `line 479`, accepts only `--output`, `--mock-vla`, `--mock-brain` (no `--seed` or `--vla-url`), and `execute_clean_pick_and_bag` (`lines 578-630`) discards predicted chunks to animate scripted `solve_g2_shelf_safe_ik` waypoints. Also `export_verdict_report.py:14` hardcodes macOS `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome`. | Add `--seed` `[PROPOSED NEW]` (default `0`, passed as `--seed 100` in Stage 1 to protect held-out `seed=0`), `--vla-mode`, `--vla-backend`, `--vla-url`, and `--vla-timeout-s` `[PROPOSED NEW]` to `export_rollout_video.py` so `execute_clean_pick_and_bag` steps the actual `[30, 20]` chunks returned by `resolve_http_vla_adapter` when `--vla-mode http` is active; resolve `CHROME_BIN` via `shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")` on Linux. |

#### Drop-In Patch Snippets for Updates 1 & 2 in `physical-ai/Carrefour/vla-benchmarks` (`[PROPOSED EDIT]`)

```python
# [PROPOSED EDIT] physical-ai/Carrefour/vla-benchmarks/vla_box/adapter.py (lines 61-70 & 128-155)
DEFAULT_VLA_HTTP_TIMEOUT_S = float(os.environ.get("VLA_HTTP_TIMEOUT_S", "180.0"))

class GO1HTTPAdapter:
    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:8010/act",
        backend_name: str = "go1",
        timeout_s: float = DEFAULT_VLA_HTTP_TIMEOUT_S,
    ) -> None:
        ...

# [PROPOSED EDIT] physical-ai/Carrefour/vla-benchmarks/sim_twin/safety_shield.py (lines 59-68)
        # SwiftPicker MJCF convention: 0.0 rad = 94.8 mm open, -0.91 rad = 5.7 mm closed.
        # Cap inward over-squeeze past estimated_contact_q_rad (-0.35 rad) by max_overtravel_rad:
        max_overtravel_rad = force_cap / self.SWIFTPICKER_STIFFNESS_N_PER_RAD
        min_close_q = max(-0.91, float(estimated_contact_q_rad) - max_overtravel_rad)

        grip_capped = False
        for g_idx in (self.LEFT_GRIP_IDX, self.RIGHT_GRIP_IDX):
            exceeds = chunk[:, g_idx] < min_close_q
            if np.any(exceeds):
                grip_capped = True
                chunk[:, g_idx] = np.maximum(chunk[:, g_idx], min_close_q)
```

---

## 4. Experiment VM (`sugnet-dm05-genie-vm`), Project (`octo-physical-ai`) & Persistent Disk (`sugnet-dm05-genie-disk`) Architecture

### 4.1 Verified Compute, GPU Etiquette & IAP Firewall Configuration

All experiments run on GCE VM **`sugnet-dm05-genie-vm`** in GCP project **`octo-physical-ai`** (`zone: us-central1-b`):

- **Machine & Accelerators**: `g4-standard-384` (`384` AMD Turin vCPUs), **`8 × nvidia-rtx-pro-6000`** (NVIDIA RTX PRO 6000 Blackwell, `98 GB` VRAM per GPU).
- **SPOT Scheduling & Disk Persistence**:
  - `provisioningModel: SPOT`, `preemptible: true`, `instanceTerminationAction: STOP`.
  - **Boot Disk (`index 0`, Ephemeral on VM Deletion)**: `sugnet-dm05-genie-vm` (`200 GB hyperdisk-balanced`, **`autoDelete: true`**). **Zero code, venvs, caches, weights, skills, or videos may be stored on `/`, `/home`, `/root`, or `/tmp`.**
  - **Persistent Data Disk (`index 1`, Reclamation-Safe)**: **`sugnet-dm05-genie-disk`** (`1000 GB hyperdisk-balanced`, `9000` IOPS, `1640 MB/s`, **`autoDelete: false`**), exposed at `/dev/disk/by-id/google-sugnet-dm05-genie-disk` and mounted at **`/mnt/disks/agibot`** `[REMOTE VM DISK: sugnet-dm05-genie-disk]`.
- **Shared 8-GPU Allocation Etiquette**:
  - **GPU `0`**: Runs HexaShell's shared SAM 3 service (`services/sam3_server.py` `[EXISTING LOCAL]` listening on `http://127.0.0.1:18300`, backed by `/mnt/disks/agibot/src/HexaShell/checkpoints/sam3.pt` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`). Reuse `http://127.0.0.1:18300` read-only; do not kill or restart it unless unhealthy.
  - **GPU `1`**: **Reserved** — never schedule workloads on GPU `1`.
  - **GPUs `2–7`**: Worker GPUs. Pin single-stream Carrefour MuJoCo EGL + `LibreYOLO9t` workloads to **GPU `2`** (`CUDA_VISIBLE_DEVICES=2`, `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=2`), or shard across idle GPUs in `2..7` after checking `nvidia-smi`.
- **Mandatory IAP Tunneling & Bucket Auth**:
  - VPC firewall `default-allow-ssh` on `octo-physical-ai` restricts TCP `22` (and `allow-iap-ssh` ports `8080, 8085, 8090, 5555`) exclusively to Google Cloud IAP (`35.235.240.0/20`). **Every `gcloud compute ssh`, `gcloud compute scp`, and `rsync -e` command MUST pass `--tunnel-through-iap`.**
  - Authenticate with `gcloud auth login sugnet@google.com` (who holds `roles/iap.tunnelResourceAccessor` on `octo-physical-ai` and viewer access to `gs://ribnar-physical-ai/carrefour-vla-benchmarks`), or grant `roles/iap.tunnelResourceAccessor` to `cloudtop-dev@octo-physical-ai.iam.gserviceaccount.com`.

### 4.2 Persistent-Disk Directory Layout (`/mnt/disks/agibot/carrefour_workspace/` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`)

To keep 100% of Carrefour code, environments, caches, assets, authored skills, logs, scorecards, and rollout videos on `sugnet-dm05-genie-disk` while leaving existing GenieSim directories (`/mnt/disks/agibot/src/HexaShell`, `/mnt/disks/agibot/src/opendm`) completely untouched, isolate the entire project under `/mnt/disks/agibot/carrefour_workspace/` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`:

```text
/mnt/disks/agibot/carrefour_workspace/              # [REMOTE VM DISK: sugnet-dm05-genie-disk] (autoDelete: false)
├── env/
│   ├── carrefour_env.sh                            # Sourced in every shell: redirects ALL caches/tmp/EGL/creds to disk
│   └── carrefour_live.env                          # chmod 600: GEMINI_API_KEY for LiveGeminiBrainBox (--brain-mode live)
├── secrets/
│   └── octo-physical-ai-1c2d3bb209eb.json          # chmod 600 copy of Vertex AI SA key (NEVER commit or print)
├── repos/
│   ├── HexaShell/                                  # rsynced from local HexaShell (preserves Gemini 4 runtime diffs)
│   │   ├── checkpoints/sam3.pt                     # Symlink -> /mnt/disks/agibot/src/HexaShell/checkpoints/sam3.pt
│   │   ├── config/carrefour_vertex.yml             # [PROPOSED NEW] google/gemini-4-carbon deploy config
│   │   ├── hexashell/benches/carrefour/            # [PROPOSED NEW] Mode A BenchSession + Mode B /act microservice
│   │   ├── prompts/carrefour/                      # [PROPOSED NEW] 01_rules.md .. 06_checking.md
│   │   └── skills/carrefour/                       # [PROPOSED NEW] Stage 2 *.md skills + SHA-256 manifest.json
│   └── physical-ai/                                # rsynced standalone physical-ai (branch feat/carrefour-vla-benchmarks)
│       └── Carrefour/vla-benchmarks/
│           ├── data/carrefour_g2_lerobot/          # Bootstrapped LeRobot v2.1 G2 dataset (4 demos, 160 frames)
│           ├── weights/LibreYOLO9t.pt              # Retail shelf ROI detector weights
│           └── checkpoints/go1_g2_carrefour_head.pt# Optional GO-1 reference checkpoint
├── venvs/
│   ├── hexashell/                                  # Isolated Python 3.11 uv venv for HexaShell gemini-4 & vla_service
│   └── carrefour/                                  # Isolated Python 3.11 uv venv for carrefour-vla-benchmarks
├── caches/                                         # Redirected off boot disk (uv, pip, hf, torch, xdg/mujoco)
├── tmp/                                            # TMPDIR=/mnt/disks/agibot/carrefour_workspace/tmp
├── logs/                                           # vla_service_8020.log, vla_service_8021.log, gallery_8085.log
├── runs/                                           # HexaShell episode records, manifests, H.264 MP4s & HTML explorer
│   ├── carrefour_stage1_debug_noskills/            # Stage 1 pre-skill train rollouts + videos (seeds 100, 101)
│   ├── carrefour_stage2_train_skills/              # Stage 2 post-skill train validation rollouts + videos
│   ├── carrefour_manifest_freeze.json              # Stage 2 cryptographic SHA-256 skill freeze attestation
│   ├── carrefour_stage3_test_noskills/             # Stage 3 held-out test baseline rollouts + videos (seeds 0, 1, 2)
│   ├── carrefour_stage3_test_skills/               # Stage 3 held-out test skill-enabled rollouts + videos (seeds 0, 1, 2)
│   ├── comparisons/                                # Stage 3 side-by-side comparison_<task>_s<seed>.mp4 videos
│   └── carrefour_episode_explorer.html             # Standalone Carrefour HTML explorer
└── vla_outputs/                                    # Official Carrefour run_suite & 4-panel HUD rollout MP4 outputs
    ├── stage1_train_noskills/
    ├── hexashell_gemini4_noskills/                 # Stage 3 Mode B scorecards, .xlsx/.csv/.jsonl & 4-panel MP4s
    └── hexashell_gemini4_skills/                   # Stage 3 Mode B skill-enabled scorecards, .xlsx & 4-panel MP4s
```

### 4.3 Two-Tier VM Reclamation & Persistent-Disk Recovery Runbook

#### Scenario A — Routine GCE SPOT Preemption (`status: TERMINATED`)
Because `sugnet-dm05-genie-vm` is configured with `instanceTerminationAction: STOP`, GCE halts the VM in place with `sugnet-dm05-genie-disk` still attached:

```bash
# 1. Restart the stopped SPOT instance in octo-physical-ai:
gcloud compute instances start sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b

# 2. Verify /mnt/disks/agibot is mounted (re-mounting by persistent Google disk ID if needed — NEVER mkfs!)
#    and ensure GPU 0 sam3_server.py (:18300) is healthy:
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    sudo mkdir -p /mnt/disks/agibot
    if ! mountpoint -q /mnt/disks/agibot; then
      sudo mount -o discard,defaults /dev/disk/by-id/google-sugnet-dm05-genie-disk /mnt/disks/agibot
    fi
    df -h /mnt/disks/agibot
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
    if ! curl -sf http://127.0.0.1:18300/health >/dev/null; then
      source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
      CUDA_VISIBLE_DEVICES=0 nohup "$SAM3_PYTHON" "$HEXASHELL_REPO/services/sam3_server.py" \
        --port 18300 --checkpoint "$HEXASHELL_REPO/checkpoints/sam3.pt" \
        > "$CARREFOUR_ROOT/logs/sam3_18300.log" 2>&1 &
      sleep 8
    fi
    curl -sf http://127.0.0.1:18300/health | head -c 200; echo
  '
```

#### Scenario B — Full VM Deletion / Recreation (`sugnet-dm05-genie-disk` Preserved via `autoDelete: false`)
If `sugnet-dm05-genie-vm` is ever deleted or recreated, `sugnet-dm05-genie-disk` remains `READY` in `us-central1-b` with 100% of code, `uv` venvs, weights, skills, and videos intact:

```bash
# 1. Verify persistent disk status and confirm users[] is empty (detach from any stale instance first if listed):
gcloud compute disks describe sugnet-dm05-genie-disk \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --format="yaml(name,sizeGb,status,users)"

# 2. Recreate sugnet-dm05-genie-vm with sugnet-dm05-genie-disk attached rw and auto-delete=no:
gcloud compute instances create sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --machine-type=g4-standard-384 \
  --accelerator=count=8,type=nvidia-rtx-pro-6000 \
  --image-family=physical-ai-g4-blackwell \
  --image-project=octo-physical-ai \
  --boot-disk-size=250GB \
  --boot-disk-type=hyperdisk-balanced \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --maintenance-policy=TERMINATE \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --disk=name=sugnet-dm05-genie-disk,device-name=sugnet-dm05-genie-disk,mode=rw,boot=no,auto-delete=no

# (Alternative if attaching to an already-created replacement VM in us-central1-b:
#  gcloud compute instances attach-disk <NEW_VM_NAME> --project=octo-physical-ai --zone=us-central1-b \
#    --disk=sugnet-dm05-genie-disk --device-name=sugnet-dm05-genie-disk --mode=rw)

# 3. Mount /dev/disk/by-id/google-sugnet-dm05-genie-disk at /mnt/disks/agibot via UUID in /etc/fstab (nofail):
#    CRITICAL: NEVER RUN mkfs ON sugnet-dm05-genie-disk!
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    DEV=/dev/disk/by-id/google-sugnet-dm05-genie-disk
    test -b "$DEV"
    UUID=$(sudo blkid -s UUID -o value "$DEV")
    test -n "$UUID"
    sudo mkdir -p /mnt/disks/agibot
    if ! grep -q "$UUID" /etc/fstab; then
      echo "UUID=${UUID} /mnt/disks/agibot ext4 discard,defaults,nofail 0 2" | sudo tee -a /etc/fstab
    fi
    sudo mount -a
    mountpoint -q /mnt/disks/agibot
    ls -la /mnt/disks/agibot/carrefour_workspace
  '
```

---

## 5. Step-by-Step Technical Tutorial

Every command below explicitly targets GCE VM `sugnet-dm05-genie-vm` (`--project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap`) and keeps 100% of code, environments, caches, datasets, skills, outputs, and rollout videos on `/mnt/disks/agibot/carrefour_workspace/` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`.

---

### 5.1 Tutorial Stage 0 — Persistent Disk Provisioning, Code Sync, Venvs & Asset Bootstrap on `sugnet-dm05-genie-disk`

#### Step 0.1 — IAP SSH Pre-Flight & Persistent-Disk Verification (Run on Local Workstation)
Authenticate with Googler IAP + GCS credentials and confirm `sugnet-dm05-genie-vm` is `RUNNING` with `sugnet-dm05-genie-disk` mounted at `/mnt/disks/agibot` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`:

```bash
# On local workstation (ski-sugnet.c.googlers.com):
gcloud auth login sugnet@google.com

gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    readlink -f /dev/disk/by-id/google-sugnet-dm05-genie-disk
    findmnt /mnt/disks/agibot
    df -h /mnt/disks/agibot
    nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
  '
```

#### Step 0.2 — Create Persistent Workspace & `carrefour_env.sh` (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) on `sugnet-dm05-genie-disk`
Create the isolated workspace directory tree and `/mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh` `[REMOTE VM DISK: sugnet-dm05-genie-disk]` using concrete expanded `/mnt/disks/agibot/...` paths (so both `source` in bash and `read_env_file` in `hexashell/benches/session.py:45-59` `[EXISTING LOCAL]`—which expands `$VAR` only from `os.environ`—resolve identical concrete paths with zero unexpanded `$` tokens):

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    export CARREFOUR_ROOT=/mnt/disks/agibot/carrefour_workspace
    mkdir -p "$CARREFOUR_ROOT"/{env,secrets,repos/HexaShell,repos/physical-ai,venvs,caches/{uv,uv/python,pip,hf,hf/hub,torch,xdg},tmp,logs,runs,vla_outputs}

    cat > "$CARREFOUR_ROOT/env/carrefour_env.sh" << '\''EOF'\''
export PERSIST_DISK_MNT=/mnt/disks/agibot
export CARREFOUR_ROOT=/mnt/disks/agibot/carrefour_workspace
export HEXASHELL_REPO=/mnt/disks/agibot/carrefour_workspace/repos/HexaShell
export CARREFOUR_BENCH_DIR=/mnt/disks/agibot/carrefour_workspace/repos/physical-ai/Carrefour/vla-benchmarks

# Redirect 100% of caches and temporary files onto sugnet-dm05-genie-disk:
export UV_CACHE_DIR=/mnt/disks/agibot/carrefour_workspace/caches/uv
export UV_PYTHON_INSTALL_DIR=/mnt/disks/agibot/carrefour_workspace/caches/uv/python
export PIP_CACHE_DIR=/mnt/disks/agibot/carrefour_workspace/caches/pip
export HF_HOME=/mnt/disks/agibot/carrefour_workspace/caches/hf
export HUGGINGFACE_HUB_CACHE=/mnt/disks/agibot/carrefour_workspace/caches/hf/hub
export TORCH_HOME=/mnt/disks/agibot/carrefour_workspace/caches/torch
export XDG_CACHE_HOME=/mnt/disks/agibot/carrefour_workspace/caches/xdg
export TMPDIR=/mnt/disks/agibot/carrefour_workspace/tmp
mkdir -p /mnt/disks/agibot/carrefour_workspace/caches/{uv,uv/python,pip,hf,hf/hub,torch,xdg} /mnt/disks/agibot/carrefour_workspace/tmp

# Headless MuJoCo >= 3.2.0 EGL GPU rendering on Worker GPU 2 (GPU 0 = SAM3 :18300, GPU 1 = reserved):
export CUDA_VISIBLE_DEVICES=2
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=2
export HEXASHELL_EGL_DEVICE=2

# Python virtualenvs (including persistent-disk SAM 3 venv with torch+sam3) & Carrefour HTTP timeout:
export HEXASHELL_PYTHON=/mnt/disks/agibot/carrefour_workspace/venvs/hexashell/bin/python
export HEXASHELL_CARREFOUR_PYTHON=/mnt/disks/agibot/carrefour_workspace/venvs/carrefour/bin/python
export SAM3_PYTHON=/mnt/disks/agibot/src/opendm/.venv/bin/python
export HEXASHELL_CARREFOUR_ENV=/mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
export VLA_HTTP_TIMEOUT_S=180.0

# Vertex AI google/gemini-4-carbon auth & compact multi-turn image window:
export GOOGLE_APPLICATION_CREDENTIALS=/mnt/disks/agibot/carrefour_workspace/secrets/octo-physical-ai-1c2d3bb209eb.json
export HEXASHELL_IMAGES_BYTES_MAX=180000
export HEXASHELL_IMAGES_MAX=6
export HEXASHELL_IMAGES_LOW=4
export HEXASHELL_JPEG_QUALITY=65
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
EOF
    chmod 644 "$CARREFOUR_ROOT/env/carrefour_env.sh"
  '
```

#### Step 0.3 — Sync Local `HexaShell` & `physical-ai` onto `sugnet-dm05-genie-disk`
Sync from `/usr/local/google/home/sugnet/HexaShell` `[EXISTING LOCAL]` rather than cloning upstream GitHub so the uncommitted local Vertex AI `google/gemini-4-carbon` runtime enhancements (`hexashell/runtime/episode.py` `[EXISTING LOCAL]`, `hexashell/runtime/llm.py` `[EXISTING LOCAL]`, `hexashell/runtime/conversation.py` `[EXISTING LOCAL]`) and Ranbir's `feat/carrefour-vla-benchmarks` branch in `physical-ai/` `[EXISTING LOCAL]` are preserved intact:

```bash
# On local workstation: sync HexaShell and standalone physical-ai over IAP SSH onto sugnet-dm05-genie-disk
rsync -az --info=progress2 \
  --exclude '.git/' --exclude '.venvs/' --exclude 'runs/' --exclude 'physical-ai/' --exclude '.agents/' --exclude '__pycache__/' \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  /usr/local/google/home/sugnet/HexaShell/ \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/repos/HexaShell/

rsync -az --info=progress2 \
  --exclude '.git/' --exclude '.venv*/' --exclude '__pycache__/' \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  /usr/local/google/home/sugnet/HexaShell/physical-ai/ \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/repos/physical-ai/

# Copy Vertex AI service-account key (chmod 600) and link SAM 3 checkpoint on sugnet-dm05-genie-disk:
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    CARREFOUR_ROOT=/mnt/disks/agibot/carrefour_workspace
    cp -p /mnt/disks/agibot/src/HexaShell/octo-physical-ai-1c2d3bb209eb.json \
      "$CARREFOUR_ROOT/secrets/octo-physical-ai-1c2d3bb209eb.json"
    chmod 600 "$CARREFOUR_ROOT/secrets/octo-physical-ai-1c2d3bb209eb.json"
    mkdir -p "$CARREFOUR_ROOT/repos/HexaShell/checkpoints"
    ln -sfn /mnt/disks/agibot/src/HexaShell/checkpoints/sam3.pt \
      "$CARREFOUR_ROOT/repos/HexaShell/checkpoints/sam3.pt"
  '
```

#### Step 0.4 — Build Isolated Persistent `uv` Virtual Environments & `carrefour_vertex.yml` (`[PROPOSED NEW]`)
Per `physical-ai/Carrefour/vla-benchmarks/docs/PLUG_IN_YOUR_VLA.md` `[EXISTING LOCAL]` Section 2, keep the HexaShell `gemini-4` agent environment (`venvs/hexashell` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`) separate from the Carrefour MuJoCo benchmark harness environment (`venvs/carrefour` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`), both stored on `sugnet-dm05-genie-disk` (because `requirements.txt` `[EXISTING LOCAL]` lines `13-16` comments out `torch` and `sam3`, `SAM3_PYTHON` reuses `/mnt/disks/agibot/src/opendm/.venv/bin/python` `[REMOTE VM DISK: sugnet-dm05-genie-disk]` or creates a persistent `venvs/sam3` fallback on `sugnet-dm05-genie-disk` if absent):

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    cd "$CARREFOUR_ROOT"

    # 1. Carrefour VLA benchmark harness venv (MuJoCo >=3.2, LibreYOLO9t, google-genai, imageio-ffmpeg):
    uv venv --python 3.11 "$CARREFOUR_ROOT/venvs/carrefour"
    uv pip install --python "$HEXASHELL_CARREFOUR_PYTHON" -e "$CARREFOUR_BENCH_DIR[vla,brain,dev]"
    ln -sfn "$CARREFOUR_ROOT/venvs/carrefour" "$CARREFOUR_BENCH_DIR/.venv"

    # 2. HexaShell gemini-4 agent & FastAPI /act microservice venv (all >= bounds quoted against bash > redirect):
    uv venv --python 3.11 "$CARREFOUR_ROOT/venvs/hexashell"
    uv pip install --python "$HEXASHELL_PYTHON" -r "$HEXASHELL_REPO/requirements.txt" \
      "mujoco>=3.2.0" "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" \
      "httpx>=0.27.0" "imageio>=2.34.0" "imageio-ffmpeg>=0.5.0"

    # 2b. Verify SAM3_PYTHON has torch+sam3 (or provision persistent venvs/sam3 fallback on sugnet-dm05-genie-disk):
    if [[ ! -x "$SAM3_PYTHON" ]]; then
      uv venv --python 3.11 "$CARREFOUR_ROOT/venvs/sam3"
      uv pip install --python "$CARREFOUR_ROOT/venvs/sam3/bin/python" \
        "torch>=2.3.0" "torchvision>=0.18.0" "timm>=1.0.0" "transformers>=4.44.0,<4.50.0" "pillow>=10.0" "numpy>=1.26"
    fi

    # 3. Write config/carrefour_vertex.yml [PROPOSED NEW] pointing exclusively to sugnet-dm05-genie-disk:
    cat > "$HEXASHELL_REPO/config/carrefour_vertex.yml" << EOF
api: openai
api_base: https://aiplatform.googleapis.com/v1beta1/projects/octo-physical-ai/locations/global/endpoints/openapi
api_key_file: $CARREFOUR_ROOT/secrets/octo-physical-ai-1c2d3bb209eb.json
model: google/gemini-4-carbon
reasoning_effort: low
max_tokens: 16384
stream: true
skills: false
nudges: 2
max_turns: 16
budget_s: 900.0
images_max: 6
images_low: 4
images_bytes_max: 180000
jpeg_quality: 65
cell_cpu_s: 120.0
cell_idle_s: 150.0
cell_total_s: 900.0
request_timeout_s: 90.0
sam3_url: http://127.0.0.1:18300
EOF
  '
```

#### Step 0.5 — Bootstrap Carrefour Assets onto `sugnet-dm05-genie-disk`, Apply Section 3 Integration Modules & Run Smoke Tests
Run `physical-ai/Carrefour/vla-benchmarks/scripts/bootstrap_assets.sh` `[EXISTING LOCAL]` inside `$CARREFOUR_BENCH_DIR` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`, install the Section 3.2 `hexashell/benches/carrefour/` `[PROPOSED NEW]` modules and Section 3.3 `physical-ai` updates `[PROPOSED EDIT]` in `$CARREFOUR_ROOT/repos/`, and verify both test suites under headless GPU EGL:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh

    # Bootstrap LeRobot v2.1 G2 dataset (falls back to local collect_carrefour_g2 --episodes 4 if GCS 403),
    # LibreYOLO9t.pt, and optional GO-1 head onto sugnet-dm05-genie-disk:
    cd "$CARREFOUR_BENCH_DIR"
    ./scripts/bootstrap_assets.sh
    ls -lh "$CARREFOUR_BENCH_DIR/data/carrefour_g2_lerobot/meta/info.json"

    # Verify headless GPU EGL MuJoCo rendering & baseline Carrefour smoke suite:
    "$HEXASHELL_CARREFOUR_PYTHON" -m pytest -v "$CARREFOUR_BENCH_DIR/tests/test_smoke_vla_stack.py"

    # After placing the Section 3.2 hexashell/benches/carrefour/ files & Section 3.3 patches in $CARREFOUR_ROOT/repos/:
    cd "$HEXASHELL_REPO"
    PYTHONPATH="$HEXASHELL_REPO:$CARREFOUR_BENCH_DIR" \
      "$HEXASHELL_PYTHON" -m pytest -v "$HEXASHELL_REPO/tests/test_carrefour_bench.py"
  '

# Optional workstation fallback (run on ski-sugnet.c.googlers.com if the VM GCE service account receives 403 on gs://ribnar-physical-ai):
mkdir -p /usr/local/google/home/sugnet/HexaShell/runs/carrefour/bootstrap_cache && \
gcloud storage cp gs://ribnar-physical-ai/carrefour-vla-benchmarks/weights/LibreYOLO9t.pt \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/bootstrap_cache/LibreYOLO9t.pt && \
rsync -az -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/bootstrap_cache/LibreYOLO9t.pt \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/repos/physical-ai/Carrefour/vla-benchmarks/weights/LibreYOLO9t.pt
```

---

### 5.2 Tutorial Stage 1 — Baseline `gemini-4` (`skills=false`) Debugging & Rollout Video Visualization *Prior* to Skill Generation

In Stage 1, we bring up the baseline HexaShell `google/gemini-4-carbon` agent with **`skills=false`**, run interactive debugging and training-split rollouts (`SPLIT=train`, `seeds 100, 101` — **touching zero held-out test seeds `0, 1, 2`**), render browser-playable H.264 rollout videos on `sugnet-dm05-genie-disk`, and visually diagnose every zero-skill failure mode *before* writing a single line of skill text.

#### Step 1.1 — Verify Shared GPU 0 `sam3_server.py` (`:18300`) & Launch Baseline `vla_service.py` (`[PROPOSED NEW]`, `:8020`, `skills=false`)
Check `http://127.0.0.1:18300/health` (`services/sam3_server.py` `[EXISTING LOCAL]`); start it on GPU `0` only if not already running, then start the zero-skill Carrefour `/act` microservice (`hexashell/benches/carrefour/vla_service.py` `[PROPOSED NEW]`) on `127.0.0.1:8020`:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh

    # 1. Verify shared SAM 3 server on GPU 0 (:18300; always binds 127.0.0.1 per sam3_server.py:883); launch only if absent:
    if ! curl -sf http://127.0.0.1:18300/health >/dev/null; then
      [[ -x "$SAM3_PYTHON" ]] || SAM3_PYTHON="$CARREFOUR_ROOT/venvs/sam3/bin/python"
      CUDA_VISIBLE_DEVICES=0 nohup "$SAM3_PYTHON" "$HEXASHELL_REPO/services/sam3_server.py" \
        --port 18300 \
        --checkpoint "$HEXASHELL_REPO/checkpoints/sam3.pt" \
        > "$CARREFOUR_ROOT/logs/sam3_18300.log" 2>&1 &
      sleep 8
    fi
    curl -sf http://127.0.0.1:18300/health | head -c 200; echo

    # 2. Launch HexaShell gemini-4 Carrefour /act HTTP server on :8020 with skills=false & split=train:
    pkill -f "hexashell\.benches\.carrefour\.vla_service.*--port 8020" || true
    PYTHONPATH="$HEXASHELL_REPO:$CARREFOUR_BENCH_DIR" \
    HEXASHELL_SKILLS=false \
    nohup "$HEXASHELL_PYTHON" -m hexashell.benches.carrefour.vla_service \
      --host 127.0.0.1 \
      --port 8020 \
      --name hexashell_gemini4_noskills \
      --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
      --split train \
      --results "$CARREFOUR_ROOT/runs/carrefour_stage1_debug_noskills/act_episodes" \
      > "$CARREFOUR_ROOT/logs/vla_service_8020_stage1.log" 2>&1 &
    sleep 4
    curl -sf http://127.0.0.1:8020/health; echo
  '
```

Expected `/health` response:
`{"status":"ok","backend":"hexashell_gemini4_noskills","model":"google/gemini-4-carbon","skills_enabled":false,"split":"train","action_space":"joint20d","chunk_shape":[30,20]}`.

#### Step 1.2 — Execute Single-Episode Smoke Debug & Baseline `SPLIT=train` (`seeds 100, 101`, `skills=false`) Rollouts
Run both **Mode A** (native closed-loop `BenchSession` across `T1..T6` on `seeds 100, 101` for granular REPL + 3D contact debugging) and **Mode B** (`PLUG_IN_YOUR_VLA.md` HTTP `/act` benchmark suite on `config_d` and `config_e`), writing all outputs to `sugnet-dm05-genie-disk`:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    cd "$HEXASHELL_REPO"

    # Step 1.2a — Fast 1-task interactive debug smoke run (T1 nominal Tier-3 pick, seed 100, skills=false):
    "$HEXASHELL_PYTHON" -m hexashell.benches.run \
      --bench carrefour \
      --task tier3_nominal_pick_scan_bag \
      --seed 100 \
      --split train \
      --python "$HEXASHELL_CARREFOUR_PYTHON" \
      --env-file "$HEXASHELL_CARREFOUR_ENV" \
      --egl 2 \
      --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
      --set skills=false \
      --out "$CARREFOUR_ROOT/runs/carrefour_stage1_debug_noskills"

    # Step 1.2b — Full Stage 1 Mode A baseline across all 6 representative tasks (seeds 100, 101; 12 episodes):
    for SEED in 100 101; do
      for TASK in \
        tier3_nominal_pick_scan_bag \
        tier2_occluded_local_search \
        tier2_distractor_ocr_gate \
        tier1_shadow_zsquat_pick \
        tier2_oos_substitute_recovery \
        full_5sku_multiorder_mission; do
        [[ "$SEED" == "100" && "$TASK" == "tier3_nominal_pick_scan_bag" ]] && continue
        "$HEXASHELL_PYTHON" -m hexashell.benches.run \
          --bench carrefour \
          --task "$TASK" \
          --seed "$SEED" \
          --split train \
          --python "$HEXASHELL_CARREFOUR_PYTHON" \
          --env-file "$HEXASHELL_CARREFOUR_ENV" \
          --egl 2 \
          --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
          --set skills=false \
          --out "$CARREFOUR_ROOT/runs/carrefour_stage1_debug_noskills"
      done
    done

    # Step 1.2c — Stage 1 Mode B HTTP /act smoke test via Carrefour run_suite (--seed-offset 100 -> train seeds 100, 101; 0 test seeds touched):
    cd "$CARREFOUR_BENCH_DIR"
    "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.run_suite \
      --trials 2 \
      --seed-offset 100 \
      --brain-mode mock \
      --vla-mode http \
      --vla-backend hexashell_gemini4_stage1_noskills \
      --vla-url http://127.0.0.1:8020/act \
      --vla-timeout-s 180 \
      --configs config_d config_e \
      --output-dir "$CARREFOUR_ROOT/vla_outputs/stage1_train_noskills"
  '
```

#### Step 1.3 — Render Pre-Skill Rollout Videos (`rollout_tiled.mp4` & 4-Panel `rollout_4panel.mp4` `[PROPOSED NEW]`) on `sugnet-dm05-genie-disk`
Encode browser-playable H.264 (`-c:v libx264 -pix_fmt yuv420p -movflags +faststart`) videos for every Stage 1 baseline episode—both HexaShell's `640×702` 3-view `rollout_tiled.mp4` (trimming idle LLM wait frames via the same logic as `scripts/render_episode_videos.py` `[EXISTING LOCAL]`) and Carrefour's `1920×1080` 30 fps 4-panel HUD `rollout_4panel.mp4` (`[PROPOSED NEW]`):

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh

    # 1. Render per-episode rollout_tiled.mp4 (640x702), rollout_4panel.mp4 (1920x1080),
    #    and standalone stage1 HTML explorer on sugnet-dm05-genie-disk:
    "$HEXASHELL_PYTHON" "$HEXASHELL_REPO/scripts/render_carrefour_videos.py" \
      --runs-dir "$CARREFOUR_ROOT/runs/carrefour_stage1_debug_noskills" \
      --explorer-out "$CARREFOUR_ROOT/runs/carrefour_stage1_debug_noskills/stage1_explorer.html"

    # 2. Render official Carrefour 1920x1080 4-panel 5-SKU mission rollout on train seed=100 (:8020, skills=false):
    cd "$CARREFOUR_BENCH_DIR"
    "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.export_rollout_video \
      --seed 100 \
      --vla-mode http \
      --vla-backend hexashell_gemini4_stage1_noskills \
      --vla-url http://127.0.0.1:8020/act \
      --vla-timeout-s 180 \
      --mock-brain \
      --output "$CARREFOUR_ROOT/vla_outputs/stage1_train_noskills/carrefour_5sku_4panel_noskills.mp4"

    ls -lh "$CARREFOUR_ROOT/vla_outputs/stage1_train_noskills/carrefour_5sku_4panel_noskills.mp4"
  '
```

#### Step 1.4 — Stream & Inspect Pre-Skill Rollout Videos in Your Browser
Choose either **Option A** (zero-copy IAP port-forwarding directly from `sugnet-dm05-genie-disk`) or **Option B** (`rsync` to the local `:18765` gallery in `/usr/local/google/home/sugnet/HexaShell/runs/carrefour/` `[PROPOSED NEW]`, leaving `runs/episode_explorer.html` `[EXISTING LOCAL]` and `runs/if_episode_explorer.html` `[EXISTING LOCAL]` 100% untouched):

```bash
# OPTION A — Zero-copy HTTP 200/206 Byte-Range server on sugnet-dm05-genie-vm (:8085) tunneled over IAP to localhost:18770:
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    pkill -f "carrefour_range_http_8085" || true
    nohup "$HEXASHELL_PYTHON" -c "
import functools, http.server, os, re
class RangeHandler(http.server.SimpleHTTPRequestHandler):
    def send_head(self):
        path = self.translate_path(self.path)
        rng = self.headers.get(\"Range\")
        if not rng or not os.path.isfile(path):
            return super().send_head()
        m = re.match(r\"bytes=(\d+)-(\d*)\", rng)
        if not m:
            return super().send_head()
        size = os.path.getsize(path)
        start = int(m.group(1))
        end = int(m.group(2)) if m.group(2) else size - 1
        end = min(end, size - 1)
        self.send_response(206)
        self.send_header(\"Content-Type\", self.guess_type(path))
        self.send_header(\"Accept-Ranges\", \"bytes\")
        self.send_header(\"Content-Range\", f\"bytes {start}-{end}/{size}\")
        self.send_header(\"Content-Length\", str(end - start + 1))
        self.end_headers()
        f = open(path, \"rb\"); f.seek(start)
        self._range_len = end - start + 1
        return f
    def copyfile(self, source, outputfile):
        n = getattr(self, \"_range_len\", None)
        if n is None:
            return super().copyfile(source, outputfile)
        outputfile.write(source.read(n))
        self._range_len = None
http.server.ThreadingHTTPServer((\"127.0.0.1\", 8085), functools.partial(RangeHandler, directory=\"$CARREFOUR_ROOT\")).serve_forever()
" -- carrefour_range_http_8085 > "$CARREFOUR_ROOT/logs/gallery_8085.log" 2>&1 &
  '
# Open local IAP port-forward tunnel (keep open while watching videos at http://localhost:18770/):
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  -- -N -L 18770:127.0.0.1:8085

# OPTION B — Sync rendered Stage 1 rollouts & videos to local persistent gallery (:18765):
mkdir -p /usr/local/google/home/sugnet/HexaShell/runs/carrefour/carrefour_stage1_debug_noskills
rsync -az --info=progress2 \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/runs/carrefour_stage1_debug_noskills/ \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/carrefour_stage1_debug_noskills/
# Open: http://ski-sugnet.c.googlers.com:18765/carrefour/carrefour_stage1_debug_noskills/stage1_explorer.html
```

#### Step 1.5 — Pre-Skill Diagnostic Playbook: Inspecting Logs & Videos Before Writing Any Skill
Pair video playback (`rollout_tiled.mp4` + `rollout_4panel.mp4` `[REMOTE VM DISK: sugnet-dm05-genie-disk]`) with a quick CLI summary of `result.json`, `cells.jsonl`, and `carrefour_tool_traces.jsonl` (`[REMOTE VM DISK: sugnet-dm05-genie-disk]`) on `sugnet-dm05-genie-disk`:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    "$HEXASHELL_PYTHON" -c "
import glob, json
for p in sorted(glob.glob(\"$CARREFOUR_ROOT/runs/carrefour_stage1_debug_noskills/*/result.json\")):
    with open(p, encoding=\"utf-8\") as fh:
        r = json.load(fh)
    t = str(r.get(\"task\", \"\"))
    sd = r.get(\"seed\")
    ok = str(r.get(\"success\"))
    tn = r.get(\"turns\")
    end = r.get(\"end\")
    err = r.get(\"errors\")
    print(f\"{t:32s} seed={sd} success={ok:5s} turns={tn} end={end} err={err}\")
"
  '
```

Cross-examining the Stage 1 videos and `cells.jsonl` traces reveals **5 repeatable zero-skill failure modes** that directly motivate Stage 2's skills:
1. **Tier-3 / Shelf Extraction & Scan Errors (`T1`)**: Without task notes, `gemini-4` lifts diagonally upward into the upper Tegometall lip (`36 cm` tier spacing) or pulls backward before un-weighting `+3.5 cm` off the shelf deck, skips the `+1.15..1.20 rad` `idx67_arm_r_joint7` rotation needed to expose the side-gusset EAN-13 barcode, or swings across the chest instead of an outer-flank waypoint into `Bag 1`.
2. **Blind Occluded Reach Around Fixture Upright (`T2`)**: On `+18 cm` laterally shifted `SKU_LU_PETIT_BEURRE_200G`, `gemini-4` reaches diagonally from initial standoff (`camera_wrist_r` clips `aisle10_upright_mid` in Panel 03) or calls `bounded_local_search` with an out-of-spec radius `> 0.30 m` (`BRAIN_PARAMETER_FAULT`).
3. **Coarse Full-Frame False Distractor Pick (`T3`)**: Seeing a white/blue `1kg` baking bag on `Aisle_11` Tier 2, `gemini-4` grasps `SKU_WHEAT_FLOUR_1KG` (`"FARINE DE BLE"`) without zooming in on the French front banner to verify `"SUCRE PUR CANNE"` (`distractor_rejected=False`).
4. **Tier-1 Overhang Collision & `<120 lux` Token Starvation (`T4`)**: Approaching `SKU_PURE_CANE_SUGAR_1KG` (`z = 0.255 m`, recessed `21 cm` past the shelf lip in `<120 lux` shadow) with an upright torso (`q[16:19] = 0`) starves `head_camera` of pixels and drives the shoulder/forearm into `aisle11_tier_2` (`z = 0.529 m`).
5. **Empty-Bay Rupture Tag Hallucination (`T5` & `T6`)**: On empty `SKU_SUGAR_CUBES_500G`, `gemini-4` either attempts to grasp the flat red `oos_tag_SKU_SUGAR_CUBES_500G` price tag, omits `escalate_to_human=True` in `handle_recovery`, or revisits `Aisle_10` after entering `Aisle_11` in `T6` (triggering non-monotonic `BRAIN_PARAMETER_FAULT`).

---

### 5.3 Tutorial Stage 2 — Authoring Generalizable Observable Skills Across Representative Tasks Spanning All Abilities (`A1–A8`)

#### Step 2.1 — Representative Task Subset (`T1..T6`) & Task × Ability (`A1–A8`) Coverage Matrix
Carrefour's 5 `test_skus` in `physical-ai/Carrefour/vla-benchmarks/configs/benchmark_configs.yaml` `[EXISTING LOCAL]` were engineered as a minimal orthogonal basis—dropping any single SKU interaction drops an entire customer priority capability. Combining the **5 atomic SKU stress tasks (`T1..T5`)** with **1 composite multi-order 5-SKU mission (`T6`)** yields a compact **6-task representative set** covering **100% of abilities `A1–A8`**:

| Task ID (`[PROPOSED NEW]`) | Underlying Carrefour SKU(s) (`[EXISTING LOCAL]`) | `A1` Routing & Bags | `A2` Pick, Scan & Weight | `A3` Occluded Search | `A4` French OCR Gate | `A5` `<120 lux` Z-Squat | `A6` OOS Recovery | `A7` `<=12 N` & Clearance | `A8` 10-Tool DAG | Skill File (`skills/carrefour/` `[PROPOSED NEW]`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T1`** `tier3_nominal_pick_scan_bag` | `SKU_CEREAL_CHOCO_750G` (`Aisle_10` T3) | ● *(Bag 1)* | **★** | — | — | — | — | **★** | ● | `tier3_nominal_pick_scan_bag.md` `[PROPOSED NEW]` |
| **`T2`** `tier2_occluded_local_search` | `SKU_LU_PETIT_BEURRE_200G` (`Aisle_10` T2, `+18 cm`) | ● *(Bag 2)* | ● | **★** | — | — | — | **★** | ● | `tier2_occluded_local_search.md` `[PROPOSED NEW]` |
| **`T3`** `tier2_distractor_ocr_gate` | `SKU_WHEAT_FLOUR_1KG` vs `SKU_PURE_CANE_SUGAR_1KG` (`Aisle_11` T2) | — | — | — | **★** | — | — | — | **★** | `tier2_distractor_ocr_gate.md` `[PROPOSED NEW]` |
| **`T4`** `tier1_shadow_zsquat_pick` | `SKU_PURE_CANE_SUGAR_1KG` (`Aisle_11` T1, `<120 lux`, `25 cm` recess) | ● *(Bag 1)* | ● | — | ● | **★** | — | **★** | ● | `tier1_shadow_zsquat_pick.md` `[PROPOSED NEW]` |
| **`T5`** `tier2_oos_substitute_recovery` | `SKU_SUGAR_CUBES_500G` (OOS) -> `SKU_POWDERED_SUGAR_500G` (`Aisle_11` T2) | ● *(Bag 2)* | ● | — | ● | — | **★** | ● | **★** | `tier2_oos_substitute_recovery.md` `[PROPOSED NEW]` |
| **`T6`** `full_5sku_multiorder_mission` | All 6 `BENCHMARK_SKUS` (`Aisle_10` -> `Aisle_11` single pass) | **★** | **★** | **★** | **★** | **★** | **★** | **★** | **★** | `full_5sku_multiorder_mission.md` `[PROPOSED NEW]` |

#### Step 2.2 — Author the 6 Generalizable Observable Skills in `skills/carrefour/` (`[PROPOSED NEW]`)
Every skill file below strictly obeys `scripts/lint_skills.py` `[EXISTING LOCAL]` (`<= 45` lines, `<= 100` chars/line, `# <task_name>` title, exact 5 `##` sections, train-only `(2 eps)` / `(4 demos)` provenance citations, zero inner code fences, zero `FORBIDDEN_TOKEN_RE` matches) **and** contains **zero hardcoded world `(x, y, z)` or pixel `(u, v)` coordinates**, **zero internal MuJoCo MJCF `<body|geom|site|joint|freejoint|camera>` identifiers**, and **zero invalid `finish` status values outside `{"no_budget", "stuck", "keep_partial"}`**, expressing all motions and completions strictly through live `robot.*` observations and primitives:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    mkdir -p "$HEXASHELL_REPO/skills/carrefour"
    chmod -f u+w "$HEXASHELL_REPO/skills/carrefour" \
      "$HEXASHELL_REPO/skills/carrefour"/*.md \
      "$HEXASHELL_REPO/skills/carrefour/manifest.json" 2>/dev/null || true

    cat > "$HEXASHELL_REPO/skills/carrefour/tier3_nominal_pick_scan_bag.md" << '\''EOF'\''
# tier3_nominal_pick_scan_bag

## Judging
- Picks the instructed front-faced upper-tier carton without shelf-lip or upright contact,
  rotates the right wrist to expose the side-gusset EAN-13 barcode, verifies weight/expiry
  compliance, and releases the carton cleanly inside the assigned tote bag.

## Flow
1. Call `robot.look("head", crop="shelf_center")` to confirm the printed French product title
   matches `robot.task` and localize the carton 3D center via `robot.find()` (2 eps, 4 demos).
2. Open right SwiftPicker wide (`opening=1.0`, `94.8 mm` gap) and move the right gripper TCP
   horizontally to a `16 cm` pre-grasp standoff in front of live `item.center` (2 eps).
3. Advance straight along bay normal to `item.center` (`+0.6 cm` pad-center offset), clamp
   gently (`gentle=True`, `<= 12.0 N`), lift `+3.5 cm` vertically, and retract `25 cm` straight
   out into the walkway before any lateral or downward motion (2 eps, 4 demos).
4. Call `robot.orient_scan()` (`+1.15 rad` wrist J7 roll), check compliance (`±8%` weight),
   pass through the right outer-flank waypoint, and release inside `Bag 1` (2 eps).

## Verified parameters
- SwiftPicker opening: `1.0` (`0.0 rad`, `94.8 mm`) pre-grasp; compliant carton clamp `0.54`
  (`-0.40` to `-0.42 rad`, `10-12 N <= 12.0 N`) with `-3 deg` slight downward pitch (4 demos).
- Un-weighting lift `+3.5 cm` above live `item.center`, walkway retract `-25 cm` along bay
  normal, and wrist J7 scan increment `+1.15` to `+1.20 rad` (2 eps, 4 demos).

## Common failures and fixes
- Pulling back before lifting `+3.5 cm` drags the carton base across the shelf lip; always
  un-weight vertically first, then retract horizontally along the bay normal (2 eps).
- Swinging directly from shelf height to the rear tote clips the torso; route through the
  outer-right-flank carry pose (`chest_clearance >= 24 cm`) before bag release (2 eps).

## Typical step costs
- Budget 16 turns. Clean execution completes in 4-5 REPL turns (~180-240 control steps across
  pre-grasp, clamp, lift+retract, wrist barcode scan, and Bag 1 release) (2 eps, 4 demos).
EOF

    cat > "$HEXASHELL_REPO/skills/carrefour/tier2_occluded_local_search.md" << '\''EOF'\''
# tier2_occluded_local_search

## Judging
- Detects partial lateral occlusion behind a vertical shelf upright, executes a bounded local
  AMR base search (`<= 0.30 m`) to align the right arm straight-on, picks the fragile carton
  within `F <= 12.0 N` without upright contact, and places it into the assigned bag.

## Flow
1. Inspect `robot.look("head")`: if the target carton is off-center or clipped by a vertical
   shelf upright, do not reach diagonally across the upright (2 eps).
2. Compute the lateral offset sign from the visible carton edge and call
   `robot.local_search(direction, radius_m)` with `radius_m <= 0.30` (typically `0.18 m`) so
   the right shoulder aligns directly opposite the target facing (2 eps).
3. Re-aim neck gaze, crop `head` to confirm the French title, and re-measure live `item.center`
   with `robot.find()` + `robot.look("right_wrist")` after the base shift settles (2 eps).
4. Approach horizontally (`16 cm` standoff -> pad straddle), clamp gently (`<= 10.5 N`), lift
   `+3.5 cm`, retract `25 cm` straight to walkway, scan, and stow in `Bag 2` (2 eps, 4 demos).

## Verified parameters
- Bounded search radius: strictly `0.05` to `0.30 m` (`0.18 m` centers laterally shifted bay
  facings) with `direction` in `{"left", "right"}` only (2 eps).
- Fragile biscuit box clamp: `opening=0.56` (`-0.38` to `-0.40 rad`, `~10 N <= 12.0 N`), `+3.5`
  cm vertical un-weighting lift, `-25 cm` straight walkway extraction (2 eps, 4 demos).

## Common failures and fixes
- Reaching before `local_search` drives the `"right_wrist"` camera or forearm into the vertical
  upright; always re-center the planar base whenever straight-line clearance is blocked (2 eps).
- Passing `radius_m > 0.30` triggers a parameter fault; clamp search step to `0.30 m` (2 eps).

## Typical step costs
- Budget 16 turns. Clean run takes 5-6 turns (~210-260 steps: occlusion check, `0.18 m` base
  nudge, re-localization, compliant pick, barcode scan, and Bag 2 drop) (2 eps, 4 demos).
EOF

    cat > "$HEXASHELL_REPO/skills/carrefour/tier2_distractor_ocr_gate.md" << '\''EOF'\''
# tier2_distractor_ocr_gate

## Judging
- Disambiguates visually similar dry-grocery bags via high-resolution French packaging OCR and
  rejects look-alike distractors with zero motor grasp chunks dispatched (`0` false picks).

## Flow
1. Before calling `robot.goto` or `robot.gripper` on any shelf bay, capture a tight high-res
   ROI zoom around the candidate package front label via `robot.look("head", zoom=True)` (2 eps).
2. Read the verbatim uppercase French product noun, category, and net weight printed on the
   package banner and compare token-by-token against `robot.task` (2 eps).
3. When the printed French product noun mismatches the requested item (for example `FARINE DE`
   `BLE` wheat flour vs `SUCRE PUR CANNE` cane sugar), classify the bay as a look-alike
   distractor immediately (2 eps).
4. Keep both arms at the ready pose (`0` pick chunks emitted) and invoke
   `robot.reject_distractor(ocr_text=banner)` so the episode completes cleanly without calling
   `finish` (whose status enum is strictly `no_budget`, `stuck`, or `keep_partial`) (2 eps).

## Verified parameters
- Tight ROI zoom factor: `2.5x` to `4.0x` crop around the detected package bounding box or
  reticle center so French typography and weight text span `>= 180 px` width (2 eps).
- Motor gate invariant: `0` arm extension steps when French noun tokens disagree (2 eps).

## Common failures and fixes
- Matching only bag color (`white/blue`) and `1kg` weight on uncropped `448x448` views causes
  false picks on adjacent baking staples; never grasp without reading the zoomed title (2 eps).
- Treating an emerald reticle candidate as ground truth when OCR disagrees logs a parameter
  fault; explicit French label verification always overrides coarse color similarity (2 eps).

## Typical step costs
- Budget 16 turns. Distractor rejection finishes in 2 turns (`0` motor chunks: turn 1 ROI zoom
  crop + OCR comparison, turn 2 `robot.reject_distractor` completion) (2 eps).
EOF

    cat > "$HEXASHELL_REPO/skills/carrefour/tier1_shadow_zsquat_pick.md" << '\''EOF'\''
# tier1_shadow_zsquat_pick

## Judging
- Perceives deeply recessed (`~25 cm`) bottom-tier packages under `<120 lux` overhang shadow
  and executes a collision-free whole-body Z-squat grasp and extraction within `F <= 12.0 N`.

## Flow
1. Whenever the target item is on Tier 1 (bottom deck), command `robot.squat(depth="deep")` and
   downward neck pitch (`+24 deg`) *before* running visual detection (2 eps, 4 demos).
2. Capture a tight zoomed ROI crop (`robot.look("head", zoom=True)`) around the shadowed recess
   (or emerald reticle) to defeat `<120 lux` full-frame token starvation and verify OCR (2 eps).
3. Confirm live `item.center` via `robot.find()`, open jaws wide (`opening=1.0`), and approach
   nearly horizontally (`-6` to `-8 deg` pitch) from a `16 cm` walkway standoff while keeping
   elbow links outside the shelf-lip keep-out plane (2 eps, 4 demos).
4. Straddle the recessed package, clamp gently (`<= 12.0 N`), lift **only `+3.5 cm`** (avoiding
   the Tier-2 ceiling above), retract `25 cm` straight out to the walkway *before* standing up,
   then scan and stow in `Bag 1` (2 eps, 4 demos).

## Verified parameters
- Deep torso Z-squat via `robot.squat(depth="deep")` lowers shoulder height by `~35 cm` while
  `robot.gaze(pitch_deg=24.0)` pitches the head `+24 deg` into the shadowed deck (2 eps, 4 demos).
- In-bay vertical lift cap: `+3.0` to `+4.0 cm` maximum until the right wrist jaws clear the
  shelf lip by `>= 20 cm` along the walkway normal (2 eps, 4 demos).

## Common failures and fixes
- Reaching Tier 1 with an upright torso saturates shoulder/elbow limits and slams the forearm
  into the Tier-2 overhang lip; always squat first and un-squat only after walkway exit (2 eps).
- Lifting `> 8 cm` inside the recessed bay hits the underside of Tier 2; keep lift `<= 4 cm`
  until horizontal extraction completes (2 eps).

## Typical step costs
- Budget 16 turns. Clean Z-squat pick + scan + Bag 1 stow completes in 5-6 turns (~240-300
  steps including squat transition and horizontal bay extraction) (2 eps, 4 demos).
EOF

    cat > "$HEXASHELL_REPO/skills/carrefour/tier2_oos_substitute_recovery.md" << '\''EOF'\''
# tier2_oos_substitute_recovery

## Judging
- Recognizes an empty out-of-stock (OOS) shelf facing without grasping the shelf rupture tag,
  invokes `robot.recover_oos` with the authorized catalog substitute and human escalation flag,
  and cleanly picks, scans, and bags the adjacent in-stock substitute item.

## Flow
1. Zoom into the target bay with `robot.look("head", zoom=True)` and check depth/3D volume
   above the shelf deck (`robot.find()`) (2 eps).
2. If the bay deck is bare or shows only a flat red `RUPTURE / OOS` price-rail tag with zero
   3D package volume, block any grasp on that slot immediately (2 eps).
3. Call `robot.recover_oos(failure_reason="OUT_OF_STOCK_EMPTY_FACING", substitute_sku=sub_id,`
   `escalate_to_human=True)` using the same-category in-stock substitute from mission catalog
   metadata (2 eps).
4. Reposition laterally (`local_search` / waypoint shift) to face the substitute bay, verify
   its French front title via zoomed ROI crop, and execute the standard horizontal pick, wrist
   scan, and assigned `Bag 2` placement (2 eps, 4 demos).

## Verified parameters
- Empty-facing test: zero segmented carton mask above the shelf support plane (`height < 2 cm`
  indicates flat shelf rail/rupture tag rather than a pickable product) (2 eps).
- Recovery contract requires all three fields: `failure_reason="OUT_OF_STOCK_EMPTY_FACING"`,
  valid `substitute_sku`, and `escalate_to_human=True` (2 eps).

## Common failures and fixes
- Treating the high-contrast red OOS tag as a small box causes empty-air or shelf-lip grasps;
  require 3D carton extent (`>= 6 cm` height) before arm entry (2 eps).
- Omitting `escalate_to_human=True` or skipping physical substitute fulfillment leaves the
  multi-order manifest incomplete; always log recovery then pick the substitute (2 eps).

## Typical step costs
- Budget 16 turns. OOS detection + recovery tool call + substitute pick/scan/bag completes in
  5-7 turns (~220-280 motor steps) (2 eps, 4 demos).
EOF

    cat > "$HEXASHELL_REPO/skills/carrefour/full_5sku_multiorder_mission.md" << '\''EOF'\''
# full_5sku_multiorder_mission

## Judging
- Completes the full multi-order dry-grocery mission in a strictly monotonic single pass per
  aisle (`0` aisle revisits), satisfying OCR distractor rejection, bounded local search, Tier-1
  Z-squat reach, OOS substitute recovery, `F <= 12.0 N` clamping, and exact `Bag 1`/`Bag 2` sort.

## Flow
1. Call `robot.mission_info()` first, group requested items by aisle, and sort bays monotonically
   along each aisle so every aisle is entered and exited **at most once** (2 eps).
2. At every bay, run zoomed `head` ROI inspection before moving the arm: (a) if empty/red OOS
   tag, call `robot.recover_oos(..., escalate_to_human=True)` and shift to the substitute; (b) if
   French title mismatches target, call `robot.reject_distractor(...)` with `0` pick chunks; (c)
   if an upright partially occludes the facing, run `robot.local_search` (`<= 0.30 m`) (2 eps).
3. For Tier-1 bays, engage `squat(depth="deep")` + downward gaze before grounding and keep
   in-bay lift `<= 4 cm`; for all picks, open wide (`1.0`), clamp gently (`<= 12.0 N`), lift
   `+3.5 cm`, and retract `25 cm` horizontally to the walkway (2 eps, 4 demos).
4. After walkway exit, run `robot.orient_scan()` + weight/expiry checks, verify the mapped
   customer container (`Bag 1` vs `Bag 2`), and release via the outer-flank waypoint (2 eps).

## Verified parameters
- Topological invariant: `visited_aisles` transitions monotonically (`Aisle_10` all bays ->
  single 180 deg concourse transit -> `Aisle_11` all bays; `0` backtracks) (2 eps).
- Force & search bounds: clamp `<= 12.0 N` (`opening ~0.54-0.56`), `local_search <= 0.30 m`,
  wrist J7 barcode scan `+1.15` to `+1.20 rad` (2 eps, 4 demos).

## Common failures and fixes
- Following raw manifest list order across alternating aisles triggers a non-monotonic revisit
  fault on `robot.navigate`; always group by aisle before first navigation (2 eps).
- Dropping Customer 1 and Customer 2 items into the same bag fails multi-order accuracy; check
  the `sku -> bag` dictionary right before every `place_bag` call (2 eps).

## Typical step costs
- Budget 16 turns per bay (or 6 calls in Mode B `/act` harness). Full 5-SKU mission executes
  4 physical picks + 1 OCR reject + 1 OOS recovery cleanly in ~850-1050 steps (2 eps, 4 demos).
EOF
  '
```

#### Step 2.3 — Run Structural Skill Linter (`scripts/lint_skills.py` `[EXISTING LOCAL]`) & Anti-Leakage Observability Auditor (`scripts/audit_carrefour_skills.py` `[PROPOSED NEW]`)
Verify structural compliance, write `skills/carrefour/manifest.json` `[PROPOSED NEW]`, confirm SHA-256 parity, and verify zero hardcoded coordinates or test-seed contamination:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    cd "$HEXASHELL_REPO"

    # 1. Structural & provenance check + write SHA-256 manifest.json using [EXISTING LOCAL] lint_skills.py:
    "$HEXASHELL_PYTHON" scripts/lint_skills.py skills/carrefour --write-manifest
    "$HEXASHELL_PYTHON" scripts/lint_skills.py skills/carrefour --check-manifest

    # 2. Observability & anti-leakage audit (zero world XYZ, zero pixel UV, zero MJCF IDs, zero test runs):
    "$HEXASHELL_PYTHON" scripts/audit_carrefour_skills.py skills/carrefour \
      --runs-root "$CARREFOUR_ROOT/runs" \
      --assert-no-test-runs
  '
```

#### Step 2.4 — Validate `skills=true` on `SPLIT=train` (`seeds 100, 101`), Visualize Videos & Cryptographically Freeze `manifest.json`
Re-run `SPLIT=train` (`seeds 100, 101`) with `skills=true` to verify all 5 Stage 1 failure modes are eliminated in the rendered train videos, then write `carrefour_manifest_freeze.json` `[REMOTE VM DISK: sugnet-dm05-genie-disk]` and set `skills/carrefour/` read-only (`chmod 444`) **before** any held-out `SPLIT=test` (`seeds 0, 1, 2`) evaluation begins:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    cd "$HEXASHELL_REPO"

    # 1. Validate skills=true on SPLIT=train (seeds 100, 101) across T1..T6:
    for SEED in 100 101; do
      for TASK in \
        tier3_nominal_pick_scan_bag \
        tier2_occluded_local_search \
        tier2_distractor_ocr_gate \
        tier1_shadow_zsquat_pick \
        tier2_oos_substitute_recovery \
        full_5sku_multiorder_mission; do
        "$HEXASHELL_PYTHON" -m hexashell.benches.run \
          --bench carrefour \
          --task "$TASK" \
          --seed "$SEED" \
          --split train \
          --python "$HEXASHELL_CARREFOUR_PYTHON" \
          --env-file "$HEXASHELL_CARREFOUR_ENV" \
          --egl 2 \
          --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
          --set skills=true \
          --out "$CARREFOUR_ROOT/runs/carrefour_stage2_train_skills"
      done
    done

    # 2. Render Stage 2 train validation videos (rollout_tiled.mp4 + rollout_4panel.mp4):
    "$HEXASHELL_PYTHON" "$HEXASHELL_REPO/scripts/render_carrefour_videos.py" \
      --runs-dir "$CARREFOUR_ROOT/runs/carrefour_stage2_train_skills" \
      --explorer-out "$CARREFOUR_ROOT/runs/carrefour_stage2_train_skills/stage2_explorer.html"

    # 3. Freeze skills/carrefour/manifest.json (SHA-256 attestation + chmod 444) prior to Stage 3 test runs:
    "$HEXASHELL_PYTHON" -c "
import datetime, hashlib, json
from pathlib import Path
m = Path(\"$HEXASHELL_REPO/skills/carrefour/manifest.json\")
freeze = {
    \"frozen_at_utc\": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    \"manifest_path\": str(m),
    \"manifest_sha256\": hashlib.sha256(m.read_bytes()).hexdigest(),
    \"files\": json.loads(m.read_text())[\"files\"],
    \"held_out_test_seeds_untouched\": [0, 1, 2],
}
out = Path(\"$CARREFOUR_ROOT/runs/carrefour_manifest_freeze.json\")
out.write_text(json.dumps(freeze, indent=2) + chr(10))
print(\"FROZEN MANIFEST SHA-256:\", freeze[\"manifest_sha256\"])
"
    chmod 444 "$HEXASHELL_REPO/skills/carrefour/"*.md "$HEXASHELL_REPO/skills/carrefour/manifest.json"
  '
```

---

### 5.4 Tutorial Stage 3 — Post-Skill Held-Out Evaluation & Paired Rollout Video Visualization

With `skills/carrefour/` `[PROPOSED NEW]` frozen read-only on `sugnet-dm05-genie-disk`, Stage 3 runs a controlled paired evaluation (`skills=false` vs. `skills=true`) on the **held-out `SPLIT=test` seeds (`0, 1, 2`)** across both Mode A (`hexashell.benches.run --bench carrefour`) and Mode B (`benchmarks.run_suite --vla-mode http --configs config_d config_e`), then renders synchronized side-by-side H.264 rollout videos and interactive scorecards.

#### Step 3.1 — Launch Paired Baseline (`:8020`, `skills=false`) & Skill-Enabled (`:8021`, `skills=true`) `/act` Microservices
Verify the pre-test freeze hash and start two dedicated FastAPI `/act` servers on `sugnet-dm05-genie-disk` so Mode B `run_suite` can evaluate both conditions back-to-back under identical system conditions:

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh
    cd "$HEXASHELL_REPO"

    # Verify manifest.json matches pre-test freeze before unlocking --allow-test:
    "$HEXASHELL_PYTHON" scripts/lint_skills.py skills/carrefour --check-manifest

    pkill -f "hexashell\.benches\.carrefour\.vla_service.*--port 8020" || true
    pkill -f "hexashell\.benches\.carrefour\.vla_service.*--port 8021" || true

    # Port 8020: Held-out test baseline (skills=false)
    PYTHONPATH="$HEXASHELL_REPO:$CARREFOUR_BENCH_DIR" \
    HEXASHELL_SKILLS=false \
    nohup "$HEXASHELL_PYTHON" -m hexashell.benches.carrefour.vla_service \
      --host 127.0.0.1 --port 8020 \
      --name hexashell_gemini4_noskills \
      --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
      --split test --allow-test \
      --results "$CARREFOUR_ROOT/runs/carrefour_stage3_test_noskills/act_episodes" \
      > "$CARREFOUR_ROOT/logs/vla_service_8020_stage3.log" 2>&1 &

    # Port 8021: Held-out test skill-enabled (skills=true, verified against frozen manifest.json)
    PYTHONPATH="$HEXASHELL_REPO:$CARREFOUR_BENCH_DIR" \
    HEXASHELL_SKILLS=true \
    nohup "$HEXASHELL_PYTHON" -m hexashell.benches.carrefour.vla_service \
      --host 127.0.0.1 --port 8021 \
      --name hexashell_gemini4_skills \
      --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
      --split test --allow-test \
      --results "$CARREFOUR_ROOT/runs/carrefour_stage3_test_skills/act_episodes" \
      > "$CARREFOUR_ROOT/logs/vla_service_8021_stage3.log" 2>&1 &

    sleep 5
    curl -sf http://127.0.0.1:8020/health; echo
    curl -sf http://127.0.0.1:8021/health; echo
  '
```

#### Step 3.2 — Execute Paired Held-Out `SPLIT=test` (`seeds 0, 1, 2`) Evaluations (Mode A + Mode B) & Verify Manifest Invariance

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh

    # 1. Mode A Paired Closed-Loop Evaluation across T1..T6 on held-out seeds 0, 1, 2 (18 + 18 = 36 episodes):
    cd "$HEXASHELL_REPO"
    for MODE in noskills skills; do
      FLAG=$([[ "$MODE" == "skills" ]] && echo "true" || echo "false")
      OUT_DIR="$CARREFOUR_ROOT/runs/carrefour_stage3_test_${MODE}"
      for SEED in 0 1 2; do
        for TASK in \
          tier3_nominal_pick_scan_bag \
          tier2_occluded_local_search \
          tier2_distractor_ocr_gate \
          tier1_shadow_zsquat_pick \
          tier2_oos_substitute_recovery \
          full_5sku_multiorder_mission; do
          "$HEXASHELL_PYTHON" -m hexashell.benches.run \
            --bench carrefour \
            --task "$TASK" \
            --seed "$SEED" \
            --split test \
            --python "$HEXASHELL_CARREFOUR_PYTHON" \
            --env-file "$HEXASHELL_CARREFOUR_ENV" \
            --egl 2 \
            --config "$HEXASHELL_REPO/config/carrefour_vertex.yml" \
            --set "skills=${FLAG}" \
            --out "$OUT_DIR"
        done
      done
    done

    # 2. Mode B Official PLUG_IN_YOUR_VLA.md Suite (config_d & config_e, seeds 0..2, closed-loop VLA scoring):
    #    (Use --brain-mode live when GEMINI_API_KEY is set in $CARREFOUR_ROOT/env/carrefour_live.env,
    #     or --brain-mode mock to isolate Layer-3 VLA execution with zero AI Studio key.)
    cd "$CARREFOUR_BENCH_DIR"
    BRAIN_MODE="mock"
    if [[ -f "$CARREFOUR_ROOT/env/carrefour_live.env" ]]; then
      set -a; source "$CARREFOUR_ROOT/env/carrefour_live.env"; set +a
      [[ -n "${GEMINI_API_KEY:-}" ]] && BRAIN_MODE="live"
    fi

    VLA_CLOSED_LOOP_CHUNKS=6 "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.run_suite \
      --trials 3 \
      --brain-mode "$BRAIN_MODE" \
      --vla-mode http \
      --vla-backend hexashell_gemini4_noskills \
      --vla-url http://127.0.0.1:8020/act \
      --vla-timeout-s 180 \
      --configs config_d config_e \
      --output-dir "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_noskills"

    VLA_CLOSED_LOOP_CHUNKS=6 "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.run_suite \
      --trials 3 \
      --brain-mode "$BRAIN_MODE" \
      --vla-mode http \
      --vla-backend hexashell_gemini4_skills \
      --vla-url http://127.0.0.1:8021/act \
      --vla-timeout-s 180 \
      --configs config_d config_e \
      --output-dir "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_skills"

    # 3. Post-run cryptographic verification that manifest.json never mutated during held-out evaluation:
    "$HEXASHELL_PYTHON" -c "
import hashlib, json
from pathlib import Path
freeze = json.loads(Path(\"$CARREFOUR_ROOT/runs/carrefour_manifest_freeze.json\").read_text())
cur = hashlib.sha256(Path(freeze[\"manifest_path\"]).read_bytes()).hexdigest()
exp = freeze[\"manifest_sha256\"]
assert cur == exp, f\"Manifest drift: {cur} != {exp}\"
print(\"POST-EVAL MANIFEST INVARIANCE VERIFIED:\", cur)
"
  '
```

#### Step 3.3 — Render Post-Skill H.264 Videos, Side-by-Side Comparisons & Interactive Dashboards on `sugnet-dm05-genie-disk`
Render per-episode `rollout_tiled.mp4` (`640×702`), 4-panel HUD `rollout_4panel.mp4` (`1920×1080`), synchronized side-by-side `comparison_<task>_s<seed>.mp4` (`skills=false` on the left vs. `skills=true` on the right), standalone `carrefour_episode_explorer.html` `[PROPOSED NEW]`, and Carrefour's `carrefour_benchmark_dashboard.html` (`physical-ai/Carrefour/vla-benchmarks/benchmarks/export_dashboard_html.py` `[EXISTING LOCAL]`):

```bash
gcloud compute ssh sugnet-dm05-genie-vm \
  --project=octo-physical-ai \
  --zone=us-central1-b \
  --tunnel-through-iap \
  --command='
    set -euo pipefail
    source /mnt/disks/agibot/carrefour_workspace/env/carrefour_env.sh

    # 1. Render per-episode H.264 MP4s + side-by-side (noskills | skills) MP4s + carrefour_episode_explorer.html:
    "$HEXASHELL_PYTHON" "$HEXASHELL_REPO/scripts/render_carrefour_videos.py" \
      --allow-test \
      --noskills-dir "$CARREFOUR_ROOT/runs/carrefour_stage3_test_noskills" \
      --skills-dir "$CARREFOUR_ROOT/runs/carrefour_stage3_test_skills" \
      --comparisons-out "$CARREFOUR_ROOT/runs/comparisons" \
      --explorer-out "$CARREFOUR_ROOT/runs/carrefour_episode_explorer.html"

    # 2. Export official 1920x1080 4-panel 5-SKU rollout MP4s (named carrefour_5sku_4panel_rollout.mp4
    #    to match export_dashboard_html.py:707,793,827) & HTML dashboards for BOTH noskills and skills:
    cd "$CARREFOUR_BENCH_DIR"
    "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.export_rollout_video \
      --seed 0 \
      --vla-mode http \
      --vla-backend hexashell_gemini4_noskills \
      --vla-url http://127.0.0.1:8020/act \
      --vla-timeout-s 180 \
      --mock-brain \
      --output "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_noskills/carrefour_5sku_4panel_rollout.mp4"

    "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.export_dashboard_html \
      --scorecard "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_noskills/benchmark_scorecard.json" \
      --output "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_noskills/carrefour_benchmark_dashboard.html"

    "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.export_rollout_video \
      --seed 0 \
      --vla-mode http \
      --vla-backend hexashell_gemini4_skills \
      --vla-url http://127.0.0.1:8021/act \
      --vla-timeout-s 180 \
      --mock-brain \
      --output "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_skills/carrefour_5sku_4panel_rollout.mp4"

    "$HEXASHELL_CARREFOUR_PYTHON" -m benchmarks.export_dashboard_html \
      --scorecard "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_skills/benchmark_scorecard.json" \
      --output "$CARREFOUR_ROOT/vla_outputs/hexashell_gemini4_skills/carrefour_benchmark_dashboard.html"
  '
```

#### Step 3.4 — Visualize Paired Videos & Compare Pre-Skill vs. Post-Skill Scorecards
Stream directly over the IAP tunnel from Step 1.4 (`http://localhost:18770/runs/carrefour_episode_explorer.html` and `http://localhost:18770/vla_outputs/hexashell_gemini4_skills/carrefour_benchmark_dashboard.html`), or sync the Stage 3 artifacts into `/usr/local/google/home/sugnet/HexaShell/runs/carrefour/` `[PROPOSED NEW]` for offline viewing on `http://ski-sugnet.c.googlers.com:18765/carrefour/`:

```bash
# Sync Stage 3 held-out rollout videos (preserving carrefour_stage3_test_* directory names), comparisons, and scorecards to local :18765 gallery:
mkdir -p /usr/local/google/home/sugnet/HexaShell/runs/carrefour/{carrefour_stage3_test_noskills,carrefour_stage3_test_skills,comparisons,vla_outputs}
rsync -az --info=progress2 \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/runs/carrefour_episode_explorer.html \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/carrefour_episode_explorer.html

rsync -az --info=progress2 \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/runs/carrefour_stage3_test_noskills/ \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/carrefour_stage3_test_noskills/

rsync -az --info=progress2 \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/runs/carrefour_stage3_test_skills/ \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/carrefour_stage3_test_skills/

rsync -az --info=progress2 \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/runs/comparisons/ \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/comparisons/

rsync -az --info=progress2 \
  -e "gcloud compute ssh --project=octo-physical-ai --zone=us-central1-b --tunnel-through-iap --" \
  sugnet-dm05-genie-vm:/mnt/disks/agibot/carrefour_workspace/vla_outputs/ \
  /usr/local/google/home/sugnet/HexaShell/runs/carrefour/vla_outputs/

# Print side-by-side quantitative scorecard delta (skills=false vs locked skills=true across A1..A8):
/usr/local/google/home/sugnet/HexaShell/.venvs/hexashell/bin/python -c '
import json
from pathlib import Path
root = Path("/usr/local/google/home/sugnet/HexaShell/runs/carrefour/vla_outputs")
for cfg in ("config_d", "config_e"):
    b = json.loads((root / "hexashell_gemini4_noskills/benchmark_scorecard.json").read_text())[cfg]
    s = json.loads((root / "hexashell_gemini4_skills/benchmark_scorecard.json").read_text())[cfg]
    cname = s["config_name"]
    print(f"=== {cfg}: {cname} ===")
    for k in (
        "clean_episode_rate", "vla_faults", "brain_faults", "mission_order_accuracy",
        "level2_tier1_recall", "distractor_rejection_rate", "local_search_recovery_rate",
        "oos_recovery_rate", "multi_order_bag_accuracy", "compliance_accuracy",
        "tool_sequence_f1", "max_clamp_force_n_p95", "shelf_lip_collision_rate", "mean_vla_chunk_latency_ms"
    ):
        print(f"  {k:28s}: noskills={b.get(k)}  ->  skills={s.get(k)}")
'
```

When reviewing the Stage 3 side-by-side videos (`comparison_<task>_s<seed>.mp4`) and `benchmark_scorecard.json` diffs, confirm the expected skill-driven improvements across every ability:
- **`A1` & `A8` (`full_5sku_multiorder_mission`)**: Zero non-monotonic `navigate_to_waypoint` faults (`mission_order_accuracy = 1.0`), exact `Bag 1` / `Bag 2` separation (`multi_order_bag_accuracy = 1.0`), and `tool_sequence_f1` climbing to `1.0`.
- **`A2` & `A7` (`tier3_nominal_pick_scan_bag`)**: Clean `+3.5 cm` vertical un-weighting + `-25 cm` horizontal extraction (`shelf_lip_collision_rate = 0.0`), `max_clamp_force_n_p95 <= 12.0 N`, and visible `+1.15 rad` wrist-J7 barcode rotation in Panel 03.
- **`A3` (`tier2_occluded_local_search`)**: AMR base shifts `+0.18 m` (`<= 0.30 m`) *before* arm entry, eliminating `aisle10_upright_mid` forearm collisions (`local_search_recovery_rate = 1.0`).
- **`A4` (`tier2_distractor_ocr_gate`)**: Tight ROI zoom reads `"FARINE DE BLE"`, rejects the distractor with `0` `/act` motor chunks (`distractor_rejection_rate = 1.0`), and proceeds directly to Tier-1 `"SUCRE PUR CANNE"`.
- **`A5` (`tier1_shadow_zsquat_pick`)**: Coupled active torso Z-squat + `+24°` neck pitch exposes the `<120 lux` recessed sugar bag (`level2_tier1_recall = 1.0`) and keeps in-bay lift `<= 4 cm` beneath the Tier-2 overhang.
- **`A6` (`tier2_oos_substitute_recovery`)**: Empty `SKU_SUGAR_CUBES_500G` slot triggers `handle_recovery(..., substitute_sku="SKU_POWDERED_SUGAR_500G", escalate_to_human=True)` (`oos_recovery_rate = 1.0`) followed by clean substitute fulfillment into `Bag 2`.
