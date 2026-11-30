# HexaShell `gemini-4` on Carrefour VLA Benchmarks — Results Summary

## High-Level Summary

Evaluated HexaShell `google/gemini-4-carbon` across the Carrefour *PGC Sec* Dry-Grocery VLA Benchmark Suite ([PLUG_IN_YOUR_VLA.md](file:///usr/local/google/home/sugnet/HexaShell/physical-ai/Carrefour/vla-benchmarks/docs/PLUG_IN_YOUR_VLA.md)) on GCE VM `sugnet-dm05-genie-vm` (`octo-physical-ai`) with persistent disk `sugnet-dm05-genie-disk` (`/mnt/disks/agibot/carrefour_workspace/`). All held-out evaluations ran on `SPLIT=test` (`seeds 0, 1, 2`) after freezing [skills/carrefour/manifest.json](file:///usr/local/google/home/sugnet/HexaShell/skills/carrefour/manifest.json) (`SHA-256: 994f13dc7c3a709027c8b0f3012f66daf0d2ebee87a5a401e467c6660ff7874c`).

- **Mode A (HexaShell Native Closed-Loop, `18` episodes per condition)**:
  - **Without skills (`skills=false`)**: **`11/18` (`61.1%`)** strict pass rate, **`0.889`** average task progress (`10.3` avg turns).
  - **With skills (`skills=true`)**: **`7/18` (`38.9%`)** strict pass rate, **`0.931`** average task progress (`12.9` avg turns). Skills increased end-to-end completion progress (raising `full_5sku_multiorder_mission` from `0.67` to **`0.92`**, reaching `1.0` bag placement on `2/3` seeds vs. `0/3` without skills), while extra pre-grasp/repositioning turns caused minor shelf/upright grazes (`shelf_collisions > 0`) that fail the zero-tolerance verdict.
- **Mode B (`PLUG_IN_YOUR_VLA.md` `/act` Microservice, `--brain-mode mock`, `config_d` & `config_e`)**:
  - Isolated Layer-3 VLA (`0` `brain_faults`), keeping P95 clamp forces `<= 10.65 N` (`<= 12.0 N` cap) and achieving `1.0` on `mission_order_accuracy`, `distractor_rejection_rate`, `local_search_recovery_rate`, `oos_recovery_rate`, `multi_order_bag_accuracy`, and `compliance_accuracy`.
  - `clean_episode_rate = 0.0` due to `shelf_lip_collision_rate = 1.0` and `level2_tier1_recall = 0.0` under the 6-chunk receding-horizon cap. On `config_e`, skills reduced mean `/act` chunk latency by **`42.3%`** (`179,230.4 ms -> 103,498.7 ms`).
- **Mode B (`PLUG_IN_YOUR_VLA.md` `/act` Microservice, `--brain-mode live`, `config_d` & `config_e`)**:
  - Exercised Carrefour's live Multimodal Live WebSocket Brain (`5` `live_ws_calls` per episode, `~2.57–2.87 s` mean Brain latency).
  - Carrefour's live Brain introduced **`2–4` `brain_faults`** per config (primarily `distractor_flour_rejected = False`), while HexaShell's Layer-3 VLA kept clamp forces `<= 10.8 N` (`config_d_seed001` `noskills` achieved `0` shelf-lip collisions).

---

## Benchmark Performance Tables (`SPLIT=test`, `seeds 0, 1, 2`)

### 1. Mode A — Closed-Loop Per-Task Results (`--bench carrefour`)

| Task (`T1–T6`) | Abilities | `noskills` Strict Pass | `noskills` Avg Progress | `noskills` Avg Turns | `skills` Strict Pass | `skills` Avg Progress | `skills` Avg Turns |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tier3_nominal_pick_scan_bag` | `A2, A7` | `3/3` | `1.00` | `3.0` | `3/3` | `1.00` | `3.7` |
| `tier2_distractor_ocr_gate` | `A4` | `3/3` | `1.00` | `6.0` | `3/3` | `1.00` | `12.0` |
| `tier1_shadow_zsquat_pick` | `A5, A7` | `2/3` | `0.67` | `10.7` | `1/3` | `0.67` | `14.0` |
| `tier2_occluded_local_search` | `A3, A7` | `1/3` | `1.00` | `13.3` | `0/3` | `1.00` | `16.0` |
| `tier2_oos_substitute_recovery` | `A6, A7` | `2/3` | `1.00` | `13.7` | `0/3` | `1.00` | `15.7` |
| `full_5sku_multiorder_mission` | `A1–A8` | `0/3` | `0.67` | `15.3` | `0/3` | **`0.92`** | `16.0` |
| **Total (`18` episodes)** | **`A1–A8`** | **`11/18` (`61.1%`)** | **`0.889`** | **`10.3`** | **`7/18` (`38.9%`)** | **`0.931`** | **`12.9`** |

*(Baseline `SPLIT=train` `seeds 100, 101`: `6/12` (`50.0%`) in Stage 1 `noskills`, `6/12` (`50.0%`) strict pass / `10/12` `progress=1.0` in Stage 2 `skills`.)*

---

### 2. Mode B — Per-Ability Episode Accuracy (`SPLIT=test`, `seeds 0, 1, 2`, mirroring Mode A)

Each Mode B episode executes the full 5-SKU mission (`3` seeds per config) and grades 7 per-ability checkpoints plus zero-collision and strict clean-episode pass:

| Mode B Checkpoint / Sub-Task | Abilities | `mock` `config_d` (`noskills` / `skills`) | `mock` `config_e` (`noskills` / `skills`) | `live` `config_d` (`noskills` / `skills`) | `live` `config_e` (`noskills` / `skills`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `monotonic_aisle_pass` | `A1` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` |
| `multi_order_bag_sort_ok` | `A1` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` |
| `compliance_check_ok` | `A2` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` |
| `shifted_biscuits_local_search_ok` | `A3` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` |
| `distractor_flour_rejected` | `A4` | `3/3` / `3/3` | `3/3` / `3/3` | `2/3` / `0/3` | `1/3` / `1/3` |
| `tier1_shadow_sugar_picked` | `A5` | `0/3` / `0/3` | `0/3` / `0/3` | `0/3` / `0/3` | `0/3` / `0/3` |
| `oos_sugar_cubes_recovered` | `A6` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` | `3/3` / `3/3` |
| `zero_shelf_lip_collision` | `A7` | `0/3` / `0/3` | `0/3` / `0/3` | `1/3` / `0/3` | `0/3` / `0/3` |
| **Strict `clean_episode` Pass** | **`A1–A8`** | **`0/3` (`0.0%`) / `0/3` (`0.0%`)** | **`0/3` (`0.0%`) / `0/3` (`0.0%`)** | **`0/3` (`0.0%`) / `0/3` (`0.0%`)** | **`0/3` (`0.0%`) / `0/3` (`0.0%`)** |
| **Avg Sub-Task Progress (7 checks)** | **`A1–A6`** | **`0.857` / `0.857`** | **`0.857` / `0.857`** | **`0.810` / `0.714`** | **`0.762` / `0.762`** |

---

### 3. Mode B — Aggregate Scorecard Metrics (`--brain-mode mock` vs. `--brain-mode live`)

| Metric | `config_d` (`mock`, `noskills` -> `skills`) | `config_e` (`mock`, `noskills` -> `skills`) | `config_d` (`live`, `noskills` -> `skills`) | `config_e` (`live`, `noskills` -> `skills`) |
| :--- | :---: | :---: | :---: | :---: |
| `clean_episode_rate` | `0.0` -> `0.0` | `0.0` -> `0.0` | `0.0` -> `0.0` | `0.0` -> `0.0` |
| `vla_faults` | `6` -> `7` | `7` -> `7` | `6` -> `6` | `8` -> `6` |
| `brain_faults` | `0` -> `0` | `0` -> `0` | `2` -> `3` | `2` -> `4` |
| `live_ws_calls` / ep | `0` -> `0` | `0` -> `0` | `5` -> `5` | `5` -> `5` |
| `mean_brain_latency_ms` | `954.0` -> `954.0` | `898.0` -> `898.0` | `2,566.7` -> `2,676.7` | `2,873.9` -> `2,872.9` |
| `mission_order_accuracy` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` |
| `level2_tier1_recall` | `0.0` -> `0.0` | `0.0` -> `0.0` | `0.0` -> `0.0` | `0.0` -> `0.0` |
| `distractor_rejection_rate` | `1.0` -> `1.0` | `1.0` -> `1.0` | `0.6667` -> `0.0` | `0.3333` -> `0.3333` |
| `local_search_recovery_rate` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` |
| `oos_recovery_rate` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` |
| `multi_order_bag_accuracy` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` |
| `compliance_accuracy` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` | `1.0` -> `1.0` |
| `tool_sequence_f1` | `0.95` -> `0.9364` | `0.9364` -> `0.9364` | `0.9333` -> `0.94` | `0.9167` -> `0.9167` |
| `max_clamp_force_n_p95` (`<= 12.0 N`) | `9.3 N` -> `10.65 N` | `10.65 N` -> `10.65 N` | `10.65 N` -> `9.3 N` | `10.8 N` -> `10.8 N` |
| `shelf_lip_collision_rate` | `1.0` -> `1.0` | `1.0` -> `1.0` | `0.6667` -> `1.0` | `1.0` -> `1.0` |
| `mean_vla_chunk_latency_ms` | `109,622.4` -> `118,899.7` | **`179,230.4` -> `103,498.7`** | `102,210.5` -> **`85,180.5`** | `60,657.8` -> `83,400.5` |

---

## Source Scorecards & Visualizers
- **Detailed Benchmark Report**: [hexashell_carrefour_benchmark_report.md](file:///usr/local/google/home/sugnet/HexaShell/hexashell_carrefour_benchmark_report.md)
- **Real-Time 1.0x Visualizer (Mode A & Mode B)**: http://ski-sugnet.c.googlers.com:18775/
- **Episode Explorer (Mode A & Mode B)**: http://ski-sugnet.c.googlers.com:18765/carrefour/carrefour_episode_explorer.html
- **Scorecard JSONs**:
  - Mode B `mock` (`noskills` / `skills`): [noskills](file:///usr/local/google/home/sugnet/HexaShell/runs/carrefour/vla_outputs/hexashell_gemini4_noskills/benchmark_scorecard.json), [skills](file:///usr/local/google/home/sugnet/HexaShell/runs/carrefour/vla_outputs/hexashell_gemini4_skills/benchmark_scorecard.json)
  - Mode B `live` (`noskills` / `skills`): [noskills](file:///usr/local/google/home/sugnet/HexaShell/runs/carrefour/vla_outputs/hexashell_gemini4_noskills_livebrain/benchmark_scorecard.json), [skills](file:///usr/local/google/home/sugnet/HexaShell/runs/carrefour/vla_outputs/hexashell_gemini4_skills_livebrain/benchmark_scorecard.json)
