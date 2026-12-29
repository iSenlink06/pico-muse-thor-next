# pico-muse-thor-next (`sm_110a` / DRIVE Thor 64GB)

> ⚠️ **64 GB Thor 主机内存 / Swap / 防死机硬性护栏（任何手动或 AI 部署前必读）**
> 1. **64 GB DRIVE/Jetson Thor 上 Linux 实际可见内存仅 `~58.67 GiB`（`MemTotal`）**，且常运行 `PREEMPT_RT`（`linux-rt`）实时内核，默认 `Swap: 0B`。`pico-muse`（`8×1M Q8_0`）GPU 大页实占 `~46.03 GiB`，另需 **`~6.1–6.3 GiB`** 普通 4KB 主机内存（RSS：202K 词表 + safetensors 暂存 + 线程）。无 Swap 时锁 `>= 46 GiB` 大页，权重页缓存与运行时压力会饿死 `PREEMPT_RT` 内核，跑一阵就硬死机。
> 2. **先配 `12–16 GiB` Swap**：`free -h` 显示 `Swap: 0B` 或 `< 8 GiB` 时，先创建 16 GiB swapfile 并持久化（`vm.swappiness=10`），再动大页。
> 3. **大页安全上限 `23552`（`46.00 GiB`）**：`PICO_HUGEPAGES` 禁止超过此值（除非已确认 Swap `>= 12 GiB`）。`23552` 装得下本引擎 `8×1M Q8_0`（实占 `46.027 GiB`，余 `~2.33 GiB` 4KB 主机内存）。若板上跑桌面 GUI / Docker，请降 `PICO_MAX_SLOTS` 或改用低档大页。
> 4. **散热与稳定性排查**：持续 8 路并发解码 GPU 计算/功耗很高，确认风扇与 `nvpmodel` 散热档充足（`/sys/devices/virtual/thermal/thermal_zone*/temp`）；若遇 CUDA Graph 卡死，设 `MUSE_CUDA_GRAPH=0` 并检查 `dmesg -T | grep -iE "oom|rt throttling|xid|nvgpu"`。

> ⚠️ **64 GB Thor Host Memory / Swap / Anti-Freeze Hard Guardrails (MUST READ before any manual or AI deployment)**
> 1. **A 64 GB DRIVE/Jetson Thor only exposes `~58.67 GiB` (`MemTotal`) to Linux**, and often runs the `PREEMPT_RT` (`linux-rt`) kernel with `0 B` Swap by default. `pico-muse` (`8×1M Q8_0`) uses `~46.03 GiB` GPU HugePages **plus `~6.1–6.3 GiB`** normal 4KB host RSS (202K vocab + safetensors staging + threads). Locking `>= 46 GiB` HugePages without Swap starves the `PREEMPT_RT` kernel — "runs for a while then freezes".
> 2. **Configure `12–16 GiB` Swap first**: if `free -h` shows `Swap: 0B` or `< 8 GiB`, create a 16 GiB swapfile and persist it (`vm.swappiness=10`) before touching HugePages.
> 3. **HugePages safe cap `23552` (`46.00 GiB`)**: never exceed `PICO_HUGEPAGES=23552` unless Swap `>= 12 GiB` is verified. `23552` fits this engine's `8×1M Q8_0` (`46.027 GiB` used, `~2.33 GiB` 4KB host RAM reserved). If running desktop GUI / Docker on Thor, lower `PICO_MAX_SLOTS` or use a lower HugePages tier.
> 4. **Cooling & stability diagnostics**: sustained 8-slot concurrent decoding runs high GPU compute/power; ensure chassis fans / `nvpmodel` cooling profile are adequate (`/sys/devices/virtual/thermal/thermal_zone*/temp`). If CUDA Graph hangs occur, set `MUSE_CUDA_GRAPH=0` and inspect `dmesg -T | grep -iE "oom|rt throttling|xid|nvgpu"`.

Blackwell (`sm_110a`, DRIVE Thor 48 GiB CUDA limit) port of `pico-muse-ampere-next`, enabling **8-slot × 1M Context (`Q8_0`) + On-Demand Vision** for **Muse-Glimmer-1.5-30B-NVFP4** on a single 64 GB Thor node.

## v0.14.1-thor-next-fix1 (2026-12-29) — Disconnect Deadlock & 99% CPU Spin Hotfix

Fixes a severe scheduling defect on long-context deployments: after a client/gateway read-timeout disconnect (~300s), the engine kept running the cancelled prefill to completion, exhausting `active_slots=2/2`, spinning at `99.9%` CPU on zero-progress slots, and stalling `SIGTERM` shutdown for 20s until `SIGKILL`.

| Area | Fix |
| :--- | :--- |
| **Prefill Disconnect Cancellation** | Lock-free `SchedReq::cancel_flag` + `admit_request(..., is_cancelled)`; `step_scheduler()` checks `cancel_flag` before every prefill chunk; `PICO_SLOT_IDLE_TIMEOUT_S` (default `120`s) + `PICO_SLOT_MAX_SECONDS` (default `900`s) watchdogs |
| **Piggyback Failure & Zero-Progress Spin Guard** | `finish_slot(s, "error", false)` on piggyback `ensure_writable` failure; `tok_ids.empty()` exit guard; `forward_target(..., slot_idx)` parameterized (CUDA graphs scoped to `slot_idx == 0`), restoring full `prefill_chunk_=4096` for single active `slot != 0` requests |
| **Graceful Shutdown Drain** | `MuseEngine::abort_all_slots` + `MuseHttpScheduler::shutdown()` / `run_loop()` queue drain (`pending_` / `nll_q_`) + `!g_stop` check in `drain_sched_req` — `systemctl stop` now `0.835s`, no `SIGKILL` |
| **WebUI Chat Tab Default Limit** | Default `maxTokens` in `web/chat.js` raised `4096` → `8192` |

Verification: `[0-spill] PASS (0 local spills across 170 kernels)` · `make test-muse` `22,793,613` assertions PASS (ASan+UBSan clean) · 120K/30K concurrent disconnect stress `DISCONNECT_STRESS_PASS` · `systemctl stop` `0.835s`.

Pre-Flight Checklist (`DRIVE Thor 64GB`):

| Pre-Flight Item | Required Setting | Verified Value |
| :--- | :---: | :--- |
| **System Swap** | **`>= 12–16 GiB`** | Mandatory before serving |
| **`PICO_HUGEPAGES`** | **`<= 23552` (`46.00 GiB`)** | Leaves headroom for 4KB host pages |
| **`PICO_MAX_SLOTS`** | **`2` ~ `4`** (engine max `8`) | `PICO_MAX_SLOTS=2`: `35,310` pages (`2.26M` tok), `C=2` `87.01 tok/s` |
| **`PICO_KV_DTYPE` & Vision** | `q8_0` + `--vision-on-demand` | `46.027 / 48.00 GiB`, `0 MiB` vision idle overhead |

## Architecture & Key Optimizations

| Module / Feature | Implementation | Benefit |
| :--- | :--- | :--- |
| **Thor Standalone Build** | `./build_thor.sh` (`sm_110a` `tcgen05` / `cu135u1`) | `[0-spill] PASS (0 local spills across 171 kernels)` |
| **Layered KV Compression** | `--kv-dtype bf16\|q8_0\|q4_1` (13 Full-Attn layers quantized, 39 SWA-2048 BF16) | Fits `8 × 1M` `Q8_0` (`31,547` pages / `2.02M` tok pool, `13` tips) in `46.027 / 48.0 GiB` |
| **On-Demand Vision** | `--vision-on-demand` (`50L ViT-G/14` loaded per image request) | `0.00 MiB` idle VRAM, `0 MiB` leak after vision inference |
| **Batched `DFlash-2` Propose** | `k_df_qkv_qk_norm_rope_fused_batched`, `k_df_bidir_attn_tc_batched`, `k_df_selector_walk_batched`, `graph_df_batched_[B]` (`B=2..8`) | Combines `B` serial draft passes into one batched CUDA Graph (`MUSE_DF_BATCHED=0\|1`) |
| **Per-Slot `DFlash-2` Graph** | `slots_[s].graph_df` for `s = 0..7` | Low-overhead CUDA Graph fallback for `B=1` |
| **Blackwell Budget & LM Head** | `MUSE_BATCH_TOK_BUDGET=64` + `nvfp4_lm_head_greedy_argmax` up to `M_out <= 64` | Eliminates `51.7 MB` FP32 logit writeback up to `M=64` |
| **Piggyback Prefill Fix** | `step_scheduler()` threshold raised to `tok_ids.size() < 128` (`M_pad=128`) | Eliminates `slots 4..7` prefill starvation (`8.5–9.9s` wait removed) |
| **Built-in Web Console** | `web/` (chat / bench / monitor / logs / api-hub, i18n zh/en/es/ru) served via `--web-dir` | Zero-dependency browser UI for chat, benchmark, VRAM/KV monitoring |

## Verified DRIVE Thor 64GB Benchmarks (`8 × 1M ctx Q8_0 + --vision-on-demand`)

| Concurrency / Mode | Aggregate Throughput | Per-Slot Range | Speedup vs Bare Decode (`16.1 tok/s`) |
| :--- | :---: | :---: | :---: |
| `C=1` (`T=0.0`) | **`50.94 tok/s`** | `51.04 tok/s` | `3.16×` |
| `C=2` (`T=0.0`) | **`80.97 tok/s`** | `40.50 ~ 45.67 tok/s` | `5.03×` |
| `C=4` (`T=0.0`) | **`118.36 tok/s`** | `29.59 ~ 38.67` (short `113.81`) `tok/s` | `7.35×` |
| `C=4` (`T=0.7`) | **`106.02 tok/s`** | `26.51 ~ 34.39` (short `88.59`) `tok/s` | `6.58×` |
| `C=6` (`T=0.0`) | **`119.47 tok/s`** | `19.92 ~ 31.16` (short `50.88`) `tok/s` | `7.42×` |
| **`C=8` (`T=0.0`)** | **`146.82 tok/s`** | `18.36 ~ 32.44` (short `49.34`) `tok/s` | **`9.12×`** |
| **`C=8` (`T=0.7`)** | **`125.12 tok/s`** | `15.64 ~ 26.30` (short `44.84`) `tok/s` | **`7.77×`** |

| Verification Check | Result | Notes |
| :--- | :---: | :--- |
| HTTP Text (`17*23`) | **PASS** | Output `391` |
| `POST /v1/nll` | **PASS** | 174 tokens, `mean_nll=7.1701` |
| On-Demand Vision (`64×64` PNG) | **PASS** | Output `Red`, `vram_used` returns to `46.0273 GiB` (`0 MiB` leak) |

## Build

```bash
./build_thor.sh
```

## Run & Production Guardrails (DRIVE Thor 64GB)

| Parameter / Guardrail | Recommended Setting | Rationale |
| :--- | :--- | :--- |
| `PICO_MAX_SLOTS` | **`2` ~ `4`** (`serve-muse.sh` default `4`, max `8`) | Keeps per-request latency responsive (`30–46 tok/s`) while routing overflow to peer nodes |
| `PICO_MAX_CONTEXT` | `1048576` (`1M`) | Full `1M` context pool |
| `PICO_KV_DTYPE` | `q8_0` | Quantizes 13 Full-Attn layers only; near-zero PPL delta (`ΔPPL = -0.00257`) |
| `vm.nr_hugepages` (`PICO_HUGEPAGES`) | **`<= 23552` (`46.00 GiB`)** | Linux sees `~58.67 GiB`; `24576` without Swap risks starving 4KB host RAM on RT kernels |
| System Swap (`/swapfile`) | **`>= 12–16 GiB` Swap** | Required before production serving; avoid concurrent heavy desktop/Docker workloads |

```bash
PICO_MUSE_ROOT=/path/to/muse-glimmer-1.5 \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=1048576 PICO_KV_DTYPE=q8_0 \
./serve-muse.sh
```

## Release Assets

Prebuilt binaries for this tag are attached to the [v0.14.1-thor-next-fix1 Release](https://github.com/iSenlink06/pico-muse-thor-next/releases/tag/v0.14.1-thor-next-fix1):

| File | SHA-256 |
| :--- | :--- |
| `pico-muse` (`sm_110a`, `aarch64`) | `2d21ce3847880250299774b7e7561bdee51296bbc4935a9457116beac41565f4` |
| `pico-muse-thor-next-v0.14.1-fix1-linux-aarch64-thor.tar.gz` | `a0571bae812c1e15ed73ea487a8be312596ae288702d354b212fc520af7c0ea0` |

## 致谢 / Acknowledgements



本项目结合了多位网友与开源项目的方案，在此致谢（排名不分先后）：



- [tu95/pico-thor](https://github.com/tu95/pico-thor) — 纯 CUDA C++20/PTX 零框架推理引擎，本仓为 DRIVE Thor `sm_110a` 移植基线（MIT）。

- [meta-models](https://huggingface.co/meta-models) — Muse-Glimmer-1.5-30B-NVFP4 主模型与 assistant DFlash-2 草稿模型权重。

- [dari-ai](https://huggingface.co/dari-ai) / [incoai/splash](https://github.com/incoai/splash) — DFlash-2 草稿器与 suffix-automaton 查表先验（Apache-2.0）。

- [jesdga95/basalt](https://github.com/jesdga95/basalt) 与 [MiaAI-Lab/sparkDash](https://github.com/MiaAI-Lab/sparkDash) — 内置 Web 控制台改造并启发（MIT）。

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib)、[nlohmann/json](https://github.com/nlohmann/json)、[nothings/stb](https://github.com/nothings/stb) — 第三方库（MIT / Public Domain）。



网友免费分享，值得我们支持——如果这些方案帮到了你，欢迎给上游仓库点个 Star。