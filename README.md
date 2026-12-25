# pico-muse-thor-next (`sm_110a` / DRIVE Thor 64GB)

Blackwell (`sm_110a`, DRIVE Thor 48 GiB CUDA limit) port of `pico-muse-ampere-next`, enabling **8-slot × 1M Context (`Q8_0`) + On-Demand Vision** for **Muse-Glimmer-1.5-30B-NVFP4** on a single 64 GB Thor node.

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
