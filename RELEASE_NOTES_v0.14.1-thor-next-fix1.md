## `pico-muse-thor-next` `v0.14.1-thor-next-fix1` Hotfix Release Notes

Hotfix release resolving an issue on 64 GB NVIDIA DRIVE Thor (`sm_110a`) where long-context client/gateway timeout disconnects caused `active_slots=2/2` exhaustion, `99.9%` CPU spin loops, and 20-second `SIGTERM` shutdown hangs ending in `SIGKILL`.

### Bug Root Causes & Fixes

| Area | Fix | Problem Resolved |
| :--- | :--- | :--- |
| **Prefill Disconnect Cancellation** | Added lock-free `SchedReq::cancel_flag` and `admit_request(..., is_cancelled)`; `step_scheduler()` now checks `cancel_flag` before every prefill chunk alongside `PICO_SLOT_IDLE_TIMEOUT_S` (default `120`s) and `PICO_SLOT_MAX_SECONDS` (default `900`s) watchdogs | Prevents cancelled long-context requests from running to prefill completion in the background and starving active slots |
| **Piggyback Failure & Zero-Progress Spin Guard** | Call `finish_slot(s, "error", false)` when piggyback `ensure_writable` fails; added `tok_ids.empty()` exit guard; parameterized `forward_target(..., slot_idx)` & `forward_target_body(..., slot_idx)` (CUDA graphs scoped to `slot_idx == 0`) | Fixes KV/slot leaks, eliminates `99.9%` CPU infinite spin on zero-progress `pf_slots`, and restores full `prefill_chunk_=4096` for single active `slot != 0` requests instead of `512` |
| **Graceful Shutdown Drain** | Added `MuseEngine::abort_all_slots`, `MuseHttpScheduler::shutdown()` / `run_loop()` queue drain (`pending_` and `nll_q_`), and `!g_stop` check in `drain_sched_req` | Eliminates 20s `SIGTERM` stall until `SIGKILL` (verified `0.835s` clean shutdown) |
| **WebUI Chat Tab Default Limit** | Raised default `maxTokens` in `web/chat.js` from `4096` to `8192` | Avoids premature truncation on long responses |

### Build Gates & Verification

| Check | Result |
| :--- | :--- |
| **Target Architecture** | NVIDIA DRIVE Thor `SM110a` (`aarch64`) |
| **Register Spill Gate** | `[0-spill] PASS (0 local spills across 170 kernels)` |
| **Host Unit Tests (`make test-muse`)** | `22,793,613` assertions PASS (ASan + UBSan Clean) |
| **Live Concurrent Stress Test** | 120K concurrent disconnect immediately aborted `slot=0` while peer 120K request completed; 30K disconnect test `DISCONNECT_STRESS_PASS` (`2.51s` abort release, concurrent & follow-up requests passed); `systemctl stop` took `0.835s` |

### Release Assets (`SHA256SUMS.txt`)

| File | Size | SHA-256 |
| :--- | ---: | :--- |
| `pico-muse` | 4,478,848 B | `2d21ce3847880250299774b7e7561bdee51296bbc4935a9457116beac41565f4` |
| `pico-muse-thor-next-v0.14.1-fix1-linux-aarch64-thor.tar.gz` | 3,197,902 B | `a0571bae812c1e15ed73ea487a8be312596ae288702d354b212fc520af7c0ea0` |
| `SHA256SUMS.txt` | — | Checksums for all release binaries |
