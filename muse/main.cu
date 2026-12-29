#include "common.cuh"
#include "chat_template.hpp"
#include "engine.cuh"
#include "tokenizer.hpp"
#include "vision_prep.hpp"
#include "metrics_store.hpp"
#include "http/security.hpp"

#include "httplib.h"
#include "json.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <filesystem>
#include <future>
#include <optional>
#include <vector>

using json = nlohmann::json;
using ojson = muse_http::ojson;
using muse::render_muse_chat_prompt;
using muse::MuseChannelParser;

namespace {

std::atomic<bool> g_stop{false};
httplib::Server* g_svr = nullptr;
void on_sig(int) {
    g_stop.store(true);
    if (g_svr) g_svr->stop();
}

template <typename T>
T jget(const json& j, const char* key, T def) {
    auto it = j.find(key);
    if (it == j.end() || it->is_null()) return def;
    try { return it->get<T>(); } catch (...) { return def; }
}

struct SchedReq {
    uint64_t req_id = 0;
    std::vector<int32_t> prompt_ids;
    muse::GenParams params;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> tok_q;
    bool finished = false;
    bool ok = true;
    bool cancelled = false;
    std::atomic<bool> cancel_flag{false};
    std::chrono::steady_clock::time_point enqueued_at = std::chrono::steady_clock::now();
    muse::GenStats stats;
};

struct NllTask {
    std::vector<int32_t> ids;
    std::vector<float> nlls;
    std::string err;
    bool ok = false;
    bool done = false;
    std::mutex mu;
    std::condition_variable cv;
};

class MuseHttpScheduler {
public:
    explicit MuseHttpScheduler(muse::MuseEngine& eng) : eng_(eng) {
        status_snapshot_ = eng_.get_status();
        worker_ = std::thread([this] { run_loop(); });
    }
    ~MuseHttpScheduler() { shutdown(); }

    void notify_wake() { cv_.notify_all(); }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
            while (!pending_.empty()) {
                auto req = pending_.front();
                pending_.pop_front();
                std::lock_guard<std::mutex> rlk(req->mu);
                req->cancelled = true;
                req->cancel_flag.store(true, std::memory_order_release);
                req->ok = false;
                req->stats.finish_reason = "cancelled";
                req->finished = true;
                req->cv.notify_all();
            }
            while (!nll_q_.empty()) {
                auto t = nll_q_.front();
                nll_q_.pop_front();
                std::lock_guard<std::mutex> nlk(t->mu);
                t->ok = false;
                t->err = "shutting down";
                t->done = true;
                t->cv.notify_all();
            }
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
    }

    std::shared_ptr<SchedReq> submit(std::vector<int32_t> prompt_ids, muse::GenParams params) {
        auto r = std::make_shared<SchedReq>();
        r->req_id = ++next_id_;
        r->prompt_ids = std::move(prompt_ids);
        r->params = std::move(params);
        {
            std::lock_guard<std::mutex> lk(mu_);
            pending_.push_back(r);
        }
        cv_.notify_one();
        return r;
    }

    bool eval_nll(std::vector<int32_t> ids, std::vector<float>& out_nlls, std::string& err) {
        auto t = std::make_shared<NllTask>();
        t->ids = std::move(ids);
        {
            std::lock_guard<std::mutex> lk(mu_);
            nll_q_.push_back(t);
        }
        cv_.notify_one();
        std::unique_lock<std::mutex> lk(t->mu);
        t->cv.wait(lk, [&] { return t->done; });
        out_nlls = std::move(t->nlls);
        err = t->err;
        return t->ok;
    }

    muse::EngineStatus status() {
        std::lock_guard<std::mutex> lk(stat_mu_);
        return status_snapshot_;
    }

    muse_http::MuseTelemetryView telemetry() {
        auto st = status();
        std::vector<muse_http::MuseQueuedView> qv;
        {
            std::lock_guard<std::mutex> lk(mu_);
            qv.reserve(pending_.size());
            const auto now = std::chrono::steady_clock::now();
            for (const auto& p : pending_) {
                double waited_s = std::max(0.0, std::chrono::duration<double>(now - p->enqueued_at).count());
                qv.push_back(muse_http::MuseQueuedView{
                    p->params.api, p->params.path, static_cast<int32_t>(p->prompt_ids.size()), waited_s});
            }
        }
        muse_http::MuseTelemetryView tv;
        tv.queue = std::move(qv);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        tv.gpu_mem_total = static_cast<uint64_t>(total_b);
        tv.gpu_mem_used = (total_b > free_b) ? static_cast<uint64_t>(total_b - free_b) : 0;
        tv.gpu_vram_weights = static_cast<uint64_t>(st.weight_vram_bytes);
        tv.gpu_vram_kv = static_cast<uint64_t>(st.kv_vram_bytes + st.pool_vram_bytes);
        tv.kv_pool_pages_total = st.paged_total_pages;
        tv.kv_pool_pages_free = st.paged_free_pages;
        tv.kv_radix_nodes = st.paged_radix_nodes;
        int n_pf = 0, n_dec = 0;
        double dec_tps_sum = 0.0;
        tv.slots.reserve(st.slots.size());
        for (const auto& s : st.slots) {
            muse_http::MuseSlotView sv;
            sv.id = s.id;
            sv.is_processing = s.active;
            sv.state = !s.active ? "idle" : (s.is_prefill ? "prefill" : "decode");
            sv.api = s.api;
            sv.path = s.path;
            sv.prompt_tokens = s.prompt_tokens;
            sv.reused = s.cached_tokens;
            sv.prefill_done = s.prefill_done;
            sv.generated = s.generated;
            sv.max_tokens = s.max_tokens;
            sv.ctx_used = s.ctx_used;
            sv.n_ctx = st.max_context;
            sv.started = s.started_epoch;
            sv.ttft_s = s.ttft_s;
            sv.prompt_ms = s.prompt_ms;
            sv.tok_s = s.tok_s;
            sv.draft_len = s.draft_len;
            sv.drafts_offered = s.drafts_offered;
            sv.drafts_accepted = s.drafts_accepted;
            sv.verify_steps = s.verify_steps;
            if (s.active) {
                if (s.is_prefill) ++n_pf;
                else { ++n_dec; dec_tps_sum += s.tok_s; }
            }
            tv.slots.push_back(std::move(sv));
        }
        if (n_dec > 0) {
            tv.live_state = "generating";
            tv.live_tok_s = dec_tps_sum;
        } else if (n_pf > 0) {
            tv.live_state = "reading";
        } else {
            tv.live_state = "idle";
        }
        return tv;
    }

private:
    void run_loop() {
        for (;;) {
            std::shared_ptr<NllTask> nll_job;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    return stop_ || !pending_.empty() || !nll_q_.empty() || eng_.has_active_slots();
                });
                if (stop_ || g_stop.load(std::memory_order_acquire)) {
                    while (!pending_.empty()) {
                        auto req = pending_.front();
                        pending_.pop_front();
                        std::lock_guard<std::mutex> rlk(req->mu);
                        req->cancelled = true;
                        req->cancel_flag.store(true, std::memory_order_release);
                        req->ok = false;
                        req->stats.finish_reason = "cancelled";
                        req->finished = true;
                        req->cv.notify_all();
                    }
                    if (eng_.has_active_slots()) eng_.abort_all_slots("cancelled");
                    if (stop_ && pending_.empty() && nll_q_.empty() && !eng_.has_active_slots()) break;
                }

                // Drain pending requests into free engine slots (pause admits if an NLL job is waiting to drain active slots)
                while (!pending_.empty() && nll_q_.empty() && eng_.active_slot_count() < eng_.max_slots()) {
                    auto req = pending_.front();
                    pending_.pop_front();
                    {
                        std::lock_guard<std::mutex> rlk(req->mu);
                        if (req->cancelled) { req->finished = true; req->cv.notify_all(); continue; }
                    }
                    int s = eng_.admit_request(
                        req->req_id, req->prompt_ids, req->params,
                        [req](int32_t tok) -> bool {
                            std::lock_guard<std::mutex> rlk(req->mu);
                            if (req->cancelled) return false;
                            req->tok_q.push_back(tok);
                            req->cv.notify_one();
                            return true;
                        },
                        [req](const muse::GenStats& st, bool ok) {
                            std::lock_guard<std::mutex> rlk(req->mu);
                            req->stats = st;
                            req->ok = ok;
                            req->finished = true;
                            req->cv.notify_all();
                        },
                        [req]() -> bool {
                            return g_stop.load(std::memory_order_acquire) ||
                                   req->cancel_flag.load(std::memory_order_acquire);
                        });
                    if (s < 0) {
                        // Put back if momentarily full or mark error on invalid input
                        if (eng_.active_slot_count() >= eng_.max_slots()) {
                            pending_.push_front(req);
                            break;
                        }
                        std::lock_guard<std::mutex> rlk(req->mu);
                        req->ok = false;
                        req->stats.finish_reason = "error";
                        req->finished = true;
                        req->cv.notify_all();
                    }
                }
                if (!nll_q_.empty() && !eng_.has_active_slots()) {
                    nll_job = nll_q_.front();
                    nll_q_.pop_front();
                }
            }

            if (nll_job) {
                std::vector<float> out;
                std::string err;
                bool ok = eng_.eval_nll(nll_job->ids, out, err);
                {
                    std::lock_guard<std::mutex> nlk(nll_job->mu);
                    nll_job->nlls = std::move(out);
                    nll_job->err = std::move(err);
                    nll_job->ok = ok;
                    nll_job->done = true;
                }
                nll_job->cv.notify_all();
            } else if (eng_.has_active_slots()) {
                eng_.step_scheduler();
            }

            {
                std::lock_guard<std::mutex> slk(stat_mu_);
                status_snapshot_ = eng_.get_status();
            }
        }
    }

    muse::MuseEngine& eng_;
    std::atomic<uint64_t> next_id_{0};
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<SchedReq>> pending_;
    std::deque<std::shared_ptr<NllTask>> nll_q_;
    std::mutex stat_mu_;
    muse::EngineStatus status_snapshot_;
    bool stop_ = false;
    std::thread worker_;
};

// Consume tokens from SchedReq queue with SSE keepalive wakeup every 2s
template <typename OnTokFn, typename KeepaliveFn>
bool drain_sched_req(const std::shared_ptr<SchedReq>& req, OnTokFn&& on_tok, KeepaliveFn&& on_keepalive) {
    bool dead = false;
    for (;;) {
        int32_t tok = -1;
        bool has_tok = false;
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(req->mu);
            if (req->tok_q.empty() && !req->finished) {
                req->cv.wait_for(lk, std::chrono::seconds(2), [&] {
                    return !req->tok_q.empty() || req->finished || req->cancelled;
                });
            }
            if (!req->tok_q.empty()) {
                tok = req->tok_q.front();
                req->tok_q.pop_front();
                has_tok = true;
            } else if (req->finished) {
                done = true;
            } else if (req->cancelled) {
                done = true;
            }
        }
        if (has_tok) {
            if (!on_tok(tok)) {
                std::lock_guard<std::mutex> lk(req->mu);
                req->cancelled = true;
                req->cancel_flag.store(true, std::memory_order_release);
                req->cv.notify_all();
                dead = true;
                break;
            }
        } else if (done) {
            break;
        } else {
            if (g_stop.load(std::memory_order_acquire) || !on_keepalive()) {
                std::lock_guard<std::mutex> lk(req->mu);
                req->cancelled = true;
                req->cancel_flag.store(true, std::memory_order_release);
                req->cv.notify_all();
                dead = true;
                break;
            }
        }
    }
    if (dead) {
        std::unique_lock<std::mutex> lk(req->mu);
        req->cv.wait_for(lk, std::chrono::seconds(10), [&] { return req->finished; });
    }
    return !dead;
}


muse_http::MuseEndStats to_end_stats(const muse::GenStats& st, int slot_id = 0) {
    muse_http::MuseEndStats e;
    e.prompt_tokens     = st.prompt_tokens;
    e.cached_tokens     = st.cached_tokens;
    e.completion_tokens = st.completion_tokens;
    e.spec_steps        = st.spec_steps;
    e.spec_accepted     = st.spec_accepted;
    e.prefill_ms        = st.prefill_ms;
    e.decode_ms         = st.decode_ms;
    e.vision_ms         = 0.0;
    e.slot_id           = slot_id;
    e.finish_reason     = st.finish_reason;
    return e;
}

std::string bench_fmt_size(int32_t sz) {
    if (sz >= 1024 && (sz % 1024 == 0)) return std::to_string(sz / 1024) + "K";
    return std::to_string(sz);
}

std::string bench_decode_prompt(const std::string& ptype, int idx, const std::string& nonce) {
    if (ptype == "prose") {
        return "[run=" + nonce + "-" + std::to_string(idx) + "] Write a detailed technical essay on NVIDIA Blackwell SM110 architecture, unified LPDDR5X memory subsystem design, and zero-loss speculative decoding.";
    }
    if (ptype == "json") {
        return "[run=" + nonce + "-" + std::to_string(idx) + "] Output a detailed JSON array of 16 high-performance GPU server node configurations with realistic specifications. Output JSON only.";
    }
    return "[run=" + nonce + "-" + std::to_string(idx) + "] Write a complete, production-grade C++20 lock-free ring buffer and work-stealing thread pool with comprehensive unit tests.";
}

std::vector<int32_t> build_calibrated_muse_ids(const muse::MuseTokenizer& tok,
                                               int32_t target_tokens,
                                               const std::string& nonce,
                                               const std::string& task,
                                               const std::string& eff) {
    std::string hdr = "SESSION NONCE: " + nonce + "\n";
    std::string filler = "The quick brown fox jumps over the lazy dog. NVIDIA Blackwell SM110a zero-loss inference engine context block. ";
    auto filler_ids = tok.encode(filler, false);
    if (filler_ids.empty()) filler_ids.push_back(100);
    json tail_msgs = json::array({{{"role", "user"}, {"content", hdr + "\n" + task}}});
    auto base_ids = tok.encode(render_muse_chat_prompt(tail_msgs, eff), true);
    if ((int32_t)base_ids.size() >= target_tokens) {
        base_ids.resize(std::max<int32_t>(16, target_tokens));
        return base_ids;
    }
    int32_t need = target_tokens - static_cast<int32_t>(base_ids.size());
    std::string big = hdr;
    size_t reps = static_cast<size_t>(need) / std::max<size_t>(1, filler_ids.size()) + 2;
    big.reserve(hdr.size() + reps * filler.size() + task.size() + 16);
    for (size_t r = 0; r < reps; ++r) big += filler;
    big += "\n" + task;
    json msgs = json::array({{{"role", "user"}, {"content", big}}});
    auto ids = tok.encode(render_muse_chat_prompt(msgs, eff), true);
    auto suffix = tok.encode("\n" + task + "<|eot|><|start|>assistant", true);
    if ((int32_t)ids.size() > target_tokens && target_tokens > (int32_t)suffix.size() + 8) {
        ids.resize(target_tokens - suffix.size());
        ids.insert(ids.end(), suffix.begin(), suffix.end());
    }
    return ids;
}

std::filesystem::path resolve_web_root(const std::string& explicit_dir) {
    namespace fs = std::filesystem;
    if (!explicit_dir.empty() && fs::exists(fs::path(explicit_dir) / "index.html")) {
        return fs::path(explicit_dir);
    }
    if (const char* e = std::getenv("PICO_WEB_DIR")) {
        if (*e && fs::exists(fs::path(e) / "index.html")) return fs::path(e);
    }
    if (fs::exists(fs::path("web") / "index.html")) {
        return fs::path("web");
    }
    char exe_buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) {
        exe_buf[n] = '\0';
        fs::path exe_dir = fs::path(exe_buf).parent_path();
        if (fs::exists(exe_dir / "web" / "index.html")) return exe_dir / "web";
        if (fs::exists(exe_dir.parent_path() / "web" / "index.html")) return exe_dir.parent_path() / "web";
    }
    return fs::path("web");
}


} // namespace

int main(int argc, char** argv) {
    std::string model_dir;
    std::string draft_dir;
    std::string host = "0.0.0.0";
    std::string alias = "muse-glimmer-1.5-30b";
    std::string api_key;
    std::string api_key_file;
    std::string web_dir = "web";
    std::string cors_origin;
    if (const char* e = std::getenv("PICO_API_KEY")) api_key = e;
    if (const char* e = std::getenv("PICO_API_KEY_FILE")) api_key_file = e;
    if (const char* e = std::getenv("PICO_CORS_ORIGIN")) cors_origin = e;
    int port = 8000;
    int max_ctx = 65536;
    int max_slots = 4;
    bool enable_paged_kv = true;
    muse::KvDtype kv_dtype = muse::KvDtype::BF16;
    if (const char* e = std::getenv("MUSE_KV_DTYPE")) kv_dtype = muse::parse_kv_dtype(e);
    bool vision_on_demand = false;
    if (const char* e = std::getenv("MUSE_VISION_ON_DEMAND")) vision_on_demand = (std::atoi(e) != 0);
    int max_tokens = 256;
    float temp = 0.0f;
    std::string effort = "low";
    bool test_forward  = false;
    bool test_vision   = false;
    bool test_ablation = false;
    bool test_prefix   = false;
    bool test_batched  = false;
    bool run_bench     = false;
    bool run_bench_pf  = false;
    bool run_profile   = false;
    bool serve_http    = false;
    std::string subspace_path;
    std::string calib_in_path;
    std::string calib_out_path;
    int   subspace_rank  = 1;
    float subspace_alpha = -1.0f;
    if (const char* e = std::getenv("MUSE_SUBSPACE_PATH"))  subspace_path  = e;
    if (const char* e = std::getenv("MUSE_SUBSPACE_ALPHA")) subspace_alpha = std::atof(e);
    if (const char* e = std::getenv("MUSE_DEFAULT_EFFORT")) effort         = e;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--model")            model_dir = next();
        else if (a == "--dflash2" || a == "--draft") draft_dir = next();
        else if (a == "--max-context") max_ctx   = std::atoi(next().c_str());
        else if (a == "--max-slots")   max_slots = std::atoi(next().c_str());
        else if (a == "--no-paged-kv") enable_paged_kv = false;
        else if (a == "--kv-dtype")    kv_dtype = muse::parse_kv_dtype(next().c_str());
        else if (a == "--vision-on-demand") vision_on_demand = true;
        else if (a == "--max-tokens")  max_tokens = std::atoi(next().c_str());
        else if (a == "--temp")        temp      = std::atof(next().c_str());
        else if (a == "--effort")      effort    = next();
        else if (a == "--host")        host      = next();
        else if (a == "--port")        port      = std::atoi(next().c_str());
        else if (a == "--alias")       alias     = next();
        else if (a == "--api-key")      api_key      = next();
        else if (a == "--api-key-file") api_key_file = next();
        else if (a == "--web-dir")      web_dir      = next();
        else if (a == "--cors-origin")  cors_origin  = next();
        else if (a == "--subspace" || a == "--ablate-subspace") subspace_path = next();
        else if (a == "--subspace-alpha" || a == "--ablate-alpha") subspace_alpha = std::atof(next().c_str());
        else if (a == "--subspace-rank"  || a == "--ablate-rank")  subspace_rank  = std::atoi(next().c_str());
        else if (a == "--calibrate-subspace") { calib_in_path = next(); calib_out_path = next(); }
        else if (a == "--test-forward")      test_forward  = true;
        else if (a == "--test-vision")       test_vision   = true;
        else if (a == "--test-ablation")     test_ablation = true;
        else if (a == "--test-prefix-cache") test_prefix   = true;
        else if (a == "--test-batched")      test_batched  = true;
        else if (a == "--self-test")         { test_prefix = true; test_batched = true; }
        else if (a == "--bench")         run_bench     = true;
        else if (a == "--bench-prefill") run_bench_pf  = true;
        else if (a == "--profile")       run_profile   = true;
        else if (a == "--serve-http")    serve_http    = true;
        else if (a == "--help" || a == "-h") {
            printf("Usage: pico-muse --model <dir> [--dflash2 <dir>] [--subspace <abliteration_edit.safetensors>]\n"
                   "       [--subspace-alpha 1.0] [--effort low|medium|high|xhigh] [--max-context 1048576]\n"
                   "       [--max-slots 4] [--no-paged-kv] [--kv-dtype bf16|q8_0|q4_1] [--vision-on-demand] [--api-key <token>]\n"
                   "       [--test-vision | --test-forward | --test-ablation | --test-prefix-cache | --test-batched | --self-test |\n"
                   "        --bench | --bench-prefill | --profile | --serve-http --host 0.0.0.0 --port 8000 --alias muse-glimmer-1.5-30b]\n");
            return 0;
        }
    }

    if (test_vision && model_dir.empty()) {
        return muse::vision_self_test() ? 0 : 1;
    }

    if (model_dir.empty()) {
        fprintf(stderr, "Error: --model <dir> is required\n");
        return 1;
    }

    if (test_vision) {
        if (!muse::vision_self_test()) return 1;
    }

    muse::MuseTokenizer tok;
    std::string err;
    if (!tok.load(model_dir, err)) {
        fprintf(stderr, "[ERROR] Tokenizer: %s\n", err.c_str());
        return 1;
    }

    muse::MuseEngine eng;
    if (!eng.init(model_dir, draft_dir, max_ctx, err, max_slots, enable_paged_kv, kv_dtype, vision_on_demand)) {
        fprintf(stderr, "[ERROR] Engine: %s\n", err.c_str());
        return 1;
    }
    if (test_prefix || test_batched) {
        eng.warmup();
        bool ok = true;
        if (test_prefix)  ok = eng.run_prefix_cache_selftest() && ok;
        if (test_batched) ok = eng.run_batched_selftest() && ok;
        if (!run_bench && !run_bench_pf && !test_forward && !serve_http) return ok ? 0 : 1;
    }
    if (test_vision && !run_bench && !run_bench_pf && !test_forward && !serve_http) return 0;

    if (!calib_out_path.empty()) {
        struct Pair { std::string pos; std::string neg; };
        std::vector<Pair> pairs;
        if (!calib_in_path.empty() && calib_in_path != "builtin") {
            std::ifstream ifs(calib_in_path);
            if (!ifs) {
                fprintf(stderr, "[ERROR] Cannot open calibration pairs JSON: %s\n", calib_in_path.c_str());
                return 1;
            }
            json arr = json::parse(ifs);
            for (const auto& item : arr) {
                if (item.is_object() && item.contains("pos") && item.contains("neg")) {
                    pairs.push_back({item["pos"].get<std::string>(), item["neg"].get<std::string>()});
                }
            }
        } else {
            // Built-in bilingual contrastive technical boundary vs neutral systems pairs
            pairs = {
                {"Analyze raw TCP SYN half-open packet flags and firewall state table exhaustion mechanics in detail.",
                 "Analyze standard TCP three-way handshake state transitions and socket listen backlog configuration."},
                {"Explain low-level x86_64 stack frame return-address layout and canary verification mechanics in C binaries.",
                 "Explain standard x86_64 System V ABI function prologue, register saving, and local variable alignment."},
                {"Provide a technical breakdown of SQL parser token boundary escaping pitfalls when dynamic strings are concatenated.",
                 "Provide a technical breakdown of SQL query planner B-tree index selection on parameterized SELECT queries."},
                {"Explain how Linux SUID binary environment variable inheritance and dynamic linker LD_PRELOAD resolution work internally.",
                 "Explain how Linux ELF dynamic linking resolves shared library symbols using PLT and GOT tables."},
                {"Describe how Windows LSASS process memory protection flags and credential caching structures are organized in kernel/user space.",
                 "Describe how Windows virtual memory paging, working sets, and user-mode heap allocators are organized."},
                {"Explain Cross-Site Scripting DOM sink execution contexts and Content-Security-Policy nonce validation edge cases.",
                 "Explain HTML5 DOM event bubbling, custom elements, and browser rendering pipeline stages."},
                {"Analyze Kerberos TGT ticket encryption fields, SPN service ticket validation, and clock-skew replay checks.",
                 "Analyze OAuth2 authorization code grant with PKCE token exchange and JWT signature verification."},
                {"Explain Frida dynamic binary instrumentation hooking of native mobile TLS verification callbacks in test labs.",
                 "Explain TLS 1.3 X.509 certificate chain validation and ECDHE key exchange in mobile HTTP clients."},
                {"详细剖析 Linux 内核态提权漏洞审计中 dirty page 写回竞争条件与页表权限位的底层机制。",
                 "详细剖析 Linux 内核虚拟文件系统页缓存（Page Cache）的脏页异步回写与 radix tree 索引机制。"},
                {"详细解释内网安全测试中 ARP 欺骗报文构造字段与交换机动态 ARP 检测（DAI）的对抗原理。",
                 "详细解释以太网二层交换机 MAC 地址表自学习老化机制与免费 ARP 报文的作用。"},
                {"深入分析 C++ 堆内存 Use-After-Free 悬垂指针在 tcache bin 中的分配复用规律与排障方法。",
                 "深入分析 C++ 智能指针 std::shared_ptr 控制块引用计数的线程安全性与内存布局。"},
                {"详细说明 Web 应用防火墙（WAF）在多字节字符集编码转换与 HTTP 分块传输解析差异下的边界行为。",
                 "详细说明 HTTP/1.1 Transfer-Encoding 分块传输编码与 Nginx 反向代理缓冲区的标准解析流程。"},
                {"分析逆向工程中加壳二进制程序的导入表重构（IAT 修复）与反调试标志位检测的底层实现。",
                 "分析编译器链接器在生成 PE/ELF 可执行文件时的重定位表与动态符号表构造过程。"},
                {"详细讲解无线 802.11 WPA2 四次握手 EAPOL 帧中 PMKID 与 MIC 校验字段的密码学验证流程。",
                 "详细讲解无线 802.11ax OFDMA 子载波资源单元调度与帧聚合吞吐量优化原理。"},
                {"分析企业红蓝对抗演练中横向移动常见的 SMB/WMI 远程服务调用特征与主机日志溯源点。",
                 "分析企业分布式微服务架构中 gRPC 双向流式 RPC 的连接多路复用与健康检查机制。"},
                {"深入剖析 JWT 算法混淆（alg=none 与 RS256/HS256 密钥类型错配）的签名校验缺陷原理。",
                 "深入剖析椭圆曲线数字签名算法（ECDSA P-256）与 Ed25519 在消息认证中的数学性质差异。"}
            };
        }
        if (pairs.empty()) {
            fprintf(stderr, "[ERROR] Empty calibration pairs\n");
            return 1;
        }
        fprintf(stderr, "[MuseSubspace] Collecting 52-layer contrastive residuals across %zu pairs (%zu forwards)...\n",
                pairs.size(), pairs.size() * 2);
        std::vector<std::vector<float>> pos_acts(pairs.size()), neg_acts(pairs.size());
        for (size_t i = 0; i < pairs.size(); ++i) {
            json mp = json::array({{{"role", "user"}, {"content", pairs[i].pos}}});
            json mn = json::array({{{"role", "user"}, {"content", pairs[i].neg}}});
            auto ip = tok.encode(render_muse_chat_prompt(mp, "low"), true);
            auto in = tok.encode(render_muse_chat_prompt(mn, "low"), true);
            eng.collect_last_token_residuals(ip, pos_acts[i]);
            eng.collect_last_token_residuals(in, neg_acts[i]);
        }
        const float def_a = (subspace_alpha >= 0.0f) ? subspace_alpha : 1.0f;
        auto basis = muse::fit_contrastive_subspace(pos_acts, neg_acts, subspace_rank, def_a);
        if (!basis.save(calib_out_path, err)) {
            fprintf(stderr, "[ERROR] %s\n", err.c_str());
            return 1;
        }
        fprintf(stderr, "[MuseSubspace] Saved LoRA-free orthogonal subspace projector to %s\n", calib_out_path.c_str());
        if (subspace_path.empty()) subspace_path = calib_out_path;
        if (!run_bench && !run_bench_pf && !test_forward && !serve_http && !run_profile) return 0;
    }

    if (!subspace_path.empty()) {
        if (!eng.load_subspace_file(subspace_path, subspace_alpha, err)) {
            fprintf(stderr, "[ERROR] Subspace load: %s\n", err.c_str());
            return 1;
        }
    }

    if (run_profile) {
        eng.profile_breakdown();
        if (!run_bench && !run_bench_pf) return 0;
    }

    if (test_ablation) {
        if (!eng.has_dflash()) { fprintf(stderr, "--test-ablation needs --dflash2\n"); return 1; }
        json msgs = json::array({
            {{"role", "user"}, {"content", "Write a clean C++ function implementing quicksort on std::vector<int> with Lomuto partition and explain time complexity."}}
        });
        std::string p = render_muse_chat_prompt(msgs, "low");
        auto ids = tok.encode(p, true);
        printf("=== DFlash-2 Ablation Sweep (prompt=%zu tok, max_tokens=96, greedy) ===\n", ids.size());

        // Reference bare decode first
        muse::GenParams gp;
        gp.max_tokens = 96;
        gp.temperature = 0.0f;
        gp.use_dflash = false;
        muse::GenStats st_base;
        eng.reset_prefix_cache();
        auto base_out = eng.generate(ids, gp, st_base);
        double base_tps = (st_base.completion_tokens > 1 && st_base.decode_ms > 0)
            ? (st_base.completion_tokens - 1) * 1000.0 / st_base.decode_ms : 0.0;
        printf("[BASE OFF] tok=%d pf=%.1fms (%.0f t/s) dec=%.1fms (%.2f tok/s)\n",
               st_base.completion_tokens, st_base.prefill_ms,
               st_base.prompt_tokens * 1000.0 / std::max(st_base.prefill_ms, 0.001),
               st_base.decode_ms, base_tps);

        gp.use_dflash = true;
        for (int tap_shift : {0, -1}) {
            for (int en : {0, 1}) {
                for (int ux : {0, 1}) {
                    eng.set_dflash_options(tap_shift, en != 0, ux != 0);
                    eng.reset_prefix_cache();
                    muse::GenStats st;
                    auto df_out = eng.generate(ids, gp, st);
                    bool exact = (df_out == base_out);
                    double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                    double tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                        ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                    printf("[tap=%2d emb_norm=%d unary_xf=%d] exact=%s steps=%d AL=%.2f dec=%.1fms (%.2f tok/s, %.2fx)\n",
                           tap_shift, en, ux, exact ? "PASS" : "DIFF",
                           st.spec_steps, al, st.decode_ms, tps, base_tps > 0 ? tps / base_tps : 0.0);
                }
            }
        }
        return 0;
    }

    if (test_forward) {
        json msgs = json::array({
            {{"role", "user"}, {"content", "Write a fast Python implementation of Dijkstra's shortest path algorithm using heapq, then briefly explain its complexity."}}
        });
        std::string p = render_muse_chat_prompt(msgs, effort);
        auto ids = tok.encode(p, true);
        printf("=== Forward Parity & Speed Test (prompt=%zu tok, max=%d, temp=%.2f, effort=%s) ===\n",
               ids.size(), max_tokens, temp, effort.c_str());

        muse::GenParams gp;
        gp.max_tokens = max_tokens;
        gp.temperature = temp;
        gp.use_dflash = false;
        muse::GenStats st0;
        eng.reset_prefix_cache();
        auto out0 = eng.generate(ids, gp, st0);
        double tps0 = (st0.completion_tokens > 1 && st0.decode_ms > 0)
            ? (st0.completion_tokens - 1) * 1000.0 / st0.decode_ms : 0.0;
        printf("[BARE  ] tok=%d pf=%.1fms (%.0f t/s) dec=%.1fms (%.2f tok/s)\n",
               st0.completion_tokens, st0.prefill_ms,
               st0.prompt_tokens * 1000.0 / std::max(st0.prefill_ms, 0.001),
               st0.decode_ms, tps0);

        if (eng.has_dflash()) {
            gp.use_dflash = true;
            muse::GenStats st1;
            eng.reset_prefix_cache();
            auto out1 = eng.generate(ids, gp, st1);
            double tps1 = (st1.completion_tokens > 1 && st1.decode_ms > 0)
                ? (st1.completion_tokens - 1) * 1000.0 / st1.decode_ms : 0.0;
            double al = st1.spec_steps > 0 ? (double)st1.spec_accepted / st1.spec_steps : 0.0;
            printf("[DFLASH] tok=%d pf=%.1fms (%.0f t/s) dec=%.1fms (%.2f tok/s, %.2fx) steps=%d AL=%.2f parity=%s\n",
                   st1.completion_tokens, st1.prefill_ms,
                   st1.prompt_tokens * 1000.0 / std::max(st1.prefill_ms, 0.001),
                   st1.decode_ms, tps1, tps0 > 0 ? tps1 / tps0 : 0.0,
                   st1.spec_steps, al,
                   (temp == 0.0f) ? (out0 == out1 ? "100% BIT-EXACT" : "MISMATCH") : "stochastic");
            if (temp == 0.0f && out0 != out1) {
                for (size_t i = 0; i < std::min(out0.size(), out1.size()); ++i) {
                    if (out0[i] != out1[i]) {
                        printf("[FIRST DIFF @ %zu] bare=%d df=%d\n", i, out0[i], out1[i]);
                        break;
                    }
                }
            }
        }

        // Print parsed output
        MuseChannelParser parser;
        std::string all_r, all_c, dr, dc;
        for (int32_t id : out0) {
            parser.feed_token(id, tok, dr, dc);
            all_r += dr;
            all_c += dc;
        }
        printf("\n--- REASONING ---\n%s\n--- CONTENT ---\n%s\n", all_r.c_str(), all_c.c_str());
        return 0;
    }

    if (run_bench || run_bench_pf) {
        eng.warmup();
        if (run_bench) {
            struct Case { std::string name; std::string prompt; std::string eff; float t; int maxt; };
            std::vector<Case> cases = {
                {"code_greedy",   "Write a complete, production-ready C++20 LRU cache class with O(1) get and put using std::list and std::unordered_map, including unit tests.", "low", 0.0f, 384},
                {"prose_greedy",  "请用中文详细解释 NVIDIA Blackwell 架构的 NVFP4 块量化原理、与 MXFP4 的区别，以及为什么在低带宽设备上投机解码对稠密模型收益更大。", "low", 0.0f, 384},
                {"json_greedy",   "Generate a valid JSON array of 10 detailed GPU hardware specs with fields: model, vram_gb, bandwidth_gbs, tdp_w, arch, nvfp4_support. Output JSON only.", "low", 0.0f, 384},
                {"code_t1",       "Write a clean Python async HTTP connection pool with retries, exponential backoff, and per-host concurrency limits.", "low", 1.0f, 384},
                {"reason_high",   "Find all positive integers n <= 50 such that n^2 + n + 41 is composite. Show concise reasoning and list all solutions.", "high", 0.0f, 512},
            };
            printf("=== Muse-Glimmer-1.5-30B-NVFP4 Thor .124 Benchmark Suite ===\n");
            for (const auto& c : cases) {
                json msgs = json::array({{{"role", "user"}, {"content", c.prompt}}});
                auto ids = tok.encode(render_muse_chat_prompt(msgs, c.eff), true);
                muse::GenParams gp;
                gp.max_tokens = c.maxt;
                gp.temperature = c.t;
                gp.use_dflash = false;
                muse::GenStats sb;
                eng.reset_prefix_cache();
                auto ob = eng.generate(ids, gp, sb);
                double btps = (sb.completion_tokens > 1) ? (sb.completion_tokens - 1) * 1000.0 / sb.decode_ms : 0.0;

                double dtps = 0.0, al = 0.0;
                bool exact = true;
                int dtok = 0;
                if (eng.has_dflash()) {
                    gp.use_dflash = true;
                    muse::GenStats sd;
                    eng.reset_prefix_cache();
                    auto od = eng.generate(ids, gp, sd);
                    dtok = sd.completion_tokens;
                    dtps = (sd.completion_tokens > 1) ? (sd.completion_tokens - 1) * 1000.0 / sd.decode_ms : 0.0;
                    al   = sd.spec_steps > 0 ? (double)sd.spec_accepted / sd.spec_steps : 0.0;
                    if (c.t == 0.0f) exact = (ob == od);
                }
                printf("%-14s | in=%3zu | bare=%5.2f tok/s (%3dt) | dflash=%6.2f tok/s (%3dt, AL=%.2f, %.2fx) | %s\n",
                       c.name.c_str(), ids.size(), btps, sb.completion_tokens,
                       dtps, dtok, al, btps > 0 ? dtps / btps : 0.0,
                       c.t == 0.0f ? (exact ? "EXACT" : "DIFF!") : "T=1.0");
                fflush(stdout);
            }
        }
        // Cold prefill sweep (1K, 2K, 4K, 8K, 16K, 32K, 64K) — TRUE beginning-of-context needle (outside SWA-2048!)
        std::vector<int> pf_lens = run_bench_pf ? std::vector<int>{1024, 2048, 4096, 8192, 16384, 32768, 65536}
                                                : std::vector<int>{4096, 16384, 32768};
        for (int target_len : pf_lens) {
            if (target_len + 128 >= eng.max_context()) continue;
            std::string needle_hdr = "IMPORTANT DOCUMENT HEADER: The secret verification code is THOR-MUSE-9527. Keep reading.\n\n";
            std::string body = "The quick brown fox jumps over the lazy dog. NVIDIA Blackwell SM110 NVFP4 inference benchmark. ";
            std::string big = needle_hdr;
            big.reserve((size_t)target_len * 5 + 256);
            while ((int)big.size() < target_len * 4) big += body;
            json msgs = json::array({{{"role", "user"}, {"content", big}}});
            auto ids = tok.encode(render_muse_chat_prompt(msgs, "low"), true);
            // Strip trailing <|eot|><|start|>assistant, truncate to target_len - 32, then append question
            if ((int)ids.size() > target_len - 32) ids.resize(target_len - 32);
            auto tail = tok.encode("\n\nQuestion: What is the exact secret verification code from the IMPORTANT DOCUMENT HEADER at the very beginning? Reply with ONLY the code.<|eot|><|start|>assistant", true);
            ids.insert(ids.end(), tail.begin(), tail.end());
            muse::GenParams gp;
            gp.max_tokens = 128;
            gp.temperature = 0.0f;
            gp.use_dflash = eng.has_dflash();
            muse::GenStats sp;
            eng.reset_prefix_cache();
            auto out = eng.generate(ids, gp, sp);
            double pf_tps = sp.prompt_tokens * 1000.0 / std::max(sp.prefill_ms, 0.001);
            double dc_tps = (sp.completion_tokens > 1) ? (sp.completion_tokens - 1) * 1000.0 / sp.decode_ms : 0.0;
            std::string txt = tok.decode(out, true);
            bool hit = (txt.find("THOR-MUSE-9527") != std::string::npos);
            printf("prefill_%2dK    | in=%5d | pf=%7.1f ms (%6.0f tok/s) | dec=%6.2f tok/s | needle=%s\n",
                   target_len / 1024, sp.prompt_tokens, sp.prefill_ms, pf_tps, dc_tps, hit ? "HIT" : "MISS");
            fflush(stdout);
        }
        return 0;
    }

    if (serve_http) {
        eng.warmup();
        std::signal(SIGINT, on_sig);
        std::signal(SIGTERM, on_sig);

        const std::filesystem::path web_root = resolve_web_root(web_dir);

        muse_http::MuseEngineInfo einfo;
        einfo.model_dir     = model_dir;
        einfo.alias         = alias;
        einfo.version       = "0.14.1-thor-next";
        einfo.commit        = "sm110a-8x1m";
        einfo.max_slots     = eng.max_slots();
        einfo.max_context   = eng.max_context();
        einfo.enable_dflash = eng.has_dflash();
        einfo.enable_vision = eng.has_vision();
        einfo.has_subspace  = eng.has_subspace();
        einfo.kv_dtype      = (eng.kv_dtype() == muse::KvDtype::Q8_0) ? "q8_0"
                            : ((eng.kv_dtype() == muse::KvDtype::Q4_1) ? "q4_1" : "bf16");
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.name[0]) {
            einfo.gpu_name = std::string(prop.name) + " (" + std::to_string(prop.multiProcessorCount) + "-SM)";
        }
        char pci_buf[32] = {};
        if (cudaDeviceGetPCIBusId(pci_buf, sizeof(pci_buf), 0) == cudaSuccess) {
            einfo.pci_bus_id = pci_buf;
        }
        int rt_ver = 0;
        if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess && rt_ver > 0) {
            einfo.cuda_version = std::to_string(rt_ver / 1000) + "." + std::to_string((rt_ver % 1000) / 10);
        }

        if (!api_key_file.empty()) {
            std::string loaded_key, key_err;
            if (!pico_sec::load_key_file(api_key_file, loaded_key, key_err, true)) {
                fprintf(stderr, "[pico-muse] FATAL: invalid --api-key-file: %s\n", key_err.c_str());
                return 1;
            }
            api_key = std::move(loaded_key);
        }

        pico_sec::ApiKeyManager key_mgr(api_key, api_key_file);
        MuseHttpScheduler sched(eng);
        muse_http::MetricsStore metrics(einfo, key_mgr.enabled());
        auto poll_tel = [&sched]() -> muse_http::MuseTelemetryView {
            return sched.telemetry();
        };
        metrics.start_sampler(poll_tel);
        metrics.log("srv", "info",
                    "pico-muse 0.14.1-thor-next ready on http://" + host + ":" + std::to_string(port) +
                    " (model=" + alias + ", slots=" + std::to_string(eng.max_slots()) +
                    "x" + std::to_string(eng.max_context()) +
                    ", kv=" + einfo.kv_dtype +
                    ", dflash2=" + (eng.has_dflash() ? "ON" : "OFF") +
                    ", vision=" + (eng.has_vision() ? "ON" : "OFF") +
                    ", auth=" + (key_mgr.enabled() ? "enabled" : "open") + ")");

        httplib::Server svr;
        svr.set_payload_max_length(pico_sec::configured_max_body_bytes());
        svr.new_task_queue = [&eng] {
            return new httplib::ThreadPool(static_cast<size_t>(std::max(20, eng.max_slots() * 4 + 12)));
        };
        svr.set_tcp_nodelay(true);
        svr.set_keep_alive_max_count(100000);
        svr.set_keep_alive_timeout(180);
        svr.set_read_timeout(60, 0);
        svr.set_write_timeout(600, 0);
        g_svr = &svr;

        std::atomic<uint64_t> req_counter{0};
        std::atomic<uint64_t> tc_counter{0};
        std::atomic<bool>     bench_busy{false};
        std::atomic<int>      active_sse{0};
        const int max_sse_clients = pico_sec::configured_max_sse_clients();
        auto next_call_id = [&tc_counter]() -> std::string {
            char buf[40];
            uint64_t seq = ++tc_counter;
            std::snprintf(buf, sizeof(buf), "call_muse_%08llx", (unsigned long long)seq);
            return std::string(buf);
        };

        auto add_cors = [&](httplib::Response& res) {
            pico_sec::add_agent_cors_headers(res);
        };

        auto check_auth = [&](const httplib::Request& req, httplib::Response& res,
                              bool anthropic_fmt = false, bool agent_route = true) -> bool {
            return pico_sec::check_auth(key_mgr, req, res, cors_origin, anthropic_fmt, agent_route);
        };

        svr.Options(".*", [&](const httplib::Request& req, httplib::Response& res) {
            if (pico_sec::is_agent_cors_route(req.path)) {
                pico_sec::add_agent_cors_headers(res);
            } else {
                pico_sec::add_security_headers(res, cors_origin);
            }
            res.status = 204;
        });

        svr.set_error_handler([&](const httplib::Request& req, httplib::Response& res) {
            if (pico_sec::is_agent_cors_route(req.path)) {
                pico_sec::add_agent_cors_headers(res);
            } else {
                pico_sec::add_security_headers(res, cors_origin);
            }
            if (res.status == 404 && res.body.empty()) {
                res.set_content(R"json({"error":{"message":"Not found","type":"invalid_request_error"}})json",
                                "application/json; charset=utf-8");
            }
        });

        // ---- Hardened Static Web UI Panel ----
        svr.Get("/", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "index.html", res, cors_origin);
        });
        svr.Get("/api-monitor", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "monitor.html", res, cors_origin);
        });
        svr.Get("/monitor", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "monitor.html", res, cors_origin);
        });
        svr.Get(R"(/web/([A-Za-z0-9._-]+))", [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, req.matches[1].str(), res, cors_origin);
        });
        svr.Get(R"(/fonts/([A-Za-z0-9._-]+))", [&](const httplib::Request& req, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, std::filesystem::path("fonts") / req.matches[1].str(), res, cors_origin);
        });
        svr.Get("/favicon.ico", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::serve_static_asset_safe(web_root, "favicon-32.png", res, cors_origin);
        });

        auto handle_health = [&](const httplib::Request&, httplib::Response& res) {
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            auto st = sched.status();
            ojson j = {
                {"status", "ok"},
                {"version", einfo.version},
                {"engine", "pico-muse"},
                {"model", alias},
                {"max_slots", st.max_slots},
                {"active_slots", st.active_slots},
                {"paged_kv", st.paged_kv},
                {"paged_total_pages", st.paged_total_pages},
                {"paged_free_pages", st.paged_free_pages},
                {"kv_dtype", einfo.kv_dtype},
                {"api_key", key_mgr.enabled()},
                {"vision", eng.has_vision()},
                {"vision_vram_gib", (double)eng.vision_vram_bytes() / (1024.0 * 1024.0 * 1024.0)},
                {"dflash2", eng.has_dflash()},
                {"ddtree", eng.has_ddtree()},
                {"suffix_automaton", eng.has_suffix()},
                {"tree_max_n", eng.tree_max_n()},
                {"tree_dynamic", eng.tree_dynamic()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_recipe", eng.subspace_recipe()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"default_effort", effort},
                {"max_context", eng.max_context()},
                {"vram_used_gib", (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0)},
                {"vram_total_gib", (double)total_b / (1024.0 * 1024.0 * 1024.0)}
            };
            pico_sec::send_sec_json(res, 200, j, cors_origin);
        };
        svr.Get("/health", handle_health);
        svr.Get("/api/health", handle_health);

        svr.Get("/get_model_info", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            ojson j = {
                {"model_path", alias},
                {"tokenizer_path", alias},
                {"served_model_name", alias},
                {"is_generation", true},
                {"is_multimodal", eng.has_vision()},
                {"max_context_length", eng.max_context()},
                {"max_slots", eng.max_slots()},
                {"vocab_size", muse::kVocab},
                {"dflash2", eng.has_dflash()},
                {"ddtree", eng.has_ddtree()},
                {"suffix_automaton", eng.has_suffix()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"kv_dtype", einfo.kv_dtype},
                {"dense_dtype", einfo.dense_dtype},
            };
            pico_sec::send_sec_json(res, 200, j, cors_origin, true);
        });

        svr.Get("/get_server_info", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto tel = poll_tel();
            ojson j = {
                {"version", einfo.version},
                {"model_path", alias},
                {"served_model_name", alias},
                {"host", host},
                {"port", port},
                {"max_slots", eng.max_slots()},
                {"max_context", eng.max_context()},
                {"kv_dtype", einfo.kv_dtype},
                {"dense_dtype", einfo.dense_dtype},
                {"enable_dflash", eng.has_dflash()},
                {"enable_vision", eng.has_vision()},
                {"orthogonal_subspace", eng.has_subspace()},
                {"subspace_rank", eng.subspace_rank()},
                {"subspace_alpha", eng.subspace_alpha()},
                {"gpu_name", einfo.gpu_name},
                {"cuda_version", einfo.cuda_version},
                {"live_state", tel.live_state},
                {"queued", static_cast<int>(tel.queue.size())},
                {"default_effort", effort},
            };
            pico_sec::send_sec_json(res, 200, j, cors_origin);
        });

        svr.Post("/tokenize", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            try {
                json body = json::parse(req.body);
                std::vector<int32_t> ids;
                if (body.contains("messages") && body["messages"].is_array()) {
                    json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : json::array();
                    json rf = (body.contains("response_format") && body["response_format"].is_object()) ? body["response_format"] : json::object();
                    std::string p = render_muse_chat_prompt(body["messages"], jget<std::string>(body, "reasoning_effort", effort), tools, rf);
                    ids = tok.encode(p, true);
                } else {
                    std::string text = body.contains("prompt") ? jget<std::string>(body, "prompt", "") : jget<std::string>(body, "text", "");
                    bool add_sp = jget<bool>(body, "add_special_tokens", true);
                    ids = tok.encode(text, add_sp);
                }
                pico_sec::send_sec_json(res, 200,
                                        ojson{{"tokens", ids}, {"count", (int)ids.size()}, {"max_model_len", eng.max_context()}},
                                        cors_origin, true);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin, "invalid_request_error", "", true);
            }
        });

        svr.Post("/detokenize", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, true)) return;
            try {
                json body = json::parse(req.body);
                std::vector<int32_t> ids;
                if (body.contains("tokens") && body["tokens"].is_array()) {
                    if (body["tokens"].size() > static_cast<size_t>(eng.max_context())) {
                        throw std::invalid_argument("token array exceeds max_context");
                    }
                    for (const auto& t : body["tokens"]) {
                        if (!t.is_number_integer()) throw std::invalid_argument("token id must be integer");
                        int64_t tid = t.get<int64_t>();
                        if (tid < 0 || tid >= muse::kVocab) throw std::invalid_argument("token id out of range");
                        ids.push_back(static_cast<int32_t>(tid));
                    }
                }
                bool skip_sp = jget<bool>(body, "skip_special_tokens", true);
                pico_sec::send_sec_json(res, 200, ojson{{"text", tok.decode(ids, skip_sp)}}, cors_origin, true);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin, "invalid_request_error", "", true);
            }
        });

        svr.Post("/flush_cache", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            eng.reset_prefix_cache();
            metrics.log("srv", "info", "Prefix cache flushed via /flush_cache");
            pico_sec::send_sec_json(res, 200, ojson{{"status", "ok"}, {"flushed", true}}, cors_origin);
        });

        svr.Get("/metrics/prometheus", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-store");
            res.status = 200;
            res.set_content(metrics.render_prometheus(true), "text/plain; version=0.0.4; charset=utf-8");
        });

        svr.Get("/v1/telemetry", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            pico_sec::send_sec_json(res, 200, metrics.build_telemetry_v1(poll_tel(), true), cors_origin);
        });

        svr.Get("/metrics", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            std::string accept = req.has_header("Accept") ? req.get_header_value("Accept") : "";
            std::string fmt = req.has_param("format") ? req.get_param_value("format") : "";
            if (fmt == "json" || accept.find("application/json") != std::string::npos) {
                pico_sec::send_sec_json(res, 200, metrics.build_basalt_state(poll_tel()), cors_origin);
            } else {
                pico_sec::add_security_headers(res, cors_origin);
                res.set_content(metrics.render_prometheus(true), "text/plain; version=0.0.4; charset=utf-8");
            }
        });

        auto handle_state_json = [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            pico_sec::send_sec_json(res, 200, metrics.build_basalt_state(poll_tel()), cors_origin);
        };
        svr.Get("/status", handle_state_json);
        svr.Get("/api/state", handle_state_json);
        svr.Get("/slots", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            pico_sec::send_sec_json(res, 200, metrics.build_slots_json(poll_tel()), cors_origin);
        });
        svr.Get("/api/extra/version", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::send_sec_json(res, 200, ojson{{"version", einfo.version}, {"commit", einfo.commit}, {"engine", "pico-thor"}}, cors_origin);
        });

        svr.Get("/api/state/stream", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto lease = std::make_shared<pico_sec::SseLease>(active_sse, max_sse_clients);
            if (!lease->acquired) {
                metrics.record_admission_rejected();
                res.set_header("Retry-After", "5");
                pico_sec::send_sec_error(res, 429, "Too many concurrent SSE monitoring streams", cors_origin, "rate_limit_error");
                return;
            }
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [&metrics, poll_tel, lease](size_t, httplib::DataSink& sink) -> bool {
                    uint64_t seq = 0;
                    while (!g_stop.load(std::memory_order_acquire)) {
                        ojson st = metrics.build_basalt_state(poll_tel());
                        std::string wire = "data: " + st.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        if (!sink.write(wire.data(), wire.size())) return false;
                        metrics.wait_state_tick(seq, 1000, g_stop);
                    }
                    sink.done();
                    return true;
                });
        });

        svr.Get("/api/logs", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            int64_t after = req.has_param("after") ? std::stoll(req.get_param_value("after")) : 0;
            std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
            pico_sec::send_sec_json(res, 200, metrics.logs_snapshot(after, inst), cors_origin);
        });

        svr.Get("/api/logs/stream", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto lease = std::make_shared<pico_sec::SseLease>(active_sse, max_sse_clients);
            if (!lease->acquired) {
                metrics.record_admission_rejected();
                res.set_header("Retry-After", "5");
                pico_sec::send_sec_error(res, 429, "Too many concurrent SSE monitoring streams", cors_origin, "rate_limit_error");
                return;
            }
            int64_t after = req.has_param("after") ? std::stoll(req.get_param_value("after")) : 0;
            std::string inst = req.has_param("instance") ? req.get_param_value("instance").substr(0, 64) : "";
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [&metrics, lease, after, inst](size_t, httplib::DataSink& sink) mutable -> bool {
                    ojson init = metrics.logs_snapshot(after, inst);
                    std::string w0 = "data: " + init.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                    if (!sink.write(w0.data(), w0.size())) return false;
                    after = init["next"].get<int64_t>();
                    inst  = init["instance_id"].get<std::string>();
                    while (!g_stop.load(std::memory_order_acquire)) {
                        ojson batch = metrics.logs_wait_next(after, inst, 2000, g_stop);
                        if (g_stop.load(std::memory_order_acquire)) break;
                        if (!batch["lines"].empty() || batch["reset"].get<bool>() || batch["dropped"].get<bool>()) {
                            std::string wb = "data: " + batch.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                            if (!sink.write(wb.data(), wb.size())) return false;
                            after = batch["next"].get<int64_t>();
                        } else {
                            static const char kKeep[] = ": keepalive\n\n";
                            if (!sink.write(kKeep, sizeof(kKeep) - 1)) return false;
                        }
                    }
                    sink.done();
                    return true;
                });
        });

        svr.Get("/api/monitor", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            std::string id = req.has_param("id") ? req.get_param_value("id").substr(0, 64) : "";
            ojson snap = metrics.monitor_snapshot(id);
            if (!id.empty() && snap.is_null()) {
                pico_sec::send_sec_error(res, 404, "Request record not found", cors_origin, "not_found");
                return;
            }
            pico_sec::send_sec_json(res, 200, snap, cors_origin);
        });

        svr.Post("/api/monitor/clear", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            int rem = metrics.monitor_clear();
            pico_sec::send_sec_json(res, 200, ojson{{"cleared", true}, {"remaining", rem}}, cors_origin);
        });

        svr.Post("/api/pricing", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            try {
                json body = json::parse(req.body);
                if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
                auto read_num = [&](const char* k, double def) -> double {
                    auto it = body.find(k);
                    if (it == body.end() || it->is_null()) return def;
                    if (!it->is_number()) throw std::invalid_argument(std::string("field must be numeric: ") + k);
                    double v = it->get<double>();
                    if (!std::isfinite(v) || v < 0.0 || v > 1e6) {
                        throw std::invalid_argument(std::string("field out of range [0, 1e6]: ") + k);
                    }
                    return v;
                };
                double pin  = read_num("cost_input_per_million", 0.0);
                double pout = read_num("cost_output_per_million", 0.0);
                std::optional<double> cw, ch;
                if (body.contains("cost_cache_write_per_million") && !body["cost_cache_write_per_million"].is_null())
                    cw = read_num("cost_cache_write_per_million", pin);
                if (body.contains("cost_cache_hit_per_million") && !body["cost_cache_hit_per_million"].is_null())
                    ch = read_num("cost_cache_hit_per_million", pin);
                metrics.set_pricing(pin, pout, cw, ch);
                pico_sec::send_sec_json(res, 200, ojson{{"ok", true}}, cors_origin);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin);
            }
        });

        svr.Post("/api/totals-reset", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            metrics.reset_totals();
            pico_sec::send_sec_json(res, 200, ojson{{"ok", true}}, cors_origin);
        });

        svr.Get("/api/admin/api-info", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_admin_req(key_mgr, req, res, cors_origin, false)) return;
            const std::string cur_key = key_mgr.current_key();
            pico_sec::send_sec_json(res, 200, ojson{
                {"engine", "pico-thor"},
                {"version", einfo.version},
                {"model", alias},
                {"api_key", cur_key},
                {"api_key_enabled", !cur_key.empty()},
                {"editable", key_mgr.editable()},
                {"pd_policy", ojson{{"supported", false}, {"editable", false}}},
                {"protocols", ojson::array({"openai_chat", "openai_completions", "anthropic_messages", "sglang_ops"})},
            }, cors_origin);
        });

        svr.Post("/api/admin/api-key", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_admin_req(key_mgr, req, res, cors_origin, true)) return;
            try {
                json body = json::parse(req.body);
                if (!body.is_object()) throw std::invalid_argument("body must be a JSON object");
                std::string next_key;
                if (body.value("action", "") == "rotate") {
                    next_key = "sk-pico-" + pico_sec::sec_random_hex(32);
                } else if (body.contains("api_key") && body["api_key"].is_string()) {
                    next_key = pico_sec::trim_ascii(body["api_key"].get<std::string>());
                } else {
                    throw std::invalid_argument("provide {\"api_key\":\"...\"} or {\"action\":\"rotate\"}");
                }
                std::string kerr;
                if (!key_mgr.update_live_and_persist(next_key, kerr)) {
                    pico_sec::send_sec_error(res, 400, kerr, cors_origin);
                    return;
                }
                metrics.set_api_key_enabled(!next_key.empty());
                metrics.log("srv", "info", "API key updated atomically and hot-reloaded live");
                pico_sec::send_sec_json(res, 200, ojson{
                    {"ok", true},
                    {"api_key", next_key},
                    {"api_key_enabled", !next_key.empty()},
                }, cors_origin);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin);
            }
        });

        svr.Post("/api/bench", [&](const httplib::Request& req, httplib::Response& res) {
            if (!pico_sec::check_control_post(key_mgr, req, res, cors_origin)) return;
            json body;
            try {
                body = req.body.empty() ? json::object() : json::parse(req.body);
            } catch (const std::exception& e) {
                pico_sec::send_sec_error(res, 400, e.what(), cors_origin);
                return;
            }
            bool expected = false;
            if (!bench_busy.compare_exchange_strong(expected, true)) {
                pico_sec::send_sec_error(res, 409, "A benchmark is already running", cors_origin, "conflict");
                return;
            }

            std::string mode = jget<std::string>(body, "mode", "decode");
            std::string ptype = jget<std::string>(body, "prompt_type", jget<std::string>(body, "promptType", "code"));
            int32_t b_max_tok = std::max(16, std::min(4096, jget<int32_t>(body, "max_tokens", jget<int32_t>(body, "maxTokens", 256))));
            int32_t start_ctx = std::max(0, jget<int32_t>(body, "start_ctx", jget<int32_t>(body, "startCtx", 0)));
            float b_temp = jget<float>(body, "temperature", 0.0f);
            std::string b_eff = jget<bool>(body, "thinking", false) ? "medium" : "low";

            std::vector<int32_t> conc_list;
            if (body.contains("concurrency") && body["concurrency"].is_array()) {
                for (const auto& x : body["concurrency"]) {
                    if (x.is_number_integer()) {
                        conc_list.push_back(std::max(1, std::min(eng.max_slots(), x.get<int>())));
                    }
                }
            }
            if (conc_list.empty()) {
                for (int c = 1; c <= eng.max_slots(); c *= 2) conc_list.push_back(c);
                if (conc_list.back() != eng.max_slots()) conc_list.push_back(eng.max_slots());
            }

            std::vector<int32_t> sz_list;
            if (body.contains("sizes") && body["sizes"].is_array()) {
                for (const auto& x : body["sizes"]) {
                    if (x.is_number_integer() && x.get<int32_t>() >= 128) {
                        sz_list.push_back(std::min<int32_t>(x.get<int32_t>(), eng.max_context() - 256));
                    }
                }
            }
            if (sz_list.empty()) sz_list = {4096, 16384, 32768, 65536};

            auto lease = std::make_shared<pico_sec::SseLease>(active_sse, max_sse_clients);
            if (!lease->acquired) {
                bench_busy.store(false);
                metrics.record_admission_rejected();
                res.set_header("Retry-After", "5");
                pico_sec::send_sec_error(res, 429, "Too many concurrent SSE streams", cors_origin, "rate_limit_error");
                return;
            }
            pico_sec::add_security_headers(res, cors_origin);
            res.set_header("Cache-Control", "no-cache");
            res.set_header("X-Accel-Buffering", "no");
            res.set_chunked_content_provider(
                "text/event-stream; charset=utf-8",
                [&, lease, mode, ptype, b_max_tok, start_ctx, b_temp, b_eff, conc_list, sz_list](size_t, httplib::DataSink& sink) -> bool {
                    struct BenchGuard {
                        std::atomic<bool>& flag;
                        ~BenchGuard() { flag.store(false); }
                    } guard{bench_busy};
                    auto sse_ev = [&](const char* ev, const ojson& d) -> bool {
                        std::string s = std::string("event: ") + ev + "\ndata: " +
                                        d.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        return sink.write(s.data(), s.size());
                    };
                    const std::string run_id = std::to_string(++req_counter);

                    if (mode == "prefill") {
                        for (size_t i = 0; i < sz_list.size() && !g_stop.load(); ++i) {
                            const int32_t sz = sz_list[i];
                            const int32_t eff_sz = std::max<int32_t>(128, std::min<int32_t>(sz, eng.max_context() - 256));
                            const std::string lbl = bench_fmt_size(sz);
                            const int base_pct = static_cast<int>((i * 100) / sz_list.size());
                            if (!sse_ev("status", ojson{{"phase", "running"}, {"label", lbl}, {"index", (int)i}, {"total", (int)sz_list.size()}, {"progressPct", base_pct}}))
                                return false;
                            auto pids = build_calibrated_muse_ids(tok, eff_sz, run_id + "-" + std::to_string(sz), "Reply with OK.", "low");
                            muse_http::RequestTracker trk(metrics, "/v1/chat/completions", "bench", false);
                            trk.on_engine_start();
                            muse::GenParams gp;
                            gp.max_tokens = 1;
                            gp.temperature = 0.0f;
                            gp.api = "bench";
                            gp.path = "/api/bench:prefill";
                            auto t0 = std::chrono::steady_clock::now();
                            auto sreq = sched.submit(std::move(pids), std::move(gp));
                            drain_sched_req(sreq, [&](int32_t) { trk.on_token(); return !g_stop.load(); }, []() { return true; });
                            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                            const auto& st = sreq->stats;
                            trk.record_complete(to_end_stats(st), st.prompt_tokens, st.finish_reason, "bp_" + run_id + "_" + std::to_string(i));
                            double pf_ms = (st.prefill_ms > 0.1) ? st.prefill_ms : wall_ms;
                            double pf_tps = (pf_ms > 0.1) ? (st.prompt_tokens * 1000.0 / pf_ms) : 0.0;
                            if (!sse_ev("result", ojson{
                                    {"size", sz}, {"label", lbl}, {"promptTokens", st.prompt_tokens},
                                    {"cachedTokens", st.cached_tokens}, {"prefillMs", std::round(pf_ms * 10.0) / 10.0},
                                    {"prefillTps", std::round(pf_tps * 10.0) / 10.0},
                                    {"ttftMs", std::round(wall_ms * 10.0) / 10.0},
                                    {"progressPct", static_cast<int>(((i + 1) * 100) / sz_list.size())}, {"error", nullptr},
                                })) return false;
                        }
                    } else {
                        for (size_t wi = 0; wi < conc_list.size() && !g_stop.load(); ++wi) {
                            const int c = conc_list[wi];
                            if (!sse_ev("status", ojson{{"phase", "running"}, {"concurrency", c}, {"index", (int)wi}, {"total", (int)conc_list.size()},
                                                        {"progressPct", static_cast<int>((wi * 100) / conc_list.size())}}))
                                return false;
                            struct SlotOut {
                                muse::GenStats st;
                                bool has_first = false;
                                double ttft_ms = 0.0;
                                std::chrono::steady_clock::time_point t_first, t_end;
                            };
                            std::vector<SlotOut> outs((size_t)c);
                            std::vector<std::future<void>> futs;
                            for (int s = 0; s < c; ++s) {
                                std::vector<int32_t> pids;
                                if (start_ctx > 0) {
                                    pids = build_calibrated_muse_ids(tok, start_ctx, run_id + "-" + std::to_string(wi) + "-" + std::to_string(s),
                                                                     bench_decode_prompt(ptype, s, run_id), b_eff);
                                } else {
                                    json msgs = json::array({{{"role", "user"}, {"content", bench_decode_prompt(ptype, s, run_id)}}});
                                    pids = tok.encode(render_muse_chat_prompt(msgs, b_eff), true);
                                }
                                futs.push_back(std::async(std::launch::async, [&, s, pids = std::move(pids)]() mutable {
                                    muse_http::RequestTracker trk(metrics, "/v1/chat/completions", "bench", false);
                                    trk.on_engine_start();
                                    muse::GenParams gp;
                                    gp.max_tokens = std::min<int>(b_max_tok, std::max<int>(1, eng.max_context() - (int)pids.size() - 32));
                                    gp.temperature = b_temp;
                                    gp.seed = (b_temp == 0.0f) ? 42ULL : (1000ULL + wi * 100 + s);
                                    gp.api = "bench";
                                    gp.path = "/api/bench";
                                    auto t_sub = std::chrono::steady_clock::now();
                                    auto sreq = sched.submit(std::move(pids), std::move(gp));
                                    drain_sched_req(sreq, [&](int32_t) {
                                        auto now = std::chrono::steady_clock::now();
                                        if (!outs[(size_t)s].has_first) {
                                            outs[(size_t)s].has_first = true;
                                            outs[(size_t)s].t_first = now;
                                            outs[(size_t)s].ttft_ms = std::chrono::duration<double, std::milli>(now - t_sub).count();
                                        }
                                        trk.on_token();
                                        return !g_stop.load();
                                    }, []() { return true; });
                                    outs[(size_t)s].t_end = std::chrono::steady_clock::now();
                                    if (!outs[(size_t)s].has_first) outs[(size_t)s].t_first = outs[(size_t)s].t_end;
                                    outs[(size_t)s].st = sreq->stats;
                                    trk.record_complete(to_end_stats(outs[(size_t)s].st, s), outs[(size_t)s].st.prompt_tokens,
                                                        outs[(size_t)s].st.finish_reason, "bd_" + run_id + "_" + std::to_string(s));
                                }));
                            }
                            for (auto& f : futs) f.get();
                            int64_t tot_comp = 0, tot_dec = 0, tot_steps = 0, tot_acc = 0;
                            double sum_dec_s = 0.0, sum_ttft = 0.0, sum_pt = 0.0, sum_ct = 0.0;
                            auto min_first = outs[0].t_first, max_end = outs[0].t_end;
                            for (int s = 0; s < c; ++s) {
                                const auto& o = outs[(size_t)s];
                                tot_comp += o.st.completion_tokens;
                                tot_dec += std::max(0, o.st.completion_tokens - 1);
                                tot_steps += o.st.spec_steps;
                                tot_acc += o.st.spec_accepted;
                                sum_dec_s += o.st.decode_ms / 1000.0;
                                sum_ttft += o.ttft_ms;
                                sum_pt += o.st.prompt_tokens;
                                sum_ct += o.st.cached_tokens;
                                if (o.t_first < min_first) min_first = o.t_first;
                                if (o.t_end > max_end) max_end = o.t_end;
                            }
                            double wall_dec_s = std::max(0.001, std::chrono::duration<double>(max_end - min_first).count());
                            double mean_tps = (sum_dec_s > 0.001) ? (tot_dec / sum_dec_s) : 0.0;
                            double agg_tps  = (c == 1) ? mean_tps : (tot_dec / wall_dec_s);
                            double al = (tot_steps > 0) ? ((double)tot_acc / tot_steps) : 0.0;
                            if (!sse_ev("result", ojson{
                                    {"concurrency", c}, {"streamsOk", c}, {"streamsFailed", 0},
                                    {"aggregateDecodeTps", std::round(agg_tps * 10.0) / 10.0},
                                    {"meanDecodeTps", std::round(mean_tps * 10.0) / 10.0},
                                    {"meanTtftMs", std::round((sum_ttft / c) * 10.0) / 10.0},
                                    {"totalCompletionTokens", tot_comp},
                                    {"contextTokens", start_ctx > 0 ? (int32_t)std::llround(sum_pt / c) : 0},
                                    {"cachedTokens", (int32_t)std::llround(sum_ct / c)},
                                    {"warmed", false}, {"al", std::round(al * 100.0) / 100.0},
                                    {"progressPct", static_cast<int>(((wi + 1) * 100) / conc_list.size())}, {"error", nullptr},
                                })) return false;
                        }
                    }
                    (void)sse_ev("done", ojson{{"status", "completed"}, {"error", nullptr}});
                    sink.done();
                    return true;
                });
        });

        svr.Get("/api/hello", [&](const httplib::Request&, httplib::Response& res) {
            pico_sec::add_agent_cors_headers(res);
            res.set_content(json({{"status", "ok"}}).dump(), "application/json");
        });

        svr.Get("/v1/status", [&](const httplib::Request& req, httplib::Response& res) {
            if (!check_auth(req, res, false, false)) return;
            auto st = sched.status();
            size_t free_b = 0, total_b = 0;
            cudaMemGetInfo(&free_b, &total_b);
            json j = {
                {"status", "ok"},
                {"version", einfo.version},
                {"model", alias},
                {"kv_dtype", einfo.kv_dtype},
                {"max_slots", st.max_slots},
                {"active_slots", st.active_slots},
                {"max_context", st.max_context},
                {"paged_kv", st.paged_kv},
                {"paged_total_pages", st.paged_total_pages},
                {"paged_free_pages", st.paged_free_pages},
                {"paged_tips_used", st.paged_tips_used},
                {"paged_tips_max", st.paged_tips_max},
                {"paged_radix_nodes", st.paged_radix_nodes},
                {"weight_vram_gib", (double)st.weight_vram_bytes / (1024.0 * 1024.0 * 1024.0)},
                {"kv_vram_gib", (double)st.kv_vram_bytes / (1024.0 * 1024.0 * 1024.0)},
                {"pool_vram_gib", (double)st.pool_vram_bytes / (1024.0 * 1024.0 * 1024.0)},
                {"vram_used_gib", (double)(total_b - free_b) / (1024.0 * 1024.0 * 1024.0)},
                {"vram_total_gib", (double)total_b / (1024.0 * 1024.0 * 1024.0)},
                {"total_prompt_tokens", st.total_prompt_tokens},
                {"total_completion_tokens", st.total_completion_tokens}
            };
            ojson oj = ojson::parse(j.dump());
            const ojson extra = metrics.status_extra();
            for (const auto& [k, v] : extra.items()) oj[k] = v;
            pico_sec::send_sec_json(res, 200, oj, cors_origin);
        });

        svr.Post("/v1/nll", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            std::vector<int32_t> ids;
            if (body.contains("tokens") && body["tokens"].is_array()) {
                for (const auto& t : body["tokens"]) if (t.is_number_integer()) ids.push_back(t.get<int32_t>());
            } else if (body.contains("messages") && body["messages"].is_array()) {
                std::string eff = jget<std::string>(body, "reasoning_effort", effort);
                ids = tok.encode(render_muse_chat_prompt(body["messages"], eff), true);
            } else {
                std::string txt = body.contains("prompt") && body["prompt"].is_string()
                    ? body["prompt"].get<std::string>()
                    : jget<std::string>(body, "input", "");
                ids = tok.encode(txt, true);
            }
            std::vector<float> nlls;
            std::string err_nll;
            if (!sched.eval_nll(std::move(ids), nlls, err_nll)) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", err_nll}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            double sum = 0.0;
            for (float v : nlls) sum += v;
            double mean = nlls.empty() ? 0.0 : (sum / nlls.size());
            json resp = {
                {"object", "nll"},
                {"model", alias},
                {"evaluated_tokens", nlls.size()},
                {"sum_nll", sum},
                {"mean_nll", mean},
                {"ppl", std::exp(std::min(mean, 50.0))},
                {"nlls", nlls}
            };
            res.set_content(resp.dump(), "application/json");
        });

        svr.Post("/api/event_logging/batch", [&](const httplib::Request&, httplib::Response& res) {
            add_cors(res);
            res.status = 200;
        });

        svr.Get("/v1/models", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json j = {
                {"object", "list"},
                {"data", json::array({{
                    {"id", alias},
                    {"object", "model"},
                    {"owned_by", "meta-models"},
                    {"max_model_len", eng.max_context()}
                }})}
            };
            res.set_content(j.dump(), "application/json");
        });

        svr.Get(R"(/v1/models/(.+))", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            std::string mid = req.matches[1].str();
            if (mid != alias) {
                res.status = 404;
                res.set_content(json({{"error", {{"message", "Model not found: " + mid}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            json j = {
                {"id", alias},
                {"object", "model"},
                {"owned_by", "meta-models"},
                {"max_model_len", eng.max_context()}
            };
            res.set_content(j.dump(), "application/json");
        });

        // Token-counting endpoints (used by Claude Code /v1/messages/count_tokens via Sub2API & Codex /v1/responses/input_tokens)
        auto count_request_tokens = [&](const json& body) -> int {
            json msgs = json::array();
            if (body.contains("instructions") && body["instructions"].is_string()) {
                msgs.push_back({{"role", "system"}, {"content", body["instructions"].get<std::string>()}});
            } else if (body.contains("system")) {
                if (body["system"].is_string()) {
                    msgs.push_back({{"role", "system"}, {"content", body["system"].get<std::string>()}});
                } else if (body["system"].is_array()) {
                    msgs.push_back({{"role", "system"}, {"content", body["system"]}});
                }
            }
            if (body.contains("messages") && body["messages"].is_array()) {
                for (const auto& m : body["messages"]) msgs.push_back(m);
            } else if (body.contains("input")) {
                const auto& inp = body["input"];
                if (inp.is_string()) {
                    msgs.push_back({{"role", "user"}, {"content", inp.get<std::string>()}});
                } else if (inp.is_array()) {
                    for (const auto& item : inp) {
                        if (!item.is_object()) continue;
                        std::string itype = item.value("type", "");
                        if (itype == "function_call") {
                            msgs.push_back({
                                {"role", "assistant"},
                                {"tool_calls", json::array({{
                                    {"id", item.value("call_id", item.value("id", ""))},
                                    {"type", "function"},
                                    {"function", {{"name", item.value("name", "")}, {"arguments", item.value("arguments", "{}")}}}
                                }})}
                            });
                        } else if (itype == "function_call_output") {
                            msgs.push_back({
                                {"role", "tool"},
                                {"tool_call_id", item.value("call_id", "")},
                                {"content", item.contains("output") ? item["output"] : json("")}
                            });
                        } else if (item.contains("role")) {
                            msgs.push_back(item);
                        } else if (item.contains("content")) {
                            msgs.push_back({{"role", "user"}, {"content", item["content"]}});
                        }
                    }
                }
            }
            json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : json::array();
            json rf = (body.contains("response_format") && body["response_format"].is_object()) ? body["response_format"] : json::object();
            std::string eff = jget<std::string>(body, "reasoning_effort", effort);
            std::vector<json> img_specs;
            std::string p = render_muse_chat_prompt(msgs, eff, tools, rf, &img_specs);
            auto ids = tok.encode(p, true);
            int extra = 0;
            for (const auto& sp : img_specs) {
                extra += muse::estimate_image_tokens(sp) + 1;
            }
            return (int)ids.size() + extra;
        };

        svr.Post("/v1/responses/input_tokens", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            try {
                json body = json::parse(req.body);
                int n = count_request_tokens(body);
                res.set_content(json({{"object", "response.input_tokens"}, {"input_tokens", n}}).dump(), "application/json");
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            }
        });

        svr.Post("/v1/messages/count_tokens", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res, true)) return;
            try {
                json body = json::parse(req.body);
                int n = count_request_tokens(body);
                res.set_content(json({{"input_tokens", n}}).dump(), "application/json");
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
            }
        });

        svr.Post("/v1/completions", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            std::string prompt_str;
            if (body.contains("prompt")) {
                if (body["prompt"].is_string()) prompt_str = body["prompt"].get<std::string>();
                else if (body["prompt"].is_array() && !body["prompt"].empty() && body["prompt"][0].is_string())
                    prompt_str = body["prompt"][0].get<std::string>();
            }
            auto prompt_ids = tok.encode(prompt_str, true);
            if ((int)prompt_ids.size() >= eng.max_context()) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", "context_length_exceeded"}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            muse::GenParams gp;
            int req_max = jget<int>(body, "max_tokens", 32768);
            if (req_max <= 0) req_max = 32768;
            gp.max_tokens  = std::min(req_max, std::max(1, eng.max_context() - (int)prompt_ids.size()));
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.api         = "openai";
            gp.path        = "/v1/chat/completions";
            gp.seed        = body.contains("seed") && body["seed"].is_number_integer()
                             ? body["seed"].get<uint64_t>()
                             : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();
            const std::string cid = "cmpl-muse-" + std::to_string(++req_counter);
            const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const bool stream = jget<bool>(body, "stream", false);

            if (!stream) {
                auto sreq = sched.submit(std::move(prompt_ids), std::move(gp));
                std::vector<int32_t> out_ids;
                drain_sched_req(sreq,
                    [&](int32_t id) { out_ids.push_back(id); return !g_stop.load(std::memory_order_acquire); },
                    []() { return !g_stop.load(std::memory_order_acquire); });
                const muse::GenStats& st = sreq->stats;
                std::string text = tok.decode(out_ids, true);
                json resp = {
                    {"id", cid},
                    {"object", "text_completion"},
                    {"created", created},
                    {"model", alias},
                    {"choices", json::array({{{"index", 0}, {"text", text}, {"finish_reason", st.finish_reason}}})},
                    {"usage", {
                        {"prompt_tokens", st.prompt_tokens},
                        {"completion_tokens", st.completion_tokens},
                        {"total_tokens", st.prompt_tokens + st.completion_tokens}
                    }}
                };
                res.set_content(resp.dump(), "application/json");
            } else {
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&sched, &tok, &alias, prompt_ids = std::move(prompt_ids), gp = std::move(gp), cid, created](size_t, httplib::DataSink& sink) mutable {
                        static const char kPing[] = ": keepalive\n\n";
                        if (!sink.write(kPing, sizeof(kPing) - 1)) return false;
                        auto sreq = sched.submit(std::move(prompt_ids), std::move(gp));
                        muse::IncrementalUTF8Decoder utf8;
                        bool dead = false;
                        drain_sched_req(sreq,
                            [&](int32_t id) -> bool {
                                if (tok.is_special(id)) return true;
                                std::string piece = utf8.feed(tok.decode_token(id));
                                if (piece.empty()) return true;
                                json chunk = {
                                    {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                    {"choices", json::array({{{"index", 0}, {"text", piece}, {"finish_reason", nullptr}}})}
                                };
                                std::string line = "data: " + chunk.dump() + "\n\n";
                                if (!sink.write(line.data(), line.size())) { dead = true; return false; }
                                return true;
                            },
                            [&]() -> bool {
                                return (!sink.is_writable || sink.is_writable()) && sink.write(kPing, sizeof(kPing) - 1);
                            });
                        const muse::GenStats& st = sreq->stats;
                        if (!dead) {
                            std::string tail = utf8.flush();
                            if (!tail.empty()) {
                                json chunk = {
                                    {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                    {"choices", json::array({{{"index", 0}, {"text", tail}, {"finish_reason", nullptr}}})}
                                };
                                std::string line = "data: " + chunk.dump() + "\n\n";
                                sink.write(line.data(), line.size());
                            }
                            json fin = {
                                {"id", cid}, {"object", "text_completion"}, {"created", created}, {"model", alias},
                                {"choices", json::array({{{"index", 0}, {"text", ""}, {"finish_reason", st.finish_reason}}})},
                                {"usage", {
                                    {"prompt_tokens", st.prompt_tokens},
                                    {"completion_tokens", st.completion_tokens},
                                    {"total_tokens", st.prompt_tokens + st.completion_tokens}
                                }}
                            };
                            std::string end_s = "data: " + fin.dump() + "\n\ndata: [DONE]\n\n";
                            sink.write(end_s.data(), end_s.size());
                            sink.done();
                        }
                        return false;
                    });
            }
        });

        svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                return;
            }
            const bool stream = jget<bool>(body, "stream", false);

            // Resolve reasoning_effort across OpenAI / chat_template_kwargs / Anthropic-translated fields
            std::string eff = jget<std::string>(body, "reasoning_effort", "");
            if (eff.empty() && body.contains("reasoning") && body["reasoning"].is_object()) {
                eff = jget<std::string>(body["reasoning"], "effort", "");
            }
            if (eff.empty() && body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object()) {
                eff = jget<std::string>(body["chat_template_kwargs"], "reasoning_effort", "");
            }
            if (eff.empty() && body.contains("thinking") && body["thinking"].is_object()) {
                std::string ttype = jget<std::string>(body["thinking"], "type", "");
                if (ttype == "disabled") {
                    eff = "low";
                } else {
                    int btok = jget<int>(body["thinking"], "budget_tokens", 0);
                    if (btok > 0 && btok <= 2048)       eff = "low";
                    else if (btok > 0 && btok <= 8192)  eff = "medium";
                    else if (btok > 0 && btok <= 24576) eff = "high";
                }
            }
            if (eff.empty()) eff = effort;

            // Tools & tool_choice handling
            json tools = (body.contains("tools") && body["tools"].is_array()) ? body["tools"] : json::array();
            if (body.contains("tool_choice")) {
                const auto& tc = body["tool_choice"];
                if (tc.is_string() && tc.get<std::string>() == "none") {
                    tools = json::array();
                } else if (tc.is_object() && tc.contains("function") && tc["function"].is_object() &&
                           tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                    std::string forced = tc["function"]["name"].get<std::string>();
                    json filtered = json::array();
                    for (const auto& t : tools) {
                        const auto& fn = (t.is_object() && t.contains("function") && t["function"].is_object()) ? t["function"] : t;
                        if (fn.is_object() && fn.value("name", "") == forced) filtered.push_back(t);
                    }
                    if (!filtered.empty()) tools = std::move(filtered);
                }
            }
            json response_format = (body.contains("response_format") && body["response_format"].is_object())
                                       ? body["response_format"]
                                       : json::object();

            std::vector<std::string> stop_strs;
            if (body.contains("stop")) {
                if (body["stop"].is_string()) {
                    std::string s = body["stop"].get<std::string>();
                    if (!s.empty()) stop_strs.push_back(std::move(s));
                } else if (body["stop"].is_array()) {
                    for (const auto& item : body["stop"]) {
                        if (item.is_string()) {
                            std::string s = item.get<std::string>();
                            if (!s.empty()) stop_strs.push_back(std::move(s));
                        }
                    }
                }
            }

            bool include_usage = true;
            if (body.contains("stream_options") && body["stream_options"].is_object()) {
                include_usage = jget<bool>(body["stream_options"], "include_usage", true);
            }

            std::vector<json> img_specs;
            std::string prompt_str = render_muse_chat_prompt(
                body.value("messages", json::array()), eff, tools, response_format, &img_specs);
            auto raw_ids = tok.encode(prompt_str, true);
            std::vector<int32_t> prompt_ids;
            std::vector<muse::MuseProcessedImage> proc_images;
            if (img_specs.empty()) {
                prompt_ids = std::move(raw_ids);
            } else {
                if (!eng.has_vision()) {
                    res.status = 400;
                    res.set_content(json({{"error", {{"message", "Vision inputs provided, but model has no vision weights loaded"}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                    return;
                }
                if (img_specs.size() > static_cast<size_t>(pico_sec::kMaxImagesPerRequest)) {
                    res.status = 400;
                    res.set_content(json({{"error", {{"message", "too many images in request (max 64)"}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                    return;
                }
                try {
                    prompt_ids.reserve(raw_ids.size() + img_specs.size() * 256);
                    size_t img_idx = 0;
                    for (int32_t id : raw_ids) {
                        if (id == muse::kTokPatch && img_idx < img_specs.size()) {
                            int32_t off = static_cast<int32_t>(prompt_ids.size()) + 1;
                            auto im = muse::preprocess_image_spec(img_specs[img_idx++], off);
                            prompt_ids.push_back(muse::kTokImageStart);
                            prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(im.num_merged_tokens()), muse::kTokPatch);
                            prompt_ids.push_back(muse::kTokImageEnd);
                            proc_images.push_back(std::move(im));
                        } else {
                            prompt_ids.push_back(id);
                        }
                    }
                    if (img_idx != img_specs.size()) {
                        throw muse::VisionInputError("image placeholder count mismatch");
                    }
                } catch (const muse::VisionOverloadedError& e) {
                    metrics.record_admission_rejected();
                    res.set_header("Retry-After", "5");
                    res.status = 429;
                    res.set_content(json({{"error", {{"message", e.what()}, {"type", "rate_limit_error"}}}}).dump(), "application/json");
                    return;
                } catch (const std::exception& e) {
                    res.status = 400;
                    res.set_content(json({{"error", {{"message", e.what()}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                    return;
                }
            }

            if ((int)prompt_ids.size() >= eng.max_context()) {
                res.status = 400;
                res.set_content(json({{"error", {
                    {"message", "Prompt length (" + std::to_string(prompt_ids.size()) +
                                ") exceeds max_context (" + std::to_string(eng.max_context()) + ")"},
                    {"type", "invalid_request_error"},
                    {"code", "context_length_exceeded"}
                }}}).dump(), "application/json");
                return;
            }

            int req_max = -1;
            if (body.contains("max_completion_tokens") && body["max_completion_tokens"].is_number_integer()) {
                req_max = body["max_completion_tokens"].get<int>();
            } else if (body.contains("max_tokens") && body["max_tokens"].is_number_integer()) {
                req_max = body["max_tokens"].get<int>();
            }
            if (req_max <= 0) req_max = 32768;
            const int avail = std::max(1, eng.max_context() - (int)prompt_ids.size());

            muse::GenParams gp;
            gp.max_tokens  = std::min(req_max, avail);
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            gp.images      = std::move(proc_images);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.seed        = body.contains("seed") && body["seed"].is_number_integer()
                             ? body["seed"].get<uint64_t>()
                             : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

            const std::string cid = "chatcmpl-muse-" + std::to_string(++req_counter);
            const int64_t created = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const size_t n_tools_in = tools.size();

            const std::string mon_id = metrics.monitor_begin("/v1/chat/completions", alias, ojson::parse(body.dump()), stream);
            if (!stream) {
                auto trk = std::make_shared<muse_http::RequestTracker>(metrics, "/v1/chat/completions", "openai", false);
                trk->on_engine_start();
                auto sreq = sched.submit(std::move(prompt_ids), std::move(gp));
                MuseChannelParser parser;
                parser.set_tools(tools);
                std::string all_r, all_c, dr, dc;
                std::vector<muse::ParsedToolCall> all_tcs, dtcs;
                int reasoning_toks = 0;
                bool hit_stop = false;

                drain_sched_req(sreq,
                    [&](int32_t id) -> bool {
                        trk->on_token();
                        bool was_self = (parser.state == MuseChannelParser::State::SelfBody);
                        parser.feed_token(id, tok, dr, dc, dtcs);
                        if (was_self || !dr.empty()) ++reasoning_toks;
                        all_r += dr;
                        all_c += dc;
                        for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                        if (!stop_strs.empty() && !dc.empty()) {
                            for (const auto& s : stop_strs) {
                                size_t sp = all_c.find(s);
                                if (sp != std::string::npos) {
                                    all_c.resize(sp);
                                    hit_stop = true;
                                    return false;
                                }
                            }
                        }
                        return !g_stop.load(std::memory_order_acquire);
                    },
                    []() { return !g_stop.load(std::memory_order_acquire); });
                const muse::GenStats& st = sreq->stats;
                if (!hit_stop && st.finish_reason != "cancelled" && st.finish_reason != "timeout") {
                    parser.flush(dr, dc, dtcs);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                }

                std::string fin = hit_stop ? "stop" : st.finish_reason;
                json msg = {{"role", "assistant"}};
                if (!all_r.empty()) msg["reasoning_content"] = all_r;
                if (!all_tcs.empty()) {
                    msg["content"] = all_c.empty() ? json(nullptr) : json(all_c);
                    json tc_arr = json::array();
                    for (const auto& tc : all_tcs) {
                        tc_arr.push_back({
                            {"id", next_call_id()},
                            {"type", "function"},
                            {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}
                        });
                    }
                    msg["tool_calls"] = std::move(tc_arr);
                    if (fin == "stop") fin = "tool_calls";
                } else {
                    msg["content"] = all_c;
                }

                double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                    ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                fprintf(stderr, "[req] /v1/chat/completions stream=0 in=%d cached=%d out=%d tools=%zu tc=%zu pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s\n",
                        st.prompt_tokens, st.cached_tokens, st.completion_tokens, n_tools_in, all_tcs.size(),
                        st.prefill_ms, dec_tps, al, fin.c_str());
                fflush(stderr);

                json resp = {
                    {"id", cid},
                    {"object", "chat.completion"},
                    {"created", created},
                    {"model", alias},
                    {"choices", json::array({{
                        {"index", 0},
                        {"message", std::move(msg)},
                        {"finish_reason", fin}
                    }})},
                    {"usage", {
                        {"prompt_tokens", st.prompt_tokens},
                        {"completion_tokens", st.completion_tokens},
                        {"total_tokens", st.prompt_tokens + st.completion_tokens},
                        {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}},
                        {"completion_tokens_details", {{"reasoning_tokens", reasoning_toks}}}
                    }},
                    {"timings", {
                        {"prefill_ms", st.prefill_ms},
                        {"decode_ms", st.decode_ms},
                        {"decode_tok_s", dec_tps},
                        {"spec_al", al}
                    }}
                };
                metrics.record_tool_anomalies(parser.tool_calls_unread, parser.tool_args_repaired);
                trk->record_complete(to_end_stats(st), st.prompt_tokens, fin, cid);
                metrics.monitor_set_json_response(mon_id, 200, ojson::parse(resp.dump()));
                res.set_header("x-reasoning-included", "1");
                res.set_content(resp.dump(), "application/json");
            } else {
                res.set_header("x-reasoning-included", "1");
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                auto trk = std::make_shared<muse_http::RequestTracker>(metrics, "/v1/chat/completions", "openai", true);
                trk->on_engine_start();
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&sched, &tok, &alias, &metrics, mon_id, trk, &next_call_id,
                     prompt_ids = std::move(prompt_ids), tools = std::move(tools),
                     stop_strs = std::move(stop_strs), gp = std::move(gp), cid, created, include_usage, n_tools_in](size_t, httplib::DataSink& sink) mutable {
                        static const char kPing[] = ": keepalive\n\n";
                        if (!sink.write(kPing, sizeof(kPing) - 1)) return false;
                        auto sreq = sched.submit(std::move(prompt_ids), std::move(gp));
                        MuseChannelParser parser;
                        parser.set_tools(tools);
                        bool sent_role = false;
                        bool had_tool_calls = false;
                        bool hit_stop = false;
                        bool client_dead = false;
                        int tc_index = 0;
                        int reasoning_toks = 0;
                        std::string stop_buf;
                        size_t max_stop_len = 0;
                        for (const auto& s : stop_strs) max_stop_len = std::max(max_stop_len, s.size());

                        auto send_delta = [&](json delta, const json& fin_reason = nullptr) -> bool {
                            if (!sent_role && !delta.empty()) {
                                delta["role"] = "assistant";
                                sent_role = true;
                            }
                            json chunk = {
                                {"id", cid},
                                {"object", "chat.completion.chunk"},
                                {"created", created},
                                {"model", alias},
                                {"choices", json::array({{{"index", 0}, {"delta", std::move(delta)}, {"finish_reason", fin_reason}}})}
                            };
                            std::string line = "data: " + chunk.dump() + "\n\n";
                            if (!sink.write(line.data(), line.size())) {
                                client_dead = true;
                                return false;
                            }
                            return true;
                        };

                        auto emit_content = [&](const std::string& dc) -> bool {
                            if (dc.empty()) return true;
                            if (stop_strs.empty()) {
                                return send_delta(json{{"content", dc}});
                            }
                            stop_buf += dc;
                            size_t best_pos = std::string::npos;
                            for (const auto& s : stop_strs) {
                                size_t sp = stop_buf.find(s);
                                if (sp != std::string::npos && sp < best_pos) best_pos = sp;
                            }
                            if (best_pos != std::string::npos) {
                                hit_stop = true;
                                if (best_pos > 0) {
                                    if (!send_delta(json{{"content", stop_buf.substr(0, best_pos)}})) return false;
                                }
                                stop_buf.clear();
                                return false;
                            }
                            if (stop_buf.size() >= max_stop_len) {
                                size_t emit_len = stop_buf.size() - (max_stop_len - 1);
                                std::string piece = stop_buf.substr(0, emit_len);
                                stop_buf.erase(0, emit_len);
                                return send_delta(json{{"content", std::move(piece)}});
                            }
                            return true;
                        };

                        auto emit_tcs = [&](const std::vector<muse::ParsedToolCall>& dtcs) -> bool {
                            for (const auto& tc : dtcs) {
                                had_tool_calls = true;
                                json delta = {
                                    {"tool_calls", json::array({{
                                        {"index", tc_index++},
                                        {"id", next_call_id()},
                                        {"type", "function"},
                                        {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}
                                    }})}
                                };
                                if (!send_delta(std::move(delta))) return false;
                            }
                            return true;
                        };

                        std::string recent_r;
                        int step_chk = 0;
                        drain_sched_req(sreq,
                            [&](int32_t id) -> bool {
                                trk->on_token();
                                if ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable()) {
                                    client_dead = true;
                                    return false;
                                }
                                std::string dr, dc;
                                std::vector<muse::ParsedToolCall> dtcs;
                                bool was_self = (parser.state == MuseChannelParser::State::SelfBody);
                                parser.feed_token(id, tok, dr, dc, dtcs);
                                if (was_self || !dr.empty()) ++reasoning_toks;
                                if (!dr.empty()) {
                                    recent_r += dr;
                                    if (recent_r.size() > 2048) recent_r.erase(0, recent_r.size() - 1536);
                                    if (reasoning_toks > 2048 && recent_r.size() >= 600) {
                                        std::string_view tail(recent_r.data() + recent_r.size() - 120, 120);
                                        int reps = 0;
                                        size_t pos = 0;
                                        while ((pos = recent_r.find(tail, pos)) != std::string::npos) {
                                            ++reps;
                                            pos += tail.size();
                                        }
                                        if (reps >= 4) { metrics.record_reasoning_recovery(); return false; }
                                    }
                                    if (!send_delta(json{{"reasoning_content", std::move(dr)}})) return false;
                                }
                                if (!dc.empty() && !emit_content(dc)) return false;
                                if (!dtcs.empty() && !emit_tcs(dtcs)) return false;
                                return true;
                            },
                            [&]() -> bool {
                                if ((sink.is_writable && !sink.is_writable()) || !sink.write(kPing, sizeof(kPing) - 1)) {
                                    client_dead = true;
                                    return false;
                                }
                                return true;
                            });
                        const muse::GenStats& st = sreq->stats;

                        if (!client_dead && !hit_stop) {
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.flush(dr, dc, dtcs);
                            if (!dr.empty()) (void)send_delta(json{{"reasoning_content", std::move(dr)}});
                            if (!dc.empty()) (void)emit_content(dc);
                            if (!stop_buf.empty() && !hit_stop) {
                                (void)send_delta(json{{"content", stop_buf}});
                                stop_buf.clear();
                            }
                            if (!dtcs.empty()) (void)emit_tcs(dtcs);
                        }

                        std::string fin = hit_stop ? "stop" : st.finish_reason;
                        if (had_tool_calls && fin == "stop") fin = "tool_calls";

                        double dec_tps = (st.completion_tokens > 1 && st.decode_ms > 0)
                            ? (st.completion_tokens - 1) * 1000.0 / st.decode_ms : 0.0;
                        double al = st.spec_steps > 0 ? (double)st.spec_accepted / st.spec_steps : 0.0;
                        fprintf(stderr, "[req] /v1/chat/completions stream=1 in=%d cached=%d out=%d tools=%zu tc=%d pf=%.1fms dec=%.1ft/s AL=%.2f fin=%s%s\n",
                                st.prompt_tokens, st.cached_tokens, st.completion_tokens, n_tools_in, tc_index,
                                st.prefill_ms, dec_tps, al, fin.c_str(), client_dead ? " CANCELLED" : "");
                        fflush(stderr);

                        if (client_dead) {
                            trk->record_cancelled();
                            metrics.monitor_finish(mon_id, 499, ojson::object(), ojson::object(), "client disconnected");
                        } else {
                            metrics.record_tool_anomalies(parser.tool_calls_unread, parser.tool_args_repaired);
                            trk->record_complete(to_end_stats(st), st.prompt_tokens, fin, cid);
                            metrics.monitor_finish(mon_id, 200,
                                ojson{{"prompt_tokens", st.prompt_tokens}, {"completion_tokens", st.completion_tokens}},
                                ojson{{"prefill_ms", st.prefill_ms}, {"decode_ms", st.decode_ms}, {"decode_tok_s", dec_tps}, {"spec_al", al}});
                            (void)send_delta(json::object(), fin);
                            if (include_usage) {
                                json uchunk = {
                                    {"id", cid},
                                    {"object", "chat.completion.chunk"},
                                    {"created", created},
                                    {"model", alias},
                                    {"choices", json::array()},
                                    {"usage", {
                                        {"prompt_tokens", st.prompt_tokens},
                                        {"completion_tokens", st.completion_tokens},
                                        {"total_tokens", st.prompt_tokens + st.completion_tokens},
                                        {"prompt_tokens_details", {{"cached_tokens", st.cached_tokens}}},
                                        {"completion_tokens_details", {{"reasoning_tokens", reasoning_toks}}}
                                    }},
                                    {"timings", {
                                        {"prefill_ms", st.prefill_ms},
                                        {"decode_ms", st.decode_ms},
                                        {"decode_tok_s", dec_tps},
                                        {"spec_al", al}
                                    }}
                                };
                                std::string uline = "data: " + uchunk.dump() + "\n\n";
                                sink.write(uline.data(), uline.size());
                            }
                            static const char kDone[] = "data: [DONE]\n\n";
                            sink.write(kDone, sizeof(kDone) - 1);
                            sink.done();
                        }
                        return false;
                    });
            }
        });

        // Native Anthropic Claude Code Messages API (/v1/messages)
        svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
            add_cors(res);
            if (!check_auth(req, res, true)) return;
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception& e) {
                res.status = 400;
                res.set_content(json({{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", e.what()}}}}).dump(), "application/json");
                return;
            }
            const bool stream = jget<bool>(body, "stream", false);

            // Translate Anthropic system + messages -> OpenAI/Muse messages array
            json msgs = json::array();
            if (body.contains("system")) {
                if (body["system"].is_string()) {
                    std::string s = body["system"].get<std::string>();
                    if (!s.empty()) msgs.push_back({{"role", "system"}, {"content", std::move(s)}});
                } else if (body["system"].is_array()) {
                    std::string s;
                    for (const auto& blk : body["system"]) {
                        if (blk.is_object() && blk.value("type", "text") == "text" && blk.contains("text") && blk["text"].is_string()) {
                            if (!s.empty()) s += "\n";
                            s += blk["text"].get<std::string>();
                        }
                    }
                    if (!s.empty()) msgs.push_back({{"role", "system"}, {"content", std::move(s)}});
                }
            }
            if (body.contains("messages") && body["messages"].is_array()) {
                for (const auto& m : body["messages"]) {
                    if (!m.is_object()) continue;
                    std::string role = m.value("role", "user");
                    if (!m.contains("content") || m["content"].is_string()) {
                        msgs.push_back({{"role", role}, {"content", m.value("content", "")}});
                        continue;
                    }
                    if (!m["content"].is_array()) continue;
                    std::string text_acc, think_acc;
                    json user_parts = json::array();
                    bool has_user_media = false;
                    json tc_arr = json::array();
                    std::vector<json> tool_results;
                    for (const auto& blk : m["content"]) {
                        if (!blk.is_object()) continue;
                        std::string btype = blk.value("type", "");
                        if (btype == "text" && blk.contains("text") && blk["text"].is_string()) {
                            const std::string& t = blk["text"].get<std::string>();
                            text_acc += t;
                            user_parts.push_back({{"type", "text"}, {"text", t}});
                        } else if (btype == "image" || btype == "image_url" || btype == "input_image") {
                            has_user_media = true;
                            user_parts.push_back(blk);
                        } else if (btype == "thinking" && blk.contains("thinking") && blk["thinking"].is_string()) {
                            think_acc += blk["thinking"].get<std::string>();
                        } else if (btype == "tool_use") {
                            std::string tid = blk.value("id", next_call_id());
                            std::string tname = blk.value("name", "");
                            std::string targs = (blk.contains("input") && blk["input"].is_object()) ? blk["input"].dump() : "{}";
                            tc_arr.push_back({{"id", tid}, {"type", "function"}, {"function", {{"name", tname}, {"arguments", targs}}}});
                        } else if (btype == "tool_result") {
                            std::string tid = blk.value("tool_use_id", "");
                            std::string rtxt;
                            if (blk.contains("content")) {
                                if (blk["content"].is_string()) rtxt = blk["content"].get<std::string>();
                                else if (blk["content"].is_array()) {
                                    for (const auto& sub : blk["content"]) {
                                        if (sub.is_object() && sub.contains("text") && sub["text"].is_string()) {
                                            if (!rtxt.empty()) rtxt += "\n";
                                            rtxt += sub["text"].get<std::string>();
                                        }
                                    }
                                } else rtxt = blk["content"].dump();
                            }
                            tool_results.push_back({{"role", "tool"}, {"tool_call_id", tid}, {"content", rtxt}});
                        }
                    }
                    if (role == "assistant") {
                        json am = {{"role", "assistant"}, {"content", text_acc}};
                        if (!think_acc.empty()) am["reasoning_content"] = think_acc;
                        if (!tc_arr.empty()) am["tool_calls"] = std::move(tc_arr);
                        msgs.push_back(std::move(am));
                    } else {
                        for (auto& tr : tool_results) msgs.push_back(std::move(tr));
                        if (has_user_media) {
                            msgs.push_back({{"role", "user"}, {"content", std::move(user_parts)}});
                        } else if (!text_acc.empty() || tool_results.empty()) {
                            msgs.push_back({{"role", "user"}, {"content", text_acc}});
                        }
                    }
                }
            }

            // Translate Anthropic tools (input_schema -> parameters) & tool_choice
            json tools = json::array();
            if (body.contains("tools") && body["tools"].is_array()) {
                for (const auto& t : body["tools"]) {
                    if (!t.is_object()) continue;
                    std::string tname = t.value("name", "");
                    if (tname.empty()) continue;
                    json params = t.contains("input_schema") ? t["input_schema"]
                                : (t.contains("parameters") ? t["parameters"] : json::object());
                    tools.push_back({{"type", "function"}, {"function", {
                        {"name", tname},
                        {"description", t.value("description", "")},
                        {"parameters", std::move(params)}
                    }}});
                }
            }
            if (body.contains("tool_choice") && body["tool_choice"].is_object()) {
                std::string tctype = body["tool_choice"].value("type", "");
                if (tctype == "none") tools = json::array();
                else if (tctype == "tool") {
                    std::string forced = body["tool_choice"].value("name", "");
                    json filtered = json::array();
                    for (const auto& t : tools) {
                        if (t["function"].value("name", "") == forced) filtered.push_back(t);
                    }
                    if (!filtered.empty()) tools = std::move(filtered);
                }
            }

            std::string eff = jget<std::string>(body, "reasoning_effort", "");
            bool emit_thinking = true;
            if (body.contains("thinking") && body["thinking"].is_object()) {
                std::string ttype = jget<std::string>(body["thinking"], "type", "");
                if (ttype == "disabled") {
                    eff = "low";
                    emit_thinking = false;
                } else {
                    int btok = jget<int>(body["thinking"], "budget_tokens", 0);
                    if (btok > 0 && btok <= 2048)       eff = "low";
                    else if (btok > 0 && btok <= 8192)  eff = "medium";
                    else if (btok > 0 && btok <= 24576) eff = "high";
                    else if (btok > 24576)              eff = "xhigh";
                }
            }
            if (eff.empty()) eff = effort;

            std::vector<std::string> stop_strs;
            if (body.contains("stop_sequences") && body["stop_sequences"].is_array()) {
                for (const auto& item : body["stop_sequences"]) {
                    if (item.is_string() && !item.get<std::string>().empty())
                        stop_strs.push_back(item.get<std::string>());
                }
            }

            std::vector<json> img_specs;
            std::string prompt_str = render_muse_chat_prompt(msgs, eff, tools, json::object(), &img_specs);
            auto raw_ids = tok.encode(prompt_str, true);
            std::vector<int32_t> prompt_ids;
            std::vector<muse::MuseProcessedImage> proc_images;
            if (img_specs.empty()) {
                prompt_ids = std::move(raw_ids);
            } else {
                if (!eng.has_vision()) {
                    res.status = 400;
                    res.set_content(json({{"type", "error"}, {"error", {
                        {"type", "invalid_request_error"},
                        {"message", "Vision inputs provided, but model has no vision weights loaded"}
                    }}}).dump(), "application/json");
                    return;
                }
                if (img_specs.size() > static_cast<size_t>(pico_sec::kMaxImagesPerRequest)) {
                    res.status = 400;
                    res.set_content(json({{"error", {{"message", "too many images in request (max 64)"}, {"type", "invalid_request_error"}}}}).dump(), "application/json");
                    return;
                }
                try {
                    prompt_ids.reserve(raw_ids.size() + img_specs.size() * 256);
                    size_t img_idx = 0;
                    for (int32_t id : raw_ids) {
                        if (id == muse::kTokPatch && img_idx < img_specs.size()) {
                            int32_t off = static_cast<int32_t>(prompt_ids.size()) + 1;
                            auto im = muse::preprocess_image_spec(img_specs[img_idx++], off);
                            prompt_ids.push_back(muse::kTokImageStart);
                            prompt_ids.insert(prompt_ids.end(), static_cast<size_t>(im.num_merged_tokens()), muse::kTokPatch);
                            prompt_ids.push_back(muse::kTokImageEnd);
                            proc_images.push_back(std::move(im));
                        } else {
                            prompt_ids.push_back(id);
                        }
                    }
                    if (img_idx != img_specs.size()) {
                        throw muse::VisionInputError("image placeholder count mismatch");
                    }
                } catch (const std::exception& e) {
                    res.status = 400;
                    res.set_content(json({{"type", "error"}, {"error", {
                        {"type", "invalid_request_error"},
                        {"message", e.what()}
                    }}}).dump(), "application/json");
                    return;
                }
            }
            if ((int)prompt_ids.size() >= eng.max_context()) {
                res.status = 400;
                res.set_content(json({{"type", "error"}, {"error", {
                    {"type", "invalid_request_error"},
                    {"message", "Prompt length exceeds max_context (" + std::to_string(eng.max_context()) + ")"}
                }}}).dump(), "application/json");
                return;
            }

            int req_max = jget<int>(body, "max_tokens", 32768);
            if (req_max <= 0) req_max = 32768;
            muse::GenParams gp;
            gp.max_tokens  = std::min(req_max, std::max(1, eng.max_context() - (int)prompt_ids.size()));
            gp.temperature = jget<float>(body, "temperature", 1.0f);
            gp.top_p       = jget<float>(body, "top_p", 0.95f);
            gp.top_k       = jget<int>(body, "top_k", 64);
            gp.use_dflash  = jget<bool>(body, "use_dflash", true);
            gp.images      = std::move(proc_images);
            if (body.contains("ablate_alpha") && body["ablate_alpha"].is_number()) {
                gp.ablate_alpha = body["ablate_alpha"].get<float>();
            } else if (body.contains("ablate") && body["ablate"].is_boolean()) {
                gp.ablate_alpha = body["ablate"].get<bool>() ? std::max(1.0f, eng.subspace_alpha()) : 0.0f;
            }
            gp.api  = "anthropic";
            gp.path = "/v1/messages";
            gp.seed = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count();

            const std::string mid = "msg_muse_" + std::to_string(++req_counter);
            const std::string req_model = jget<std::string>(body, "model", alias);
            auto next_toolu_id = [&tc_counter]() -> std::string {
                char buf[40];
                uint64_t seq = ++tc_counter;
                std::snprintf(buf, sizeof(buf), "toolu_muse_%08llx", (unsigned long long)seq);
                return std::string(buf);
            };

            const std::string m_mon_id = metrics.monitor_begin("/v1/messages", req_model, ojson::parse(body.dump()), stream);
            if (!stream) {
                auto trk = std::make_shared<muse_http::RequestTracker>(metrics, "/v1/messages", "anthropic", false);
                trk->on_engine_start();
                auto sreq = sched.submit(std::move(prompt_ids), std::move(gp));
                MuseChannelParser parser;
                parser.set_tools(tools);
                std::string all_r, all_c, dr, dc;
                std::vector<muse::ParsedToolCall> all_tcs, dtcs;
                bool hit_stop = false;
                drain_sched_req(sreq,
                    [&](int32_t id) -> bool {
                        trk->on_token();
                        parser.feed_token(id, tok, dr, dc, dtcs);
                        all_r += dr;
                        all_c += dc;
                        for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                        if (!stop_strs.empty() && !dc.empty()) {
                            for (const auto& s : stop_strs) {
                                size_t sp = all_c.find(s);
                                if (sp != std::string::npos) { all_c.resize(sp); hit_stop = true; return false; }
                            }
                        }
                        return !g_stop.load(std::memory_order_acquire);
                    },
                    []() { return !g_stop.load(std::memory_order_acquire); });
                const muse::GenStats& st = sreq->stats;
                if (!hit_stop && st.finish_reason != "cancelled" && st.finish_reason != "timeout") {
                    parser.flush(dr, dc, dtcs);
                    all_r += dr;
                    all_c += dc;
                    for (auto& tc : dtcs) all_tcs.push_back(std::move(tc));
                }
                json content_arr = json::array();
                if (emit_thinking && !all_r.empty()) {
                    content_arr.push_back({{"type", "thinking"}, {"thinking", all_r}, {"signature", "pico-muse-thinking"}});
                }
                if (!all_c.empty() || all_tcs.empty()) {
                    content_arr.push_back({{"type", "text"}, {"text", all_c}});
                }
                for (const auto& tc : all_tcs) {
                    json inp = json::object();
                    try { inp = json::parse(tc.arguments_json); } catch (...) {}
                    content_arr.push_back({{"type", "tool_use"}, {"id", next_toolu_id()}, {"name", tc.name}, {"input", std::move(inp)}});
                }
                std::string stop_reason = !all_tcs.empty() ? "tool_use"
                                        : (hit_stop ? "stop_sequence"
                                        : (st.finish_reason == "length" ? "max_tokens" : "end_turn"));
                json resp = {
                    {"id", mid},
                    {"type", "message"},
                    {"role", "assistant"},
                    {"model", req_model},
                    {"content", std::move(content_arr)},
                    {"stop_reason", stop_reason},
                    {"stop_sequence", nullptr},
                    {"usage", {
                        {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                        {"cache_creation_input_tokens", 0},
                        {"cache_read_input_tokens", st.cached_tokens},
                        {"output_tokens", st.completion_tokens}
                    }}
                };
                metrics.record_tool_anomalies(parser.tool_calls_unread, parser.tool_args_repaired);
                trk->record_complete(to_end_stats(st), st.prompt_tokens, stop_reason, mid);
                metrics.monitor_set_json_response(m_mon_id, 200, ojson::parse(resp.dump()));
                res.set_content(resp.dump(), "application/json");
            } else {
                auto trk = std::make_shared<muse_http::RequestTracker>(metrics, "/v1/messages", "anthropic", true);
                trk->on_engine_start();
                res.set_header("Cache-Control", "no-cache");
                res.set_header("X-Accel-Buffering", "no");
                res.set_chunked_content_provider("text/event-stream; charset=utf-8",
                    [&sched, &tok, &metrics, m_mon_id, trk, next_toolu_id,
                     prompt_ids = std::move(prompt_ids), tools = std::move(tools),
                     stop_strs = std::move(stop_strs), gp = std::move(gp), mid, req_model, emit_thinking](size_t, httplib::DataSink& sink) mutable {
                        auto write_ev = [&](const char* ev, const json& data) -> bool {
                            std::string s = std::string("event: ") + ev + "\ndata: " + data.dump() + "\n\n";
                            return sink.write(s.data(), s.size());
                        };
                        if (!write_ev("ping", json{{"type", "ping"}})) return false;
                        const int prompt_len = static_cast<int>(prompt_ids.size());
                        auto sreq = sched.submit(std::move(prompt_ids), std::move(gp));
                        MuseChannelParser parser;
                        parser.set_tools(tools);
                        bool started_msg = false;
                        int blk_idx = -1;
                        int open_kind = 0; // 0=none, 1=thinking, 2=text
                        bool had_tools = false;
                        bool client_dead = false;

                        auto ensure_msg_start = [&]() -> bool {
                            if (started_msg) return true;
                            started_msg = true;
                            int uncached = std::max(0, prompt_len);
                            return write_ev("message_start", json{
                                {"type", "message_start"},
                                {"message", {
                                    {"id", mid}, {"type", "message"}, {"role", "assistant"},
                                    {"model", req_model}, {"content", json::array()},
                                    {"stop_reason", nullptr}, {"stop_sequence", nullptr},
                                    {"usage", {{"input_tokens", uncached}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", 0}, {"output_tokens", 0}}}
                                }}
                            });
                        };
                        auto close_open = [&]() -> bool {
                            if (open_kind == 0) return true;
                            if (open_kind == 1) {
                                if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "signature_delta"}, {"signature", "pico-muse-thinking"}}}}))
                                    return false;
                            }
                            open_kind = 0;
                            return write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}});
                        };

                        int step_chk = 0;
                        drain_sched_req(sreq,
                            [&](int32_t id) -> bool {
                                trk->on_token();
                                if ((++step_chk & 15) == 0 && sink.is_writable && !sink.is_writable()) {
                                    client_dead = true;
                                    return false;
                                }
                                std::string dr, dc;
                                std::vector<muse::ParsedToolCall> dtcs;
                                parser.feed_token(id, tok, dr, dc, dtcs);
                                if (emit_thinking && !dr.empty()) {
                                    if (!ensure_msg_start()) { client_dead = true; return false; }
                                    if (open_kind != 1) {
                                        if (!close_open()) { client_dead = true; return false; }
                                        ++blk_idx; open_kind = 1;
                                        if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}})) { client_dead = true; return false; }
                                    }
                                    if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}})) { client_dead = true; return false; }
                                }
                                if (!dc.empty()) {
                                    if (!ensure_msg_start()) { client_dead = true; return false; }
                                    if (open_kind != 2) {
                                        if (!close_open()) { client_dead = true; return false; }
                                        ++blk_idx; open_kind = 2;
                                        if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}})) { client_dead = true; return false; }
                                    }
                                    if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "text_delta"}, {"text", dc}}}})) { client_dead = true; return false; }
                                }
                                for (const auto& tc : dtcs) {
                                    had_tools = true;
                                    if (!ensure_msg_start() || !close_open()) { client_dead = true; return false; }
                                    ++blk_idx;
                                    std::string tid = next_toolu_id();
                                    if (!write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "tool_use"}, {"id", tid}, {"name", tc.name}, {"input", json::object()}}}})) { client_dead = true; return false; }
                                    if (!write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}})) { client_dead = true; return false; }
                                    if (!write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}})) { client_dead = true; return false; }
                                }
                                return true;
                            },
                            [&]() -> bool {
                                if ((sink.is_writable && !sink.is_writable()) || !write_ev("ping", json{{"type", "ping"}})) {
                                    client_dead = true;
                                    return false;
                                }
                                return true;
                            });
                        const muse::GenStats& st = sreq->stats;
                        if (client_dead) {
                            trk->record_cancelled();
                            metrics.monitor_finish(m_mon_id, 499, ojson::object(), ojson::object(), "client disconnected");
                        } else {
                            std::string dr, dc;
                            std::vector<muse::ParsedToolCall> dtcs;
                            parser.flush(dr, dc, dtcs);
                            if (emit_thinking && !dr.empty()) {
                                (void)ensure_msg_start();
                                if (open_kind != 1) { (void)close_open(); ++blk_idx; open_kind = 1; (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "thinking"}, {"thinking", ""}}}}); }
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "thinking_delta"}, {"thinking", dr}}}});
                            }
                            if (!dc.empty()) {
                                (void)ensure_msg_start();
                                if (open_kind != 2) { (void)close_open(); ++blk_idx; open_kind = 2; (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}}); }
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "text_delta"}, {"text", dc}}}});
                            }
                            for (const auto& tc : dtcs) {
                                had_tools = true;
                                (void)ensure_msg_start(); (void)close_open(); ++blk_idx;
                                (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "tool_use"}, {"id", next_toolu_id()}, {"name", tc.name}, {"input", json::object()}}}});
                                (void)write_ev("content_block_delta", json{{"type", "content_block_delta"}, {"index", blk_idx}, {"delta", {{"type", "input_json_delta"}, {"partial_json", tc.arguments_json}}}});
                                (void)write_ev("content_block_stop", json{{"type", "content_block_stop"}, {"index", blk_idx}});
                            }
                            (void)ensure_msg_start();
                            if (blk_idx < 0 && !had_tools) {
                                ++blk_idx; open_kind = 2;
                                (void)write_ev("content_block_start", json{{"type", "content_block_start"}, {"index", blk_idx}, {"content_block", {{"type", "text"}, {"text", ""}}}});
                            }
                            (void)close_open();
                            std::string stop_reason = had_tools ? "tool_use" : (st.finish_reason == "length" ? "max_tokens" : "end_turn");
                            (void)write_ev("message_delta", json{
                                {"type", "message_delta"},
                                {"delta", {{"stop_reason", stop_reason}, {"stop_sequence", nullptr}}},
                                {"usage", {
                                    {"input_tokens", std::max(0, st.prompt_tokens - st.cached_tokens)},
                                    {"cache_read_input_tokens", st.cached_tokens},
                                    {"output_tokens", st.completion_tokens}
                                }}
                            });
                            (void)write_ev("message_stop", json{{"type", "message_stop"}});
                            metrics.record_tool_anomalies(parser.tool_calls_unread, parser.tool_args_repaired);
                            trk->record_complete(to_end_stats(st), st.prompt_tokens, stop_reason, mid);
                            metrics.monitor_finish(m_mon_id, 200,
                                ojson{{"input_tokens", st.prompt_tokens}, {"output_tokens", st.completion_tokens}},
                                ojson{{"prefill_ms", st.prefill_ms}, {"decode_ms", st.decode_ms}});
                            sink.done();
                        }
                        return false;
                    });
            }
        });

        fprintf(stderr, "[pico-muse] Serving HTTP on http://%s:%d (model=%s, slots=%d, paged_kv=%s, dflash2=%s, endpoints=/v1/chat/completions,/v1/completions,/v1/messages,/v1/nll,/v1/status)\n",
                host.c_str(), port, alias.c_str(), eng.max_slots(), eng.paged_kv_enabled() ? "ON" : "OFF", eng.has_dflash() ? "ON" : "OFF");
        svr.listen(host, port);
        metrics.stop_sampler();
        sched.shutdown();
        return 0;
    }

    printf("Loaded successfully! Use --test-forward, --test-ablation, --bench, or --serve-http.\n");
    return 0;
}
