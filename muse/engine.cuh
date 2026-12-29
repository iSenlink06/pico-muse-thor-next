#pragma once

#include "abliterate.hpp"
#include "common.cuh"
#include "muse_tree.hpp"
#include "paged_kv.cuh"
#include "vision.cuh"
#include "vision_prep.hpp"
#include "weights.cuh"

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <vector>

namespace muse {

struct VisPatchSlice {
    const __nv_bfloat16* d_emb = nullptr;
    int dst_tok_off = 0;
    int count       = 0;
};

struct GenParams {
    int   max_tokens   = 256;
    float temperature  = 1.0f;
    float top_p        = 0.95f;
    int   top_k        = 64;
    uint64_t seed      = 42;
    bool  use_dflash   = true;
    float ablate_alpha = -1.0f; // < 0: engine default; == 0: force OFF; > 0: custom projection strength
    std::string api;
    std::string path;
    std::vector<int32_t> stop_tokens = {kTokEos, kTokEot};
    std::vector<MuseProcessedImage> images;
};

struct GenStats {
    int    prompt_tokens    = 0;
    int    cached_tokens    = 0;
    int    completion_tokens = 0;
    double prefill_ms       = 0.0;
    double decode_ms        = 0.0;
    int    spec_steps       = 0;
    int    spec_accepted    = 0; // total committed tokens across spec_steps
    std::string finish_reason = "stop";
};

struct EngineSlotStatus {
    int id = 0;
    bool active = false;
    bool is_prefill = false;
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int prefill_done = 0;
    int generated = 0;
    int max_tokens = 0;
    int ctx_used = 0;
    double started_epoch = 0.0;
    double ttft_s = -1.0;
    double prompt_ms = -1.0;
    double tok_s = 0.0;
    double draft_len = 0.0;
    int64_t drafts_offered = 0;
    int64_t drafts_accepted = 0;
    int32_t verify_steps = 0;
    std::string api;
    std::string path;
};

struct EngineStatus {
    int max_slots = 1;
    int active_slots = 0;
    int max_context = 0;
    bool paged_kv = false;
    int paged_total_pages = 0;
    int paged_free_pages = 0;
    int paged_tips_used = 0;
    int paged_tips_max = 0;
    int paged_radix_nodes = 0;
    size_t weight_vram_bytes = 0;
    size_t kv_vram_bytes = 0;
    size_t pool_vram_bytes = 0;
    int64_t total_prompt_tokens = 0;
    int64_t total_completion_tokens = 0;
    std::vector<EngineSlotStatus> slots;
};

class MuseEngine {
public:
    MuseEngine() = default;
    ~MuseEngine();
    MuseEngine(const MuseEngine&) = delete;
    MuseEngine& operator=(const MuseEngine&) = delete;

    bool init(const std::string& model_dir,
              const std::string& draft_dir,
              int max_context,
              std::string& err,
              int max_slots = 4,
              bool enable_paged_kv = true,
              KvDtype kv_dtype = KvDtype::BF16,
              bool vision_on_demand = false);

    // Non-blocking Continuous Batching Scheduler API (for HTTP multi-slot concurrency)
    int  admit_request(uint64_t req_id,
                       const std::vector<int32_t>& prompt_ids,
                       const GenParams& params,
                       std::function<bool(int32_t)> on_token,
                       std::function<void(const GenStats&, bool ok)> on_done,
                       std::function<bool()> is_cancelled = nullptr);
    bool step_scheduler();
    int  abort_all_slots(const std::string& reason = "cancelled");
    bool has_active_slots() const;
    int  active_slot_count() const;
    int  max_slots() const { return max_slots_; }
    bool paged_kv_enabled() const { return use_paged_kv_ && paged_kv_.enabled(); }
    EngineStatus get_status() const;

    // Exact FP32 token negative log-likelihood evaluation (-log P(t_{i+1} | t_{<=i}))
    bool eval_nll(const std::vector<int32_t>& token_ids,
                  std::vector<float>& out_nlls,
                  std::string& err);

    // Built-in self-tests for Radix+SWA-Tip prefix reuse and Continuous Batching
    bool run_prefix_cache_selftest();
    bool run_batched_selftest();

    // Run generation on prompt_ids; calls on_token(id) for each generated token (return false to cancel).
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt_ids,
                                  const GenParams& params,
                                  GenStats& stats,
                                  std::function<bool(int32_t)> on_token = nullptr);

    // Diagnostics / DFlash-2 ablation tuning knobs
    void set_dflash_options(int tap_shift, bool embed_norm, bool unary_transform) {
        df_tap_shift_       = tap_shift;
        df_embed_norm_      = embed_norm;
        df_unary_transform_ = unary_transform;
        invalidate_graphs();
    }
    void set_w4a4_mlp(bool en) { w4a4_mlp_ = en; invalidate_graphs(); }
    void set_tree_options(bool use_ddtree, int max_n, bool use_suffix, bool dynamic_width) {
        use_ddtree_      = use_ddtree;
        tree_max_n_      = std::max(16, std::min(max_n, kMaxTreeNodes));
        tree_use_suffix_ = use_suffix;
        tree_dynamic_    = dynamic_width;
    }
    bool has_vision() const { return vision_enc_.is_ready() && (weights_.vis.loaded || vision_enc_.is_ondemand()); }
    void reset_prefix_cache() {
        if (!slots_.empty()) {
            slots_[0].cached_ids.clear();
            slots_[0].cached_images.clear();
            slots_[0].df_cached_valid = false;
            slots_[0].suffix_idx.reset();
            slots_[0].draft_echo.reset();
        }
        paged_kv_.clear_radix();
        global_spec_mem_.clear();
    }
    void warmup();
    void profile_breakdown();

    // LoRA-free Zero-Weight-Edit Orthogonal Subspace / OpenUncensored Pre-PostNorm Projector
    bool  load_subspace_file(const std::string& path, float alpha_override, std::string& err);
    void  set_subspace_basis(const HostSubspaceBasis& basis, float alpha_override = -1.0f);
    void  set_openuncensored_edit(const HostOpenUncensoredEdit& edit, float alpha_override = -1.0f);
    void  set_subspace_alpha(float alpha) { ablate_alpha_ = alpha; reset_prefix_cache(); }
    bool  has_subspace()   const {
        return (ablate_is_ou_ && d_ablate_ou_v_.ptr != nullptr) ||
               (!ablate_is_ou_ && ablate_rank_ > 0 && d_ablate_u_.ptr != nullptr);
    }
    float subspace_alpha() const { return has_subspace() ? ablate_alpha_ : 0.0f; }
    int   subspace_rank()  const { return ablate_is_ou_ ? 1 : ablate_rank_; }
    const std::string& subspace_recipe() const { return ablate_recipe_; }
    void  collect_last_token_residuals(const std::vector<int32_t>& prompt_ids,
                                       std::vector<float>& out_layers_f32);

    int  max_context() const { return max_ctx_; }
    bool has_dflash()  const { return weights_.df.loaded; }
    bool has_ddtree()  const { return weights_.df.loaded && use_ddtree_; }
    bool has_suffix()  const { return weights_.df.loaded && use_ddtree_ && tree_use_suffix_; }
    int  tree_max_n()  const { return tree_max_n_; }
    bool tree_dynamic() const { return tree_dynamic_; }
    size_t weight_vram_bytes() const { return weights_.total_vram_bytes(); }
    size_t kv_vram_bytes() const { return kv_bytes_; }
    size_t vision_vram_bytes() const { return vision_enc_.workspace_bytes(); }
    KvDtype kv_dtype() const { return kv_dtype_; }

private:
    struct StepArgs {
        int32_t pos;
        int32_t anchor;
        int32_t greedy;
        float   temp;
        float   abl_alpha;
        float   pad_f[3];
    };

    struct TreeArgs {
        int32_t  pos;
        float    abl_alpha;
        int32_t  depth[kMaxTreeNodes];
        uint64_t anc_mask[kMaxTreeNodes];
    };

    void invalidate_graphs();
    void forward_target_body(int T, int pos_start, const int* d_pos,
                             bool capture_aux, int logits_tail, bool run_argmax,
                             const int32_t* d_tree_depths = nullptr,
                             const uint64_t* d_tree_masks = nullptr,
                             int aux_row_off = 0,
                             bool need_logits = true,
                             cudaEvent_t ev_after_tap = nullptr,
                             float eff_abl_alpha = 0.0f,
                             const float* d_abl_alpha = nullptr,
                             const VisPatchSlice* vis_slices = nullptr,
                             int n_vis_slices = 0,
                             int slot_idx = 0);
    void forward_target(const int32_t* host_ids, int T, int pos_start,
                        bool capture_aux, int logits_tail, int aux_row_off = 0,
                        bool greedy_only = false,
                        cudaEvent_t ev_after_tap = nullptr,
                        float eff_abl_alpha = -1.0f,
                        const VisPatchSlice* vis_slices = nullptr,
                        int n_vis_slices = 0,
                        int slot_idx = 0);
    void forward_target_tree(const MuseTreePlan& plan, int active_n, int pos_start,
                             bool greedy_only = false,
                             float eff_abl_alpha = -1.0f);
    void df_propose_body(int32_t anchor_token, int pos_anchor,
                         bool greedy, float temperature,
                         const StepArgs* d_args,
                         bool pairwise_tree = false,
                         int slot_idx = 0);
    void df_ingest_ctx(int n_tok, int pos_start, cudaStream_t st = nullptr, int slot_idx = 0);
    void df_propose_slot(int slot_idx, int32_t anchor_token, int pos_anchor,
                         bool greedy, float temperature,
                         const float uniforms[kDfDrafts],
                         int32_t out_drafts[kDfDrafts],
                         int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                         float out_q_rows[kDfDrafts * kDfSelTopK]);
    void df_propose_batched_body(int n_slots);
    void df_propose_batched(const std::vector<int>& slot_indices,
                            const std::vector<int32_t>& anchors,
                            const std::vector<int>& positions,
                            const std::vector<bool>& greedys,
                            const std::vector<float>& temps,
                            const std::vector<float>& uniforms,
                            std::vector<int32_t>& out_drafts,
                            std::vector<int32_t>& out_cand_ids,
                            std::vector<float>& out_q_rows);
    void forward_target_batched(const std::vector<int32_t>& tok_ids,
                                const std::vector<int32_t>& tok_slot,
                                const std::vector<int32_t>& tok_store_pos,
                                const std::vector<int32_t>& tok_rope_pos,
                                const std::vector<int32_t>& tok_seq_base,
                                const std::vector<uint64_t>& tok_tree_mask,
                                const std::vector<int32_t>& tok_aux_row,
                                const std::vector<int32_t>& logit_src_idx,
                                const std::vector<VisPatchSlice>& vis_slices,
                                bool greedy_only, float eff_abl_alpha);
    void df_propose(int32_t anchor_token, int pos_anchor,
                    bool greedy, float temperature,
                    const float uniforms[kDfDrafts],
                    int32_t out_drafts[kDfDrafts],
                    int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                    float out_q_rows[kDfDrafts * kDfSelTopK]);
    void df_propose_pairwise(int32_t anchor_token, int pos_anchor,
                             bool greedy, float temperature);

    // Host-side exact sampling / rejection verify over FP32 logits[kVocab]
    int32_t sample_one(const float* logits, float temp, float top_p, int top_k, uint64_t& rng_state);
    int32_t gpu_sample_one(int logit_row, float temp, float top_p, int top_k, uint64_t& rng_state);
    TreeVerifyResult gpu_verify_tree_stochastic(const MuseTreePlan& plan, int eval_n,
                                                float temp, float top_p, int top_k, uint64_t& rng_state);
    void    compute_probs(const float* logits, float temp, float top_p, int top_k,
                          std::vector<float>& probs);

    MuseWeights weights_;
    int max_ctx_ = 65536;
    size_t kv_bytes_ = 0;
    cudaStream_t stream_    = nullptr;
    cudaStream_t df_stream_ = nullptr;
    cudaEvent_t  ev_aux_ready_ = nullptr;
    cudaEvent_t  ev_df_ready_  = nullptr;

    // Slot & Unified Paged Full-KV Pool State
    struct SlotState {
        // GPU state (allocated once in init)
        GpuBuf swa_k, swa_v;     // [kSwaLayers, kSwaRingCap, kKVHeads, kHeadDim] BF16
        GpuBuf df_k, df_v;       // [kDfLayers, kDfRingCap, kDfKVHeads, kDfHeadDim] BF16
        GpuBuf aux_concat;       // [kDfWindow, kDfNumTaps * kHidden] BF16
        GpuBuf d_page_table;     // [max_pages_per_slot] I32
        cudaGraphExec_t graph_df = nullptr;
        std::vector<int32_t> pages;

        // Prefix-continuity metadata (slot 0 single-stream fast path + Radix snapshot tracking)
        std::vector<int32_t> cached_ids;
        std::vector<std::tuple<int32_t, int32_t, uint64_t>> cached_images;
        bool  df_cached_valid = false;
        float cached_ablate_alpha = 0.0f;

        // Active request runtime state (for Continuous Batching Scheduler)
        bool active = false;
        uint64_t req_id = 0;
        GenParams params;
        GenStats stats;
        std::function<bool(int32_t)> on_token;
        std::function<void(const GenStats&, bool)> on_done;
        std::function<bool()> is_cancelled;
        std::vector<int32_t> prompt_ids;
        std::vector<int32_t> emitted_tokens;
        std::vector<std::tuple<int32_t, int32_t, uint64_t>> cur_img_spans;
        std::vector<__nv_bfloat16*> vis_ptrs;
        int   prefill_done = 0;
        int   cur_pos = 0;
        int32_t cur_tok = 0;
        bool  has_cur_tok = false;
        bool  use_df = false;
        bool  greedy = true;
        float eff_abl = 0.0f;
        uint64_t rng = 0;
        double started_epoch = 0.0;
        std::chrono::steady_clock::time_point t_pf0{};
        std::chrono::steady_clock::time_point t_dec0{};
        std::chrono::steady_clock::time_point t_last_progress{};
        SuffixLookupIndex suffix_idx;
        LookupAcceptanceModel lookup_model;
        DraftEchoBigram draft_echo;
    };

    int max_slots_ = 4;
    bool use_paged_kv_ = true;
    KvDtype kv_dtype_ = KvDtype::BF16;
    static constexpr int kMaxBatchSplitTok = 512;
    std::vector<SlotState> slots_;
    MusePagedKvPool paged_kv_;
    GlobalSpecMem   global_spec_mem_;
    GpuBuf full_k_, full_v_; // Fallback contiguous KV when !use_paged_kv_ (1-slot mode)

    // Batched scheduling GPU buffers
    GpuBuf d_slot_swa_k_, d_slot_swa_v_, d_slot_pt_, d_slot_aux_;
    GpuBuf d_tok_slot_, d_tok_store_pos_, d_tok_rope_pos_, d_tok_seq_base_, d_tok_tree_mask_, d_tok_aux_row_;
    GpuBuf d_logit_src_idx_, d_nll_tgt_, d_nll_out_;
    int64_t total_prompt_tokens_ = 0;
    int64_t total_completion_tokens_ = 0;

    // Workspace (kMaxChunk=4096 cuts 15.8 GiB weight streaming 8x vs 512 during prefill!)
    static constexpr int kMaxChunk = 4096;
    int prefill_chunk_ = kMaxChunk;
    GpuBuf d_ids_;           // [kMaxChunk] I32
    GpuBuf x_res_, x_norm_;  // [kMaxChunk, kHidden] BF16
    GpuBuf q_buf_, qkvg_buf_, attn_out_; // q_buf/attn_out: [kMaxChunk, kQDim], qkvg_buf: [kMaxChunk, kQkvgDim]
    GpuBuf k_buf_, v_buf_;   // [kMaxChunk, kDfKVDim] BF16
    GpuBuf mlp_mid_;         // [kMaxChunk, kInter] BF16
    GpuBuf mlp_gu_tmp_;      // [2 * kMaxChunk, kInter] BF16
    GpuBuf gemm_scratch_;    // 64 MiB
    GpuBuf split_o_, split_ml_;
    GpuBuf d_logits_;        // [kDfBlock, kVocab] FP32
    GpuBuf df_ctx_proj_;     // [kDfWindow, kHidden] BF16
    GpuBuf df_kv_tmp_;       // [kDfWindow, 2 * kDfKVDim] BF16 (isolated for async df_stream_!)
    GpuBuf d_ablate_u_;      // [2 * kHidden] FP32 unit orthonormal basis (< 54 KiB, L1/L2 resident!)
    GpuBuf d_ablate_ou_v_;   // [kLayers * 2 * kHidden] FP32 OpenUncensored o_proj/down_proj pre-postnorm V (2.64 MiB!)
    GpuBuf df_conv_coeff_;   // [kDfBlock, 2 * 2 * kDfConvNGroups] BF16
    GpuBuf df_conv_tmp_;     // [kDfBlock, kHidden] BF16
    GpuBuf df_sel_h_;        // [kDfDrafts, kDfSelRank] BF16
    GpuBuf d_cand_ids_, d_unary_vals_, d_topk_tmp_v_, d_topk_tmp_i_;
    GpuBuf d_draft_out_, d_q_rows_, d_uniforms_, d_argmax_ids_;
    GpuBuf d_p0_, d_ptrans_, d_tree_args_, d_accept_idx_;
    GpuBuf d_step_args_;     // 16B device StepArgs for zero-recapture CUDA Graphs!
    StepArgs* h_step_args_      = nullptr; // pinned host staging
    TreeArgs* h_tree_args_      = nullptr;
    int32_t*  h_ids_pin_        = nullptr; // pinned host [kMaxTreeNodes]
    int32_t*  h_cand_ids_pin_   = nullptr; // pinned host [15 * 16]
    float*    h_p0_pin_         = nullptr; // pinned host [16]
    float*    h_ptrans_pin_     = nullptr; // pinned host [14 * 16 * 16]
    int32_t*  h_accept_idx_pin_ = nullptr; // pinned host [kMaxTreeNodes]
    int32_t*  h_argmax_pin_     = nullptr; // pinned host [kMaxTreeNodes]

    // GPU-side Top-K/Top-P/ZE Stochastic Verify staging
    GpuBuf    d_v_ch_ids_, d_v_n_ch_, d_v_uniforms_, d_v_ch_probs_, d_v_bonus_toks_;
    int32_t*  h_v_ch_ids_pin_     = nullptr;
    int32_t*  h_v_n_ch_pin_       = nullptr;
    float*    h_v_uniforms_pin_   = nullptr;
    float*    h_v_ch_probs_pin_   = nullptr;
    int32_t*  h_v_bonus_toks_pin_ = nullptr;

    // Batched DFlash-2 multi-slot propose staging
    GpuBuf d_df_pos_, d_df_anchor_, d_df_greedy_, d_df_temp_, d_df_k_rings_, d_df_v_rings_, d_df_gather_idx_;
    int32_t*              h_df_pos_pin_        = nullptr;
    int32_t*              h_df_anchor_pin_     = nullptr;
    int32_t*              h_df_greedy_pin_     = nullptr;
    float*                h_df_temp_pin_       = nullptr;
    float*                h_df_uniforms_pin_   = nullptr;
    const __nv_bfloat16** h_df_k_rings_pin_    = nullptr;
    const __nv_bfloat16** h_df_v_rings_pin_    = nullptr;
    int32_t*              h_df_gather_idx_pin_ = nullptr;
    int32_t*              h_df_drafts_pin_     = nullptr;
    int32_t*              h_df_cand_ids_pin_   = nullptr;
    float*                h_df_q_rows_pin_     = nullptr;

    // Persistent CUDA Graphs (Target M=1, Linear M=16, Tree B=16/32/48/64, DFlash-2 linear & pairwise)
    cudaGraphExec_t graph_m1_            = nullptr;
    cudaGraphExec_t graph_m1_greedy_     = nullptr;
    cudaGraphExec_t graph_m16_           = nullptr;
    cudaGraphExec_t graph_m16_greedy_    = nullptr;
    cudaGraphExec_t graph_tree16_        = nullptr;
    cudaGraphExec_t graph_tree16_greedy_ = nullptr;
    cudaGraphExec_t graph_tree32_        = nullptr;
    cudaGraphExec_t graph_tree32_greedy_ = nullptr;
    cudaGraphExec_t graph_tree48_        = nullptr;
    cudaGraphExec_t graph_tree48_greedy_ = nullptr;
    cudaGraphExec_t graph_tree64_        = nullptr;
    cudaGraphExec_t graph_tree64_greedy_ = nullptr;
    cudaGraphExec_t graph_df_            = nullptr;
    cudaGraphExec_t graph_df_tree_       = nullptr;
    cudaGraphExec_t graph_df_batched_[kMaxMuseSlots + 1]{};
    bool use_graphs_ = true;

    // Host scratch & Suffix Automaton
    std::vector<float> h_logits_;
    std::vector<float> h_probs_;
    MuseVisionEncoder vision_enc_;
    bool vision_on_demand_ = false;


    // LoRA-free Orthogonal Subspace / OpenUncensored Pre-PostNorm Projector state
    bool  ablate_is_ou_     = false;
    std::string ablate_recipe_ = "none";
    std::vector<float> h_ablate_ou_s_; // [kLayers * 2]
    int   ablate_rank_      = 0;
    int   ablate_layer_beg_ = 10;
    int   ablate_layer_end_ = 47;
    float ablate_alpha_     = 0.0f;

    // Runtime options
    bool  w4a4_mlp_           = true;
    int   df_tap_shift_       = 0;     // 0 = after layer {1,13,25,37,49} (SGLang default)
    bool  df_embed_norm_      = false; // false = raw target embed_tokens (SGLang default)
    bool  df_unary_transform_ = false; // false = raw lm_head logits (assistant config has no mult/softcap)
    bool  use_ddtree_         = true;  // Pairwise-DDTree + Suffix Automaton (100% zero-loss!)
    int   tree_max_n_         = 64;    // max verify tree nodes (16, 32, 48, or 64 via MUSE_TREE_MAX_N)
    bool  tree_use_suffix_    = true;  // online Splash-SAM frequency-counted fusion
    bool  tree_dynamic_       = true;  // dynamic B in {16, 32, 48, 64} expected-gain selector
    bool  tree_cost_custom_   = false;
    float tree_cost16_ms_     = 78.0f;
    float tree_cost32_ms_     = 86.0f;
    float tree_cost48_ms_     = 91.3f;
    float tree_cost64_ms_     = 98.0f;
};

} // namespace muse
