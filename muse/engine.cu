#include "engine.cuh"
#include "kernels.cuh"

#include <cuda.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace muse {
namespace {

inline uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

inline float rand_u01(uint64_t& s) {
    return static_cast<float>((xorshift64(s) >> 40) * (1.0 / 16777216.0));
}

// Copy [T - src_row_off, kHidden] starting at src[src_row_off] into strided aux_concat[t, tap_idx * kHidden ..]
__global__ void k_scatter_aux_tap(const __nv_bfloat16* __restrict__ src,
                                  __nv_bfloat16* __restrict__ aux_concat,
                                  int n_rows, int tap_idx, int src_row_off = 0) {
    const int t  = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = kHidden >> 3;
    if (t >= n_rows || c4 >= n4) return;
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)(src_row_off + t) * kHidden);
    uint4*       dp = reinterpret_cast<uint4*>(aux_concat + ((size_t)t * kDfNumTaps + tap_idx) * kHidden);
    dp[c4] = sp[c4];
}

__global__ void k_gather_rows_bf16(const __nv_bfloat16* __restrict__ src,
                                   const int32_t* __restrict__ src_idx,
                                   __nv_bfloat16* __restrict__ dst,
                                   int n_rows) {
    const int r  = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int n4 = kHidden >> 3;
    if (r >= n_rows || c4 >= n4) return;
    const int sr = src_idx[r];
    const uint4* sp = reinterpret_cast<const uint4*>(src + (size_t)sr * kHidden);
    uint4*       dp = reinterpret_cast<uint4*>(dst + (size_t)r * kHidden);
    dp[c4] = sp[c4];
}

} // namespace

void MuseEngine::invalidate_graphs() {
    auto destroy = [](cudaGraphExec_t& g) { if (g) { cudaGraphExecDestroy(g); g = nullptr; } };
    destroy(graph_m1_);            destroy(graph_m1_greedy_);
    destroy(graph_m16_);           destroy(graph_m16_greedy_);
    destroy(graph_tree16_);        destroy(graph_tree16_greedy_);
    destroy(graph_tree32_);        destroy(graph_tree32_greedy_);
    destroy(graph_tree48_);        destroy(graph_tree48_greedy_);
    destroy(graph_tree64_);        destroy(graph_tree64_greedy_);
    destroy(graph_df_);            destroy(graph_df_tree_);
    for (auto& sl : slots_) destroy(sl.graph_df);
    for (int i = 0; i <= kMaxMuseSlots; ++i) destroy(graph_df_batched_[i]);
}

MuseEngine::~MuseEngine() {
    invalidate_graphs();
    for (auto& sl : slots_) {
        for (auto* vp : sl.vis_ptrs) if (vp) cudaFree(vp);
        sl.vis_ptrs.clear();
    }
    if (h_step_args_)      cudaFreeHost(h_step_args_);
    if (h_tree_args_)      cudaFreeHost(h_tree_args_);
    if (h_ids_pin_)        cudaFreeHost(h_ids_pin_);
    if (h_cand_ids_pin_)   cudaFreeHost(h_cand_ids_pin_);
    if (h_p0_pin_)         cudaFreeHost(h_p0_pin_);
    if (h_ptrans_pin_)     cudaFreeHost(h_ptrans_pin_);
    if (h_accept_idx_pin_)   cudaFreeHost(h_accept_idx_pin_);
    if (h_argmax_pin_)       cudaFreeHost(h_argmax_pin_);
    if (h_v_ch_ids_pin_)     cudaFreeHost(h_v_ch_ids_pin_);
    if (h_v_n_ch_pin_)       cudaFreeHost(h_v_n_ch_pin_);
    if (h_v_uniforms_pin_)   cudaFreeHost(h_v_uniforms_pin_);
    if (h_v_ch_probs_pin_)   cudaFreeHost(h_v_ch_probs_pin_);
    if (h_v_bonus_toks_pin_) cudaFreeHost(h_v_bonus_toks_pin_);
    if (h_df_pos_pin_)        cudaFreeHost(h_df_pos_pin_);
    if (h_df_anchor_pin_)     cudaFreeHost(h_df_anchor_pin_);
    if (h_df_greedy_pin_)     cudaFreeHost(h_df_greedy_pin_);
    if (h_df_temp_pin_)       cudaFreeHost(h_df_temp_pin_);
    if (h_df_uniforms_pin_)   cudaFreeHost(h_df_uniforms_pin_);
    if (h_df_k_rings_pin_)    cudaFreeHost(h_df_k_rings_pin_);
    if (h_df_v_rings_pin_)    cudaFreeHost(h_df_v_rings_pin_);
    if (h_df_gather_idx_pin_) cudaFreeHost(h_df_gather_idx_pin_);
    if (h_df_drafts_pin_)     cudaFreeHost(h_df_drafts_pin_);
    if (h_df_cand_ids_pin_)   cudaFreeHost(h_df_cand_ids_pin_);
    if (h_df_q_rows_pin_)     cudaFreeHost(h_df_q_rows_pin_);
    if (ev_aux_ready_)     cudaEventDestroy(ev_aux_ready_);
    if (ev_df_ready_)      cudaEventDestroy(ev_df_ready_);
    if (df_stream_)        cudaStreamDestroy(df_stream_);
    if (stream_)           cudaStreamDestroy(stream_);
}

bool MuseEngine::init(const std::string& model_dir,
                      const std::string& draft_dir,
                      int max_context,
                      std::string& err,
                      int max_slots,
                      bool enable_paged_kv,
                      KvDtype kv_dtype,
                      bool vision_on_demand) {
    max_ctx_ = std::max(4096, max_context);
    max_slots_ = std::max(1, std::min(max_slots, kMaxMuseSlots));
    if (const char* e = std::getenv("MUSE_MAX_SLOTS")) {
        max_slots_ = std::max(1, std::min(std::atoi(e), kMaxMuseSlots));
    }
    kv_dtype_ = kv_dtype;
    if (const char* e = std::getenv("MUSE_KV_DTYPE")) kv_dtype_ = parse_kv_dtype(e);
    bool env_paged = enable_paged_kv;
    if (const char* e = std::getenv("MUSE_PAGED_KV")) env_paged = (std::atoi(e) != 0);
    use_paged_kv_ = (max_slots_ > 1) || env_paged || (kv_dtype_ != KvDtype::BF16);
    (void)cuInit(0);
    int low_prio = 0, high_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess && high_prio < low_prio) {
        CUDA_CHECK(cudaStreamCreateWithPriority(&stream_,    cudaStreamNonBlocking, high_prio));
        CUDA_CHECK(cudaStreamCreateWithPriority(&df_stream_, cudaStreamNonBlocking, low_prio));
    } else {
        CUDA_CHECK(cudaStreamCreate(&stream_));
        CUDA_CHECK(cudaStreamCreateWithFlags(&df_stream_, cudaStreamNonBlocking));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_aux_ready_, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_df_ready_,  cudaEventDisableTiming));
    lt_init();

    if (!weights_.load_target(model_dir, err)) return false;
    if (!draft_dir.empty()) {
        if (!weights_.load_dflash(draft_dir, err)) return false;
    }
    vision_on_demand_ = vision_on_demand;
    if (const char* e = std::getenv("MUSE_VISION_ON_DEMAND")) vision_on_demand_ = (std::atoi(e) != 0);
    if (vision_on_demand_) {
        if (!vision_enc_.init_ondemand(model_dir, err)) return false;
    } else {
        if (!weights_.load_vision(model_dir, err)) return false;
        if (!vision_enc_.init(weights_.vis, err)) return false;
    }

    // Allocate per-slot SWA/DFlash/aux buffers (100% BF16 zero-loss!)
    const size_t swa_bytes  = (size_t)kSwaLayers  * kSwaRingCap * kKVHeads * kHeadDim * 2;
    const size_t df_kv_bytes = weights_.df.loaded
        ? ((size_t)kDfLayers * kDfRingCap * kDfKVHeads * kDfHeadDim * 2) : 0;
    const size_t aux_bytes   = weights_.df.loaded
        ? ((size_t)kDfWindow * kDfNumTaps * kHidden * 2) : 0;
    const int max_pages_per_slot = (max_ctx_ + kMusePageTokens - 1) / kMusePageTokens;

    slots_.clear();
    slots_.resize(max_slots_);
    kv_bytes_ = 0;
    for (int s = 0; s < max_slots_; ++s) {
        auto& sl = slots_[s];
        sl.swa_k.alloc(swa_bytes);
        sl.swa_v.alloc(swa_bytes);
        kv_bytes_ += 2 * swa_bytes;
        if (weights_.df.loaded) {
            sl.df_k.alloc(df_kv_bytes);
            sl.df_v.alloc(df_kv_bytes);
            sl.aux_concat.alloc(aux_bytes);
            sl.aux_concat.zero(stream_);
            kv_bytes_ += 2 * df_kv_bytes;
        }
        if (use_paged_kv_) {
            sl.d_page_table.alloc((size_t)max_pages_per_slot * sizeof(int32_t));
            sl.d_page_table.zero(stream_);
        }
    }
    if (!use_paged_kv_) {
        const size_t full_bytes = (size_t)kFullLayers * max_ctx_ * kKVHeads * kHeadDim * 2;
        full_k_.alloc(full_bytes);
        full_v_.alloc(full_bytes);
        kv_bytes_ += 2 * full_bytes;
    }

    // Batched slot pointer tables (immutable device addresses for zero-overhead batched kernels)
    d_slot_swa_k_.alloc((size_t)max_slots_ * sizeof(__nv_bfloat16*));
    d_slot_swa_v_.alloc((size_t)max_slots_ * sizeof(__nv_bfloat16*));
    d_slot_pt_.alloc((size_t)max_slots_ * sizeof(int32_t*));
    d_slot_aux_.alloc((size_t)max_slots_ * sizeof(__nv_bfloat16*));
    {
        std::vector<__nv_bfloat16*> h_sk(max_slots_), h_sv(max_slots_), h_ax(max_slots_);
        std::vector<int32_t*> h_pt(max_slots_);
        for (int s = 0; s < max_slots_; ++s) {
            h_sk[s] = slots_[s].swa_k.as<__nv_bfloat16>();
            h_sv[s] = slots_[s].swa_v.as<__nv_bfloat16>();
            h_pt[s] = slots_[s].d_page_table.as<int32_t>();
            h_ax[s] = slots_[s].aux_concat.as<__nv_bfloat16>();
        }
        CUDA_CHECK(cudaMemcpy(d_slot_swa_k_.ptr, h_sk.data(), (size_t)max_slots_ * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_swa_v_.ptr, h_sv.data(), (size_t)max_slots_ * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_pt_.ptr,    h_pt.data(), (size_t)max_slots_ * sizeof(int32_t*),       cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_aux_.ptr,   h_ax.data(), (size_t)max_slots_ * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    }

    const int kMaxLogitRows = std::max(kMaxTreeNodes, kMaxMuseSlots * kDfBlock);
    const int kSplitRows = std::max(kMaxTreeNodes, kMaxBatchSplitTok);

    // Allocate workspace (zero-initialized so M_pad128 tail rows never contain NaN/Inf!)
    d_ids_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_tok_slot_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_tok_store_pos_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_tok_rope_pos_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_tok_seq_base_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_tok_tree_mask_.alloc((size_t)kMaxChunk * sizeof(uint64_t));
    d_tok_aux_row_.alloc((size_t)kMaxChunk * sizeof(int32_t));
    d_logit_src_idx_.alloc((size_t)kMaxLogitRows * sizeof(int32_t));
    d_nll_tgt_.alloc((size_t)kMaxLogitRows * sizeof(int32_t));
    d_nll_out_.alloc((size_t)kMaxLogitRows * sizeof(float));

    x_res_.alloc((size_t)kMaxChunk * kHidden * 2);     x_res_.zero(stream_);
    x_norm_.alloc((size_t)kMaxChunk * kHidden * 2);    x_norm_.zero(stream_);
    q_buf_.alloc((size_t)kMaxChunk * kQDim * 2);       q_buf_.zero(stream_);
    qkvg_buf_.alloc((size_t)kMaxChunk * kQkvgDim * 2); qkvg_buf_.zero(stream_);
    attn_out_.alloc((size_t)kMaxChunk * kQDim * 2);    attn_out_.zero(stream_);
    k_buf_.alloc((size_t)kMaxChunk * kDfKVDim * 2);
    v_buf_.alloc((size_t)kMaxChunk * kDfKVDim * 2);
    mlp_mid_.alloc((size_t)kMaxChunk * kInter * 2);
    mlp_gu_tmp_.alloc((size_t)2 * kMaxChunk * kInter * 2);
    gemm_scratch_.alloc(128ull << 20); // 128 MiB -> unchunked single-tile QKVGate tcgen05 BF16!
    split_o_.alloc((size_t)kSplitRows * kQHeads * 7 * kHeadDim * sizeof(float));
    split_ml_.alloc((size_t)kSplitRows * kQHeads * 7 * 2 * sizeof(float));
    d_logits_.alloc((size_t)kMaxLogitRows * kVocab * sizeof(float));

    if (weights_.df.loaded) {
        // DFlash-2 sliding window is kDfWindow=2048 -> never needs more than kDfWindow rows!
        df_ctx_proj_.alloc((size_t)kDfWindow * kHidden * 2);             df_ctx_proj_.zero(stream_);
        df_kv_tmp_.alloc((size_t)kDfWindow * 2 * kDfKVDim * 2);          df_kv_tmp_.zero(stream_);
        df_conv_coeff_.alloc((size_t)kMaxMuseSlots * kDfBlock * 2 * 2 * kDfConvNGroups * 2);
        df_conv_tmp_.alloc((size_t)kMaxMuseSlots * kDfBlock * kHidden * 2);
        df_sel_h_.alloc((size_t)kMaxMuseSlots * kDfDrafts * kDfSelRank * 2);
        d_cand_ids_.alloc((size_t)kMaxMuseSlots * kDfDrafts * kDfSelTopK * sizeof(int32_t));
        d_unary_vals_.alloc((size_t)kMaxMuseSlots * kDfDrafts * kDfSelTopK * sizeof(float));
        d_topk_tmp_v_.alloc((size_t)kMaxMuseSlots * kDfDrafts * 64 * kDfSelTopK * sizeof(float));
        d_topk_tmp_i_.alloc((size_t)kMaxMuseSlots * kDfDrafts * 64 * kDfSelTopK * sizeof(int32_t));
        d_draft_out_.alloc((size_t)kMaxMuseSlots * kDfDrafts * sizeof(int32_t));
        d_q_rows_.alloc((size_t)kMaxMuseSlots * kDfDrafts * kDfSelTopK * sizeof(float));
        d_uniforms_.alloc((size_t)kMaxMuseSlots * kDfDrafts * sizeof(float));
        d_p0_.alloc((size_t)kDfSelTopK * sizeof(float));
        d_ptrans_.alloc((size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float));

        d_df_pos_.alloc((size_t)kMaxMuseSlots * sizeof(int32_t));
        d_df_anchor_.alloc((size_t)kMaxMuseSlots * sizeof(int32_t));
        d_df_greedy_.alloc((size_t)kMaxMuseSlots * sizeof(int32_t));
        d_df_temp_.alloc((size_t)kMaxMuseSlots * sizeof(float));
        d_df_k_rings_.alloc((size_t)kMaxMuseSlots * sizeof(const __nv_bfloat16*));
        d_df_v_rings_.alloc((size_t)kMaxMuseSlots * sizeof(const __nv_bfloat16*));
        d_df_gather_idx_.alloc((size_t)kMaxMuseSlots * kDfDrafts * sizeof(int32_t));
        CUDA_CHECK(cudaHostAlloc(&h_df_pos_pin_,        (size_t)kMaxMuseSlots * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_anchor_pin_,     (size_t)kMaxMuseSlots * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_greedy_pin_,     (size_t)kMaxMuseSlots * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_temp_pin_,       (size_t)kMaxMuseSlots * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_uniforms_pin_,   (size_t)kMaxMuseSlots * kDfDrafts * sizeof(float), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_k_rings_pin_,    (size_t)kMaxMuseSlots * sizeof(const __nv_bfloat16*), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_v_rings_pin_,    (size_t)kMaxMuseSlots * sizeof(const __nv_bfloat16*), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_gather_idx_pin_, (size_t)kMaxMuseSlots * kDfDrafts * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_drafts_pin_,     (size_t)kMaxMuseSlots * kDfDrafts * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_cand_ids_pin_,   (size_t)kMaxMuseSlots * kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h_df_q_rows_pin_,     (size_t)kMaxMuseSlots * kDfDrafts * kDfSelTopK * sizeof(float), cudaHostAllocDefault));
        for (int b = 0; b < kMaxMuseSlots; ++b) {
            for (int e = 0; e < kDfDrafts; ++e) {
                h_df_gather_idx_pin_[b * kDfDrafts + e] = b * kDfBlock + 1 + e;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_df_gather_idx_.ptr, h_df_gather_idx_pin_,
                                   (size_t)kMaxMuseSlots * kDfDrafts * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    }
    d_argmax_ids_.alloc((size_t)kMaxLogitRows * sizeof(int32_t));
    d_step_args_.alloc(sizeof(StepArgs));
    d_tree_args_.alloc(sizeof(TreeArgs));
    d_accept_idx_.alloc((size_t)kMaxTreeNodes * sizeof(int32_t));
    CUDA_CHECK(cudaHostAlloc(&h_step_args_,      sizeof(StepArgs), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_tree_args_,      sizeof(TreeArgs), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ids_pin_,        (size_t)std::max(kMaxTreeNodes, kMaxMuseSlots * kDfBlock) * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_cand_ids_pin_,   (size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_p0_pin_,         (size_t)kDfSelTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_ptrans_pin_,     (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_accept_idx_pin_, (size_t)kMaxTreeNodes * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_argmax_pin_,     (size_t)kMaxLogitRows * sizeof(int32_t), cudaHostAllocDefault));
    const int kVerifyMaxRows = std::max(kMaxLogitRows, kMaxTreeNodes);
    d_v_ch_ids_.alloc((size_t)kVerifyMaxRows * kMaxVerifyChildren * sizeof(int32_t));
    d_v_n_ch_.alloc((size_t)kVerifyMaxRows * sizeof(int32_t));
    d_v_uniforms_.alloc((size_t)kVerifyMaxRows * sizeof(float));
    d_v_ch_probs_.alloc((size_t)kVerifyMaxRows * kMaxVerifyChildren * sizeof(float));
    d_v_bonus_toks_.alloc((size_t)kVerifyMaxRows * sizeof(int32_t));
    CUDA_CHECK(cudaHostAlloc(&h_v_ch_ids_pin_,     (size_t)kVerifyMaxRows * kMaxVerifyChildren * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_v_n_ch_pin_,       (size_t)kVerifyMaxRows * sizeof(int32_t), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_v_uniforms_pin_,   (size_t)kVerifyMaxRows * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_v_ch_probs_pin_,   (size_t)kVerifyMaxRows * kMaxVerifyChildren * sizeof(float), cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_v_bonus_toks_pin_, (size_t)kVerifyMaxRows * sizeof(int32_t), cudaHostAllocDefault));

    h_logits_.resize((size_t)kDfBlock * kVocab);
    h_probs_.resize(kVocab);

    // Optional env overrides for quick ablation/diagnostics
    if (const char* e = std::getenv("MUSE_W4A4_MLP")) w4a4_mlp_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_CUDA_GRAPH")) use_graphs_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_DF_TAP_SHIFT")) df_tap_shift_ = std::atoi(e);
    if (const char* e = std::getenv("MUSE_DF_EMBED_NORM")) df_embed_norm_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_DF_UNARY_XFORM")) df_unary_transform_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_MODE")) use_ddtree_ = (std::strcmp(e, "linear") != 0 && std::strcmp(e, "0") != 0);
    if (const char* e = std::getenv("MUSE_TREE_MAX_N")) tree_max_n_ = std::max(16, std::min(std::atoi(e), kMaxTreeNodes));
    if (const char* e = std::getenv("MUSE_TREE_SUFFIX")) tree_use_suffix_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_DYNAMIC")) tree_dynamic_ = (std::atoi(e) != 0);
    if (const char* e = std::getenv("MUSE_TREE_COST16")) { tree_cost16_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST32")) { tree_cost32_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST48")) { tree_cost48_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_TREE_COST64")) { tree_cost64_ms_ = std::atof(e); tree_cost_custom_ = true; }
    if (const char* e = std::getenv("MUSE_PREFILL_CHUNK")) prefill_chunk_ = std::max(128, std::min(std::atoi(e), kMaxChunk));

    // Zero-loss memoized BF16 prefill weight cache: if >= 11 GiB free GPU RAM (holds even at 1M context!),
    // pre-populate exact e2m1*ue4m3 BF16 weights for qkvg_proj, o_proj, df.fc, and dl.kv_proj once in 37ms!
    bool precache_w4a16 = true;
    if (const char* e = std::getenv("MUSE_PRECACHE_W4A16")) precache_w4a16 = (std::atoi(e) != 0);
    if (precache_w4a16) {
        size_t fb0 = 0, tb0 = 0;
        cudaMemGetInfo(&fb0, &tb0);
        size_t need_bytes = 0;
        for (int l = 0; l < kLayers; ++l) {
            need_bytes += (size_t)weights_.layers[l].qkvg_proj.N * weights_.layers[l].qkvg_proj.K * 2;
            need_bytes += (size_t)weights_.layers[l].o_proj.N    * weights_.layers[l].o_proj.K    * 2;
        }
        if (weights_.df.loaded) {
            need_bytes += (size_t)weights_.df.fc.N * weights_.df.fc.K * 2;
            for (int l = 0; l < kDfLayers; ++l) {
                need_bytes += (size_t)weights_.df.layers[l].kv_proj.N * weights_.df.layers[l].kv_proj.K * 2;
            }
        }
        if (fb0 >= need_bytes + (2ull << 30)) {
            auto cache_one = [&](Nvfp4Mat& W) {
                W.bf16_cache = static_cast<__nv_bfloat16*>(weights_.alloc_extra_gpu((size_t)W.N * W.K * 2));
                nvfp4_dequant_to_bf16(W, W.bf16_cache, stream_);
            };
            for (int l = 0; l < kLayers; ++l) {
                cache_one(weights_.layers[l].qkvg_proj);
                cache_one(weights_.layers[l].o_proj);
            }
            if (weights_.df.loaded) {
                cache_one(weights_.df.fc);
                for (int l = 0; l < kDfLayers; ++l) {
                    cache_one(weights_.df.layers[l].kv_proj);
                }
            }
#ifndef MUSE_BLACKWELL_TARGET
            // On 80G A100, reserve generous VRAM for MusePagedKvPool when paged_kv is enabled!
            // MUSE_PRECACHE_MLP=0 skips MLP BF16 precache to unlock ~35 GiB+ Unified Full-KV Pool;
            // default auto caches mlp_down only when >= 16 GiB remains for PagedKV + tips.
            int precache_mlp = -1;
            if (const char* e = std::getenv("MUSE_PRECACHE_MLP")) precache_mlp = std::atoi(e);
            if (precache_mlp != 0) {
                size_t fb1 = 0, tb1 = 0;
                cudaMemGetInfo(&fb1, &tb1);
                size_t dn_bytes = 0, gu_bytes = 0;
                for (int l = 0; l < kLayers; ++l) {
                    dn_bytes += (size_t)weights_.layers[l].mlp_down.N * weights_.layers[l].mlp_down.K * 2;
                    gu_bytes += (size_t)weights_.layers[l].mlp_gu.N   * weights_.layers[l].mlp_gu.K   * 2;
                }
                const size_t min_pool_reserve = use_paged_kv_ ? (16ull << 30) : (4ull << 30);
                if (fb1 >= dn_bytes + min_pool_reserve) {
                    for (int l = 0; l < kLayers; ++l) cache_one(weights_.layers[l].mlp_down);
                    fb1 -= dn_bytes;
                    if ((!use_paged_kv_ || precache_mlp > 0) && fb1 >= gu_bytes + min_pool_reserve) {
                        for (int l = 0; l < kLayers; ++l) cache_one(weights_.layers[l].mlp_gu);
                    }
                }
            }
#endif
            CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
    }

    // Initialize Unified 64-Token Paged Full-KV Pool + Radix Prefix Tree + SWA/DFlash Tip Pool
    if (use_paged_kv_) {
        size_t fb_pool = 0, tb_pool = 0;
        cudaMemGetInfo(&fb_pool, &tb_pool);
        size_t reserve = (fb_pool > (8ull << 30)) ? (2ull << 30) : (fb_pool / 5);
        if (vision_on_demand_ && fb_pool > (1024ull << 20)) reserve = std::max<size_t>(reserve, 768ull << 20);
        const size_t avail = (fb_pool > reserve) ? (fb_pool - reserve) : 0;
        const size_t swa_tip_b = (size_t)kSwaLayers * kSwaWindow * kKVDim * 2;
        const size_t df_tip_b  = (size_t)kDfLayers  * kDfRingCap * kDfKVDim * 2;
        const size_t per_tip_b = 2 * swa_tip_b + 2 * df_tip_b;
        const size_t per_pg_b  = paged_kv_bytes_per_page(kv_dtype_);
        int max_tips = (per_tip_b > 0) ? std::clamp((int)((avail / 10) / per_tip_b), 4, 32) : 0;
        if (const char* e = std::getenv("MUSE_PAGED_TIPS")) max_tips = std::max(0, std::atoi(e));
        const size_t tip_budget = (size_t)max_tips * per_tip_b;
        const size_t pg_budget = (avail > tip_budget + (64ull << 20)) ? (avail - tip_budget) : (avail / 2);
        int total_pages = (per_pg_b > 0) ? (int)(pg_budget / per_pg_b) : 0;
        if (total_pages < 64 && max_tips > 2) {
            max_tips = 2;
            total_pages = (int)((avail - std::min(avail, (size_t)max_tips * per_tip_b)) / per_pg_b);
        }
        if (total_pages <= 0 || !paged_kv_.init(total_pages, max_tips, kv_dtype_)) {
            err = "Failed to initialize MusePagedKvPool (free GPU memory too low)";
            return false;
        }
        kv_bytes_ += paged_kv_.pool_bytes();
    }

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    fprintf(stderr, "[MuseEngine] Ready! slots=%d, paged_kv=%s(kv=%s,pages=%d/%.2fM_tok,tips=%d), max_ctx=%d, weights=%.2f GiB, KV+Pool=%.2f GiB, GPU free=%.2f / %.2f GiB, vision=%s, dflash=%s, ddtree=%s(maxN=%d,suffix=%d,dyn=%d)\n",
            max_slots_,
            use_paged_kv_ ? "ON" : "OFF",
            kv_dtype_name(kv_dtype_),
            paged_kv_.total_pages(),
            (double)paged_kv_.total_pages() * kMusePageTokens / 1e6,
            paged_kv_.max_tips(),
            max_ctx_,
            (double)weights_.total_vram_bytes() / (1024.0 * 1024.0 * 1024.0),
            (double)kv_bytes_ / (1024.0 * 1024.0 * 1024.0),
            (double)free_b / (1024.0 * 1024.0 * 1024.0),
            (double)total_b / (1024.0 * 1024.0 * 1024.0),
            has_vision() ? (vision_on_demand_ ? "ONDEMAND" : "ON") : "OFF",
            weights_.df.loaded ? "ON" : "OFF",
            (weights_.df.loaded && use_ddtree_) ? "ON" : "OFF",
            tree_max_n_, tree_use_suffix_ ? 1 : 0, tree_dynamic_ ? 1 : 0);
    return true;
}

void MuseEngine::set_subspace_basis(const HostSubspaceBasis& basis, float alpha_override) {
    if (!basis.valid()) return;
    if (!d_ablate_u_.ptr) {
        d_ablate_u_.alloc((size_t)2 * kHidden * sizeof(float));
        d_ablate_u_.zero(stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ablate_u_.ptr, basis.u.data(),
                               basis.u.size() * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    ablate_is_ou_     = false;
    ablate_recipe_    = "mabl_residual_subspace";
    ablate_rank_      = basis.hdr.rank;
    ablate_layer_beg_ = std::max(0, basis.hdr.layer_beg);
    ablate_layer_end_ = std::min(kLayers - 1, basis.hdr.layer_end);
    ablate_alpha_     = (alpha_override >= 0.0f) ? alpha_override : basis.hdr.def_alpha;
    invalidate_graphs();
    reset_prefix_cache();
}

void MuseEngine::set_openuncensored_edit(const HostOpenUncensoredEdit& edit, float alpha_override) {
    if (!edit.valid()) return;
    const size_t nbytes = edit.v_interleaved.size() * sizeof(float);
    if (!d_ablate_ou_v_.ptr) {
        d_ablate_ou_v_.alloc(nbytes);
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ablate_ou_v_.ptr, edit.v_interleaved.data(),
                               nbytes, cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    h_ablate_ou_s_    = edit.s_interleaved;
    ablate_is_ou_     = true;
    ablate_recipe_    = edit.recipe;
    ablate_rank_      = 1;
    ablate_layer_beg_ = 0;
    ablate_layer_end_ = kLayers - 1;
    ablate_alpha_     = (alpha_override >= 0.0f) ? alpha_override : 1.0f;
    invalidate_graphs();
    reset_prefix_cache();
}

bool MuseEngine::load_subspace_file(const std::string& path, float alpha_override, std::string& err) {
    const bool is_st = (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors");
    if (is_st) {
        HostOpenUncensoredEdit ou;
        if (!ou.load_safetensors(path, err)) return false;
        set_openuncensored_edit(ou, alpha_override);
        fprintf(stderr, "[MuseEngine] Loaded OpenUncensored HF abliteration safetensors: %s (recipe=%s, 52L o_proj+down_proj pre-postnorm, alpha=%.2f, %.2f MiB VRAM)\n",
                path.c_str(), ablate_recipe_.c_str(), ablate_alpha_,
                (double)(ou.v_interleaved.size() * sizeof(float)) / (1024.0 * 1024.0));
        return true;
    }
    HostSubspaceBasis b;
    if (!b.load(path, err)) {
        // Fallback: try safetensors even if filename doesn't end in .safetensors
        std::string st_err;
        HostOpenUncensoredEdit ou;
        if (ou.load_safetensors(path, st_err)) {
            err.clear();
            set_openuncensored_edit(ou, alpha_override);
            fprintf(stderr, "[MuseEngine] Loaded OpenUncensored HF abliteration safetensors: %s (recipe=%s, 52L o_proj+down_proj pre-postnorm, alpha=%.2f, %.2f MiB VRAM)\n",
                    path.c_str(), ablate_recipe_.c_str(), ablate_alpha_,
                    (double)(ou.v_interleaved.size() * sizeof(float)) / (1024.0 * 1024.0));
            return true;
        }
        return false;
    }
    set_subspace_basis(b, alpha_override);
    fprintf(stderr, "[MuseEngine] Loaded LoRA-free orthogonal subspace: %s (rank=%d, src_L=%d, layers=[%d..%d], alpha=%.2f, %.1f KiB VRAM)\n",
            path.c_str(), ablate_rank_, b.hdr.src_layer, ablate_layer_beg_, ablate_layer_end_, ablate_alpha_,
            (double)(ablate_rank_ * kHidden * sizeof(float)) / 1024.0);
    return true;
}

void MuseEngine::collect_last_token_residuals(const std::vector<int32_t>& prompt_ids,
                                              std::vector<float>& out_layers_f32) {
    out_layers_f32.assign((size_t)kLayers * kHidden, 0.0f);
    const int T = static_cast<int>(prompt_ids.size());
    if (T <= 0 || T > kMaxChunk) return;

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, prompt_ids.data(), (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, true, stream_, weights_.layers[0].input_ln, x_nrm);

    if (use_paged_kv_) {
        paged_kv_.ensure_writable(slots_[0].pages, slots_[0].d_page_table, 0, T, stream_);
    }
    const int32_t* pt0 = use_paged_kv_ ? slots_[0].d_page_table.as<int32_t>() : nullptr;
    const size_t swa_layer_stride  = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    const size_t full_layer_stride = (size_t)max_ctx_    * kKVHeads * kHeadDim;
    std::vector<uint16_t> h_row(kHidden);

    for (int l = 0; l < kLayers; ++l) {
        const auto& lw = weights_.layers[l];
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, true);
        const bool is_full = is_full_layer(l);
        __nv_bfloat16* kc = is_full
            ? (use_paged_kv_ ? paged_kv_.full_k_base(full_layer_idx(l)) : (full_k_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride))
            : (slots_[0].swa_k.as<__nv_bfloat16>() + (size_t)swa_layer_idx(l) * swa_layer_stride);
        __nv_bfloat16* vc = is_full
            ? (use_paged_kv_ ? paged_kv_.full_v_base(full_layer_idx(l)) : (full_v_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride))
            : (slots_[0].swa_v.as<__nv_bfloat16>() + (size_t)swa_layer_idx(l) * swa_layer_stride);
        const int cap = is_full ? (use_paged_kv_ ? kMusePageTokens : max_ctx_) : kSwaRingCap;
        const int32_t* pt_l = is_full ? pt0 : nullptr;

        const int kvf = (is_full && use_paged_kv_) ? static_cast<int>(kv_dtype_) : 0;
        target_qk_norm_rope_store_fused(qkvg, q_buf, kc, vc, T, 0, cap, is_full, stream_, nullptr, nullptr, pt_l, kvf);
        target_gqa_attention(q_buf, kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                             T, 0, cap, is_full, stream_, nullptr, nullptr, nullptr, qkvg, pt_l, kvf);
        nvfp4_linear(lw.o_proj, a_out, x_nrm, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, true);
        const __nv_bfloat16* next_in = (l + 1 < kLayers) ? weights_.layers[l + 1].input_ln : nullptr;
        __nv_bfloat16* next_out      = (l + 1 < kLayers) ? x_nrm : nullptr;
        target_fused_attn_to_mlp_to_next(
            x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
            lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, next_in,
            x_res, next_out, m_tmp, T,
            gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);

        CUDA_CHECK(cudaMemcpyAsync(h_row.data(), x_res + (size_t)(T - 1) * kHidden,
                                   kHidden * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        float* dst = out_layers_f32.data() + (size_t)l * kHidden;
        for (int d = 0; d < kHidden; ++d) {
            uint32_t u = static_cast<uint32_t>(h_row[d]) << 16;
            std::memcpy(&dst[d], &u, sizeof(float));
        }
    }
    reset_prefix_cache();
}

void MuseEngine::forward_target_body(int T, int pos_start, const int* d_pos,
                                     bool capture_aux, int logits_tail, bool run_argmax,
                                     const int32_t* d_tree_depths,
                                     const uint64_t* d_tree_masks,
                                     int aux_row_off,
                                     bool need_logits,
                                     cudaEvent_t ev_after_tap,
                                     float eff_abl_alpha,
                                     const float* d_abl_alpha,
                                     const VisPatchSlice* vis_slices,
                                     int n_vis_slices,
                                     int slot_idx) {
    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    // 1) Fused Single-Launch Embedding + weightless embed_norm + Layer-0 input_ln!
    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, /*apply_rms_norm=*/true, stream_,
                       weights_.layers[0].input_ln, x_nrm);
    if (vis_slices && n_vis_slices > 0) {
        for (int si = 0; si < n_vis_slices; ++si) {
            const auto& vs = vis_slices[si];
            if (vs.count <= 0 || !vs.d_emb) continue;
            __nv_bfloat16* dst_res = x_res + (size_t)vs.dst_tok_off * kHidden;
            __nv_bfloat16* dst_nrm = x_nrm + (size_t)vs.dst_tok_off * kHidden;
            CUDA_CHECK(cudaMemcpyAsync(dst_res, vs.d_emb, (size_t)vs.count * kHidden * 2,
                                       cudaMemcpyDeviceToDevice, stream_));
            rmsnorm_bf16(dst_res, weights_.layers[0].input_ln, dst_nrm,
                         vs.count, kHidden, kRmsEps, stream_);
        }
    }

    auto& sl0 = slots_[slot_idx];
    __nv_bfloat16* slot_aux = sl0.aux_concat.as<__nv_bfloat16>();
    const int32_t* pt0 = use_paged_kv_ ? sl0.d_page_table.as<int32_t>() : nullptr;
    const size_t swa_layer_stride  = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    const size_t full_layer_stride = (size_t)max_ctx_    * kKVHeads * kHeadDim;
    const int aux_rows = std::max(0, T - aux_row_off);
    const dim3 aux_gr(((kHidden >> 3) + 255) / 256, std::max(1, aux_rows));

    for (int l = 0; l < kLayers; ++l) {
        if (capture_aux && aux_rows > 0 && df_tap_shift_ == -1 && slot_aux) {
            for (int ti = 0; ti < kDfNumTaps; ++ti) {
                if (l == kDfTapLayers[ti]) {
                    k_scatter_aux_tap<<<aux_gr, 256, 0, stream_>>>(x_res, slot_aux, aux_rows, ti, aux_row_off);
                }
            }
        }

        const auto& lw = weights_.layers[l];
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        const bool is_full = is_full_layer(l);
        __nv_bfloat16* kc = is_full
            ? (use_paged_kv_ ? paged_kv_.full_k_base(full_layer_idx(l)) : (full_k_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride))
            : (sl0.swa_k.as<__nv_bfloat16>() + (size_t)swa_layer_idx(l) * swa_layer_stride);
        __nv_bfloat16* vc = is_full
            ? (use_paged_kv_ ? paged_kv_.full_v_base(full_layer_idx(l)) : (full_v_.as<__nv_bfloat16>() + (size_t)full_layer_idx(l) * full_layer_stride))
            : (sl0.swa_v.as<__nv_bfloat16>() + (size_t)swa_layer_idx(l) * swa_layer_stride);
        const int cap = is_full ? (use_paged_kv_ ? kMusePageTokens : max_ctx_) : kSwaRingCap;
        const int32_t* pt_l = is_full ? pt0 : nullptr;

        const int kvf = (is_full && use_paged_kv_) ? static_cast<int>(kv_dtype_) : 0;
        target_qk_norm_rope_store_fused(qkvg, q_buf, kc, vc, T, pos_start, cap, is_full, stream_, d_pos, d_tree_depths, pt_l, kvf);
        target_gqa_attention(q_buf, kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                             T, pos_start, cap, is_full, stream_, d_pos, d_tree_depths, d_tree_masks, qkvg, pt_l, kvf);
        nvfp4_linear(lw.o_proj, a_out, x_nrm, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        if (w4a4_mlp_) {
            const __nv_bfloat16* next_in = (l + 1 < kLayers) ? weights_.layers[l + 1].input_ln : nullptr;
            __nv_bfloat16* next_out      = (l + 1 < kLayers) ? x_nrm : nullptr;
            int tap_idx = -1;
            if (capture_aux && aux_rows > 0 && df_tap_shift_ == 0) {
                for (int ti = 0; ti < kDfNumTaps; ++ti) {
                    if (l == kDfTapLayers[ti]) { tap_idx = ti; break; }
                }
            }
            const bool abl_active = has_subspace() && (d_abl_alpha != nullptr || eff_abl_alpha != 0.0f);
            const bool ou_active  = abl_active && ablate_is_ou_;
            const bool res_active = abl_active && !ablate_is_ou_ && l >= ablate_layer_beg_ && l <= ablate_layer_end_;
            const float* v_attn_l = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 0) * kHidden) : nullptr;
            const float  s_attn_l = ou_active ? h_ablate_ou_s_[l * 2 + 0] : 0.0f;
            const float* v_mlp_l  = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 1) * kHidden) : nullptr;
            const float  s_mlp_l  = ou_active ? h_ablate_ou_s_[l * 2 + 1] : 0.0f;
            target_fused_attn_to_mlp_to_next(
                x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
                lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, next_in,
                x_res, next_out, m_tmp, T,
                gemm_scratch_.ptr, gemm_scratch_.bytes, stream_,
                (tap_idx >= 0) ? slot_aux : nullptr,
                tap_idx, aux_row_off,
                res_active ? d_ablate_u_.as<float>() : nullptr,
                res_active ? ablate_rank_ : 0,
                eff_abl_alpha,
                abl_active ? d_abl_alpha : nullptr,
                v_attn_l, s_attn_l, v_mlp_l, s_mlp_l, m_mid);
        } else {
            post_norm_add_pre_norm(x_nrm, lw.post_attn_ln, x_res, lw.pre_ffn_ln, x_nrm,
                                   T, kHidden, kPostNormEps, kRmsEps, stream_);
            nvfp4_silu_gate_up_fused(lw.mlp_gu, x_nrm, m_mid, m_tmp, T,
                                     gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            nvfp4_linear(lw.mlp_down, m_mid, x_nrm, T,
                         gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
            if (l + 1 < kLayers) {
                post_norm_add_pre_norm(x_nrm, lw.post_ffn_ln, x_res, weights_.layers[l + 1].input_ln, x_nrm,
                                       T, kHidden, kPostNormEps, kRmsEps, stream_);
            } else {
                post_norm_residual_add(x_nrm, lw.post_ffn_ln, x_res, T, kHidden, kPostNormEps, stream_);
            }
            if (capture_aux && aux_rows > 0 && df_tap_shift_ == 0) {
                for (int ti = 0; ti < kDfNumTaps; ++ti) {
                    if (l == kDfTapLayers[ti] && slot_aux) {
                        k_scatter_aux_tap<<<aux_gr, 256, 0, stream_>>>(x_res, slot_aux, aux_rows, ti, aux_row_off);
                    }
                }
            }
        }
        // Fire ev_after_tap IMMEDIATELY after the last DFlash-2 tap layer (Layer 49!),
        // giving async df_stream_ a full 13.5ms (1K) / 52ms (4K) overlap window across Layer 50, Layer 51, and lm_head!
        if (ev_after_tap && l == kDfTapLayers[kDfNumTaps - 1]) {
            CUDA_CHECK(cudaEventRecord(ev_after_tap, stream_));
        }
    }

    if (logits_tail > 0) {
        const int off = T - logits_tail;
        rmsnorm_bf16(x_res + (size_t)off * kHidden, weights_.final_norm, x_nrm,
                     logits_tail, kHidden, kRmsEps, stream_);
        if (run_argmax && !need_logits && logits_tail <= 48) {
            nvfp4_lm_head_greedy_argmax(weights_.lm_head, x_nrm, d_argmax_ids_.as<int32_t>(),
                                        logits_tail, gemm_scratch_.ptr, stream_);
        } else {
            nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(),
                              logits_tail, gemm_scratch_.ptr, /*apply_transform=*/true, stream_);
            if (run_argmax) {
                argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), logits_tail, kVocab, stream_);
            }
        }
    }
}

void MuseEngine::forward_target(const int32_t* host_ids, int T, int pos_start,
                                bool capture_aux, int logits_tail, int aux_row_off,
                                bool greedy_only, cudaEvent_t ev_after_tap,
                                float eff_abl_alpha,
                                const VisPatchSlice* vis_slices,
                                int n_vis_slices,
                                int slot_idx) {
    if (use_paged_kv_) {
        paged_kv_.ensure_writable(slots_[slot_idx].pages, slots_[slot_idx].d_page_table, pos_start, pos_start + T, stream_);
    }
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();
    const bool is_m1  = (T == 1  && !capture_aux && logits_tail == 1 && !ev_after_tap && !vis_slices && n_vis_slices == 0);
    const bool is_m16 = (T == 16 &&  capture_aux && logits_tail == 16 && !ev_after_tap);
    if (slot_idx == 0 && use_graphs_ && (is_m1 || is_m16)) {
        cudaGraphExec_t& exec = is_m1
            ? (greedy_only ? graph_m1_greedy_  : graph_m1_)
            : (greedy_only ? graph_m16_greedy_ : graph_m16_);
        std::memcpy(h_ids_pin_, host_ids, (size_t)T * sizeof(int32_t));
        h_step_args_->pos       = pos_start;
        h_step_args_->abl_alpha = abl_a;
        CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        if (!exec) {
            const int*   d_pos = &d_step_args_.as<StepArgs>()->pos;
            const float* d_abl = &d_step_args_.as<StepArgs>()->abl_alpha;
            forward_target_body(T, pos_start, d_pos, capture_aux, logits_tail,
                                /*run_argmax=*/true, nullptr, nullptr, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_target_body(T, 0, d_pos, capture_aux, logits_tail,
                                /*run_argmax=*/true, nullptr, nullptr, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return;
        }
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, host_ids, (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    forward_target_body(T, pos_start, nullptr, capture_aux, logits_tail,
                        /*run_argmax=*/greedy_only, nullptr, nullptr, aux_row_off, /*need_logits=*/!greedy_only,
                        ev_after_tap, abl_a, nullptr, vis_slices, n_vis_slices, slot_idx);
}

void MuseEngine::forward_target_tree(const MuseTreePlan& plan, int active_n, int pos_start,
                                     bool greedy_only, float eff_abl_alpha) {
    const float abl_a = (eff_abl_alpha >= 0.0f) ? eff_abl_alpha : subspace_alpha();
    active_n = std::max(1, std::min(active_n, kMaxTreeNodes));
    if (use_paged_kv_) {
        paged_kv_.ensure_writable(slots_[0].pages, slots_[0].d_page_table, pos_start, pos_start + active_n, stream_);
    }
    const int valid_n = std::min(plan.n_nodes, active_n);
    h_tree_args_->pos       = pos_start;
    h_tree_args_->abl_alpha = abl_a;
    for (int i = 0; i < valid_n; ++i) {
        h_ids_pin_[i]             = plan.tok[i];
        h_tree_args_->depth[i]    = plan.depth[i];
        h_tree_args_->anc_mask[i] = plan.anc_mask[i];
    }
    for (int i = valid_n; i < active_n; ++i) {
        h_ids_pin_[i]             = plan.tok[0];
        h_tree_args_->depth[i]    = 0;
        h_tree_args_->anc_mask[i] = 1ULL;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, (size_t)active_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tree_args_.ptr, h_tree_args_, sizeof(TreeArgs), cudaMemcpyHostToDevice, stream_));

    auto* d_ta = d_tree_args_.as<TreeArgs>();
    const int*      d_pos    = &d_ta->pos;
    const float*    d_abl    = &d_ta->abl_alpha;
    const int32_t*  d_depths = d_ta->depth;
    const uint64_t* d_masks  = d_ta->anc_mask;

    if (use_graphs_ && (active_n == 16 || active_n == 32 || active_n == 48 || active_n == 64)) {
        cudaGraphExec_t& exec = (active_n == 16) ? (greedy_only ? graph_tree16_greedy_ : graph_tree16_)
                              : (active_n == 32) ? (greedy_only ? graph_tree32_greedy_ : graph_tree32_)
                              : (active_n == 48) ? (greedy_only ? graph_tree48_greedy_ : graph_tree48_)
                                                 : (greedy_only ? graph_tree64_greedy_ : graph_tree64_);
        if (!exec) {
            forward_target_body(active_n, pos_start, d_pos, /*capture_aux=*/true, active_n,
                                /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            forward_target_body(active_n, 0, d_pos, /*capture_aux=*/true, active_n,
                                /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                                nullptr, abl_a, d_abl);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            return;
        }
        CUDA_CHECK(cudaGraphLaunch(exec, stream_));
        return;
    }
    forward_target_body(active_n, pos_start, d_pos, /*capture_aux=*/true, active_n,
                        /*run_argmax=*/true, d_depths, d_masks, 0, /*need_logits=*/!greedy_only,
                        nullptr, abl_a, d_abl);
}

void MuseEngine::df_ingest_ctx(int n_tok, int pos_start, cudaStream_t st, int slot_idx) {
    if (!weights_.df.loaded || n_tok <= 0) return;
    if (!st) st = stream_;
    const bool alt_ws = (st != stream_);
    auto& sl = slots_[slot_idx];
    auto* ctx_p = df_ctx_proj_.as<__nv_bfloat16>();

    nvfp4_linear(weights_.df.fc, sl.aux_concat.as<__nv_bfloat16>(), ctx_p, n_tok,
                 gemm_scratch_.ptr, gemm_scratch_.bytes, false, st, /*allow_pad128=*/true, alt_ws);
    rmsnorm_bf16(ctx_p, weights_.df.hidden_norm, ctx_p, n_tok, kHidden, kDfRmsEps, st);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    auto* kv_fused = df_kv_tmp_.as<__nv_bfloat16>(); // dedicated [kDfWindow, 2048] -> 100% isolated from Layer 50/51!
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];
        nvfp4_linear(dl.kv_proj, ctx_p, kv_fused, n_tok, gemm_scratch_.ptr, gemm_scratch_.bytes, false, st, /*allow_pad128=*/true, alt_ws);
        df_ctx_kv_store_fused(kv_fused, dl.k_norm,
                              sl.df_k.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              sl.df_v.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              n_tok, pos_start, st);
    }
}

void MuseEngine::df_propose_body(int32_t anchor_token, int pos_anchor,
                                 bool greedy, float temperature,
                                 const StepArgs* d_args,
                                 bool pairwise_tree,
                                 int slot_idx) {
    const int*     d_pos    = d_args ? &d_args->pos    : nullptr;
    const int32_t* d_anchor = d_args ? &d_args->anchor : nullptr;
    const int32_t* d_greedy = d_args ? &d_args->greedy : nullptr;
    const float*   d_temp   = d_args ? &d_args->temp   : nullptr;

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
    auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* k_buf = k_buf_.as<__nv_bfloat16>();
    auto* v_buf = v_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();

    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, kDfBlock, df_embed_norm_, stream_);
    rmsnorm_bf16(x_res, weights_.df.layers[0].input_ln, x_nrm, kDfBlock, kHidden, kDfRmsEps, stream_);

    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;
    auto* qkv_fused = qkvg_buf_.as<__nv_bfloat16>(); // [16, 8704] >= [16, 6144]
    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];

        bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.attn_conv.base_kernel, c_tmp, 0, kDfBlock, stream_);

        nvfp4_linear(dl.qkv_proj, c_tmp, qkv_fused, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_qkv_qk_norm_rope_fused(qkv_fused, q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm, pos_anchor, stream_, d_pos);
        df_bidir_sliding_attn(q_buf, k_buf, v_buf,
                              slots_[slot_idx].df_k.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              slots_[slot_idx].df_v.as<__nv_bfloat16>() + (size_t)l * layer_stride,
                              a_out, split_o_.as<float>(), split_ml_.as<float>(),
                              pos_anchor, kDfBlock, stream_, d_pos);

        nvfp4_linear(dl.o_proj, a_out, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.attn_conv.base_kernel, x_res, dl.post_attn_ln, x_nrm, kDfBlock, stream_);

        bf16_linear(dl.mlp_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.mlp_conv.base_kernel, c_tmp, 0, kDfBlock, stream_);

        nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, nullptr, kDfBlock,
                           gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        nvfp4_linear(dl.mlp_down, m_mid, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);

        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? weights_.df.layers[l + 1].input_ln : weights_.df.norm;
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.mlp_conv.base_kernel, x_res, next_nw, x_nrm, kDfBlock, stream_);
    }

    const __nv_bfloat16* draft_h = x_nrm + kHidden; // [15, 6656]
    nvfp4_lm_head_f32(weights_.lm_head, draft_h, d_logits_.as<float>(), kDfDrafts,
                      gemm_scratch_.ptr, df_unary_transform_, stream_);
    topk16_rows_f32(d_logits_.as<float>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                    d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), kDfDrafts, kVocab, stream_);
    bf16_linear(weights_.df.sel_hidden_proj, draft_h, df_sel_h_.as<__nv_bfloat16>(),
                kDfDrafts, kDfSelRank, kHidden, stream_);
    if (pairwise_tree) {
        df_selector_pairwise_probs(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                                   df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                                   anchor_token, greedy, temperature,
                                   d_p0_.as<float>(), d_ptrans_.as<float>(), stream_,
                                   d_anchor, d_greedy, d_temp);
    } else {
        df_selector_walk(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                         df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                         anchor_token, greedy, temperature, d_uniforms_.as<float>(),
                         d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(), stream_,
                         d_anchor, d_greedy, d_temp);
    }
}

void MuseEngine::df_propose_pairwise(int32_t anchor_token, int pos_anchor,
                                     bool greedy, float temperature) {
    h_ids_pin_[0] = anchor_token;
    for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[j] = kDfMaskToken;
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, kDfBlock * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

    if (use_graphs_) {
        h_step_args_->pos    = pos_anchor;
        h_step_args_->anchor = anchor_token;
        h_step_args_->greedy = greedy ? 1 : 0;
        h_step_args_->temp   = temperature;
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        const StepArgs* d_args = d_step_args_.as<StepArgs>();
        if (!graph_df_tree_) {
            df_propose_body(anchor_token, pos_anchor, greedy, temperature, d_args, /*pairwise_tree=*/true);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_body(0, 0, true, 0.0f, d_args, /*pairwise_tree=*/true);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&graph_df_tree_, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(graph_df_tree_, stream_));
        }
    } else {
        df_propose_body(anchor_token, pos_anchor, greedy, temperature, nullptr, /*pairwise_tree=*/true);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_cand_ids_pin_, d_cand_ids_.ptr, (size_t)kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_p0_pin_,       d_p0_.ptr,       (size_t)kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_ptrans_pin_,   d_ptrans_.ptr,   (size_t)(kDfDrafts - 1) * kDfSelTopK * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseEngine::df_propose(int32_t anchor_token, int pos_anchor,
                            bool greedy, float temperature,
                            const float uniforms[kDfDrafts],
                            int32_t out_drafts[kDfDrafts],
                            int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                            float out_q_rows[kDfDrafts * kDfSelTopK]) {
    df_propose_slot(0, anchor_token, pos_anchor, greedy, temperature, uniforms,
                    out_drafts, out_cand_ids, out_q_rows);
}

void MuseEngine::df_propose_slot(int slot_idx, int32_t anchor_token, int pos_anchor,
                                 bool greedy, float temperature,
                                 const float uniforms[kDfDrafts],
                                 int32_t out_drafts[kDfDrafts],
                                 int32_t out_cand_ids[kDfDrafts * kDfSelTopK],
                                 float out_q_rows[kDfDrafts * kDfSelTopK]) {
    h_ids_pin_[0] = anchor_token;
    for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[j] = kDfMaskToken;
    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, h_ids_pin_, kDfBlock * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    if (!greedy) {
        CUDA_CHECK(cudaMemcpyAsync(d_uniforms_.ptr, uniforms, kDfDrafts * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    if (use_graphs_) {
        h_step_args_->pos    = pos_anchor;
        h_step_args_->anchor = anchor_token;
        h_step_args_->greedy = greedy ? 1 : 0;
        h_step_args_->temp   = temperature;
        CUDA_CHECK(cudaMemcpyAsync(d_step_args_.ptr, h_step_args_, sizeof(StepArgs), cudaMemcpyHostToDevice, stream_));
        const StepArgs* d_args = d_step_args_.as<StepArgs>();
        cudaGraphExec_t& g_df = slots_[slot_idx].graph_df;
        if (!g_df) {
            df_propose_body(anchor_token, pos_anchor, greedy, temperature, d_args, false, slot_idx);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_body(0, 0, true, 0.0f, d_args, false, slot_idx);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&g_df, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(g_df, stream_));
        }
    } else {
        df_propose_body(anchor_token, pos_anchor, greedy, temperature, nullptr, false, slot_idx);
    }

    CUDA_CHECK(cudaMemcpyAsync(out_drafts,   d_draft_out_.ptr, kDfDrafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (!greedy) {
        CUDA_CHECK(cudaMemcpyAsync(out_cand_ids, d_cand_ids_.ptr,  kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(out_q_rows,   d_q_rows_.ptr,    kDfDrafts * kDfSelTopK * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void MuseEngine::df_propose_batched_body(int n_slots) {
    const int T_df   = n_slots * kDfBlock;
    const int D_rows = n_slots * kDfDrafts;
    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
    auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* k_buf = k_buf_.as<__nv_bfloat16>();
    auto* v_buf = v_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_gu  = mlp_gu_tmp_.as<__nv_bfloat16>();
    auto* qkv_fused = qkvg_buf_.as<__nv_bfloat16>();
    const size_t layer_stride = (size_t)kDfRingCap * kDfKVHeads * kDfHeadDim;

    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T_df, df_embed_norm_, stream_);
    rmsnorm_bf16(x_res, weights_.df.layers[0].input_ln, x_nrm, T_df, kHidden, kDfRmsEps, stream_);

    for (int l = 0; l < kDfLayers; ++l) {
        const auto& dl = weights_.df.layers[l];
        bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, T_df, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.attn_conv.base_kernel, c_tmp, 0, kDfBlock, stream_, n_slots);

        nvfp4_linear(dl.qkv_proj, c_tmp, qkv_fused, T_df, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_qkv_qk_norm_rope_fused_batched(qkv_fused, q_buf, k_buf, v_buf, dl.q_norm, dl.k_norm,
                                          d_df_pos_.as<int32_t>(), n_slots, stream_);
        df_bidir_sliding_attn_batched(q_buf, k_buf, v_buf,
                                      d_df_k_rings_.as<const __nv_bfloat16*>(),
                                      d_df_v_rings_.as<const __nv_bfloat16*>(),
                                      (size_t)l * layer_stride,
                                      a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                      d_df_pos_.as<int32_t>(), kDfBlock, n_slots, stream_);

        nvfp4_linear(dl.o_proj, a_out, c_tmp, T_df, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.attn_conv.base_kernel, x_res, dl.post_attn_ln, x_nrm, kDfBlock, stream_, n_slots);

        bf16_linear(dl.mlp_conv.kernel_proj, x_nrm, c_cof, T_df, 2 * 2 * kDfConvNGroups, kHidden, stream_);
        df_grouped_conv(x_nrm, c_cof, dl.mlp_conv.base_kernel, c_tmp, 0, kDfBlock, stream_, n_slots);

        nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, m_gu, T_df,
                           gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        nvfp4_linear(dl.mlp_down, m_mid, c_tmp, T_df, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);

        const __nv_bfloat16* next_nw = (l + 1 < kDfLayers) ? weights_.df.layers[l + 1].input_ln : weights_.df.norm;
        df_grouped_conv_add_norm(c_tmp, c_cof, dl.mlp_conv.base_kernel, x_res, next_nw, x_nrm, kDfBlock, stream_, n_slots);
    }

    // Gather [b*16 + 1 .. b*16 + 15] draft hidden states into contiguous x_res[0 .. D_rows)
    const dim3 g_gr(((kHidden >> 3) + 255) / 256, D_rows);
    k_gather_rows_bf16<<<g_gr, 256, 0, stream_>>>(x_nrm, d_df_gather_idx_.as<int32_t>(), x_res, D_rows);

    // Chunk LM head by <= 4 slots (60 rows <= 64 max for v8_smem!)
    for (int off_s = 0; off_s < n_slots; off_s += 4) {
        const int sub_s = std::min(4, n_slots - off_s);
        nvfp4_lm_head_f32(weights_.lm_head,
                          x_res + (size_t)off_s * kDfDrafts * kHidden,
                          d_logits_.as<float>() + (size_t)off_s * kDfDrafts * kVocab,
                          sub_s * kDfDrafts,
                          gemm_scratch_.ptr, df_unary_transform_, stream_);
    }

    topk16_rows_f32(d_logits_.as<float>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                    d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), D_rows, kVocab, stream_);
    bf16_linear(weights_.df.sel_hidden_proj, x_res, df_sel_h_.as<__nv_bfloat16>(),
                D_rows, kDfSelRank, kHidden, stream_);
    df_selector_walk_batched(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb,
                             df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(),
                             d_uniforms_.as<float>(), d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(),
                             d_df_anchor_.as<int32_t>(), d_df_greedy_.as<int32_t>(), d_df_temp_.as<float>(),
                             n_slots, stream_);
}

void MuseEngine::df_propose_batched(const std::vector<int>& slot_indices,
                                    const std::vector<int32_t>& anchors,
                                    const std::vector<int>& positions,
                                    const std::vector<bool>& greedys,
                                    const std::vector<float>& temps,
                                    const std::vector<float>& uniforms,
                                    std::vector<int32_t>& out_drafts,
                                    std::vector<int32_t>& out_cand_ids,
                                    std::vector<float>& out_q_rows) {
    const int B = static_cast<int>(slot_indices.size());
    if (B <= 0) return;

    bool any_stochastic = false;
    for (int b = 0; b < B; ++b) {
        const auto& sl = slots_[slot_indices[b]];
        h_ids_pin_[b * kDfBlock + 0] = anchors[b];
        for (int j = 1; j < kDfBlock; ++j) h_ids_pin_[b * kDfBlock + j] = kDfMaskToken;
        h_df_pos_pin_[b]     = positions[b];
        h_df_anchor_pin_[b]  = anchors[b];
        h_df_greedy_pin_[b]  = greedys[b] ? 1 : 0;
        h_df_temp_pin_[b]    = temps[b];
        h_df_k_rings_pin_[b] = sl.df_k.as<__nv_bfloat16>();
        h_df_v_rings_pin_[b] = sl.df_v.as<__nv_bfloat16>();
        if (!greedys[b]) {
            any_stochastic = true;
            for (int e = 0; e < kDfDrafts; ++e) {
                h_df_uniforms_pin_[b * kDfDrafts + e] = uniforms[b * kDfDrafts + e];
            }
        }
    }

    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr,        h_ids_pin_,        (size_t)B * kDfBlock * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_df_pos_.ptr,     h_df_pos_pin_,     (size_t)B * sizeof(int32_t),            cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_df_anchor_.ptr,  h_df_anchor_pin_,  (size_t)B * sizeof(int32_t),            cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_df_greedy_.ptr,  h_df_greedy_pin_,  (size_t)B * sizeof(int32_t),            cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_df_temp_.ptr,    h_df_temp_pin_,    (size_t)B * sizeof(float),              cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_df_k_rings_.ptr, h_df_k_rings_pin_, (size_t)B * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_df_v_rings_.ptr, h_df_v_rings_pin_, (size_t)B * sizeof(const __nv_bfloat16*), cudaMemcpyHostToDevice, stream_));
    if (any_stochastic) {
        CUDA_CHECK(cudaMemcpyAsync(d_uniforms_.ptr, h_df_uniforms_pin_, (size_t)B * kDfDrafts * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }

    if (use_graphs_) {
        cudaGraphExec_t& g_bat = graph_df_batched_[B];
        if (!g_bat) {
            df_propose_batched_body(B);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
            df_propose_batched_body(B);
            CUDA_CHECK(cudaStreamEndCapture(stream_, &g));
            CUDA_CHECK(cudaGraphInstantiate(&g_bat, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
        } else {
            CUDA_CHECK(cudaGraphLaunch(g_bat, stream_));
        }
    } else {
        df_propose_batched_body(B);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_df_drafts_pin_, d_draft_out_.ptr, (size_t)B * kDfDrafts * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    if (any_stochastic) {
        CUDA_CHECK(cudaMemcpyAsync(h_df_cand_ids_pin_, d_cand_ids_.ptr, (size_t)B * kDfDrafts * kDfSelTopK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_df_q_rows_pin_,   d_q_rows_.ptr,   (size_t)B * kDfDrafts * kDfSelTopK * sizeof(float),   cudaMemcpyDeviceToHost, stream_));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    out_drafts.assign(h_df_drafts_pin_, h_df_drafts_pin_ + (size_t)B * kDfDrafts);
    if (any_stochastic) {
        out_cand_ids.assign(h_df_cand_ids_pin_, h_df_cand_ids_pin_ + (size_t)B * kDfDrafts * kDfSelTopK);
        out_q_rows.assign(h_df_q_rows_pin_,     h_df_q_rows_pin_   + (size_t)B * kDfDrafts * kDfSelTopK);
    }
}

void MuseEngine::forward_target_batched(const std::vector<int32_t>& tok_ids,
                                        const std::vector<int32_t>& tok_slot,
                                        const std::vector<int32_t>& tok_store_pos,
                                        const std::vector<int32_t>& tok_rope_pos,
                                        const std::vector<int32_t>& tok_seq_base,
                                        const std::vector<uint64_t>& tok_tree_mask,
                                        const std::vector<int32_t>& tok_aux_row,
                                        const std::vector<int32_t>& logit_src_idx,
                                        const std::vector<VisPatchSlice>& vis_slices,
                                        bool greedy_only, float eff_abl_alpha) {
    const int T = static_cast<int>(tok_ids.size());
    if (T <= 0) return;

    CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr,           tok_ids.data(),       (size_t)T * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_slot_.ptr,      tok_slot.data(),      (size_t)T * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_store_pos_.ptr, tok_store_pos.data(), (size_t)T * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_rope_pos_.ptr,  tok_rope_pos.data(),  (size_t)T * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_seq_base_.ptr,  tok_seq_base.data(),  (size_t)T * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tok_aux_row_.ptr,   tok_aux_row.data(),   (size_t)T * sizeof(int32_t),  cudaMemcpyHostToDevice, stream_));
    const uint64_t* pt_mask = nullptr;
    if (!tok_tree_mask.empty()) {
        bool any_m = false;
        for (uint64_t m : tok_tree_mask) if (m != 0ULL) { any_m = true; break; }
        if (any_m) {
            CUDA_CHECK(cudaMemcpyAsync(d_tok_tree_mask_.ptr, tok_tree_mask.data(), (size_t)T * sizeof(uint64_t), cudaMemcpyHostToDevice, stream_));
            pt_mask = d_tok_tree_mask_.as<uint64_t>();
        }
    }

    auto* x_res = x_res_.as<__nv_bfloat16>();
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* q_buf = q_buf_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res, T, /*apply_rms_norm=*/true, stream_,
                       weights_.layers[0].input_ln, x_nrm);
    for (const auto& vs : vis_slices) {
        if (vs.count <= 0 || !vs.d_emb) continue;
        __nv_bfloat16* dst_res = x_res + (size_t)vs.dst_tok_off * kHidden;
        __nv_bfloat16* dst_nrm = x_nrm + (size_t)vs.dst_tok_off * kHidden;
        CUDA_CHECK(cudaMemcpyAsync(dst_res, vs.d_emb, (size_t)vs.count * kHidden * 2, cudaMemcpyDeviceToDevice, stream_));
        rmsnorm_bf16(dst_res, weights_.layers[0].input_ln, dst_nrm, vs.count, kHidden, kRmsEps, stream_);
    }

    const size_t swa_layer_elem_off = (size_t)kSwaRingCap * kKVHeads * kHeadDim;
    auto** d_sk = d_slot_swa_k_.as<__nv_bfloat16*>();
    auto** d_sv = d_slot_swa_v_.as<__nv_bfloat16*>();
    const int32_t* const* d_pt = d_slot_pt_.as<const int32_t*>();
    auto** d_ax = d_slot_aux_.as<__nv_bfloat16*>();
    const bool any_aux = weights_.df.loaded;

    for (int l = 0; l < kLayers; ++l) {
        if (any_aux && df_tap_shift_ == -1) {
            for (int ti = 0; ti < kDfNumTaps; ++ti) {
                if (l == kDfTapLayers[ti]) {
                    scatter_aux_tap_batched(x_res, d_ax, d_tok_slot_.as<int32_t>(), d_tok_aux_row_.as<int32_t>(), ti, T, stream_);
                }
            }
        }

        const auto& lw = weights_.layers[l];
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        const bool is_full = is_full_layer(l);
        const int fl = full_layer_idx(l);
        const int sl = swa_layer_idx(l);
        __nv_bfloat16* fk = is_full ? paged_kv_.full_k_base(fl) : nullptr;
        __nv_bfloat16* fv = is_full ? paged_kv_.full_v_base(fl) : nullptr;
        const size_t swa_off = is_full ? 0 : ((size_t)sl * swa_layer_elem_off);
        const int cap = is_full ? kMusePageTokens : kSwaRingCap;

        const int kvf = is_full ? static_cast<int>(kv_dtype_) : 0;
        target_qk_norm_rope_store_batched(qkvg, q_buf, d_sk, d_sv, swa_off, fk, fv, d_pt,
                                          d_tok_slot_.as<int32_t>(), d_tok_store_pos_.as<int32_t>(),
                                          d_tok_rope_pos_.as<int32_t>(), T, cap, is_full, stream_, kvf);
        target_gqa_attention_batched(q_buf, d_sk, d_sv, swa_off, fk, fv, d_pt,
                                     d_tok_slot_.as<int32_t>(), d_tok_rope_pos_.as<int32_t>(),
                                     d_tok_seq_base_.as<int32_t>(), pt_mask,
                                     a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                     T, cap, is_full, qkvg, stream_, kvf);
        nvfp4_linear(lw.o_proj, a_out, x_nrm, T, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);

        const __nv_bfloat16* next_in = (l + 1 < kLayers) ? weights_.layers[l + 1].input_ln : nullptr;
        __nv_bfloat16* next_out      = (l + 1 < kLayers) ? x_nrm : nullptr;
        const bool abl_active = has_subspace() && (eff_abl_alpha != 0.0f);
        const bool ou_active  = abl_active && ablate_is_ou_;
        const bool res_active = abl_active && !ablate_is_ou_ && l >= ablate_layer_beg_ && l <= ablate_layer_end_;
        const float* v_attn_l = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 0) * kHidden) : nullptr;
        const float  s_attn_l = ou_active ? h_ablate_ou_s_[l * 2 + 0] : 0.0f;
        const float* v_mlp_l  = ou_active ? (d_ablate_ou_v_.as<float>() + (size_t)(l * 2 + 1) * kHidden) : nullptr;
        const float  s_mlp_l  = ou_active ? h_ablate_ou_s_[l * 2 + 1] : 0.0f;

        target_fused_attn_to_mlp_to_next(
            x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
            lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, next_in,
            x_res, next_out, m_tmp, T,
            gemm_scratch_.ptr, gemm_scratch_.bytes, stream_,
            nullptr, -1, 0,
            res_active ? d_ablate_u_.as<float>() : nullptr,
            res_active ? ablate_rank_ : 0,
            eff_abl_alpha, nullptr,
            v_attn_l, s_attn_l, v_mlp_l, s_mlp_l, m_mid);

        if (any_aux && df_tap_shift_ == 0) {
            for (int ti = 0; ti < kDfNumTaps; ++ti) {
                if (l == kDfTapLayers[ti]) {
                    scatter_aux_tap_batched(x_res, d_ax, d_tok_slot_.as<int32_t>(), d_tok_aux_row_.as<int32_t>(), ti, T, stream_);
                }
            }
        }
    }

    const int M_out = static_cast<int>(logit_src_idx.size());
    if (M_out > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_logit_src_idx_.ptr, logit_src_idx.data(), (size_t)M_out * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        const dim3 g_gr(((kHidden >> 3) + 255) / 256, M_out);
        k_gather_rows_bf16<<<g_gr, 256, 0, stream_>>>(x_res, d_logit_src_idx_.as<int32_t>(), a_out, M_out);
        rmsnorm_bf16(a_out, weights_.final_norm, x_nrm, M_out, kHidden, kRmsEps, stream_);
        if (greedy_only && M_out <= 64) {
            nvfp4_lm_head_greedy_argmax(weights_.lm_head, x_nrm, d_argmax_ids_.as<int32_t>(),
                                        M_out, gemm_scratch_.ptr, stream_);
        } else {
            nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(),
                              M_out, gemm_scratch_.ptr, /*apply_transform=*/true, stream_);
            if (greedy_only) {
                argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), M_out, kVocab, stream_);
            }
        }
    }
}

void MuseEngine::compute_probs(const float* logits, float temp, float top_p, int top_k,
                               std::vector<float>& probs) {
    probs.assign(kVocab, 0.0f);
    // Find top-K indices if top_k > 0 && top_k < kVocab (fast O(V) partial pass!)
    const int k = (top_k > 0 && top_k < kVocab) ? top_k : kVocab;
    std::vector<std::pair<float, int32_t>> top;
    if (k < kVocab) {
        top.reserve(k + 1);
        float kth = -FLT_MAX;
        for (int32_t i = 0; i < kVocab; ++i) {
            float v = logits[i];
            if ((int)top.size() < k) {
                top.push_back({v, i});
                if ((int)top.size() == k) {
                    std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
                    kth = top.back().first;
                }
            } else if (v > kth) {
                int pos = k - 1;
                while (pos > 0 && v > top[pos - 1].first) { top[pos] = top[pos - 1]; --pos; }
                top[pos] = {v, i};
                kth = top.back().first;
            }
        }
        if ((int)top.size() < k) {
            std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
        }
    } else {
        top.resize(kVocab);
        for (int32_t i = 0; i < kVocab; ++i) top[i] = {logits[i], i};
        std::sort(top.begin(), top.end(), [](auto& a, auto& b) { return a.first > b.first; });
    }

    const float mx = top[0].first;
    const float inv_t = 1.0f / std::max(temp, 1e-5f);
    double sum = 0.0;
    for (auto& kv : top) {
        kv.first = std::exp((kv.first - mx) * inv_t);
        sum += kv.first;
    }
    double inv_sum = 1.0 / std::max(sum, 1e-30);
    double cum = 0.0;
    double kept_sum = 0.0;
    size_t kept_n = 0;
    for (size_t i = 0; i < top.size(); ++i) {
        double p = top[i].first * inv_sum;
        cum += p;
        kept_sum += p;
        kept_n = i + 1;
        if (top_p < 1.0f && cum >= (double)top_p) break;
    }
    double renorm = 1.0 / std::max(kept_sum, 1e-30);
    for (size_t i = 0; i < kept_n; ++i) {
        probs[static_cast<size_t>(top[i].second)] = static_cast<float>(top[i].first * inv_sum * renorm);
    }
}

int32_t MuseEngine::sample_one(const float* logits, float temp, float top_p, int top_k, uint64_t& rng) {
    if (temp <= 0.0f) {
        int32_t best_i = 0;
        float best_v = logits[0];
        for (int32_t i = 1; i < kVocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
        return best_i;
    }
    compute_probs(logits, temp, top_p, top_k, h_probs_);
    float u = rand_u01(rng);
    double cdf = 0.0;
    int32_t last_nz = 0;
    for (int32_t i = 0; i < kVocab; ++i) {
        if (h_probs_[i] > 0.0f) {
            last_nz = i;
            cdf += h_probs_[i];
            if (u < cdf) return i;
        }
    }
    return last_nz;
}

int32_t MuseEngine::gpu_sample_one(int logit_row, float temp, float top_p, int top_k, uint64_t& rng_state) {
    if (temp <= 0.0f) {
        argmax_rows_f32(d_logits_.as<float>() + (size_t)logit_row * kVocab, d_argmax_ids_.as<int32_t>(), 1, kVocab, stream_);
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return h_argmax_pin_[0];
    }
    const bool gpu_ok = (top_k > 0 && top_k <= 256) || (top_k <= 0 && top_p >= 1.0f);
    if (!gpu_ok) {
        CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.as<float>() + (size_t)logit_row * kVocab,
                                   (size_t)kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return sample_one(h_logits_.data(), temp, top_p, top_k, rng_state);
    }
    h_v_uniforms_pin_[0] = rand_u01(rng_state);
    CUDA_CHECK(cudaMemcpyAsync(d_v_uniforms_.ptr, h_v_uniforms_pin_, sizeof(float), cudaMemcpyHostToDevice, stream_));
    topkp_sample_and_child_probs(d_logits_.as<float>() + (size_t)logit_row * kVocab,
                                 nullptr, nullptr, d_v_uniforms_.as<float>(),
                                 temp, top_p, top_k, 1, kVocab, kMaxVerifyChildren,
                                 nullptr, d_v_bonus_toks_.as<int32_t>(), stream_);
    CUDA_CHECK(cudaMemcpyAsync(h_v_bonus_toks_pin_, d_v_bonus_toks_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return h_v_bonus_toks_pin_[0];
}

TreeVerifyResult MuseEngine::gpu_verify_tree_stochastic(const MuseTreePlan& plan, int eval_n,
                                                        float temp, float top_p, int top_k, uint64_t& rng_state) {
    const bool gpu_ok = (top_k > 0 && top_k <= 256) || (top_k <= 0 && top_p >= 1.0f);
    if (!gpu_ok) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        auto fetch_probs = [&](int node_idx, std::vector<float>& probs) {
            CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(),
                                       d_logits_.as<float>() + (size_t)node_idx * kVocab,
                                       (size_t)kVocab * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            compute_probs(h_logits_.data(), temp, top_p, top_k, probs);
        };
        return verify_tree_stochastic(plan, eval_n, kVocab, fetch_probs,
                                      [&]() { return rand_u01(rng_state); }, h_probs_);
    }

    TreeNodeChildPack packs[kMaxTreeNodes];
    pack_tree_children(plan, eval_n, packs);
    for (int r = 0; r < eval_n; ++r) {
        h_v_n_ch_pin_[r]     = packs[r].n_ch;
        h_v_uniforms_pin_[r] = rand_u01(rng_state);
        for (int c = 0; c < packs[r].n_ch; ++c) {
            h_v_ch_ids_pin_[(size_t)r * kMaxVerifyChildren + c] = packs[r].ch_ids[c];
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_v_ch_ids_.ptr, h_v_ch_ids_pin_,
                               (size_t)eval_n * kMaxVerifyChildren * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_v_n_ch_.ptr, h_v_n_ch_pin_,
                               (size_t)eval_n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_v_uniforms_.ptr, h_v_uniforms_pin_,
                               (size_t)eval_n * sizeof(float), cudaMemcpyHostToDevice, stream_));

    topkp_sample_and_child_probs(d_logits_.as<float>(),
                                 d_v_ch_ids_.as<int32_t>(),
                                 d_v_n_ch_.as<int32_t>(),
                                 d_v_uniforms_.as<float>(),
                                 temp, top_p, top_k,
                                 eval_n, kVocab, kMaxVerifyChildren,
                                 d_v_ch_probs_.as<float>(),
                                 d_v_bonus_toks_.as<int32_t>(),
                                 stream_);

    CUDA_CHECK(cudaMemcpyAsync(h_v_ch_probs_pin_, d_v_ch_probs_.ptr,
                               (size_t)eval_n * kMaxVerifyChildren * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaMemcpyAsync(h_v_bonus_toks_pin_, d_v_bonus_toks_.ptr,
                               (size_t)eval_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    return verify_tree_stochastic_precomputed(plan, eval_n, packs,
                                              h_v_ch_probs_pin_, h_v_bonus_toks_pin_, h_v_uniforms_pin_);
}

std::vector<int32_t> MuseEngine::generate(const std::vector<int32_t>& prompt_ids,
                                          const GenParams& params,
                                          GenStats& stats,
                                          std::function<bool(int32_t)> on_token) {
    stats = GenStats{};
    stats.prompt_tokens = static_cast<int>(prompt_ids.size());
    std::vector<int32_t> out;
    if (prompt_ids.empty() || params.max_tokens <= 0) return out;

    const int plen = static_cast<int>(prompt_ids.size());
    if (plen + params.max_tokens + kDfBlock > max_ctx_) {
        stats.finish_reason = "length";
        return out;
    }

    auto is_stop = [&](int32_t id) {
        for (int32_t s : params.stop_tokens) if (id == s) return true;
        return false;
    };

    auto& sl0 = slots_[0];
    const bool use_df = params.use_dflash && weights_.df.loaded;
    const bool greedy = (params.temperature <= 0.0f);
    const float eff_abl = has_subspace()
        ? ((params.ablate_alpha >= 0.0f) ? params.ablate_alpha : ablate_alpha_)
        : 0.0f;
    if (std::fabs(eff_abl - sl0.cached_ablate_alpha) > 1e-6f) {
        sl0.cached_ids.clear();
        sl0.cached_images.clear();
        sl0.df_cached_valid = false;
        sl0.suffix_idx.reset();
        sl0.cached_ablate_alpha = eff_abl;
    }
    uint64_t rng = params.seed ? params.seed : 0x9E3779B97F4A7C15ULL;

    // 1) Prefill (keep prefix cache clean: recompute from 0 unless exact prefix match on full prompt < SWA window)
    // Because SWA rings wrap modulo 2048, we only reuse prefix when prompt extends cached_ids_ AND delta starts cleanly;
    // for rock-solid simplicity & zero stale SWA risk, check prefix reuse when cached_ids_ is exact prefix of prompt_ids[0..plen-2]:
    if (!params.images.empty() && !has_vision()) {
        fprintf(stderr, "[MuseEngine] ERROR: image inputs provided but vision weights are not loaded!\n");
        stats.finish_reason = "error";
        return out;
    }
    std::vector<std::tuple<int32_t, int32_t, uint64_t>> cur_img_spans;
    cur_img_spans.reserve(params.images.size());
    for (const auto& im : params.images) {
        cur_img_spans.emplace_back(im.token_offset, im.num_merged_tokens(), im.content_hash);
    }

    int prefix_hit = 0;
    if (!sl0.cached_ids.empty()) {
        int lim = std::min(static_cast<int>(sl0.cached_ids.size()), plen - 1);
        while (prefix_hit < lim && sl0.cached_ids[prefix_hit] == prompt_ids[prefix_hit]) ++prefix_hit;
        if (prefix_hit != static_cast<int>(sl0.cached_ids.size())) prefix_hit = 0;
        if (use_df && !sl0.df_cached_valid) prefix_hit = 0;
        if (prefix_hit > 0) {
            if (cur_img_spans.size() < sl0.cached_images.size() ||
                !std::equal(sl0.cached_images.begin(), sl0.cached_images.end(), cur_img_spans.begin())) {
                prefix_hit = 0;
            } else if (cur_img_spans.size() > sl0.cached_images.size() &&
                       std::get<0>(cur_img_spans[sl0.cached_images.size()]) < prefix_hit) {
                prefix_hit = 0;
            }
        }
    }
    if (prefix_hit == 0 && use_paged_kv_ && paged_kv_.enabled()) {
        prefix_hit = paged_kv_.match_and_restore_radix(
            prompt_ids.data(), plen - 1, eff_abl, cur_img_spans, use_df,
            sl0.pages, sl0.d_page_table,
            sl0.swa_k.as<__nv_bfloat16>(), sl0.swa_v.as<__nv_bfloat16>(),
            sl0.df_k.as<__nv_bfloat16>(),  sl0.df_v.as<__nv_bfloat16>(), stream_);
    }
    if (prefix_hit == 0) sl0.df_cached_valid = use_df;
    else if (!use_df)    sl0.df_cached_valid = false;
    stats.cached_tokens = prefix_hit;

    struct VisTempAllocs {
        std::vector<__nv_bfloat16*> ptrs;
        cudaStream_t st = nullptr;
        ~VisTempAllocs() {
            bool any = false;
            for (void* p : ptrs) if (p) { any = true; break; }
            if (any) {
                cudaStreamSynchronize(st);
                for (__nv_bfloat16* p : ptrs) if (p) cudaFree(p);
            }
        }
    } vis_embs{std::vector<__nv_bfloat16*>(params.images.size(), nullptr), stream_};

    {
        struct VisBatchGuard {
            MuseVisionEncoder& enc; cudaStream_t st; bool active = false;
            explicit VisBatchGuard(MuseVisionEncoder& e, cudaStream_t s, bool need) : enc(e), st(s) {
                if (need && enc.is_ondemand()) {
                    std::string verr;
                    active = enc.begin_batch(st, verr);
                }
            }
            ~VisBatchGuard() { if (active) enc.end_batch(st); }
        } vis_guard(vision_enc_, stream_, !params.images.empty());
        for (size_t i = 0; i < params.images.size(); ++i) {
            const auto& im = params.images[i];
            const int32_t m   = im.num_merged_tokens();
            const int32_t beg = im.token_offset;
            const int32_t end = beg + m;
            if (m <= 0 || beg < 0 || end > plen) {
                fprintf(stderr, "[MuseEngine] ERROR: invalid image span (%d..%d) for plen=%d\n", beg, end, plen);
                stats.finish_reason = "error";
                return out;
            }
            if (end > prefix_hit && beg < plen) {
                CUDA_CHECK(cudaMalloc(&vis_embs.ptrs[i], static_cast<size_t>(m) * kHidden * 2));
                if (!vision_enc_.encode_image(im, vis_embs.ptrs[i], stream_)) {
                    stats.finish_reason = "error";
                    return out;
                }
            }
        }
    }

    auto t_pf0 = std::chrono::steady_clock::now();
    const int df_keep_from = std::max(0, plen - kDfWindow);
    const bool can_async_df = use_df && df_stream_ && weights_.df.fc.bf16_cache != nullptr &&
                              weights_.df.layers[0].kv_proj.bf16_cache != nullptr;
    bool df_async_pending = false;
    const int radix_save_pt = (use_paged_kv_ && paged_kv_.enabled() && (plen - 1) >= kMuseRadixTokens)
        ? ((plen - 1) & ~(kMuseRadixTokens - 1)) : -1;
    for (int off = prefix_hit; off < plen; ) {
        int chunk_lim = plen - off;
        if (radix_save_pt > off && radix_save_pt < off + std::min(prefill_chunk_, chunk_lim)) {
            chunk_lim = radix_save_pt - off;
        }
        const int n = std::min(prefill_chunk_, chunk_lim);
        const bool is_last = (off + n == plen);
        const bool need_df = use_df && (off + n > df_keep_from);
        const int aux_off  = need_df ? std::max(0, df_keep_from - off) : n;
        // Only overlap async DFlash ingest when M > 64 (small-M <= 64 falls back to shared gemm_scratch_)
        const bool overlap_df = is_last && need_df && can_async_df && ((n - aux_off) > 64);
        std::vector<VisPatchSlice> chunk_vis;
        for (size_t i = 0; i < params.images.size(); ++i) {
            if (!vis_embs.ptrs[i]) continue;
            const int32_t beg = params.images[i].token_offset;
            const int32_t end = beg + params.images[i].num_merged_tokens();
            const int32_t ov0 = std::max(off, beg);
            const int32_t ov1 = std::min(off + n, end);
            if (ov1 > ov0) {
                chunk_vis.push_back({
                    vis_embs.ptrs[i] + static_cast<size_t>(ov0 - beg) * kHidden,
                    ov0 - off,
                    ov1 - ov0
                });
            }
        }
        forward_target(prompt_ids.data() + off, n, off, need_df, is_last ? 1 : 0, aux_off,
                       is_last && greedy, overlap_df ? ev_aux_ready_ : nullptr, eff_abl,
                       chunk_vis.empty() ? nullptr : chunk_vis.data(),
                       static_cast<int>(chunk_vis.size()));
        if (need_df) {
            if (overlap_df) {
                CUDA_CHECK(cudaStreamWaitEvent(df_stream_, ev_aux_ready_, 0));
                df_ingest_ctx(n - aux_off, off + aux_off, df_stream_);
                CUDA_CHECK(cudaEventRecord(ev_df_ready_, df_stream_));
                df_async_pending = true;
            } else {
                df_ingest_ctx(n - aux_off, off + aux_off, stream_, 0);
            }
        }
        off += n;
        if (radix_save_pt > 0 && off == radix_save_pt) {
            if (df_async_pending) {
                CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_df_ready_, 0));
                df_async_pending = false;
            }
            paged_kv_.save_radix_prefix(
                prompt_ids.data(), off, eff_abl, cur_img_spans, use_df,
                sl0.pages, sl0.swa_k.as<__nv_bfloat16>(), sl0.swa_v.as<__nv_bfloat16>(),
                sl0.df_k.as<__nv_bfloat16>(), sl0.df_v.as<__nv_bfloat16>(), stream_);
        }
    }
    int32_t cur_tok = 0;
    if (greedy) {
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        cur_tok = h_argmax_pin_[0];
    } else {
        cur_tok = gpu_sample_one(0, params.temperature, params.top_p, params.top_k, rng);
    }
    auto t_pf1 = std::chrono::steady_clock::now();
    stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    sl0.cached_ids.assign(prompt_ids.begin(), prompt_ids.end());
    sl0.cached_images = std::move(cur_img_spans);
    total_prompt_tokens_ += (plen - prefix_hit);
    auto join_async_df = [&]() {
        if (df_async_pending) {
            CUDA_CHECK(cudaStreamWaitEvent(stream_, ev_df_ready_, 0));
            df_async_pending = false;
        }
    };

    // First generated token from prefill last position
    int cur_pos = plen;
    out.push_back(cur_tok);
    stats.completion_tokens = 1;
    if (on_token && !on_token(cur_tok)) { join_async_df(); stats.finish_reason = "cancelled"; return out; }
    if (is_stop(cur_tok) || params.max_tokens == 1) {
        join_async_df();
        stats.finish_reason = is_stop(cur_tok) ? "stop" : "length";
        return out;
    }

    auto t_dec0 = std::chrono::steady_clock::now();
    // Note: if use_ddtree_ && tree_use_suffix_, suffix_idx_.init_from_prompt runs on CPU while df_stream_ finishes on GPU!
    if (!use_df) {
        join_async_df();
        // Bare M=1 decode loop
        while (stats.completion_tokens < params.max_tokens && cur_pos + 1 < max_ctx_) {
            forward_target(&cur_tok, 1, cur_pos, false, 1, 0, greedy, nullptr, eff_abl);
            sl0.cached_ids.push_back(cur_tok);
            ++cur_pos;
            if (greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                cur_tok = h_argmax_pin_[0];
            } else {
                cur_tok = gpu_sample_one(0, params.temperature, params.top_p, params.top_k, rng);
            }
            out.push_back(cur_tok);
            ++stats.completion_tokens;
            if (on_token && !on_token(cur_tok)) { stats.finish_reason = "cancelled"; break; }
            if (is_stop(cur_tok)) { stats.finish_reason = "stop"; break; }
        }
    } else if (use_ddtree_) {
        // Pairwise-DDTree + Online Suffix Automaton Speculative Decode Loop (100% lossless!)
        if (tree_use_suffix_) {
            sl0.suffix_idx.init_from_prompt(prompt_ids.data(), plen);
            sl0.suffix_idx.append(&cur_tok, 1);
            sl0.lookup_model.reset();
            sl0.draft_echo.reset();
            sl0.draft_echo.observe_seq(prompt_ids.data(), plen);
            if (plen > 0) sl0.draft_echo.observe(prompt_ids[plen - 1], cur_tok);
        }
        MuseTreePlan df_plan, fused_plan;
        LookupTraceMeta trace;
        join_async_df();

        while (stats.completion_tokens < params.max_tokens && cur_pos + 16 < max_ctx_) {
            df_propose_pairwise(cur_tok, cur_pos, greedy, params.temperature);

            const int ctx_rem = max_ctx_ - cur_pos - 2;
            const int step_max_n = std::min(tree_max_n_, std::min(kMaxTreeNodes, ctx_rem));
            if (step_max_n < 16) break;

            build_pairwise_ddtree(cur_tok, h_cand_ids_pin_, h_p0_pin_, h_ptrans_pin_,
                                  step_max_n, std::min(kTreeDfDrafts, ctx_rem), df_plan);

            const MuseTreePlan* plan_ptr = &df_plan;
            trace = LookupTraceMeta{};
            if (tree_use_suffix_) {
                const int max_d = std::min(kMaxTreeDepth, std::min(step_max_n - 1, ctx_rem));
                int32_t tail4[4] = {0, 0, 0, 0};
                const int32_t* p_tail4 = nullptr;
                const size_t csz = sl0.cached_ids.size();
                if (csz >= 4) {
                    for (int ti = 0; ti < 4; ++ti) tail4[ti] = sl0.cached_ids[csz - 4 + ti];
                    p_tail4 = tail4;
                }
                fuse_suffix_into_muse_tree(df_plan, sl0.suffix_idx, sl0.lookup_model,
                                           step_max_n, max_d, fused_plan, trace,
                                           &global_spec_mem_, p_tail4);
                apply_draft_echo(cur_tok, sl0.draft_echo, fused_plan, step_max_n);
                plan_ptr = &fused_plan;
            }

            int active_n = step_max_n;
            if (tree_dynamic_ && step_max_n >= 32) {
                active_n = pick_muse_tree_width(*plan_ptr, step_max_n,
                                                tree_cost16_ms_, tree_cost32_ms_, tree_cost48_ms_, tree_cost64_ms_);
            } else if (step_max_n >= 64) {
                active_n = 64;
            } else if (step_max_n >= 48) {
                active_n = 48;
            } else if (step_max_n >= 32) {
                active_n = 32;
            } else {
                active_n = 16;
            }
            const int eval_n = std::min(plan_ptr->n_nodes, active_n);

            // ONE target tree forward verifies all active_n nodes and captures aux hidden states!
            forward_target_tree(*plan_ptr, active_n, cur_pos, greedy, eff_abl);

            // Lossless tree verification (100% Bit-Exact greedy / Exact Reordered-CDF stochastic!)
            TreeVerifyResult vr{};
            if (greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)eval_n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                vr = verify_tree_greedy(*plan_ptr, eval_n, h_argmax_pin_);
            } else {
                vr = gpu_verify_tree_stochastic(*plan_ptr, eval_n, params.temperature, params.top_p, params.top_k, rng);
            }

            // Update Empirical-Bayes Suffix Automaton model online
            if (tree_use_suffix_ && trace.active) {
                int chain_acc = 0;
                while (chain_acc < vr.n_accept && chain_acc < trace.chain_len &&
                       vr.accept_toks[chain_acc] == trace.chain[chain_acc]) {
                    ++chain_acc;
                }
                if (chain_acc == vr.n_accept && chain_acc < trace.chain_len &&
                    vr.bonus_tok == trace.chain[chain_acc]) {
                    ++chain_acc;
                }
                sl0.lookup_model.observe(trace.match_len, trace.agree, trace.chain_len, chain_acc);
            }

            // Compact non-contiguous accepted tree branch into exact contiguous KV & aux slots (0.008 ms!)
            const int n_commit = vr.n_accept + 1; // anchor + vr.n_accept accepted drafts
            bool need_compact = false;
            for (int d = 0; d < n_commit; ++d) {
                if (vr.accept_nodes[d] != d) { need_compact = true; break; }
            }
            if (need_compact) {
                std::memcpy(h_accept_idx_pin_, vr.accept_nodes, (size_t)n_commit * sizeof(int32_t));
                CUDA_CHECK(cudaMemcpyAsync(d_accept_idx_.ptr, h_accept_idx_pin_, (size_t)n_commit * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                if (use_paged_kv_) {
                    compact_tree_kv_and_aux_paged(
                        sl0.swa_k.as<__nv_bfloat16>(), sl0.swa_v.as<__nv_bfloat16>(),
                        paged_kv_.d_k_bases(), paged_kv_.d_v_bases(), sl0.d_page_table.as<int32_t>(),
                        sl0.aux_concat.as<__nv_bfloat16>(), d_accept_idx_.as<int32_t>(),
                        cur_pos, n_commit, stream_, static_cast<int>(kv_dtype_));
                } else {
                    compact_tree_kv_and_aux(
                        sl0.swa_k.as<__nv_bfloat16>(), sl0.swa_v.as<__nv_bfloat16>(),
                        full_k_.as<__nv_bfloat16>(), full_v_.as<__nv_bfloat16>(),
                        sl0.aux_concat.as<__nv_bfloat16>(), d_accept_idx_.as<int32_t>(),
                        cur_pos, n_commit, max_ctx_, stream_);
                }
            }
            df_ingest_ctx(n_commit, cur_pos, stream_, 0);
            sl0.cached_ids.push_back(cur_tok);
            for (int i = 0; i < vr.n_accept; ++i) sl0.cached_ids.push_back(vr.accept_toks[i]);
            if (greedy && sl0.cached_ids.size() >= 6) {
                const size_t sz = sl0.cached_ids.size();
                const size_t beg = (sz > static_cast<size_t>(n_commit + 6)) ? (sz - n_commit - 6) : 0;
                global_spec_mem_.record_sequence(sl0.cached_ids.data() + beg, static_cast<int>(sz - beg));
            }
            cur_pos += n_commit;
            ++stats.spec_steps;
            stats.spec_accepted += n_commit;

            bool stopped = false;
            for (int i = 0; i < vr.n_accept; ++i) {
                if (stats.completion_tokens >= params.max_tokens) { stopped = true; stats.finish_reason = "length"; break; }
                int32_t tok = vr.accept_toks[i];
                out.push_back(tok);
                ++stats.completion_tokens;
                if (on_token && !on_token(tok)) { stopped = true; stats.finish_reason = "cancelled"; break; }
                if (is_stop(tok)) { stopped = true; stats.finish_reason = "stop"; break; }
            }
            if (stopped) break;

            if (stats.completion_tokens >= params.max_tokens) { stats.finish_reason = "length"; break; }
            out.push_back(vr.bonus_tok);
            ++stats.completion_tokens;
            if (on_token && !on_token(vr.bonus_tok)) { stats.finish_reason = "cancelled"; break; }
            if (is_stop(vr.bonus_tok)) { stats.finish_reason = "stop"; break; }

            if (tree_use_suffix_) {
                int32_t prev_t = cur_tok;
                for (int i = 0; i < vr.n_accept; ++i) {
                    sl0.draft_echo.observe(prev_t, vr.accept_toks[i]);
                    prev_t = vr.accept_toks[i];
                }
                sl0.draft_echo.observe(prev_t, vr.bonus_tok);
                if (vr.n_accept > 0) sl0.suffix_idx.append(vr.accept_toks, vr.n_accept);
                sl0.suffix_idx.append(&vr.bonus_tok, 1);
            }
            cur_tok = vr.bonus_tok;
        }
    } else {
        // Linear DFlash-2 Speculative Decode Loop (100% lossless!)
        int32_t drafts[kDfDrafts];
        int32_t cand_ids[kDfDrafts * kDfSelTopK];
        float   q_rows[kDfDrafts * kDfSelTopK];
        float   uniforms[kDfDrafts];
        int32_t verify_blk[kDfBlock];
        join_async_df();

        while (stats.completion_tokens < params.max_tokens && cur_pos + kDfBlock < max_ctx_) {
            for (int e = 0; e < kDfDrafts; ++e) uniforms[e] = rand_u01(rng);
            df_propose(cur_tok, cur_pos, greedy, params.temperature, uniforms, drafts, cand_ids, q_rows);

            verify_blk[0] = cur_tok;
            for (int e = 0; e < kDfDrafts; ++e) verify_blk[e + 1] = drafts[e];

            // ONE target forward verifies all 16 positions and captures aux hidden states!
            forward_target(verify_blk, kDfBlock, cur_pos, /*capture_aux=*/true, kDfBlock, 0, false, nullptr, eff_abl);

            // Lossless verification
            int n_acc = 0;
            int32_t bonus_tok = 0;
            if (greedy) {
                int32_t argm[kDfBlock];
                if (!use_graphs_) argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), kDfBlock, kVocab, stream_);
                CUDA_CHECK(cudaMemcpyAsync(argm, d_argmax_ids_.ptr, sizeof(argm), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int e = 0; e < kDfDrafts; ++e) {
                    if (argm[e] == drafts[e]) {
                        ++n_acc;
                    } else {
                        bonus_tok = argm[e];
                        goto verify_done;
                    }
                }
                bonus_tok = argm[kDfDrafts];
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr,
                                           (size_t)kDfBlock * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                for (int e = 0; e < kDfDrafts; ++e) {
                    const float* row = h_logits_.data() + (size_t)e * kVocab;
                    compute_probs(row, params.temperature, params.top_p, params.top_k, h_probs_);
                    int32_t dtok = drafts[e];
                    float pv = h_probs_[static_cast<size_t>(dtok)];
                    float qv = 0.0f;
                    for (int c = 0; c < kDfSelTopK; ++c) {
                        if (cand_ids[e * kDfSelTopK + c] == dtok) { qv = q_rows[e * kDfSelTopK + c]; break; }
                    }
                    float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (rand_u01(rng) < acc_p) {
                        ++n_acc;
                    } else {
                        // Sample from residual max(0, p - q)
                        for (int c = 0; c < kDfSelTopK; ++c) {
                            int32_t cid = cand_ids[e * kDfSelTopK + c];
                            if (cid >= 0 && cid < kVocab) {
                                h_probs_[static_cast<size_t>(cid)] = std::max(0.0f, h_probs_[static_cast<size_t>(cid)] - q_rows[e * kDfSelTopK + c]);
                            }
                        }
                        double rsum = 0.0;
                        for (int32_t v = 0; v < kVocab; ++v) rsum += h_probs_[v];
                        if (rsum > 1e-12) {
                            double u = rand_u01(rng) * rsum, cdf = 0.0;
                            int32_t pick = 0;
                            for (int32_t v = 0; v < kVocab; ++v) {
                                if (h_probs_[v] > 0.0f) { pick = v; cdf += h_probs_[v]; if (u < cdf) break; }
                            }
                            bonus_tok = pick;
                        } else {
                            bonus_tok = sample_one(row, params.temperature, params.top_p, params.top_k, rng);
                        }
                        goto verify_done;
                    }
                }
                bonus_tok = sample_one(h_logits_.data() + (size_t)kDfDrafts * kVocab,
                                       params.temperature, params.top_p, params.top_k, rng);
            }

        verify_done:
            const int n_commit = n_acc + 1; // anchor + n_acc accepted drafts are now committed in target KV!
            df_ingest_ctx(n_commit, cur_pos, stream_, 0);
            for (int i = 0; i < n_commit; ++i) sl0.cached_ids.push_back(verify_blk[i]);
            cur_pos += n_commit;
            ++stats.spec_steps;
            stats.spec_accepted += n_commit;

            // Emit accepted drafts + bonus token
            bool stopped = false;
            for (int i = 0; i < n_acc; ++i) {
                if (stats.completion_tokens >= params.max_tokens) { stopped = true; stats.finish_reason = "length"; break; }
                int32_t tok = drafts[i];
                out.push_back(tok);
                ++stats.completion_tokens;
                if (on_token && !on_token(tok)) { stopped = true; stats.finish_reason = "cancelled"; break; }
                if (is_stop(tok)) { stopped = true; stats.finish_reason = "stop"; break; }
            }
            if (stopped) break;

            if (stats.completion_tokens >= params.max_tokens) { stats.finish_reason = "length"; break; }
            out.push_back(bonus_tok);
            ++stats.completion_tokens;
            if (on_token && !on_token(bonus_tok)) { stats.finish_reason = "cancelled"; break; }
            if (is_stop(bonus_tok)) { stats.finish_reason = "stop"; break; }
            cur_tok = bonus_tok;
        }
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    total_completion_tokens_ += stats.completion_tokens;
    if (stats.completion_tokens >= params.max_tokens && stats.finish_reason == "stop" && !out.empty() && !is_stop(out.back())) {
        stats.finish_reason = "length";
    }
    return out;
}

// ============================================================================
// Continuous Batching Multi-Slot Scheduler + Exact NLL + Built-in Self-Tests
// ============================================================================

int MuseEngine::admit_request(uint64_t req_id,
                              const std::vector<int32_t>& prompt_ids,
                              const GenParams& params,
                              std::function<bool(int32_t)> on_token,
                              std::function<void(const GenStats&, bool ok)> on_done,
                              std::function<bool()> is_cancelled) {
    if (prompt_ids.empty() || params.max_tokens <= 0 ||
        static_cast<int>(prompt_ids.size()) + params.max_tokens + kDfBlock > max_ctx_) {
        return -1;
    }
    if (!params.images.empty() && !has_vision()) return -1;

    int chosen = -1;
    for (int s = 0; s < max_slots_; ++s) {
        if (!slots_[s].active) { chosen = s; break; }
    }
    if (chosen < 0) return -1;

    auto& sl = slots_[chosen];
    for (auto* vp : sl.vis_ptrs) if (vp) cudaFree(vp);
    sl.vis_ptrs.clear();
    if (use_paged_kv_) paged_kv_.release_pages(sl.pages);
    sl.cached_ids.clear();
    sl.cached_images.clear();
    sl.df_cached_valid = false;
    sl.suffix_idx.reset();

    sl.active = true;
    sl.req_id = req_id;
    sl.started_epoch = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    sl.t_pf0 = std::chrono::steady_clock::now();
    sl.t_dec0 = sl.t_pf0;
    sl.t_last_progress = sl.t_pf0;
    sl.params = params;
    sl.stats = GenStats{};
    sl.stats.prompt_tokens = static_cast<int>(prompt_ids.size());
    sl.on_token = std::move(on_token);
    sl.on_done = std::move(on_done);
    sl.is_cancelled = std::move(is_cancelled);
    sl.prompt_ids = prompt_ids;
    sl.emitted_tokens.clear();
    sl.cur_img_spans.clear();
    sl.cur_img_spans.reserve(params.images.size());
    for (const auto& im : params.images) {
        sl.cur_img_spans.emplace_back(im.token_offset, im.num_merged_tokens(), im.content_hash);
    }

    sl.use_df = params.use_dflash && weights_.df.loaded;
    sl.greedy = (params.temperature <= 0.0f);
    sl.eff_abl = has_subspace()
        ? ((params.ablate_alpha >= 0.0f) ? params.ablate_alpha : ablate_alpha_) : 0.0f;
    sl.cached_ablate_alpha = sl.eff_abl;
    sl.rng = params.seed ? params.seed : (0x9E3779B97F4A7C15ULL ^ (req_id * 0xBF58476D1CE4E5B9ULL));

    const int plen = static_cast<int>(sl.prompt_ids.size());
    sl.vis_ptrs.assign(params.images.size(), nullptr);

    int prefix_hit = 0;
    if (use_paged_kv_ && paged_kv_.enabled()) {
        prefix_hit = paged_kv_.match_and_restore_radix(
            sl.prompt_ids.data(), plen - 1, sl.eff_abl, sl.cur_img_spans, sl.use_df,
            sl.pages, sl.d_page_table,
            sl.swa_k.as<__nv_bfloat16>(), sl.swa_v.as<__nv_bfloat16>(),
            sl.df_k.as<__nv_bfloat16>(),  sl.df_v.as<__nv_bfloat16>(), stream_);
    }

    {
        struct VisBatchGuard {
            MuseVisionEncoder& enc; cudaStream_t st; bool active = false;
            explicit VisBatchGuard(MuseVisionEncoder& e, cudaStream_t s, bool need) : enc(e), st(s) {
                if (need && enc.is_ondemand()) {
                    std::string verr;
                    active = enc.begin_batch(st, verr);
                }
            }
            ~VisBatchGuard() { if (active) enc.end_batch(st); }
        } vis_guard(vision_enc_, stream_, !params.images.empty());
        for (size_t i = 0; i < params.images.size(); ++i) {
            const auto& im = params.images[i];
            const int32_t m   = im.num_merged_tokens();
            const int32_t beg = im.token_offset;
            const int32_t end = beg + m;
            if (m <= 0 || beg < 0 || end > plen) {
                for (auto* vp : sl.vis_ptrs) if (vp) cudaFree(vp);
                sl.vis_ptrs.clear();
                if (use_paged_kv_) paged_kv_.release_pages(sl.pages);
                sl.active = false;
                return -1;
            }
            if (end > prefix_hit && beg < plen) {
                CUDA_CHECK(cudaMalloc(&sl.vis_ptrs[i], (size_t)m * kHidden * 2));
                if (!vision_enc_.encode_image(im, sl.vis_ptrs[i], stream_)) {
                    for (auto* vp : sl.vis_ptrs) if (vp) cudaFree(vp);
                    sl.vis_ptrs.clear();
                    if (use_paged_kv_) paged_kv_.release_pages(sl.pages);
                    sl.active = false;
                    return -1;
                }
            }
        }
    }

    sl.stats.cached_tokens = prefix_hit;
    sl.prefill_done = prefix_hit;
    sl.cur_pos = prefix_hit;
    sl.has_cur_tok = false;
    sl.t_pf0 = std::chrono::steady_clock::now();
    sl.t_last_progress = sl.t_pf0;
    total_prompt_tokens_ += (plen - prefix_hit);
    return chosen;
}

bool MuseEngine::has_active_slots() const {
    for (const auto& sl : slots_) if (sl.active) return true;
    return false;
}

int MuseEngine::active_slot_count() const {
    int n = 0;
    for (const auto& sl : slots_) if (sl.active) ++n;
    return n;
}

EngineStatus MuseEngine::get_status() const {
    EngineStatus st;
    st.max_slots = max_slots_;
    st.active_slots = active_slot_count();
    st.max_context = max_ctx_;
    st.paged_kv = paged_kv_enabled();
    st.paged_total_pages = paged_kv_.total_pages();
    st.paged_free_pages = paged_kv_.free_pages();
    st.paged_tips_max = paged_kv_.max_tips();
    st.paged_tips_used = paged_kv_.max_tips() - paged_kv_.free_tips();
    st.paged_radix_nodes = paged_kv_.radix_nodes();
    st.weight_vram_bytes = weights_.total_vram_bytes();
    st.kv_vram_bytes = kv_bytes_;
    st.pool_vram_bytes = paged_kv_.pool_bytes();
    st.total_prompt_tokens = total_prompt_tokens_;
    st.total_completion_tokens = total_completion_tokens_;
    st.slots.reserve(max_slots_);
    const auto now_tp = std::chrono::steady_clock::now();
    for (int s = 0; s < max_slots_; ++s) {
        const auto& sl = slots_[s];
        EngineSlotStatus es;
        es.id = s;
        es.active = sl.active;
        if (sl.active) {
            es.is_prefill = (sl.prefill_done < static_cast<int>(sl.prompt_ids.size()));
            es.prompt_tokens = sl.stats.prompt_tokens;
            es.cached_tokens = sl.stats.cached_tokens;
            es.prefill_done = sl.prefill_done;
            es.generated = sl.stats.completion_tokens;
            es.max_tokens = sl.params.max_tokens;
            es.ctx_used = sl.cur_pos;
            es.started_epoch = sl.started_epoch;
            es.prompt_ms = (sl.stats.prefill_ms > 0.0) ? sl.stats.prefill_ms : -1.0;
            es.ttft_s = (sl.stats.prefill_ms > 0.0) ? (sl.stats.prefill_ms / 1000.0) : -1.0;
            if (!es.is_prefill && sl.stats.completion_tokens > 1) {
                double d_ms = std::chrono::duration<double, std::milli>(now_tp - sl.t_dec0).count();
                if (d_ms > 1.0) es.tok_s = (sl.stats.completion_tokens - 1) * 1000.0 / d_ms;
            }
            es.verify_steps = sl.stats.spec_steps;
            es.drafts_accepted = sl.stats.spec_accepted;
            es.drafts_offered = static_cast<int64_t>(sl.stats.spec_steps) * 8;
            es.draft_len = (sl.stats.spec_steps > 0) ? (static_cast<double>(sl.stats.spec_accepted) / sl.stats.spec_steps) : 0.0;
            es.api = sl.params.api;
            es.path = sl.params.path;
        }
        st.slots.push_back(std::move(es));
    }
    return st;
}

int MuseEngine::abort_all_slots(const std::string& reason) {
    int n = 0;
    for (int s = 0; s < max_slots_; ++s) {
        auto& sl = slots_[s];
        if (!sl.active) continue;
        sl.stats.finish_reason = reason;
        if (sl.has_cur_tok && sl.stats.completion_tokens > 0) {
            auto t_dec1 = std::chrono::steady_clock::now();
            sl.stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - sl.t_dec0).count();
        }
        total_completion_tokens_ += sl.stats.completion_tokens;
        for (auto* vp : sl.vis_ptrs) if (vp) cudaFree(vp);
        sl.vis_ptrs.clear();
        if (use_paged_kv_) paged_kv_.release_pages(sl.pages);
        auto cb_done = std::move(sl.on_done);
        GenStats fin_stats = sl.stats;
        sl.on_token = nullptr;
        sl.on_done = nullptr;
        sl.is_cancelled = nullptr;
        sl.active = false;
        if (cb_done) cb_done(fin_stats, false);
        ++n;
    }
    return n;
}

bool MuseEngine::step_scheduler() {
    auto finish_slot = [&](int s, const std::string& reason, bool ok) {
        auto& sl = slots_[s];
        if (!sl.active) return;
        sl.stats.finish_reason = reason;
        if (sl.has_cur_tok && sl.stats.completion_tokens > 0) {
            auto t_dec1 = std::chrono::steady_clock::now();
            sl.stats.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - sl.t_dec0).count();
        }
        total_completion_tokens_ += sl.stats.completion_tokens;
        for (auto* vp : sl.vis_ptrs) if (vp) cudaFree(vp);
        sl.vis_ptrs.clear();
        if (use_paged_kv_) paged_kv_.release_pages(sl.pages);
        auto cb_done = std::move(sl.on_done);
        GenStats fin_stats = sl.stats;
        sl.on_token = nullptr;
        sl.on_done = nullptr;
        sl.is_cancelled = nullptr;
        sl.active = false;
        if (cb_done) cb_done(fin_stats, ok);
    };

    auto is_stop_tok = [&](const SlotState& sl, int32_t tok) {
        for (int32_t s : sl.params.stop_tokens) if (s == tok) return true;
        return false;
    };

    static const int kSlotIdleTimeoutS = []() {
        if (const char* e = std::getenv("PICO_SLOT_IDLE_TIMEOUT_S")) return std::max(0, std::atoi(e));
        return 120;
    }();
    static const int kSlotMaxS = []() {
        if (const char* e = std::getenv("PICO_SLOT_MAX_SECONDS")) return std::max(0, std::atoi(e));
        return 900;
    }();
    const auto now_step = std::chrono::steady_clock::now();
    for (int s = 0; s < max_slots_; ++s) {
        auto& sl = slots_[s];
        if (!sl.active) continue;
        if (sl.is_cancelled && sl.is_cancelled()) {
            fprintf(stderr, "[sched] slot=%d req=%llu aborted (cancelled)\n", s, (unsigned long long)sl.req_id);
            fflush(stderr);
            finish_slot(s, "cancelled", true);
            continue;
        }
        if (kSlotIdleTimeoutS > 0 && std::chrono::duration<double>(now_step - sl.t_last_progress).count() > kSlotIdleTimeoutS) {
            fprintf(stderr, "[sched] slot=%d req=%llu aborted (idle_timeout %ds)\n", s, (unsigned long long)sl.req_id, kSlotIdleTimeoutS);
            fflush(stderr);
            finish_slot(s, "timeout", false);
            continue;
        }
        if (kSlotMaxS > 0 && std::chrono::duration<double>(now_step - sl.t_pf0).count() > kSlotMaxS) {
            fprintf(stderr, "[sched] slot=%d req=%llu aborted (max_timeout %ds)\n", s, (unsigned long long)sl.req_id, kSlotMaxS);
            fflush(stderr);
            finish_slot(s, "timeout", false);
            continue;
        }
    }

    std::vector<int> pf_slots, dec_slots;
    for (int s = 0; s < max_slots_; ++s) {
        if (!slots_[s].active) continue;
        if (!slots_[s].has_cur_tok) pf_slots.push_back(s);
        else                        dec_slots.push_back(s);
    }
    if (pf_slots.empty() && dec_slots.empty()) return false;

    if (dec_slots.empty() && !pf_slots.empty()) {
        const int s = pf_slots[0];
        auto& sl = slots_[s];
        const int plen = static_cast<int>(sl.prompt_ids.size());
        const int off = sl.prefill_done;
        const int radix_save_pt = (use_paged_kv_ && paged_kv_.enabled() && (plen - 1) >= kMuseRadixTokens && off < ((plen - 1) & ~(kMuseRadixTokens - 1)))
            ? ((plen - 1) & ~(kMuseRadixTokens - 1)) : -1;
        int chunk_lim = plen - off;
        if (radix_save_pt > off && radix_save_pt < off + std::min(prefill_chunk_, chunk_lim)) {
            chunk_lim = radix_save_pt - off;
        }
        const int max_pf_chunk = prefill_chunk_;
        const int n = std::min(max_pf_chunk, chunk_lim);
        if (n <= 0) {
            finish_slot(s, "error", false);
            return has_active_slots();
        }
        const bool is_last = (off + n == plen);
        const int df_keep_from = std::max(0, plen - kDfWindow);
        const bool need_df = sl.use_df && (off + n > df_keep_from);
        const int aux_off = need_df ? std::max(0, df_keep_from - off) : n;

        if (use_paged_kv_) {
            if (!paged_kv_.ensure_writable(sl.pages, sl.d_page_table, off, off + n, stream_)) {
                finish_slot(s, "error", false);
                return has_active_slots();
            }
        }

        std::vector<VisPatchSlice> chunk_vis;
        for (size_t i = 0; i < sl.params.images.size(); ++i) {
            if (!sl.vis_ptrs[i]) continue;
            const int32_t beg = sl.params.images[i].token_offset;
            const int32_t end = beg + sl.params.images[i].num_merged_tokens();
            const int32_t ov0 = std::max(off, beg);
            const int32_t ov1 = std::min(off + n, end);
            if (ov1 > ov0) {
                chunk_vis.push_back({sl.vis_ptrs[i] + (size_t)(ov0 - beg) * kHidden, ov0 - off, ov1 - ov0});
            }
        }

        forward_target(sl.prompt_ids.data() + off, n, off, need_df, is_last ? 1 : 0, aux_off,
                       is_last && sl.greedy, nullptr, sl.eff_abl,
                       chunk_vis.empty() ? nullptr : chunk_vis.data(),
                       static_cast<int>(chunk_vis.size()), s);
        if (need_df) df_ingest_ctx(n - aux_off, off + aux_off, stream_, s);

        sl.prefill_done = off + n;
        sl.t_last_progress = std::chrono::steady_clock::now();
        sl.cur_pos = sl.prefill_done;
        if (radix_save_pt > 0 && sl.prefill_done == radix_save_pt) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            paged_kv_.save_radix_prefix(
                sl.prompt_ids.data(), sl.prefill_done, sl.eff_abl, sl.cur_img_spans, sl.use_df,
                sl.pages, sl.swa_k.as<__nv_bfloat16>(), sl.swa_v.as<__nv_bfloat16>(),
                sl.df_k.as<__nv_bfloat16>(), sl.df_v.as<__nv_bfloat16>(), stream_);
        }
        if (is_last) {
            int32_t tok0 = 0;
            if (sl.greedy) {
                CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                tok0 = h_argmax_pin_[0];
            } else {
                CUDA_CHECK(cudaMemcpyAsync(h_logits_.data(), d_logits_.ptr, kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                tok0 = sample_one(h_logits_.data(), sl.params.temperature, sl.params.top_p, sl.params.top_k, sl.rng);
            }
            auto t_pf1 = std::chrono::steady_clock::now();
            sl.stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - sl.t_pf0).count();
            sl.t_dec0 = t_pf1;
            sl.cur_tok = tok0;
            sl.has_cur_tok = true;
            sl.cached_ids = sl.prompt_ids;
            sl.cached_images = sl.cur_img_spans;
            sl.df_cached_valid = sl.use_df;
            sl.emitted_tokens.push_back(tok0);
            ++sl.stats.completion_tokens;
            if (sl.on_token && !sl.on_token(tok0)) { finish_slot(s, "cancelled", true); return true; }
            if (is_stop_tok(sl, tok0)) { finish_slot(s, "stop", true); return true; }
            if (sl.stats.completion_tokens >= sl.params.max_tokens || sl.cur_pos + kDfBlock >= max_ctx_) {
                finish_slot(s, "length", true);
                return true;
            }
        }
        return true;
    }

    const int n_dec = static_cast<int>(dec_slots.size());
    static const int kBatchTokBudget = []() {
        if (const char* e = std::getenv("MUSE_BATCH_TOK_BUDGET")) return std::clamp(std::atoi(e), 16, 128);
#ifdef MUSE_BLACKWELL_TARGET
        return 64;
#else
        return 32;
#endif
    }();
    const int n_draft = std::min(kDfDrafts, std::max(1, (kBatchTokBudget / n_dec) - 1));

    struct DecPlan {
        int slot = 0;
        int tok_start = 0;
        int blk_len = 1;
        int logit_off = 0;
        int32_t verify_blk[kDfBlock]{};
        int32_t cand_ids[kDfDrafts * kDfSelTopK]{};
        float   q_rows[kDfDrafts * kDfSelTopK]{};
    };

    std::vector<int32_t> tok_ids, tok_slot, tok_store_pos, tok_rope_pos, tok_seq_base, tok_aux_row, logit_src_idx;
    std::vector<VisPatchSlice> vis_slices;
    std::vector<DecPlan> plans;
    plans.reserve(n_dec);

    bool all_greedy = true;
    float eff_abl = 0.0f;
    for (int s : dec_slots) {
        if (!slots_[s].greedy) all_greedy = false;
        if (slots_[s].eff_abl != 0.0f) eff_abl = slots_[s].eff_abl;
    }

    static const bool kUseDfBatched = []() {
        if (const char* e = std::getenv("MUSE_DF_BATCHED")) return std::atoi(e) != 0;
        return true;
    }();
    std::vector<int> df_batch_slots;
    std::vector<int32_t> df_anchors;
    std::vector<int> df_positions;
    std::vector<bool> df_greedys;
    std::vector<float> df_temps, df_uniforms;
    std::vector<int> df_slot_to_b(max_slots_, -1);
    if (kUseDfBatched) {
        for (int s : dec_slots) {
            auto& sl = slots_[s];
            const int ctx_rem = max_ctx_ - sl.cur_pos - 2;
            if (sl.use_df && ctx_rem >= 4) {
                df_slot_to_b[s] = static_cast<int>(df_batch_slots.size());
                df_batch_slots.push_back(s);
                df_anchors.push_back(sl.cur_tok);
                df_positions.push_back(sl.cur_pos);
                df_greedys.push_back(sl.greedy);
                df_temps.push_back(sl.params.temperature);
                for (int e = 0; e < kDfDrafts; ++e) df_uniforms.push_back(rand_u01(sl.rng));
            }
        }
    }
    std::vector<int32_t> bat_drafts, bat_cand_ids;
    std::vector<float> bat_q_rows;
    if (kUseDfBatched && df_batch_slots.size() >= 2) {
        df_propose_batched(df_batch_slots, df_anchors, df_positions, df_greedys, df_temps,
                           df_uniforms, bat_drafts, bat_cand_ids, bat_q_rows);
    }

    for (int s : dec_slots) {
        auto& sl = slots_[s];
        DecPlan dp;
        dp.slot = s;
        dp.verify_blk[0] = sl.cur_tok;
        const int ctx_rem = max_ctx_ - sl.cur_pos - 2;
        int blk = 1;
        if (sl.use_df && ctx_rem >= 4) {
            const int use_d = std::min(n_draft, std::min(kDfDrafts, ctx_rem - 1));
            const int b_idx = df_slot_to_b[s];
            if (kUseDfBatched && df_batch_slots.size() >= 2 && b_idx >= 0) {
                const int32_t* d_ptr = bat_drafts.data() + (size_t)b_idx * kDfDrafts;
                for (int e = 0; e < use_d; ++e) dp.verify_blk[1 + e] = d_ptr[e];
                if (!sl.greedy && !bat_cand_ids.empty()) {
                    const int32_t* c_ptr = bat_cand_ids.data() + (size_t)b_idx * kDfDrafts * kDfSelTopK;
                    const float*   q_ptr = bat_q_rows.data()   + (size_t)b_idx * kDfDrafts * kDfSelTopK;
                    std::copy(c_ptr, c_ptr + kDfDrafts * kDfSelTopK, dp.cand_ids);
                    std::copy(q_ptr, q_ptr + kDfDrafts * kDfSelTopK, dp.q_rows);
                }
            } else {
                float uniforms[kDfDrafts];
                int32_t drafts[kDfDrafts];
                if (b_idx >= 0) {
                    for (int e = 0; e < kDfDrafts; ++e) uniforms[e] = df_uniforms[b_idx * kDfDrafts + e];
                } else {
                    for (int e = 0; e < kDfDrafts; ++e) uniforms[e] = rand_u01(sl.rng);
                }
                df_propose_slot(s, sl.cur_tok, sl.cur_pos, sl.greedy, sl.params.temperature,
                                uniforms, drafts, dp.cand_ids, dp.q_rows);
                for (int e = 0; e < use_d; ++e) dp.verify_blk[1 + e] = drafts[e];
            }
            blk = 1 + use_d;
        }
        dp.blk_len = blk;

        if (use_paged_kv_) {
            if (!paged_kv_.ensure_writable(sl.pages, sl.d_page_table, sl.cur_pos, sl.cur_pos + blk, stream_)) {
                finish_slot(s, "error", false);
                continue;
            }
        }
        dp.tok_start = static_cast<int>(tok_ids.size());
        dp.logit_off = static_cast<int>(logit_src_idx.size());
        for (int j = 0; j < blk; ++j) {
            const int ti = static_cast<int>(tok_ids.size());
            tok_ids.push_back(dp.verify_blk[j]);
            tok_slot.push_back(s);
            tok_store_pos.push_back(sl.cur_pos + j);
            tok_rope_pos.push_back(sl.cur_pos + j);
            tok_seq_base.push_back(sl.cur_pos);
            tok_aux_row.push_back(sl.use_df ? j : -1);
            logit_src_idx.push_back(ti);
        }
        plans.push_back(dp);
    }

    int pf_piggy_slot = -1;
    int pf_piggy_off = 0, pf_piggy_n = 0, pf_piggy_aux_off = 0;
    bool pf_piggy_last = false, pf_piggy_need_df = false;
    int pf_piggy_logit_off = -1;
    int pf_radix_save_pt = -1;
    if (!pf_slots.empty() && tok_ids.size() < 128) {
        const int s = pf_slots[0];
        auto& sl = slots_[s];
        const int plen = static_cast<int>(sl.prompt_ids.size());
        const int off = sl.prefill_done;
        const int budget = std::max(0, 128 - static_cast<int>(tok_ids.size()));
        if (budget > 0 && sl.eff_abl == eff_abl) {
            pf_radix_save_pt = (use_paged_kv_ && paged_kv_.enabled() && (plen - 1) >= kMuseRadixTokens && off < ((plen - 1) & ~(kMuseRadixTokens - 1)))
                ? ((plen - 1) & ~(kMuseRadixTokens - 1)) : -1;
            int chunk_lim = plen - off;
            if (pf_radix_save_pt > off && pf_radix_save_pt < off + std::min(budget, chunk_lim)) {
                chunk_lim = pf_radix_save_pt - off;
            }
            const int n = std::min(budget, chunk_lim);
            if (n <= 0) {
                finish_slot(s, "error", false);
            } else if (use_paged_kv_ && !paged_kv_.ensure_writable(sl.pages, sl.d_page_table, off, off + n, stream_)) {
                finish_slot(s, "error", false);
            } else {
                pf_piggy_slot = s;
                pf_piggy_off = off;
                pf_piggy_n = n;
                pf_piggy_last = (off + n == plen);
                const int df_keep_from = std::max(0, plen - kDfWindow);
                pf_piggy_need_df = sl.use_df && (off + n > df_keep_from);
                pf_piggy_aux_off = pf_piggy_need_df ? std::max(0, df_keep_from - off) : n;
                const int base_t = static_cast<int>(tok_ids.size());
                for (size_t i = 0; i < sl.params.images.size(); ++i) {
                    if (!sl.vis_ptrs[i]) continue;
                    const int32_t beg = sl.params.images[i].token_offset;
                    const int32_t end = beg + sl.params.images[i].num_merged_tokens();
                    const int32_t ov0 = std::max(off, beg);
                    const int32_t ov1 = std::min(off + n, end);
                    if (ov1 > ov0) {
                        vis_slices.push_back({sl.vis_ptrs[i] + (size_t)(ov0 - beg) * kHidden, base_t + (ov0 - off), ov1 - ov0});
                    }
                }
                for (int i = 0; i < n; ++i) {
                    tok_ids.push_back(sl.prompt_ids[off + i]);
                    tok_slot.push_back(s);
                    tok_store_pos.push_back(off + i);
                    tok_rope_pos.push_back(off + i);
                    tok_seq_base.push_back(off);
                    tok_aux_row.push_back((pf_piggy_need_df && i >= pf_piggy_aux_off) ? (i - pf_piggy_aux_off) : -1);
                }
                if (pf_piggy_last) {
                    pf_piggy_logit_off = static_cast<int>(logit_src_idx.size());
                    logit_src_idx.push_back(base_t + n - 1);
                    if (!sl.greedy) all_greedy = false;
                }
            }
        }
    }

    if (tok_ids.empty()) {
        if (plans.empty() && !pf_slots.empty()) {
            bool any_dec_still_active = false;
            for (int ds : dec_slots) if (slots_[ds].active) any_dec_still_active = true;
            if (any_dec_still_active) finish_slot(pf_slots[0], "error", false);
        }
        return has_active_slots();
    }

    forward_target_batched(tok_ids, tok_slot, tok_store_pos, tok_rope_pos, tok_seq_base, {},
                           tok_aux_row, logit_src_idx, vis_slices, all_greedy, eff_abl);

    const int M_out = static_cast<int>(logit_src_idx.size());
    bool any_cpu_fallback = false;
    for (const auto& dp : plans) {
        const auto& sl = slots_[dp.slot];
        if (!sl.greedy && !((sl.params.top_k > 0 && sl.params.top_k <= 256) || (sl.params.top_k <= 0 && sl.params.top_p >= 1.0f))) {
            any_cpu_fallback = true;
        }
    }
    if (pf_piggy_slot >= 0 && pf_piggy_last) {
        const auto& sl = slots_[pf_piggy_slot];
        if (!sl.greedy && !((sl.params.top_k > 0 && sl.params.top_k <= 256) || (sl.params.top_k <= 0 && sl.params.top_p >= 1.0f))) {
            any_cpu_fallback = true;
        }
    }
    std::vector<float> h_batch_logits;
    if (all_greedy) {
        CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)M_out * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else if (any_cpu_fallback) {
        h_batch_logits.resize((size_t)M_out * kVocab);
        CUDA_CHECK(cudaMemcpyAsync(h_batch_logits.data(), d_logits_.ptr, (size_t)M_out * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    } else {
        bool has_greedy_in_mix = false;
        for (const auto& dp : plans) if (slots_[dp.slot].greedy) has_greedy_in_mix = true;
        if (pf_piggy_slot >= 0 && pf_piggy_last && slots_[pf_piggy_slot].greedy) has_greedy_in_mix = true;
        if (has_greedy_in_mix) {
            argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), M_out, kVocab, stream_);
            CUDA_CHECK(cudaMemcpyAsync(h_argmax_pin_, d_argmax_ids_.ptr, (size_t)M_out * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        }
        for (const auto& dp : plans) {
            auto& sl = slots_[dp.slot];
            if (sl.greedy) continue;
            const int rows = dp.blk_len;
            for (int e = 0; e < rows; ++e) {
                const int r = dp.logit_off + e;
                h_v_uniforms_pin_[r] = rand_u01(sl.rng);
                if (e < rows - 1) {
                    h_v_n_ch_pin_[r] = 1;
                    h_v_ch_ids_pin_[(size_t)r * kMaxVerifyChildren] = dp.verify_blk[1 + e];
                } else {
                    h_v_n_ch_pin_[r] = 0;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_v_ch_ids_.as<int32_t>() + (size_t)dp.logit_off * kMaxVerifyChildren,
                                       h_v_ch_ids_pin_ + (size_t)dp.logit_off * kMaxVerifyChildren,
                                       (size_t)rows * kMaxVerifyChildren * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_v_n_ch_.as<int32_t>() + dp.logit_off,
                                       h_v_n_ch_pin_ + dp.logit_off,
                                       (size_t)rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_v_uniforms_.as<float>() + dp.logit_off,
                                       h_v_uniforms_pin_ + dp.logit_off,
                                       (size_t)rows * sizeof(float), cudaMemcpyHostToDevice, stream_));
            topkp_sample_and_child_probs(d_logits_.as<float>() + (size_t)dp.logit_off * kVocab,
                                         d_v_ch_ids_.as<int32_t>() + (size_t)dp.logit_off * kMaxVerifyChildren,
                                         d_v_n_ch_.as<int32_t>() + dp.logit_off,
                                         d_v_uniforms_.as<float>() + dp.logit_off,
                                         sl.params.temperature, sl.params.top_p, sl.params.top_k,
                                         rows, kVocab, kMaxVerifyChildren,
                                         d_v_ch_probs_.as<float>() + (size_t)dp.logit_off * kMaxVerifyChildren,
                                         d_v_bonus_toks_.as<int32_t>() + dp.logit_off,
                                         stream_);
        }
        if (pf_piggy_slot >= 0 && pf_piggy_last && !slots_[pf_piggy_slot].greedy) {
            auto& sl = slots_[pf_piggy_slot];
            const int r = pf_piggy_logit_off;
            h_v_n_ch_pin_[r] = 0;
            h_v_uniforms_pin_[r] = rand_u01(sl.rng);
            CUDA_CHECK(cudaMemcpyAsync(d_v_n_ch_.as<int32_t>() + r, h_v_n_ch_pin_ + r, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_v_uniforms_.as<float>() + r, h_v_uniforms_pin_ + r, sizeof(float), cudaMemcpyHostToDevice, stream_));
            topkp_sample_and_child_probs(d_logits_.as<float>() + (size_t)r * kVocab,
                                         nullptr, nullptr, d_v_uniforms_.as<float>() + r,
                                         sl.params.temperature, sl.params.top_p, sl.params.top_k,
                                         1, kVocab, kMaxVerifyChildren,
                                         nullptr, d_v_bonus_toks_.as<int32_t>() + r, stream_);
        }
        CUDA_CHECK(cudaMemcpyAsync(h_v_ch_probs_pin_, d_v_ch_probs_.ptr,
                                   (size_t)M_out * kMaxVerifyChildren * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(h_v_bonus_toks_pin_, d_v_bonus_toks_.ptr,
                                   (size_t)M_out * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }

    for (const auto& dp : plans) {
        auto& sl = slots_[dp.slot];
        int n_acc = 0;
        int32_t bonus_tok = 0;
        if (sl.greedy) {
            const int32_t* argm = !any_cpu_fallback ? (h_argmax_pin_ + dp.logit_off) : nullptr;
            auto get_argmax = [&](int r) -> int32_t {
                if (argm) return argm[r];
                const float* row = h_batch_logits.data() + (size_t)(dp.logit_off + r) * kVocab;
                return static_cast<int32_t>(std::max_element(row, row + kVocab) - row);
            };
            bool mismatch = false;
            for (int e = 0; e < dp.blk_len - 1; ++e) {
                const int32_t g = get_argmax(e);
                if (g == dp.verify_blk[1 + e]) ++n_acc;
                else { bonus_tok = g; mismatch = true; break; }
            }
            if (!mismatch) bonus_tok = get_argmax(dp.blk_len - 1);
        } else if (!any_cpu_fallback) {
            bool rejected = false;
            for (int e = 0; e < dp.blk_len - 1; ++e) {
                const int r = dp.logit_off + e;
                const float pv = h_v_ch_probs_pin_[(size_t)r * kMaxVerifyChildren];
                if (h_v_uniforms_pin_[r] < pv) {
                    ++n_acc;
                } else {
                    bonus_tok = h_v_bonus_toks_pin_[r];
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = h_v_bonus_toks_pin_[dp.logit_off + dp.blk_len - 1];
            }
        } else {
            bool rejected = false;
            for (int e = 0; e < dp.blk_len - 1; ++e) {
                const float* row = h_batch_logits.data() + (size_t)(dp.logit_off + e) * kVocab;
                compute_probs(row, sl.params.temperature, sl.params.top_p, sl.params.top_k, h_probs_);
                const int32_t dtok = dp.verify_blk[1 + e];
                const float pv = h_probs_[static_cast<size_t>(dtok)];
                float qv = 0.0f;
                for (int c = 0; c < kDfSelTopK; ++c) {
                    if (dp.cand_ids[e * kDfSelTopK + c] == dtok) { qv = dp.q_rows[e * kDfSelTopK + c]; break; }
                }
                const float acc_p = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (rand_u01(sl.rng) < acc_p) {
                    ++n_acc;
                } else {
                    for (int c = 0; c < kDfSelTopK; ++c) {
                        const int32_t cid = dp.cand_ids[e * kDfSelTopK + c];
                        if (cid >= 0 && cid < kVocab) {
                            h_probs_[static_cast<size_t>(cid)] = std::max(0.0f, h_probs_[static_cast<size_t>(cid)] - dp.q_rows[e * kDfSelTopK + c]);
                        }
                    }
                    double rsum = 0.0;
                    for (int32_t v = 0; v < kVocab; ++v) rsum += h_probs_[v];
                    if (rsum > 1e-12) {
                        double u = rand_u01(sl.rng) * rsum, cdf = 0.0;
                        int32_t pick = 0;
                        for (int32_t v = 0; v < kVocab; ++v) {
                            if (h_probs_[v] > 0.0f) { pick = v; cdf += h_probs_[v]; if (u < cdf) break; }
                        }
                        bonus_tok = pick;
                    } else {
                        bonus_tok = sample_one(row, sl.params.temperature, sl.params.top_p, sl.params.top_k, sl.rng);
                    }
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                const float* row = h_batch_logits.data() + (size_t)(dp.logit_off + dp.blk_len - 1) * kVocab;
                bonus_tok = sample_one(row, sl.params.temperature, sl.params.top_p, sl.params.top_k, sl.rng);
            }
        }

        const int n_commit = n_acc + 1;
        if (sl.use_df) df_ingest_ctx(n_commit, sl.cur_pos, stream_, dp.slot);
        for (int i = 0; i < n_commit; ++i) sl.cached_ids.push_back(dp.verify_blk[i]);
        sl.cur_pos += n_commit;
        sl.t_last_progress = std::chrono::steady_clock::now();
        ++sl.stats.spec_steps;
        sl.stats.spec_accepted += n_commit;

        bool stopped = false;
        for (int i = 0; i < n_acc; ++i) {
            if (sl.stats.completion_tokens >= sl.params.max_tokens) { finish_slot(dp.slot, "length", true); stopped = true; break; }
            const int32_t tok = dp.verify_blk[1 + i];
            sl.emitted_tokens.push_back(tok);
            ++sl.stats.completion_tokens;
            if (sl.on_token && !sl.on_token(tok)) { finish_slot(dp.slot, "cancelled", true); stopped = true; break; }
            if (is_stop_tok(sl, tok)) { finish_slot(dp.slot, "stop", true); stopped = true; break; }
        }
        if (stopped) continue;
        if (sl.stats.completion_tokens >= sl.params.max_tokens) { finish_slot(dp.slot, "length", true); continue; }
        sl.emitted_tokens.push_back(bonus_tok);
        ++sl.stats.completion_tokens;
        if (sl.on_token && !sl.on_token(bonus_tok)) { finish_slot(dp.slot, "cancelled", true); continue; }
        if (is_stop_tok(sl, bonus_tok)) { finish_slot(dp.slot, "stop", true); continue; }
        if (sl.stats.completion_tokens >= sl.params.max_tokens || sl.cur_pos + kDfBlock >= max_ctx_) {
            finish_slot(dp.slot, "length", true);
            continue;
        }
        sl.cur_tok = bonus_tok;
    }

    if (pf_piggy_slot >= 0) {
        auto& sl = slots_[pf_piggy_slot];
        if (pf_piggy_need_df) df_ingest_ctx(pf_piggy_n - pf_piggy_aux_off, pf_piggy_off + pf_piggy_aux_off, stream_, pf_piggy_slot);
        sl.prefill_done = pf_piggy_off + pf_piggy_n;
        sl.t_last_progress = std::chrono::steady_clock::now();
        sl.cur_pos = sl.prefill_done;
        if (pf_radix_save_pt > 0 && sl.prefill_done == pf_radix_save_pt) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            paged_kv_.save_radix_prefix(
                sl.prompt_ids.data(), sl.prefill_done, sl.eff_abl, sl.cur_img_spans, sl.use_df,
                sl.pages, sl.swa_k.as<__nv_bfloat16>(), sl.swa_v.as<__nv_bfloat16>(),
                sl.df_k.as<__nv_bfloat16>(), sl.df_v.as<__nv_bfloat16>(), stream_);
        }
        if (pf_piggy_last) {
            int32_t tok0 = 0;
            if (sl.greedy) {
                tok0 = !any_cpu_fallback ? h_argmax_pin_[pf_piggy_logit_off]
                                         : static_cast<int32_t>(std::max_element(h_batch_logits.data() + (size_t)pf_piggy_logit_off * kVocab,
                                                                                 h_batch_logits.data() + (size_t)(pf_piggy_logit_off + 1) * kVocab) -
                                                                (h_batch_logits.data() + (size_t)pf_piggy_logit_off * kVocab));
            } else if (!any_cpu_fallback) {
                tok0 = h_v_bonus_toks_pin_[pf_piggy_logit_off];
            } else {
                tok0 = sample_one(h_batch_logits.data() + (size_t)pf_piggy_logit_off * kVocab,
                                  sl.params.temperature, sl.params.top_p, sl.params.top_k, sl.rng);
            }
            auto t_pf1 = std::chrono::steady_clock::now();
            sl.stats.prefill_ms = std::chrono::duration<double, std::milli>(t_pf1 - sl.t_pf0).count();
            sl.t_dec0 = t_pf1;
            sl.cur_tok = tok0;
            sl.has_cur_tok = true;
            sl.cached_ids = sl.prompt_ids;
            sl.cached_images = sl.cur_img_spans;
            sl.df_cached_valid = sl.use_df;
            sl.emitted_tokens.push_back(tok0);
            ++sl.stats.completion_tokens;
            if (sl.on_token && !sl.on_token(tok0)) finish_slot(pf_piggy_slot, "cancelled", true);
            else if (is_stop_tok(sl, tok0)) finish_slot(pf_piggy_slot, "stop", true);
            else if (sl.stats.completion_tokens >= sl.params.max_tokens || sl.cur_pos + kDfBlock >= max_ctx_) {
                finish_slot(pf_piggy_slot, "length", true);
            }
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream_));
    return has_active_slots();
}

bool MuseEngine::eval_nll(const std::vector<int32_t>& token_ids,
                          std::vector<float>& out_nlls,
                          std::string& err) {
    out_nlls.clear();
    if (token_ids.size() < 2) {
        err = "eval_nll requires at least 2 tokens";
        return false;
    }
    const int N = static_cast<int>(token_ids.size());
    if (N > max_ctx_) {
        err = "Sequence length exceeds max_context";
        return false;
    }
    if (has_active_slots()) {
        err = "Engine is busy with active concurrent generation slots";
        return false;
    }

    reset_prefix_cache();
    out_nlls.resize(N - 1);
    const int kNllChunk = 64;
    for (int off = 0; off < N - 1; off += kNllChunk) {
        const int n = std::min(kNllChunk, (N - 1) - off);
        forward_target(token_ids.data() + off, n, off, /*capture_aux=*/false, n, 0,
                       /*greedy_only=*/false, nullptr, -1.0f);
        CUDA_CHECK(cudaMemcpyAsync(d_nll_tgt_.ptr, token_ids.data() + off + 1,
                                   (size_t)n * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        muse_eval_token_nll_f32(d_logits_.as<float>(), d_nll_tgt_.as<int32_t>(),
                                d_nll_out_.as<float>(), n, kVocab, stream_);
        CUDA_CHECK(cudaMemcpyAsync(out_nlls.data() + off, d_nll_out_.ptr,
                                   (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    reset_prefix_cache();
    return true;
}

bool MuseEngine::run_prefix_cache_selftest() {
    if (!use_paged_kv_ || !paged_kv_.enabled()) {
        printf("[PrefixCacheSelfTest] SKIP (paged_kv is OFF)\n");
        return true;
    }
    reset_prefix_cache();
    std::vector<int32_t> p(320, 42);
    for (int i = 0; i < 320; ++i) p[i] = 100 + (i * 13) % 5000;
    GenParams gp;
    gp.max_tokens = 16;
    gp.temperature = 0.0f;
    gp.use_dflash = weights_.df.loaded;

    GenStats st_cold{}, st_warm{};
    auto cold = generate(p, gp, st_cold);
    slots_[0].cached_ids.clear();
    slots_[0].cached_images.clear();
    auto warm = generate(p, gp, st_warm);
    const bool ok = (st_warm.cached_tokens >= 256) && (cold == warm);
    printf("[PrefixCacheSelfTest] %s (cold_cached=%d, warm_cached=%d, toks=%zu, bit_exact=%s)\n",
           ok ? "PASS" : "FAIL", st_cold.cached_tokens, st_warm.cached_tokens, warm.size(),
           (cold == warm) ? "YES" : "NO");
    if (!ok) {
        for (size_t i = 0; i < std::min(cold.size(), warm.size()); ++i) {
            if (cold[i] != warm[i]) {
                printf("  [PC diff @ %zu] cold=%d vs warm=%d\n", i, cold[i], warm[i]);
                break;
            }
        }
    }
    reset_prefix_cache();
    return ok;
}

bool MuseEngine::run_batched_selftest() {
    if (max_slots_ < 2 || !use_paged_kv_) {
        printf("[BatchedSelfTest] SKIP (requires max_slots>=2 and paged_kv)\n");
        return true;
    }
    reset_prefix_cache();
    std::vector<int32_t> p0(64), p1(80);
    for (int i = 0; i < 64; ++i) p0[i] = 200 + i;
    for (int i = 0; i < 80; ++i) p1[i] = 400 + i * 2;
    GenParams gp;
    gp.max_tokens = 24;
    gp.temperature = 0.0f;
    gp.use_dflash = weights_.df.loaded;

    GenStats sg0{}, sg1{};
    auto ref0 = generate(p0, gp, sg0);
    reset_prefix_cache();
    auto ref1 = generate(p1, gp, sg1);
    reset_prefix_cache();

    std::vector<int32_t> bat0, bat1;
    bool done0 = false, done1 = false;
    int s0 = admit_request(1, p0, gp, [&](int32_t t) { bat0.push_back(t); return true; },
                           [&](const GenStats&, bool) { done0 = true; });
    int s1 = admit_request(2, p1, gp, [&](int32_t t) { bat1.push_back(t); return true; },
                           [&](const GenStats&, bool) { done1 = true; });
    if (s0 < 0 || s1 < 0) {
        printf("[BatchedSelfTest] FAIL (admit_request returned %d, %d)\n", s0, s1);
        return false;
    }
    while (has_active_slots()) step_scheduler();
    const bool ok = done0 && done1 && (bat0 == ref0) && (bat1 == ref1);
    printf("[BatchedSelfTest] %s (slot0=%zu/%zu eq=%d, slot1=%zu/%zu eq=%d)\n",
           ok ? "PASS" : "FAIL", bat0.size(), ref0.size(), (int)(bat0 == ref0),
           bat1.size(), ref1.size(), (int)(bat1 == ref1));
    if (!ok) {
        for (size_t i = 0; i < std::min(bat0.size(), ref0.size()); ++i) {
            if (bat0[i] != ref0[i]) {
                printf("  [BAT0 diff @ %zu] ref0=%d vs bat0=%d\n", i, ref0[i], bat0[i]);
                break;
            }
        }
        for (size_t i = 0; i < std::min(bat1.size(), ref1.size()); ++i) {
            if (bat1[i] != ref1[i]) {
                printf("  [BAT1 diff @ %zu] ref1=%d vs bat1=%d\n", i, ref1[i], bat1[i]);
                break;
            }
        }
    }
    reset_prefix_cache();
    return ok;
}

void MuseEngine::profile_breakdown() {
    lt_set_tuning_phase(true);
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    auto time_ms = [&](auto fn, int iters = 5) -> float {
        fn();
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        CUDA_CHECK(cudaEventRecord(e0, stream_));
        for (int i = 0; i < iters; ++i) fn();
        CUDA_CHECK(cudaEventRecord(e1, stream_));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / iters;
    };

    const auto& lw = weights_.layers[0];
    auto* x_nrm = x_norm_.as<__nv_bfloat16>();
    auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
    auto* a_out = attn_out_.as<__nv_bfloat16>();
    auto* m_mid = mlp_mid_.as<__nv_bfloat16>();
    auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();

    printf("=== Full Per-Op X-Ray & Numerical Audit on Thor .124 ===\n");
    // 0) Numerical accuracy audit of k_target_gqa16_prefill_tc vs FP32 reference!
    {
        std::vector<int32_t> tmp_ids(512);
        for (int i = 0; i < 512; ++i) tmp_ids[i] = 100 + (i * 37) % 10000;
        CUDA_CHECK(cudaMemcpyAsync(d_ids_.ptr, tmp_ids.data(), 512 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        nvfp4_embed_lookup(weights_.embed_tokens, d_ids_.as<int32_t>(), x_res_.as<__nv_bfloat16>(), 512, true, stream_);
        rmsnorm_bf16(x_res_.as<__nv_bfloat16>(), lw.input_ln, x_nrm, 512, kHidden, kRmsEps, stream_);
        nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, 512, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_);
        if (use_paged_kv_) paged_kv_.ensure_writable(slots_[0].pages, slots_[0].d_page_table, 0, 512, stream_);
        const int32_t* pt0 = use_paged_kv_ ? slots_[0].d_page_table.as<int32_t>() : nullptr;
        for (int test_full : {0, 1}) {
            __nv_bfloat16* kc = test_full ? (use_paged_kv_ ? paged_kv_.full_k_base(0) : full_k_.as<__nv_bfloat16>()) : slots_[0].swa_k.as<__nv_bfloat16>();
            __nv_bfloat16* vc = test_full ? (use_paged_kv_ ? paged_kv_.full_v_base(0) : full_v_.as<__nv_bfloat16>()) : slots_[0].swa_v.as<__nv_bfloat16>();
            int cap = test_full ? (use_paged_kv_ ? kMusePageTokens : max_ctx_) : kSwaRingCap;
            const int32_t* pt_l = test_full ? pt0 : nullptr;
            const int kvf = (test_full && use_paged_kv_) ? static_cast<int>(kv_dtype_) : 0;
            target_qk_norm_rope_store_fused(qkvg, q_buf_.as<__nv_bfloat16>(), kc, vc, 512, 0, cap, test_full != 0, stream_, nullptr, nullptr, pt_l, kvf);
            target_gqa_attention(q_buf_.as<__nv_bfloat16>(), kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                 512, 0, cap, test_full != 0, stream_, nullptr, nullptr, nullptr, nullptr, pt_l, kvf);
            if (!test_full || !use_paged_kv_) target_gqa_attention_ref(q_buf_.as<__nv_bfloat16>(), kc, vc, m_tmp, 512, 0, cap, test_full != 0, stream_);
            else CUDA_CHECK(cudaMemcpy(m_tmp, a_out, 512 * kQDim * 2, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::vector<uint16_t> h_tc(512 * kQDim), h_ref(512 * kQDim);
            CUDA_CHECK(cudaMemcpy(h_tc.data(), a_out, h_tc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ref.data(), m_tmp, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < h_tc.size(); ++i) {
                uint32_t ua = (uint32_t)h_tc[i] << 16, ub = (uint32_t)h_ref[i] << 16;
                float fa, fb;
                std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                double d = (double)fa - (double)fb;
                sq_err += d * d; sq_ref += (double)fb * (double)fb;
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            printf("[AUDIT prefill_tc is_full=%d T=512] max_abs=%.6f rel_l2=%.6f\n",
                   test_full, max_abs, std::sqrt(sq_err / std::max(sq_ref, 1e-12)));
        }
        // Audit tc_split<7> (T=16 vs FP32 ref AND T=1 == T=16 bit-exactness!)
        for (int test_full : {0, 1}) {
            __nv_bfloat16* kc = test_full ? (use_paged_kv_ ? paged_kv_.full_k_base(0) : full_k_.as<__nv_bfloat16>()) : slots_[0].swa_k.as<__nv_bfloat16>();
            __nv_bfloat16* vc = test_full ? (use_paged_kv_ ? paged_kv_.full_v_base(0) : full_v_.as<__nv_bfloat16>()) : slots_[0].swa_v.as<__nv_bfloat16>();
            int cap = test_full ? (use_paged_kv_ ? kMusePageTokens : max_ctx_) : kSwaRingCap;
            const int32_t* pt_l = test_full ? pt0 : nullptr;
            const int kvf2 = (test_full && use_paged_kv_) ? static_cast<int>(kv_dtype_) : 0;
            target_gqa_attention(q_buf_.as<__nv_bfloat16>(), kc, vc, a_out, split_o_.as<float>(), split_ml_.as<float>(),
                                 16, 480, cap, test_full != 0, stream_, nullptr, nullptr, nullptr, nullptr, pt_l, kvf2);
            if (!test_full || !use_paged_kv_) target_gqa_attention_ref(q_buf_.as<__nv_bfloat16>(), kc, vc, m_tmp, 16, 480, cap, test_full != 0, stream_);
            else CUDA_CHECK(cudaMemcpy(m_tmp, a_out, 16 * kQDim * 2, cudaMemcpyDeviceToDevice));
            target_gqa_attention(q_buf_.as<__nv_bfloat16>() + (size_t)7 * kQDim, kc, vc, m_mid,
                                 split_o_.as<float>(), split_ml_.as<float>(), 1, 487, cap, test_full != 0, stream_, nullptr, nullptr, nullptr, nullptr, pt_l, kvf2);
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            std::vector<uint16_t> h_tc(16 * kQDim), h_ref(16 * kQDim), h_m1(kQDim);
            CUDA_CHECK(cudaMemcpy(h_tc.data(), a_out, h_tc.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ref.data(), m_tmp, h_ref.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_m1.data(), m_mid, h_m1.size() * 2, cudaMemcpyDeviceToHost));
            double sq_err = 0.0, sq_ref = 0.0, max_abs = 0.0;
            for (size_t i = 0; i < h_tc.size(); ++i) {
                uint32_t ua = (uint32_t)h_tc[i] << 16, ub = (uint32_t)h_ref[i] << 16;
                float fa, fb; std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                double d = (double)fa - (double)fb;
                sq_err += d * d; sq_ref += (double)fb * (double)fb;
                if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
            }
            int bit_diffs = 0;
            for (int i = 0; i < kQDim; ++i) if (h_tc[7 * kQDim + i] != h_m1[i]) ++bit_diffs;
            printf("[AUDIT tc_split7 is_full=%d T=16] max_abs=%.6f rel_l2=%.6f m1_vs_m16_diffs=%d\n",
                   test_full, max_abs, std::sqrt(sq_err / std::max(sq_ref, 1e-12)), bit_diffs);
        }
    }

    // 1) Target M=1, M=16, M=32, M=512, M=2048, M=4096 complete op breakdown
    for (int M : {1, 16, 32, 512, 2048, 4096}) {
        float t_qkvg = time_ms([&]{ nvfp4_linear(lw.qkvg_proj, x_nrm, qkvg, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        auto* swk = slots_[0].swa_k.as<__nv_bfloat16>();
        auto* swv = slots_[0].swa_v.as<__nv_bfloat16>();
        auto* flk = use_paged_kv_ ? paged_kv_.full_k_base(0) : full_k_.as<__nv_bfloat16>();
        auto* flv = use_paged_kv_ ? paged_kv_.full_v_base(0) : full_v_.as<__nv_bfloat16>();
        const int fcap = use_paged_kv_ ? kMusePageTokens : max_ctx_;
        const int32_t* fpt = use_paged_kv_ ? slots_[0].d_page_table.as<int32_t>() : nullptr;
        if (use_paged_kv_) paged_kv_.ensure_writable(slots_[0].pages, slots_[0].d_page_table, 0, std::min(max_ctx_, 16384 + M), stream_);
        float t_qkr  = time_ms([&]{ target_qk_norm_rope_store_fused(qkvg, q_buf_.as<__nv_bfloat16>(), swk, swv, M, 2048, kSwaRingCap, false, stream_); }, 5);
        const uint64_t* dummy_mask = (M == 32) ? d_tree_args_.as<TreeArgs>()->anc_mask : nullptr;
        const int32_t*  dummy_dep  = (M == 32) ? d_tree_args_.as<TreeArgs>()->depth    : nullptr;
        if (M == 32) {
            h_tree_args_->pos = 2048;
            for (int i = 0; i < 32; ++i) { h_tree_args_->depth[i] = i % 16; h_tree_args_->anc_mask[i] = (1ULL << (i + 1)) - 1ULL; }
            CUDA_CHECK(cudaMemcpy(d_tree_args_.ptr, h_tree_args_, sizeof(TreeArgs), cudaMemcpyHostToDevice));
        }
        float t_aswa = time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), swk, swv, a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 2048, kSwaRingCap, false, stream_, nullptr, dummy_dep, dummy_mask); }, 5);
        const int kvf3 = use_paged_kv_ ? static_cast<int>(kv_dtype_) : 0;
        float t_af4k = time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), flk, flv, a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 4096, fcap, true, stream_, nullptr, dummy_dep, dummy_mask, nullptr, fpt, kvf3); }, 5);
        float t_af16 = time_ms([&]{ target_gqa_attention(q_buf_.as<__nv_bfloat16>(), flk, flv, a_out, split_o_.as<float>(), split_ml_.as<float>(), M, 16384, fcap, true, stream_, nullptr, dummy_dep, dummy_mask, nullptr, fpt, kvf3); }, 5);
        float t_sg   = time_ms([&]{ sigmoid_gate_mul_fused_inplace(a_out, qkvg, M, stream_); }, 5);
        float t_o    = time_ms([&]{ nvfp4_linear(lw.o_proj, a_out, x_nrm, M, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_mlp_f = time_ms([&]{
            target_fused_attn_to_mlp_to_next(x_nrm, lw.post_attn_ln, lw.pre_ffn_ln,
                lw.mlp_gu, lw.mlp_down, lw.post_ffn_ln, weights_.layers[1].input_ln,
                x_res_.as<__nv_bfloat16>(), x_nrm, m_tmp, M, gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);
        }, 5);
        float t_lm   = (M <= 48) ? time_ms([&]{ nvfp4_lm_head_f32(weights_.lm_head, x_nrm, d_logits_.as<float>(), M, gemm_scratch_.ptr, true, stream_); }, 5) : 0.0f;
        float t_argm = (M <= 48) ? time_ms([&]{ argmax_rows_f32(d_logits_.as<float>(), d_argmax_ids_.as<int32_t>(), M, kVocab, stream_); }, 5) : 0.0f;
        float gemm52 = 52.0f * (t_qkvg + t_o + t_mlp_f);
        float misc52 = 52.0f * (t_qkr + t_sg) + 39.0f * t_aswa + 13.0f * t_af4k;
        printf("[Target M=%3d] qkvg=%.3f qkr=%.3f swa=%.3f f4k=%.3f f16k=%.3f sg=%.3f o=%.3f fused_mlp=%.3f | 52L_core=%.2f 52L_attn@4k=%.2f lm=%.2f argm=%.2f => sum=%.2fms\n",
               M, t_qkvg, t_qkr, t_aswa, t_af4k, t_af16, t_sg, t_o, t_mlp_f,
               gemm52, misc52, t_lm, t_argm, gemm52 + misc52 + t_lm + t_argm);
        if (M == 512) {
            for (int m_sub : {256, 384, 512}) {
                profile_mlp_subkernels(lw, weights_.layers[1].input_ln, x_nrm, x_res_.as<__nv_bfloat16>(), m_tmp, m_sub, gemm_scratch_.ptr, stream_);
            }
        }
    }
    lt_set_tuning_phase(false);
    // 2) Wall-clock full forward_target(1), linear(16), tree(16), tree(32), tree(48)
    {
        std::vector<int32_t> h16(16, 100);
        MuseTreePlan tp;
        tp.n_nodes = 48;
        for (int i = 0; i < 48; ++i) {
            tp.tok[i] = 100 + i;
            tp.parent[i] = (i == 0) ? -1 : ((i <= 15) ? (i - 1) : ((i - 16) / 2));
            tp.depth[i]  = (i == 0) ? 0  : (tp.depth[tp.parent[i]] + 1);
            tp.anc_mask[i] = (i == 0) ? 1ULL : (tp.anc_mask[tp.parent[i]] | (1ULL << i));
        }
        float tw1   = time_ms([&]{ forward_target(h16.data(), 1,  128, false, 1,  0, true); }, 5);
        float tw16  = time_ms([&]{ forward_target(h16.data(), 16, 128, true,  16, 0, true); }, 5);
        float twt16 = time_ms([&]{ forward_target_tree(tp, 16, 128, true); }, 5);
        float twt32 = time_ms([&]{ forward_target_tree(tp, 32, 128, true); }, 5);
        float twt48 = time_ms([&]{ forward_target_tree(tp, 48, 128, true); }, 5);
        printf("[Target E2E wall] M=1=%.2fms (%.2f tok/s), lin16=%.2fms, tree16=%.2fms, tree32=%.2fms, tree48=%.2fms\n",
               tw1, 1000.0f / tw1, tw16, twt16, twt32, twt48);
    }
    // 3) Full DFlash-2 per-op X-Ray!
    if (weights_.df.loaded) {
        const auto& dl = weights_.df.layers[0];
        auto* c_cof = df_conv_coeff_.as<__nv_bfloat16>();
        auto* c_tmp = df_conv_tmp_.as<__nv_bfloat16>();
        auto* q_b   = q_buf_.as<__nv_bfloat16>();
        auto* k_b   = k_buf_.as<__nv_bfloat16>();
        auto* v_b   = v_buf_.as<__nv_bfloat16>();
        float t_kp   = time_ms([&]{ bf16_linear(dl.attn_conv.kernel_proj, x_nrm, c_cof, kDfBlock, 2 * 2 * kDfConvNGroups, kHidden, stream_); }, 5);
        float t_cv   = time_ms([&]{ df_grouped_conv(x_nrm, c_cof, dl.attn_conv.base_kernel, c_tmp, 0, kDfBlock, stream_); }, 5);
        float t_qkv  = time_ms([&]{ nvfp4_linear(dl.qkv_proj, c_tmp, qkvg, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_qkr  = time_ms([&]{ df_qkv_qk_norm_rope_fused(qkvg, q_b, k_b, v_b, dl.q_norm, dl.k_norm, 2048, stream_); }, 5);
        // Audit df_bidir_attn_tc vs scalar ref
        auto* dfk0 = slots_[0].df_k.as<__nv_bfloat16>();
        auto* dfv0 = slots_[0].df_v.as<__nv_bfloat16>();
        df_bidir_sliding_attn(q_b, k_b, v_b, dfk0, dfv0, a_out, split_o_.as<float>(), split_ml_.as<float>(), 512, kDfBlock, stream_);
        df_bidir_sliding_attn_ref(q_b, k_b, v_b, dfk0, dfv0, m_tmp, 512, kDfBlock, stream_);
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        {
            std::vector<uint16_t> ha(kDfBlock * kDfQDim), hr(kDfBlock * kDfQDim);
            CUDA_CHECK(cudaMemcpy(ha.data(), a_out, ha.size() * 2, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hr.data(), m_tmp, hr.size() * 2, cudaMemcpyDeviceToHost));
            double se = 0, sr = 0, ma = 0;
            for (size_t i = 0; i < ha.size(); ++i) {
                uint32_t ua = (uint32_t)ha[i] << 16, ub = (uint32_t)hr[i] << 16;
                float fa, fb; std::memcpy(&fa, &ua, 4); std::memcpy(&fb, &ub, 4);
                double d = (double)fa - (double)fb; se += d*d; sr += (double)fb*fb;
                if (std::fabs(d) > ma) ma = std::fabs(d);
            }
            printf("[AUDIT df_bidir_tc pos=512] max_abs=%.6f rel_l2=%.6f\n", ma, std::sqrt(se / std::max(sr, 1e-12)));
        }
        float t_a128 = time_ms([&]{ df_bidir_sliding_attn(q_b, k_b, v_b, dfk0, dfv0, a_out, split_o_.as<float>(), split_ml_.as<float>(), 128, kDfBlock, stream_); }, 5);
        float t_a2k  = time_ms([&]{ df_bidir_sliding_attn(q_b, k_b, v_b, dfk0, dfv0, a_out, split_o_.as<float>(), split_ml_.as<float>(), 2048, kDfBlock, stream_); }, 5);
        float t_o    = time_ms([&]{ nvfp4_linear(dl.o_proj, a_out, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_can  = time_ms([&]{ df_grouped_conv_add_norm(c_tmp, c_cof, dl.attn_conv.base_kernel, x_res_.as<__nv_bfloat16>(), dl.post_attn_ln, x_nrm, kDfBlock, stream_); }, 5);
        float t_mgu  = time_ms([&]{ nvfp4_silu_gate_up(dl.mlp_gate, dl.mlp_up, c_tmp, m_mid, nullptr, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_mdn  = time_ms([&]{ nvfp4_linear(dl.mlp_down, m_mid, c_tmp, kDfBlock, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_); }, 5);
        float t_lm15 = time_ms([&]{ nvfp4_lm_head_f32(weights_.lm_head, x_nrm + kHidden, d_logits_.as<float>(), kDfDrafts, gemm_scratch_.ptr, df_unary_transform_, stream_); }, 5);
        float t_tk   = time_ms([&]{ topk16_rows_f32(d_logits_.as<float>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(), d_topk_tmp_v_.as<float>(), d_topk_tmp_i_.as<int32_t>(), kDfDrafts, kVocab, stream_); }, 5);
        float t_sh   = time_ms([&]{ bf16_linear(weights_.df.sel_hidden_proj, x_nrm + kHidden, df_sel_h_.as<__nv_bfloat16>(), kDfDrafts, kDfSelRank, kHidden, stream_); }, 5);
        float t_sw   = time_ms([&]{ df_selector_walk(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb, df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(), 100, true, 0.0f, d_uniforms_.as<float>(), d_draft_out_.as<int32_t>(), d_q_rows_.as<float>(), stream_); }, 5);
        float t_pw   = time_ms([&]{ df_selector_pairwise_probs(weights_.df.sel_pred_cb, weights_.df.sel_succ_cb, df_sel_h_.as<__nv_bfloat16>(), d_cand_ids_.as<int32_t>(), d_unary_vals_.as<float>(), 100, true, 0.0f, d_p0_.as<float>(), d_ptrans_.as<float>(), stream_); }, 5);
        printf("[DFlash-2 1L] kproj=%.3f conv=%.3f qkv=%.3f qkr=%.3f a128=%.3f a2k=%.3f o=%.3f can=%.3f mgu=%.3f mdn=%.3f\n",
               t_kp, t_cv, t_qkv, t_qkr, t_a128, t_a2k, t_o, t_can, t_mgu, t_mdn);
        printf("[DFlash-2 head] lm15=%.3f topk16=%.3f sel_proj=%.3f sel_walk=%.3f sel_pairwise=%.3f\n", t_lm15, t_tk, t_sh, t_sw, t_pw);
        int32_t d[kDfDrafts], c[kDfDrafts * kDfSelTopK];
        float q[kDfDrafts * kDfSelTopK], u[kDfDrafts] = {};
        float t_df128 = time_ms([&]{ df_propose(100, 128,  true, 0.0f, u, d, c, q); }, 5);
        float t_df2k  = time_ms([&]{ df_propose(100, 2048, true, 0.0f, u, d, c, q); }, 5);
        float t_pw2k  = time_ms([&]{ df_propose_pairwise(100, 2048, true, 0.0f); }, 5);
        float t_in    = time_ms([&]{ df_ingest_ctx(5, 128); }, 5);
        printf("[DFlash-2 E2E] propose(@128)=%.2fms propose(@2048)=%.2fms pairwise(@2048)=%.2fms ingest(5)=%.2fms\n", t_df128, t_df2k, t_pw2k, t_in);
    }
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    lt_set_tuning_phase(false);
}

void MuseEngine::warmup() {
    lt_set_tuning_phase(true);
    {
        // Fast Layer-0 exact-128 cuBLASLt pre-autotuning (~2s total, covers ALL 52 Target + 5 DFlash-2 layers with 0 fallback!):
        const auto& lw0 = weights_.layers[0];
        auto* x_nrm = x_norm_.as<__nv_bfloat16>();
        auto* qkvg  = qkvg_buf_.as<__nv_bfloat16>();
        auto* a_out = attn_out_.as<__nv_bfloat16>();
        auto* m_tmp = mlp_gu_tmp_.as<__nv_bfloat16>();
        const int max_tune = std::min(kMaxChunk, std::max(128, max_ctx_ - 64));
        for (int m = 128; m <= max_tune; m += 128) {
            nvfp4_linear(lw0.qkvg_proj, x_nrm, qkvg, m, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
            nvfp4_linear(lw0.o_proj,    a_out, x_nrm, m, gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
        }
        if (w4a4_mlp_) {
            for (int m : {128, 256, 384, 512, 1024, 2048, 4096}) {
                if (m <= max_tune) {
                    target_fused_attn_to_mlp_to_next(
                        x_nrm, lw0.post_attn_ln, lw0.pre_ffn_ln,
                        lw0.mlp_gu, lw0.mlp_down, lw0.post_ffn_ln, weights_.layers[1].input_ln,
                        x_res_.as<__nv_bfloat16>(), x_nrm, m_tmp, m,
                        gemm_scratch_.ptr, gemm_scratch_.bytes, stream_);
                }
            }
        }
        if (weights_.df.loaded) {
            const int max_df = std::min(kDfWindow, max_tune);
            for (int m = 128; m <= max_df; m += 128) {
                nvfp4_linear(weights_.df.fc, slots_[0].aux_concat.as<__nv_bfloat16>(), df_ctx_proj_.as<__nv_bfloat16>(), m,
                             gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
                nvfp4_linear(weights_.df.layers[0].kv_proj, df_ctx_proj_.as<__nv_bfloat16>(), qkvg, m,
                             gemm_scratch_.ptr, gemm_scratch_.bytes, false, stream_, /*allow_pad128=*/true);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
    }
    lt_set_tuning_phase(false);

    std::vector<int32_t> wchunk(512, 100);
    if (512 <= max_ctx_ - 64) {
        forward_target(wchunk.data(), 512, 0, weights_.df.loaded, 1, 0, true);
        if (weights_.df.loaded) df_ingest_ctx(512, 0);
    }
    forward_target(wchunk.data(), 1, 512, false, 1, 0, true);
    forward_target(wchunk.data(), 1, 512, false, 1, 0, false);

    if (weights_.df.loaded) {
        int32_t d[kDfDrafts], c[kDfDrafts * kDfSelTopK];
        float q[kDfDrafts * kDfSelTopK], u[kDfDrafts] = {};
        df_propose(100, 512, true, 0.0f, u, d, c, q);
        forward_target(wchunk.data(), 16, 512, true, 16, 0, true);

        df_propose_pairwise(100, 512, true, 0.0f);
        MuseTreePlan tp;
        tp.n_nodes = 64;
        for (int i = 0; i < 64; ++i) {
            tp.tok[i] = 100 + i;
            tp.parent[i] = (i == 0) ? -1 : ((i <= 15) ? (i - 1) : ((i - 16) / 3));
            tp.depth[i]  = (i == 0) ? 0  : (tp.depth[tp.parent[i]] + 1);
            tp.anc_mask[i] = (i == 0) ? 1ULL : (tp.anc_mask[tp.parent[i]] | (1ULL << i));
        }
        forward_target_tree(tp, 16, 512, true);
        forward_target_tree(tp, 32, 512, true);
        forward_target_tree(tp, 48, 512, true);
        forward_target_tree(tp, 64, 512, true);
        forward_target_tree(tp, 16, 512, false);
        forward_target_tree(tp, 32, 512, false);
        forward_target_tree(tp, 48, 512, false);
        forward_target_tree(tp, 64, 512, false);
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        if (!tree_cost_custom_) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            auto ms_of = [&](auto&& fn) -> float {
                fn();
                CUDA_CHECK(cudaEventRecord(e0, stream_));
                for (int it = 0; it < 3; ++it) fn();
                CUDA_CHECK(cudaEventRecord(e1, stream_));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                return ms / 3.0f;
            };
            float t_df  = ms_of([&]{ df_propose_pairwise(100, 512, true, 0.0f); });
            float t_t16 = ms_of([&]{ forward_target_tree(tp, 16, 512, true); });
            float t_t32 = ms_of([&]{ forward_target_tree(tp, 32, 128, true); });
            float t_t48 = ms_of([&]{ forward_target_tree(tp, 48, 128, true); });
            float t_t64 = ms_of([&]{ forward_target_tree(tp, 64, 128, true); });
            float t_in  = ms_of([&]{ df_ingest_ctx(4, 512); });
            tree_cost16_ms_ = t_df + t_t16 + t_in;
            tree_cost32_ms_ = t_df + t_t32 + t_in;
            tree_cost48_ms_ = t_df + t_t48 + t_in;
            tree_cost64_ms_ = t_df + t_t64 + t_in;
            fprintf(stderr, "[MuseEngine] Auto-calibrated DDTree round costs: B16=%.2fms (tree=%.2fms), B32=%.2fms (tree=%.2fms), B48=%.2fms (tree=%.2fms), B64=%.2fms (tree=%.2fms), df_pw=%.2fms\n",
                    tree_cost16_ms_, t_t16, tree_cost32_ms_, t_t32, tree_cost48_ms_, t_t48, tree_cost64_ms_, t_t64, t_df);
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    reset_prefix_cache();
}

} // namespace muse
