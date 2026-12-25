#pragma once
// Unified 64-Token Paged BF16 KV Pool (13 Full Layers) + 128-Token Radix Prefix Tree +
// Morris 8-Bit LFU Eviction + SWA/DFlash GPU Tip Snapshot Pool for Zero-Stale Prefix Reuse.

#include "common.cuh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace muse {

class MusePagedKvPool {
public:
    static constexpr int kPageTokens = kMusePageTokens; // 64
    static constexpr int kRadixTokens = kMuseRadixTokens; // 128 (2 pages)
    static constexpr int kRadixPages = kRadixTokens / kPageTokens; // 2

    using ImgSpan = std::tuple<int32_t, int32_t, uint64_t>;

    MusePagedKvPool() = default;
    ~MusePagedKvPool();
    MusePagedKvPool(const MusePagedKvPool&) = delete;
    MusePagedKvPool& operator=(const MusePagedKvPool&) = delete;

    // Allocate 64-token paged pool for 13 Full-attention layers + `max_tips` SWA/DFlash GPU tip slots.
    bool init(int total_pages, int max_tips, KvDtype kv_dtype = KvDtype::BF16);
    void shutdown();

    bool    enabled()       const { return total_pages_ > 0 && pool_buf_.ptr != nullptr; }
    KvDtype kv_dtype()      const { return kv_dtype_; }
    int    total_pages()    const { return total_pages_; }
    int    free_pages()     const { return static_cast<int>(free_pages_.size()); }
    int    max_tips()       const { return max_tips_; }
    int    free_tips()      const { return static_cast<int>(free_tips_.size()); }
    int    radix_nodes()    const { return live_radix_nodes_; }
    size_t pool_bytes()     const { return pool_buf_.bytes + tip_buf_.bytes; }
    size_t bytes_per_page() const { return bytes_per_page_; }

    // Device pointers for layer `fl_idx` (0..kFullLayers-1): layout [total_pages, 64, 2, 128] BF16
    __nv_bfloat16* full_k_base(int fl_idx) const { return k_bases_[fl_idx]; }
    __nv_bfloat16* full_v_base(int fl_idx) const { return v_bases_[fl_idx]; }
    __nv_bfloat16* const* d_k_bases() const { return d_k_bases_.as<__nv_bfloat16*>(); }
    __nv_bfloat16* const* d_v_bases() const { return d_v_bases_.as<__nv_bfloat16*>(); }

    void retain_pages(const std::vector<int32_t>& pages);
    void release_pages(std::vector<int32_t>& pages);

    // Ensure `slot_pages` has exclusive writable pages covering `[write_pos, needed_pos)`.
    bool ensure_writable(std::vector<int32_t>& slot_pages,
                         GpuBuf& d_page_table,
                         int write_pos,
                         int needed_pos,
                         cudaStream_t stream);

    // 0-copy clone of `src_pages` covering `pos` tokens (`(pos + 63) >> 6` pages).
    void clone_pages(std::vector<int32_t>& dst_pages,
                     GpuBuf& d_dst_pt,
                     const std::vector<int32_t>& src_pages,
                     int pos,
                     cudaStream_t stream);

    // Register `128 * k` chunks in `[0 .. (len & ~127))` and snapshot SWA+DFlash tail at endpoint.
    void save_radix_prefix(const int32_t* tokens,
                           int len,
                           float ablate_alpha,
                           const std::vector<ImgSpan>& img_spans,
                           bool df_valid,
                           const std::vector<int32_t>& slot_pages,
                           const __nv_bfloat16* src_swa_k,
                           const __nv_bfloat16* src_swa_v,
                           const __nv_bfloat16* src_df_k,
                           const __nv_bfloat16* src_df_v,
                           cudaStream_t stream);

    // Find deepest Radix node <= max_len (aligned to 128) with a live compatible SWA/DFlash tip,
    // bind Full-attention pages 0-copy, and restore SWA/DFlash ring tail in 1 kernel launch.
    // Returns matched token count (multiple of 128), or 0 on miss.
    int match_and_restore_radix(const int32_t* tokens,
                                int max_len,
                                float ablate_alpha,
                                const std::vector<ImgSpan>& cur_img_spans,
                                bool need_df,
                                std::vector<int32_t>& dst_pages,
                                GpuBuf& d_dst_pt,
                                __nv_bfloat16* dst_swa_k,
                                __nv_bfloat16* dst_swa_v,
                                __nv_bfloat16* dst_df_k,
                                __nv_bfloat16* dst_df_v,
                                cudaStream_t stream);

    void clear_radix();

private:
    struct RadixNode {
        bool     alive = false;
        int      parent = -1;
        uint64_t hash64 = 0;
        std::array<int32_t, kRadixTokens> tokens{};
        int32_t  pages[kRadixPages] = {-1, -1};
        uint8_t  morris_lfu = 1;
        uint64_t lru_seq = 0;
        std::vector<int> children;

        // Optional attached SWA + DFlash tail snapshot (mandatory for exact SWA restoration)
        int      tip_id = -1;
        int      tip_len = 0;
        bool     tip_df_valid = false;
        float    tip_ablate_alpha = 0.0f;
        std::vector<ImgSpan> tip_images;
    };

    struct TipSlot {
        bool     used = false;
        int      node_id = -1;
        uint8_t  morris_lfu = 1;
        uint64_t lru_seq = 0;
        __nv_bfloat16* swa_k = nullptr; // [kSwaLayers, kSwaWindow, kKVHeads, kHeadDim]
        __nv_bfloat16* swa_v = nullptr;
        __nv_bfloat16* df_k  = nullptr; // [kDfLayers,  kDfRingCap, kDfKVHeads, kDfHeadDim]
        __nv_bfloat16* df_v  = nullptr;
    };

    int  alloc_page(cudaStream_t stream);
    bool evict_one_radix_leaf();
    int  alloc_tip();
    void release_tip(int tid);
    void touch_morris_lfu(uint8_t& lfu, uint64_t& lru);

    static size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

    KvDtype kv_dtype_      = KvDtype::BF16;
    int     total_pages_   = 0;
    size_t  bytes_per_page_ = 0;
    GpuBuf pool_buf_;
    __nv_bfloat16* k_bases_[kFullLayers] = {};
    __nv_bfloat16* v_bases_[kFullLayers] = {};
    GpuBuf d_k_bases_;
    GpuBuf d_v_bases_;

    int    max_tips_ = 0;
    GpuBuf tip_buf_;
    std::vector<TipSlot> tips_;
    std::vector<int>     free_tips_;

    std::vector<int32_t> free_pages_;
    std::vector<int32_t> refcnt_;

    std::vector<RadixNode> nodes_;
    std::vector<int>       free_nodes_;
    int                    live_radix_nodes_ = 0;
    uint64_t               lru_clock_ = 1;
    uint64_t               rng_state_ = 0x9e3779b97f4a7c15ull;
};

} // namespace muse
