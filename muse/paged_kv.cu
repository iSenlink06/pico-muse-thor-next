#include "paged_kv.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace muse {
namespace {

__global__ void k_muse_paged_kv_cow_page(__nv_bfloat16* const* __restrict__ k_bases,
                                         __nv_bfloat16* const* __restrict__ v_bases,
                                         int32_t src_page,
                                         int32_t dst_page,
                                         int valid_tokens,
                                         int n_u4_per_tok) {
    const int fl = blockIdx.x; // 0..kFullLayers-1
    const int t  = blockIdx.y; // 0..valid_tokens-1
    const int tid = threadIdx.x; // 0..n_u4_per_tok-1
    if (fl >= kFullLayers || t >= valid_tokens || tid >= n_u4_per_tok) return;
    const size_t src_off = ((size_t)src_page * MusePagedKvPool::kPageTokens + t) * n_u4_per_tok + tid;
    const size_t dst_off = ((size_t)dst_page * MusePagedKvPool::kPageTokens + t) * n_u4_per_tok + tid;
    reinterpret_cast<uint4*>(k_bases[fl])[dst_off] = reinterpret_cast<const uint4*>(k_bases[fl])[src_off];
    reinterpret_cast<uint4*>(v_bases[fl])[dst_off] = reinterpret_cast<const uint4*>(v_bases[fl])[src_off];
}

// Snapshot/Restore SWA (39 layers x [pos_end - count .. pos_end)) and DFlash (5 layers) in 1 launch!
// Copy direction: save_mode=true -> slot rings -> tip; save_mode=false -> tip -> slot rings.
__global__ void k_muse_swa_df_tip_xfer(const __nv_bfloat16* __restrict__ src_swa_k,
                                       const __nv_bfloat16* __restrict__ src_swa_v,
                                       const __nv_bfloat16* __restrict__ src_df_k,
                                       const __nv_bfloat16* __restrict__ src_df_v,
                                       __nv_bfloat16* __restrict__ dst_swa_k,
                                       __nv_bfloat16* __restrict__ dst_swa_v,
                                       __nv_bfloat16* __restrict__ dst_df_k,
                                       __nv_bfloat16* __restrict__ dst_df_v,
                                       int tip_len,
                                       bool copy_df,
                                       bool save_mode) {
    const int l = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (each handles 1 uint4 = 8 BF16!)

    if (l < kSwaLayers) {
        const int swa_cnt = min(tip_len, kSwaWindow);
        if (t >= swa_cnt || tid >= (kKVDim >> 3)) return;
        const int p = tip_len - swa_cnt + t;
        const int ring_p = p & (kSwaRingCap - 1);
        const int tip_p  = p & (kSwaWindow - 1);
        const size_t ring_off = ((size_t)l * kSwaRingCap + ring_p) * (kKVDim >> 3) + tid;
        const size_t tip_off  = ((size_t)l * kSwaWindow  + tip_p)  * (kKVDim >> 3) + tid;
        const size_t src_off  = save_mode ? ring_off : tip_off;
        const size_t dst_off  = save_mode ? tip_off  : ring_off;
        reinterpret_cast<uint4*>(dst_swa_k)[dst_off] = reinterpret_cast<const uint4*>(src_swa_k)[src_off];
        reinterpret_cast<uint4*>(dst_swa_v)[dst_off] = reinterpret_cast<const uint4*>(src_swa_v)[src_off];
    } else if (copy_df) {
        const int dl = l - kSwaLayers;
        const int df_cnt = min(tip_len, kDfRingCap);
        if (dl >= kDfLayers || t >= df_cnt || tid >= (kDfKVDim >> 3)) return;
        const int p = tip_len - df_cnt + t;
        const int rp = p & (kDfRingCap - 1);
        const size_t off = ((size_t)dl * kDfRingCap + rp) * (kDfKVDim >> 3) + tid;
        reinterpret_cast<uint4*>(dst_df_k)[off] = reinterpret_cast<const uint4*>(src_df_k)[off];
        reinterpret_cast<uint4*>(dst_df_v)[off] = reinterpret_cast<const uint4*>(src_df_v)[off];
    }
}

uint64_t hash_radix_chunk(const int32_t* t) {
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    for (int i = 0; i < MusePagedKvPool::kRadixTokens; ++i) {
        uint64_t x = static_cast<uint32_t>(t[i]);
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

} // namespace

MusePagedKvPool::~MusePagedKvPool() {
    shutdown();
}

void MusePagedKvPool::shutdown() {
    nodes_.clear();
    free_nodes_.clear();
    free_pages_.clear();
    refcnt_.clear();
    tips_.clear();
    free_tips_.clear();
    live_radix_nodes_ = 0;
    total_pages_ = 0;
    max_tips_ = 0;
    d_k_bases_.free();
    d_v_bases_.free();
    tip_buf_.free();
    pool_buf_.free();
}

bool MusePagedKvPool::init(int total_pages, int max_tips, KvDtype kv_dtype) {
    shutdown();
    if (total_pages <= 0) return false;
    kv_dtype_    = kv_dtype;
    total_pages_ = total_pages;

    const size_t slot_b = kv_head_slot_bytes(kv_dtype_);
    const size_t page_bytes_per_layer = static_cast<size_t>(kPageTokens) * kKVHeads * slot_b;
    const size_t layer_bytes = align256(static_cast<size_t>(total_pages_) * page_bytes_per_layer);
    bytes_per_page_ = static_cast<size_t>(kFullLayers) * 2 * page_bytes_per_layer;

    pool_buf_.alloc(static_cast<size_t>(kFullLayers) * 2 * layer_bytes);
    uint8_t* p = static_cast<uint8_t*>(pool_buf_.ptr);
    for (int fl = 0; fl < kFullLayers; ++fl) {
        k_bases_[fl] = reinterpret_cast<__nv_bfloat16*>(p); p += layer_bytes;
        v_bases_[fl] = reinterpret_cast<__nv_bfloat16*>(p); p += layer_bytes;
    }
    d_k_bases_.alloc(sizeof(k_bases_));
    d_v_bases_.alloc(sizeof(v_bases_));
    CUDA_CHECK(cudaMemcpy(d_k_bases_.ptr, k_bases_, sizeof(k_bases_), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v_bases_.ptr, v_bases_, sizeof(v_bases_), cudaMemcpyHostToDevice));

    // Tip pool (SWA 39L x 2048 + DFlash 5L x 2048)
    max_tips_ = std::max(0, max_tips);
    if (max_tips_ > 0) {
        const size_t swa_tip_bytes = align256(static_cast<size_t>(kSwaLayers) * kSwaWindow * kKVDim * 2);
        const size_t df_tip_bytes  = align256(static_cast<size_t>(kDfLayers)  * kDfRingCap * kDfKVDim * 2);
        const size_t per_tip_bytes = 2 * swa_tip_bytes + 2 * df_tip_bytes;
        tip_buf_.alloc(static_cast<size_t>(max_tips_) * per_tip_bytes);
        tips_.resize(max_tips_);
        free_tips_.reserve(max_tips_);
        uint8_t* tp = static_cast<uint8_t*>(tip_buf_.ptr);
        for (int i = 0; i < max_tips_; ++i) {
            tips_[i].swa_k = reinterpret_cast<__nv_bfloat16*>(tp); tp += swa_tip_bytes;
            tips_[i].swa_v = reinterpret_cast<__nv_bfloat16*>(tp); tp += swa_tip_bytes;
            tips_[i].df_k  = reinterpret_cast<__nv_bfloat16*>(tp); tp += df_tip_bytes;
            tips_[i].df_v  = reinterpret_cast<__nv_bfloat16*>(tp); tp += df_tip_bytes;
            free_tips_.push_back(max_tips_ - 1 - i);
        }
    }

    refcnt_.assign(total_pages_, 0);
    free_pages_.resize(total_pages_);
    for (int i = 0; i < total_pages_; ++i) {
        free_pages_[i] = total_pages_ - 1 - i;
    }

    // Root node 0
    nodes_.clear();
    nodes_.emplace_back();
    nodes_[0].alive = true;
    nodes_[0].parent = -1;
    return true;
}

void MusePagedKvPool::touch_morris_lfu(uint8_t& lfu, uint64_t& lru) {
    lru = ++lru_clock_;
    if (lfu >= 255) return;
    rng_state_ ^= rng_state_ >> 12;
    rng_state_ ^= rng_state_ << 25;
    rng_state_ ^= rng_state_ >> 27;
    const uint64_t r = rng_state_ * 0x2545F4914F6CDD1DULL;
    const int shift = std::min(14, static_cast<int>(lfu >> 3));
    if ((r & ((1ULL << shift) - 1ULL)) == 0ULL) {
        ++lfu;
    }
}

void MusePagedKvPool::release_tip(int tid) {
    if (tid < 0 || tid >= max_tips_) return;
    TipSlot& ts = tips_[tid];
    if (!ts.used) return;
    if (ts.node_id >= 0 && ts.node_id < static_cast<int>(nodes_.size())) {
        if (nodes_[ts.node_id].tip_id == tid) {
            nodes_[ts.node_id].tip_id = -1;
        }
    }
    ts.used = false;
    ts.node_id = -1;
    free_tips_.push_back(tid);
}

int MusePagedKvPool::alloc_tip() {
    if (max_tips_ <= 0) return -1;
    if (free_tips_.empty()) {
        int best_t = -1;
        uint8_t best_lfu = 255;
        uint64_t best_lru = UINT64_MAX;
        for (int i = 0; i < max_tips_; ++i) {
            if (!tips_[i].used) continue;
            if (tips_[i].morris_lfu < best_lfu ||
                (tips_[i].morris_lfu == best_lfu && tips_[i].lru_seq < best_lru)) {
                best_lfu = tips_[i].morris_lfu;
                best_lru = tips_[i].lru_seq;
                best_t = i;
            }
        }
        if (best_t < 0) return -1;
        release_tip(best_t);
    }
    const int tid = free_tips_.back();
    free_tips_.pop_back();
    tips_[tid].used = true;
    tips_[tid].morris_lfu = 1;
    tips_[tid].lru_seq = ++lru_clock_;
    return tid;
}

void MusePagedKvPool::retain_pages(const std::vector<int32_t>& pages) {
    for (int32_t pid : pages) {
        if (pid >= 0 && pid < total_pages_) ++refcnt_[pid];
    }
}

void MusePagedKvPool::release_pages(std::vector<int32_t>& pages) {
    for (int32_t pid : pages) {
        if (pid >= 0 && pid < total_pages_) {
            if (refcnt_[pid] > 0) --refcnt_[pid];
            if (refcnt_[pid] == 0) free_pages_.push_back(pid);
        }
    }
    pages.clear();
}

bool MusePagedKvPool::evict_one_radix_leaf() {
    int best_id = -1;
    uint8_t best_lfu = 255;
    uint64_t best_lru = UINT64_MAX;
    for (int i = 1; i < static_cast<int>(nodes_.size()); ++i) {
        const RadixNode& nd = nodes_[i];
        if (!nd.alive || !nd.children.empty()) continue;
        if (nd.morris_lfu < best_lfu || (nd.morris_lfu == best_lfu && nd.lru_seq < best_lru)) {
            best_lfu = nd.morris_lfu;
            best_lru = nd.lru_seq;
            best_id = i;
        }
    }
    if (best_id < 0) return false;
    RadixNode& leaf = nodes_[best_id];
    if (leaf.tip_id >= 0) release_tip(leaf.tip_id);
    for (int k = 0; k < kRadixPages; ++k) {
        const int32_t pid = leaf.pages[k];
        if (pid >= 0 && pid < total_pages_) {
            if (refcnt_[pid] > 0) --refcnt_[pid];
            if (refcnt_[pid] == 0) free_pages_.push_back(pid);
        }
        leaf.pages[k] = -1;
    }
    const int par = leaf.parent;
    if (par >= 0 && par < static_cast<int>(nodes_.size())) {
        auto& ch = nodes_[par].children;
        ch.erase(std::remove(ch.begin(), ch.end(), best_id), ch.end());
    }
    leaf.alive = false;
    leaf.parent = -1;
    leaf.tip_images.clear();
    free_nodes_.push_back(best_id);
    --live_radix_nodes_;
    return true;
}

int MusePagedKvPool::alloc_page(cudaStream_t /*stream*/) {
    while (free_pages_.empty()) {
        if (!evict_one_radix_leaf()) {
            fprintf(stderr, "[MusePagedKvPool] ERROR: out of physical pages (total=%d, radix=%d)!\n",
                    total_pages_, live_radix_nodes_);
            return -1;
        }
    }
    const int pid = free_pages_.back();
    free_pages_.pop_back();
    refcnt_[pid] = 1;
    return pid;
}

bool MusePagedKvPool::ensure_writable(std::vector<int32_t>& slot_pages,
                                      GpuBuf& d_page_table,
                                      int write_pos,
                                      int needed_pos,
                                      cudaStream_t stream) {
    if (!enabled() || needed_pos <= 0) return true;
    const int first_pg = std::max(0, write_pos) / kPageTokens;
    const int need_pgs = (needed_pos + kPageTokens - 1) / kPageTokens;
    const int old_pgs  = static_cast<int>(slot_pages.size());
    bool dirty = false;

    if (need_pgs > old_pgs) {
        slot_pages.resize(need_pgs, -1);
        dirty = true;
    }

    for (int pg = first_pg; pg < need_pgs; ++pg) {
        const int32_t cur = slot_pages[pg];
        if (cur < 0) {
            const int np = alloc_page(stream);
            if (np < 0) return false;
            slot_pages[pg] = np;
            dirty = true;
        } else if (refcnt_[cur] > 1) {
            const int np = alloc_page(stream);
            if (np < 0) return false;
            const int tail_valid = (pg == first_pg) ? (write_pos & (kPageTokens - 1)) : 0;
            if (tail_valid > 0) {
                const int n_u4 = static_cast<int>((kKVHeads * kv_head_slot_bytes(kv_dtype_)) >> 4);
                dim3 gr(kFullLayers, tail_valid);
                k_muse_paged_kv_cow_page<<<gr, n_u4, 0, stream>>>(
                    d_k_bases_.as<__nv_bfloat16* const>(),
                    d_v_bases_.as<__nv_bfloat16* const>(),
                    cur, np, tail_valid, n_u4);
            }
            --refcnt_[cur];
            slot_pages[pg] = np;
            dirty = true;
        }
    }

    if (dirty && !slot_pages.empty()) {
        const size_t need_bytes = slot_pages.size() * sizeof(int32_t);
        if (d_page_table.bytes < need_bytes) {
            d_page_table.alloc(std::max(need_bytes, (size_t)4096 * sizeof(int32_t)));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_page_table.ptr, slot_pages.data(), need_bytes,
                                   cudaMemcpyHostToDevice, stream));
    }
    return true;
}

void MusePagedKvPool::clone_pages(std::vector<int32_t>& dst_pages,
                                  GpuBuf& d_dst_pt,
                                  const std::vector<int32_t>& src_pages,
                                  int pos,
                                  cudaStream_t stream) {
    release_pages(dst_pages);
    if (!enabled() || pos <= 0) return;
    const int n_pg = std::min<int>(static_cast<int>(src_pages.size()), (pos + kPageTokens - 1) / kPageTokens);
    dst_pages.assign(src_pages.begin(), src_pages.begin() + n_pg);
    retain_pages(dst_pages);
    const size_t need_bytes = dst_pages.size() * sizeof(int32_t);
    if (d_dst_pt.bytes < need_bytes) {
        d_dst_pt.alloc(std::max(need_bytes, (size_t)4096 * sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_dst_pt.ptr, dst_pages.data(), need_bytes,
                               cudaMemcpyHostToDevice, stream));
}

void MusePagedKvPool::save_radix_prefix(const int32_t* tokens,
                                        int len,
                                        float ablate_alpha,
                                        const std::vector<ImgSpan>& img_spans,
                                        bool df_valid,
                                        const std::vector<int32_t>& slot_pages,
                                        const __nv_bfloat16* src_swa_k,
                                        const __nv_bfloat16* src_swa_v,
                                        const __nv_bfloat16* src_df_k,
                                        const __nv_bfloat16* src_df_v,
                                        cudaStream_t stream) {
    if (!enabled() || !tokens) return;
    const int n_chunks = len / kRadixTokens;
    if (n_chunks <= 0 || static_cast<int>(slot_pages.size()) < n_chunks * kRadixPages) return;

    int cur = 0;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int32_t* chunk_tok = tokens + ci * kRadixTokens;
        const uint64_t h = hash_radix_chunk(chunk_tok);
        int found = -1;
        for (int cid : nodes_[cur].children) {
            const RadixNode& ch = nodes_[cid];
            if (ch.alive && ch.hash64 == h &&
                std::memcmp(ch.tokens.data(), chunk_tok, kRadixTokens * sizeof(int32_t)) == 0) {
                found = cid;
                break;
            }
        }
        if (found >= 0) {
            touch_morris_lfu(nodes_[found].morris_lfu, nodes_[found].lru_seq);
            cur = found;
        } else {
            int nid = -1;
            if (!free_nodes_.empty()) {
                nid = free_nodes_.back();
                free_nodes_.pop_back();
            } else {
                nid = static_cast<int>(nodes_.size());
                nodes_.emplace_back();
            }
            RadixNode& nd = nodes_[nid];
            nd.alive = true;
            nd.parent = cur;
            nd.hash64 = h;
            std::memcpy(nd.tokens.data(), chunk_tok, kRadixTokens * sizeof(int32_t));
            for (int k = 0; k < kRadixPages; ++k) {
                const int32_t pid = slot_pages[ci * kRadixPages + k];
                nd.pages[k] = pid;
                if (pid >= 0 && pid < total_pages_) ++refcnt_[pid];
            }
            nd.morris_lfu = 1;
            nd.lru_seq = ++lru_clock_;
            nd.children.clear();
            nd.tip_id = -1;
            nd.tip_len = 0;
            nd.tip_df_valid = false;
            nd.tip_ablate_alpha = 0.0f;
            nd.tip_images.clear();
            nodes_[cur].children.push_back(nid);
            ++live_radix_nodes_;
            cur = nid;
        }
    }

    // Attach / refresh SWA + DFlash Tip at the endpoint `cur` (length = n_chunks * 128)
    if (cur > 0 && max_tips_ > 0 && src_swa_k && src_swa_v) {
        const int aligned_len = n_chunks * kRadixTokens;
        RadixNode& ep = nodes_[cur];
        if (ep.tip_id < 0) {
            ep.tip_id = alloc_tip();
            if (ep.tip_id >= 0) tips_[ep.tip_id].node_id = cur;
        }
        if (ep.tip_id >= 0) {
            TipSlot& ts = tips_[ep.tip_id];
            touch_morris_lfu(ts.morris_lfu, ts.lru_seq);
            ep.tip_len = aligned_len;
            ep.tip_df_valid = df_valid && (src_df_k != nullptr && src_df_v != nullptr);
            ep.tip_ablate_alpha = ablate_alpha;
            ep.tip_images.clear();
            for (const auto& sp : img_spans) {
                if (std::get<0>(sp) + std::get<1>(sp) <= aligned_len) {
                    ep.tip_images.push_back(sp);
                }
            }
            const int max_t = std::max(std::min(aligned_len, kSwaWindow),
                                       ep.tip_df_valid ? std::min(aligned_len, kDfRingCap) : 0);
            const int n_layers = ep.tip_df_valid ? (kSwaLayers + kDfLayers) : kSwaLayers;
            dim3 gr(n_layers, max_t);
            k_muse_swa_df_tip_xfer<<<gr, 128, 0, stream>>>(
                src_swa_k, src_swa_v, src_df_k, src_df_v,
                ts.swa_k, ts.swa_v, ts.df_k, ts.df_v,
                aligned_len, ep.tip_df_valid, /*save_mode=*/true);
        }
    }
}

int MusePagedKvPool::match_and_restore_radix(const int32_t* tokens,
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
                                             cudaStream_t stream) {
    if (!enabled() || !tokens || max_len < kRadixTokens) return 0;
    const int n_chunks = max_len / kRadixTokens;

    int cur = 0;
    int best_node = -1;
    int best_chunks = 0;
    std::vector<int32_t> path_pages;
    path_pages.reserve(static_cast<size_t>(n_chunks) * kRadixPages);

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int32_t* chunk_tok = tokens + ci * kRadixTokens;
        const uint64_t h = hash_radix_chunk(chunk_tok);
        int found = -1;
        for (int cid : nodes_[cur].children) {
            const RadixNode& ch = nodes_[cid];
            if (ch.alive && ch.hash64 == h &&
                std::memcmp(ch.tokens.data(), chunk_tok, kRadixTokens * sizeof(int32_t)) == 0) {
                found = cid;
                break;
            }
        }
        if (found < 0) break;
        RadixNode& nd = nodes_[found];
        touch_morris_lfu(nd.morris_lfu, nd.lru_seq);
        for (int k = 0; k < kRadixPages; ++k) path_pages.push_back(nd.pages[k]);

        // Check if this node has a live compatible Tip snapshot
        const int aligned_len = (ci + 1) * kRadixTokens;
        if (nd.tip_id >= 0 && nd.tip_id < max_tips_ && tips_[nd.tip_id].used &&
            tips_[nd.tip_id].node_id == found && nd.tip_len == aligned_len &&
            std::fabs(nd.tip_ablate_alpha - ablate_alpha) <= 1e-6f &&
            (!need_df || nd.tip_df_valid)) {
            // Image content-hash safety
            bool img_ok = (cur_img_spans.size() >= nd.tip_images.size()) &&
                          std::equal(nd.tip_images.begin(), nd.tip_images.end(), cur_img_spans.begin());
            if (img_ok && cur_img_spans.size() > nd.tip_images.size() &&
                std::get<0>(cur_img_spans[nd.tip_images.size()]) < aligned_len) {
                img_ok = false;
            }
            if (img_ok) {
                best_node = found;
                best_chunks = ci + 1;
            }
        }
        cur = found;
    }

    if (best_node < 0 || best_chunks <= 0) return 0;
    const int best_len = best_chunks * kRadixTokens;
    path_pages.resize(static_cast<size_t>(best_chunks) * kRadixPages);
    clone_pages(dst_pages, d_dst_pt, path_pages, best_len, stream);

    const RadixNode& bn = nodes_[best_node];
    TipSlot& ts = tips_[bn.tip_id];
    touch_morris_lfu(ts.morris_lfu, ts.lru_seq);
    const bool copy_df = bn.tip_df_valid && dst_df_k && dst_df_v;
    const int max_t = std::max(std::min(best_len, kSwaWindow),
                               copy_df ? std::min(best_len, kDfRingCap) : 0);
    const int n_layers = copy_df ? (kSwaLayers + kDfLayers) : kSwaLayers;
    dim3 gr(n_layers, max_t);
    k_muse_swa_df_tip_xfer<<<gr, 128, 0, stream>>>(
        ts.swa_k, ts.swa_v, ts.df_k, ts.df_v,
        dst_swa_k, dst_swa_v, dst_df_k, dst_df_v,
        best_len, copy_df, /*save_mode=*/false);

    return best_len;
}

void MusePagedKvPool::clear_radix() {
    for (int i = 0; i < max_tips_; ++i) {
        if (tips_[i].used) release_tip(i);
    }
    for (int i = 1; i < static_cast<int>(nodes_.size()); ++i) {
        if (!nodes_[i].alive) continue;
        for (int k = 0; k < kRadixPages; ++k) {
            const int32_t pid = nodes_[i].pages[k];
            if (pid >= 0 && pid < total_pages_) {
                if (refcnt_[pid] > 0) --refcnt_[pid];
                if (refcnt_[pid] == 0) free_pages_.push_back(pid);
            }
        }
    }
    nodes_.clear();
    nodes_.emplace_back();
    nodes_[0].alive = true;
    nodes_[0].parent = -1;
    free_nodes_.clear();
    live_radix_nodes_ = 0;
}

} // namespace muse
