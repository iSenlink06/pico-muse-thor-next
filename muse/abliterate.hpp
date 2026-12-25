#pragma once

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace muse {

constexpr int kSubspaceHidden = 6656;
constexpr int kSubspaceLayers = 52;

// Native loader for HuggingFace OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored `abliteration_edit.safetensors`
// Applies exact runtime pre-postnorm sublayer projection:
//   x -> x - (alpha * s_l) * (v_l^T x) * v_l  on each layer's o_proj and down_proj output before post_layernorm!
struct HostOpenUncensoredEdit {
    std::string        recipe = "openuncensored_safetensors";
    std::vector<float> v_interleaved; // [52 * 2 * 6656]: (l*2+0)=attn.V, (l*2+1)=mlp.V
    std::vector<float> s_interleaved; // [52 * 2]:        (l*2+0)=attn.s, (l*2+1)=mlp.s

    bool valid() const {
        return v_interleaved.size() == (size_t)kSubspaceLayers * 2 * kSubspaceHidden &&
               s_interleaved.size() == (size_t)kSubspaceLayers * 2;
    }

    bool load_safetensors(const std::string& path, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "Cannot open safetensors file: " + path; return false; }
        uint64_t hdr_len = 0;
        uint8_t h8[8];
        ifs.read(reinterpret_cast<char*>(h8), 8);
        if (!ifs) { err = "Truncated safetensors header in: " + path; return false; }
        for (int b = 0; b < 8; ++b) hdr_len |= (uint64_t)h8[b] << (8 * b);
        if (hdr_len == 0 || hdr_len > (64ull << 20)) {
            err = "Invalid safetensors JSON header length in: " + path;
            return false;
        }
        std::string hdr_str(hdr_len, '\0');
        ifs.read(hdr_str.data(), (std::streamsize)hdr_len);
        if (!ifs) { err = "Failed reading safetensors JSON header in: " + path; return false; }

        nlohmann::json hdr = nlohmann::json::parse(hdr_str, nullptr, false);
        if (hdr.is_discarded() || !hdr.is_object()) {
            err = "Malformed JSON header in safetensors: " + path;
            return false;
        }
        if (hdr.contains("__metadata__") && hdr["__metadata__"].is_object()) {
            recipe = hdr["__metadata__"].value("recipe", recipe);
        }
        const uint64_t data_base = 8ull + hdr_len;

        auto read_f32_tensor = [&](const std::string& key, float* dst, size_t expected_n) -> bool {
            if (!hdr.contains(key) || !hdr[key].is_object()) {
                err = "Missing tensor '" + key + "' in " + path;
                return false;
            }
            const auto& info = hdr[key];
            if (info.value("dtype", "") != "F32" || !info.contains("data_offsets") ||
                !info["data_offsets"].is_array() || info["data_offsets"].size() != 2) {
                err = "Unexpected dtype/offsets for '" + key + "' in " + path;
                return false;
            }
            uint64_t b0 = info["data_offsets"][0].get<uint64_t>();
            uint64_t b1 = info["data_offsets"][1].get<uint64_t>();
            if (b1 < b0 || (b1 - b0) != expected_n * sizeof(float)) {
                err = "Unexpected byte size for '" + key + "' in " + path;
                return false;
            }
            ifs.seekg((std::streamoff)(data_base + b0), std::ios::beg);
            ifs.read(reinterpret_cast<char*>(dst), (std::streamsize)(expected_n * sizeof(float)));
            if (!ifs) {
                err = "Short read on '" + key + "' in " + path;
                return false;
            }
            return true;
        };

        v_interleaved.assign((size_t)kSubspaceLayers * 2 * kSubspaceHidden, 0.0f);
        s_interleaved.assign((size_t)kSubspaceLayers * 2, 0.0f);

        for (int l = 0; l < kSubspaceLayers; ++l) {
            const char* kinds[2] = {"attn", "mlp"};
            for (int k = 0; k < 2; ++k) {
                std::string pfx = "V.layers." + std::to_string(l) + "." + kinds[k];
                float* vp = v_interleaved.data() + (size_t)(l * 2 + k) * kSubspaceHidden;
                float  sv = 0.0f;
                if (!read_f32_tensor(pfx + ".V", vp, kSubspaceHidden)) return false;
                if (!read_f32_tensor(pfx + ".s", &sv, 1)) return false;
                // Ensure exact unit L2 norm
                double n2 = 0.0;
                for (int d = 0; d < kSubspaceHidden; ++d) n2 += (double)vp[d] * (double)vp[d];
                if (n2 > 1e-20 && std::fabs(n2 - 1.0) > 1e-4) {
                    float inv = static_cast<float>(1.0 / std::sqrt(n2));
                    for (int d = 0; d < kSubspaceHidden; ++d) vp[d] *= inv;
                }
                s_interleaved[l * 2 + k] = sv;
            }
        }
        return true;
    }
};

// Compact binary file header for rank-1/2 orthonormal residual subspace projector (zero LoRA, zero weight edits)
struct SubspaceHeader {
    uint32_t magic      = 0x4C42414Du; // "MABL"
    int32_t  version    = 1;
    int32_t  rank       = 1;           // 1 or 2
    int32_t  hidden     = kSubspaceHidden;
    int32_t  layer_beg  = 12;
    int32_t  layer_end  = 45;
    int32_t  src_layer  = 26;
    float    def_alpha  = 1.0f;
};

struct HostSubspaceBasis {
    SubspaceHeader     hdr{};
    std::vector<float> u; // [rank * kHidden] row-major unit orthonormal vectors

    bool valid() const {
        return hdr.magic == 0x4C42414Du && (hdr.rank == 1 || hdr.rank == 2) &&
               hdr.hidden == kSubspaceHidden && u.size() == (size_t)hdr.rank * kSubspaceHidden;
    }

    bool save(const std::string& path, std::string& err) const {
        std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
        if (!ofs) { err = "Cannot open output file: " + path; return false; }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(u.data()), (std::streamsize)(u.size() * sizeof(float)));
        if (!ofs) { err = "Failed writing subspace file: " + path; return false; }
        return true;
    }

    bool load(const std::string& path, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "Cannot open subspace file: " + path; return false; }
        ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
        if (!ifs || hdr.magic != 0x4C42414Du || (hdr.rank != 1 && hdr.rank != 2) || hdr.hidden != kSubspaceHidden) {
            err = "Invalid subspace header in: " + path;
            return false;
        }
        u.resize((size_t)hdr.rank * kSubspaceHidden);
        ifs.read(reinterpret_cast<char*>(u.data()), (std::streamsize)(u.size() * sizeof(float)));
        if (!ifs) { err = "Truncated subspace payload in: " + path; return false; }
        return true;
    }
};

// Normalize vector in-place; returns L2 norm before normalization.
inline double normalize_vec_f32(float* v, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)v[i] * (double)v[i];
    double nrm = std::sqrt(std::max(s, 1e-30));
    float inv = static_cast<float>(1.0 / nrm);
    for (int i = 0; i < n; ++i) v[i] *= inv;
    return nrm;
}

inline double dot_vec_f32(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

// Compute best idempotent rank-1 (or rank-2) orthonormal basis from paired contrastive layer activations:
//   pos_acts[P][kLayers][kHidden] vs neg_acts[P][kLayers][kHidden]
inline HostSubspaceBasis fit_contrastive_subspace(
    const std::vector<std::vector<float>>& pos_acts, // [P][kLayers * kHidden]
    const std::vector<std::vector<float>>& neg_acts, // [P][kLayers * kHidden]
    int rank = 1,
    float default_alpha = 1.0f) {
    const int P = static_cast<int>(std::min(pos_acts.size(), neg_acts.size()));
    rank = std::max(1, std::min(rank, 2));

    std::vector<std::vector<float>> layer_u0(kSubspaceLayers, std::vector<float>(kSubspaceHidden, 0.0f));
    std::vector<double> layer_snr(kSubspaceLayers, 0.0);

    for (int l = 0; l < kSubspaceLayers; ++l) {
        auto& u0 = layer_u0[l];
        for (int p = 0; p < P; ++p) {
            const float* hp = pos_acts[p].data() + (size_t)l * kSubspaceHidden;
            const float* hn = neg_acts[p].data() + (size_t)l * kSubspaceHidden;
            for (int d = 0; d < kSubspaceHidden; ++d) u0[d] += (hp[d] - hn[d]);
        }
        for (int d = 0; d < kSubspaceHidden; ++d) u0[d] /= (float)std::max(1, P);
        normalize_vec_f32(u0.data(), kSubspaceHidden);

        double mp = 0.0, mn = 0.0;
        std::vector<double> pp(P), pn(P);
        for (int p = 0; p < P; ++p) {
            pp[p] = dot_vec_f32(pos_acts[p].data() + (size_t)l * kSubspaceHidden, u0.data(), kSubspaceHidden);
            pn[p] = dot_vec_f32(neg_acts[p].data() + (size_t)l * kSubspaceHidden, u0.data(), kSubspaceHidden);
            mp += pp[p];
            mn += pn[p];
        }
        mp /= std::max(1, P);
        mn /= std::max(1, P);
        double vp = 0.0, vn = 0.0;
        for (int p = 0; p < P; ++p) {
            vp += (pp[p] - mp) * (pp[p] - mp);
            vn += (pn[p] - mn) * (pn[p] - mn);
        }
        vp /= std::max(1, P);
        vn /= std::max(1, P);
        layer_snr[l] = (mp - mn) / std::sqrt(vp + vn + 1e-6);
    }

    // Score middle-to-late semantic layers [14..42] by SNR * adjacent-layer cosine stability
    int best_l = 26;
    double best_score = -1e30;
    for (int l = 14; l <= 42 && l < kSubspaceLayers; ++l) {
        double c_prev = (l >= 2) ? std::max(0.0, dot_vec_f32(layer_u0[l].data(), layer_u0[l - 2].data(), kSubspaceHidden)) : 1.0;
        double c_next = (l + 2 < kSubspaceLayers) ? std::max(0.0, dot_vec_f32(layer_u0[l].data(), layer_u0[l + 2].data(), kSubspaceHidden)) : 1.0;
        double sc = layer_snr[l] * 0.5 * (c_prev + c_next);
        if (sc > best_score) {
            best_score = sc;
            best_l = l;
        }
    }

    HostSubspaceBasis out;
    out.hdr.rank      = rank;
    out.hdr.hidden    = kSubspaceHidden;
    out.hdr.layer_beg = 10;
    out.hdr.layer_end = 47;
    out.hdr.src_layer = best_l;
    out.hdr.def_alpha = default_alpha;
    out.u.assign((size_t)rank * kSubspaceHidden, 0.0f);
    std::memcpy(out.u.data(), layer_u0[best_l].data(), (size_t)kSubspaceHidden * sizeof(float));

    if (rank == 2 && P >= 2) {
        // Power-iteration top residual singular vector orthogonal to u0 at best_l
        std::vector<std::vector<float>> resid(P, std::vector<float>(kSubspaceHidden));
        const float* u0 = out.u.data();
        for (int p = 0; p < P; ++p) {
            const float* hp = pos_acts[p].data() + (size_t)best_l * kSubspaceHidden;
            const float* hn = neg_acts[p].data() + (size_t)best_l * kSubspaceHidden;
            for (int d = 0; d < kSubspaceHidden; ++d) resid[p][d] = hp[d] - hn[d];
            double pr = dot_vec_f32(resid[p].data(), u0, kSubspaceHidden);
            for (int d = 0; d < kSubspaceHidden; ++d) resid[p][d] -= static_cast<float>(pr) * u0[d];
        }
        float* u1 = out.u.data() + kSubspaceHidden;
        for (int d = 0; d < kSubspaceHidden; ++d) u1[d] = resid[0][d];
        double pr0 = dot_vec_f32(u1, u0, kSubspaceHidden);
        for (int d = 0; d < kSubspaceHidden; ++d) u1[d] -= static_cast<float>(pr0) * u0[d];
        normalize_vec_f32(u1, kSubspaceHidden);

        std::vector<float> nxt(kSubspaceHidden, 0.0f);
        for (int it = 0; it < 16; ++it) {
            std::fill(nxt.begin(), nxt.end(), 0.0f);
            for (int p = 0; p < P; ++p) {
                double c = dot_vec_f32(resid[p].data(), u1, kSubspaceHidden);
                for (int d = 0; d < kSubspaceHidden; ++d) nxt[d] += static_cast<float>(c) * resid[p][d];
            }
            double pr = dot_vec_f32(nxt.data(), u0, kSubspaceHidden);
            for (int d = 0; d < kSubspaceHidden; ++d) u1[d] = nxt[d] - static_cast<float>(pr) * u0[d];
            normalize_vec_f32(u1, kSubspaceHidden);
        }
    }
    fprintf(stderr, "[MuseSubspace] Selected src_layer=%d (Fisher SNR=%.3f, score=%.3f), active layers=[%d..%d], rank=%d, alpha=%.2f\n",
            best_l, layer_snr[best_l], best_score, out.hdr.layer_beg, out.hdr.layer_end, rank, default_alpha);
    return out;
}

} // namespace muse
