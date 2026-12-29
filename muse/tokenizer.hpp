#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace muse {

class IncrementalUTF8Decoder {
public:
    std::string feed(std::string_view bytes);
    std::string flush();
    void reset() { buf_.clear(); }
private:
    std::string buf_;
};

// Pure C++20 HuggingFace tokenizer.json ByteLevel BPE tokenizer (Muse-Glimmer-1.5)
class MuseTokenizer {
public:
    bool load(const std::string& model_dir, std::string& err);

    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const;
    std::string decode_token(int32_t id) const;
    bool is_special(int32_t id) const;
    int32_t vocab_size() const { return static_cast<int32_t>(id_to_bytes_.size()); }

private:
    void bpe_encode_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void encode_ordinary(std::string_view text, std::vector<int32_t>& out) const;

    int32_t byte_to_id_[256] = {};
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t>     is_special_;

    // Direct whole-piece lookup for HF BPE ignore_merges=true (o200k / tiktoken exact!)
    bool ignore_merges_ = false;
    std::unordered_map<std::string, int32_t> piece_to_id_;

    // Merge map: key = ((uint64_t)id_a << 32) | (uint32_t)id_b -> (rank, merged_id)
    struct MergeVal { int32_t rank; int32_t merged_id; };
    std::unordered_map<uint64_t, MergeVal> merges_;

    struct SpecialTok { std::string text; int32_t id; };
    std::vector<SpecialTok> specials_;
    std::vector<std::vector<size_t>> specials_by_first_;
};

} // namespace muse
