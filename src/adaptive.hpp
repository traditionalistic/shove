#pragma once

#include "bilevel.hpp"
#include "bmp.hpp"
#include "experimental.hpp"
#include "neural.hpp"
#include "tar.hpp"

namespace shove::adaptive {

enum class Search { probe, full, ultra };

constexpr unsigned block_size = 128u << 20;
constexpr Byte bitmap = 4, extended = 5, executable = 6, reversed = 7;
constexpr Byte neural = 8, neural_executable = 9, neural_reversed = 10, tar_members = 11, raster = 12;
constexpr Byte mixed_raster = 13;
constexpr Byte experimental_flag = 0x80;

// SHV3 shares raw and copy streams with both families. The high bit selects
// the SHX1 mode space, where the encoder never writes the legacy 0x80 flag.
inline Block pack_experimental(Bytes data, parallel::Budget budget) {
    auto block = experimental::pack(std::move(data), budget);
    if (block.mode > copies) block.mode |= experimental_flag;
    return block;
}

inline bool prefer_experimental(View data, parallel::Budget budget) {
    constexpr unsigned sample_size = 1u << 20;
    if (data.size() < 4 * sample_size) return false;
    // A small sample cannot reveal long copies across a noisy block. Keep
    // the bit matcher for shifted duplicates, the frame codec for long runs.
    if (noisy(data)) return repeats::likely(data) || !fast::repeated(data);

    auto sample = data.subspan((data.size() - sample_size) / 2, sample_size);
    auto fast = experimental::pack(Bytes(sample.begin(), sample.end()), budget);
    if (fast.mode == raw) return false;
    // Dense wins ties. Stop as soon as its output exceeds the other size.
    BlockChoice dense{fast.data.size() + 1};
    try_dense(sample, {}, budget.cpu, dense);
    return dense.best.mode == raw;
}

inline Byte candidate_transform(View data) {
    if (data.size() < fast::tile_size) return raw;
    auto sample = fast::probe(data);
    if (fast::has_branches(sample)) return executable;
    if (fast::prefer_reverse(data)) return reversed;
    return raw;
}

inline void transform(Bytes& data, Byte mode, bool inverse) {
    if (mode == executable || mode == neural_executable) fast::transform(data, 1, inverse);
    if (mode == reversed || mode == neural_reversed) std::reverse(data.begin(), data.end());
}

inline Bytes pack_model(View data, Byte mode, std::size_t limit) {
    if (mode == neural) return compress<NeuralContexts>(data, limit);
    if (mode == tar_members) {
        auto adjusted = tar::reorder(data, false);
        if (adjusted.empty()) return {};
        return compress<NeuralContexts>(adjusted, limit);
    }
    if (mode == extended) return compress<ExtendedContexts>(data, limit);
    Bytes adjusted(data.begin(), data.end());
    transform(adjusted, mode, false);
    if (mode == neural_executable || mode == neural_reversed)
        return compress<NeuralContexts>(adjusted, limit);
    return compress<ExtendedContexts>(adjusted, limit);
}

inline Block pack(Bytes data, parallel::Budget budget, Search search) {
    if (data.size() <= 12) return pack_block(std::move(data), {});
    bool full = search != Search::probe;
    auto periodic = fast::encode_periodic(data);
    if (!periodic.empty() && (!full || periodic.size() < 32)) return {copies, std::move(periodic)};

    auto pitch = bilevel::stride(data);
    if (!full && !pitch && prefer_experimental(data, budget))
        return pack_experimental(std::move(data), budget);

    BlockChoice choice{data.size()};
    if (full) {
        auto candidate = pack_experimental(data, budget);
        if (candidate.mode != raw) choice.consider(candidate.mode, std::move(candidate.data));
        choice.consider(copies, std::move(periodic));
    }
    if (search == Search::ultra) {
        auto run = bmp::locate(data);
        if (run.size == data.size())
            choice.consider(raster, bmp::encode(data));
        else if (run.size >= 4096 && run.size >= data.size() / 8)
            choice.consider(mixed_raster, bmp::encode_mixed(data, run, choice.limit));
    }
    if (pitch) choice.consider(bitmap, bilevel::encode(data, pitch, choice.limit));

    if (!full || choice.limit < 32 || noisy(data)) {
        try_dense(data, {}, budget.cpu, choice);
        return choice.finish(std::move(data));
    }

    // Reserve one worker for the ordinary dense candidates. All trials borrow
    // the same input. A fixed comparison order keeps ties independent of timing.
    auto filter = candidate_transform(data);
    std::array<Byte, 4> modes{extended, filter};
    if (search == Search::ultra) {
        modes[2] = neural;
        if (tar::valid_header(data))
            modes[3] = tar_members;
        else if (filter)
            modes[3] = filter == executable ? neural_executable : neural_reversed;
    }
    std::array<std::future<Bytes>, 4> trials;
    for (unsigned i = 0; i < modes.size() && budget.cpu > 1 && data.size() >= 65536; ++i) {
        if (!modes[i]) continue;
        trials[i] = std::async(std::launch::async, pack_model, View(data), modes[i], choice.limit);
        --budget.cpu;
    }
    try_dense(data, {}, budget.cpu, choice);
    for (unsigned i = 0; i < modes.size(); ++i) {
        if (!modes[i]) continue;
        auto encoded = trials[i].valid() ? trials[i].get() : pack_model(data, modes[i], choice.limit);
        choice.consider(modes[i], std::move(encoded));
    }
    return choice.finish(std::move(data));
}

inline Bytes unpack(Block block, unsigned size, parallel::Budget budget, bool ultra = false) {
    if (ultra && block.mode == raster) return bmp::decode(block.data, size);
    if (ultra && block.mode == mixed_raster) return bmp::decode_mixed(block.data, size);
    if (ultra && block.mode >= neural && block.mode <= tar_members) {
        auto data = decompress<NeuralContexts>(block.data, size);
        if (block.mode == tar_members) {
            auto original = tar::reorder(data, true);
            if (original.empty()) throw std::runtime_error("invalid TAR layout");
            return original;
        }
        transform(data, block.mode, true);
        return data;
    }
    if (block.mode & experimental_flag) {
        block.mode &= ~experimental_flag;
        if (block.mode < fast::runs) throw std::runtime_error("invalid SHV3 mode");
        return experimental::unpack(std::move(block), size, budget);
    }
    if (block.mode == bitmap) return bilevel::decode(block.data, size);
    if (block.mode == extended || block.mode == executable || block.mode == reversed) {
        auto data = decompress<ExtendedContexts>(block.data, size);
        transform(data, block.mode, true);
        return data;
    }
    return unpack_block(std::move(block), size, {});
}

} // namespace shove::adaptive
