#pragma once

#include "delta.hpp"
#include "filters.hpp"

#include <future>

namespace shove {

constexpr Byte raw = 0;
constexpr Byte copies = 1;
constexpr Byte predictive = 2;
constexpr Byte difference = 3;
constexpr Byte words = 16;
constexpr Byte decimals = 32;

struct Block {
    Byte mode;
    Bytes data;
};

using Histogram = std::array<std::uint32_t, 256>;

inline std::uint64_t collisions(const Histogram& bins) {
    std::uint64_t count = 0;
    for (auto n : bins) count += std::uint64_t(n) * (n - 1);
    return count;
}

inline bool noisy(View input) {
    if (input.size() < 4096) return false;
    Histogram bytes{}, differences{};
    Byte previous = 0;
    auto scan = [&](View part) {
        for (auto byte : part) {
            ++bytes[byte];
            ++differences[Byte(byte - previous)];
            previous = byte;
        }
    };
    // Uniform bytes have N(N-1)/256 expected ordered pairs of equal values.
    std::uint64_t n = input.size();
    auto limit = n * (n - 1) * 102 / 25600;
    if (n >= 65536) {
        // Sum of squared deviations from N/256 is collisions + N - N²/256.
        // Overfull bins can only grow, so this rejection is exact.
        auto overfull = [&](const Histogram& bins) {
            auto mean = (n + 255) / 256;
            std::uint64_t excess = 0;
            for (auto c : bins) {
                if (c > mean) excess += (c - mean) * (c - mean);
            }
            return excess + n * n / 256 >= limit + n;
        };
        scan(input.first(n / 4));
        if (overfull(bytes) || overfull(differences)) return false;
        input = input.subspan(n / 4);
    }
    scan(input);
    return collisions(bytes) < limit && collisions(differences) < limit;
}

inline Byte candidate_filter(View data) {
    if (data.size() < 256) return raw;
    auto size = std::min<std::size_t>(data.size(), 65536);
    View sample = data.subspan(((data.size() - size) / 2) & ~std::size_t{1}, size);
    Histogram even{}, odd{};
    unsigned digits = 0;
    for (std::size_t i = 0; i < sample.size(); ++i) {
        ++(i % 2 ? odd : even)[sample[i]];
        digits += digit(sample[i]);
    }

    std::array<unsigned, max_stride> costs{};
    if (digits > size / 4) {
        std::array<Decimal, max_stride> prior{};
        unsigned pos = 0;
        unsigned original = 0;
        scan_decimals(sample, [&](Decimal number, std::uint64_t modulus, auto, auto) {
            original += std::bit_width(number.value);
            for (unsigned i = 0; i < max_stride; ++i) {
                const auto& from = prior[(pos + max_stride - 1 - i) % max_stride];
                auto prediction = predict_decimal(from, number.fraction, modulus);
                costs[i] += std::bit_width(fold_decimal(number.value, prediction, modulus));
            }
            prior[pos++ % max_stride] = number;
        });
        auto best = std::min_element(costs.begin(), costs.end());
        if (*best + size / 8 < original) return Byte(decimals + (best - costs.begin()));
    }
    if (collisions(odd) * 2 > collisions(even) * 3) {
        costs.fill(0);
        for (unsigned i = max_stride; i < size / 2; ++i) {
            int value = sample_at(sample, i);
            for (unsigned j = 0; j < max_stride; ++j) {
                int diff = std::int16_t(value - sample_at(sample, i - j - 1));
                costs[j] += std::bit_width(unsigned(diff < 0 ? -2 * diff - 1 : 2 * diff));
            }
        }
        auto best = std::min_element(costs.begin(), costs.end());
        if (*best < 11 * (size / 2 - max_stride)) return Byte(words + (best - costs.begin()));
    }
    return raw;
}

// Keep the first shortest candidate. The original bytes stay with the
// caller until all readers of the block (including async trials) finish.
struct BlockChoice {
    std::size_t limit;
    Block best{raw, {}};

    void consider(Byte mode, Bytes encoded) {
        if (encoded.empty() || encoded.size() >= limit) return;
        limit = encoded.size();
        best = {mode, std::move(encoded)};
    }

    Block finish(Bytes data) {
        if (best.mode == raw) best.data = std::move(data);
        return std::move(best);
    }
};

inline void try_dense(View data, View base, unsigned budget, BlockChoice& choice) {
    if (data.size() > 12) choice.consider(copies, copy_encode(data));
    if (choice.best.mode == copies && choice.limit < 32) return;
    if (!base.empty() && data.size() > 8) {
        auto delta = make_delta(base, data);
        auto stream = View(delta).subspan(4);
        if (stream.size() <= data.size() * 2 && !noisy(stream)) {
            auto compressed = compress(stream, choice.limit - 4);
            if (!compressed.empty()) {
                compressed.insert(compressed.begin(), delta.begin(), delta.begin() + 4);
                choice.consider(difference, std::move(compressed));
            }
        }
    }
    if (data.size() > 4 && !noisy(data)) {
        Byte filter = candidate_filter(data);
        auto filtered = [&](std::size_t cutoff) {
            if (filter < decimals)
                return compress(filter_words(data, filter - words + 1, false), cutoff);
            Bytes transformed(data.begin(), data.end());
            filter_decimals(transformed, filter - decimals + 1, false);
            return compress(transformed, cutoff);
        };
        // Compare in a fixed order so scheduling cannot break ties.
        std::future<Bytes> trial;
        if (filter != raw && budget > 1 && data.size() >= 65536)
            trial = std::async(std::launch::async, filtered, choice.limit);
        choice.consider(predictive, compress(data, choice.limit));
        if (filter != raw)
            choice.consider(filter, trial.valid() ? trial.get() : filtered(choice.limit));
    }
}

inline Block pack_block(Bytes data, View base, unsigned budget = 1) {
    if (!base.empty() && base.size() >= data.size() &&
        std::equal(data.begin(), data.end(), base.begin()))
        return {difference, {}};
    BlockChoice choice{data.size()};
    try_dense(data, base, budget, choice);
    return choice.finish(std::move(data));
}

inline Bytes unpack_delta(View data, std::size_t size, Bytes base) {
    if (base.empty()) throw std::runtime_error("missing reference block");
    if (data.empty() && base.size() >= size) {
        base.resize(size);
        return base;
    }
    if (data.size() < 8) throw std::runtime_error("short delta stream");
    auto length = std::uint32_t(word(data.data()));
    if (length > size) throw std::runtime_error("excessive delta command length");
    auto decoded = decompress(data.subspan(4), size + length);
    auto commands = View(decoded).first(length);
    restore_delta(base, commands, std::span<Byte>(decoded).subspan(length));
    decoded.erase(decoded.begin(), decoded.begin() + length);
    return decoded;
}

inline Bytes unpack_block(Block block, std::size_t size, Bytes base) {
    auto mode = block.mode;
    if (mode == raw) return std::move(block.data);
    if (mode == copies) return copy_decode(block.data, size);
    if (mode == predictive) return decompress(block.data, size);
    if (mode == difference) return unpack_delta(block.data, size, std::move(base));
    if (mode >= words && mode < words + max_stride)
        return filter_words(decompress(block.data, size), mode - words + 1, true);
    if (mode >= decimals && mode < decimals + max_stride) {
        auto output = decompress(block.data, size);
        filter_decimals(output, mode - decimals + 1, true);
        return output;
    }
    throw std::runtime_error("unknown block mode");
}

} // namespace shove
