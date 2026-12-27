#pragma once

#include "bit_copy.hpp"

namespace shove {

inline Byte reference(View base, std::size_t pos, std::int64_t shift) {
    auto bit = std::int64_t(pos) * 8 + shift;
    if (bit < 0 || bit + 8 > std::int64_t(base.size()) * 8) return 0;
    return bit_byte(base, bit);
}

inline void apply_xor(std::span<Byte> data, View base, std::size_t start, std::size_t end,
                      std::int64_t shift) {
    for (auto i = start; i < end; ++i) data[i] ^= reference(base, i, shift);
}

// In the gap between matches, put the boundary where the XOR has fewest set bits.
inline std::size_t boundary(View base, View target, std::size_t previous_end, std::size_t begin,
                            std::int64_t shift, std::int64_t next) {
    int cost = 0;
    int best = 0;
    auto split = begin;
    for (auto i = begin; i > previous_end && begin - i < 64;) {
        --i;
        auto errors = [&](std::int64_t offset) {
            return std::popcount(unsigned(target[i] ^ reference(base, i, offset)));
        };
        cost += errors(next) - errors(shift);
        if (cost < best) {
            split = i;
            best = cost;
        }
    }
    return split;
}

// Layout before entropy coding: command byte count, commands, one residual per target byte.
inline Bytes make_delta(View base, View target) {
    Bytes encoded(4);
    Bytes residual(target.begin(), target.end());
    std::size_t start = 0, previous_end = 0;
    std::int64_t shift = 0;
    if (!base.empty()) {
        find_matches(base, target, [&](std::size_t begin, std::size_t end, std::int64_t next) {
            if (shift != next) {
                // Keep the old alignment if a new command would fix only a few bits.
                int errors = 0;
                for (auto i = begin; i < end && errors < 10; ++i)
                    errors += std::popcount(unsigned(target[i] ^ reference(base, i, shift)));
                if (errors < 10) return;
                auto split = boundary(base, target, previous_end, begin, shift, next);
                write_int(encoded, split - start);
                auto change = next - shift;
                write_int(encoded, change < 0 ? -2 * change - 1 : 2 * change);
                apply_xor(residual, base, start, split, shift);
                start = split;
                shift = next;
            }
            previous_end = end;
        });
    }
    apply_xor(residual, base, start, target.size(), shift);
    for (int i = 0; i < 4; ++i) encoded[i] = Byte((encoded.size() - 4) >> (8 * i));
    encoded.insert(encoded.end(), residual.begin(), residual.end());
    return encoded;
}

inline void restore_delta(View base, View commands, std::span<Byte> output) {
    std::size_t start = 0;
    std::int64_t shift = 0;
    while (!commands.empty()) {
        auto count = read_int(commands);
        if (count > output.size() - start) throw std::runtime_error("delta exceeds block");
        apply_xor(output, base, start, start + count, shift);
        start += count;
        auto change = read_int(commands);
        shift += std::int64_t(change >> 1) ^ -std::int64_t(change & 1);
        if (shift < -std::int64_t(output.size()) * 8 || shift > std::int64_t(base.size()) * 8)
            throw std::runtime_error("invalid delta reference");
    }
    apply_xor(output, base, start, output.size(), shift);
}

} // namespace shove
