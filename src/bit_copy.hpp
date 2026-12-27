#pragma once

#include "model.hpp"

#include <cstring>

namespace shove {

inline std::uint64_t word(const Byte* data) {
    std::uint64_t value;
    std::memcpy(&value, data, 8);
    if constexpr (std::endian::native != std::endian::little) {
        value = 0;
        for (int i = 7; i >= 0; --i) value = (value << 8) | data[i];
    }
    return value;
}

inline Byte bit_byte(View base, std::size_t bit) {
    auto i = bit / 8;
    unsigned r = bit % 8;
    if (!r) return base[i];
    return Byte((base[i] >> r) | (base[i + 1] << (8 - r)));
}

// Read eight bytes starting r bits into p. A nonzero shift needs a ninth byte.
inline std::uint64_t bit_word(const Byte* p, unsigned r) {
    auto x = word(p) >> r;
    return r ? x | (std::uint64_t(p[8]) << (64 - r)) : x;
}

inline void write_int(Bytes& out, std::uint64_t n) {
    while (n >= 128) {
        out.push_back(Byte(n | 128));
        n >>= 7;
    }
    out.push_back(Byte(n));
}

// Lengths and offsets use at most five bytes. Only numeric residuals
// may use the full 64 bits, with just one bit left in their tenth byte.
template<unsigned bytes = 5>
inline std::uint64_t read_int(View& input) {
    static_assert(bytes == 5 || bytes == 10);
    std::uint64_t value = 0;
    for (unsigned shift = 0; shift < 7 * bytes && !input.empty(); shift += 7) {
        Byte b = input.front();
        input = input.subspan(1);
        if ((shift && !b) || (shift == 63 && b != 1)) break;
        value |= std::uint64_t(b & 127) << shift;
        if (b < 128) return value;
    }
    throw std::runtime_error("invalid variable-length integer");
}

// An external reference is indexed densely. Self copies need longer matches to pay for literals.
// With no external base, only earlier bytes of the target are available to the decoder.
template<class Visit>
void find_matches(View base, View target, Visit visit) {
    bool self = base.empty();
    if (self) base = target;
    constexpr std::uint64_t mask = 0xffffffffu;
    auto entries = self ? base.size() / 2 : base.size();
    auto slots = std::bit_ceil(std::max<std::size_t>(entries, 2));
    std::vector<std::uint32_t> index(slots, UINT32_MAX);
    // A reference block has at most 2^24 positions. Self copies index
    // every fourth byte, so a 64 MiB block also leaves a byte for a tag.
    // Test it in the index before fetching an unrelated source cache line.
    unsigned stride_shift = self ? 2 : 0;
    unsigned slot_shift = 64 - std::countr_zero(slots);
    auto tag = base.size() <= (1u << (24 + stride_shift)) ? 0xff000000u : 0u;
    auto hash = [](std::uint64_t value) { return std::uint32_t(value) * 0x9e3779b97f4a7c15ull; };
    auto add = [&](std::size_t j) {
        auto h = hash(word(&base[j]));
        index[h >> slot_shift] = std::uint32_t(j >> stride_shift) | (std::uint32_t(h) & tag);
    };
    if (!self) {
        for (std::size_t j = 0; j + 8 <= base.size(); ++j) add(j);
    }

    std::size_t previous_end = 0;
    for (std::size_t i = 0; i + 8 <= target.size(); ++i) {
        auto sample = word(&target[i]);
#if defined(__clang__)
#pragma clang loop unroll_count(8)
#endif
        for (unsigned r = 0; r < 8; ++r) {
            auto h = hash(sample >> r);
            auto entry = index[h >> slot_shift];
            if (((entry ^ h) & tag) || entry == UINT32_MAX) continue;
            auto j = std::size_t(entry & ~tag) << stride_shift;
            if ((word(&base[j]) ^ (sample >> r)) & mask) continue;
            auto shift = (std::int64_t(j) - std::int64_t(i)) * 8 - r;
            auto matches = [&](std::size_t pos) {
                auto bit = std::int64_t(pos) * 8 + shift;
                return bit >= 0 && bit + 8 <= std::int64_t(base.size()) * 8 &&
                       target[pos] == bit_byte(base, bit);
            };

            // The verified 32 bits cover every whole byte up to i + 4.
            auto begin = i + (r != 0);
            auto end = i + 4;
            while (begin > previous_end && matches(begin - 1)) --begin;
            auto at = j + 4 - (r != 0);
            while (end + 8 <= target.size() && at + 8 + (r != 0) <= base.size()) {
                auto src = bit_word(&base[at], (8 - r) % 8);
                auto diff = src ^ word(&target[end]);
                if (diff) {
                    end += std::countr_zero(diff) / 8;
                    break;
                }
                at += 8;
                end += 8;
            }
            while (end < target.size() && matches(end)) ++end;
            if (end - begin < (self ? 8u : 4u)) continue;
            visit(begin, end, shift);
            previous_end = end;
            i = end - 1;
            break;
        }
        if (self && i % 4 == 0 && i + 8 <= target.size()) add(i);
    }
}

inline Bytes copy_encode(View data) {
    Bytes out;
    std::size_t pending = 0;
    auto literals = [&](std::size_t end) {
        if (end == pending) return;
        write_int(out, 2 * (end - pending - 1));
        out.insert(out.end(), data.begin() + pending, data.begin() + end);
    };
    find_matches({}, data, [&](std::size_t begin, std::size_t end, std::int64_t shift) {
        literals(begin);
        write_int(out, 2 * (end - begin - 1) + 1);
        write_int(out, std::size_t(-shift));
        pending = end;
    });
    if (pending) literals(data.size());
    return out;
}

inline void expand_copy(std::span<Byte> out, std::size_t pos, std::size_t distance) {
    auto start = pos - distance;
    // Overlapping copies repeat the prefix. Double the available span each time.
    while (pos < out.size()) {
        auto n = std::min(pos - start, out.size() - pos);
        std::memcpy(out.data() + pos, out.data() + start, n);
        pos += n;
    }
}

inline void copy_decode(View input, std::span<Byte> out) {
    std::size_t pos = 0;
    while (!input.empty()) {
        auto token = read_int(input);
        auto count = (token >> 1) + 1;
        if (count > out.size() - pos) throw std::runtime_error("copy exceeds block");
        auto end = pos + count;
        if (token & 1) {
            auto distance = read_int(input);
            if (distance < 8 || distance > pos * 8 || count < 8)
                throw std::runtime_error("bad copy distance or length");
            if (distance % 8 == 0) {
                expand_copy(out.first(end), pos, distance / 8);
            } else {
                // Only batch reads wholly in the already decoded prefix.
                if constexpr (std::endian::native == std::endian::little) {
                    if (distance >= 64) {
                        for (; pos + 8 <= end; pos += 8) {
                            auto bit = pos * 8 - distance;
                            auto x = bit_word(out.data() + bit / 8, bit % 8);
                            std::memcpy(out.data() + pos, &x, 8);
                        }
                    }
                }
                for (; pos < end; ++pos) out[pos] = bit_byte(out, pos * 8 - distance);
            }
        } else {
            if (count > input.size()) throw std::runtime_error("short literal run");
            std::memcpy(out.data() + pos, input.data(), count);
            input = input.subspan(count);
        }
        pos = end;
    }
    if (pos != out.size()) throw std::runtime_error("incomplete copy block");
}

inline Bytes copy_decode(View input, std::size_t size) {
    Bytes out(size);
    copy_decode(input, out);
    return out;
}

} // namespace shove
