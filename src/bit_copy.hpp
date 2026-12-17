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

inline void write_int(Bytes& out, std::size_t n) {
    while (n >= 128) {
        out.push_back(Byte(n | 128));
        n >>= 7;
    }
    out.push_back(Byte(n));
}

inline std::uint64_t read_int(View& input) {
    std::uint64_t value = 0;
    for (int shift = 0; shift <= 28 && !input.empty(); shift += 7) {
        Byte b = input.front();
        input = input.subspan(1);
        if (shift && !b) break;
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
    auto slot = [slots](std::uint64_t value) {
        auto hash = (value & mask) * 0x9e3779b97f4a7c15ULL;
        return hash >> (64 - std::countr_zero(slots));
    };
    if (!self) {
        for (std::size_t j = 0; j + 8 <= base.size(); ++j)
            index[slot(word(&base[j]))] = std::uint32_t(j);
    }

    std::size_t previous_end = 0;
    for (std::size_t i = 0; i + 8 <= target.size(); ++i) {
        auto sample = word(&target[i]);
        for (unsigned r = 0; r < 8; ++r) {
            auto j = index[slot(sample >> r)];
            if (j == UINT32_MAX || ((word(&base[j]) ^ (sample >> r)) & mask)) continue;
            auto shift = (std::int64_t(j) - std::int64_t(i)) * 8 - r;
            auto matches = [&](std::size_t pos) {
                auto bit = std::int64_t(pos) * 8 + shift;
                return bit >= 0 && bit + 8 <= std::int64_t(base.size()) * 8 &&
                       target[pos] == bit_byte(base, bit);
            };

            auto begin = i + (r != 0);
            auto end = begin;
            while (begin > previous_end && matches(begin - 1)) --begin;
            while (end < target.size() && matches(end)) ++end;
            if (end - begin < (self ? 8u : 4u)) continue;
            visit(begin, end, shift);
            previous_end = end;
            i = end - 1;
            break;
        }
        if (self && i % 4 == 0 && i + 8 <= target.size())
            index[slot(word(&target[i]))] = std::uint32_t(i);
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

inline Bytes copy_decode(View input, std::size_t size) {
    Bytes out;
    out.reserve(size);
    while (!input.empty()) {
        auto token = read_int(input);
        auto count = (token >> 1) + 1;
        if (count > size - out.size()) throw std::runtime_error("copy exceeds block");
        if (token & 1) {
            auto distance = read_int(input);
            if (distance < 8 || distance > out.size() * 8 || count < 8)
                throw std::runtime_error("bad copy distance or length");
            if (distance % 8 == 0) {
                auto start = out.size() - std::size_t(distance / 8);
                auto pos = out.size();
                out.resize(pos + count);
                // Overlapping copies repeat the prefix. Double the available span each time.
                while (pos < out.size()) {
                    auto n = std::min(pos - start, out.size() - pos);
                    std::memcpy(out.data() + pos, out.data() + start, n);
                    pos += n;
                }
            } else {
                for (std::size_t i = 0; i < count; ++i)
                    out.push_back(bit_byte(out, out.size() * 8 - distance));
            }
        } else {
            if (count > input.size()) throw std::runtime_error("short literal run");
            out.insert(out.end(), input.begin(), input.begin() + count);
            input = input.subspan(count);
        }
    }
    if (out.size() != size) throw std::runtime_error("incomplete copy block");
    return out;
}

} // namespace shove
