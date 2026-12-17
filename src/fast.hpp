#pragma once

#include "block.hpp"
#include "numeric.hpp"
#include "sorted.hpp"

namespace shove::fast {

constexpr Byte runs = 4, samples = 5;
constexpr unsigned max_period = 512, tile_size = 16384, tiled = max_period + 1;
constexpr unsigned decimal_filter = 2 * max_period + 1;

inline void transform(std::span<Byte> data, unsigned filter, bool inverse) {
    ans::require(filter <= 2 * max_period && filter != tiled);
    if (!filter) return;
    if (filter == 1) {
        // A signed 25-bit relative branch stays in the same 00/ff class.
        for (unsigned i = 0; i + 4 < data.size(); ++i) {
            if ((data[i] & 0xfe) != 0xe8) continue;
            if (data[i + 4] == 0 || data[i + 4] == 255) {
                unsigned v = data[i + 1] | (data[i + 2] << 8) | (data[i + 3] << 16)
                             | ((data[i + 4] & 1u) << 24);
                v = inverse ? v - (i + 5) : v + (i + 5);
                data[i + 1] = Byte(v);
                data[i + 2] = Byte(v >> 8);
                data[i + 3] = Byte(v >> 16);
                data[i + 4] = Byte(-((v >> 24) & 1));
            }
            i += 4;  // Both directions skip the operand even if left untouched.
        }
    } else if (filter <= max_period) {
        if (inverse) {
            for (unsigned i = filter; i < data.size(); ++i) data[i] += data[i - filter];
        } else {
            for (unsigned i = data.size(); i-- > filter;) data[i] -= data[i - filter];
        }
    } else {
        auto period = filter - max_period;
        Bytes tmp(data.size());
        unsigned k = 0;
        for (unsigned col = 0; col < period; ++col) {
            for (unsigned i = col; i < data.size(); i += period) {
                if (inverse) tmp[i] = data[k++];
                else tmp[k++] = data[i];
            }
        }
        std::copy(tmp.begin(), tmp.end(), data.begin());
    }
}

// Distribute probes across the block. A single table in an archive of mixed
// data must not decide how to lay out the entire block.
inline Bytes probe(View data) {
    auto part = std::min<std::size_t>(tile_size, data.size() / 3) & ~std::size_t{3};
    Bytes sample;
    sample.reserve(3 * part);
    for (unsigned i : {1u, 3u, 5u}) {
        auto pos = (data.size() - part) * i / 6;
        auto slice = data.subspan(pos & ~std::size_t{3}, part);
        sample.insert(sample.end(), slice.begin(), slice.end());
    }
    return sample;
}

inline bool signal(View sample) {
    unsigned d1 = 0, d2 = 0, varying = 0;
    Histogram even{}, odd{};
    for (unsigned i = 2; i < sample.size() / 2; ++i) {
        ++even[sample[i * 2]];
        ++odd[sample[i * 2 + 1]];
        int v = sample_at(sample, i);
        unsigned a = std::abs(int(std::int16_t(v - sample_at(sample, i - 1))));
        unsigned b = std::abs(int(std::int16_t(v - sample_at(sample, i - 2))));
        d1 += std::bit_width(a);
        d2 += std::bit_width(b);
        varying += std::min(a, b) != 0;
    }
    return std::min(d1, d2) < 7 * sample.size() / 2 && varying > sample.size() / 8
           && collisions(odd) * 2 > collisions(even) * 3;
}

// Approximate the cost of a tile by its byte entropy and misses when
// predicting a byte from the previous occurrence of its four-byte prefix.
inline std::size_t estimate(View data) {
    Histogram freq{};
    std::array<Byte, 4096> last{};
    unsigned key = 0, misses = 0;
    for (Byte b : data) {
        auto& predicted = last[(key * 0x9e3779b9u) >> 20];
        misses += b != predicted;
        predicted = b;
        ++freq[b];
        key = (key << 8) | b;
    }
    std::size_t bits = misses * 8;
    for (unsigned n : freq) bits += n * (std::bit_width(data.size()) - std::bit_width(n));
    return bits;
}

inline unsigned choose(View sample, bool local) {
    if (!local) {
        unsigned branches = 0, other = 0;
        for (unsigned i = 0; i + 4 < sample.size(); ++i) {
            if ((sample[i] & 0xfe) != 0xe8) continue;
            if (sample[i + 4] == 0 || sample[i + 4] == 255) ++branches;
            else ++other;
            i += 4;
        }
        if (branches > sample.size() / 200 && branches > other) return 1;
        auto candidate = candidate_filter(sample);
        if (candidate >= decimals) {
            Bytes trial(sample.begin(), sample.end());
            filter_decimals(trial, candidate - decimals + 1, false);
            if (sorted::encode(trial).size() < sorted::encode(sample).size())
                return decimal_filter + candidate - decimals;
        }
    }

    unsigned limit = local ? 64 : max_period;
    unsigned windows = local ? 1 : 3;
    unsigned count = 2048 * windows;
    const Byte* points[3];
    for (unsigned i = 0; i < windows; ++i)
        points[i] = sample.data() + sample.size() * (2 * i + 1) / (2 * windows) - 1024;
    auto matches = [&](unsigned d) {
        unsigned equal = 0;
        for (unsigned k = 0; k < windows; ++k) {
            auto p = points[k];
            for (unsigned i = 0; i < 2048; ++i) equal += p[i] == (p - d)[i];
        }
        return equal;
    };
    unsigned best = std::max(local ? count / 4 : count * 2 / 5, matches(1) + count / 32);
    unsigned period = 0;
    for (unsigned d = 2; d <= limit; ++d) {
        unsigned score = matches(d);
        if (score > best) {
            best = score;
            period = d;
        }
    }
    if (!period) return 0;

    // Long runs of aligned spaces can look like records. Check real coding cost.
    unsigned filter = 0;
    auto cost = local ? estimate(sample) * 86 / 100 : sorted::encode(sample).size();
    for (auto f : {period, period + max_period}) {
        Bytes changed(sample.begin(), sample.end());
        transform(changed, f, false);
        auto amount = local ? estimate(changed) : sorted::encode(changed).size();
        if (amount < cost) {
            cost = amount;
            filter = f;
        }
    }
    return filter;
}

inline void apply(Bytes& data, unsigned filter, View map, bool inverse) {
    if (filter >= decimal_filter) {
        ans::require(filter < decimal_filter + max_stride);
        return filter_decimals(data, filter - decimal_filter + 1, inverse);
    }
    if (filter != tiled) return transform(data, filter, inverse);
    for (unsigned i = 0; i < map.size(); ++i) {
        auto part = std::span<Byte>(data).subspan(i * tile_size, tile_size);
        unsigned stride = map[i] & 127;
        ans::require(!map[i] || (stride >= 2 && stride <= 64));
        transform(part, stride + (map[i] >> 7) * max_period, inverse);
    }
}

// Uniform histograms can hide copies shifted by a few bits. Probe the bits
// following a run of zeroes before paying for the full eight-phase match index.
inline bool repeated(View data) {
    if (data.size() < tile_size) return true;
    std::array<std::uint32_t, 16384> seen{};
    unsigned hits = 0;
    for (unsigned i = 0; i + 8 <= data.size(); ++i) {
        if (data[i] || (i && !data[i - 1])) continue;
        auto x = word(&data[i]);
        auto zeros = std::countr_zero(x);
        if (zeros > 23) continue;
        auto key = std::uint32_t(x >> zeros);
        auto& prior = seen[(key * 0x9e3779b9u) >> 18];
        if (std::exchange(prior, key) == key && ++hits >= 2 + data.size() / 65536) return true;
    }
    return false;
}

inline Block pack(Bytes data) {
    if (data.size() <= 12) return {raw, std::move(data)};
    for (unsigned d = 1; d <= std::min<std::size_t>(max_period, data.size() / 2); ++d) {
        if (d + 8 > data.size() || word(data.data()) != word(data.data() + d)) continue;
        if (!std::memcmp(data.data(), data.data() + d, data.size() - d)) {
            Bytes out;
            write_int(out, 2 * (d - 1));
            out.insert(out.end(), data.begin(), data.begin() + d);
            write_int(out, 2 * (data.size() - d - 1) + 1);
            write_int(out, 8 * d);
            return {copies, std::move(out)};
        }
        break;
    }
    if (data.size() < 4096 || noisy(data)) {
        if (!repeated(data)) return {raw, std::move(data)};
        auto encoded = copy_encode(data);
        if (!encoded.empty() && encoded.size() < (data.size() < 4096 ? data.size() / 2 : data.size()))
            return {copies, std::move(encoded)};
        if (data.size() >= 4096) return {raw, std::move(data)};
    }

    auto sample = data.size() >= tile_size ? probe(data) : Bytes{};
    if (!sample.empty() && signal(sample)) {
        auto encoded = numeric::encode(data);
        if (encoded.size() < data.size()) return {samples, std::move(encoded)};
        return {raw, std::move(data)};
    }
    auto filter = sample.empty() ? 0 : choose(sample, false);
    Bytes map;
    if (!filter && data.size() >= 2 * tile_size) {
        for (unsigned i = 0; i + tile_size <= data.size(); i += tile_size) {
            auto f = choose(View(data).subspan(i, tile_size), true);
            map.push_back(Byte(f > max_period ? 128 + f - max_period : f));
            if (f) filter = tiled;
        }
        if (!filter) map.clear();
    }
    apply(data, filter, map, false);
    auto encoded = sorted::encode(data);
    if (encoded.size() + map.size() + 2 < data.size()) {
        encoded.insert(encoded.end(), map.begin(), map.end());
        ans::put16(encoded, filter);
        return {runs, std::move(encoded)};
    }
    apply(data, filter, map, true);
    return {raw, std::move(data)};
}

inline Bytes unpack(Block block, std::size_t size) {
    if (block.mode == raw) return std::move(block.data);
    if (block.mode == copies) return copy_decode(block.data, size);
    if (block.mode == samples) return numeric::decode(block.data, size);
    if (block.mode != runs) throw std::runtime_error("unknown fast block mode");
    View data = block.data;
    ans::require(data.size() >= 2);
    unsigned filter = sample_at(data.last(2), 0);
    auto entries = filter == tiled ? size / tile_size : 0;
    ans::require(data.size() >= entries + 2 && (filter != tiled || entries));
    data = data.first(data.size() - 2);
    auto output = sorted::decode(data.first(data.size() - entries), size);
    apply(output, filter, data.last(entries), true);
    return output;
}

} // namespace shove::fast
