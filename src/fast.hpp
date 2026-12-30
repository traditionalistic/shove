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
                unsigned v =
                    data[i + 1] | (data[i + 2] << 8) | (data[i + 3] << 16) | ((data[i + 4] & 1u) << 24);
                v = inverse ? v - (i + 5) : v + (i + 5);
                data[i + 1] = Byte(v);
                data[i + 2] = Byte(v >> 8);
                data[i + 3] = Byte(v >> 16);
                data[i + 4] = Byte(-((v >> 24) & 1));
            }
            i += 4; // Skip the operand even if it was left unchanged.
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
                if (inverse)
                    tmp[i] = data[k++];
                else
                    tmp[k++] = data[i];
            }
        }
        std::copy(tmp.begin(), tmp.end(), data.begin());
    }
}

// Sample three regions so a single table cannot dominate a mixed block.
inline Bytes probe(View data, unsigned limit = tile_size) {
    auto part = std::min<std::size_t>(limit, data.size() / 3) & ~std::size_t{3};
    Bytes sample;
    sample.reserve(3 * part);
    for (unsigned i : {1u, 3u, 5u}) {
        auto pos = (data.size() - part) * i / 6;
        auto slice = data.subspan(pos & ~std::size_t{3}, part);
        sample.insert(sample.end(), slice.begin(), slice.end());
    }
    return sample;
}

// Reversing the input lets BWT group symbols by preceding bytes.
inline bool prefer_reverse(View data) {
    auto sample = probe(data, 4096);
    unsigned zeros = 0, controls = 0;
    for (Byte b : sample) {
        zeros += b == 0;
        controls += (b > 0 && b < 9) || (b > 13 && b < 32);
    }
    if (std::min(zeros, controls) <= sample.size() / 32) return false;
    auto forward = sorted::encode(sample).size();
    std::reverse(sample.begin(), sample.end());
    return sorted::encode(sample).size() < forward;
}

inline bool signal(View sample) {
    unsigned varying = 0;
    Histogram even{}, odd{};
    for (unsigned i = 2; i < sample.size() / 2; ++i) {
        ++even[sample[i * 2]];
        ++odd[sample[i * 2 + 1]];
        auto v = sample_at(sample, i);
        varying += v != sample_at(sample, i - 1) && v != sample_at(sample, i - 2);
    }
    return varying > sample.size() / 8 && collisions(odd) * 2 > collisions(even) * 3;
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

inline unsigned find_period(View sample, bool local) {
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
            // At most 32 hits per lane. Byte counters let the compiler
            // vectorize the comparisons and widen only for the final sum.
            std::array<Byte, 64> lanes{};
            for (unsigned i = 0; i < 2048; i += lanes.size()) {
                for (unsigned j = 0; j < lanes.size(); ++j) lanes[j] += p[i + j] == (p - d)[i + j];
            }
            for (auto hits : lanes) equal += hits;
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
    return period;
}

inline bool has_branches(View sample) {
    unsigned branches = 0, other = 0;
    for (unsigned i = 0; i + 4 < sample.size(); ++i) {
        if ((sample[i] & 0xfe) != 0xe8) continue;
        if (sample[i + 4] == 0 || sample[i + 4] == 255)
            ++branches;
        else
            ++other;
        i += 4;
    }
    return branches > sample.size() / 200 && branches > other;
}

inline unsigned choose(View sample, bool local) {
    if (!local) {
        if (has_branches(sample)) return 1;
        auto candidate = candidate_filter(sample);
        if (candidate >= decimals) {
            Bytes trial(sample.begin(), sample.end());
            filter_decimals(trial, candidate - decimals + 1, false);
            if (sorted::encode(trial).size() < sorted::encode(sample).size())
                return decimal_filter + candidate - decimals;
        }
    }

    auto period = find_period(sample, local);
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
    auto probe = [&](unsigned i) {
        if (data[i] || (i && !data[i - 1])) return false;
        auto x = word(&data[i]);
        auto zeros = std::countr_zero(x);
        if (zeros > 23) return false;
        auto key = std::uint32_t(x >> zeros);
        auto& prior = seen[(key * 0x9e3779b9u) >> 18];
        return std::exchange(prior, key) == key && ++hits >= 2 + data.size() / 65536;
    };
    // Even the last candidate in the word needs eight readable bytes.
    unsigned i = 0;
    for (; i + 15 <= data.size(); i += 8) {
        auto x = word(&data[i]);
        auto mask = (x - sorted::ones) & ~x & (128 * sorted::ones);
        while (mask) {
            if (probe(i + std::countr_zero(mask) / 8)) return true;
            mask &= mask - 1;
        }
    }
    for (; i + 8 <= data.size(); ++i) {
        if (probe(i)) return true;
    }
    return false;
}

inline Bytes encode_periodic(View data) {
    for (unsigned d = 1; d <= std::min<std::size_t>(max_period, data.size() / 2); ++d) {
        if (d + 8 > data.size() || word(data.data()) != word(data.data() + d)) continue;
        if (!std::memcmp(data.data(), data.data() + d, data.size() - d)) {
            Bytes out;
            write_int(out, 2 * (d - 1));
            out.insert(out.end(), data.begin(), data.begin() + d);
            write_int(out, 2 * (data.size() - d - 1) + 1);
            write_int(out, 8 * d);
            return out;
        }
        break;
    }
    return {};
}

template<class Model = sorted::History>
inline Block pack(Bytes data, unsigned budget = 1) {
    if (data.size() <= 12) return {raw, std::move(data)};
    auto periodic = encode_periodic(data);
    if (!periodic.empty()) return {copies, std::move(periodic)};
    if (data.size() < 4096 || noisy(data)) {
        if (!repeated(data)) return {raw, std::move(data)};
        auto encoded = copy_encode(data);
        if (!encoded.empty() && encoded.size() < (data.size() < 4096 ? data.size() / 2 : data.size()))
            return {copies, std::move(encoded)};
        if (data.size() >= 4096) return {raw, std::move(data)};
    }

    auto sample = data.size() >= tile_size ? probe(data) : Bytes{};
    // Tables of small integers can look like a waveform but sort much better.
    if (!sample.empty() && signal(sample) &&
        numeric::encode(sample).size() < sorted::encode(sample).size()) {
        auto encoded = numeric::encode<std::is_same_v<Model, sorted::Striped>>(data, budget);
        if (encoded.size() < data.size()) return {samples, std::move(encoded)};
        return {raw, std::move(data)};
    }
    auto filter = sample.empty() ? 0 : choose(sample, false);
    Bytes map;
    if (!filter && data.size() >= 2 * tile_size) {
        unsigned tiles = data.size() / tile_size;
        map.resize(tiles);
        parallel::for_each(tiles, budget, [&](unsigned i) {
            auto f = choose(View(data).subspan(i * tile_size, tile_size), true);
            map[i] = Byte(f > max_period ? 128 + f - max_period : f);
        });
        if (std::any_of(map.begin(), map.end(), [](Byte f) { return f != 0; })) filter = tiled;
        if (!filter) map.clear();
    }
    apply(data, filter, map, false);
    bool reverse = std::is_same_v<Model, sorted::Striped> && prefer_reverse(data);
    auto encoded = sorted::encode<Model>(data, budget, reverse);
    if (encoded.size() + map.size() + 2 < data.size()) {
        encoded.insert(encoded.end(), map.begin(), map.end());
        ans::put16(encoded, filter);
        return {runs, std::move(encoded)};
    }
    apply(data, filter, map, true);
    return {raw, std::move(data)};
}

template<class Model = sorted::History>
inline Bytes unpack(Block block, std::size_t size, unsigned workers = 1) {
    if (block.mode == raw) return std::move(block.data);
    if (block.mode == copies) return copy_decode(block.data, size);
    if (block.mode == samples)
        return numeric::decode<std::is_same_v<Model, sorted::Striped>>(block.data, size, workers);
    if (block.mode != runs) throw std::runtime_error("unknown fast block mode");
    View data = block.data;
    ans::require(data.size() >= 2);
    unsigned filter = sample_at(data.last(2), 0);
    auto entries = filter == tiled ? size / tile_size : 0;
    ans::require(data.size() >= entries + 2 && (filter != tiled || entries));
    data = data.first(data.size() - 2);
    auto output = sorted::decode<Model>(data.first(data.size() - entries), size, workers);
    apply(output, filter, data.last(entries), true);
    return output;
}

} // namespace shove::fast
