#pragma once

#include "fast.hpp"
#include "halfband.hpp"

namespace shove::lanes {

using ans::require;

constexpr Byte rotated = 18, wide_pcm = 19, color = 20, split_pcm = 21;
constexpr unsigned max_width = 8192, contexts = 70;

inline unsigned fold(int difference) {
    auto x = std::int8_t(difference);
    return x < 0 ? -2 * x - 1 : 2 * x;
}

inline int unfold(unsigned value) {
    require(value < 256);
    return (int(value) >> 1) ^ -int(value & 1);
}

// Isolate a concentrated eight-bit field even if it straddles the two bytes.
inline Bytes encode_words(View data, unsigned shift, Byte center) {
    Bytes out{Byte(shift), center};
    if (data.size() % 2) out.push_back(data.back());
    auto n = data.size() / 2;
    ans::Encoder coder(1, n);
    auto pos = out.size();
    out.resize(pos + n);
    for (unsigned i = 0; i < n; ++i) {
        auto word = std::rotr(std::uint16_t(sample_at(data, i)), int(shift));
        out[pos + i] = Byte(word >> 8);
        coder.put(0, fold(Byte(word) - center));
    }
    coder.finish(out);
    return out;
}

inline Bytes decode_words(View data, unsigned size) {
    ans::Reader in{data};
    auto shift = in.byte(), center = in.byte();
    auto n = size / 2;
    require(shift < 16 && n);
    Bytes out(size);
    if (size % 2) out.back() = in.byte();
    require(in.data.size() >= n);
    auto high = in.data.first(n);
    in.data = in.data.subspan(n);
    ans::Decoder coder(in, 1);
    for (unsigned i = 0; i < n; ++i) {
        auto v = Byte(center + unfold(coder.get(0)));
        auto word = std::rotl(std::uint16_t(v | (high[i] << 8)), int(shift));
        out[i * 2] = Byte(word);
        out[i * 2 + 1] = Byte(word >> 8);
    }
    coder.finish();
    return out;
}

// A wide PCM word often has a noisy low byte. Leave it out of the predictor.
inline Bytes encode_pcm(View data, unsigned skip) {
    unsigned n = (data.size() - skip) / 3;
    Bytes hi(2 * n);
    Bytes out(1 + data.size() - hi.size());
    out[0] = Byte(skip);
    std::copy_n(data.begin(), skip, out.begin() + 1);
    for (unsigned i = 0; i < n; ++i) {
        out[skip + 1 + i] = data[skip + 3 * i];
        hi[2 * i] = data[skip + 3 * i + 1];
        hi[2 * i + 1] = data[skip + 3 * i + 2];
    }
    std::copy(data.begin() + skip + 3 * n, data.end(), out.begin() + 1 + skip + n);
    auto encoded = numeric::encode(hi);
    out.insert(out.end(), encoded.begin(), encoded.end());
    return out;
}

inline Bytes decode_pcm(View data, unsigned size) {
    require(!data.empty() && data[0] <= 2 && size >= data[0] + 3u);
    unsigned skip = data.front();
    unsigned n = (size - skip) / 3;
    unsigned split = 1 + size - 2 * n;
    require(data.size() > split);
    auto hi = numeric::decode(data.subspan(split), 2 * n);
    Bytes out(size);
    std::copy_n(data.begin() + 1, skip, out.begin());
    for (unsigned i = 0; i < n; ++i) {
        out[skip + 3 * i] = data[1 + skip + i];
        out[skip + 3 * i + 1] = hi[2 * i];
        out[skip + 3 * i + 2] = hi[2 * i + 1];
    }
    std::copy(data.begin() + 1 + skip + n, data.begin() + split, out.begin() + skip + 3 * n);
    return out;
}

// The odd frame is predictable from both sides when the upper band is empty.
inline Bytes encode_split(View data, unsigned skip, parallel::Budget budget = {}) {
    require(skip <= 2 && data.size() >= skip + 12);
    unsigned pairs = (data.size() - skip) / 12;
    Bytes even(6 * pairs);
    for (unsigned i = 0; i < pairs; ++i)
        std::memcpy(&even[6 * i], &data[skip + 12 * i], 6);
    // Coding the even frames and predicting the odd ones only read "even".
    auto launch = budget.cpu > 1 && pairs >= 16384 ? std::launch::async : std::launch::deferred;
    auto task = std::async(launch, encode_pcm, View(even), 0u);
    Bytes packed;
    auto pack_even = [&] {
        if (launch == std::launch::deferred) packed = task.get();
    };
    ans::Encoder coder(3, 6 * pairs);
    halfband::interpolate(even, 1, budget, pack_even, [&](unsigned i, int predicted) {
        auto p = &data[skip + 12 * (i / 2) + 6 + 3 * (i & 1)];
        int e = halfband::wrap(halfband::sample(p) - predicted);
        unsigned u = e < 0 ? -2 * e - 1 : 2 * e;
        coder.put(0, std::min(u, 255u));
        if (u >= 255) {
            coder.put(1, u >> 8);
            coder.put(2, u & 255);
        }
    });
    if (task.valid()) packed = task.get();
    Bytes out{Byte(skip)};
    out.insert(out.end(), data.begin(), data.begin() + skip);
    out.insert(out.end(), data.begin() + skip + 12 * pairs, data.end());
    write_int(out, packed.size());
    out.insert(out.end(), packed.begin(), packed.end());
    coder.finish(out);
    return out;
}

inline Bytes decode_split(View data, unsigned size, parallel::Budget budget = {}) {
    ans::Reader in{data};
    unsigned skip = in.byte();
    require(skip <= 2 && size >= skip + 12);
    unsigned pairs = (size - skip) / 12;
    Bytes out(size);
    for (unsigned i = 0; i < skip; ++i) out[i] = in.byte();
    for (unsigned i = skip + 12 * pairs; i < size; ++i) out[i] = in.byte();
    auto n = read_int(in.data);
    require(n && n < in.data.size() && in.data.front() == 0);
    unsigned workers = std::clamp(pairs / 16384, 1u, std::clamp(budget.cpu, 1u, parallel::limit));
    auto launch = workers > 1 ? std::launch::async : std::launch::deferred;
    auto task = std::async(launch, decode_pcm, in.data.first(n), 6 * pairs);
    in.data = in.data.subspan(n);
    ans::Decoder coder(in, 3);
    auto error = [&] {
        unsigned u = coder.get(0);
        require(u <= 255);
        if (u == 255) {
            unsigned high = coder.get(1), low = coder.get(2);
            u = (high << 8) | low;
            require(low < 256 && u >= 255);
        }
        return (int(u) >> 1) ^ -int(u & 1);
    };
    auto frame = [&](unsigned i) { return &out[skip + 12 * (i / 2) + 3 * (i & 1)]; };
    auto store = [](Byte* p, int x) {
        p[0] = Byte(x);
        p[1] = Byte(x >> 8);
        p[2] = Byte(x >> 16);
    };
    // While the even stream decodes, stage signed errors in the output
    // positions of the odd samples. No additional residual buffer is needed.
    bool staged = false;
    auto stage = [&] {
        if (staged) return; // The Metal callback may follow CPU staging.
        for (unsigned i = 0; i < 2 * pairs; ++i) store(frame(i) + 6, error());
        staged = true;
    };
    if (workers > 1) stage();
    auto even = task.get();
    halfband::interpolate(even, workers, budget, stage, [&](unsigned i, int predicted) {
        auto p = frame(i);
        int e = staged ? halfband::sample(p + 6) : error();
        std::memcpy(p, &even[3 * i], 3);
        store(p + 6, predicted + e);
    });
    coder.finish();
    return out;
}

// Decode G, R-G, B-G in order. The previous error predicts the next scale.
template<class Coder>
inline void pixels(auto& data, unsigned skip, unsigned width, Coder& coder) {
    constexpr bool encode = std::is_same_v<Coder, ans::Encoder>;
    using Pixel = std::array<int, 3>;
    std::vector<Pixel> row(width);
    unsigned x = 0;
    Pixel left{}, diag{};
    for (unsigned i = skip; i + 3 <= data.size(); i += 3) {
        Pixel v;
        auto top = row[x];
        if constexpr (encode) {
            v[0] = data[i + 1];
            v[1] = std::int8_t(data[i] - v[0]);
            v[2] = std::int8_t(data[i + 2] - v[0]);
        }
        unsigned scale = 0;
        int error = 0;
        for (int j = 0; j < 3; ++j) {
            int a = left[j], b = top[j], c = diag[j];
            if (j) {
                a = c + std::int8_t(a - c);
                b = c + std::int8_t(b - c);
            }
            int p = std::clamp(a + b - c, std::min(a, b), std::max(a, b));
            if (j == 2) p += (3 * error + 4) >> 3;
            unsigned edge = std::bit_width(unsigned(std::abs(a - c) + std::abs(b - c)));
            unsigned ctx = j == 0 ? edge : 10 + edge + 10 * scale;
            unsigned value;
            if constexpr (encode) {
                value = fold(v[j] - p);
                coder.put(ctx, value);
            } else {
                value = coder.get(ctx);
                int y = p + unfold(value);
                v[j] = j == 0 ? int(Byte(y)) : int(std::int8_t(y));
            }
            if (j == 1) error = std::int8_t(v[j] - p);
            scale = std::min<unsigned>(5, std::bit_width(value));
        }
        if constexpr (!encode) {
            data[i] = Byte(v[0] + v[1]);
            data[i + 1] = Byte(v[0]);
            data[i + 2] = Byte(v[0] + v[2]);
        }
        diag = top;
        row[x] = left = v;
        if (++x == width) x = 0;
    }
}

inline Bytes encode_color(View data, unsigned skip, unsigned width) {
    Bytes out{Byte(skip)};
    ans::put16(out, width);
    auto tail = (data.size() - skip) % 3;
    out.insert(out.end(), data.begin(), data.begin() + skip);
    out.insert(out.end(), data.end() - tail, data.end());
    ans::Encoder coder(contexts, data.size());
    pixels(data, skip, width, coder);
    coder.finish(out);
    return out;
}

inline Bytes decode_color(View data, unsigned size) {
    ans::Reader in{data};
    unsigned skip = in.byte(), width = in.word();
    require(skip <= 2 && size >= skip + 3 && width && width <= max_width);
    Bytes out(size);
    for (unsigned i = 0; i < skip; ++i) out[i] = in.byte();
    for (unsigned i = size - (size - skip) % 3; i < size; ++i) out[i] = in.byte();
    ans::Decoder coder(in, contexts);
    pixels(out, skip, width, coder);
    coder.finish();
    return out;
}

// A fixed sampling interval can follow a diagonal and miss most of the picture.
inline unsigned row_width(View data, unsigned skip) {
    unsigned limit = std::min<unsigned>(max_width, data.size() / 12);
    auto point = [&](unsigned t) {
        unsigned room = (data.size() - skip) / 3 - limit;
        auto off = (std::uint64_t(t * 0x9e3779b9u) * room) >> 32;
        return 3 * (limit + off) + skip + 1;
    };
    auto distance = [&](unsigned i, unsigned d) {
        return std::min(32, std::abs(int(data[i]) - data[i - 3 * d]));
    };
    std::vector<unsigned> costs(limit + 1);
    for (unsigned t = 1; t <= 128; ++t) {
        auto i = point(t);
        for (unsigned d = 1; d <= limit; ++d) costs[d] += distance(i, d);
    }
    unsigned best = std::min_element(costs.begin() + 16, costs.end()) - costs.begin();
    if (costs[best] >= 4 * costs[1]) return 0;
    unsigned cost = UINT32_MAX, width = 0;
    for (unsigned d = best - 3; d <= std::min(limit, best + 3); ++d) {
        unsigned v = 0;
        for (unsigned t = 1; t <= 2048; ++t) v += distance(point(t), d);
        if (v < cost) {
            cost = v;
            width = d;
        }
    }
    return width;
}

struct Layout {
    Byte mode = raw;
    unsigned shift = 0, param = 0;

    Bytes encode(View data, parallel::Budget budget = {}) const {
        if (mode == rotated) return encode_words(data, shift, Byte(param));
        if (mode == wide_pcm) return encode_pcm(data, shift);
        if (mode == split_pcm) return encode_split(data, shift, budget);
        require(mode == color && param && param <= max_width);
        return encode_color(data, shift, param);
    }
};

inline Layout detect(View data) {
    constexpr unsigned size = 6 * 4096;
    if (data.size() < 65536) return {};
    auto b = data.subspan((data.size() - size) / 12 * 6, size);
    Histogram triples[3]{}, pairs[2]{};
    unsigned step = 0, adjacent = 0, edge[3]{}, change[3]{};
    for (unsigned i = 6; i < size; ++i) {
        ++triples[i % 3][b[i]];
        ++pairs[i % 2][b[i]];
        change[i % 3] += std::abs(std::int8_t(b[i] - b[i - 6]));
        step += std::abs(int(b[i]) - b[i - 3]);
        adjacent += std::abs(int(b[i]) - b[i - 1]);
        edge[i % 3] += std::abs(int(b[i]) - b[i - 3] - b[i - 1] + b[i - 4]);
    }
    for (unsigned i = 0; i < 3; ++i) {
        if (change[i] > size * 2 && 4 * change[(i + 2) % 3] < change[(i + 1) % 3] &&
            halfband::likely(b.subspan(i))) return {split_pcm, i};
    }
    // Channel differences change less inside a pixel than across its boundary.
    unsigned skip = std::max_element(edge, edge + 3) - edge;
    if (step < size * 42 && (2 * edge[skip] > edge[0] + edge[1] + edge[2] || 2 * step < adjacent)) {
        if (auto w = row_width(data, skip)) return {color, skip, w};
    }
    constexpr auto third = size / 3;
    for (unsigned i = 0; i < 3; ++i) {
        if (collisions(triples[i]) < third * third / 155 &&
            4 * change[(i + 2) % 3] < change[(i + 1) % 3]) return {wide_pcm, i};
    }

    constexpr auto half = size / 2;
    auto first = collisions(pairs[0]), second = collisions(pairs[1]);
    if (std::min(first, second) > half * half / 145 || std::max(first, second) < half * half / 48) return {};
    unsigned best = UINT32_MAX, selected = 0, center = 0;
    for (unsigned shift = 0; shift < 16; ++shift) {
        Histogram freq{};
        for (unsigned i = 0; i < half; i += 3)
            ++freq[Byte(std::rotr(std::uint16_t(sample_at(b, i)), int(shift)))];
        // A random sign bit can split the histogram into two distant peaks.
        int peak = std::max_element(freq.begin(), freq.end()) - freq.begin();
        unsigned cost = 0;
        for (int i = 0; i < 256; ++i) cost += freq[i] * std::bit_width(fold(i - peak));
        if (cost < best) {
            best = cost;
            selected = shift;
            center = peak;
        }
    }
    if (selected >= 8 && (center < 20 || center >= 236)) return {};
    return {rotated, selected, center};
}

inline Layout choose(View data) {
    auto pick = detect(data);
    if (!pick.mode) return {};
    unsigned n = std::min<unsigned>(data.size(), 98304);
    auto sample = data.subspan((data.size() - n) / 12 * 6, n);
    auto old = fast::pack(Bytes(sample.begin(), sample.end()));
    if (pick.mode == rotated && old.mode == fast::samples) return {};
    if (pick.mode == split_pcm) {
        auto plain = encode_pcm(sample, pick.shift).size();
        // Require a larger win to pay for the long interpolation filter.
        if (pick.encode(sample).size() + n / 64 < std::min(old.data.size(), plain)) return pick;
        return plain + n / 256 < old.data.size() ? Layout{wide_pcm, pick.shift} : Layout{};
    }
    return pick.encode(sample).size() + n / 256 < old.data.size() ? pick : Layout{};
}

} // namespace shove::lanes
