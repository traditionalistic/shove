#pragma once

#include "ans.hpp"

namespace shove::bilevel {

constexpr unsigned min_stride = 16, max_stride = 2048, min_rows = 8;

inline void check_stride(std::size_t size, unsigned pitch) {
    if (pitch < min_stride || pitch > max_stride || size % pitch || size / pitch < min_rows)
        throw std::runtime_error("invalid bitmap stride");
}

// For independent bits the expected number of changes is 2p(1-p) per bit.
// A scan should have considerably fewer changes both across and down the page.
inline unsigned stride(View data) {
    if (data.size() < 4096) return 0;
    unsigned bound = std::min<std::size_t>(max_stride, data.size() / min_rows);
    auto step = (data.size() / 32768) | 1u;
    std::uint64_t bits = 0, ones = 0, horizontal = 0;
    for (auto i = std::size_t(bound); i < data.size(); i += step) {
        unsigned b = data[i];
        unsigned previous = (b >> 1) | ((data[i - 1] & 1u) << 7);
        horizontal += std::popcount(b ^ previous);
        ones += std::popcount(b);
        bits += 8;
    }
    auto cutoff = 6 * ones * (bits - ones) / (5 * bits);
    if (horizontal >= cutoff) return 0;

    unsigned best = 0;
    for (unsigned pitch = min_stride; pitch <= bound; ++pitch) {
        if (data.size() % pitch) continue;
        unsigned changes = 0;
        for (auto i = std::size_t(bound); i < data.size() && changes < cutoff; i += step)
            changes += std::popcount(unsigned(data[i] ^ data[i - pitch]));
        if (changes < cutoff) {
            best = pitch;
            cutoff = changes;
        }
    }
    return best;
}

struct Counter {
    std::uint16_t counts[2]{};

    int signal() const {
        auto numerator = std::uint64_t(counts[1]) * 262144 + 32768;
        return tables.logit[numerator / (4 * (counts[0] + counts[1]) + 1)];
    }

    void learn(int bit) {
        if (++counts[bit] == 32768) {
            for (auto& n : counts) n = (n + 1) / 2;
        }
    }
};

// Each vertical neighbour is a nine-bit strip centred on the pixel at bit 4.
// The most recent pixel of the current row is bit 0 of left.
class Model {
    static constexpr int contexts = 14;
    using Weights = std::array<int, contexts>;
    std::array<std::vector<Counter>, contexts> history;
    Weights global{};
    Weights local[256]{};

public:
    Model() {
        constexpr unsigned lengths[contexts] = {4, 7, 10, 12, 16, 19, 14, 13, 16, 15, 12, 17, 16, 16};
        for (int i = 0; i < contexts; ++i) history[i].resize(1u << lengths[i]);
        global.fill(65536 / contexts);
    }

    template<bool reading>
    int code(RangeCoder<reading>& coder, unsigned left, unsigned a, unsigned b, unsigned c, unsigned d,
             unsigned e, int value) {
        unsigned top3 = a >> 3 & 7, top5 = a >> 2 & 31;
        unsigned mid3 = b >> 3 & 7, mid5 = b >> 2 & 31, far3 = c >> 3 & 7;
        unsigned near = (left & 1) | top3 << 1;
        unsigned group = (left & 3) | top3 << 2 | mid3 << 5;
        unsigned keys[contexts] = {
            near,
            (left & 3) | top5 << 2,
            (left & 3) | top5 << 2 | mid3 << 7,
            (left & 7) | top5 << 3 | mid3 << 8 | ((c >> 4) & 1) << 11,
            (left & 15) | (a >> 1 & 127) << 4 | mid5 << 11,
            (left & 15) | (a >> 1 & 127) << 4 | mid5 << 11 | far3 << 16,
            (left & 31) | (a & 511) << 5,
            (left & 3) | top3 << 2 | mid5 << 5 | far3 << 10,
            near | mid3 << 4 | far3 << 7 | ((d >> 3) & 7) << 10 | ((e >> 3) & 7) << 13,
            (left & 7) | top3 << 3 | mid3 << 6 | far3 << 9 | ((d >> 3) & 7) << 12,
            near | mid3 << 4 | far3 << 7 | ((d >> 4) & 1) << 10 | ((e >> 4) & 1) << 11,
            (left & 255) | top5 << 8 | mid3 << 13 | ((c >> 4) & 1) << 16,
            (left & 15) | ((a >> 1) & 15) << 4 | ((b >> 1) & 15) << 8 | ((c >> 1) & 15) << 12,
            (left & 15) | ((a >> 4) & 15) << 4 | ((b >> 4) & 15) << 8 | ((c >> 4) & 15) << 12,
        };
        auto& weights = local[group];
        Counter* cells[contexts];
        int signals[contexts];
        std::int64_t sum = 0;
        for (int i = 0; i < contexts; ++i) {
            cells[i] = &history[i][keys[i]];
            signals[i] = cells[i]->signal();
            sum += std::int64_t(signals[i]) * (global[i] + weights[i]);
        }
        int probability = tables.probability(int(sum >> 16));
        int bit = coder.bit(probability, value);
        int error = (bit << 16) - probability;
        for (int i = 0; i < contexts; ++i) {
            int change = (error * signals[i] + (1 << 16)) >> 17;
            weights[i] = std::clamp(weights[i] + change, -100000, 100000);
            global[i] = std::clamp(global[i] + change, -100000, 100000);
            cells[i]->learn(bit);
        }
        return bit;
    }

    template<bool reading>
    Byte process(RangeCoder<reading>& coder, View past, unsigned pitch, Byte value) {
        auto row = [&](unsigned count) -> unsigned {
            if (past.size() < count * pitch) return 0;
            auto pos = past.size() - count * pitch;
            return ((pos ? past[pos - 1] : 0) << 16) | (past[pos] << 8) | past[pos + 1];
        };
        auto a = row(1), b = row(2), c = row(3), d = row(4), e = row(5);
        unsigned left = past.empty() ? 0 : past.back();
        for (int bit = 7; bit >= 0; --bit) {
            int shift = bit + 4;
            int pixel = code(coder, left, a >> shift, b >> shift, c >> shift, d >> shift, e >> shift,
                             (value >> bit) & 1);
            left = (left << 1) | pixel;
        }
        return Byte(left);
    }
};

inline Bytes encode(View input, unsigned pitch, std::size_t limit) {
    check_stride(input.size(), pitch);
    RangeCoder<false> coder;
    ans::put16(coder.output, pitch);
    auto model = std::make_unique<Model>();
    for (std::size_t i = 0; i < input.size(); ++i) {
        model->process(coder, input.first(i), pitch, input[i]);
        if (coder.output.size() + 4 >= limit) return {};
    }
    coder.finish();
    return std::move(coder.output);
}

inline Bytes decode(View data, std::size_t size) {
    if (data.size() < 6) throw std::runtime_error("short bitmap stream");
    ans::Reader in{data};
    auto pitch = in.word();
    check_stride(size, pitch);
    RangeCoder<true> coder(in.data);
    auto model = std::make_unique<Model>();
    Bytes output(size);
    for (std::size_t i = 0; i < size; ++i)
        output[i] = model->process(coder, View(output).first(i), pitch, 0);
    coder.finish();
    return output;
}

} // namespace shove::bilevel
