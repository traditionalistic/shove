#pragma once

#include "streams.hpp"

#include <cmath>
#include <cstring>
#include <type_traits>

namespace shove::numeric {

using ans::put16;
using ans::require;
using std::int16_t;

enum Mode { signal, texture, intensity };
constexpr unsigned taps = 32, contexts = 32, max_width = 4096;
constexpr unsigned padding = 4 * max_width + 1;
constexpr int coeff_limit = 2047;
static_assert(std::uint64_t(taps) * 32768 * coeff_limit + 256 <= INT32_MAX);
using Row = std::array<int16_t, taps>;
using Model = std::array<Row, contexts>;

inline unsigned width(const int16_t* samples, std::size_t count) {
    if (count < 8192) return 2;
    unsigned cost[max_width + 1]{};
    auto step = (count - max_width) / 128 + 1;
    for (std::size_t i = max_width; i < count; i += step) {
        for (unsigned j = 1; j <= max_width; ++j)
            cost[j] += std::bit_width(unsigned(std::abs(int(samples[i]) - samples[i - j])));
    }
    auto row = unsigned(std::min_element(cost + 16, cost + max_width + 1) - cost);
    return cost[row] < cost[2] ? row : 2;
}

template<Mode mode>
inline unsigned features(const int16_t* p, int stride, Row& inputs) {
    if constexpr (mode != signal) {
        // Predict the horizontal difference using the current and four preceding rows.
        auto above = p - stride;
        auto two_above = above - stride;
        std::memcpy(inputs.data(), p - 5, 8);
        std::memcpy(inputs.data() + 4, above - 3, 16);
        std::memcpy(inputs.data() + 12, two_above - 3, 16);
        std::memcpy(inputs.data() + 20, two_above - stride - 3, 16);
        std::memcpy(inputs.data() + 28, two_above - 2 * stride - 1, 8);
        for (auto& a : inputs) a = int16_t(a - p[-1]);
        unsigned activity = std::abs(p[-2] - p[-3]) + std::abs(above[0] - above[-1]) +
                            std::abs(p[-2] - above[-2]) + std::abs(above[0] - above[1]);
        if constexpr (mode == intensity)
            return (std::uint16_t(above[0]) >> 8 & 15) + 16 * (activity >= 256);
        return std::min<unsigned>(15, std::bit_width(activity)) + 16 * (above[0] > 48);
    } else {
        // Each channel contributes 16 first differences, in playback order.
        for (int i = 0; i < int(taps); ++i) inputs[taps - 1 - i] = int16_t(p[-i - 1] - p[-i - 3]);
        unsigned activity = std::abs(p[-2] - p[-4]) + std::abs(p[-4] - p[-6]) + std::abs(p[-6] - p[-8]);
        return std::min<unsigned>(15u, std::bit_width(activity));
    }
}

// Fit regularized least squares on the encoder. Both sides predict with the stored Q9 coefficients.
struct Fit {
    double matrix[taps][taps + 1]{};

    void add(const Row& features, int target, double bias) {
        double norm = 0;
        for (int value : features) norm += double(value) * value;
        double weight = 1024.0 / (1024.0 + norm + bias * double(target) * target);
        // The normal matrix is symmetric. Accumulate its upper triangle
        // in groups of eight so the inner loop has no scalar tail.
        for (unsigned i = 0; i < taps; ++i) {
            double weighted = weight * features[i];
            for (unsigned j = i & ~7u; j < taps; ++j) matrix[i][j] += weighted * features[j];
            matrix[i][taps] += weighted * target;
        }
    }

    void merge(const Fit& other) {
        for (unsigned i = 0; i < taps; ++i) {
            for (unsigned j = i; j <= taps; ++j) matrix[i][j] += other.matrix[i][j];
        }
    }

    Row solve() {
        for (unsigned i = 0; i < taps; ++i) {
            for (unsigned j = 0; j < i; ++j) matrix[i][j] = matrix[j][i];
            matrix[i][i] += 2.0;
        }
        for (unsigned i = 0; i < taps; ++i) {
            double pivot = matrix[i][i];
            if (!(pivot > 0) || !std::isfinite(pivot)) return {};
            for (unsigned k = i; k <= taps; ++k) matrix[i][k] /= pivot;
            for (unsigned j = 0; j < taps; ++j) {
                if (i == j) continue;
                double factor = matrix[j][i];
                for (unsigned k = i; k <= taps; ++k) matrix[j][k] -= factor * matrix[i][k];
            }
        }
        Row result;
        for (unsigned i = 0; i < taps; ++i) {
            if (!std::isfinite(matrix[i][taps])) return {};
            result[i] = int16_t(std::clamp(std::round(512 * matrix[i][taps]), double(-coeff_limit),
                                           double(coeff_limit)));
        }
        return result;
    }
};

template<Mode mode>
Model fit(const int16_t* p, std::size_t count, int stride, const ans::Streams& parts = {1, 1},
          unsigned budget = 1) {
    std::vector<std::array<Fit, contexts>> fits(parts.count);
    // Reduce in slice order so the coefficients are independent of the worker count.
    parallel::for_each(parts.count, budget, [&](unsigned id) {
        auto& models = fits[id];
        constexpr unsigned step = mode != signal ? 53 : 19;
        for (std::size_t i = id * step; i < count; i += parts.count * step) {
            Row inputs;
            unsigned context = features<mode>(p + i, stride, inputs);
            if constexpr (mode == signal) context += (i & 1) * 16;
            constexpr int lag = mode == signal ? 2 : 1;
            auto target = int16_t(p[i] - p[std::ptrdiff_t(i) - lag]);
            models[context].add(inputs, target, mode == signal ? 16 : 3);
        }
    });
    auto& models = fits.front();
    for (unsigned k = 1; k < parts.count; ++k) {
        for (unsigned c = 0; c < contexts; ++c) models[c].merge(fits[k][c]);
    }
    Model model;
    for (unsigned j = 0; j < contexts; ++j) model[j] = models[j].solve();
    return model;
}

template<Mode mode, bool split>
unsigned error_context(unsigned context, unsigned scale) {
    auto level = context & 15u;
    auto channel = context & 16u;
    if constexpr (mode == intensity) {
        if constexpr (split) return level + 16 * (std::clamp(scale, 6u, 9u) - 6);
        return level + 16 * (scale >= 9);
    }
    if constexpr (split && mode == texture) return 2 * channel + std::min(31u, scale + level);
    return channel + std::min(15u, (scale + level) / 2);
}

template<Mode mode, bool split, class Coder>
void process(int16_t* p, std::size_t count, int stride, const Model& model, Coder& coder) {
    // Estimate the error scale from recent samples and the preceding row.
    unsigned energy[2]{};
    std::vector<unsigned> row(mode == signal ? 0 : stride);
    unsigned col = 0;
    for (std::size_t i = 0; i < count; ++i, ++p) {
        Row inputs;
        unsigned ctx = features<mode>(p, stride, inputs);
        if constexpr (mode == signal) ctx += (i & 1) * 16;
        int sum = 0;
        for (unsigned j = 0; j < taps; ++j) sum += int(inputs[j]) * model[ctx][j];
        int prediction = p[mode != signal ? -1 : -2] + ((sum + 256) >> 9);
        auto& recent = energy[split && mode != signal ? 0 : i & 1];
        // At width two the preceding row already lives in energy[i & 1].
        unsigned scale = std::bit_width(recent + (mode == signal ? recent : row[col]));
        auto error_ctx = error_context<mode, split>(ctx, scale);
        int error;
        if constexpr (std::is_same_v<Coder, ans::Encoder>) {
            error = int16_t(*p - prediction);
            coder.put(error_ctx, std::uint16_t(error < 0 ? -2 * error - 1 : 2 * error));
        } else {
            int folded = coder.get(error_ctx);
            error = (folded >> 1) ^ -(folded & 1);
            *p = int16_t(prediction + error);
        }
        if constexpr (split && mode != signal)
            recent = (recent >> 1) + std::abs(error);
        else
            recent = recent - (recent + 3) / 4 + std::abs(error);
        if constexpr (mode != signal) {
            row[col] = recent;
            if (++col == unsigned(stride)) col = 0;
        }
    }
}

template<bool split, class Coder>
inline void dispatch(int16_t* p, unsigned n, int stride, bool bright, const Model& model,
                     Coder& coder) {
    if (bright)
        process<intensity, split>(p, n, stride, model, coder);
    else if (stride > 2)
        process<texture, split>(p, n, stride, model, coder);
    else
        process<signal, split>(p, n, stride, model, coder);
}

// Use sample pairs to keep both channels in phase at slice boundaries.
struct Stripes : ans::Streams {
    Stripes(unsigned n, bool bright) : Streams{n / 2, bright ? 4u : 6u} {}
    unsigned start(unsigned i) const { return 2 * begin(i); }
    unsigned samples(unsigned i, unsigned n) const { return 2 * length(i) + (i + 1 == count && n % 2); }
};

template<bool split = false>
inline Bytes encode(View src, unsigned budget = 1) {
    Bytes out;
    out.reserve(src.size() / 2);
    std::size_t n = src.size() / 2;
    std::vector<int16_t> samples(n + padding);
    auto p = samples.data() + padding;
    for (std::size_t i = 0; i < n; ++i) p[i] = int16_t(src[2 * i] + 256 * src[2 * i + 1]);
    int stride = width(p, n);
    // For high-valued images, condition on the upper neighbor's intensity.
    int high = 0;
    for (std::size_t i = 0; i < n; i += 997) high += p[i] > 1024;
    bool bright = stride > 2 && high > int(n / 1994);
    put16(out, stride + 32768 * bright);
    if (src.size() & 1) out.push_back(src.back());
    ans::Streams jobs{1, 1};
    if constexpr (split) jobs = Stripes(n, bright);
    Model model;
    if (bright)
        model = fit<intensity>(p, n, stride, jobs, budget);
    else if (stride > 2)
        model = fit<texture>(p, n, stride, jobs, budget);
    else
        model = fit<signal>(p, n, stride, jobs, budget);
    for (const auto& row : model) {
        for (int16_t coefficient : row) put16(out, coefficient);
    }
    if constexpr (split) {
        Stripes stripes(n, bright);
        auto storage = std::make_unique_for_overwrite<std::int32_t[]>(n);
        stripes.encode(
            out, {2 * contexts}, budget,
            [&](unsigned i) {
                return std::span(storage.get() + stripes.start(i), stripes.samples(i, n));
            },
            [&](unsigned i, ans::Encoder& coder, Bytes&) {
                auto count = stripes.samples(i, n);
                std::vector<int16_t> local(padding + count);
                auto start = local.data() + padding;
                std::copy_n(p + stripes.start(i), count, start);
                dispatch<true>(start, count, stride, bright, model, coder);
            });
    } else {
        ans::Encoder coder(contexts, n);
        dispatch<false>(p, n, stride, bright, model, coder);
        coder.finish(out);
    }
    return out;
}

template<bool split = false>
inline Bytes decode(View src, std::size_t size, unsigned budget = 1) {
    ans::Reader in{src};
    unsigned stride = in.word();
    bool bright = stride >> 15;
    stride &= 32767;
    require((stride == 2 && !bright) || (stride >= 16 && stride <= max_width));
    Bytes out(size);
    if (size & 1) out.back() = in.byte();
    Model model;
    for (auto& row : model) {
        for (auto& coefficient : row) {
            coefficient = int16_t(in.word());
            require(std::abs(coefficient) <= coeff_limit);
        }
    }
    auto n = unsigned(size / 2);
    auto restore = [&](unsigned first, unsigned count, ans::Decoder& coder) {
        std::vector<int16_t> samples(count + padding);
        auto p = samples.data() + padding;
        dispatch<split>(p, count, stride, bright, model, coder);
        coder.finish();
        for (unsigned i = 0; i < count; ++i) {
            out[2 * (first + i)] = Byte(p[i]);
            out[2 * (first + i) + 1] = Byte(p[i] >> 8);
        }
    };
    if constexpr (split) {
        Stripes stripes(n, bright);
        stripes.decode(in, {2 * contexts}, budget,
                       [&](unsigned i, ans::Reader stream, const ans::DecodeTable& tables) {
                           ans::Decoder coder(stream, tables);
                           restore(stripes.start(i), stripes.samples(i, n), coder);
                       });
    } else {
        ans::Decoder coder(in, contexts);
        restore(0, n, coder);
    }
    return out;
}

} // namespace shove::numeric
