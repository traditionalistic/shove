#pragma once
#include "ans.hpp"
#include <cmath>
#include <cstring>
#include <type_traits>

namespace shove::numeric {

using std::int16_t;
using ans::put16;
using ans::require;

enum Mode { signal, texture, intensity };
constexpr unsigned taps = 32, contexts = 32, max_width = 4096;
constexpr unsigned padding = 4 * max_width + 1;
constexpr int coeff_limit = 2047;
static_assert(std::uint64_t(taps) * 32768 * coeff_limit + 256 <= INT32_MAX);
using Row = std::array<int16_t, taps>;
using Model = std::array<Row, contexts>;

inline unsigned width(const int16_t* p, std::size_t n) {
    if (n < 8192) return 2;
    // Find a short temporal lag or a row stride by sampling across the file.
    unsigned cost[max_width + 1]{};
    for (std::size_t i = max_width; i < n; i += (n - max_width) / 128 + 1)
        for (unsigned j = 1; j <= max_width; ++j)
            cost[j] += std::bit_width(unsigned(std::abs(int(p[i]) - p[i - j])));
    auto row = unsigned(std::min_element(cost + 16, cost + max_width + 1) - cost);
    return cost[row] < cost[2] ? row : 2;
}

template <Mode mode> inline unsigned features(const int16_t* p, int w, Row& v) {
    if constexpr (mode != signal) {
        // Predict the horizontal difference using the current and four preceding rows.
        auto u = p - w;
        auto t = u - w;
        std::memcpy(v.data(), p - 5, 8);
        std::memcpy(v.data() + 4, u - 3, 16);
        std::memcpy(v.data() + 12, t - 3, 16);
        std::memcpy(v.data() + 20, t - w - 3, 16);
        std::memcpy(v.data() + 28, t - 2 * w - 1, 8);
        for (auto& a : v)
            a = int16_t(a - p[-1]);
        unsigned s = std::abs(p[-2] - p[-3]) + std::abs(u[0] - u[-1]) + std::abs(p[-2] - u[-2]) +
                     std::abs(u[0] - u[1]);
        if constexpr (mode == intensity) return (std::uint16_t(u[0]) >> 8 & 15) + 16 * (s >= 256);
        return std::min<unsigned>(15, std::bit_width(s)) + 16 * (u[0] > 48);
    } else {
        // Each channel contributes 16 first differences, in playback order.
        for (int i = 0; i < int(taps); ++i)
            v[taps - 1 - i] = int16_t(p[-i - 1] - p[-i - 3]);
        unsigned s = std::abs(p[-2] - p[-4]) + std::abs(p[-4] - p[-6]) + std::abs(p[-6] - p[-8]);
        return std::min<unsigned>(15u, std::bit_width(s));
    }
}

// Regularized least squares on a sparse sample. Bound the influence of large jumps.
// Only the encoder uses floating point. The stored Q9 coefficients drive both sides.
struct Fit {
    double a[taps][taps + 1]{};
    void add(const Row& v, int target, double bias) {
        double norm = 0;
        for (int a : v)
            norm += double(a) * a;
        double weight = 1024.0 / (1024.0 + norm + bias * double(target) * target);
        // The normal matrix is symmetric. Accumulate its upper triangle
        // in groups of eight so the inner loop has no scalar tail.
        for (unsigned i = 0; i < taps; ++i) {
            double z = weight * v[i];
            for (unsigned j = i & ~7u; j < taps; ++j)
                a[i][j] += z * v[j];
            a[i][taps] += z * target;
        }
    }
    Row solve() {
        for (unsigned i = 0; i < taps; ++i)
            for (unsigned j = 0; j < i; ++j)
                a[i][j] = a[j][i];
        for (unsigned i = 0; i < taps; ++i)
            a[i][i] += 2.0;
        for (unsigned i = 0; i < taps; ++i) {
            double d = a[i][i];
            if (!(d > 0) || !std::isfinite(d)) return {};
            for (unsigned k = i; k <= taps; ++k)
                a[i][k] /= d;
            for (unsigned j = 0; j < taps; ++j)
                if (i != j) {
                    double z = a[j][i];
                    for (unsigned k = i; k <= taps; ++k)
                        a[j][k] -= z * a[i][k];
                }
        }
        Row result;
        for (unsigned i = 0; i < taps; ++i) {
            if (!std::isfinite(a[i][taps])) return {};
            result[i] =
                int16_t(std::clamp(std::round(512 * a[i][taps]), double(-coeff_limit), double(coeff_limit)));
        }
        return result;
    }
};

template <Mode mode> Model fit(const int16_t* p, std::size_t n, int w) {
    std::vector<Fit> models(contexts);
    for (std::size_t i = 0; i < n; i += mode != signal ? 53 : 19) {
        Row v;
        unsigned ctx = features<mode>(p + i, w, v);
        if constexpr (mode == signal) ctx += (i & 1) * 16;
        models[ctx].add(v, int16_t(p[i] - p[std::ptrdiff_t(i) - (mode != signal ? 1 : 2)]),
                        mode != signal ? 3 : 16);
    }
    Model m;
    for (unsigned j = 0; j < contexts; ++j)
        m[j] = models[j].solve();
    return m;
}

template <Mode mode, class Coder> void process(int16_t* p, std::size_t n, int w, const Model& m, Coder& coder) {
    // Estimate the error scale from the same parity and the preceding row.
    unsigned energy[2]{};
    std::vector<unsigned> row(mode == signal ? 0 : w);
    unsigned col = 0;
    for (std::size_t i = 0; i < n; ++i, ++p) {
        Row v;
        unsigned ctx = features<mode>(p, w, v);
        if constexpr (mode == signal) ctx += (i & 1) * 16;
        int z = 0;
        for (unsigned j = 0; j < taps; ++j)
            z += int(v[j]) * m[ctx][j];
        int pred = p[mode != signal ? -1 : -2] + ((z + 256) >> 9);
        unsigned& q = energy[i & 1];
        // At width two the preceding row already lives in energy[i & 1].
        unsigned h = std::bit_width(q + (mode == signal ? q : row[col]));
        unsigned ec =
            mode == intensity ? (ctx & 15) + 16 * (h >= 9) : (ctx & 16) + std::min(15u, (h + (ctx & 15)) / 2);
        int error;
        if constexpr (std::is_same_v<Coder, ans::Encoder>) {
            error = int16_t(*p - pred);
            coder.put(ec, std::uint16_t(error < 0 ? -2 * error - 1 : 2 * error));
        } else {
            int folded = coder.get(ec);
            error = (folded >> 1) ^ -(folded & 1);
            *p = int16_t(pred + error);
        }
        q = q - (q + 3) / 4 + std::abs(error);
        if constexpr (mode != signal) {
            row[col] = q;
            if (++col == unsigned(w)) col = 0;
        }
    }
}

inline Bytes encode(View src) {
    Bytes out;
    out.reserve(src.size() / 2);
    std::size_t n = src.size() / 2;
    std::vector<int16_t> buf(n + padding);
    auto p = buf.data() + padding;
    for (std::size_t i = 0; i < n; ++i)
        p[i] = int16_t(src[2 * i] + 256 * src[2 * i + 1]);
    int w = width(p, n);
    // For high-valued images, condition on the upper neighbor's intensity.
    int high = 0;
    for (std::size_t i = 0; i < n; i += 997)
        high += p[i] > 1024;
    bool bright = w > 2 && high > int(n / 1994);
    put16(out, w + 32768 * bright);
    if (src.size() & 1) out.push_back(src.back());
    auto m = bright ? fit<intensity>(p, n, w) : w > 2 ? fit<texture>(p, n, w) : fit<signal>(p, n, w);
    for (auto& row : m)
        for (int16_t a : row)
            put16(out, a);
    ans::Encoder coder(contexts, n);
    if (bright) process<intensity>(p, n, w, m, coder);
    else if (w > 2) process<texture>(p, n, w, m, coder);
    else process<signal>(p, n, w, m, coder);
    coder.finish(out);
    return out;
}

inline Bytes decode(View src, std::size_t size) {
    ans::Reader in{src};
    unsigned w = in.word();
    bool bright = w >> 15;
    w &= 32767;
    require((w == 2 && !bright) || (w >= 16 && w <= max_width));
    Bytes out(size);
    if (size & 1) out.back() = in.byte();
    Model m;
    for (auto& row : m)
        for (auto& a : row) {
            a = int16_t(in.word());
            require(std::abs(a) <= coeff_limit);
        }
    ans::Decoder coder(in, contexts);
    std::size_t n = size / 2;
    std::vector<int16_t> buf(n + padding);
    auto p = buf.data() + padding;
    if (bright) process<intensity>(p, n, w, m, coder);
    else if (w > 2) process<texture>(p, n, w, m, coder);
    else process<signal>(p, n, w, m, coder);
    coder.finish();
    for (std::size_t i = 0; i < n; ++i) {
        out[2 * i] = Byte(p[i]);
        out[2 * i + 1] = Byte(p[i] >> 8);
    }
    return out;
}
} // namespace shove::numeric
