#pragma once

#include "model.hpp"
#include "parallel.hpp"

#include <cstdlib>
#include <functional>
#include <numeric>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE4_1__)
#include <smmintrin.h>
#endif

namespace shove::halfband {

// Symmetric half-sample sinc with a Kaiser window (beta 12). Fixed Q26 taps
// keep decoding independent of the platform math library.
constexpr std::array<int, 192> taps{
    42721164, -14235952, 8536249, -6091622, 4732024, -3865626, 3264801, -2823324, 2484960, -2217151,
    1999744,  -1819595,  1667767, -1537971, 1425655, -1327439, 1240765, -1163659, 1094575, -1032283,
    975795,   -924305,   877152,  -833787,  793750,  -756656,  722175,  -690027,  659972,  -631800,
    605332,   -580408,   556892,  -534661,  513609,  -493638,  474666,  -456615,  439419,  -423016,
    407351,   -392376,   378044,  -364315,  351153,  -338523,  326394,  -314739,  303530,  -292746,
    282362,   -272360,   262720,  -253424,  244458,  -235805,  227452,  -219386,  211595,  -204066,
    196791,   -189758,   182958,  -176382,  170023,  -163871,  157920,  -152163,  146592,  -141202,
    135987,   -130940,   126057,  -121332,  116760,  -112336,  108056,  -103915,  99910,   -96035,
    92288,    -88664,    85161,   -81773,   78498,   -75334,   72275,   -69321,   66467,   -63710,
    61049,    -58480,    56000,   -53607,   51299,   -49073,   46927,   -44858,   42865,   -40945,
    39095,    -37315,    35601,   -33952,   32366,   -30841,   29375,   -27967,   26614,   -25316,
    24069,    -22873,    21726,   -20626,   19573,   -18564,   17597,   -16673,   15788,   -14942,
    14134,    -13361,    12624,   -11920,   11249,   -10609,   9999,    -9418,    8866,    -8340,
    7840,     -7364,     6913,    -6485,    6078,    -5693,    5328,    -4983,    4656,    -4347,
    4055,     -3779,     3519,    -3274,    3043,    -2825,    2621,    -2428,    2248,    -2079,
    1920,     -1771,     1632,    -1502,    1380,    -1267,    1161,    -1063,    972,     -887,
    808,      -735,      667,     -605,     547,     -494,     445,     -400,     359,     -321,
    287,      -255,      227,     -201,     177,     -155,     136,     -119,     103,     -89,
    76,       -65,       55,      -47,      39,      -32,      26,      -21,      17,      -13,
    10,       -7,
};
static_assert(2 * std::accumulate(taps.begin(), taps.end(), 0) == (1 << 26));
// The largest absolute sample is 2^23. The rounded prediction fits in int.
static_assert(std::accumulate(taps.begin(), taps.end(), 0LL,
                              [](auto sum, int t) { return sum + (t < 0 ? -t : t); }) < (1LL << 30));

inline int wrap(int value) {
    return int((unsigned(value) + 0x800000) & 0xffffff) - 0x800000;
}

inline int sample(const Byte* p) {
    return wrap(p[0] | p[1] << 8 | p[2] << 16);
}

// Odd frames are predicted from zero-padded even frames.
class Predictor {
    static constexpr int pad = 2 * taps.size();
    std::vector<int> values;

public:
    Predictor(View source, unsigned stride) : values(2 * (source.size() / stride) + 2 * pad) {
        for (unsigned i = 0; i < source.size() / stride; ++i) {
            values[pad + 2 * i] = sample(&source[i * stride]);
            values[pad + 2 * i + 1] = sample(&source[i * stride + 3]);
        }
    }

    int operator()(unsigned i) const {
        auto p = values.data() + pad + i;
        std::int64_t sum = 1 << 25;
        for (int j = 0; j < int(taps.size()); ++j)
            sum += std::int64_t(taps[j]) * (p[-2 * j] + p[2 * j + 2]);
        return int(sum >> 26);
    }

    // Adjacent outputs share the same coefficients. Accumulating across
    // outputs gives contiguous loads on both sides of the filter.
    template<class Visit>
    void for_each(Visit visit) const {
        for_each(0, values.size() - 2 * pad, visit);
    }

    template<class Visit>
    void for_each(unsigned i, unsigned end, Visit visit) const {
#if defined(__aarch64__) && defined(__ARM_NEON)
        constexpr unsigned batch = 32;
        for (; i + batch <= end; i += batch) {
            auto p = values.data() + pad + i;
            int64x2_t sum[batch / 2]{};
            for (int j = 0; j < int(taps.size()); ++j) {
                for (unsigned k = 0; k < batch; k += 4) {
                    auto x = vaddq_s32(vld1q_s32(p - 2 * j + k), vld1q_s32(p + 2 * j + 2 + k));
                    sum[k / 2] = vmlal_n_s32(sum[k / 2], vget_low_s32(x), taps[j]);
                    sum[k / 2 + 1] = vmlal_high_n_s32(sum[k / 2 + 1], x, taps[j]);
                }
            }
            int result[batch];
            for (unsigned k = 0; k < batch; k += 2) vst1_s32(result + k, vrshrn_n_s64(sum[k / 2], 26));
            for (unsigned k = 0; k < batch; ++k) visit(i + k, result[k]);
        }
#elif defined(__SSE4_1__)
        constexpr unsigned batch = 16;
        for (; i + batch <= end; i += batch) {
            auto p = values.data() + pad + i;
            __m128i sum[batch / 2];
            for (auto& acc : sum) acc = _mm_set1_epi64x(1 << 25);
            for (int j = 0; j < int(taps.size()); ++j) {
                auto coeff = _mm_set1_epi32(taps[j]);
                for (unsigned k = 0; k < batch; k += 4) {
                    auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p - 2 * j + k));
                    auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * j + 2 + k));
                    auto x = _mm_add_epi32(a, b);
                    // PMULDQ widens only the low 32 bits of each 64-bit lane.
                    auto odd = _mm_srli_epi64(x, 32);
                    sum[k / 2] = _mm_add_epi64(sum[k / 2], _mm_mul_epi32(x, coeff));
                    sum[k / 2 + 1] = _mm_add_epi64(sum[k / 2 + 1], _mm_mul_epi32(odd, coeff));
                }
            }
            int result[batch];
            for (unsigned k = 0; k < batch; k += 4) {
                // Place bits 26..57 of the even and odd sums side by side.
                auto a = _mm_srli_epi64(sum[k / 2], 26);
                auto b = _mm_slli_epi64(sum[k / 2 + 1], 6);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(result + k), _mm_blend_epi16(a, b, 0xcc));
            }
            for (unsigned k = 0; k < batch; ++k) visit(i + k, result[k]);
        }
#endif
        for (; i < end; ++i) visit(i, (*this)(i));
    }
};

#if defined(SHOVE_METAL)
// The callbacks run on the calling thread. If the device fails after
// overlap(), the caller can still finish using the same samples on the CPU.
bool metal(View source, const std::function<void()>& overlap,
           const std::function<void(std::span<const int>)>& receive);
#endif

template<class Overlap, class Visit>
void interpolate(View even, unsigned workers, [[maybe_unused]] parallel::Budget budget,
                 [[maybe_unused]] Overlap overlap, Visit visit) {
#if defined(SHOVE_METAL)
    if (budget.gpu && even.size() >= (4u << 20)) {
        auto receive = [&](std::span<const int> values) {
            parallel::run(workers, [&](unsigned id) {
                unsigned first = values.size() * id / workers;
                unsigned last = values.size() * (id + 1) / workers;
                for (unsigned i = first; i < last; ++i) visit(i, values[i]);
            });
        };
        if (metal(even, overlap, receive)) return;
    }
#endif
    Predictor predict(even, 6);
    unsigned n = even.size() / 3;
    parallel::run(workers, [&](unsigned id) {
        predict.for_each(n * id / workers, n * (id + 1) / workers, visit);
    });
}

// Check the spectral gap directly before paying for the full filter.
inline bool likely(View data) {
    auto pairs = data.size() / 12;
    if (pairs <= 2 * taps.size()) return false;
    Predictor predict(data, 12);
    unsigned small = 0;
    for (unsigned k = 0; k < 64; ++k) {
        auto j = taps.size() + k * (pairs - 2 * taps.size()) / 64;
        int x = sample(&data[12 * j + 6 + 3 * (k & 1)]);
        small += std::abs(wrap(x - predict(2 * j + (k & 1)))) < 64;
    }
    return small >= 48;
}

} // namespace shove::halfband
