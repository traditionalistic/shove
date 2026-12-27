#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace shove {

using Byte = std::uint8_t;
using Bytes = std::vector<Byte>;
using View = std::span<const Byte>;

// Both sides use the same inclusive interval. P(1) is in units of 1/65536.
template<bool reading>
class RangeCoder {
    std::uint32_t low = 0;
    std::uint32_t high = UINT32_MAX;
    std::uint32_t code = 0;
    View input;

    Byte take() {
        if (input.empty()) throw std::runtime_error("truncated range stream");
        Byte byte = input.front();
        input = input.subspan(1);
        return byte;
    }

public:
    Bytes output;

    explicit RangeCoder(View stream = {}) : input(stream) {
        if constexpr (reading) {
            for (int i = 0; i < 4; ++i) code = (code << 8) | take();
        }
    }

    int bit(int probability, int value) {
        auto cut = low + std::uint32_t((std::uint64_t(high - low) * probability) >> 16);
        if constexpr (reading) value = code <= cut;
        if (value)
            high = cut;
        else
            low = cut + 1;

        while ((low ^ high) < (1u << 24)) {
            if constexpr (reading)
                code = (code << 8) | take();
            else
                output.push_back(Byte(low >> 24));
            low <<= 8;
            high = (high << 8) | 255;
        }
        return value;
    }

    void finish() {
        if constexpr (reading) {
            if (!input.empty() || code != low) throw std::runtime_error("invalid range terminator");
        } else {
            for (int shift = 24; shift >= 0; shift -= 8) output.push_back(Byte(low >> shift));
        }
    }
};

// Fixed-point log odds keep the decoder independent of the host math library.
struct Tables {
    static constexpr int limit = 2839;
    std::array<std::uint16_t, 2 * limit + 1> sigmoid{};
    std::array<std::int16_t, 65536> logit{};
    Byte transition[2][256]{};
    int rate[1025]{};

    Tables() {
        // 511/513 approximates exp(-1/256).
        std::uint64_t odds = 1ull << 32;
        for (int i = 0; i <= limit; ++i) {
            int p = std::max(1, int(65536 * odds / (odds + (1ull << 32))));
            sigmoid[limit - i] = p;
            sigmoid[limit + i] = 65536 - p;
            odds = (odds * 511 + 256) / 513;
        }
        int x = -limit;
        for (int i = 0; i < 65536; ++i) {
            while (x < limit && 2 * i > sigmoid[x + limit] + sigmoid[x + limit + 1]) ++x;
            logit[i] = x;
        }

        // A history is two four-bit counts. Contradictory evidence ages the dominant count.
        auto age = [](int n) { return n < 4 ? n : 2 + n / 2; };
        for (int state = 0; state < 256; ++state) {
            int zeros = state & 15;
            int ones = state >> 4;
            transition[0][state] = std::min(zeros + 1, 15) + 16 * age(ones);
            transition[1][state] = age(zeros) + 16 * std::min(ones + 1, 15);
        }
        for (int i = 0; i <= 1024; ++i) rate[i] = 16384 / (i + 1);
    }

    int probability(int score) const { return sigmoid[limit + std::clamp(score, -limit, limit)]; }
};

inline const Tables tables;

struct Estimate {
    int probability;
    int count;

    void learn(int bit) {
        count = std::min(count + 1, 1024);
        probability += (std::int64_t((bit << 24) - probability) * tables.rate[count]) >> 14;
    }
};

struct alignas(64) Bucket {
    struct Row {
        Byte tag;
        Byte states[15]; // One binary tree for the next four bits.

        int evidence() const { return (states[0] & 15) + (states[0] >> 4); }
    };
    Row rows[4];

    Byte* find(Byte tag) {
        for (auto& row : rows) {
            if (row.tag == tag) return row.states;
        }
        Row* victim = rows;
        for (auto& row : rows) {
            if (row.evidence() < victim->evidence()) victim = &row;
        }
        *victim = Row{tag, {}};
        return victim->states;
    }
};

inline std::uint32_t mix_hash(std::uint32_t key) {
    key ^= key >> 16;
    key *= 0x7feb352du;
    return key ^ (key >> 15);
}

// Keep plausible displacements alive across local edits to a repeated record.
class Tracks {
    struct Track {
        std::uint32_t gap = 0;
        int score = 0;
    };
    std::array<Track, 4> paths{};
    std::uint32_t last_seen[256]{};

    void offer(std::uint32_t gap, int score) {
        Track* weakest = &paths.front();
        for (auto& path : paths) {
            if (path.gap == gap) {
                path.score = std::min(255, path.score + score);
                return;
            }
            if (path.score < weakest->score) weakest = &path;
        }
        if (score > weakest->score) *weakest = {gap, score};
    }

public:
    struct Forecast {
        int primary, alternate, previous, slope, extrapolated, confidence;
    };

    Forecast advance(View history, std::uint32_t match_length, std::uint32_t match_pos) {
        if (history.empty()) return {};
        auto pos = std::uint32_t(history.size());
        int last = history.back();
        for (auto& path : paths) {
            if (!path.gap) continue;
            bool correct = history[pos - 1 - path.gap] == last;
            path.score = path.score * 15 / 16 + (correct ? 13 : 0);
        }
        if (last_seen[last]) offer(pos - last_seen[last], 6);
        if (match_length) offer(pos - match_pos, match_length == 4 ? 18 : 3);
        last_seen[last] = pos;

        Track best{}, second{};
        for (auto path : paths) {
            if (path.score > best.score) {
                second = best;
                best = path;
            } else if (path.score > second.score) {
                second = path;
            }
        }
        if (!best.gap) return {};
        int primary = history[pos - best.gap];
        int alternate = second.gap ? history[pos - second.gap] : 0;
        int previous = pos > best.gap ? history[pos - best.gap - 1] : 0;
        int slope = (primary + last - previous) & 255;
        int extrapolated =
            pos >= 2 * best.gap ? (2 * primary - history[pos - 2 * best.gap]) & 255 : primary;
        return {primary, alternate,    previous,
                slope,   extrapolated, int(std::bit_width(unsigned(best.score)))};
    }
};

struct Calibration {
    int points[25];
    Calibration() {
        for (int i = 0; i <= 24; ++i) points[i] = tables.probability((i - 12) * 224);
    }

    template<bool reading>
    int code(RangeCoder<reading>& coder, int score, int probability, int value) {
        int x = std::clamp(score + 2688, 0, 5375);
        int* pair = points + x / 224;
        int fraction = x % 224;
        int estimate = (pair[0] * (224 - fraction) + pair[1] * fraction) / 224;
        int bit = coder.bit((probability + estimate + 1) / 2, value);
        for (int i = 0; i < 2; ++i) pair[i] += ((bit << 16) - pair[i] + 32) >> 6;
        return bit;
    }
};

inline int char_class(int byte) {
    if (byte >= 'A' && byte <= 'Z') return 1;
    if (byte >= 'a' && byte <= 'z') return 2;
    if (byte >= '0' && byte <= '9') return 3;
    if (byte == ' ') return 4;
    if (byte == '\n') return 5;
    if (byte < 32) return 6;
    if (byte >= 128) return 7;
    return 0;
}

class Predictor {
    static constexpr int contexts = 23;
    using Weights = std::array<int, contexts + 1>;

    static std::size_t bucket_count(std::size_t size) {
        // Bound the context table at 64 MiB for small inputs and 256 MiB overall.
        auto scale = std::bit_ceil(size);
        if (scale > (4u << 20)) return std::min<std::size_t>(scale / 4, 1u << 22);
        return std::clamp<std::size_t>(scale * 2, 4096, 1u << 20);
    }

    std::vector<Bucket> buckets;
    std::vector<std::uint32_t> matches;
    std::array<std::uint32_t, contexts> keys{};
    Estimate frequencies[contexts][256];
    Calibration calibration[256];
    Weights by_order[19]{}, by_prefix[256]{}, by_byte[256]{}, by_class[288]{}, by_match[416]{};

    Tracks tracks;
    std::uint32_t word = 0, prior_word = 0, older_word = 0, classes = 0;
    std::uint32_t match_pos = 0, match_length = 0;
    int expected = 255;
    int text_score = 0;

    void advance_match(View history, std::uint32_t hash) {
        if (history.size() < 4) return;
        auto& entry = matches[mix_hash(hash) & (matches.size() - 1)];
        if (match_length && history.back() == expected) {
            ++match_pos;
            ++match_length;
        } else {
            match_pos = entry;
            match_length = 0;
            while (match_length < match_pos && match_length < 64 &&
                   history[history.size() - match_length - 1] == history[match_pos - match_length - 1])
                ++match_length;
            if (match_length < 4) match_length = 0;
        }
        entry = std::uint32_t(history.size());
        expected = match_length ? history[match_pos] : 255;
    }

    void prepare(View history, int last) {
        auto pos = history.size();
        int kind = char_class(last);
        if (kind == 1 || kind == 2 || kind == 7) {
            word = word * 263 + (last | 32);
        } else if (word) {
            older_word = prior_word;
            prior_word = word;
            word = 0;
        }
        classes = (classes << 3) + kind;
        bool printable = last == 9 || last == 10 || last == 13 || (last >= 32 && last < 127);
        text_score = std::clamp(text_score + (printable ? 1 : -6), -256, 256);

        std::uint32_t suffix[15]{};
        for (unsigned i = 1; i <= 14; ++i)
            suffix[i] = suffix[i - 1] * 263 + (pos >= i ? history[pos - i] : 0);
        advance_match(history, suffix[4]);
        auto f = tracks.advance(history, match_length, match_pos);

        keys = {0,
                suffix[1],
                suffix[2],
                suffix[3],
                suffix[4],
                suffix[6],
                suffix[9],
                suffix[14],
                pos >= 2 ? unsigned(history[pos - 2]) : 0,
                word,
                prior_word * 17 + word,
                classes * 17 + last,
                unsigned(f.primary),
                unsigned(f.primary * 256 + last),
                unsigned(f.slope * 8 + f.confidence),
                (classes & 0x1ff) * 257 + last,
                (classes & 0x3ffff) * 257 + suffix[2],
                classes & 0xffffff,
                (older_word * 127 + prior_word) * 269 + word,
                unsigned(f.alternate * 256 + last),
                unsigned(f.extrapolated * 8 + f.confidence),
                unsigned(f.alternate * 256 + f.primary),
                unsigned((f.previous * 256 + last) * 257 + f.primary)};
        if (text_score <= 0 && pos >= 4) {
            keys[9] = history[pos - 4];
            keys[10] = history[pos - 3] * 256 + last;
            keys[18] = history[pos - 4] * 256 + history[pos - 2];
        }
    }

    using Hashes = std::array<std::uint32_t, contexts>;

    void prefetch(int prefix, Hashes& hashes) const {
        for (int i = 0; i < contexts; ++i) {
            hashes[i] = mix_hash(keys[i] * 257 + prefix + i * 0x9e3779b9u);
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(&buckets[hashes[i] & (buckets.size() - 1)]);
#endif
        }
    }

    void lookup(const Hashes& hashes, Byte* (&trees)[contexts]) {
        for (int i = 0; i < contexts; ++i) {
            auto& bucket = buckets[hashes[i] & (buckets.size() - 1)];
            trees[i] = bucket.find(Byte(hashes[i] >> 24));
        }
    }

public:
    explicit Predictor(std::size_t size)
        : buckets(bucket_count(size)),
          matches(std::clamp<std::size_t>(std::bit_ceil(size), 1024, 1u << 23)) {
        for (auto& model : frequencies) {
            for (int i = 0; i < 256; ++i) {
                int zeros = i & 15;
                int ones = i >> 4;
                model[i] = {(2 * ones + 1) * (1 << 23) / (zeros + ones + 1), 4};
            }
        }
        for (auto& weights : by_order) {
            weights.fill(8000);
            weights.back() = 40000;
        }
    }

    template<bool reading>
    Byte process(RangeCoder<reading>& coder, View history, int value) {
        const int last = history.empty() ? 0 : history.back();
        prepare(history, last);
        // After a long match one decision can replace eight full predictions.
        int strength = 0;
        if (match_length >= 1024) {
            int same = 65536 - int(std::max(1u, 65536 / match_length));
            if (coder.bit(same, value == expected)) return Byte(expected);
        } else if (match_length) {
            strength = int(std::bit_width(match_length - 3));
        }
        // Prefetch a predicted high nibble, but keep row replacement in decode order.
        Hashes hashes[2];
        prefetch(1, hashes[1]);
        const int predicted = 16 + ((reading ? expected : value) >> 4);
        const bool staged = !reading || strength;
        if (staged) prefetch(predicted, hashes[0]);
        int prefix = 1;
        for (int nibble = 1; nibble >= 0; --nibble) {
            Byte* trees[contexts];
            if constexpr (reading) {
                if (!nibble && (!staged || prefix != predicted)) prefetch(prefix, hashes[0]);
            }
            lookup(hashes[nibble], trees);
            int node = 1;
            for (int shift = nibble * 4 + 3; shift >= nibble * 4; --shift) {
                Weights signals;
                Estimate* selected[contexts];
                int order = 0;
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
                for (int i = 0; i < contexts; ++i) {
                    auto state = trees[i][node - 1];
                    selected[i] = &frequencies[i][state];
                    signals[i] = tables.logit[selected[i]->probability >> 8];
                    if (i < 8) order += state != 0;
                }
                int guess = (expected >> shift) & 1;
                signals.back() = strength ? (guess ? 256 : -256) * (strength + 2) : 0;

                Weights& order_weights = by_order[order + (strength ? 10 : 0)];
                Weights& prefix_weights = by_prefix[prefix];
                Weights& byte_weights = by_byte[last];
                Weights& class_weights = by_class[order * 32 + ((classes >> 2) & 31)];
                Weights& match_weights = by_match[strength * 32 + guess * 16 + (prefix & 15)];
                std::int64_t sum = 0;
                for (int i = 0; i <= contexts; ++i)
                    sum += std::int64_t(signals[i]) *
                           (order_weights[i] + prefix_weights[i] + byte_weights[i] + class_weights[i] +
                            match_weights[i]);
                int score = int(sum >> 16);
                int probability = tables.probability(score);
                int bit = calibration[prefix].code(coder, score, probability, (value >> shift) & 1);

                int error = (bit << 16) - probability;
                // The weight arrays are disjoint. UBSan checks prevent vectorization.
#if defined(__clang__)
#if !__has_feature(undefined_behavior_sanitizer)
#pragma clang loop vectorize(assume_safety)
#endif
#endif
                for (int i = 0; i <= contexts; ++i) {
                    int delta = (error * signals[i] + (1 << 18)) >> 19;
                    order_weights[i] = std::clamp(order_weights[i] + delta, -120000, 120000);
                    prefix_weights[i] = std::clamp(prefix_weights[i] + delta, -120000, 120000);
                    byte_weights[i] = std::clamp(byte_weights[i] + delta, -120000, 120000);
                    class_weights[i] = std::clamp(class_weights[i] + delta, -120000, 120000);
                    match_weights[i] = std::clamp(match_weights[i] + delta, -120000, 120000);
                }
#if defined(__clang__)
#pragma clang loop unroll_count(4)
#endif
                for (int i = 0; i < contexts; ++i) {
                    Byte& state = trees[i][node - 1];
                    selected[i]->learn(bit);
                    state = tables.transition[bit][state];
                }
                if (guess != bit) strength = 0;
                prefix = prefix * 2 + bit;
                node = node * 2 + bit;
            }
        }
        return Byte(prefix);
    }
};

inline Bytes compress(View input, std::size_t limit) {
    auto model = std::make_unique<Predictor>(input.size());
    RangeCoder<false> coder;
    for (std::size_t i = 0; i < input.size(); ++i) {
        model->process(coder, input.first(i), input[i]);
        // The range terminator needs four more bytes.
        if (coder.output.size() + 4 >= limit) return {};
    }
    coder.finish();
    return std::move(coder.output);
}

inline Bytes decompress(View input, std::size_t size) {
    auto model = std::make_unique<Predictor>(size);
    RangeCoder<true> coder(input);
    Bytes output(size);
    for (std::size_t i = 0; i < size; ++i) output[i] = model->process(coder, View(output).first(i), 0);
    coder.finish();
    return output;
}

} // namespace shove
