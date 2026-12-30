#pragma once

#include "model.hpp"

namespace shove {

// SHV3 learns a separate probability correction for the current bit prefix
// and for that prefix preceded by one, two or three complete bytes.
class ExtendedContexts {
    using Keys = std::array<std::uint32_t, 31>;

    struct alignas(64) Curve {
        std::uint16_t points[25];
        Curve() {
            for (int i = 0; i <= 24; ++i) points[i] = tables.probability((i - 12) * 224);
        }

        int estimate(int index, int fraction) const {
            return (points[index] * (224 - fraction) + points[index + 1] * fraction + 112) / 224;
        }

        template<int rate>
        void learn(int index, int bit) {
            for (int i = index; i <= index + 1; ++i)
                points[i] += (bit * 65535 - points[i] + (1 << (rate - 1))) >> rate;
        }
    };

    Curve prefix_only[256], after_one[65536], after_two[65536], after_three[65536];
    std::uint32_t word_position[65536]{};
    std::uint32_t third_word = 0, fourth_word = 0, first_word = 0, token = 0;
    std::uint32_t punctuation = 0, distance = 0, spaces = 0, space_mask = 0;
    unsigned line = 0, previous_line = 0;
    unsigned period = 0, column = 0;

    // Look for a recurring record width in the decoded prefix. Require a
    // clear peak above the mean, preferring the first of several harmonics.
    static unsigned record_width(View history) {
        constexpr unsigned sample = 2048, limit = 256;
        auto start = history.data() + history.size() - sample;
        unsigned best = 0, threshold = 128, sum = 0;
        for (unsigned gap = 1; gap <= limit; ++gap) {
            auto prior = start - gap;
            unsigned matches = 0;
            for (unsigned i = 0; i < sample; ++i) matches += start[i] == prior[i];
            sum += matches;
            if (matches > threshold) {
                best = gap;
                threshold = matches + 32;
            }
        }
        return best > 8 && threshold > sum / limit + 352 ? best : 0;
    }

public:
    void observe(unsigned pos, int last, int kind, std::uint32_t word, std::uint32_t older_word) {
        if (word && kind != 1 && kind != 2 && kind != 7) {
            fourth_word = third_word;
            third_word = older_word;
            if (!first_word) first_word = word;
            word_position[word & 65535] = pos;
        }
        if (kind == 0 || kind == 5) {
            punctuation = last;
            distance = 0;
        } else {
            ++distance;
        }
        if (kind == 5) {
            previous_line = line;
            line = pos;
            first_word = 0;
        }
        if (kind == 4 || kind == 5) {
            ++spaces;
            token = 0;
        } else {
            spaces = 0;
            token = token * 263 + last;
        }
        space_mask = (space_mask << 1) | (kind == 4);
    }

    void extend(Keys& keys, View history, bool text, std::uint32_t prior_word, std::uint32_t older_word,
                std::uint32_t classes) {
        unsigned pos = history.size();
        unsigned last = keys[1];
        if (text) {
            auto word = keys[9];
            auto offset = pos - line;
            auto above = previous_line + offset;
            auto predicted = above < line ? history[above] : 0;
            keys[13] = token;
            keys[14] = prior_word * 263 + keys[3];
            keys[19] = older_word * 263 + word;
            keys[20] = third_word * 263 + word;
            keys[21] = prior_word * 263 + last;
            keys[22] = (spaces * 31 + punctuation) * 263 + word;
            keys[23] = word * 32 + std::bit_width(pos - word_position[word & 65535]);
            keys[24] = prior_word * 263 + keys[2];
            keys[25] = word * 263 + first_word;
            keys[26] = word * 263 + fourth_word;
            keys[27] = (space_mask & 0x3ffff) * 263 + keys[2];
            keys[28] = (std::min(distance, 32u) * 271 + punctuation) * 263 + last;
            keys[29] = (offset * 257 + predicted) * 263 + last;
            keys[30] = ((classes & 0x3ffff) * 269 + word) * 263 + last;
        } else {
            auto back = [&](unsigned n) -> unsigned { return pos >= n ? history[pos - n] : 0; };
            keys[23] = back(3);
            keys[24] = back(8) * 256 + last;
            keys[25] = back(4) * 256 + last;
            keys[26] = back(3) * 65536 + back(2) * 256 + back(5);
            keys[27] = back(4) * 65536 + back(8) * 256 + back(12);
            keys[28] = (pos & 7) * 256 + last;
            keys[29] = (pos & 3) * 65536 + keys[2];
            keys[30] = back(6) * 65536 + back(4) * 256 + back(2);
        }
        if (pos == 4096 || (pos && pos % 32768 == 0)) period = record_width(history);
        if (period) {
            column = pos % period;
            unsigned above = history[pos - period];
            unsigned preceding = history[pos - 2 * period];
            keys[23] = column;
            keys[24] = column * 256 + above;
            keys[25] = column * 256 + last;
            keys[26] = (column * 256 + preceding) * 256 + above;
        }
    }

    unsigned byte_context(unsigned previous, unsigned last) const {
        return period ? 65536 + column : previous * 256 + last;
    }

    template<int rate = 5, bool reading>
    int code(RangeCoder<reading>& coder, const Keys& keys, unsigned prefix, int score, int probability,
             int value) {
        auto& a = prefix_only[prefix];
        auto& b = after_one[prefix | (keys[1] << 8)];
        auto& c = after_two[mix_hash(prefix + (keys[2] << 8)) & 65535];
        auto& d = after_three[mix_hash(prefix + (keys[3] << 8)) & 65535];
        int x = std::clamp(score + 2688, 0, 5375);
        int i = x / 224, f = x % 224;
        int mean = (a.estimate(i, f) + b.estimate(i, f) + c.estimate(i, f) + d.estimate(i, f) + 2) / 4;
        int bit = coder.bit(std::clamp((mean * 3 + probability + 2) / 4, 1, 65535), value);
        a.learn<rate>(i, bit);
        b.learn<rate>(i, bit);
        c.learn<rate>(i, bit);
        d.learn<rate>(i, bit);
        return bit;
    }
};

} // namespace shove
