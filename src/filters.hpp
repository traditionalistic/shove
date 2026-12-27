#pragma once

#include "model.hpp"

namespace shove {

constexpr unsigned max_stride = 8;

inline int sample_at(View data, std::size_t index) {
    return data[2 * index] | (data[2 * index + 1] << 8);
}

// Each interleaved channel learns how much of its last step to carry forward.
inline Bytes filter_words(View input, unsigned stride, bool inverse) {
    struct Channel {
        int last = 0;
        int slope = 0;
        int gain = 0;
    };
    std::array<Channel, max_stride> channels{};
    auto count = input.size() / 2;
    Bytes output(input.size());
    for (std::size_t i = 0; i < count; ++i) {
        auto& ch = channels[i % stride];
        int prediction = ch.last + ch.slope * ch.gain / 128;
        int error, sample;
        if (inverse) {
            int folded = input[i] | (input[i + count] << 8);
            error = (folded >> 1) ^ -(folded & 1);
            sample = std::uint16_t(prediction + error);
            output[2 * i] = Byte(sample);
            output[2 * i + 1] = Byte(sample >> 8);
        } else {
            sample = sample_at(input, i);
            error = std::int16_t(sample - prediction);
            int folded = error < 0 ? -2 * error - 1 : 2 * error;
            output[i] = Byte(folded);
            output[i + count] = Byte(folded >> 8);
        }
        if (ch.slope && error) {
            int change = (error < 0) == (ch.slope < 0) ? 1 : -1;
            ch.gain = std::clamp(ch.gain + change, -128, 128);
        }
        ch.slope = std::int16_t(sample - ch.last);
        ch.last = sample;
    }
    if (input.size() % 2) output.back() = input.back();
    return output;
}

struct Decimal {
    std::uint64_t value = 0;
    int fraction = 0;
};

inline constexpr auto powers_of_ten = [] {
    std::array<std::uint64_t, 19> table{1};
    for (unsigned i = 1; i < table.size(); ++i) table[i] = table[i - 1] * 10;
    return table;
}();

inline bool digit(Byte b) {
    return b >= '0' && b <= '9';
}

// Only the digits change. Their positions, including leading zeroes, carry the format.
template<class Visit>
void scan_decimals(View input, Visit visit) {
    for (std::size_t i = 0; i < input.size();) {
        if (!digit(input[i])) {
            ++i;
            continue;
        }
        auto start = i;
        while (i < input.size() && digit(input[i])) ++i;
        auto integer_end = i;
        if (i + 1 < input.size() && input[i] == '.' && digit(input[i + 1])) {
            ++i;
            while (i < input.size() && digit(input[i])) ++i;
        }
        auto digits = i - start - (i != integer_end);
        if (digits > 18) continue;
        Decimal number;
        if (i != integer_end) number.fraction = int(i - integer_end - 1);
        for (auto j = start; j < i; ++j)
            if (j != integer_end) number.value = number.value * 10 + input[j] - '0';
        visit(number, powers_of_ten[digits], start, i);
    }
}

inline std::uint64_t predict_decimal(Decimal previous, int fraction, std::uint64_t modulus) {
    int change = fraction - previous.fraction;
    if (change < 0) {
        auto divisor = powers_of_ten[-change];
        return ((previous.value + divisor / 2) / divisor) % modulus;
    }
    auto factor = powers_of_ten[change];
    return previous.value % (modulus / factor) * factor;
}

inline std::uint64_t fold_decimal(std::uint64_t value, std::uint64_t prediction,
                                  std::uint64_t modulus) {
    auto distance = (value + modulus - prediction) % modulus;
    return distance < modulus / 2 ? 2 * distance : 2 * (modulus - distance) - 1;
}

inline void filter_decimals(Bytes& data, unsigned stride, bool inverse) {
    std::array<Decimal, max_stride> history{};
    unsigned slot = 0;
    scan_decimals(data, [&](Decimal number, std::uint64_t modulus, std::size_t start, std::size_t end) {
        auto prediction = predict_decimal(history[slot], number.fraction, modulus);
        auto value = number.value;
        if (inverse) {
            auto offset = value % 2 ? modulus - value / 2 - 1 : value / 2;
            value = (prediction + offset) % modulus;
        } else {
            value = fold_decimal(value, prediction, modulus);
        }
        history[slot] = {inverse ? value : number.value, number.fraction};
        slot = (slot + 1) % stride;
        while (end > start) {
            --end;
            if (data[end] == '.') continue;
            data[end] = Byte('0' + value % 10);
            value /= 10;
        }
    });
}

} // namespace shove
