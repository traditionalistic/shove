#pragma once

#include "fast.hpp"

namespace shove::columns {

using ans::require;
using Number = std::uint64_t;
constexpr unsigned limit = 32;
constexpr Byte marker = 13;
constexpr unsigned width(Byte b) {
    return b >= 14 && b <= 31 ? b - marker : 0;
}

// Unsigned wraparound keeps predictions reversible even when a product overflows.
enum Method : Byte { absolute, previous, linear, sum, difference, product };

struct Model {
    Byte method = absolute, a = 0, b = 0;

    Number predict(Number last, Number change, Number x, Number y) const {
        switch (method) {
        case previous: return last;
        case linear: return last + change;
        case sum: return x + y;
        case difference: return x - y;
        case product: return x * y;
        default: return 0;
        }
    }

    Number residual(Number value, Number guess) const {
        if (method == absolute) return value;
        Number delta = value - guess;
        return (delta << 1) ^ -(delta >> 63);
    }

    Number restore(Number error, Number guess) const {
        if (method == absolute) return error;
        return guess + ((error >> 1) ^ -(error & 1));
    }
};

struct Column {
    std::vector<Number> values;
    unsigned trailing_zeros = 18;
};
using Columns = std::array<Column, limit>;

inline Model fit(const Columns& columns, unsigned col) {
    const auto& data = columns[col].values;
    auto samples = std::min<unsigned>(data.size(), 96);
    unsigned best = UINT32_MAX;
    Model chosen;
    auto test = [&](Model candidate) {
        unsigned cost = candidate.method >= sum ? 32 : 0;
        Number last = 0, change = 0;
        for (unsigned i = 0; i < samples; ++i) {
            auto x = columns[candidate.a].values[i], y = columns[candidate.b].values[i];
            auto error = candidate.residual(data[i], candidate.predict(last, change, x, y));
            cost += std::bit_width(error);
            if (cost >= best) return;
            change = data[i] - last;
            last = data[i];
        }
        chosen = candidate;
        best = cost;
    };
    test({absolute});
    test({previous});
    test({linear});
    for (Byte a = 0; a < col; ++a) {
        for (Byte b = 0; b < a; ++b) {
            test({sum, a, b});
            test({difference, a, b});
            test({difference, b, a});
            test({product, a, b});
        }
    }
    return chosen;
}

// Keep literal punctuation and digit widths in a reusable row template.
// A pair of widths separated by a decimal point is one fixed-point value.
inline unsigned parse(View line, Bytes& shape, Number* values) {
    unsigned col = 0;
    shape.clear();
    for (unsigned i = 0; i < line.size();) {
        if (!digit(line[i])) {
            shape.push_back(line[i++]);
            continue;
        }
        if (col == limit) return 0;
        Number x = 0;
        unsigned start = i;
        do {
            x = x * 10 + line[i++] - '0';
        } while (i < line.size() && digit(line[i]));
        unsigned digits = i - start;
        if (digits > 18) return 0;
        shape.push_back(Byte(marker + digits));
        if (i + 1 < line.size() && line[i] == '.' && digit(line[i + 1])) {
            unsigned dot = i++;
            do {
                x = x * 10 + line[i++] - '0';
            } while (i < line.size() && digit(line[i]));
            if (i - start > 19) return 0;
            shape.push_back('.');
            shape.push_back(Byte(marker + i - dot - 1));
        }
        values[col++] = x;
    }
    return col;
}

inline unsigned slot(View shape) {
    unsigned h = 0;
    for (auto b : shape) h = h * 269 + b;
    return 1 + (h * 0x9e3779b9u >> 24) % 255;
}

inline void encode_column(Columns& columns, unsigned index, Bytes& out) {
    auto& column = columns[index];
    auto scale = powers_of_ten[column.trailing_zeros];
    if (scale > 1) {
        for (auto& value : column.values) value /= scale;
    }

    auto model = fit(columns, index);
    out.push_back(Byte(8 * column.trailing_zeros + model.method));
    if (model.method >= sum) out.insert(out.end(), {model.a, model.b});

    Bytes body;
    body.reserve(column.values.size());
    unsigned run = 0;
    auto flush_zeros = [&] {
        if (!run) return;
        body.push_back(0);
        write_int(body, run - 1);
        run = 0;
    };

    Number last = 0, change = 0;
    for (unsigned i = 0; i < column.values.size(); ++i) {
        auto value = column.values[i];
        auto guess =
            model.predict(last, change, columns[model.a].values[i], columns[model.b].values[i]);
        auto error = model.residual(value, guess);
        if (error) {
            flush_zeros();
            write_int(body, error);
        } else {
            ++run;
        }
        change = value - last;
        last = value;
    }
    flush_zeros();
    write_int(out, body.size());
    out.insert(out.end(), body.begin(), body.end());
}

inline Bytes encode(View data) {
    Columns columns;
    std::array<Bytes, 256> cache;
    Bytes shape, rows;
    Number values[limit];
    unsigned count = 0, kept = 0;
    for (unsigned start = 0; start < data.size();) {
        unsigned end = start;
        while (end < data.size()) {
            auto b = data[end++];
            if (width(b)) return {};
            if (b == '\n') break;
        }
        auto line = data.subspan(start, end - start);
        auto n = start && line.back() == '\n' ? parse(line, shape, values) : 0;
        if (!count && n >= 2) count = n;
        if (!n || n != count) {
            rows.push_back(0);
            write_int(rows, line.size());
            rows.insert(rows.end(), line.begin(), line.end());
        } else {
            ++kept;
            auto id = slot(shape);
            if (cache[id] != shape) {
                rows.push_back(0);
                write_int(rows, shape.size());
                rows.insert(rows.end(), shape.begin(), shape.end());
                cache[id] = shape;
            } else {
                rows.push_back(Byte(id));
            }
            for (unsigned c = 0; c < n; ++c) {
                auto& col = columns[c];
                auto v = values[c];
                col.values.push_back(v);
                while (col.trailing_zeros && v % powers_of_ten[col.trailing_zeros])
                    --col.trailing_zeros;
            }
        }
        start = end;
        if (rows.size() > data.size() / 4) return {};
    }
    if (kept < 64) return {};
    Bytes out{Byte(count)};
    write_int(out, rows.size());
    out.insert(out.end(), rows.begin(), rows.end());
    for (unsigned c = 0; c < count; ++c) {
        encode_column(columns, c, out);
        if (out.size() >= data.size()) return {};
    }
    return out;
}

// Write from right to left so the fractional part leaves the integer part in v.
inline void digits(Byte* end, unsigned count, Number& v) {
    static constexpr auto pairs = [] {
        std::array<Byte, 200> table{};
        for (unsigned i = 0; i < 100; ++i) {
            table[2 * i] = Byte('0' + i / 10);
            table[2 * i + 1] = Byte('0' + i % 10);
        }
        return table;
    }();
    while (count >= 2) {
        end -= 2;
        std::memcpy(end, pairs.data() + 2 * (v % 100), 2);
        v /= 100;
        count -= 2;
    }
    if (count) {
        end[-1] = Byte('0' + v % 10);
        v /= 10;
    }
}

struct Track {
    Model model;
    Number last = 0, change = 0;
    unsigned trailing_zeros = 0;
    unsigned run = 0;
    View body;

    void read_header(ans::Reader& in, unsigned index) {
        auto code = in.byte();
        model.method = code & 7;
        trailing_zeros = code >> 3;
        require(model.method <= product && trailing_zeros <= 18);
        if (model.method >= sum) {
            model.a = in.byte();
            model.b = in.byte();
            require(model.a < index && model.b < index);
        }
        body = ans::chunk(in.data);
    }

    Number next_error(unsigned size) {
        if (run) {
            --run;
            return 0;
        }
        auto error = read_int<10>(body);
        if (!error) {
            auto repeats = read_int(body);
            require(repeats < size);
            run = unsigned(repeats);
        }
        return error;
    }

    Number next_value(std::span<const Track> tracks, unsigned digits, unsigned size) {
        auto guess = model.predict(last, change, tracks[model.a].last, tracks[model.b].last);
        auto value = model.restore(next_error(size), guess);
        change = value - last;
        last = value;

        // Validate the unscaled value first so multiplication cannot wrap.
        auto significant = digits - std::min(digits, trailing_zeros);
        require(value < powers_of_ten[significant]);
        return value * powers_of_ten[trailing_zeros];
    }
};

inline Bytes decode(View data, unsigned size) {
    std::array<Track, limit> tracks{};
    std::array<View, 256> cache{};
    ans::Reader in{data};
    unsigned count = in.byte();
    require(count >= 2 && count <= limit);
    auto rows = ans::chunk(in.data);
    for (unsigned c = 0; c < count; ++c) tracks[c].read_header(in, c);
    require(in.data.empty());
    Bytes out(size);
    unsigned pos = 0;
    while (!rows.empty()) {
        auto id = rows.front();
        rows = rows.subspan(1);
        View shape = cache[id];
        if (!id) {
            shape = ans::chunk(rows);
            if (std::any_of(shape.begin(), shape.end(), width)) cache[slot(shape)] = shape;
        }
        require(!shape.empty() && shape.size() <= size - pos);
        unsigned c = 0;
        for (unsigned i = 0; i < shape.size(); ++i) {
            auto w = width(shape[i]);
            if (!w) {
                require(pos < size);
                out[pos++] = shape[i];
                continue;
            }
            require(c < count);
            auto fraction = i + 2 < shape.size() && shape[i + 1] == '.' ? width(shape[i + 2]) : 0;
            auto digits_count = w + fraction;
            auto length = digits_count + (fraction != 0);
            require(digits_count <= 18 && length <= size - pos);
            auto value = tracks[c++].next_value(tracks, digits_count, size);
            if (fraction) {
                digits(out.data() + pos + length, fraction, value);
                out[pos + w] = '.';
                i += 2;
            }
            digits(out.data() + pos + w, w, value);
            pos += length;
        }
        require(!c || c == count);
    }
    for (const auto& track : tracks) require(track.body.empty() && !track.run);
    require(pos == size);
    return out;
}

} // namespace shove::columns
