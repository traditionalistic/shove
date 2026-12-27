#pragma once

#include "columns.hpp"
#include "records.hpp"

namespace shove::fields {

using ans::require;

constexpr Byte text = 7, rows = 8, planes = 9, decimal = 10, absolute = 22, dictionary = 23, values = 24;
constexpr Byte fine = 128, striped = 64;
constexpr unsigned stripe_threshold = 512u << 10;
constexpr unsigned fine_threshold = 4u << 20;
inline bool is_decimal(Byte mode) { return mode >= decimal && mode < decimal + max_stride; }

inline unsigned width(Byte b) {
    return b >= 14 && b <= 31 ? b - 13 : 0;
}

// No byte can carry into its neighbour after the high bits are cleared.
inline bool has_range(const Byte* p, unsigned lo, unsigned hi) {
    auto x = word(p);
    auto v = x & (127 * sorted::ones);
    auto low = v + (128 - lo) * sorted::ones;
    auto high = v + (127 - hi) * sorted::ones;
    return low & ~high & ~x & (128 * sorted::ones);
}

template<Byte mode, bool inverse>
inline Bytes rearrange(View input, unsigned size, unsigned limit) {
    require(size && size <= sorted::block_size);
    if (!inverse) require(input.size() == size);
    constexpr bool predict = mode == rows || mode == planes;
    constexpr bool planar = mode == text || mode == planes;
    constexpr bool columns = predict || mode == absolute;
    constexpr unsigned slots = columns ? 64 : 256;
    Bytes out(inverse ? 0 : size);
    View shape = inverse ? input : View(out);
    struct Group {
        unsigned count = 0, pos = 0;
        Byte last[9]{};
    };
    std::array<Group, 18 * slots> groups{};
    unsigned col = 0;
    auto group = [&](unsigned i, unsigned n) -> Group& {
        auto slot = columns ? col++ % slots : i ? shape[i - 1] : 0;
        return groups[slots * (n - 1) + slot];
    };
    auto literal = [&](unsigned i) {
        if (!columns) return;
        if (shape[i] == '\n') col = 0;
        if (digit(shape[i]) && (!i || !digit(shape[i - 1]))) ++col;
    };

    unsigned head = 0;
    if (inverse) {
        // Widths alone tell the decoder where the text ends and each column starts.
        unsigned total = 0;
        while (total < size) {
            if (!columns && head + 8 <= shape.size() && total + 8 <= size && !has_range(&shape[head], 14, 31)) {
                head += 8;
                total += 8;
                continue;
            }
            require(head < shape.size());
            auto n = width(shape[head]);
            if (n) ++group(head, n).count;
            else literal(head);
            total += n ? n : 1;
            ++head;
        }
        require(total == size);
    } else {
        // Count each group while emitting width markers. Literal runs of
        // more than 18 digits still occupy a column.
        for (unsigned i = 0; i < size;) {
            if (!columns && i + 8 <= size && !has_range(&input[i], '0', '9')
                && !has_range(&input[i], 14, 31)) {
                std::memcpy(&out[head], &input[i], 8);
                i += 8;
                head += 8;
                continue;
            }
            Byte b = input[i];
            if (width(b)) return {};
            if (!digit(b)) {
                if (b == '\n') col = 0;
                out[head++] = b;
                ++i;
                continue;
            }
            unsigned start = i;
            do { ++i; } while (i < size && digit(input[i]));
            auto n = i - start;
            if (n <= 18 && (columns || n > 1)) {
                ++group(head, n).count;
                out[head++] = Byte(13 + n);
            } else {
                std::memcpy(&out[head], &input[start], n);
                head += n;
                ++col;
            }
        }
    }
    unsigned end = head;
    for (unsigned k = 0; k < groups.size(); ++k) {
        groups[k].pos = end;
        end += groups[k].count * (1 + k / (slots * 2));
    }
    bool singles = true;
    if (inverse) require(end == input.size());
    else {
        // Only a one-digit field can expand the text. Leave all such
        // digits literal if their extra column would exceed the BWT limit.
        if (columns && end > limit) {
            unsigned skip = groups[slots].pos - head;
            for (unsigned k = slots; k < groups.size(); ++k) groups[k].pos -= skip;
            end -= skip;
            singles = false;
        }
        if (end == head) return {};
    }
    out.resize(inverse ? size : end);
    if (!inverse) shape = View(out).first(head);

    col = 0;
    unsigned pos = 0;
    for (unsigned i = 0; i < head; ++i) {
        if (!columns && i + 8 <= head && !has_range(&shape[i], 14, 31)) {
            if (inverse) std::memcpy(&out[pos], &shape[i], 8);
            pos += 8;
            i += 7;
            continue;
        }
        auto n = width(shape[i]);
        if (!n) {
            literal(i);
            if (inverse) out[pos] = shape[i];
            ++pos;
            continue;
        }
        auto& g = group(i, n);
        if (!inverse && !singles && n == 1) {
            out[i] = input[pos++];
            continue;
        }
        unsigned pairs = (n + 1) / 2;
        for (unsigned j = 0; j < pairs; ++j) {
            auto k = g.pos + (planar ? j * g.count : j);
            bool single = !j && (n & 1);
            unsigned radix = single ? 10 : 100;
            if (inverse) {
                unsigned v = unsigned(input[k]) - 128;
                require(v < radix);
                if (predict) {
                    v += g.last[j];
                    if (v >= radix) v -= radix;
                    g.last[j] = Byte(v);
                }
                if (!single) out[pos++] = Byte('0' + v / 10);
                out[pos++] = Byte('0' + v % 10);
            } else {
                unsigned v = input[pos++] - '0';
                if (!single) v = v * 10 + input[pos++] - '0';
                if (predict) {
                    unsigned prev = std::exchange(g.last[j], Byte(v));
                    v = v + (v < prev ? radix : 0) - prev;
                }
                out[k] = Byte(128 + v);
            }
        }
        g.pos += planar ? 1 : pairs;
    }
    return out;
}

// Keep mode and direction tests outside both passes over the byte stream.
template<bool inverse>
inline Bytes layout(View input, unsigned size, Byte mode, unsigned limit = sorted::block_size) {
    if (mode == values) {
        if constexpr (inverse) return columns::decode(input, size);
        else return columns::encode(input);
    }
    if (mode == dictionary) {
        if constexpr (inverse) return records::decode(input, size);
        auto sep = records::separator(fast::probe(input));
        return sep ? records::encode(input, sep) : Bytes{};
    }
    if (mode == text) return rearrange<text, inverse>(input, size, limit);
    if (mode == rows) return rearrange<rows, inverse>(input, size, limit);
    if (mode == planes) return rearrange<planes, inverse>(input, size, limit);
    if (mode == absolute) return rearrange<absolute, inverse>(input, size, limit);
    return rearrange<decimal, inverse>(input, size, limit);
}

inline Byte choose(View data, unsigned budget = 1) {
    if (data.size() < 65536) return raw;
    auto sample = fast::probe(data);
    unsigned digits = 0, lines = 0;
    for (Byte b : sample) {
        if (b < 32 && b != '\n' && b != '\r' && b != '\t') return raw;
        digits += digit(b);
        lines += b == '\n';
    }
    auto sep = data.size() >= stripe_threshold ? records::separator(sample) : Byte{};
    if (digits < sample.size() / 128 && !sep) return raw;
    if (digits > sample.size() / 4 && lines < 8) {
        auto candidate = candidate_filter(sample);
        if (candidate < decimals) return raw;
        auto stride = candidate - decimals + 1;
        auto plain = sorted::encode(sample).size();
        filter_decimals(sample, stride, false);
        auto tmp = layout<false>(sample, sample.size(), decimal);
        if (tmp.empty()) return raw;
        auto cost = sorted::encode(tmp).size() + 3;
        return cost < plain && cost < sorted::encode(sample).size() ? decimal + stride - 1 : raw;
    }
    // The choice depends only on sizes and the fixed order below.
    auto limit = std::uint64_t(sorted::block_size) * sample.size() / data.size();
    Byte modes[7]{raw};
    unsigned count = 1;
    if (digits >= sample.size() / 128) modes[count++] = text;
    if (digits > sample.size() / 8 && lines >= 8) {
        modes[count++] = rows;
        modes[count++] = planes;
        modes[count++] = absolute;
    }
    if (data.size() >= (1u << 20) && digits >= sample.size() / 3 && lines >= 64) modes[count++] = values;
    if (sep) modes[count++] = dictionary;

    unsigned costs[std::size(modes)]{};
    parallel::for_each(count, budget, [&](unsigned i) {
        auto m = modes[i];
        if (m == raw) {
            costs[i] = sorted::encode(sample).size();
            // Rare digit groups cost proportionally more on a 48 KiB probe.
            if (digits <= sample.size() / 8) costs[i] += costs[i] / 160;
            return;
        }
        auto tmp = m == dictionary ? records::encode(sample, sep) : layout<false>(sample, sample.size(), m, limit);
        if (tmp.empty() || (m == dictionary && tmp.size() * 2 >= sample.size())) return;
        costs[i] = sorted::encode(tmp).size() + 3;
    });
    // The structured transforms must beat the best simpler layout by 4%.
    Byte mode = raw;
    auto best = costs[0];
    for (unsigned i = 1; i < count; ++i) {
        if (!costs[i] || costs[i] >= best) continue;
        if (modes[i] == values || modes[i] == dictionary) {
            if (costs[i] * 100 < best * 96) return modes[i];
        } else {
            mode = modes[i];
            best = costs[i];
        }
    }
    return mode;
}

struct FieldHistory : sorted::History {
    // Older unflagged SHX1 fields used extra rank tables at 4 MiB.
    bool fine;
    explicit FieldHistory(unsigned n) : History(n), fine(n >= fine_threshold) {}
    unsigned contexts() const { return fine ? 192 : History::contexts(); }
    unsigned for_rank(Byte s) const {
        if (!fine) return History::for_rank(s);
        return 16 * std::min(7u, rank >> 2) + std::min(15u, ranks[s] >> 2);
    }
    unsigned for_length(Byte s, unsigned r) const {
        return (fine ? 64 : 0) + History::for_length(s, r);
    }
};

inline Block pack(Bytes data, unsigned budget = 1) {
    auto mode = choose(data, budget);
    if (mode != raw) {
        if (is_decimal(mode)) filter_decimals(data, mode - decimal + 1, false);
        auto adjusted = layout<false>(data, data.size(), mode);
        if (!adjusted.empty()) {
            auto size = data.size();
            Bytes{}.swap(data);
            bool large = adjusted.size() >= stripe_threshold;
            auto encoded = large ? sorted::encode<sorted::Striped>(adjusted, budget, fast::prefer_reverse(adjusted))
                                 : sorted::encode(adjusted);
            if (encoded.size() + 3 < size) {
                ans::put16(encoded, adjusted.size());
                encoded.push_back(Byte(adjusted.size() >> 16));
                return {Byte(mode | (large ? striped : 0)), std::move(encoded)};
            }
            data = layout<true>(adjusted, size, mode);
        }
        if (is_decimal(mode)) filter_decimals(data, mode - decimal + 1, true);
    }
    if (data.size() < stripe_threshold) return fast::pack(std::move(data));
    auto block = fast::pack<sorted::Striped>(std::move(data), budget);
    if (block.mode == fast::runs || block.mode == fast::samples) block.mode |= striped;
    return block;
}

inline Bytes unpack(Block b, unsigned size, unsigned workers) {
    bool large = b.mode & fine;
    bool split = b.mode & striped;
    require(!large || !split);
    b.mode &= ~(fine | striped);
    if ((b.mode < text || b.mode >= decimal + max_stride) && b.mode != absolute && b.mode != dictionary && b.mode != values) {
        if (split) {
            require((b.mode == fast::runs || b.mode == fast::samples) && size >= stripe_threshold);
            return fast::unpack<sorted::Striped>(std::move(b), size, workers);
        }
        if (!large) return fast::unpack(std::move(b), size, workers);
        require(b.mode == fast::runs && size >= fine_threshold);
        return fast::unpack<sorted::FineHistory>(std::move(b), size, workers);
    }
    require(b.data.size() >= 3);
    ans::Reader in{View(b.data).last(3)};
    unsigned n = in.word();
    n |= unsigned(in.byte()) << 16;
    require(n <= size + (size + 1) / 2);
    require(!large || (n >= fine_threshold && b.mode != dictionary && b.mode != values));
    if (b.mode == dictionary || b.mode == values) require(n < size && split == (n >= stripe_threshold));
    auto stream = View(b.data).first(b.data.size() - 3);
    require(!split || n >= stripe_threshold);
    auto adjusted = split ? sorted::decode<sorted::Striped>(stream, n, workers)
                  : large ? sorted::decode<sorted::FineHistory>(stream, n, workers)
                          : sorted::decode<FieldHistory>(stream, n, workers);
    auto out = layout<true>(adjusted, size, b.mode);
    if (is_decimal(b.mode)) filter_decimals(out, b.mode - decimal + 1, true);
    return out;
}

} // namespace shove::fields
