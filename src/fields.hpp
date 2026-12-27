#pragma once

#include "columns.hpp"
#include "records.hpp"

namespace shove::fields {

using ans::require;
using columns::width;

constexpr Byte text = 7, rows = 8, planes = 9, decimal = 10;
constexpr Byte absolute = 22, dictionary = 23, values = 24;
constexpr Byte fine = 128, striped = 64;
constexpr unsigned stripe_threshold = 512u << 10;
constexpr unsigned fine_threshold = 4u << 20;
inline bool is_decimal(Byte mode) {
    return mode >= decimal && mode < decimal + max_stride;
}

inline bool is_field(Byte mode) {
    return (mode >= text && mode <= planes) || is_decimal(mode) || mode == absolute ||
           mode == dictionary || mode == values;
}

// No byte can carry into its neighbour after the high bits are cleared.
inline bool has_range(const Byte* p, unsigned lo, unsigned hi) {
    auto x = word(p);
    auto v = x & (127 * sorted::ones);
    auto low = v + (128 - lo) * sorted::ones;
    auto high = v + (127 - hi) * sorted::ones;
    return low & ~high & ~x & (128 * sorted::ones);
}

struct Group {
    unsigned count = 0, pos = 0;
    Byte last[9]{};
};

// Group equal-width numbers by column in tables, or by the preceding byte in free text.
template<bool by_column>
struct Groups {
    static constexpr unsigned slots = by_column ? 64 : 256;
    std::array<Group, 18 * slots> groups{};
    unsigned column = 0;

    Group& next(View shape, unsigned pos, unsigned digits) {
        unsigned slot = pos ? shape[pos - 1] : 0;
        if constexpr (by_column) slot = column++ % slots;
        return groups[slots * (digits - 1) + slot];
    }

    void literal(View shape, unsigned pos) {
        if constexpr (!by_column) return;
        if (shape[pos] == '\n') column = 0;
        if (digit(shape[pos]) && (!pos || !digit(shape[pos - 1]))) ++column;
    }

    // Width markers determine the end of the text without a separate length.
    unsigned read_shape(View shape, unsigned size) {
        unsigned head = 0, total = 0;
        while (total < size) {
            if (!by_column && head + 8 <= shape.size() && total + 8 <= size &&
                !has_range(&shape[head], 14, 31)) {
                head += 8;
                total += 8;
                continue;
            }
            require(head < shape.size());
            auto digits = width(shape[head]);
            if (digits)
                ++next(shape, head, digits).count;
            else
                literal(shape, head);
            total += digits ? digits : 1;
            ++head;
        }
        require(total == size);
        return head;
    }

    unsigned write_shape(View input, Bytes& shape) {
        unsigned head = 0;
        for (unsigned i = 0; i < input.size();) {
            if (!by_column && i + 8 <= input.size() && !has_range(&input[i], '0', '9') &&
                !has_range(&input[i], 14, 31)) {
                std::memcpy(&shape[head], &input[i], 8);
                i += 8;
                head += 8;
                continue;
            }
            Byte b = input[i];
            if (width(b)) return 0;
            if (!digit(b)) {
                if (b == '\n') column = 0;
                shape[head++] = b;
                ++i;
                continue;
            }

            unsigned start = i;
            while (i < input.size() && digit(input[i])) ++i;
            auto digits = i - start;
            if (digits <= 18 && (by_column || digits > 1)) {
                ++next(shape, head, digits).count;
                shape[head++] = Byte(columns::marker + digits);
            } else {
                std::memcpy(&shape[head], &input[start], digits);
                head += digits;
                ++column;
            }
        }
        return head;
    }

    unsigned set_offsets(unsigned head, unsigned limit, bool& singles) {
        unsigned end = head;
        for (unsigned k = 0; k < groups.size(); ++k) {
            groups[k].pos = end;
            end += groups[k].count * (1 + k / (slots * 2));
        }
        // Only single digits can expand the text. Keep them literal if the
        // extra column would exceed the available BWT space.
        if (by_column && end > limit) {
            unsigned skip = groups[slots].pos - head;
            for (unsigned k = slots; k < groups.size(); ++k) groups[k].pos -= skip;
            end -= skip;
            singles = false;
        }
        column = 0;
        return end;
    }
};

template<Byte mode, bool inverse>
inline Bytes rearrange(View input, unsigned size, unsigned limit) {
    require(size && size <= sorted::block_size);
    if (!inverse) require(input.size() == size);
    constexpr bool predict = mode == rows || mode == planes;
    constexpr bool planar = mode == text || mode == planes;
    constexpr bool by_column = predict || mode == absolute;
    Groups<by_column> groups;
    Bytes out(inverse ? 0 : size);
    unsigned head = inverse ? groups.read_shape(input, size) : groups.write_shape(input, out);
    if (!head) return {};
    bool singles = true;
    unsigned end = groups.set_offsets(head, inverse ? UINT32_MAX : limit, singles);
    if (inverse)
        require(end == input.size());
    else if (end == head)
        return {};

    out.resize(inverse ? size : end);
    View shape = inverse ? input.first(head) : View(out).first(head);
    unsigned pos = 0;
    for (unsigned i = 0; i < head; ++i) {
        if (!by_column && i + 8 <= head && !has_range(&shape[i], 14, 31)) {
            if (inverse) std::memcpy(&out[pos], &shape[i], 8);
            pos += 8;
            i += 7;
            continue;
        }
        auto digits = width(shape[i]);
        if (!digits) {
            groups.literal(shape, i);
            if (inverse) out[pos] = shape[i];
            ++pos;
            continue;
        }
        auto& group = groups.next(shape, i, digits);
        if (!inverse && !singles && digits == 1) {
            out[i] = input[pos++];
            continue;
        }
        unsigned pairs = (digits + 1) / 2;
        for (unsigned j = 0; j < pairs; ++j) {
            auto offset = group.pos + (planar ? j * group.count : j);
            bool single = !j && (digits & 1);
            unsigned radix = single ? 10 : 100;
            if (inverse) {
                unsigned value = unsigned(input[offset]) - 128;
                require(value < radix);
                if (predict) {
                    value += group.last[j];
                    if (value >= radix) value -= radix;
                    group.last[j] = Byte(value);
                }
                if (!single) out[pos++] = Byte('0' + value / 10);
                out[pos++] = Byte('0' + value % 10);
            } else {
                unsigned value = input[pos++] - '0';
                if (!single) value = value * 10 + input[pos++] - '0';
                if (predict) {
                    unsigned previous = std::exchange(group.last[j], Byte(value));
                    value = value + (value < previous ? radix : 0) - previous;
                }
                out[offset] = Byte(128 + value);
            }
        }
        group.pos += planar ? 1 : pairs;
    }
    return out;
}

template<bool inverse>
inline Bytes layout(View input, unsigned size, Byte mode, unsigned limit = sorted::block_size) {
    if (mode == values) {
        if constexpr (inverse)
            return columns::decode(input, size);
        else
            return columns::encode(input);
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
        auto transformed = layout<false>(sample, sample.size(), decimal);
        if (transformed.empty()) return raw;
        auto cost = sorted::encode(transformed).size() + 3;
        return cost < plain && cost < sorted::encode(sample).size() ? decimal + stride - 1 : raw;
    }
    auto limit = std::uint64_t(sorted::block_size) * sample.size() / data.size();
    Byte modes[7]{raw};
    unsigned count = 1;
    if (digits >= sample.size() / 128) modes[count++] = text;
    if (digits > sample.size() / 8 && lines >= 8) {
        modes[count++] = rows;
        modes[count++] = planes;
        modes[count++] = absolute;
    }
    if (data.size() >= (1u << 20) && digits >= sample.size() / 3 && lines >= 64)
        modes[count++] = values;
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
        auto transformed = m == dictionary ? records::encode(sample, sep)
                                           : layout<false>(sample, sample.size(), m, limit);
        if (transformed.empty() || (m == dictionary && transformed.size() * 2 >= sample.size())) return;
        costs[i] = sorted::encode(transformed).size() + 3;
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
            auto encoded = large ? sorted::encode<sorted::Striped>(adjusted, budget,
                                                                   fast::prefer_reverse(adjusted))
                                 : sorted::encode(adjusted);
            if (encoded.size() + 3 < size) {
                ans::put24(encoded, adjusted.size());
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

inline Bytes unpack(Block block, unsigned size, unsigned workers) {
    bool legacy = block.mode & fine;
    bool split = block.mode & striped;
    require(!legacy || !split);
    block.mode &= ~(fine | striped);
    if (!is_field(block.mode)) {
        if (split) {
            require((block.mode == fast::runs || block.mode == fast::samples) &&
                    size >= stripe_threshold);
            return fast::unpack<sorted::Striped>(std::move(block), size, workers);
        }
        if (!legacy) return fast::unpack(std::move(block), size, workers);
        require(block.mode == fast::runs && size >= fine_threshold);
        return fast::unpack<sorted::FineHistory>(std::move(block), size, workers);
    }
    require(block.data.size() >= 3);
    ans::Reader in{View(block.data).last(3)};
    auto transformed_size = in.read24();
    require(transformed_size <= size + (size + 1) / 2);
    bool structured = block.mode == dictionary || block.mode == values;
    if (legacy) require(!structured && transformed_size >= fine_threshold);
    if (split) require(transformed_size >= stripe_threshold);
    if (structured) require(transformed_size < size && split == (transformed_size >= stripe_threshold));

    auto stream = View(block.data).first(block.data.size() - 3);
    Bytes adjusted;
    if (split)
        adjusted = sorted::decode<sorted::Striped>(stream, transformed_size, workers);
    else if (legacy)
        adjusted = sorted::decode<sorted::FineHistory>(stream, transformed_size, workers);
    else
        adjusted = sorted::decode<FieldHistory>(stream, transformed_size, workers);
    auto out = layout<true>(adjusted, size, block.mode);
    if (is_decimal(block.mode)) filter_decimals(out, block.mode - decimal + 1, true);
    return out;
}

} // namespace shove::fields
