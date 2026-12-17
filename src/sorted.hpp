#pragma once

#include "ans.hpp"

#include <libsais.h>
#include <numeric>

namespace shove::sorted {

using ans::require;
constexpr unsigned interval = 65536;
constexpr unsigned block_size = 12u << 20;
static_assert(block_size < (1u << 24));

// The queue is ordered by next use. Its front is the current run's symbol.
// On small blocks pool the rare contexts to avoid paying for sparse tables.
struct History {
    unsigned rank = 0, length = 0;
    unsigned ranks[256]{}, lengths[256]{};
    unsigned shift;

    explicit History(unsigned size) : shift(21 - std::clamp<int>(std::bit_width(size), 15, 21)) {}
    unsigned contexts() const { return 128 >> shift; }

    unsigned for_rank(Byte s) const {
        return (8 * std::min(7u, rank >> 2) + std::min(7u, ranks[s] >> 3)) >> shift;
    }
    unsigned for_length(Byte s, unsigned r) const {
        return (64 + 16 * std::min(3u, length >> 2) + 4 * std::min(3u, r)
                + std::min(3u, lengths[s] >> 2)) >> shift;
    }
    void update(Byte s, unsigned r, unsigned n) {
        unsigned l = std::bit_width(n) - 1;
        rank += r - (rank >> 3);
        length += l - (length >> 3);
        ranks[s] += r - (ranks[s] >> 3);
        lengths[s] += l - (lengths[s] >> 3);
    }
};

inline Bytes encode(View input) {
    auto size = unsigned(input.size());
    require(size && size <= block_size);
    Bytes column(size);
    std::vector<std::int32_t> starts((size + interval - 1) / interval);
    History history(size);
    // A run consumes at most two tokens per input byte, including length extensions.
    ans::Encoder coder(history.contexts(), 2 * size);
    if (libsais_bwt_aux(input.data(), column.data(), coder.workspace(), size, 0, nullptr,
                        interval, starts.data()) != 0)
        throw std::runtime_error("block sorting failed");

    // A backwards pass gives the exact future rank. Zero means the last use.
    Byte queue[256]{};
    unsigned active = 0;
    Bytes ranks(size);
    for (unsigned end = size; end;) {
        Byte s = column[end - 1];
        auto found = active > 1 && queue[1] == s ? queue + 1 :
                     active > 2 && queue[2] == s ? queue + 2 :
                     static_cast<const Byte*>(std::memchr(queue, s, active));
        unsigned q = found ? unsigned(found - queue) : active++;
        if (q < 8 && std::endian::native == std::endian::little) {
            auto v = word(queue), mask = ~std::uint64_t{255} << (8 * q);
            v = (v & mask) | ((v << 8) & ~mask) | s;
            std::memcpy(queue, &v, 8);
        } else {
            std::memmove(queue + 1, queue, q);
            queue[0] = s;
        }
        do { --end; } while (end && column[end - 1] == s);
        ranks[end] = found ? Byte(q) : Byte(0);
    }

    Bytes out;
    out.reserve(size / 2);
    for (auto p : starts) {
        ans::put16(out, p);
        out.push_back(Byte(p >> 16));
    }
    out.push_back(Byte(active - 1));
    out.insert(out.end(), queue, queue + active);
    for (unsigned pos = 0; pos < size;) {
        Byte s = column[pos], q = ranks[pos];
        unsigned start = pos;
        do { ++pos; } while (pos < size && column[pos] == s);
        unsigned n = pos - start;
        unsigned r = std::bit_width(q | 1u) - 1;
        coder.put(history.for_rank(s), q);
        auto context = history.for_length(s, r);
        unsigned left = n - 1;
        while (left >= UINT16_MAX) {
            coder.put(context, UINT16_MAX);
            left -= UINT16_MAX;
        }
        coder.put(context, std::uint16_t(left));
        history.update(s, r, n);
    }
    coder.finish(out);
    return out;
}

// Each entry packs the previous row index and its byte. All links are built
// locally, so even a damaged column can only point inside this table.
inline Bytes inverse(Bytes column, const std::vector<unsigned>& starts) {
    unsigned n = column.size();
    auto links = std::make_unique_for_overwrite<std::uint32_t[]>(n + 1);
    std::array<unsigned, 256> offset{};
    for (Byte s : column) ++offset[s];
    std::exclusive_scan(offset.begin(), offset.end(), offset.begin(), 1u);
    links[starts[0]] = 0;
    for (unsigned i = 0; i < n; ++i) {
        Byte s = column[i];
        links[i + (i >= starts[0])] = (offset[s]++ << 8) | s;
    }

    unsigned last = starts.size() - 1;
    unsigned pos = 0;
    for (unsigned i = n; i > last * interval;) {
        auto link = links[pos];
        column[--i] = Byte(link);
        pos = link >> 8;
    }
    require(pos == starts[last]);
    // Walk independent chains together to hide cache misses.
    constexpr unsigned lanes = 16;
    for (unsigned base = 0; base < last; base += lanes) {
        unsigned count = std::min(lanes, last - base);
        unsigned cursor[lanes];
        std::copy_n(starts.data() + base + 1, count, cursor);
        for (unsigned i = interval; i--;) {
#if defined(__clang__)
#pragma clang loop unroll_count(16)
#endif
            for (unsigned j = 0; j < count; ++j) {
                auto link = links[cursor[j]];
                column[(base + j) * interval + i] = Byte(link);
                cursor[j] = link >> 8;
            }
        }
        for (unsigned j = 0; j < count; ++j) require(cursor[j] == starts[base + j]);
    }
    return column;
}

inline Bytes decode(View input, std::size_t size) {
    require(size && size <= block_size);
    ans::Reader in{input};
    std::vector<unsigned> starts((size + interval - 1) / interval);
    for (auto& p : starts) {
        p = in.word();
        p |= unsigned(in.byte()) << 16;
        require(p && p <= size);
    }
    unsigned active = in.byte() + 1;
    Byte queue[256]{};
    bool seen[256]{};
    for (unsigned i = 0; i < active; ++i) {
        Byte s = in.byte();
        require(!seen[s]);
        seen[s] = true;
        queue[i] = s;
    }

    Bytes column(size);
    History history(size);
    ans::Decoder coder(in, history.contexts());
    for (unsigned pos = 0; pos < size;) {
        require(active > 0);
        Byte s = queue[0];
        unsigned q = coder.get(history.for_rank(s));
        require(q < active);
        unsigned r = std::bit_width(q | 1u) - 1;
        auto context = history.for_length(s, r);
        unsigned n = 1, part;
        do {
            part = coder.get(context);
            n += part;
            require(n <= size - pos);
        } while (part == UINT16_MAX);
        if (n == 1) column[pos] = s;
        else std::memset(column.data() + pos, s, n);
        pos += n;
        history.update(s, r, n);
        if (!q) q = --active;
        if (q < 8 && std::endian::native == std::endian::little) {
            auto v = word(queue), mask = ~std::uint64_t{0} << (8 * q);
            v = (v & (mask << 8)) | ((v >> 8) & ~mask) | (std::uint64_t(s) << (8 * q));
            std::memcpy(queue, &v, 8);
        } else {
            std::memmove(queue, queue + 1, q);
            queue[q] = s;
        }
    }
    require(active == 0);
    coder.finish();
    return inverse(std::move(column), starts);
}

} // namespace shove::sorted
