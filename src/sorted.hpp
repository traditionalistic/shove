#pragma once

#include "ans.hpp"

#include <libsais.h>
#include <functional>
#include <future>
#include <numeric>

namespace shove::sorted {

using ans::require;
constexpr unsigned max_workers = 4;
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

constexpr std::uint64_t ones = 0x0101010101010101ull;
using Queue = std::array<std::uint64_t, 32>;

// Search eight bytes at a time, shifting the prefix as we go. Borrow can
// mark later bytes in a word, but the first marked byte is always a match.
inline unsigned push_front(Queue& queue, unsigned active, Byte s) {
    auto needle = s * ones;
    Byte carry = s;
    for (unsigned base = 0; base < 256; base += 8) {
        auto& v = queue[base / 8];
        auto x = v ^ needle;
        auto matches = (x - ones) & ~x & (ones << 7);
        auto shifted = (v << 8) | carry;
        if (matches || base + 8 > active) {
            unsigned k = std::min(unsigned(std::countr_zero(matches)) / 8, active - base);
            auto mask = ~std::uint64_t{255} << (8 * k);
            v = (v & mask) | (shifted & ~mask);
            return base + k;
        }
        carry = Byte(v >> 56);
        v = shifted;
    }
    throw std::logic_error("missing symbol in full queue");
}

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
    Queue queue{};
    unsigned active = 0;
    // Store runs backwards in the used half of the sort workspace. A zero
    // word extends the preceding run by 65535, so even long runs fit.
    auto limit = coder.workspace() + size;
    auto runs = limit;
    for (unsigned end = size; end;) {
        Byte s = column[end - 1];
        unsigned q = push_front(queue, active, s);
        if (q == active) {
            ++active;
            q = 0;
        }
        unsigned start = end;
        do { --end; } while (end && column[end - 1] == s);
        unsigned n = start - end;
        while (n > UINT16_MAX) {
            *--runs = 0;
            n -= UINT16_MAX;
        }
        *--runs = std::int32_t((n << 16) | (q << 8) | s);
    }

    // Each run word becomes at most two tokens written from the other end.
    auto words = limit - runs;
    if (words * 2 > size) {
        auto shifted = coder.workspace() + words;
        std::memmove(shifted, runs, words * sizeof(*runs));
        runs = shifted;
        limit = runs + words;
    }

    Bytes out;
    out.reserve(size / 2);
    for (auto p : starts) {
        ans::put16(out, p);
        out.push_back(Byte(p >> 16));
    }
    out.push_back(Byte(active - 1));
    for (unsigned i = 0; i < active; ++i) out.push_back(Byte(queue[i / 8] >> (8 * (i % 8))));
    while (runs != limit) {
        auto run = unsigned(*runs++);
        Byte s = Byte(run), q = Byte(run >> 8);
        unsigned r = std::bit_width(q | 1u) - 1;
        coder.put(history.for_rank(s), q);
        auto context = history.for_length(s, r);
        unsigned n = run >> 16;
        while (runs != limit && !*runs) {
            ++runs;
            n += UINT16_MAX;
            coder.put(context, UINT16_MAX);
        }
        coder.put(context, std::uint16_t((run >> 16) - 1));
        history.update(s, r, n);
    }
    coder.finish(out);
    return out;
}

// Each entry packs the previous row index and its byte. All links are built
// locally, so even a damaged column can only point inside this table.
inline Bytes inverse(Bytes column, const std::vector<unsigned>& starts,
                     std::array<unsigned, 256> offset, unsigned budget) {
    unsigned n = column.size(), hole = starts.front();
    auto links = std::make_unique_for_overwrite<std::uint32_t[]>(n + 1);
    // Two independent sets of counters avoid serial increments on long runs.
    std::array<unsigned, 256> back;
    std::inclusive_scan(offset.begin(), offset.end(), back.begin(), std::plus{}, 1u);
    std::exclusive_scan(offset.begin(), offset.end(), offset.begin(), 1u);
    links[hole] = 0;
    for (unsigned i = 0; i < n / 2; ++i) {
        auto j = n - 1 - i;
        Byte s = column[i], t = column[j];
        links[i + (i >= hole)] = (offset[s]++ << 8) | s;
        links[j + (j >= hole)] = (--back[t] << 8) | t;
    }
    if (n & 1) {
        Byte s = column[n / 2];
        links[n / 2 + (n / 2 >= hole)] = (offset[s] << 8) | s;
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
    constexpr unsigned lanes = 20;
    auto walk = [&](unsigned base, unsigned count) {
        unsigned cursor[lanes];
        std::copy_n(starts.data() + base + 1, count, cursor);
        for (unsigned i = interval; i--;) {
            for (unsigned j = 0; j < count; ++j) {
                auto link = links[cursor[j]];
                column[(base + j) * interval + i] = Byte(link);
                cursor[j] = link >> 8;
            }
        }
        for (unsigned j = 0; j < count; ++j) require(cursor[j] == starts[base + j]);
    };
    unsigned workers = std::max(1u, std::min({budget, last / lanes, max_workers}));
    auto group = [&](unsigned id) {
        unsigned base = id * lanes;
        for (; base + lanes <= last; base += workers * lanes) walk(base, lanes);
        if (base < last) walk(base, last - base);
    };
    std::future<void> jobs[max_workers - 1];
    for (unsigned j = 1; j < workers; ++j) jobs[j - 1] = std::async(std::launch::async, group, j);
    group(0);
    for (unsigned j = 1; j < workers; ++j) jobs[j - 1].get();
    return column;
}

inline Bytes decode(View input, std::size_t size, unsigned budget = 1) {
    require(size && size <= block_size);
    ans::Reader in{input};
    std::vector<unsigned> starts((size + interval - 1) / interval);
    for (auto& p : starts) {
        p = in.word();
        p |= unsigned(in.byte()) << 16;
        require(p && p <= size);
    }
    unsigned active = in.byte() + 1;
    Queue queue{};
    bool seen[256]{};
    for (unsigned i = 0; i < active; ++i) {
        Byte s = in.byte();
        require(!seen[s]);
        seen[s] = true;
        queue[i / 8] |= std::uint64_t(s) << (8 * (i % 8));
    }

    auto front = queue[0];
    Bytes column(size);
    std::array<unsigned, 256> offset{};
    History history(size);
    ans::Decoder coder(in, history.contexts());
    for (unsigned pos = 0; pos < size;) {
        require(active > 0);
        Byte s = Byte(front);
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
        // Any extra bytes belong to later runs and will be overwritten.
        if (n <= 8 && pos + 8 <= size) {
            auto fill = s * ones;
            std::memcpy(column.data() + pos, &fill, 8);
        } else {
            std::memset(column.data() + pos, s, n);
        }
        offset[s] += n;
        pos += n;
        history.update(s, r, n);
        if (!q) q = --active;
        unsigned shift = 8 * (q % 8);
        auto insert = [&](std::uint64_t v) {
            auto mask = ~std::uint64_t{0} << shift;
            return (v & (mask << 8)) | ((v >> 8) & ~mask) | (std::uint64_t(s) << shift);
        };
        if (q < 8) {
            front = insert(front);
        } else {
            front = (front >> 8) | (queue[1] << 56);
            for (unsigned j = 1; j < q / 8; ++j)
                queue[j] = (queue[j] >> 8) | (queue[j + 1] << 56);
            queue[q / 8] = insert(queue[q / 8]);
        }
    }
    require(active == 0);
    coder.finish();
    return inverse(std::move(column), starts, offset, budget);
}

} // namespace shove::sorted
