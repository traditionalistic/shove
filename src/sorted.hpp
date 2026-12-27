#pragma once

#include "streams.hpp"

#include <libsais.h>
#include <functional>
#include <numeric>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace shove::sorted {

using ans::require;
constexpr unsigned interval = 65536;
constexpr unsigned block_size = 12u << 20;
static_assert(block_size < (1u << 24));

// Field transforms change the length slightly per block. Reuse large allocations.
inline unsigned workspace_size(unsigned n) {
    constexpr unsigned unit = 1u << 20;
    return n < 4 * unit ? n : (n + unit - 1) & ~(unit - 1);
}

// The queue is ordered by next use. Its front is the current run's symbol.
// On small blocks pool the rare contexts to avoid paying for sparse tables.
struct History {
    unsigned rank = 0, length = 0;
    unsigned ranks[256]{}, lengths[256]{};
    unsigned shift;

    explicit History(unsigned size) : shift(21 - std::clamp<int>(std::bit_width(size), 15, 21)) {}
    unsigned contexts() const { return 128 >> shift; }
    static constexpr unsigned level(unsigned v) { return std::bit_width(v | 1u) - 1; }

    unsigned for_rank(Byte s) const {
        return (8 * std::min(7u, rank >> 2) + std::min(7u, ranks[s] >> 3)) >> shift;
    }
    unsigned for_length(Byte s, unsigned r) const {
        return (64 + 16 * std::min(3u, length >> 2) + 4 * std::min(3u, r)
                + std::min(3u, lengths[s] >> 2)) >> shift;
    }
    void update(Byte s, unsigned r, unsigned l) {
        rank += r - (rank >> 3);
        length += l - (length >> 3);
        ranks[s] += r - (ranks[s] >> 3);
        lengths[s] += l - (lengths[s] >> 3);
    }
};

// Large SHX1 blocks retain the leading fractional bit of both averages.
// The transmitted ranks and lengths themselves are unchanged.
struct FineHistory : History {
    using History::History;
    unsigned contexts() const { return 192; }
    static unsigned level(unsigned v) {
        constexpr auto measure = [](unsigned x) {
            auto r = History::level(x);
            return 2 * r + ((2 * x >> r) & 1);
        };
        static constexpr auto levels = [=] {
            std::array<Byte, 256> table{};
            for (unsigned i = 0; i < table.size(); ++i) table[i] = Byte(measure(i));
            return table;
        }();
        return v < levels.size() ? levels[v] : measure(v);
    }
    unsigned for_rank(Byte s) const {
        return 16 * std::min(7u, rank >> 3) + std::min(15u, ranks[s] >> 3);
    }
    unsigned for_length(Byte s, unsigned r) const {
        return 128 + 16 * std::min(3u, length >> 3) + 4 * std::min(3u, r)
               + std::min(3u, lengths[s] >> 3);
    }
};

struct Striped : FineHistory {
    static constexpr unsigned reversed = 0x80;

    explicit Striped(unsigned size) : FineHistory(size) { shift = 0; }
    ans::Layout layout() const { return {192u >> shift, 128u >> shift}; }
    unsigned for_rank(Byte s) const { return FineHistory::for_rank(s) >> shift; }
    unsigned for_length(Byte s, unsigned r) const { return FineHistory::for_length(s, r) >> shift; }
};

constexpr std::uint64_t ones = 0x0101010101010101ull;
using Queue = std::array<std::uint64_t, 32>;

// Search two words at once. A borrow can mark later bytes in the same
// word, but its first marked byte is always a match.
inline unsigned push_front(Queue& queue, unsigned active, Byte s) {
    auto needle = s * ones;
    auto find = [&](std::uint64_t v) {
        auto x = v ^ needle;
        return (x - ones) & ~x & (ones << 7);
    };
    Byte carry = s;
    unsigned base = 0;
    for (; base + 16 <= active; base += 16) {
        auto& a = queue[base / 8];
        auto& b = queue[base / 8 + 1];
        auto m = find(a), n = find(b);
        auto x = (a << 8) | carry;
        auto y = (b << 8) | (a >> 56);
        if (m | n) {
            // Shift through the matching byte, or the whole word if mask is zero.
            auto prefix = [](std::uint64_t mask) { return ((mask & -mask) << 1) - 1; };
            auto u = prefix(m), v = m ? 0 : prefix(n);
            a = (a & ~u) | (x & u);
            b = (b & ~v) | (y & v);
            return base + (m ? std::countr_zero(m) / 8 : 8 + std::countr_zero(n) / 8);
        }
        carry = Byte(b >> 56);
        a = x;
        b = y;
    }
    // The last partial group may introduce a new symbol.
    for (; base < 256; base += 8) {
        auto& v = queue[base / 8];
        auto matches = find(v);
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

// Report run starts in descending order, including the first run at zero.
template<class Visit>
inline void backwards(View column, Visit visit) {
    if (column.empty()) return;
    unsigned i = column.size() - 1;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if constexpr (std::endian::native == std::endian::little) {
        while (i >= 16) {
            i -= 16;
            auto equal = vceqq_u8(vld1q_u8(&column[i]), vld1q_u8(&column[i + 1]));
            // Narrow pairs of bytes to two nibbles, keeping one bit per change.
            auto changes = vshrn_n_u16(vreinterpretq_u16_u8(vmvnq_u8(equal)), 4);
            auto mask = vget_lane_u64(vreinterpret_u64_u8(changes), 0) & 0x8888888888888888ull;
            while (mask) {
                unsigned k = std::countl_zero(mask);
                mask ^= 0x8000000000000000ull >> k;
                visit(i + 16 - k / 4);
            }
        }
    }
#elif defined(__SSE2__)
    while (i >= 16) {
        i -= 16;
        auto p = column.data() + i;
        auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
        unsigned mask = _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) ^ 0xffff;
        while (mask) {
            unsigned k = std::bit_width(mask);
            mask ^= 1u << (k - 1);
            visit(i + k);
        }
    }
#endif
    for (; i; --i) if (column[i] != column[i - 1]) visit(i);
    visit(0);
}

template<class Model>
inline void tokenize(View column, Model history, ans::Encoder& coder, Bytes& out) {
    auto size = unsigned(column.size());
    // A backwards pass gives the exact future rank. Zero means the last use.
    Queue queue{};
    unsigned active = 0;
    // Write runs backwards, then expand them forwards into at most two
    // tokens per word. Each zero word extends a long run by 65535.
    auto workspace = coder.workspace();
    auto limit = workspace.data() + workspace.size();
    auto runs = limit;
    unsigned end = size;
    backwards(column, [&](unsigned start) {
        Byte s = column[end - 1];
        unsigned q = push_front(queue, active, s);
        if (q == active) {
            ++active;
            q = 0;
        }
        unsigned n = end - start;
        end = start;
        while (n > UINT16_MAX) {
            *--runs = 0;
            n -= UINT16_MAX;
        }
        *--runs = std::int32_t((n << 16) | (q << 8) | s);
    });

    require(runs >= workspace.data() + workspace.size() / 2);
    out.push_back(Byte(active - 1));
    for (unsigned i = 0; i < active; ++i) out.push_back(Byte(queue[i / 8] >> (8 * (i % 8))));
    while (runs != limit) {
        auto run = unsigned(*runs++);
        Byte s = Byte(run), q = Byte(run >> 8);
        unsigned r = Model::level(q);
        coder.put(history.for_rank(s), q);
        auto context = history.for_length(s, History::level(q));
        constexpr bool compact = std::is_same_v<Model, Striped>;
        unsigned n = run >> 16;
        while (runs != limit && !*runs) {
            ++runs;
            n += UINT16_MAX;
            coder.put<compact>(context, UINT16_MAX);
        }
        coder.put<compact>(context, std::uint16_t((run >> 16) - 1));
        history.update(s, r, Model::level(n));
    }
}

// Most entropy work is per run. Sample changes across the sorted column
// so a long constant prefix doesn't leave one worker with all the ranks.
inline ans::Streams partition(View column, Striped& history, Bytes& out, bool reverse) {
    constexpr unsigned step = 32, tile = 1024;
    unsigned size = column.size(), changes = 0;
    std::vector<unsigned> cost;
    cost.reserve((size + tile - 1) / tile);
    for (unsigned start = 0; start < size; start += tile) {
        auto end = std::min(size, start + tile);
        for (unsigned i = start + 1; i < end; i += step) changes += column[i] != column[i - 1];
        cost.push_back(end + changes * step * 16);
    }
    unsigned runs = changes * step;
    history.shift = runs < 40000 ? 2 : runs < 250000 ? 1 : 0;
    ans::Streams parts{size, std::min(6u, 1 + runs / 85000)};
    out.push_back(Byte(parts.count | (history.shift << 4) | (reverse ? Striped::reversed : 0)));
    for (unsigned i = 1; i < parts.count; ++i) {
        auto cut = std::lower_bound(cost.begin(), cost.end(), cost.back() * i / parts.count);
        unsigned pos = (cut - cost.begin() + 1) * tile;
        parts.offsets[i] = std::clamp(pos, parts.begin(i - 1) + 1, size - (parts.count - i));
        write_int(out, parts.length(i - 1));
    }
    return parts;
}

// Each change needs two tokens. Add a bound for length extensions and
// use only these slots of the sort workspace, even for widely spaced cuts.
inline unsigned slots(View column) {
    unsigned runs = 1;
    for (unsigned i = 1; i < column.size(); ++i) runs += column[i] != column[i - 1];
    return 2 * std::min<unsigned>(column.size(), runs + column.size() / UINT16_MAX);
}

template<class Model = History>
inline Bytes encode(View input, unsigned budget = 1, bool reverse = false) {
    auto size = unsigned(input.size());
    require(size && size <= block_size);
    Bytes column(size);
    if (reverse) {
        require(std::is_same_v<Model, Striped>);
        // libsais supports in-place BWT. Leave the source intact for raw fallback.
        std::reverse_copy(input.begin(), input.end(), column.begin());
        input = column;
    }
    std::vector<std::int32_t> starts((size + interval - 1) / interval);
    Model history(size);
    // A run consumes at most two tokens per input byte, including length extensions.
    auto storage = std::make_unique_for_overwrite<std::int32_t[]>(2 * workspace_size(size));
    int status;
#ifdef LIBSAIS_OPENMP
    // With several blocks already sorting at once, small teams mainly
    // add synchronization and compete for memory bandwidth.
    if (budget >= 4 && size >= (512u << 10))
        status = libsais_bwt_aux_omp(input.data(), column.data(), storage.get(), size, 0, nullptr,
                                     interval, starts.data(), std::min(budget, parallel::limit));
    else
#endif
        status = libsais_bwt_aux(input.data(), column.data(), storage.get(), size, 0, nullptr,
                                 interval, starts.data());
    if (status != 0) throw std::runtime_error("block sorting failed");

    Bytes out;
    out.reserve(size / 2);
    for (auto p : starts) {
        ans::put16(out, p);
        out.push_back(Byte(p >> 16));
    }
    if constexpr (std::is_same_v<Model, Striped>) {
        auto parts = partition(column, history, out, reverse);
        auto slice = [&](unsigned i) { return View(column).subspan(parts.begin(i), parts.length(i)); };
        auto space = std::span(storage.get(), 2 * size);
        auto allocate = [&](unsigned i) {
            auto work = space.first(slots(slice(i)));
            space = space.subspan(work.size());
            return work;
        };
        parts.encode(out, history.layout(), budget, allocate,
            [&](unsigned i, ans::Encoder& coder, Bytes& stream) { tokenize(slice(i), history, coder, stream); });
    } else {
        ans::Encoder coder(history.contexts(), std::span(storage.get(), slots(column)));
        tokenize(column, history, coder, out);
        coder.finish(out);
    }
    return out;
}

// A run must end inside its own slice, so its symbol counts double as
// local offsets when the inverse transform builds the links in parallel.
using Counts = std::array<unsigned, 256>;
constexpr unsigned padding = 128;

inline Bytes inverse(Bytes column, const std::vector<unsigned>& starts,
                     std::span<Counts> counts, const ans::Streams& parts, unsigned budget) {
    unsigned n = column.size(), hole = starts.front();
    // All rows of a symbol are consecutive, in column order. Convert each
    // slice's counts into the starting row for each symbol in that slice.
    unsigned next = 1;
    for (unsigned s = 0; s < 256; ++s) {
        for (auto& part : counts) {
            auto count = part[s];
            part[s] = next;
            next += count;
        }
    }
    require(next == n + 1);
    auto links = std::make_unique_for_overwrite<std::uint32_t[]>(workspace_size(n) + 2);
    // An early visit to the sentinel must fail the end-row check. Every
    // index, including the trap, is built locally and stays in bounds.
    links[hole] = links[n + 1] = (n + 1) << 8;
    parallel::for_each(parts.count, budget, [&](unsigned part) {
        auto& offset = counts[part];
        unsigned i = parts.begin(part), end = parts.begin(part + 1);
        auto span = [&](unsigned limit, unsigned skip) {
            for (; i + 8 <= limit; i += 8) {
                auto w = word(column.data() + i);
                if (w == Byte(w) * ones) {
                    auto s = Byte(w);
                    auto row = offset[s];
                    offset[s] += 8;
                    for (unsigned j = 0; j < 8; ++j)
                        links[i + skip + j] = ((row + j) << 8) | s;
                } else {
                    for (unsigned j = 0; j < 8; ++j) {
                        auto s = column[i + j];
                        links[i + skip + j] = (offset[s]++ << 8) | s;
                    }
                }
            }
            for (; i < limit; ++i) {
                auto s = column[i];
                links[i + skip] = (offset[s]++ << 8) | s;
            }
        };
        span(std::min(end, hole), 0);
        span(end, 1);
    });

    // A 64 KiB stride would send every store to the same cache set.
    // Stagger destinations by one cache line, then close the gaps in order.
    unsigned chains = starts.size();
    constexpr unsigned stride = interval + padding;
    column.resize(n + padding * (chains - 1));
    unsigned workers = std::clamp(budget, 1u, std::min(parallel::limit, std::max(1u, chains / 6)));
    parallel::run(workers, [&](unsigned id) {
        unsigned first = chains * id / workers, last = chains * (id + 1) / workers;
        unsigned cursor[block_size / interval];
        for (unsigned j = first; j < last; ++j)
            cursor[j] = j + 1 == chains ? 0 : starts[j + 1];
        // Only the last chain can be shorter than an interval.
        auto walk = [&](unsigned high, unsigned low, unsigned stop) {
            while (high > low) {
                --high;
                for (unsigned j = first; j < stop; ++j) {
                    auto link = links[cursor[j]];
                    column[j * stride + high] = Byte(link);
                    cursor[j] = link >> 8;
#if defined(__GNUC__) || defined(__clang__)
                    __builtin_prefetch(links.get() + cursor[j]);
#endif
                }
            }
        };
        unsigned tail = last == chains ? n - (chains - 1) * interval : interval;
        if (last - first > 1) walk(interval, tail, last - 1);
        walk(tail, 0, last);
        for (unsigned j = first; j < last; ++j) require(cursor[j] == starts[j]);
    });
    for (unsigned j = 1; j < chains; ++j)
        std::memmove(column.data() + j * interval, column.data() + j * stride,
                     std::min(interval, n - j * interval));
    column.resize(n);
    return column;
}

template<class Model>
inline void expand(ans::Reader in, std::span<Byte> column, Counts& offset, Model history,
                   const ans::DecodeTable* tables = nullptr) {
    auto size = unsigned(column.size());
    unsigned active = in.byte() + 1;
    Queue queue{};
    bool seen[256]{};
    for (unsigned i = 0; i < active; ++i) {
        Byte s = in.byte();
        require(!seen[s]);
        seen[s] = true;
        queue[i / 8] |= std::uint64_t(s) << (8 * (i % 8));
    }

    auto front = queue[0], second = queue[1];
    Byte next = Byte(front);
    auto coder = tables ? ans::Decoder(in, *tables) : ans::Decoder(in, history.contexts());
    for (unsigned pos = 0; pos < size;) {
        require(active > 0);
        // A surviving symbol moves behind the next one. Its new
        // position cannot affect which byte starts the following run.
        Byte s = next;
        next = Byte(front >> 8);
        // Length contexts only need the integer part of log2(rank).
        auto length_context = [&](unsigned q) { return history.for_length(s, History::level(q)); };
        auto [q, part] = coder.pair(history.for_rank(s), length_context);
        require(q < active);
        unsigned r = Model::level(q);
        unsigned n = 1 + part;
        require(n <= size - pos);
        while (part == UINT16_MAX) {
            part = coder.get(length_context(q));
            n += part;
            require(n <= size - pos);
        }
        // Any extra bytes belong to later runs and will be overwritten.
        if (n <= 8 && pos + 8 <= size) {
            auto fill = s * ones;
            std::memcpy(column.data() + pos, &fill, 8);
        } else {
            std::memset(column.data() + pos, s, n);
        }
        offset[s] += n;
        pos += n;
        history.update(s, r, Model::level(n));
        if (!q) q = --active;
        unsigned shift = 8 * (q % 8);
        auto insert = [&](std::uint64_t v) {
            auto mask = ~std::uint64_t{0} << shift;
            return (v & (mask << 8)) | ((v >> 8) & ~mask) | (std::uint64_t(s) << shift);
        };
        // Keep the first 16 entries in registers. For a longer shift, save
        // the final partial word before moving pairs of words over it.
        front = q < 8 ? insert(front) : (front >> 8) | (second << 56);
        if (q < 16) {
            second = q < 8 ? second : insert(second);
        } else {
            second = (second >> 8) | (queue[2] << 56);
            auto last = insert(queue[q / 8]);
            unsigned j = 2;
            if constexpr (std::endian::native == std::endian::little) {
                auto bytes = std::as_writable_bytes(std::span(queue));
                for (; j + 2 < queue.size() && j < q / 8; j += 2) {
                    auto p = bytes.data() + 8 * j;
                    std::memmove(p, p + 1, 16);
                }
            }
            for (; j < q / 8; ++j)
                queue[j] = (queue[j] >> 8) | (queue[j + 1] << 56);
            queue[q / 8] = last;
        }
    }
    require(active == 0);
    coder.finish();
}

template<class Model = History>
inline Bytes decode(View input, std::size_t size, unsigned budget = 1) {
    require(size && size <= block_size);
    ans::Reader in{input};
    std::vector<unsigned> starts((size + interval - 1) / interval);
    for (auto& p : starts) {
        p = in.word();
        p |= unsigned(in.byte()) << 16;
        require(p && p <= size);
    }
    Bytes column;
    column.reserve(size + padding * (starts.size() - 1));
    column.resize(size);
    Counts offset{};
    Model history(size);
    if constexpr (std::is_same_v<Model, Striped>) {
        unsigned info = in.byte();
        history.shift = (info & ~Striped::reversed) >> 4;
        require(history.shift <= 2);
        ans::Streams parts{unsigned(size), info & 15};
        for (unsigned i = 1; i < parts.count; ++i) {
            auto length = read_int(in.data);
            auto pos = parts.begin(i - 1);
            require(length && length < size - pos);
            parts.offsets[i] = pos + unsigned(length);
        }
        std::vector<Counts> counts(parts.count);
        parts.decode(in, history.layout(), budget,
            [&](unsigned i, ans::Reader stream, const ans::DecodeTable& tables) {
                auto dst = std::span(column).subspan(parts.begin(i), parts.length(i));
                expand(stream, dst, counts[i], history, &tables);
            });
        auto out = inverse(std::move(column), starts, counts, parts, budget);
        if (info & Striped::reversed) std::reverse(out.begin(), out.end());
        return out;
    } else {
        expand(in, column, offset, history);
    }
    return inverse(std::move(column), starts, std::span(&offset, 1), {unsigned(size), 1}, budget);
}

} // namespace shove::sorted
