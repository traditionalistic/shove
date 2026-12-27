#pragma once

#include "bit_copy.hpp"

namespace shove::ans {

inline void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid fast stream");
}

inline View chunk(View& in) {
    auto n = read_int(in);
    require(n && n <= in.size());
    auto bytes = in.first(n);
    in = in.subspan(n);
    return bytes;
}

inline void put16(Bytes& out, unsigned x) {
    out.push_back(Byte(x));
    out.push_back(Byte(x >> 8));
}

inline void put24(Bytes& out, unsigned value) {
    put16(out, value);
    out.push_back(Byte(value >> 16));
}

struct Reader {
    View data;

    Byte byte() {
        require(!data.empty());
        auto x = data.front();
        data = data.subspan(1);
        return x;
    }

    unsigned word() {
        require(data.size() >= 2);
        unsigned x = data[0] | (data[1] << 8);
        data = data.subspan(2);
        return x;
    }

    unsigned read24() {
        auto low = word();
        return low | (unsigned(byte()) << 16);
    }
};

// Four interleaved rANS states. A symbol codes the width and up to four leading
// bits of a 16-bit integer. Its remaining bits bypass the frequency model.
constexpr unsigned precision = 11, scale = 1 << precision;
constexpr unsigned lower = 1 << 16, lanes = 4, alphabet = 112;

// For striped BWT lengths minus one, keep 0..7 exact and use two bins
// per power of two after that. This reserves more slots for short runs.
struct Layout {
    unsigned contexts;
    unsigned first_length = UINT32_MAX;

    unsigned bins(unsigned c) const { return c < first_length ? alphabet : 34; }
    std::pair<unsigned, unsigned> split(unsigned c, unsigned s) const {
        if (c >= first_length && s >= 8) return {2 + (s & 1), (s >> 1) - 2};
        auto bits = std::max(1u, s >> 3) - 1;
        return {s - bits * 8, bits};
    }
};

class Encoder {
    struct Symbol {
        unsigned count = 0;
        std::uint16_t start = 0, bits = 0;
    };
    struct Token {
        std::uint16_t value;
        Byte context, symbol;
    };
    std::vector<std::array<Symbol, alphabet>> hist;
    std::unique_ptr<std::int32_t[]> owned;
    std::span<std::int32_t> tokens;
    std::size_t count = 0;

public:
    Encoder(unsigned contexts, std::span<std::int32_t> storage) : hist(contexts), tokens(storage) {}

    Encoder(unsigned contexts, std::size_t n)
        : hist(contexts), owned(std::make_unique_for_overwrite<std::int32_t[]>(n)),
          tokens(owned.get(), n) {}

    void merge(const Encoder& other) {
        for (unsigned c = 0; c < hist.size(); ++c) {
            for (unsigned s = 0; s < alphabet; ++s) hist[c][s].count += other.hist[c][s].count;
        }
    }

    template<class Put>
    void normalize(Layout layout, Put&& put) {
        for (unsigned c = 0; c < layout.contexts; ++c) {
            auto& row = hist[c];
            unsigned n = 0, length = 0;
            for (unsigned s = 0; s < alphabet; ++s) {
                n += row[s].count;
                if (row[s].count) length = s + 1;
            }
            put(0, length);
            if (!n) continue;
            unsigned sum = 0;
            for (auto& a : row) {
                if (!a.count) continue;
                a.count = std::max(1u, unsigned((std::uint64_t(a.count) * scale + n / 2) / n));
                sum += a.count;
            }
            // Pay for rounding from the largest bins, keeping every used symbol.
            while (sum != scale) {
                auto peak = std::max_element(row.begin(), row.end(),
                                             [](auto a, auto b) { return a.count < b.count; });
                auto rest = sum - peak->count;
                peak->count = rest < scale ? scale - rest : 1;
                sum = rest + peak->count;
            }
            unsigned start = 0;
            for (unsigned s = 0; s < length; ++s) {
                row[s].bits = layout.split(c, s).second;
                row[s].start = start;
                start += row[s].count;
                if (s + 1 != length) put(s + 1, row[s].count);
            }
        }
    }

    auto workspace() { return tokens; }

    template<bool length = false>
    void put(unsigned context, std::uint16_t value) {
        unsigned symbol;
        if constexpr (length) {
            unsigned bits = std::bit_width(value | 2u) - 2;
            symbol = value < 8 ? value : (value >> bits) + 2 * bits + 2;
        } else {
            unsigned bits = std::bit_width(value | 8u) - 4;
            symbol = (value >> bits) + bits * 8;
        }
        ++hist[context][symbol].count;
        require(count < tokens.size());
        tokens[count++] = std::bit_cast<std::int32_t>(Token{value, Byte(context), Byte(symbol)});
    }

    void finish(Bytes& out) {
        normalize({unsigned(hist.size())}, [&](unsigned, unsigned value) { write_int(out, value); });
        flush(out, *this);
    }

    void flush(Bytes& out, const Encoder& model) {
        // Consume a four-byte token before writing at most two 16-bit words
        // into its space. A speculative store only counts when we advance p.
        auto buffer = std::as_writable_bytes(tokens.first(count));
        auto p = buffer.size();
        std::array<std::uint32_t, lanes> states;
        states.fill(lower);
        auto emit = [&](std::uint32_t& x, bool needed) {
            buffer[p - 1] = std::byte(x >> 8);
            buffer[p - 2] = std::byte(x);
            p -= needed * 2;
            if (needed) x >>= 16;
        };
        for (auto i = count; i--;) {
            auto& x = states[i % lanes];
            auto t = std::bit_cast<Token>(tokens[i]);
            auto [freq, start, bits] = model.hist[t.context][t.symbol];
            emit(x, x > (UINT32_MAX >> bits));
            x = (x << bits) | (t.value & ((1u << bits) - 1));
            emit(x, (x >> (32 - precision)) >= freq);
            x = ((x / freq) << precision) + (x % freq) + start;
        }
        for (auto x : states) {
            put16(out, x >> 16);
            put16(out, x);
        }
        if (p == buffer.size()) return;
        auto begin = out.size();
        out.resize(begin + buffer.size() - p);
        std::memcpy(out.data() + begin, buffer.data() + p, buffer.size() - p);
    }
};

// Table entries are small after the leading bins. Predict the bit width
// from the previous frequency, using a separate history for row lengths.
template<bool reading>
struct Frequencies {
    RangeCoder<reading> coder;
    int p[precision + 3][2 * precision + 1];
    unsigned previous = 0;

    explicit Frequencies(View data = {}) : coder(data) {
        for (auto& row : p) std::fill_n(row, std::size(row), 32768);
    }

    unsigned operator()(unsigned k, unsigned value = 0) {
        auto row = p[k < 2 ? k : 2 + std::bit_width(previous)];
        auto bit = [&](unsigned i, int b) {
            int result = coder.bit(row[i], b);
            row[i] += ((result << 16) - row[i]) >> 3;
            row[i] = std::max(row[i], 1);
            return unsigned(result);
        };
        unsigned n = 0;
        while (bit(n, n < unsigned(std::bit_width(value)))) {
            require(n < precision);
            ++n;
        }
        unsigned v = n != 0;
        while (n > 1) {
            v = 2 * v + bit(precision + n, (value >> (n - 2)) & 1);
            --n;
        }
        return previous = v;
    }
};

struct Entry {
    unsigned freq : 12, offset : 11, prefix : 4, bits : 5;
};

struct DecodeTable {
    std::vector<Entry> table;

    DecodeTable() = default;
    DecodeTable(Reader& in, unsigned contexts)
        : DecodeTable({contexts}, [&](unsigned k) { return k ? read_int(in.data) : in.byte(); }) {}

    template<class Get>
    DecodeTable(Layout layout, Get&& get) : table(layout.contexts * scale) {
        for (unsigned c = 0; c < layout.contexts; ++c) {
            unsigned length = get(0), pos = 0;
            require(length <= layout.bins(c));
            for (unsigned s = 0; s < length; ++s) {
                unsigned freq = scale - pos;
                if (s + 1 < length) {
                    auto f = get(s + 1);
                    require(f < freq);
                    freq = unsigned(f);
                }
                auto [prefix, bits] = layout.split(c, s);
                for (unsigned j = 0; j < freq; ++j) table[c * scale + pos++] = {freq, j, prefix, bits};
            }
        }
    }
};

class Decoder {
    Reader& in;
    DecodeTable owned;
    std::span<const Entry> table;
    std::array<std::uint32_t, lanes> states;
    unsigned lane = 0;

    void refill(std::uint32_t& x) {
        if (x < lower) x = (x << 16) | in.word();
    }

    Entry lookup(unsigned context, unsigned x) const {
        return table[context * scale + (x & (scale - 1))];
    }

    template<bool small>
    unsigned consume(std::uint32_t& x, Entry a) {
        require(a.freq != 0);
        x = (x >> precision) * a.freq + a.offset;
        refill(x);
        if (small && !a.bits) return a.prefix;
        auto v = (unsigned(a.prefix) << a.bits) | (x & ((1u << a.bits) - 1));
        x >>= a.bits;
        refill(x);
        return v;
    }

    void init() {
        for (auto& x : states) {
            x = in.word() << 16;
            x |= in.word();
            require(x >= lower);
        }
    }

public:
    Decoder(Reader& input, unsigned contexts) : in(input), owned(in, contexts), table(owned.table) {
        init();
    }
    Decoder(Reader& input, const DecodeTable& shared) : in(input), table(shared.table) { init(); }

    unsigned get(unsigned context) {
        auto& x = states[lane++ % lanes];
        return consume<false>(x, lookup(context, x));
    }

    // The rank prefix already distinguishes 0..7 from all larger ranks.
    // Fetch both entries before advancing either interleaved state.
    template<class Next>
    std::pair<unsigned, unsigned> pair(unsigned context, Next next) {
        auto& x = states[lane++ % lanes];
        auto& y = states[lane++ % lanes];
        auto a = lookup(context, x);
        auto b = lookup(next(a.prefix), y);
        return {consume<true>(x, a), consume<true>(y, b)};
    }

    void finish() const {
        for (auto x : states) require(x == lower);
        require(in.data.empty());
    }
};

} // namespace shove::ans
