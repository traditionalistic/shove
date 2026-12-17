#pragma once

#include "bit_copy.hpp"

namespace shove::ans {

inline void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid fast stream");
}

inline void put16(Bytes& out, unsigned x) {
    out.push_back(Byte(x));
    out.push_back(Byte(x >> 8));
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
};

// Four interleaved rANS states. A symbol codes the width and up to four leading
// bits of a 16-bit integer. Its remaining bits bypass the frequency model.
constexpr unsigned precision = 11, scale = 1 << precision;
constexpr unsigned lower = 1 << 16, lanes = 4, alphabet = 112;

class Encoder {
    struct Symbol {
        unsigned count = 0, start = 0;
    };
    struct Token {
        std::uint16_t value;
        Byte context, symbol;
    };
    std::vector<std::array<Symbol, alphabet>> hist;
    std::unique_ptr<std::int32_t[]> tokens;
    std::size_t count = 0, capacity;

    void tables(Bytes& out) {
        for (auto& row : hist) {
            unsigned n = 0, length = 0;
            for (unsigned s = 0; s < alphabet; ++s) {
                n += row[s].count;
                if (row[s].count) length = s + 1;
            }
            out.push_back(Byte(length));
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
                row[s].start = start;
                start += row[s].count;
                if (s + 1 != length) write_int(out, row[s].count);
            }
        }
    }

public:
    Encoder(unsigned contexts, std::size_t n)
        : hist(contexts), tokens(std::make_unique_for_overwrite<std::int32_t[]>(n)), capacity(n) {}

    // Sorting finishes before the first token is emitted.
    std::int32_t* workspace() { return tokens.get(); }

    void put(unsigned context, std::uint16_t value) {
        unsigned bits = std::bit_width(value | 8u) - 4;
        unsigned symbol = (value >> bits) + bits * 8;
        ++hist[context][symbol].count;
        require(count < capacity);
        tokens[count++] = std::bit_cast<std::int32_t>(Token{value, Byte(context), Byte(symbol)});
    }

    void finish(Bytes& out) {
        tables(out);
        // Consume a four-byte token before writing at most two 16-bit words
        // into its space. A speculative store only counts when we advance p.
        auto buffer = std::as_writable_bytes(std::span(tokens.get(), count));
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
            unsigned bits = std::bit_width(t.value | 8u) - 4;
            emit(x, x > (UINT32_MAX >> bits));
            x = (x << bits) | (t.value & ((1u << bits) - 1));
            auto [freq, start] = hist[t.context][t.symbol];
            emit(x, (x >> (32 - precision)) >= freq);
            x = ((x / freq) << precision) + (x % freq) + start;
        }
        for (auto x : states) {
            put16(out, x >> 16);
            put16(out, x);
        }
        auto begin = out.size();
        out.resize(begin + buffer.size() - p);
        std::memcpy(out.data() + begin, buffer.data() + p, buffer.size() - p);
    }
};

class Decoder {
    struct Entry {
        unsigned freq : 12, offset : 11, prefix : 4, bits : 5;
    };
    Reader& in;
    std::vector<Entry> table;
    std::array<std::uint32_t, lanes> states;
    unsigned lane = 0;

    void refill(std::uint32_t& x) {
        if (x < lower) x = (x << 16) | in.word();
    }

public:
    Decoder(Reader& input, unsigned contexts) : in(input), table(contexts * scale) {
        for (unsigned c = 0; c < contexts; ++c) {
            unsigned length = in.byte(), pos = 0;
            require(length <= alphabet);
            for (unsigned s = 0; s < length; ++s) {
                unsigned freq = scale - pos;
                if (s + 1 < length) {
                    auto f = read_int(in.data);
                    require(f < freq);
                    freq = unsigned(f);
                }
                unsigned bits = std::max(1u, s >> 3) - 1;
                for (unsigned j = 0; j < freq; ++j)
                    table[c * scale + pos++] = {freq, j, s - bits * 8, bits};
            }
        }
        for (auto& x : states) {
            x = in.word() << 16;
            x |= in.word();
            require(x >= lower);
        }
    }

    unsigned get(unsigned context) {
        auto& x = states[lane++ % lanes];
        auto a = table[context * scale + (x & (scale - 1))];
        require(a.freq != 0);
        x = (x >> precision) * a.freq + a.offset;
        refill(x);
        auto v = (unsigned(a.prefix) << a.bits) | (x & ((1u << a.bits) - 1));
        x >>= a.bits;
        refill(x);
        return v;
    }

    void finish() const {
        for (auto x : states) require(x == lower);
        require(in.data.empty());
    }
};

} // namespace shove::ans
