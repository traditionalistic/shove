#pragma once

#include "fast.hpp"

namespace shove::records {

using ans::require;
constexpr unsigned slots = 32;
constexpr unsigned recent = 16;
constexpr Byte separators[]{' ', '\t', ',', ';', '|'};

inline Byte separator(View data) {
    std::array<unsigned, 256> freq{};
    for (auto c : data) ++freq[c];
    unsigned lines = freq['\n'];
    if (lines < 8) return 0;
    Byte best = 0;
    for (Byte c : separators)
        if (freq[c] >= 2 * lines && freq[c] <= slots * lines && freq[c] > freq[best]) best = c;
    return best;
}

// Include the delimiter in the value. This also preserves blank fields,
// embedded punctuation, line endings and fragments at both block edges.
inline unsigned length(View field, Byte sep) {
    unsigned i = 0;
    while (i + 8 <= field.size()) {
        auto w = word(field.data() + i);
        auto matches = [&](Byte b) {
            auto x = w ^ (b * sorted::ones);
            return (x - sorted::ones) & ~x & (sorted::ones << 7);
        };
        auto mask = matches(sep) | matches('\n');
        if (mask) return i + 1 + std::countr_zero(mask) / 8;
        i += 8;
    }
    while (i < field.size()) {
        auto b = field[i++];
        if (b == sep || b == '\n') break;
    }
    return i;
}

inline unsigned prefix(View a, View b) {
    unsigned i = 0, n = std::min(a.size() - 1, b.size());
    for (; i + 8 <= n; i += 8) {
        auto mismatch = word(a.data() + i) ^ word(b.data() + i);
        if (mismatch) return i + std::countr_zero(mismatch) / 8;
    }
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

struct History {
    unsigned ids[recent]{};

    void remember(unsigned rank, unsigned id) {
        auto n = std::min(rank, recent - 1);
        if (n) std::memmove(ids + 1, ids, n * sizeof(unsigned));
        ids[0] = id;
    }
};

inline Bytes encode(View input, Byte sep) {
    struct Field : History {
        Bytes literals;
        View last;
        unsigned count = 0;
    };
    std::array<Field, slots> fields;
    struct Entry {
        unsigned pos = 0, tag = 0;
    };
    unsigned bits = std::clamp<int>(std::bit_width(input.size()) - 4, 10, 20);
    std::vector<Entry> index(1u << bits);
    Bytes codes;
    codes.reserve(input.size() / 8);
    unsigned col = 0, bytes = 0;
    for (unsigned i = 0; i < input.size();) {
        auto& f = fields[col];
        auto n = length(input.subspan(i), sep);
        auto x = input.subspan(i, n);
        auto h = col * 0x517cc1b727220a95ull + n;
        if (n >= 8) h ^= word(x.data()) ^ std::rotl(word(x.data() + n - 8), 23);
        else for (auto b : x) h = h * 263 + b;
        auto& entry = index[(h * 0x9e3779b97f4a7c15ull) >> (64 - bits)];
        unsigned rank = recent;
        // The final fragment might be an unterminated prefix of an older value.
        if (entry.tag && entry.tag % slots == col && i + n < input.size() &&
            !std::memcmp(input.data() + entry.pos, x.data(), n)) {
            auto id = entry.tag / slots;
            rank = 0;
            while (rank < recent && f.ids[rank] != id) ++rank;
            if (rank == recent) rank += id;
        } else {
            entry = {i, ++f.count * slots + col};
            auto common = prefix(x, f.last);
            auto before = f.literals.size();
            write_int(f.literals, common);
            f.literals.insert(f.literals.end(), x.begin() + common, x.end());
            bytes += f.literals.size() - before;
            f.last = x;
        }
        f.remember(rank, entry.tag / slots);
        write_int(codes, rank);
        if (bytes + codes.size() >= input.size()) return {};
        col = x.back() == '\n' ? 0 : (col + 1) % slots;
        i += n;
    }
    Bytes out;
    out.reserve(bytes + codes.size() + 5 * slots + 1);
    out.push_back(sep);
    for (const auto& f : fields) {
        write_int(out, f.literals.size());
        out.insert(out.end(), f.literals.begin(), f.literals.end());
    }
    out.insert(out.end(), codes.begin(), codes.end());
    if (out.size() >= input.size()) return {};
    return out;
}

inline Bytes decode(View data, unsigned size) {
    require(!data.empty() && data.size() < size);
    struct Value { unsigned pos, length; };
    struct Field : History {
        View literals;
        std::vector<Value> values;
    };
    std::array<Field, slots> fields;
    auto sep = data.front();
    require(std::find(std::begin(separators), std::end(separators), sep) != std::end(separators));
    data = data.subspan(1);
    for (auto& f : fields) {
        auto n = read_int(data);
        require(n <= data.size());
        f.literals = data.first(n);
        data = data.subspan(n);
    }
    Bytes out(size);
    unsigned col = 0, pos = 0;
    while (pos < size) {
        auto& f = fields[col];
        auto code = read_int(data);
        require(code <= recent + size);
        unsigned rank = unsigned(code), id;
        if (rank == recent) {
            auto common = read_int(f.literals);
            require(!f.literals.empty());
            auto n = length(f.literals, sep);
            require(n + common <= size - pos);
            if (common) {
                require(!f.values.empty() && common < f.values.back().length);
                std::memcpy(out.data() + pos, out.data() + f.values.back().pos, common);
            }
            std::memcpy(out.data() + pos + common, f.literals.data(), n);
            f.literals = f.literals.subspan(n);
            f.values.push_back({pos, n + unsigned(common)});
            id = f.values.size();
            pos += n + common;
        } else {
            id = rank < recent ? f.ids[rank] : rank - recent;
            require(id && id <= f.values.size());
            auto [start, n] = f.values[id - 1];
            require(n <= size - pos);
            std::memcpy(out.data() + pos, out.data() + start, n);
            pos += n;
        }
        f.remember(rank, id);
        col = out[pos - 1] == '\n' ? 0 : (col + 1) % slots;
    }
    require(data.empty());
    for (const auto& f : fields) require(f.literals.empty());
    return out;
}

} // namespace shove::records
