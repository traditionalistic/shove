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

// Include the delimiter to preserve blank fields, line endings and partial records.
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

    unsigned rank_of(unsigned id) const {
        for (unsigned i = 0; i < recent; ++i) {
            if (ids[i] == id) return i;
        }
        return recent + id;
    }

    void remember(unsigned rank, unsigned id) {
        auto n = std::min(rank, recent - 1);
        if (n) std::memmove(ids + 1, ids, n * sizeof(unsigned));
        ids[0] = id;
    }
};

inline unsigned hash_field(View value, unsigned column, unsigned bits) {
    auto hash = column * 0x517cc1b727220a95ull + value.size();
    if (value.size() >= 8) {
        hash ^= word(value.data()) ^ std::rotl(word(value.data() + value.size() - 8), 23);
    } else {
        for (Byte b : value) hash = hash * 263 + b;
    }
    return (hash * 0x9e3779b97f4a7c15ull) >> (64 - bits);
}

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
    unsigned bits = std::clamp(int(std::bit_width(input.size())) - 4, 10, 20);
    std::vector<Entry> index(1u << bits);
    Bytes codes;
    codes.reserve(input.size() / 8);
    unsigned column = 0, literal_bytes = 0;
    for (unsigned i = 0; i < input.size();) {
        auto& field = fields[column];
        auto n = length(input.subspan(i), sep);
        auto value = input.subspan(i, n);
        auto& entry = index[hash_field(value, column, bits)];
        unsigned rank = recent;
        // The final fragment might be an unterminated prefix of an older value.
        if (entry.tag && entry.tag % slots == column && i + n < input.size() &&
            !std::memcmp(input.data() + entry.pos, value.data(), n)) {
            rank = field.rank_of(entry.tag / slots);
        } else {
            entry = {i, ++field.count * slots + column};
            auto common = prefix(value, field.last);
            auto before = field.literals.size();
            write_int(field.literals, common);
            field.literals.insert(field.literals.end(), value.begin() + common, value.end());
            literal_bytes += field.literals.size() - before;
            field.last = value;
        }
        field.remember(rank, entry.tag / slots);
        write_int(codes, rank);
        if (literal_bytes + codes.size() >= input.size()) return {};
        column = value.back() == '\n' ? 0 : (column + 1) % slots;
        i += n;
    }
    Bytes out;
    out.reserve(literal_bytes + codes.size() + 5 * slots + 1);
    out.push_back(sep);
    for (const auto& field : fields) {
        write_int(out, field.literals.size());
        out.insert(out.end(), field.literals.begin(), field.literals.end());
    }
    out.insert(out.end(), codes.begin(), codes.end());
    if (out.size() >= input.size()) return {};
    return out;
}

inline Bytes decode(View data, unsigned size) {
    require(!data.empty() && data.size() < size);
    struct Value {
        unsigned pos, length;
    };
    struct Field : History {
        View literals;
        std::vector<Value> values;
    };
    std::array<Field, slots> fields;
    auto sep = data.front();
    require(std::find(std::begin(separators), std::end(separators), sep) != std::end(separators));
    data = data.subspan(1);
    for (auto& field : fields) {
        auto n = read_int(data);
        require(n <= data.size());
        field.literals = data.first(n);
        data = data.subspan(n);
    }
    Bytes out(size);
    unsigned column = 0, pos = 0;
    while (pos < size) {
        auto& field = fields[column];
        auto code = read_int(data);
        require(code <= recent + size);
        unsigned rank = unsigned(code), id;
        if (rank == recent) {
            auto common = read_int(field.literals);
            require(!field.literals.empty());
            auto n = length(field.literals, sep);
            require(n + common <= size - pos);
            if (common) {
                require(!field.values.empty() && common < field.values.back().length);
                std::memcpy(out.data() + pos, out.data() + field.values.back().pos, common);
            }
            std::memcpy(out.data() + pos + common, field.literals.data(), n);
            field.literals = field.literals.subspan(n);
            field.values.push_back({pos, n + unsigned(common)});
            id = field.values.size();
            pos += n + common;
        } else {
            id = rank < recent ? field.ids[rank] : rank - recent;
            require(id && id <= field.values.size());
            auto [start, n] = field.values[id - 1];
            require(n <= size - pos);
            std::memcpy(out.data() + pos, out.data() + start, n);
            pos += n;
        }
        field.remember(rank, id);
        column = out[pos - 1] == '\n' ? 0 : (column + 1) % slots;
    }
    require(data.empty());
    for (const auto& field : fields) require(field.literals.empty());
    return out;
}

} // namespace shove::records
