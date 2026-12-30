#pragma once

#include "model.hpp"

#include <string_view>

namespace shove::tar {

constexpr unsigned record = 512;

inline std::uint64_t octal(View field) {
    std::uint64_t value = 0;
    while (!field.empty() && field.front() == ' ') field = field.subspan(1);
    auto digits = 0u;
    while (!field.empty() && field.front() >= '0' && field.front() <= '7') {
        value = value * 8 + field.front() - '0';
        field = field.subspan(1);
        ++digits;
    }
    for (auto c : field)
        if (c && c != ' ') return UINT64_MAX;
    return digits ? value : UINT64_MAX;
}

inline bool valid_header(View header) {
    if (header.size() < record ||
        std::string_view(reinterpret_cast<const char*>(header.data() + 257), 5) != "ustar")
        return false;
    unsigned sum = 0;
    for (unsigned i = 0; i < record; ++i) sum += (i >= 148 && i < 156) ? ' ' : header[i];
    return sum == octal(header.subspan(148, 8));
}

inline std::string_view suffix(View header) {
    std::string_view name(reinterpret_cast<const char*>(header.data()), 100);
    name = name.substr(0, name.find('\0'));
    auto dot = name.find_last_of("./");
    return dot != name.npos && name[dot] == '.' ? name.substr(dot) : std::string_view{};
}

struct Member {
    unsigned offset, size;
    std::string_view extension;

    unsigned padding() const { return (-size) & (record - 1); }
};

// The zero records at the end of the header stream delimit the list in both
// directions. All offsets and the permutation follow from the original headers.
inline Bytes reorder(View input, bool inverse) {
    if (input.size() % record || !valid_header(input)) return {};
    std::vector<Member> members;
    std::size_t next = 0, headers = 0;
    while (input.size() - next >= record) {
        auto header = input.subspan(inverse ? headers : next, record);
        if (!header.front()) break;
        if (!valid_header(header)) return {};
        auto length = octal(header.subspan(124, 12));
        next += record;
        if (length > input.size() - next) return {};
        auto& member = members.emplace_back(unsigned(next), unsigned(length), suffix(header));
        next += member.size + member.padding();
        headers += record;
    }
    auto trailer = input.size() - next;
    if (members.size() < 2 || trailer < 2 * record) return {};
    for (auto b : input.subspan(inverse ? headers : next, trailer))
        if (b) return {};

    Bytes output(input.size());
    auto copy = [&](std::size_t from, std::size_t to, unsigned n) {
        if (inverse) std::swap(from, to);
        std::copy_n(input.begin() + from, n, output.begin() + to);
    };
    std::size_t pos = headers + trailer;
    headers = 0;
    for (const auto& member : members) {
        copy(member.offset - record, headers, record);
        headers += record;
        copy(member.offset + member.size, pos, member.padding());
        pos += member.padding();
    }
    std::stable_sort(members.begin(), members.end(),
                     [](const auto& a, const auto& b) { return a.extension < b.extension; });
    for (const auto& member : members) {
        copy(member.offset, pos, member.size);
        pos += member.size;
    }
    return output;
}

} // namespace shove::tar
