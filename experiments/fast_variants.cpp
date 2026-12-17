// Measure reversible transforms with the fast encoder. These layouts
// are experimental and have no mode number in SHV2.
#include "fast.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>

using namespace shove;
using ans::require;

namespace {

constexpr unsigned min_width = 2, max_width = 18, bias = 12;

unsigned width(Byte b) {
    return b >= bias + min_width && b <= bias + max_width ? b - bias : 1;
}

// A marker replaces 2..18 digits. Blocks already using those bytes stay unchanged.
Bytes skeleton(View src) {
    Bytes out;
    out.reserve(src.size());
    bool changed = false;
    for (unsigned i = 0; i < src.size();) {
        if (width(src[i]) != 1) return {};
        if (!digit(src[i])) {
            out.push_back(src[i++]);
            continue;
        }
        unsigned start = i;
        while (i < src.size() && digit(src[i])) ++i;
        unsigned n = i - start;
        if (n >= min_width && n <= max_width) {
            out.push_back(Byte(bias + n));
            changed = true;
        } else {
            out.insert(out.end(), src.begin() + start, src.begin() + i);
        }
    }
    if (!changed) out.clear();
    return out;
}

// Both directions infer all group sizes and the start of the side stream
// from the skeleton and original block length. No permutation is stored.
Bytes layout(View src, unsigned size, bool planes, bool restoring) {
    Bytes out;
    if (!restoring) {
        out = skeleton(src);
        if (out.empty()) return {};
    }
    View text = restoring ? src : View(out);
    auto key = [&](unsigned i) {
        return 256 * (width(text[i]) - min_width) + (i ? text[i - 1] : 0);
    };
    struct Group { unsigned count = 0, offset = 0, index = 0; };
    std::array<Group, (max_width - min_width + 1) * 256> groups{};
    unsigned head = 0, total = 0;
    while (total < size) {
        require(head < text.size());
        unsigned n = width(text[head]);
        if (n > 1) ++groups[key(head)].count;
        total += n;
        ++head;
    }
    require(total == size);
    unsigned end = head;
    for (unsigned k = 0; k < groups.size(); ++k) {
        groups[k].offset = end;
        unsigned n = k / 256 + min_width;
        end += groups[k].count * ((n + 1) / 2);
    }
    require(end <= size && (!restoring || end == src.size()));
    // Growing the skeleton within the original reservation keeps text valid.
    out.resize(restoring ? size : end);
    unsigned pos = 0;
    for (unsigned i = 0; i < head; ++i) {
        unsigned n = width(text[i]);
        if (n == 1) {
            if (restoring) out[pos] = text[i];
            ++pos;
            continue;
        }
        auto& g = groups[key(i)];
        unsigned pairs = (n + 1) / 2;
        for (unsigned j = 0; j < pairs; ++j) {
            unsigned k = g.offset + (planes ? j * g.count + g.index : g.index * pairs + j);
            bool single = !j && (n & 1);
            if (restoring) {
                unsigned v = unsigned(src[k]) - 128;
                require(v < (single ? 10u : 100u));
                if (!single) out[pos++] = Byte('0' + v / 10);
                out[pos++] = Byte('0' + v % 10);
            } else {
                unsigned v = src[pos++] - '0';
                if (!single) v = v * 10 + (src[pos++] - '0');
                out[k] = Byte(128 + v);
            }
        }
        ++g.index;
    }
    return out;
}

struct Match {
    unsigned start = 0, distance = 0, length = 0;
};

// Sample anchors by value so the same four-byte-aligned content is
// indexed even when its offset changes. Verify both ends before copying.
Match find_copy(View src) {
    unsigned n = src.size(), minimum = std::max(65536u, n / 16);
    if (n < 2 * minimum) return {};
    std::array<unsigned, 16384> last{};
    Match best;
    // Cap match extension at one block's worth of four-byte comparisons.
    unsigned budget = n / 4;
    for (unsigned i = 0; budget && i + 8 <= n; i += 4) {
        auto key = word(src.data() + i);
        auto h = key * 0x9e3779b97f4a7c15ull;
        if (!key || (h >> 56)) continue;
        auto& slot = last[(h >> 42) & (last.size() - 1)];
        unsigned prev = std::exchange(slot, i + 1) - 1;
        if (prev >= i || i - prev < minimum || word(src.data() + prev) != key) continue;
        unsigned distance = i - prev, begin = i, end = i + 8;
        auto equal = [&](unsigned p) {
            --budget;
            return !std::memcmp(src.data() + p, src.data() + p - distance, 4);
        };
        while (budget && begin >= distance + 4 && end - begin < distance && equal(begin - 4))
            begin -= 4;
        while (budget && end + 4 <= n && end - begin < distance && equal(end))
            end += 4;
        if (end - begin >= minimum && end - begin > best.length)
            best = {begin, distance, end - begin};
        i = end - 4;
    }
    return best;
}

// A 10-byte footer holds three little-endian u24 values and the inner mode.
Bytes remove_copy(View src, Match m) {
    Bytes kept;
    kept.reserve(src.size() - m.length);
    kept.insert(kept.end(), src.begin(), src.begin() + m.start);
    kept.insert(kept.end(), src.begin() + m.start + m.length, src.end());
    auto b = fast::pack(std::move(kept));
    for (unsigned v : {m.start, m.distance, m.length}) {
        ans::put16(b.data, v);
        b.data.push_back(Byte(v >> 16));
    }
    b.data.push_back(b.mode);
    return std::move(b.data);
}

Bytes restore(Bytes data, unsigned size) {
    require(data.size() >= 10 && size <= sorted::block_size);
    ans::Reader fields{View(data).last(10)};
    auto read = [&] {
        unsigned v = fields.word();
        return v | (unsigned(fields.byte()) << 16);
    };
    unsigned start = read(), distance = read(), length = read();
    Byte mode = fields.byte();
    require(length && length <= distance && distance <= start && start <= size && length <= size - start);
    data.resize(data.size() - 10);
    require(mode == raw ? data.size() == size - length : data.size() < size - length);
    auto out = fast::unpack({mode, std::move(data)}, size - length);
    out.resize(size);
    std::memmove(out.data() + start + length, out.data() + start, size - start - length);
    std::memcpy(out.data() + start, out.data() + start - distance, length);
    return out;
}

void measure(const char* path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto length = in.tellg();
    if (length < 0) throw std::runtime_error("cannot get file size");
    std::uint64_t size = length, left = size;
    auto blocks = size / sorted::block_size + (size % sorted::block_size != 0);
    auto block = blocks ? ((size + blocks - 1) / blocks + 3) & ~std::uint64_t{3} : 0;
    in.seekg(0);
    std::uint64_t bytes[3]{44, 44, 44}, eligible = 0;
    std::uint64_t copy_bytes = 44, copied = 0, copies = 0;
    while (left) {
        Bytes raw(std::min(block, left));
        if (!in.read(reinterpret_cast<char*>(raw.data()), raw.size())) throw std::runtime_error("short read");
        left -= raw.size();
        auto baseline = fast::pack(raw);
        auto cost = baseline.data.size();
        require(fast::unpack(std::move(baseline), raw.size()) == raw);
        bytes[0] += 9 + cost;
        auto match = find_copy(raw);
        if (match.length) {
            auto body = remove_copy(raw, match);
            copy_bytes += 9 + body.size();
            require(restore(std::move(body), raw.size()) == raw);
            copied += match.length;
            ++copies;
        } else {
            copy_bytes += 9 + cost;
        }

        for (unsigned variant = 1; variant <= 2; ++variant) {
            bool planes = variant == 2;
            auto data = layout(raw, raw.size(), planes, false);
            if (data.empty()) {
                bytes[variant] += 9 + cost;
                continue;
            }
            if (planes) ++eligible;
            auto body = sorted::encode(data);
            auto decoded = sorted::decode(body, data.size());
            require(layout(decoded, raw.size(), planes, true) == raw);
            // Count a three-byte transformed length and the normal raw fallback.
            bytes[variant] += 9 + std::min(raw.size(), body.size() + 3);
        }
    }
    std::cout << std::quoted(path, '"', '"') << ',' << size << ',' << blocks << ',' << eligible;
    for (auto value : bytes) std::cout << ',' << value;
    std::cout << ',' << copies << ',' << copied << ',' << copy_bytes << std::endl;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc < 2) throw std::runtime_error("usage: fast_variants file...");
    std::cout << "file,input_bytes,blocks,digit_blocks,fast_bytes,pairs_bytes,planes_bytes,copies,copied_bytes,copy_bytes\n";
    for (int i = 1; i < argc; ++i) measure(argv[i]);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
