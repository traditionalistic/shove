#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

static_assert(sizeof(size_t) >= 8 && std::endian::native == std::endian::little);
using Bytes = std::vector<uint8_t>;

Bytes read_file(const char* name) {
    std::ifstream input(name, std::ios::binary | std::ios::ate);
    std::streamoff size = input.tellg();
    if (size < 0 || size > 512 * 1024 * 1024)
        throw std::runtime_error("expected a readable file up to 512 MiB");
    Bytes data(size);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(data.data()), size))
        throw std::runtime_error("short read");
    return data;
}

uint64_t word(const uint8_t* p) {
    uint64_t value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

// Predict eight bits at an arbitrary bit offset. A byte crossing an edge predicts zero.
uint8_t predict(const Bytes& base, int64_t bit) {
    if (bit < 0 || bit + 8 > int64_t(base.size()) * 8) return 0;
    size_t i = bit / 8;
    unsigned r = bit % 8;
    if (!r) return base[i];
    return (base[i] >> r) | (base[i + 1] << (8 - r));
}

void write_int(Bytes& out, size_t value) {
    while (value >= 128) {
        out.push_back((value & 127) | 128);
        value >>= 7;
    }
    out.push_back(value);
}

void apply_xor(Bytes& data, const Bytes& base, size_t start, size_t end, int64_t shift) {
    for (size_t i = start; i < end; ++i)
        data[i] ^= predict(base, int64_t(i) * 8 + shift);
}

// Test up to 64 preceding bytes and put the boundary where the XOR has fewest set bits.
size_t choose_split(const Bytes& base, const Bytes& target, size_t previous_end,
                    size_t begin, int64_t shift, int64_t next) {
    int cost = 0;
    int best = 0;
    size_t split = begin;
    for (size_t p = begin; p > previous_end && begin - p < 64;) {
        --p;
        auto errors = [&](int64_t delta) {
            uint8_t diff = target[p] ^ predict(base, int64_t(p) * 8 + delta);
            return std::popcount(diff);
        };
        cost += errors(next) - errors(shift);
        if (cost < best) {
            split = p;
            best = cost;
        }
    }
    return split;
}

Bytes encode(const Bytes& base, const Bytes& target, unsigned phases) {
    // One 32-bit position per slot. Collisions only cost missed matches.
    size_t slots = std::bit_ceil(std::max<size_t>(base.size() / 4, 2));
    std::vector<uint32_t> index(slots, UINT32_MAX);
    constexpr uint64_t mask = 0x00ffffffffffffffULL;
    auto slot = [slots](uint64_t value) {
        auto hash = (value & mask) * 0x9e3779b97f4a7c15ULL;
        return hash >> (64 - std::countr_zero(slots));
    };
    for (size_t j = 0; j + 8 <= base.size(); j += 8)
        index[slot(word(&base[j]))] = j;

    Bytes commands(4);  // Reserve the little-endian byte count of the command stream.
    Bytes residual = target;
    size_t start = 0;
    size_t previous_end = 0;
    int64_t shift = 0;
    for (size_t i = 0; i + 8 <= target.size(); ++i) {
        uint64_t sample = word(&target[i]);
        for (unsigned r = 0; r < phases; ++r) {
            size_t j = index[slot(sample >> r)];
            if (j == UINT32_MAX || j * 8 < r) continue;
            if (((word(&base[j]) ^ (sample >> r)) & mask) != 0) continue;

            // The sample begins r bits into byte i of the target.
            int64_t next = (int64_t(j) - int64_t(i)) * 8 - r;
            auto matches = [&](size_t pos) {
                int64_t bit = int64_t(pos) * 8 + next;
                return bit >= 0 && bit + 8 <= int64_t(base.size()) * 8 &&
                       target[pos] == predict(base, bit);
            };
            size_t begin = i;
            size_t end = i;
            while (begin > previous_end && matches(begin - 1)) --begin;
            while (end < target.size() && matches(end)) ++end;
            if (end - begin < 12) continue;

            if (shift != next) {
                size_t split = choose_split(base, target, previous_end, begin, shift, next);
                write_int(commands, split - start);
                int64_t delta = next - shift;
                write_int(commands, delta < 0 ? -2 * delta - 1 : 2 * delta);
                apply_xor(residual, base, start, split, shift);
                start = split;
                shift = next;
            }
            previous_end = end;
            i = end - 1;
            break;
        }
    }
    apply_xor(residual, base, start, target.size(), shift);
    uint32_t length = commands.size() - 4;
    std::memcpy(commands.data(), &length, 4);
    commands.insert(commands.end(), residual.begin(), residual.end());
    return commands;
}

// Self-check for this experiment's own stream.
Bytes replay(const Bytes& base, const Bytes& stream) {
    if (stream.size() < 4) throw std::runtime_error("missing header");
    uint32_t length;
    std::memcpy(&length, stream.data(), 4);
    if (length > stream.size() - 4) throw std::runtime_error("bad header");
    size_t pos = 4;
    size_t stop = pos + length;
    auto read_int = [&]() {
        int64_t value = 0;
        for (int bits = 0; bits <= 28 && pos < stop; bits += 7) {
            auto byte = stream[pos++];
            value |= int64_t(byte & 127) << bits;
            if (byte < 128) return value;
        }
        throw std::runtime_error("bad integer");
    };
    Bytes out(stream.begin() + stop, stream.end());
    size_t start = 0;
    int64_t shift = 0;
    while (pos < stop) {
        size_t count = read_int();
        if (count > out.size() - start) throw std::runtime_error("bad run");
        apply_xor(out, base, start, start + count, shift);
        start += count;
        auto encoded = read_int();
        shift += (encoded >> 1) ^ -(encoded & 1);
    }
    apply_xor(out, base, start, out.size(), shift);
    return out;
}

int main(int argc, char** argv) try {
    if (argc != 4 || (std::strcmp(argv[1], "1") && std::strcmp(argv[1], "8")))
        throw std::runtime_error("usage: bit_delta 1|8 BASE TARGET >residual");
    auto base = read_file(argv[2]);
    auto target = read_file(argv[3]);
    auto patch = encode(base, target, argv[1][0] - '0');
    if (replay(base, patch) != target)
        throw std::runtime_error("round trip failed");
    std::cout.write(reinterpret_cast<const char*>(patch.data()), patch.size()).flush();
    return std::cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
