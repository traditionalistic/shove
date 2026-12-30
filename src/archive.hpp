#pragma once

#include "archive_io.hpp"
#include "digest.hpp"
#include "adaptive.hpp"

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace shove {

inline constexpr Magic shv1{'S', 'H', 'V', '1'};
inline constexpr Magic shv2{'S', 'H', 'V', '2'};
inline constexpr Magic shv3{'S', 'H', 'V', '3'};
inline constexpr Magic shv4{'S', 'H', 'V', '4'};
inline constexpr Magic shx1{'S', 'H', 'X', '1'};
inline constexpr Magic shd1{'S', 'H', 'D', '1'};
inline constexpr Magic shs1{'S', 'H', 'S', '1'};

inline bool adaptive_format(Magic format) {
    return format == shv3 || format == shv4;
}

struct Archive {
    static constexpr unsigned patch_block_size = 16u << 20;

    Magic format;
    std::uint64_t size;
    bool wide = false;
    bool solid = false;

    bool accelerated() const { return format == shv2 || adaptive_format(format) || format == shx1; }
    bool has_window_flag() const { return format == shx1 && size > sorted::block_size; }

    unsigned block_limit() const {
        if (format == shd1) return patch_block_size;
        if (format == shv1) return 64u << 20;
        if (adaptive_format(format)) return adaptive::block_size;
        return wide ? experimental::frame_size : sorted::block_size;
    }

    std::uint64_t block_count() const { return size ? 1 + (size - 1) / block_limit() : 0; }

    unsigned block_size() const {
        // Patch boundaries must stay aligned with the base. Balance standalone
        // blocks and keep stereo sample pairs together in the fast paths.
        auto count = block_count();
        if (format == shd1 || count <= 1) return block_limit();
        unsigned width = 1 + (size - 1) / count;
        return accelerated() ? (width + 3) & ~3u : width;
    }
};

inline std::uint32_t checksum(View bytes, std::uint32_t crc = 0) {
    static constexpr auto table = [] {
        std::array<std::uint32_t, 256> values{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            auto x = i;
            for (int bit = 0; bit < 8; ++bit) x = (x >> 1) ^ ((x & 1) ? 0xedb88320u : 0u);
            values[i] = x;
        }
        return values;
    }();
    crc = ~crc;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
    while (bytes.size() >= 8) {
        crc = __crc32d(crc, word(bytes.data()));
        bytes = bytes.subspan(8);
    }
#endif
    for (auto byte : bytes) crc = table[Byte(crc ^ byte)] ^ (crc >> 8);
    return ~crc;
}

inline void write_number(Output& out, std::uint64_t value, unsigned width) {
    Byte buffer[8];
    for (unsigned i = 0; i < width; ++i) buffer[i] = Byte(value >> (8 * i));
    out.write({buffer, width});
}

inline std::uint64_t read_number(Input& input, unsigned width) {
    Byte buffer[8];
    input.read({buffer, width});
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) value |= std::uint64_t(buffer[i]) << (8 * i);
    return value;
}

inline void check_digest(Input& input, const Hash& actual, const char* message) {
    Hash expected;
    input.read(expected);
    if (actual != expected) throw std::runtime_error(message);
}

inline void write_header(Output& output, const Archive& archive, const Input* base) {
    if (archive.solid) output.write(shs1);
    output.write(archive.format);
    write_number(output, archive.size, 8);
    if (base) write_number(output, base->size, 8);
    if (archive.has_window_flag()) write_number(output, archive.wide, 1);
}

inline Archive read_header(Input& input, Password password, const Input* base) {
    auto format = input.read_magic(password);
    bool solid = format == shs1 && !base;
    if (solid) input.read(format);
    bool standalone = format == shv1 || format == shv2 || adaptive_format(format) || format == shx1;
    if (base ? format != shd1 : !standalone)
        throw std::runtime_error("unsupported format or wrong command");

    Archive archive{format, read_number(input, 8)};
    archive.solid = solid;
    if (base && read_number(input, 8) != base->size) throw std::runtime_error("wrong base length");
    if (archive.has_window_flag()) {
        auto flag = read_number(input, 1);
        ans::require(flag <= 1);
        archive.wide = flag;
    }

    constexpr unsigned header_size = 4 + 8;
    constexpr unsigned block_header_size = 1 + 4 + 4;
    auto overhead =
        header_size + sizeof(Hash) + (base ? 8 + sizeof(Hash) : 0) + archive.has_window_flag();
    if (solid) overhead += 4 + 4 + block_header_size;
    if (input.size < overhead + archive.block_count() * block_header_size)
        throw std::runtime_error("truncated archive");
    return archive;
}

inline void write_block(Output& output, const Block& block) {
    write_number(output, block.mode, 1);
    write_number(output, block.data.size(), 4);
    write_number(output, checksum(block.data, block.mode), 4);
    output.write(block.data);
}

inline Block read_block(Input& input, std::size_t size) {
    auto mode = Byte(read_number(input, 1));
    auto stored = read_number(input, 4);
    auto crc = read_number(input, 4);
    bool invalid_size = mode == raw ? stored != size : stored >= size;
    if (invalid_size || (!stored && mode != difference))
        throw std::runtime_error("invalid block length");
    Block block{mode, Bytes(stored)};
    if (stored) input.read(block.data);
    if (checksum(block.data, mode) != crc) throw std::runtime_error("damaged block");
    return block;
}

} // namespace shove
