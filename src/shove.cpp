#include "fast.hpp"
#include "digest.hpp"

#include <cerrno>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace shove {

std::uint32_t checksum(View bytes, std::uint32_t crc = 0) {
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

[[noreturn]] void io_error(const char* what) {
    throw std::system_error(errno, std::generic_category(), what);
}

// A hard link publishes the complete file atomically and refuses to replace any name.
class Output {
    std::string path;
    std::string temp;
    int fd;

public:
    explicit Output(const std::filesystem::path& destination)
        : path(destination), temp(destination.parent_path() / ".shove.XXXXXX") {
        struct stat info{};
        if (::lstat(path.c_str(), &info) == 0) throw std::runtime_error("output already exists");
        if (errno != ENOENT) io_error("checking output");
        fd = ::mkstemp(temp.data());
        if (fd == -1) io_error("creating temporary output");
    }

    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;

    ~Output() {
        if (fd != -1) ::close(fd);
        ::unlink(temp.c_str());
    }

    void write(View bytes) {
        while (!bytes.empty()) {
            auto n = ::write(fd, bytes.data(), bytes.size());
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) io_error("writing output");
            bytes = bytes.subspan(std::size_t(n));
        }
    }

    void commit() {
        if (::close(std::exchange(fd, -1)) != 0) io_error("closing output");
        if (::link(temp.c_str(), path.c_str()) != 0) io_error("publishing output");
    }
};

void read_exact(std::istream& input, std::span<Byte> bytes) {
    if (!input.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size())))
        throw std::runtime_error("short read or truncated input");
}

void write_number(Output& out, std::uint64_t value, unsigned width) {
    Byte buffer[8];
    for (unsigned i = 0; i < width; ++i) buffer[i] = Byte(value >> (8 * i));
    out.write({buffer, width});
}

std::uint64_t read_number(std::istream& input, unsigned width) {
    Byte buffer[8];
    read_exact(input, {buffer, width});
    std::uint64_t value = 0;
    for (unsigned i = 0; i < width; ++i) value |= std::uint64_t(buffer[i]) << (8 * i);
    return value;
}

struct Input {
    std::ifstream stream;
    std::uint64_t size;

    explicit Input(const char* path) : stream(path, std::ios::binary | std::ios::ate) {
        if (!stream) throw std::runtime_error(std::string("cannot open ") + path);
        std::streamoff length = stream.tellg();
        if (length < 0 || !stream.seekg(0)) throw std::runtime_error("cannot determine input size");
        size = length;
    }

    void check_end() {
        if (stream.peek() != std::istream::traits_type::eof() || stream.bad())
            throw std::runtime_error("extra data or read error");
    }
};

void check_digest(std::istream& input, const Hash& actual, const char* message) {
    Hash expected;
    read_exact(input, expected);
    if (actual != expected) throw std::runtime_error(message);
}

Block read_block(std::istream& input, std::size_t size) {
    auto mode = Byte(read_number(input, 1));
    auto stored = read_number(input, 4);
    auto crc = read_number(input, 4);
    if ((stored == 0 && mode != difference) || (mode == raw ? stored != size : stored >= size))
        throw std::runtime_error("invalid block length");
    Block block{mode, Bytes(stored)};
    if (stored) read_exact(input, block.data);
    if (checksum(block.data, mode) != crc) throw std::runtime_error("damaged block");
    return block;
}

void convert(bool packing, bool accelerated, Input& input, Input* base, Output& output) {
    std::array<Byte, 4> magic{'S', 'H', Byte(base ? 'D' : 'V'), '1'};
    auto remaining = input.size;
    auto base_left = base ? base->size : 0;
    if (packing) {
        if (accelerated) magic[3] = '2';
        output.write(magic);
        write_number(output, remaining, 8);
        if (base) write_number(output, base_left, 8);
    } else {
        std::array<Byte, 4> header;
        read_exact(input.stream, header);
        if (!base && header[3] == '2') {
            magic[3] = '2';
            accelerated = true;
        }
        if (header != magic) throw std::runtime_error("unsupported format or wrong command");
        remaining = read_number(input.stream, 8);
        if (base && read_number(input.stream, 8) != base_left)
            throw std::runtime_error("wrong base length");
    }

    std::uint64_t block_size = accelerated ? sorted::block_size : base ? 16u << 20 : 64u << 20;
    auto blocks = remaining / block_size + (remaining % block_size != 0);
    if (!packing && input.size < (base ? 84 : 44) + blocks * 9)
        throw std::runtime_error("truncated archive");
    // Balance standalone blocks. Patches keep fixed boundaries aligned with the base.
    if (!base && blocks > 1) block_size = 1 + (remaining - 1) / blocks;
    if (accelerated) block_size = (block_size + 3) & ~std::uint64_t{3};

    Digest content, reference;
    auto read_base = [&]() {
        Bytes bytes(std::min<std::uint64_t>(base_left, block_size));
        if (base_left) {
            read_exact(base->stream, bytes);
            reference.update(bytes);
            base_left -= bytes.size();
        }
        return bytes;
    };

    // Each worker owns its model. Drain in order so the stream is independent of scheduling.
    unsigned budget = std::clamp(std::thread::hardware_concurrency(), 1u, accelerated ? sorted::max_workers : 2u);
    unsigned workers = unsigned(std::clamp<std::uint64_t>(blocks, 1, budget));
    // Spend idle block slots on independent chains of the inverse BWT.
    unsigned chains = budget / workers;
    auto launch = workers == 1 ? std::launch::deferred : std::launch::async;
    std::deque<std::future<Block>> pending;
    auto drain = [&] {
        auto block = pending.front().get();
        pending.pop_front();
        if (packing) {
            write_number(output, block.mode, 1);
            write_number(output, block.data.size(), 4);
            write_number(output, checksum(block.data, block.mode), 4);
        } else {
            content.update(block.data);
        }
        output.write(block.data);
    };
    while (remaining) {
        auto size = std::min<std::uint64_t>(remaining, block_size);
        auto prior = read_base();
        if (packing) {
            Bytes data(size);
            read_exact(input.stream, data);
            content.update(data);
            pending.push_back(std::async(launch, [data = std::move(data), prior = std::move(prior), accelerated]() mutable {
                if (accelerated) return fast::pack(std::move(data));
                return pack_block(std::move(data), prior);
            }));
        } else {
            auto block = read_block(input.stream, size);
            pending.push_back(std::async(launch, [block = std::move(block), prior = std::move(prior), size, accelerated, chains]() mutable {
                if (accelerated) return Block{raw, fast::unpack(std::move(block), size, chains)};
                return Block{raw, unpack_block(std::move(block), size, std::move(prior))};
            }));
        }
        remaining -= size;
        if (pending.size() == workers) drain();
    }
    while (!pending.empty()) drain();

    if (base) {
        while (base_left) read_base();
        base->check_end();
        if (packing) output.write(reference.finish());
        else check_digest(input.stream, reference.finish(), "wrong base content");
    }
    if (packing) output.write(content.finish());
    else check_digest(input.stream, content.finish(), "file checksum mismatch");
    input.check_end();
}

} // namespace shove

int main(int argc, char** argv) try {
    std::string_view cmd = argc > 1 ? argv[1] : "";
    bool patch = cmd == "diff" || cmd == "apply";
    bool fast = cmd == "pack" && argc > 2 && std::string_view(argv[2]) == "--fast";
    if (argc != (patch || fast ? 5 : 4) || (!patch && cmd != "pack" && cmd != "unpack")) {
        std::cerr << "usage: shove pack [--fast] INPUT ARCHIVE\n"
                     "       shove unpack ARCHIVE OUTPUT\n"
                     "       shove diff BASE NEW PATCH\n"
                     "       shove apply BASE PATCH OUTPUT\n";
        return 2;
    }
    std::optional<shove::Input> base;
    if (patch) base.emplace(argv[2]);
    shove::Input input(argv[argc - 2]);
    shove::Output output(argv[argc - 1]);
    shove::convert(cmd == "pack" || cmd == "diff", fast, input, base ? &*base : nullptr, output);
    output.commit();
    return 0;
} catch (const std::exception& error) {
    std::cerr << "shove: " << error.what() << '\n';
    return 1;
}
