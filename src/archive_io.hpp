#pragma once

#include "protection.hpp"

#include <cerrno>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>

namespace shove {

using protection::Password;

[[noreturn]] inline void io_error(const char* what) {
    throw std::system_error(errno, std::generic_category(), what);
}

// A hard link publishes the complete file atomically and refuses to replace any name.
class Output {
    std::filesystem::path path;
    std::string temp;
    int fd = -1;
#ifdef SHOVE_PASSWORDS
    std::unique_ptr<protection::Writer> writer;
#endif

    void write_raw(View bytes) {
        while (!bytes.empty()) {
            auto n = ::write(fd, bytes.data(), bytes.size());
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) io_error("writing output");
            bytes = bytes.subspan(std::size_t(n));
        }
    }

public:
    explicit Output(const std::filesystem::path& destination) : path(destination) {
        struct stat info{};
        if (::lstat(path.c_str(), &info) == 0) throw std::runtime_error("output already exists");
        if (errno != ENOENT) io_error("checking output");
    }

    Output(const Output&) = delete;
    Output& operator=(const Output&) = delete;

    ~Output() {
        if (fd != -1) ::close(fd);
        if (!temp.empty()) ::unlink(temp.c_str());
    }

    // Delay creation until after the prompt, including confirmation.
    void open(Password password = Password::none) {
        if (password != Password::none) {
#ifdef SHOVE_PASSWORDS
            writer = std::make_unique<protection::Writer>(password);
#else
            protection::unavailable();
#endif
        }
        auto name = (path.parent_path() / ".shove.XXXXXX").string();
        fd = ::mkstemp(name.data());
        if (fd == -1) io_error("creating temporary output");
        temp = std::move(name);
#ifdef SHOVE_PASSWORDS
        if (writer) write_raw(writer->prefix());
#endif
    }

    void write(View bytes) {
#ifdef SHOVE_PASSWORDS
        if (writer) return writer->write(bytes, [&](View sealed) { write_raw(sealed); });
#endif
        write_raw(bytes);
    }

    void commit() {
#ifdef SHOVE_PASSWORDS
        if (writer) write_raw(writer->finish());
#endif
        if (::close(std::exchange(fd, -1)) != 0) io_error("closing output");
        if (::link(temp.c_str(), path.c_str()) != 0) io_error("publishing output");
    }
};

class Input {
    std::ifstream stream;
#ifdef SHOVE_PASSWORDS
    std::unique_ptr<protection::Reader> reader;
#endif

public:
    std::uint64_t size;

    explicit Input(const char* path) : stream(path, std::ios::binary | std::ios::ate) {
        if (!stream) throw std::runtime_error(std::string("cannot open ") + path);
        std::streamoff length = stream.tellg();
        if (length < 0 || !stream.seekg(0)) throw std::runtime_error("cannot determine input size");
        size = length;
    }

    // Only the encoder samples an uncompressed input out of order.
    void seek(std::uint64_t pos) {
#ifdef SHOVE_PASSWORDS
        if (reader) throw std::logic_error("cannot seek in an encrypted stream");
#endif
        if (!stream.seekg(pos)) throw std::runtime_error("cannot seek in input");
    }

    void read(std::span<Byte> bytes) {
#ifdef SHOVE_PASSWORDS
        if (reader) return reader->read(stream, bytes);
#endif
        if (!stream.read(reinterpret_cast<char*>(bytes.data()), std::streamsize(bytes.size())))
            throw std::runtime_error("short read or truncated input");
    }

    std::array<Byte, 4> read_magic(Password password) {
        std::array<Byte, 4> header;
        read(header);
        if (header == protection::magic) {
#ifdef SHOVE_PASSWORDS
            reader = std::make_unique<protection::Reader>(password, stream, size);
            size = reader->remaining();
            read(header);
#else
            protection::unavailable();
#endif
        } else if (password != Password::none) {
            throw std::runtime_error("expected a password-protected archive");
        }
        return header;
    }

    void check_end() {
#ifdef SHOVE_PASSWORDS
        if (reader && reader->remaining()) protection::invalid();
#endif
        if (stream.peek() != std::istream::traits_type::eof() || stream.bad())
            throw std::runtime_error("extra data or read error");
    }
};

} // namespace shove
