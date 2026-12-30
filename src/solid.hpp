#pragma once

#include "archive.hpp"

#include <cstdio>
#include <dirent.h>
#include <fcntl.h>
#include <string_view>
#include <tuple>
#ifdef __linux__
#include <sys/syscall.h>
#endif

namespace shove::solid {

namespace fs = std::filesystem;
constexpr unsigned max_entries = 1u << 20;
constexpr unsigned max_catalog = 64u << 20;
constexpr unsigned max_depth = 128;
constexpr int directory_flags = O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC;

inline void require(bool valid) {
    if (!valid) throw std::runtime_error("invalid solid catalog");
}

class Descriptor {
    int fd = -1;

public:
    Descriptor() = default;
    Descriptor(const Descriptor&) = delete;
    Descriptor& operator=(const Descriptor&) = delete;
    ~Descriptor() {
        if (fd != -1) ::close(fd);
    }

    int get() const { return fd; }
    int release() { return std::exchange(fd, -1); }

    void reset(int next) {
        if (next < 0) io_error("opening archive member");
        if (fd != -1) ::close(fd);
        fd = next;
    }

    void finish() {
        if (::close(release()) != 0) io_error("closing archive member");
    }
};

struct Entry {
    unsigned parent;
    std::string name;
    std::uint64_t size = 0;
    bool executable = false;
};

inline bool valid_name(std::string_view name) {
    return !name.empty() && name.size() <= 1023 && name != "." && name != ".." &&
           name.find_first_of("/\\") == name.npos && name.find('\0') == name.npos;
}

inline std::string_view extension(std::string_view name) {
    auto dot = name.rfind('.');
    return dot && dot != name.npos ? name.substr(dot) : std::string_view{};
}

// Store each component once. A parent always refers to an earlier directory,
// with zero denoting the caller's root. Never interpret a stored name as a path.
struct Catalog {
    std::vector<Entry> directories{{0, {}}};
    std::vector<Entry> files;
    std::uint64_t size = 0;

    void open_directory(Descriptor& result, int root, unsigned id) const {
        unsigned chain[max_depth];
        unsigned count = 0;
        while (id) {
            if (count == max_depth) throw std::runtime_error("directory nesting too deep");
            chain[count++] = id;
            id = directories[id].parent;
        }
        result.reset(::openat(root, ".", directory_flags));
        while (count) {
            const auto& dir = directories[chain[--count]];
            result.reset(::openat(result.get(), dir.name.c_str(), directory_flags));
        }
    }

    static Catalog scan(int root) {
        Catalog catalog;
        std::size_t names = 0;
        for (unsigned parent = 0; parent < catalog.directories.size(); ++parent) {
            Descriptor fd;
            catalog.open_directory(fd, root, parent);
            auto close = [](DIR* d) { ::closedir(d); };
            std::unique_ptr<DIR, decltype(close)> dir(::fdopendir(fd.get()), close);
            if (!dir) io_error("opening directory");
            fd.release();
            auto first = catalog.directories.size();
            for (;;) {
                errno = 0;
                auto* item = ::readdir(dir.get());
                if (!item) {
                    if (errno) io_error("reading directory");
                    break;
                }
                std::string name(item->d_name);
                if (name == "." || name == "..") continue;
                if (!valid_name(name)) throw std::runtime_error("unsupported file name");
                names += name.size();
                if (names > max_catalog ||
                    catalog.directories.size() + catalog.files.size() > max_entries)
                    throw std::runtime_error("solid catalog too large");
                struct stat st{};
                if (::fstatat(::dirfd(dir.get()), name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0)
                    io_error("inspecting archive member");
                if (S_ISDIR(st.st_mode)) {
                    catalog.directories.push_back({parent, std::move(name)});
                } else if (S_ISREG(st.st_mode)) {
                    auto n = std::uint64_t(st.st_size);
                    if (n > UINT64_MAX - catalog.size) throw std::runtime_error("input too large");
                    catalog.size += n;
                    catalog.files.push_back({parent, std::move(name), n, bool(st.st_mode & S_IXUSR)});
                } else {
                    throw std::runtime_error("cannot archive symlinks or special files");
                }
            }
            std::sort(catalog.directories.begin() + first, catalog.directories.end(),
                      [](const Entry& a, const Entry& b) { return a.name < b.name; });
        }
        return catalog;
    }

    void order_files(bool multiple_blocks) {
        // Bring versions of a file into the same block. With a single block
        // we can keep siblings together and open each parent less often.
        std::vector<Byte> depth(directories.size());
        for (std::size_t i = 1; i < directories.size(); ++i)
            depth[i] = depth[directories[i].parent] + 1;
        std::sort(files.begin(), files.end(), [&](const Entry& a, const Entry& b) {
            if (extension(a.name) != extension(b.name)) return extension(a.name) < extension(b.name);
            if (multiple_blocks)
                return std::tie(depth[a.parent], a.name, a.parent) <
                       std::tie(depth[b.parent], b.name, b.parent);
            return std::tie(a.parent, a.name) < std::tie(b.parent, b.name);
        });
    }

    Bytes serialize() const {
        Bytes data;
        write_int(data, directories.size() - 1);
        write_int(data, files.size());
        auto append = [&](const Entry& entry) {
            write_int(data, entry.parent);
            write_int(data, entry.name.size());
            data.insert(data.end(), entry.name.begin(), entry.name.end());
        };
        for (std::size_t i = 1; i < directories.size(); ++i) append(directories[i]);
        for (const auto& file : files) {
            append(file);
            write_int(data, file.size * 2 + file.executable);
        }
        if (data.size() > max_catalog) throw std::runtime_error("solid catalog too large");
        return data;
    }

    static Catalog parse(View data, std::uint64_t size) {
        Catalog catalog;
        auto dirs = read_int(data), files = read_int(data);
        require(dirs + files <= max_entries && dirs * 3 + files * 4 <= data.size());
        auto entry = [&] {
            auto parent = read_int(data);
            auto length = read_int(data);
            require(parent < catalog.directories.size() && length <= 1023 && length <= data.size());
            std::string name(reinterpret_cast<const char*>(data.data()), length);
            require(valid_name(name));
            data = data.subspan(length);
            return Entry{unsigned(parent), std::move(name)};
        };
        std::vector<Byte> depths{0};
        for (unsigned i = 0; i < dirs; ++i) {
            auto dir = entry();
            require(depths[dir.parent] < max_depth);
            depths.push_back(depths[dir.parent] + 1);
            catalog.directories.push_back(std::move(dir));
        }
        for (unsigned i = 0; i < files; ++i) {
            auto file = entry();
            auto code = read_int<10>(data);
            file.executable = code & 1;
            file.size = code >> 1;
            require(file.size <= size - catalog.size);
            catalog.size += file.size;
            catalog.files.push_back(std::move(file));
        }
        require(data.empty() && catalog.size == size);
        return catalog;
    }
};

inline void write_catalog(Output& output, Digest& content, const Catalog& catalog) {
    auto data = catalog.serialize();
    content.update(shs1);
    content.update(data);
    write_number(output, data.size(), 4);
    for (View rest = data; !rest.empty();) {
        auto part = rest.first(std::min<std::size_t>(rest.size(), sorted::block_size));
        write_block(output, fast::pack(Bytes(part.begin(), part.end())));
        rest = rest.subspan(part.size());
    }
}

inline Catalog read_catalog(Input& input, Digest& content, std::uint64_t size) {
    auto length = read_number(input, 4);
    require(length >= 2 && length <= max_catalog);
    Bytes data;
    while (data.size() < length) {
        auto n = std::min<std::uint64_t>(length - data.size(), sorted::block_size);
        auto part = fast::unpack(read_block(input, n), n);
        data.insert(data.end(), part.begin(), part.end());
    }
    content.update(shs1);
    content.update(data);
    return Catalog::parse(data, size);
}

// The codec sees one continuous stream. Cache a few parent directories
// when consecutive members belong to different versions of the same tree.
template<bool packing>
class Files {
    const Catalog& catalog;
    int root;
    Descriptor file;
    struct Parent {
        unsigned id = UINT32_MAX;
        Descriptor fd;
    };
    std::array<Parent, 4> parents;
    unsigned oldest = 0;
    std::size_t next = 0;
    std::uint64_t left = 0;

    int directory(unsigned id) {
        if (!id) return root;
        for (auto& parent : parents)
            if (parent.id == id) return parent.fd.get();
        auto& parent = parents[oldest++ % parents.size()];
        catalog.open_directory(parent.fd, root, id);
        parent.id = id;
        return parent.fd.get();
    }

    void open_next() {
        while (!left && next < catalog.files.size()) {
            const auto& entry = catalog.files[next++];
            auto fd = directory(entry.parent);
            auto name = entry.name.c_str();
            left = entry.size;
            if constexpr (packing) {
                file.reset(::openat(fd, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
                struct stat st{};
                if (::fstat(file.get(), &st) != 0) io_error("checking archive member");
                if (!S_ISREG(st.st_mode) || std::uint64_t(st.st_size) != left ||
                    bool(st.st_mode & S_IXUSR) != entry.executable)
                    throw std::runtime_error("input changed during compression");
            } else {
                file.reset(::openat(fd, name, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC | O_NOFOLLOW,
                                    entry.executable ? 0700 : 0600));
            }
            if (!left) file.finish();
        }
    }

    void advance(std::size_t n) {
        left -= n;
        if (left) return;
        if constexpr (packing) {
            // A member can grow between the initial stat and its last block.
            Byte extra;
            ssize_t count;
            do {
                count = ::read(file.get(), &extra, 1);
            } while (count < 0 && errno == EINTR);
            if (count < 0) io_error("checking archive member");
            if (count) throw std::runtime_error("input changed during compression");
        }
        file.finish();
    }

public:
    Files(const Catalog& catalog, int root) : catalog(catalog), root(root) {
        if constexpr (!packing) {
            for (std::size_t i = 1; i < catalog.directories.size(); ++i) {
                const auto& entry = catalog.directories[i];
                if (::mkdirat(directory(entry.parent), entry.name.c_str(), 0700) != 0)
                    io_error("creating archive directory");
            }
        }
    }

    void read(std::span<Byte> bytes) {
        while (!bytes.empty()) {
            open_next();
            require(left);
            auto n = ::read(file.get(), bytes.data(), std::min<std::uint64_t>(bytes.size(), left));
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) io_error("reading archive member");
            if (!n) throw std::runtime_error("short read from archive member");
            advance(n);
            bytes = bytes.subspan(n);
        }
    }

    void write(View bytes) {
        while (!bytes.empty()) {
            open_next();
            require(left);
            auto n = std::min<std::uint64_t>(bytes.size(), left);
            write_all(file.get(), bytes.first(n));
            advance(n);
            bytes = bytes.subspan(n);
        }
    }

    void check_end() {
        open_next(); // Include trailing zero-length files and empty trees.
        require(!left && next == catalog.files.size());
    }
};

inline fs::path directory_path(fs::path path) {
    while (path.has_relative_path() && path.filename().empty()) path = path.parent_path();
    return path;
}

class StagingDirectory {
    // The CLI extracts a single tree. Give its owner access throughout the
    // operation so a restrictive inherited mask cannot prevent cleanup.
    struct PrivateMask {
        mode_t saved = ::umask(0077);
        ~PrivateMask() { ::umask(saved); }
    } mask;
    fs::path path;
    std::string temp;

public:
    explicit StagingDirectory(const fs::path& destination) : path(directory_path(destination)) {
        auto name = (path.parent_path() / ".shove.XXXXXX").string();
        if (!::mkdtemp(name.data())) io_error("creating temporary directory");
        temp = std::move(name);
    }

    StagingDirectory(const StagingDirectory&) = delete;
    StagingDirectory& operator=(const StagingDirectory&) = delete;

    ~StagingDirectory() {
        if (temp.empty()) return;
        std::error_code ignored;
        fs::remove_all(temp, ignored);
    }

    const char* name() const { return temp.c_str(); }

    void commit() {
#ifdef __APPLE__
        if (::renamex_np(temp.c_str(), path.c_str(), RENAME_EXCL) != 0)
            io_error("publishing directory");
#elif defined(__linux__) && defined(SYS_renameat2)
        constexpr unsigned no_replace = 1; // RENAME_NOREPLACE on Linux, also with musl.
        if (::syscall(SYS_renameat2, AT_FDCWD, temp.c_str(), AT_FDCWD, path.c_str(), no_replace) != 0)
            io_error("publishing directory");
#else
        if (::mkdir(path.c_str(), 0700) != 0) io_error("reserving output directory");
        if (::rename(temp.c_str(), path.c_str()) != 0) {
            int error = errno;
            ::rmdir(path.c_str());
            throw std::system_error(error, std::generic_category(), "publishing directory");
        }
#endif
        temp.clear();
    }
};

} // namespace shove::solid
