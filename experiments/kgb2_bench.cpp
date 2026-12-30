// Benchmark only. Build with the original PAQ7 model as described in DENSITY.md.
// For directory tests the benchmark supplies the same local list on both passes.
// Never open a path taken from a KGB file.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "paq7.inc"

namespace {

using U64 = std::uint64_t;
using Paths = std::vector<std::string>;
constexpr char signature[] = "K\0G\0B\0"
                             "2\0\0\7";
constexpr unsigned chunk_size = 8192;
constexpr U64 max_total = 0x7fffffff; // PAQ7 uses signed 32-bit positions.

void put(unsigned char* bytes, U64 value, unsigned width) {
    for (unsigned i = 0; i < width; ++i) bytes[i] = value >> (8 * i);
}

U64 get(const unsigned char* bytes, unsigned width) {
    U64 value = 0;
    while (width) value = (value << 8) | bytes[--width];
    return value;
}

U64 sum_bytes(const char* data, std::size_t n) {
    U64 sum = 0;
    for (std::size_t i = 0; i < n; ++i) sum += static_cast<unsigned char>(data[i]);
    return sum;
}

// Each entry has a 4-byte length, a Win32 _wfinddatai64_t and an 8-byte byte sum.
struct Record {
    unsigned char bytes[572]{};

    U64 size() const { return get(bytes + 36, 8); }
    U64 checksum() const { return get(bytes + 564, 8); }

    bool init(const std::string& name, U64 length, U64 sum) {
        if (name.empty() || name.size() > 259) return false;
        put(bytes, 560, 4);
        bytes[4] = 32; // Archive attribute, zero timestamps.
        put(bytes + 36, length, 8);
        for (unsigned i = 0; i < name.size(); ++i) {
            if (static_cast<unsigned char>(name[i]) > 127) return false;
            bytes[44 + 2 * i] = name[i] == '/' ? '\\' : name[i];
        }
        put(bytes + 564, sum, 8);
        return true;
    }

    std::string name() const {
        std::string path;
        for (unsigned i = 0; i < 260; ++i) {
            auto c = get(bytes + 44 + 2 * i, 2);
            if (!c) return path;
            if (c > 127) break;
            path += c == '\\' ? '/' : char(c);
        }
        return {};
    }
};

bool read_paths(const char* list, Paths& files) {
    std::ifstream in(list);
    std::string path;
    while (std::getline(in, path)) {
        if (path.empty() || path.size() > 259 || path.find_first_of("\\\r") != path.npos ||
            path.find('\0') != path.npos)
            return false;
        auto wrapped = "/" + path + "/";
        if (wrapped.find("//") != path.npos || wrapped.find("/./") != path.npos ||
            wrapped.find("/../") != path.npos)
            return false;
        files.push_back(path);
    }
    return in.eof() && !in.bad() && !files.empty() && files.size() <= 0xffffffffu;
}

template<class Visit>
bool read_file(const std::string& path, Visit visit) {
    FILE* src = std::fopen(path.c_str(), "rb");
    if (!src) return false;
    char data[chunk_size];
    U64 size = 0;
    while (auto n = std::fread(data, 1, chunk_size, src)) {
        size += n;
        if (size > max_total) break;
        visit(data, n);
    }
    bool ok = !std::ferror(src) && size <= max_total;
    return !std::fclose(src) && ok;
}

struct Member {
    const std::string* path;
    U64 size = 0, checksum = 0;
    unsigned mean = 0, deviation = 0;

    bool inspect(bool sort) {
        // Match MakeChecksumsAndSort, including the final empty read in the divisor.
        unsigned divisor = 1;
        bool ok = read_file(*path, [&](const char* data, unsigned n) {
            auto sum = sum_bytes(data, n);
            checksum += sum;
            size += n;
            if (!sort) return;
            int center = int(sum / n);
            unsigned squares = 0;
            for (unsigned i = 0; i < n; ++i) {
                int diff = static_cast<unsigned char>(data[i]) - center;
                squares += diff * diff;
            }
            mean += center;
            deviation += unsigned(std::sqrt(double(squares) / n));
            ++divisor;
        });
        mean = (mean / divisor) >> 3;
        deviation /= divisor;
        return ok;
    }
};

// KGB 2 inserts at the last midpoint it examined. A standard stable sort
// produces a different byte stream even for some lists of three files.
void insertion_pass(std::vector<Member>& members, unsigned Member::* key) {
    for (std::size_t i = 1; i < members.size(); ++i) {
        std::size_t first = 0, end = i + 1, pivot = 0;
        while (first < end) {
            pivot = (first + end - 1) / 2;
            if (members[i].*key < members[pivot].*key)
                end = pivot;
            else
                first = pivot + 1;
        }
        std::rotate(members.begin() + pivot, members.begin() + i, members.begin() + i + 1);
    }
}

bool encode(FILE* dst, int level, const Paths& files, char mode) {
    std::vector<Member> members;
    U64 total = 0;
    for (const auto& path : files) {
        members.push_back({&path});
        if (!members.back().inspect(mode == 't')) return false;
        total += members.back().size;
        if (total > max_total) return false;
    }
    if (!total) return false;
    // ct reproduces KGB's order. co replays an already ordered release manifest.
    if (mode == 't') {
        insertion_pass(members, &Member::deviation);
        insertion_pass(members, &Member::mean);
    }

    unsigned char prefix[15]{};
    std::memcpy(prefix, signature, 10);
    prefix[10] = level;
    put(prefix + 11, files.size(), 4);
    if (std::fwrite(prefix, sizeof(prefix), 1, dst) != 1) return false;
    for (const auto& member : members) {
        Record record;
        const auto& path = *member.path;
        auto name = mode ? path : path.substr(path.find_last_of('/') + 1);
        if (!record.init(name, member.size, member.checksum)) return false;
        if (std::fwrite(record.bytes, sizeof(record.bytes), 1, dst) != 1) return false;
    }

    // One PAQ7 stream across file boundaries. Flush only after the last file.
    setMode(level);
    auto compress = [&](char* data, unsigned n) { kgbcompress(dst, data, n); };
    for (const auto& member : members)
        if (!read_file(*member.path, compress)) return false;
    if (!e) return false;
    e->flush();
    return true;
}

bool restore(FILE* src, const std::string& path, const Record& record, bool tree) {
    if (tree) {
        for (auto i = path.find('/'); i != path.npos; i = path.find('/', i + 1))
            if (::mkdir(path.substr(0, i).c_str(), 0700) && errno != EEXIST) return false;
    }
    FILE* dst = std::fopen(path.c_str(), "wbx");
    if (!dst) return false;
    char data[chunk_size];
    U64 checksum = 0;
    U64 left = record.size();
    while (left) {
        unsigned n = left > chunk_size ? chunk_size : unsigned(left);
        kgbdecompress(src, data, n);
        if (std::fwrite(data, 1, n, dst) != n) break;
        checksum += sum_bytes(data, n);
        left -= n;
    }
    bool ok = !left && !std::ferror(dst) && checksum == record.checksum();
    return !std::fclose(dst) && ok;
}

bool decode(FILE* src, Paths& files, const char* directory) {
    unsigned char prefix[15];
    if (std::fread(prefix, sizeof(prefix), 1, src) != 1 || std::memcmp(prefix, signature, 10) ||
        prefix[10] > 9 || get(prefix + 11, 4) != files.size())
        return false;
    std::vector<Record> records(files.size());
    std::set<std::string> pending;
    if (directory) pending.insert(files.begin(), files.end());
    U64 total = 0;
    for (std::size_t i = 0; i < files.size(); ++i) {
        auto& r = records[i];
        if (std::fread(r.bytes, sizeof(r.bytes), 1, src) != 1 || get(r.bytes, 4) != 560 ||
            r.size() > max_total - total)
            return false;
        if (directory) {
            auto entry = pending.find(r.name());
            if (entry == pending.end()) return false;
            files[i] = *entry;
            pending.erase(entry);
        }
        total += r.size();
    }
    if (!total) return false;
    if (directory && (::mkdir(directory, 0700) || ::chdir(directory))) return false;
    setMode(prefix[10]);
    for (std::size_t i = 0; i < files.size(); ++i)
        if (!restore(src, files[i], records[i], directory != nullptr)) return false;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool packing = argc == 5 && (!std::strcmp(argv[1], "c") || !std::strcmp(argv[1], "ct") ||
                                 !std::strcmp(argv[1], "co"));
    bool unpacking =
        (argc == 4 && !std::strcmp(argv[1], "d")) || (argc == 5 && !std::strcmp(argv[1], "dt"));
    if (!packing && !unpacking) return 2;
    if (packing && (std::strlen(argv[2]) != 1 || argv[2][0] < '0' || argv[2][0] > '9')) return 2;
    char mode = argv[1][1];
    Paths files;
    if (mode) {
        if (!read_paths(argv[3], files)) return 1;
    } else {
        files.push_back(argv[3]);
    }
    FILE* archive = packing ? std::fopen(argv[4], "wbx") : std::fopen(argv[2], "rb");
    if (!archive) return 1;
    bool ok = packing ? encode(archive, argv[2][0] - '0', files, mode)
                      : decode(archive, files, mode ? argv[4] : nullptr);
    ok = ok && !std::ferror(archive);
    return !std::fclose(archive) && ok ? 0 : 1;
}
