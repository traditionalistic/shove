#pragma once

#include "fields.hpp"
#include "lanes.hpp"
#include "repeats.hpp"

#include <atomic>

namespace shove::experimental {

using ans::require;

constexpr unsigned frame_size = 256u << 20;
constexpr Byte frame = 6;

inline Block pack_part(Bytes data, parallel::Budget budget, unsigned prefix = 0) {
    // Removing a second revision can leave a short, repetitive edit log
    // after an incompressible original. Index just those edits and reuse
    // the normal copy stream, with one literal run for the original.
    if (prefix >= data.size() * 3 / 4 && prefix + 64 <= data.size() &&
        noisy(View(data).first(prefix)) && !fast::repeated(View(data).first(prefix))) {
        auto edits = copy_encode(View(data).subspan(prefix));
        if (!edits.empty() && edits.size() * 2 < data.size() - prefix) {
            Bytes header;
            write_int(header, 2 * (prefix - 1));
            data.resize(prefix);
            data.insert(data.begin(), header.begin(), header.end());
            data.insert(data.end(), edits.begin(), edits.end());
            return {copies, std::move(data)};
        }
    }
    auto layout = lanes::choose(data);
    if (layout.mode) {
        auto body = layout.encode(data, budget);
        if (body.size() < data.size()) return {layout.mode, std::move(body)};
    }
    return fields::pack(std::move(data), budget.cpu);
}

inline Bytes unpack_part(Block block, unsigned size, parallel::Budget budget) {
    switch (block.mode) {
    case lanes::rotated: return lanes::decode_words(block.data, size);
    case lanes::wide_pcm: return lanes::decode_pcm(block.data, size);
    case lanes::split_pcm: return lanes::decode_split(block.data, size, budget);
    case lanes::color: return lanes::decode_color(block.data, size);
    default: return fields::unpack(std::move(block), size, budget.cpu);
    }
}

// Only the bytes left after removing copies are split into BWT blocks.
struct Parts {
    unsigned size;
    unsigned count = 1 + (size - 1) / sorted::block_size;
    unsigned step = ((size + count - 1) / count + 3) & ~3u;
    unsigned length(unsigned i) const { return std::min(step, size - i * step); }

    template<class Process>
    void run(parallel::Budget budget, Process process) const {
        unsigned workers = std::clamp(budget.cpu, 1u, std::min(count, parallel::blocks));
        budget.cpu = std::max(1u, budget.cpu / workers);
        std::atomic<unsigned> next{0};
        parallel::run(workers, [&](unsigned) {
            for (auto i = next++; i < count; i = next++) process(i, budget);
        });
    }
};

inline Block pack(Bytes data, parallel::Budget budget, std::vector<repeats::Match> matches) {
    require(data.size() <= frame_size);
    unsigned size = data.size();
    auto [commands, prefix] = repeats::strip(data, std::move(matches));
    if (commands.empty() && size <= sorted::block_size) return pack_part(std::move(data), budget);

    Parts parts{unsigned(data.size())};
    std::vector<Block> blocks(parts.count);
    parts.run(budget, [&](unsigned i, parallel::Budget part) {
        auto pos = i * parts.step;
        auto first = data.begin() + pos;
        blocks[i] = pack_part(Bytes(first, first + parts.length(i)), part, prefix > pos ? prefix - pos : 0);
    });

    Bytes header;
    write_int(header, parts.size);
    if (!commands.empty()) {
        write_int(header, commands.size());
        header.insert(header.end(), commands.begin(), commands.end());
    }
    for (auto& b : blocks) {
        header.push_back(b.mode);
        write_int(header, b.data.size());
    }
    auto stored = header.size();
    for (auto& b : blocks) stored += b.data.size();
    if (stored >= size) {
        require(commands.empty());
        return {raw, std::move(data)};
    }
    data.clear();
    data.insert(data.end(), header.begin(), header.end());
    for (auto& b : blocks) data.insert(data.end(), b.data.begin(), b.data.end());
    return {frame, std::move(data)};
}

inline Block pack(Bytes data, parallel::Budget budget) {
    auto matches = repeats::select(data);
    return pack(std::move(data), budget, std::move(matches));
}

// Commands and raw literals borrow the packed block. Transformed literals
// live in decoded. Keep the packed block alive through the copy pass.
struct DecodedFrame {
    View commands, stored;
    Bytes decoded;

    View literals() const { return decoded.empty() ? stored : View(decoded); }
};

inline DecodedFrame unpack_frame(View in, unsigned size, parallel::Budget budget) {
    require(size && size <= frame_size);
    auto n = read_int(in);
    require(n && n <= size);
    View commands;
    if (n < size) {
        auto count = read_int(in);
        require(count && count <= in.size() && count < size - n);
        commands = in.first(count);
        in = in.subspan(count);
    }
    Parts parts{unsigned(n)};
    // Keep offsets into the frame so a large raw part goes straight to its destination.
    struct Part {
        Byte mode;
        unsigned offset, length;
    };
    std::vector<Part> blocks;
    unsigned total = 0;
    for (unsigned i = 0; i < parts.count; ++i) {
        require(!in.empty());
        auto mode = in.front();
        in = in.subspan(1);
        auto stored = read_int(in);
        require(stored && stored + total <= in.size());
        require(mode == raw ? stored == parts.length(i) : stored < parts.length(i));
        blocks.push_back({mode, total, unsigned(stored)});
        total += stored;
    }
    require(total == in.size());
    // All raw parts already form the literal stream in the input.
    if (total == n && !commands.empty()) return {commands, in, {}};
    Bytes literals(parts.size);
    parts.run(budget, [&](unsigned i, parallel::Budget part) {
        auto [mode, offset, length] = blocks[i];
        auto src = in.subspan(offset, length);
        auto dst = std::span<Byte>(literals).subspan(i * parts.step, parts.length(i));
        if (mode == raw) std::copy(src.begin(), src.end(), dst.begin());
        else if (mode == copies) copy_decode(src, dst);
        else {
            auto bytes = unpack_part({mode, Bytes(src.begin(), src.end())}, parts.length(i), part);
            std::copy(bytes.begin(), bytes.end(), dst.begin());
        }
    });
    return {commands, {}, std::move(literals)};
}

inline Bytes unpack(Block block, unsigned size, parallel::Budget budget) {
    require(size && size <= frame_size);
    if (block.mode == raw) {
        require(block.data.size() == size);
        return std::move(block.data);
    }
    if (block.mode != frame) {
        require(size <= sorted::block_size);
        return unpack_part(std::move(block), size, budget);
    }
    auto parsed = unpack_frame(block.data, size, budget);
    if (parsed.commands.empty()) return std::move(parsed.decoded);
    return repeats::restore(parsed.literals(), parsed.commands, size);
}

} // namespace shove::experimental
