#include "archive.hpp"

#include <atomic>
#include <deque>
#include <future>
#include <iostream>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>

namespace shove {

// Probe the same 32 KiB of each MiB. Keep a whole MiB every 32 MiB
// in the index so that even a misaligned second copy can hit it.
bool wide_window(Input& input) {
    constexpr unsigned step = 1u << 20, slice = step / 32, group = 32;
    constexpr unsigned limit = experimental::frame_size / step;
    auto chunks = input.size / step;
    unsigned count = std::min<std::uint64_t>(chunks, limit);
    unsigned probes = count * slice;
    Bytes sample(probes + ((count + group - 1) / group) * (step - slice));
    auto extra = std::span<Byte>(sample).subspan(probes);
    for (unsigned i = 0; i < count; ++i) {
        auto pos = i + (chunks - count) * (i / group) / (limit / group - 1);
        input.seek(pos * step);
        input.read(std::span<Byte>(sample).subspan(i * slice, slice));
        if (i % group == 0) {
            input.read(extra.first(step - slice));
            extra = extra.subspan(step - slice);
        }
    }
    input.seek(0);
    return repeats::scattered(sample, probes);
}

// The producer never changes a published prefix. Hashing and temporary
// output may trail it independently, even when a copy overlaps its source.
void write_repeated(Output& output, Digest& content, const experimental::DecodedFrame& frame,
                    unsigned size) {
    auto buffer = std::make_unique_for_overwrite<Byte[]>(size);
    std::atomic<unsigned> ready{0};
    auto publish = [&](unsigned pos) {
        ready.store(pos);
        ready.notify_all();
    };
    auto restore = std::async(std::launch::async, [&] {
        try {
            repeats::restore_to(frame.literals(), frame.commands, {buffer.get(), size}, publish);
            publish(size);
        } catch (...) {
            // Wake both consumers on malformed input. get() rethrows below.
            publish(UINT32_MAX);
            throw;
        }
    });
    auto receive = [&](auto consume) {
        unsigned sent = 0;
        while (sent < size) {
            ready.wait(sent);
            auto pos = ready.load();
            if (pos == UINT32_MAX) return;
            consume(View(buffer.get() + sent, pos - sent));
            sent = pos;
        }
    };
    auto writing =
        std::async(std::launch::async, [&] { receive([&](View part) { output.write(part); }); });
    receive([&](View part) { content.update(part); });
    restore.get();
    writing.get();
}

struct Workers {
    unsigned blocks;
    parallel::Budget per_block;
};

Workers plan_workers(const Archive& archive, unsigned cpus) {
    unsigned limit = 2;
    if (archive.format == shv2) limit = 4;
    if (archive.format == shx1) limit = 12;
    auto budget = std::min(cpus, limit);
    auto max_blocks = std::min(budget, parallel::blocks);

    // A wide frame already distributes its parts among all workers.
    unsigned blocks =
        archive.wide ? 1 : std::clamp<std::uint64_t>(archive.block_count(), 1, max_blocks);
    auto per_block = archive.wide ? budget : std::min(parallel::limit, budget / blocks);
    // Metal startup only pays off for long inputs. Each block still checks for PCM24.
    constexpr auto gpu_threshold = 32 * sorted::block_size;
    return {blocks, {per_block, archive.size >= gpu_threshold}};
}

// Transforms may finish out of order. Only the caller writes to the stream.
template<class Write>
class BlockQueue {
    unsigned limit;
    Write write;
    std::deque<std::future<Block>> pending;

    Block pop() {
        auto block = pending.front().get();
        pending.pop_front();
        return block;
    }

public:
    BlockQueue(unsigned workers, Write write) : limit(workers), write(std::move(write)) {}

    void submit(auto job) {
        if (limit == 1) return write(job());
        // Start the next transform before writing the completed block.
        std::optional<Block> ready;
        if (pending.size() == limit) ready = pop();
        pending.push_back(std::async(std::launch::async, std::move(job)));
        if (ready) write(*ready);
    }

    void finish() {
        while (!pending.empty()) write(pop());
    }
};

Block encode(Magic format, Bytes data, View prior, parallel::Budget budget) {
    if (format == shx1) return experimental::pack(std::move(data), budget);
    if (format == shv2) return fast::pack(std::move(data), budget.cpu);
    return pack_block(std::move(data), prior, budget.cpu);
}

Bytes decode(Magic format, Block block, unsigned size, Bytes prior, parallel::Budget budget) {
    if (format == shx1) return experimental::unpack(std::move(block), size, budget);
    if (format == shv2) return fast::unpack(std::move(block), size, budget.cpu);
    return unpack_block(std::move(block), size, std::move(prior));
}

void write_decoded(Output& output, Digest& content, View data, bool parallel) {
    if (parallel && data.size() >= 1u << 20) {
        auto writing = std::async(std::launch::async, [&] { output.write(data); });
        content.update(data);
        return writing.get();
    }
    content.update(data);
    output.write(data);
}

class Reference {
    Input* file;
    std::uint64_t remaining;
    Digest digest;

public:
    explicit Reference(Input* base) : file(base), remaining(base ? base->size : 0) {}

    Bytes read(unsigned width) {
        Bytes bytes(std::min<std::uint64_t>(remaining, width));
        if (remaining) {
            file->read(bytes);
            digest.update(bytes);
            remaining -= bytes.size();
        }
        return bytes;
    }

    Hash finish() {
        // A shorter target still requires the digest of the entire base.
        while (remaining) read(Archive::patch_block_size);
        file->check_end();
        return digest.finish();
    }
};

void convert(const Archive& archive, bool packing, Input& input, Input* base, Output& output) {
    auto cpus = std::max(1u, std::thread::hardware_concurrency());
    auto [workers, budget] = plan_workers(archive, cpus);
    Digest content;
    Reference reference(base);
    BlockQueue queue(workers, [&](const Block& block) {
        if (packing)
            write_block(output, block);
        else
            write_decoded(output, content, block.data, archive.accelerated() && cpus > 1);
    });

    auto width = archive.block_size();
    auto remaining = archive.size;
    while (remaining) {
        unsigned size = std::min<std::uint64_t>(remaining, width);
        remaining -= size;
        auto prior = reference.read(width);
        auto format = archive.format;
        if (packing) {
            Bytes data(size);
            input.read(data);
            if (archive.wide && cpus > 1) {
                // Both passes must finish before the encoder takes ownership of data.
                auto matches = std::async(std::launch::async, repeats::select, View(data));
                content.update(data);
                auto selected = matches.get();
                write_block(output, experimental::pack(std::move(data), budget, std::move(selected)));
                continue;
            }
            content.update(data);
            queue.submit([data = std::move(data), prior = std::move(prior), format, budget]() mutable {
                return encode(format, std::move(data), prior, budget);
            });
        } else {
            auto block = read_block(input, size);
            if (archive.wide && cpus >= 3 && block.mode == experimental::frame) {
                auto frame = experimental::unpack_frame(block.data, size, budget);
                if (frame.commands.empty())
                    write_decoded(output, content, frame.decoded, true);
                else
                    write_repeated(output, content, frame, size);
                continue;
            }
            queue.submit(
                [block = std::move(block), prior = std::move(prior), size, format, budget]() mutable {
                    auto bytes = decode(format, std::move(block), size, std::move(prior), budget);
                    return Block{raw, std::move(bytes)};
                });
        }
    }
    queue.finish();

    if (base) {
        if (packing)
            output.write(reference.finish());
        else
            check_digest(input, reference.finish(), "wrong base content");
    }
    if (packing)
        output.write(content.finish());
    else
        check_digest(input, content.finish(), "file checksum mismatch");
    input.check_end();
}

struct Options {
    bool packing = false;
    Magic format = shv1;
    Password password = Password::none;
    const char* base = nullptr;
    const char* input = nullptr;
    const char* output = nullptr;
};

std::optional<Options> parse_options(std::span<char*> args) {
    if (args.empty()) return std::nullopt;
    std::string_view command = args.front();
    args = args.subspan(1);
    Options options;
    if (command == "pack")
        options.packing = true;
    else if (command == "diff" || command == "apply") {
        options.packing = command == "diff";
        options.format = shd1;
    } else if (command != "unpack") {
        return std::nullopt;
    }

    while (!args.empty()) {
        std::string_view flag = args.front();
        if (!flag.starts_with('-')) break;
        args = args.subspan(1);
        if (flag == "--") break;
        if (flag == "--fast" || flag == "--experimental") {
            if (command != "pack" || options.format != shv1) return std::nullopt;
            options.format = flag == "--fast" ? shv2 : shx1;
        } else if (flag == "-p" || flag == "--password" || flag == "--password-stdin") {
            if (options.password != Password::none) return std::nullopt;
            options.password = flag == "--password-stdin" ? Password::stdin_line : Password::prompt;
        } else {
            return std::nullopt;
        }
    }

    if (options.format == shd1) {
        if (args.size() != 3) return std::nullopt;
        options.base = args.front();
        args = args.subspan(1);
    }
    if (args.size() != 2) return std::nullopt;
    options.input = args[0];
    options.output = args[1];
    return options;
}

void usage(std::ostream& out) {
#ifdef SHOVE_PASSWORDS
    constexpr auto flags = " [-p|--password-stdin]";
    constexpr auto details = "  -p, --password    prompt privately (automatic for encrypted input)\n"
                             "  --password-stdin  read one password line from redirected stdin\n"
                             "  Either option requires encrypted input for unpack and apply.\n";
#else
    constexpr auto flags = "";
    constexpr auto details = "  Password protection unavailable in this build.\n";
#endif
    out << "usage: shove pack [--fast|--experimental]" << flags << " [--] INPUT ARCHIVE\n"
        << "       shove unpack" << flags << " [--] ARCHIVE OUTPUT\n"
        << "       shove diff" << flags << " [--] BASE NEW PATCH\n"
        << "       shove apply" << flags << " [--] BASE PATCH OUTPUT\n"
        << "       shove -h | --help\n\n"
        << "  --fast            use fast compression (SHV2)\n"
        << "  --experimental    use experimental compression (SHX1)\n"
        << details << "  --                end options before a path starting with '-'\n\n"
        << "The output path must be unused.\n"
        << "See shove(1) for examples and shove(5) for file formats.\n";
}

void run(const Options& options) {
    std::optional<Input> base;
    if (options.base) base.emplace(options.base);
    Input input(options.input);
    Output output(options.output);
    auto reference = base ? &*base : nullptr;
    Archive archive{options.format, input.size};
    if (options.packing) {
        output.open(options.password);
        if (archive.has_window_flag()) archive.wide = wide_window(input);
        write_header(output, archive, reference);
    } else {
        archive = read_header(input, options.password, reference);
        output.open();
    }
    convert(archive, options.packing, input, reference, output);
    output.commit();
}

} // namespace shove

int main(int argc, char** argv) try {
    auto args = std::span(argv, argc).subspan(1);
    if (args.size() == 1 &&
        (std::string_view(args[0]) == "--help" || std::string_view(args[0]) == "-h")) {
        shove::usage(std::cout);
        return 0;
    }
    auto options = shove::parse_options(args);
    if (!options) {
        shove::usage(std::cerr);
        return 2;
    }
    shove::run(*options);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "shove: " << error.what() << '\n';
    return 1;
}
