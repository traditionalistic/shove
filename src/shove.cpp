#include "solid.hpp"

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
void write_repeated(auto& output, Digest& content, const experimental::DecodedFrame& frame,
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
    // Keep at most one 128 MiB input alive while its models compete.
    constexpr auto gpu_threshold = 32 * sorted::block_size;
    if (adaptive_format(archive.format))
        return {1, {std::min(cpus, parallel::limit), archive.size >= gpu_threshold}};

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

Block encode(Magic format, Bytes data, View prior, parallel::Budget budget, adaptive::Search search) {
    if (adaptive_format(format)) return adaptive::pack(std::move(data), budget, search);
    if (format == shx1) return experimental::pack(std::move(data), budget);
    if (format == shv2) return fast::pack(std::move(data), budget.cpu);
    return pack_block(std::move(data), prior, budget.cpu);
}

Bytes decode(Magic format, Block block, unsigned size, Bytes prior, parallel::Budget budget) {
    if (adaptive_format(format))
        return adaptive::unpack(std::move(block), size, budget, format == shv4);
    if (format == shx1) return experimental::unpack(std::move(block), size, budget);
    if (format == shv2) return fast::unpack(std::move(block), size, budget.cpu);
    return unpack_block(std::move(block), size, std::move(prior));
}

void write_decoded(auto& output, Digest& content, View data, bool parallel) {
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

template<bool packing>
void convert(const Archive& archive, auto& input, Input* base, auto& output, Digest& content,
             adaptive::Search search = adaptive::Search::probe) {
    auto cpus = std::max(1u, std::thread::hardware_concurrency());
    auto [workers, budget] = plan_workers(archive, cpus);
    Reference reference(base);
    BlockQueue queue(workers, [&](const Block& block) {
        if constexpr (packing)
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
        if constexpr (packing) {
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
            queue.submit(
                [data = std::move(data), prior = std::move(prior), format, budget, search]() mutable {
                    return encode(format, std::move(data), prior, budget, search);
                });
        } else {
            auto block = read_block(input, size);
            bool frame_mode = (archive.wide && block.mode == experimental::frame) ||
                              (adaptive_format(format) &&
                               block.mode == (adaptive::experimental_flag | experimental::frame));
            if (frame_mode && cpus >= 3) {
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
        if constexpr (packing)
            output.write(reference.finish());
        else
            check_digest(input, reference.finish(), "wrong base content");
    }
    if constexpr (packing)
        output.write(content.finish());
    else
        check_digest(input, content.finish(), "file checksum mismatch");
    input.check_end();
}

struct Options {
    bool packing = false;
    Magic format = shv1;
    adaptive::Search search = adaptive::Search::probe;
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
        if (flag == "--fast" || flag == "--experimental" || flag == "--auto" || flag == "--max" ||
            flag == "--ultra") {
            if (command != "pack" || options.format != shv1) return std::nullopt;
            if (flag == "--fast")
                options.format = shv2;
            else if (flag == "--experimental")
                options.format = shx1;
            else if (flag == "--ultra") {
                options.format = shv4;
                options.search = adaptive::Search::ultra;
            } else {
                options.format = shv3;
                if (flag == "--max") options.search = adaptive::Search::full;
            }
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
    out << "usage: shove pack [--auto|--max|--ultra|--fast|--experimental]" << flags
        << " [--] INPUT ARCHIVE\n"
        << "       shove unpack" << flags << " [--] ARCHIVE OUTPUT\n"
        << "       shove diff" << flags << " [--] BASE NEW PATCH\n"
        << "       shove apply" << flags << " [--] BASE PATCH OUTPUT\n"
        << "       shove -h | --help | --version\n\n"
        << "  --auto            choose a codec by sampling each large block (SHV3)\n"
        << "  --max             compare full compressed blocks (SHV3)\n"
        << "  --ultra           also try a neural mixer and TAR/BMP filters (SHV4)\n"
        << "  --fast            use fast compression (SHV2)\n"
        << "  --experimental    use experimental compression (SHX1)\n"
        << details << "  --                end options before a path starting with '-'\n\n"
        << "Pack a directory as one solid stream (SHS1). Unpack restores it to a new directory.\n"
        << "The output path must be unused.\n"
        << "See shove(1) for examples and shove(5) for file formats.\n";
}

void pack_directory(const Options& options, Output& output) {
    solid::Descriptor root;
    root.reset(::open(solid::directory_path(options.input).c_str(), solid::directory_flags));
    auto catalog = solid::Catalog::scan(root.get());
    Archive archive{options.format, catalog.size};
    archive.solid = true;
    archive.wide = archive.has_window_flag();
    catalog.order_files(archive.block_count() > 1);
    Digest content;
    output.open(options.password);
    write_header(output, archive, nullptr);
    solid::write_catalog(output, content, catalog);
    solid::Files<true> files(catalog, root.get());
    convert<true>(archive, files, nullptr, output, content, options.search);
    output.commit();
}

void unpack_directory(const Archive& archive, Input& input, const char* destination) {
    Digest content;
    auto catalog = solid::read_catalog(input, content, archive.size);
    solid::StagingDirectory stage(destination);
    solid::Descriptor root;
    root.reset(::open(stage.name(), solid::directory_flags));
    solid::Files<false> files(catalog, root.get());
    convert<false>(archive, input, nullptr, files, content);
    files.check_end();
    stage.commit();
}

void run(const Options& options) {
    Output output(options.output);
    if (std::filesystem::is_directory(options.input)) {
        if (options.packing && !options.base) return pack_directory(options, output);
        throw std::runtime_error("expected a file as input");
    }

    std::optional<Input> base;
    if (options.base && std::filesystem::is_directory(options.base))
        throw std::runtime_error("expected a file as base");
    if (options.base) base.emplace(options.base);
    Input input(options.input);
    auto reference = base ? &*base : nullptr;
    Digest content;
    if (options.packing) {
        Archive archive{options.format, input.size};
        output.open(options.password);
        if (archive.has_window_flag()) archive.wide = wide_window(input);
        write_header(output, archive, reference);
        convert<true>(archive, input, reference, output, content, options.search);
    } else {
        auto archive = read_header(input, options.password, reference);
        if (archive.solid) return unpack_directory(archive, input, options.output);
        output.open();
        convert<false>(archive, input, reference, output, content);
    }
    output.commit();
}

} // namespace shove

int main(int argc, char** argv) try {
    auto args = std::span(argv, argc).subspan(1);
    if (args.size() == 1) {
        std::string_view flag = args.front();
        if (flag == "--version") {
            std::cout << "shove " << SHOVE_VERSION << '\n';
            return 0;
        }
        if (flag == "--help" || flag == "-h") {
            shove::usage(std::cout);
            return 0;
        }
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
