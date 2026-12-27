// With no arguments, time the same fixed-point FIR on random 24-bit values.
// With an integer argument, write that many 12 MiB synthetic PCM blocks to stdout.
#include "halfband.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>

using namespace shove;
using Clock = std::chrono::steady_clock;

void generate(unsigned blocks) {
    std::mt19937 random(37);
    constexpr unsigned pairs = 1u << 20;
    Bytes even(6 * pairs), data(12 * pairs);
    for (unsigned k = 0; k < blocks; ++k) {
        int value[2]{}, slope[2]{};
        for (unsigned i = 0; i < 2 * pairs; ++i) {
            int& x = value[i & 1];
            int& d = slope[i & 1];
            d = d * 3 / 4 + int(random() % 60001) - 30000;
            x = x * 99 / 100 + d;
            for (int j = 0; j < 3; ++j) even[3 * i + j] = Byte(x >> (8 * j));
        }
        halfband::Predictor(even, 6).for_each([&](unsigned i, int predicted) {
            auto p = &data[12 * (i / 2) + 3 * (i & 1)];
            std::memcpy(p, &even[3 * i], 3);
            int x = predicted + int(random() % 5) - 2;
            for (int j = 0; j < 3; ++j) p[6 + j] = Byte(x >> (8 * j));
        });
        if (std::fwrite(data.data(), 1, data.size(), stdout) != data.size())
            throw std::runtime_error("write failed");
    }
}

void measure(unsigned n) {
    std::mt19937 random(827);
    Bytes bytes(n * 3);
    for (auto& b : bytes) b = Byte(random());
    std::vector<int> reference(n), result(n);
    halfband::Predictor predict(bytes, 6);
    for (unsigned i = 0; i < n; ++i) reference[i] = predict(i);
    auto timed = [&](auto work) {
        std::fill(result.begin(), result.end(), INT32_MIN);
        auto start = Clock::now();
        work();
        auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        if (reference != result) throw std::runtime_error("prediction mismatch");
        return ms;
    };
    auto cpu = [&](bool batched, unsigned workers) {
        return timed([&] {
            halfband::Predictor filter(bytes, 6);
            parallel::run(workers, [&](unsigned id) {
                unsigned begin = n * id / workers, end = n * (id + 1) / workers;
                if (batched) {
                    filter.for_each(begin, end, [&](unsigned i, int value) { result[i] = value; });
                } else {
                    for (unsigned i = begin; i < end; ++i) result[i] = filter(i);
                }
            });
        });
    };
    for (unsigned trial = 0; trial < 12; ++trial) {
        double one = cpu(false, 1), four = cpu(false, 4);
        double batch = cpu(true, 1), multi = cpu(true, 4);
        std::printf("%u,%u,%.4f,%.4f,%.4f,%.4f,", n, trial, one, four, batch, multi);
#if defined(SHOVE_METAL)
        double gpu = timed([&] {
            bool ok = halfband::metal(
                bytes, [] {},
                [&](std::span<const int> output) {
                    std::copy(output.begin(), output.end(), result.begin());
                });
            if (!ok) throw std::runtime_error("Metal unavailable");
        });
        std::printf("%.4f", gpu);
#endif
        std::putchar('\n');
    }
}

int main(int argc, char** argv) try {
    if (argc == 2) {
        auto n = std::stoul(argv[1]);
        if (!n || n > 1024) throw std::runtime_error("expected 1 to 1024 blocks");
        generate(unsigned(n));
        return std::fflush(stdout) != 0;
    }
    if (argc != 1) throw std::runtime_error("usage: halfband_bench [blocks]");
    std::puts("outputs,trial,point1_ms,point4_ms,batch1_ms,batch4_ms,metal_ms");
    measure(16384);
    measure(2u << 20);
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
