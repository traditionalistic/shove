#include "fast.hpp"

#include <random>

using namespace shove;

void check(bool ok) {
    if (!ok) throw std::runtime_error("codec round trip failed");
}

int main() {
    // All widths, including zero, the maximum residual and almost empty tables.
    ans::Encoder encoder(128, 3 * 65536);
    for (unsigned i = 0; i < 65536; ++i) {
        encoder.put(0, std::uint16_t(i));
        encoder.put(1 + i % 126, std::uint16_t(65535 - i));
        encoder.put(1, i < 65500 ? 0 : std::uint16_t(i));
    }
    Bytes stream;
    encoder.finish(stream);
    ans::Reader input{stream};
    ans::Decoder decoder(input, 128);
    for (unsigned i = 0; i < 65536; ++i) {
        check(decoder.get(0) == i);
        check(decoder.get(1 + i % 126) == 65535 - i);
        check(decoder.get(1) == (i < 65500 ? 0 : i));
    }
    decoder.finish();

    std::mt19937 random(77);
    Bytes data(75001);
    for (auto& b : data) b = Byte(random());
    for (unsigned filter : {0, 1, 2, 13, 512, 514, 728, 1024}) {
        auto transformed = data;
        fast::transform(transformed, filter, false);
        fast::transform(transformed, filter, true);
        check(transformed == data);
    }

    // Fill every slot, then find each rank, including zero and word boundaries.
    sorted::Queue queue{};
    for (unsigned i = 0; i < 256; ++i) check(sorted::push_front(queue, i, Byte(255 - i)) == i);
    for (unsigned i = 0; i < 256; ++i) check(sorted::push_front(queue, 256, Byte(i)) == i);

    // Exercise length extensions, an odd middle row and two full groups plus a tail.
    for (unsigned n : {1, 2, 255, 256, 65535, 65536, 65537, 131070, 131071, 41 * 65536 + 1}) {
        Bytes block(n);
        for (int pattern = 0; pattern < 3; ++pattern) {
            if (pattern)
                for (auto& b : block) b = Byte(pattern == 1 ? random() % 7 : random());
            check(sorted::decode(sorted::encode(block), n, 2) == block);
        }
    }

    // Include odd tails and wraparound in the signed 16-bit residual.
    for (unsigned n : {1, 17, 16383, 16384, 65537, 75001}) {
        auto values = View(data).first(n);
        auto restored = numeric::decode(numeric::encode(values), n);
        check(std::equal(restored.begin(), restored.end(), values.begin(), values.end()));
    }
}
