// Compare spatial prediction with reversible temporal filters on packed RGB.
#include "lanes.hpp"

#include <fstream>
#include <iostream>

using namespace shove;
using ans::require;

constexpr int tile = 32;

// One byte per tile. Zero skips the reference, 1..225 select a displacement in [-7,7]^2.
Bytes motion_vectors(View src, View ref, int width, int height) {
    Bytes vectors;
    for (int y = 0; y < height; y += tile) {
        for (int x = 0; x < width; x += tile) {
            int w = std::min(tile, width - x), h = std::min(tile, height - y);
            int dx = 0, dy = 0, best = INT32_MAX;
            auto test = [&](int u, int v) {
                if (x + u < 0 || y + v < 0 || x + w + u > width || y + h + v > height) return;
                int cost = 0;
                for (int j = 0; j < h; j += 4) {
                    for (int i = 0; i < w; i += 4) {
                        int pos = 3 * ((y + j) * width + x + i) + 1;
                        cost += std::abs(int(src[pos]) - ref[pos + 3 * (v * width + u)]);
                    }
                }
                if (cost < best) {
                    best = cost;
                    dx = u;
                    dy = v;
                }
            };
            test(0, 0);
            for (int step : {4, 2, 1}) {
                int center_x = dx, center_y = dy;
                for (int i : {-step, 0, step}) {
                    for (int j : {-step, 0, step}) {
                        if (i || j) test(center_x + i, center_y + j);
                    }
                }
            }
            int samples = ((w + 3) / 4) * ((h + 3) / 4);
            vectors.push_back(best < 10 * samples ? 1 + (dy + 7) * 15 + dx + 7 : 0);
        }
    }
    return vectors;
}

void filter(Bytes& data, View ref, int width, int height, int shift, View vectors, bool inverse) {
    int cols = (width + tile - 1) / tile;
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; x += tile) {
            int id = vectors.empty() ? 112 : int(vectors[y / tile * cols + x / tile]) - 1;
            if (id < 0) continue;
            int diff = 3 * ((id / 15 - 7) * width + id % 15 - 7);
            int start = 3 * (y * width + x), end = start + 3 * std::min(tile, width - x);
            require(id < 225 && start + diff >= 0 && end + diff <= int(data.size()));
            for (int i = start; i < end; ++i) {
                int p = (int(ref[i + diff]) - 128) >> shift;
                data[i] = Byte(inverse ? data[i] + p : data[i] - p);
            }
        }
    }
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("usage: temporal WIDTH HEIGHT frames.rgb");
    int w = std::stoi(argv[1]), h = std::stoi(argv[2]);
    require(w > 0 && w <= int(lanes::max_width) && h > 0 && 3ull * w * h <= sorted::block_size);
    std::ifstream input(argv[3], std::ios::binary);
    if (!input) throw std::runtime_error("cannot open RGB input");
    Bytes frame(3 * w * h), previous(frame.size());
    std::cout << "frame,spatial,subtract,half,quarter,motion,motion_half\n";
    unsigned i = 0;
    for (; input.peek() != EOF; ++i) {
        if (!input.read(reinterpret_cast<char*>(frame.data()), frame.size()))
            throw std::runtime_error("short RGB frame");
        auto motion = i ? motion_vectors(frame, previous, w, h) : Bytes{};
        std::cout << i;
        for (int mode = 0; mode < 6; ++mode) {
            auto data = frame;
            View side = mode >= 4 ? View(motion) : View{};
            int shift = mode >= 4 ? mode - 4 : mode - 1;
            if (mode && i) filter(data, previous, w, h, shift, side, false);
            auto encoded = lanes::encode_color(data, 0, w);
            auto restored = lanes::decode_color(encoded, data.size());
            if (mode && i) filter(restored, previous, w, h, shift, side, true);
            require(restored == frame);
            std::cout << ',' << encoded.size() + side.size();
        }
        std::cout << std::endl;
        previous.swap(frame);
    }
    require(i && !input.bad());
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
