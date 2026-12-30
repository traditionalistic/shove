#pragma once

#include "lanes.hpp"
#include "neural.hpp"

#include <unordered_map>

namespace shove::bmp {

struct Image {
    unsigned size, offset, width, height, channels, stride;

    unsigned end() const { return offset + height * stride; }
    unsigned padding() const { return stride - width * channels; }

    void save_metadata(View data, Bytes& out) const {
        out.insert(out.end(), data.begin(), data.begin() + offset);
        out.insert(out.end(), data.begin() + end(), data.begin() + size);
    }

    void restore_metadata(View& data, std::span<Byte> out) const {
        auto tail = size - end();
        ans::require(offset + tail <= data.size());
        std::copy_n(data.begin(), offset, out.begin());
        std::copy_n(data.begin() + offset, tail, out.begin() + end());
        data = data.subspan(offset + tail);
    }

    static Image parse(View data, unsigned remaining) {
        if (data.size() < 54 || data[0] != 'B' || data[1] != 'M') return {};
        auto field = [&](unsigned i) { return std::uint32_t(word(data.data() + i)); };
        unsigned size = field(2), offset = field(10), dib = field(14);
        if (size > remaining || offset > size || dib < 40 || dib > size || offset < 14 + dib) return {};
        unsigned width = field(18), height = field(22);
        if (height >> 31) height = 0u - height;
        unsigned bits = field(26) >> 16;
        if (!width || width > 65536 || !height || (field(26) & 65535) != 1 || field(30) != 0 ||
            (bits != 8 && bits != 24 && bits != 32))
            return {};
        unsigned channels = bits / 8;
        unsigned stride = (width * channels + 3) & ~3u;
        if (height > (size - offset) / stride) return {};
        return {size, offset, width, height, channels, stride};
    }
};

constexpr unsigned contexts = 81;

// In stored row order, code the green (or palette) value, the two differences
// from green, and the optional fourth byte. Padding can contain arbitrary bytes.
template<class Coder>
inline void pixels(auto data, const Image& image, Coder& coder, bool smooth) {
    constexpr bool encoding = std::is_same_v<Coder, ans::Encoder>;
    struct Pixel {
        int value[4]{};
        int error[4]{};
    };
    std::vector<Pixel> row(image.width);
    int weights[3] = {0, 0, 24576};
    unsigned green = image.channels == 1 ? 0 : 1;
    for (unsigned y = 0; y < image.height; ++y) {
        auto line = data.subspan(image.offset + y * image.stride, image.stride);
        Pixel left = row[0], diag = left;
        for (unsigned x = 0; x < image.width; ++x) {
            auto* p = line.data() + x * image.channels;
            auto& top = row[x];
            Pixel current;
            auto& v = current.value;
            if constexpr (encoding) {
                v[0] = p[green];
                if (image.channels > 1) {
                    v[1] = std::int8_t(p[0] - v[0]);
                    v[2] = std::int8_t(p[2] - v[0]);
                }
                if (image.channels == 4) v[3] = p[3];
            }
            unsigned scale = 0;
            for (unsigned j = 0; j < image.channels; ++j) {
                int a = left.value[j], b = top.value[j], c = diag.value[j];
                bool color = j == 1 || j == 2;
                if (color) {
                    a = c + std::int8_t(a - c);
                    b = c + std::int8_t(b - c);
                }
                int prediction = std::clamp(a + b - c, std::min(a, b), std::max(a, b));
                if (smooth) {
                    int d = row[std::min(x + 1, image.width - 1)].value[j];
                    if (color) d = c + std::int8_t(d - c);
                    int mean = (a + b + 1) >> 1;
                    int gradient = mean + ((d - c + 2) >> 2);
                    prediction = (prediction + 2 * mean + gradient + 2) >> 2;
                }
                if (color) {
                    int correction = weights[j - 1] * current.error[0];
                    if (j == 2) correction += weights[2] * current.error[1];
                    prediction += (correction + 32768) >> 16;
                }
                unsigned activity = std::abs(a - c) + std::abs(b - c) + std::abs(left.error[j]) +
                                    std::abs(top.error[j]);
                unsigned edge = std::min(9u, unsigned(std::bit_width(activity)));
                unsigned context = edge + (color ? 10 + 10 * scale : j == 3 ? 70 : 0);
                unsigned residual;
                if constexpr (encoding) {
                    residual = lanes::fold(v[j] - prediction);
                    coder.put(context, residual);
                } else {
                    residual = coder.get(context);
                    int value = prediction + lanes::unfold(residual);
                    v[j] = color ? int(std::int8_t(value)) : int(Byte(value));
                }
                current.error[j] = std::int8_t(v[j] - prediction);
                if (smooth && color) {
                    // Learn how much of a channel error carries into the next channel.
                    auto adjust = [&](int& weight, int prior) {
                        auto change =
                            std::clamp(current.error[j], -16, 16) * std::clamp(prior, -16, 16);
                        weight = std::clamp(weight + (change >> 1), -65536, 65536);
                    };
                    adjust(weights[j - 1], current.error[0]);
                    if (j == 2) adjust(weights[2], current.error[1]);
                }
                scale = std::min(5u, unsigned(std::bit_width(residual)));
            }
            if constexpr (!encoding) {
                p[green] = Byte(v[0]);
                if (image.channels > 1) {
                    p[0] = Byte(v[0] + v[1]);
                    p[2] = Byte(v[0] + v[2]);
                }
                if (image.channels == 4) p[3] = Byte(v[3]);
            }
            diag = top;
            top = left = current;
        }
        for (auto& byte : line.subspan(image.width * image.channels)) {
            if constexpr (encoding) {
                coder.put(80, byte);
            } else {
                auto value = coder.get(80);
                ans::require(value < 256);
                byte = Byte(value);
            }
        }
    }
}

inline Bytes encode(View data, bool smooth) {
    Bytes out{Byte(smooth)};
    ans::Encoder coder(contexts, data.size());
    while (!data.empty()) {
        auto image = Image::parse(data, data.size());
        if (!image.size) return {};
        image.save_metadata(data, out);
        pixels(data, image, coder, smooth);
        data = data.subspan(image.size);
    }
    coder.finish(out);
    return out;
}

constexpr Byte indexed = 2, separate = 3;
constexpr unsigned min_segment = 4096;

// True-color BMPs can still contain only a few colors. The first occurrence
// of each pixel value fixes its index, independent of the hash table layout.
inline Bytes try_palette(View data, const Image& image, Bytes best) {
    if (image.channels == 1 || image.width * image.height < 1024) return best;
    std::unordered_map<unsigned, Byte> palette;
    Bytes colors, indices;
    indices.reserve((image.width + image.padding()) * image.height);
    for (unsigned y = 0; y < image.height; ++y) {
        auto row = data.subspan(image.offset + y * image.stride, image.stride);
        for (unsigned x = 0; x < image.width; ++x) {
            auto pixel = row.first(image.channels);
            unsigned color = 0;
            for (auto v : pixel) color = color * 256 + v;
            auto [entry, added] = palette.try_emplace(color, Byte(palette.size()));
            if (added) {
                if (palette.size() > 256) return best;
                colors.insert(colors.end(), pixel.begin(), pixel.end());
            }
            indices.push_back(entry->second);
            row = row.subspan(image.channels);
        }
        indices.insert(indices.end(), row.begin(), row.end());
    }
    Bytes out{indexed};
    image.save_metadata(data, out);
    out.push_back(Byte(palette.size() - 1));
    out.insert(out.end(), colors.begin(), colors.end());
    if (out.size() >= best.size()) return best;
    auto limit = std::min(best.size() - out.size(), indices.size());
    Bytes packed;
    if (!noisy(indices)) packed = compress<NeuralContexts>(indices, limit);
    if (packed.empty()) packed = std::move(indices);
    if (out.size() + packed.size() >= best.size()) return best;
    out.insert(out.end(), packed.begin(), packed.end());
    return out;
}

inline Bytes encode_pixels(View data) {
    auto sharp = encode(data, false);
    if (sharp.empty()) return {};
    auto smooth = encode(data, true);
    return smooth.size() < sharp.size() ? std::move(smooth) : std::move(sharp);
}

inline Bytes encode(View data) {
    auto first = Image::parse(data, data.size());
    if (!first.size) return {};
    auto best = encode_pixels(data);
    if (first.size == data.size()) return try_palette(data, first, std::move(best));

    // Sharing one rANS table helps small, similar images. Also try a separate
    // predictor per image when there is room to amortize the extra tables.
    Bytes parts{separate};
    while (!data.empty() && parts.size() < best.size()) {
        auto image = Image::parse(data, data.size());
        if (image.size < min_segment) return best;
        auto part = data.first(image.size);
        auto packed = try_palette(part, image, encode_pixels(part));
        write_int(parts, packed.size());
        parts.insert(parts.end(), packed.begin(), packed.end());
        data = data.subspan(image.size);
    }
    return parts.size() < best.size() ? std::move(parts) : std::move(best);
}

inline void restore_palette(View data, std::span<Byte> out) {
    auto image = Image::parse(data, out.size());
    ans::require(image.size == out.size() && image.channels > 1);
    image.restore_metadata(data, out);
    ans::require(!data.empty());
    auto colors = 1u + data.front();
    auto n = colors * image.channels;
    ans::require(data.size() > n + 1);
    auto palette = data.subspan(1, n);
    data = data.subspan(1 + n);
    auto count = (image.width + image.padding()) * image.height;
    ans::require(data.size() <= count);
    Bytes indices;
    if (data.size() < count) {
        indices = decompress<NeuralContexts>(data, count);
        data = indices;
    }
    auto pos = out.begin() + image.offset;
    for (unsigned y = 0; y < image.height; ++y) {
        for (auto index : data.first(image.width)) {
            ans::require(index < colors);
            pos = std::copy_n(palette.begin() + index * image.channels, image.channels, pos);
        }
        pos = std::copy_n(data.begin() + image.width, image.padding(), pos);
        data = data.subspan(image.width + image.padding());
    }
}

inline void decode_pixels(View data, std::span<Byte> out) {
    ans::require(!data.empty() && data.front() <= indexed);
    if (data.front() == indexed) return restore_palette(data.subspan(1), out);
    bool smooth = data.front();
    data = data.subspan(1);
    for (auto rest = out; !rest.empty();) {
        auto image = Image::parse(data, rest.size());
        ans::require(image.size);
        image.restore_metadata(data, rest);
        rest = rest.subspan(image.size);
    }
    ans::Reader in{data};
    ans::Decoder coder(in, contexts);
    for (auto rest = out; !rest.empty();) {
        auto image = Image::parse(rest, rest.size());
        ans::require(image.size);
        pixels(rest, image, coder, smooth);
        rest = rest.subspan(image.size);
    }
    coder.finish();
}

inline Bytes decode(View data, unsigned size) {
    ans::require(!data.empty() && size);
    Bytes out(size);
    if (data.front() != separate) {
        decode_pixels(data, out);
        return out;
    }
    data = data.subspan(1);
    auto rest = std::span<Byte>(out);
    while (!data.empty()) {
        auto part = ans::chunk(data);
        auto image = Image::parse(part.subspan(1), rest.size());
        ans::require(image.size >= min_segment);
        decode_pixels(part, rest.first(image.size));
        rest = rest.subspan(image.size);
    }
    ans::require(rest.empty());
    return out;
}

// Equal extensions are adjacent in a solid stream. Keep the longest complete
// run of bitmaps together, even if a block starts or ends inside another file.
struct Run {
    unsigned offset = 0, size = 0;
};

inline Run locate(View data) {
    Run best;
    for (unsigned pos = 0; pos < data.size();) {
        auto found = std::find(data.begin() + pos, data.end(), 'B');
        if (found == data.end()) break;
        auto start = unsigned(found - data.begin());
        pos = start;
        while (pos < data.size()) {
            auto image = Image::parse(data.subspan(pos), data.size() - pos);
            if (!image.size) break;
            pos += image.size;
        }
        if (pos == start)
            ++pos;
        else if (pos - start > best.size)
            best = {start, pos - start};
    }
    return best;
}

inline Bytes encode_mixed(View data, Run run, std::size_t limit) {
    auto pictures = encode(data.subspan(run.offset, run.size));
    if (pictures.empty() || pictures.size() >= limit) return {};
    Bytes out;
    write_int(out, run.offset);
    write_int(out, run.size);
    write_int(out, pictures.size());
    out.insert(out.end(), pictures.begin(), pictures.end());
    if (out.size() >= limit) return {};
    auto cutoff = limit - out.size();
    Bytes rest;
    rest.reserve(data.size() - run.size);
    rest.insert(rest.end(), data.begin(), data.begin() + run.offset);
    rest.insert(rest.end(), data.begin() + run.offset + run.size, data.end());
    Bytes packed;
    if (rest.size() > 4 && !noisy(rest))
        packed = compress<NeuralContexts>(rest, std::min(cutoff, rest.size()));
    if (packed.empty()) {
        if (rest.size() >= cutoff) return {};
        packed = std::move(rest);
    }
    out.insert(out.end(), packed.begin(), packed.end());
    return out;
}

inline Bytes decode_mixed(View data, unsigned size) {
    auto offset = read_int(data), length = read_int(data);
    ans::require(length && length < size && offset <= size - length);
    auto pictures = ans::chunk(data);
    unsigned remaining = size - length;
    ans::require(!data.empty() && data.size() <= remaining);
    Bytes rest;
    if (data.size() < remaining) {
        rest = decompress<NeuralContexts>(data, remaining);
        data = rest;
    }
    auto decoded = decode(pictures, length);
    Bytes out;
    out.reserve(size);
    out.insert(out.end(), data.begin(), data.begin() + offset);
    out.insert(out.end(), decoded.begin(), decoded.end());
    out.insert(out.end(), data.begin() + offset, data.end());
    return out;
}

} // namespace shove::bmp
