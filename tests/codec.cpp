#include "adaptive.hpp"

#include <random>
#include <source_location>
#include <string>

using namespace shove;

void check(bool ok, std::source_location where = std::source_location::current()) {
    if (!ok) {
        auto location = std::string(where.file_name()) + ":" + std::to_string(where.line());
        throw std::runtime_error(location + " check failed in " + where.function_name());
    }
}

void rejects(auto test, std::source_location where = std::source_location::current()) {
    try {
        test();
    } catch (const std::runtime_error&) {
        return;
    }
    check(false, where);
}

void check_noise() {
    std::mt19937 rng(114);
    for (unsigned n : {4096, 65535, 65536, 65537, 256001}) {
        Bytes data(n);
        for (auto& b : data) b = Byte(rng());
        // Compare the early rejection with a full scan near the decision boundary.
        for (unsigned per_mille : {0, 7, 8, 9, 10, 13, 30, 250}) {
            std::fill_n(data.begin(), n * per_mille / 1000, Byte(7));
            Histogram bytes{}, diffs{};
            Byte prev = 0;
            for (auto b : data) {
                ++bytes[b];
                ++diffs[Byte(b - prev)];
                prev = b;
            }
            auto limit = std::uint64_t(n) * (n - 1) * 102 / 25600;
            check(noisy(data) == (collisions(bytes) < limit && collisions(diffs) < limit));
        }
    }
}

void check_copies() {
    std::mt19937 rng(170);
    Bytes seed(33);
    for (auto& b : seed) b = Byte(rng());
    // Include overlapping copies at distances either side of one whole word.
    for (unsigned distance = 8; distance <= seed.size() * 8; ++distance) {
        Bytes expected = seed, stream;
        write_int(stream, 2 * (seed.size() - 1));
        stream.insert(stream.end(), seed.begin(), seed.end());
        for (unsigned n : {8, 9, 15, 16, 17, 137}) {
            write_int(stream, 2 * (n - 1) + 1);
            write_int(stream, distance);
            for (unsigned i = 0; i < n; ++i)
                expected.push_back(bit_byte(expected, expected.size() * 8 - distance));
        }
        check(copy_decode(stream, expected.size()) == expected);
        rejects([&] { copy_decode(stream, expected.size() - 1); });
    }
}

void check_bitmap() {
    std::mt19937 rng(309);
    Bytes noise(1 << 16);
    for (auto& b : noise) b = Byte(rng());
    check(!bilevel::stride(noise));
    check(!bilevel::stride(Bytes(8192)));
    check(!bilevel::stride(Bytes(8192, 255)));
    for (unsigned pitch : {bilevel::min_stride, 83u, bilevel::max_stride}) {
        Bytes image(pitch * bilevel::min_rows);
        for (unsigned i = 0; i < image.size(); ++i)
            image[i] = (i % pitch + i / pitch) % 17 < 5 ? 255 : 0;
        auto stream = bilevel::encode(image, pitch, image.size());
        check(!stream.empty() && bilevel::decode(stream, image.size()) == image);
        check(bilevel::encode(image, pitch, stream.size()).empty());
        stream.pop_back();
        rejects([&] { bilevel::decode(stream, image.size()); });
    }
    rejects([&] { bilevel::encode(noise, 0, noise.size()); });
}

void check_adaptive() {
    std::mt19937 rng(214);
    // Alternate text and fixed-width records across model update boundaries.
    Bytes data;
    for (unsigned i = 0; i < 2048; ++i) {
        auto row = std::to_string(i) + "\tline " + std::to_string(i % 11) + "\n";
        data.insert(data.end(), row.begin(), row.end());
    }
    for (unsigned i = 0; i < 4096; ++i) {
        for (unsigned k = 0; k < 17; ++k) data.push_back(k % 3 ? Byte(k) : Byte(rng()));
    }
    auto encoded = compress<ExtendedContexts>(data, data.size());
    check(!encoded.empty() && decompress<ExtendedContexts>(encoded, data.size()) == data);
    check(compress<ExtendedContexts>(data, encoded.size()).empty());
    auto sequential = adaptive::pack(data, {1}, adaptive::Search::full);
    auto concurrent = adaptive::pack(data, {4}, adaptive::Search::full);
    check(sequential.mode == concurrent.mode && sequential.data == concurrent.data);
    check(sequential.data.size() <= encoded.size());
    check(adaptive::unpack(std::move(concurrent), data.size(), {1}) == data);
    check(adaptive::unpack(std::move(sequential), data.size(), {4}) == data);
    check(!adaptive::prefer_experimental(data, {1}));
    auto single = adaptive::pack(data, {1}, adaptive::Search::ultra);
    auto parallel = adaptive::pack(data, {6}, adaptive::Search::ultra);
    check(single.mode == parallel.mode && single.data == parallel.data);
    check(adaptive::unpack(std::move(single), data.size(), {1}, true) == data);
    auto neural = compress<NeuralContexts>(data, data.size());
    check(!neural.empty() && decompress<NeuralContexts>(neural, data.size()) == data);
    check(compress<NeuralContexts>(data, neural.size()).empty());
}

void check_bmp() {
    std::mt19937 rng(163);
    Bytes images;
    for (unsigned channels : {1u, 3u, 4u}) {
        for (unsigned width : {1u, 2u, 3u, 4u, 129u}) {
            unsigned height = 17, stride = (width * channels + 3) & ~3u;
            Bytes data(79 + height * stride + 7);
            for (auto& b : data) b = Byte(rng());
            auto set = [&](unsigned pos, unsigned value) {
                for (int i = 0; i < 4; ++i) data[pos + i] = Byte(value >> (i * 8));
            };
            data[0] = 'B';
            data[1] = 'M';
            set(2, data.size());
            set(10, 79);
            set(14, 40);
            set(18, width);
            set(22, (width & 1) ? height : -height);
            set(26, 1 + (channels * 8 << 16));
            set(30, 0);
            check(bmp::Image::parse(data, data.size()).stride == stride);
            images.insert(images.end(), data.begin(), data.end());
            set(22, 0x80000000u);
            check(bmp::encode(data).empty());
        }
    }
    for (bool smooth : {false, true}) {
        auto encoded = bmp::encode(images, smooth);
        check(bmp::decode(encoded, images.size()) == images);
        rejects([&] { bmp::decode(encoded, images.size() - 1); });
        rejects([&] { bmp::decode(encoded, images.size() + 1); });
        encoded.pop_back();
        rejects([&] { bmp::decode(encoded, images.size()); });
    }
    Bytes mixed{'B', 'M', 'x', 'y'};
    mixed.insert(mixed.end(), images.begin(), images.end());
    mixed.resize(mixed.size() + 1024, 'x');
    auto run = bmp::locate(mixed);
    check(run.offset == 4 && run.size == images.size());
    auto encoded = bmp::encode_mixed(mixed, run, 2 * mixed.size());
    check(!encoded.empty() && bmp::decode_mixed(encoded, mixed.size()) == mixed);
    check(bmp::encode_mixed(mixed, run, encoded.size()).empty());
    encoded[0] = 127;
    rejects([&] { bmp::decode_mixed(encoded, mixed.size() - 1024); });
    images.pop_back();
    check(bmp::encode(images).empty());
}

void check_runs() {
    std::mt19937 rng(709);
    for (unsigned n = 0; n <= 130; ++n) {
        for (unsigned pattern = 0; pattern < 3; ++pattern) {
            Bytes data(n);
            for (unsigned i = 0; i < n; ++i)
                data[i] = pattern == 0 ? 0 : pattern == 1 ? Byte(i) : Byte(rng() % 3);
            std::vector<unsigned> starts;
            for (unsigned i = n; i--;)
                if (!i || data[i] != data[i - 1]) starts.push_back(i);
            std::vector<unsigned> got;
            sorted::backwards(data, [&](unsigned i) { got.push_back(i); });
            check(got == starts);
        }
    }
    sorted::Queue queue{};
    Bytes reference;
    for (unsigned i = 0; i < 8192; ++i) {
        auto s = Byte(rng());
        auto it = std::find(reference.begin(), reference.end(), s);
        auto q = sorted::push_front(queue, reference.size(), s);
        check(q == unsigned(it - reference.begin()));
        if (it != reference.end()) reference.erase(it);
        reference.insert(reference.begin(), s);
        for (unsigned k = 0; k < reference.size(); ++k)
            check(Byte(queue[k / 8] >> (8 * (k % 8))) == reference[k]);
    }
}

void check_entropy_headers() {
    ans::Frequencies<false> put;
    for (unsigned i = 0; i < ans::scale; ++i) check(put(i % 19, i) == i);
    put.coder.finish();
    ans::Frequencies<true> get(put.coder.output);
    for (unsigned i = 0; i < ans::scale; ++i) check(get(i % 19) == i);
    get.coder.finish();
    rejects([] { ans::Frequencies<false>{}(0, ans::scale); });
    rejects([] { ans::Frequencies<true> truncated(Bytes{1, 2, 3}); });

    Bytes packed;
    for (unsigned value : {0, 1, 255, 256, 65535, 65536, 0xffffff}) ans::put24(packed, value);
    ans::Reader reader{packed};
    for (unsigned value : {0, 1, 255, 256, 65535, 65536, 0xffffff}) check(reader.read24() == value);
    check(reader.data.empty());
    for (unsigned length = 0; length < 3; ++length) {
        rejects([&] { ans::Reader{View(packed).first(length)}.read24(); });
    }
}

void check_streams() {
    ans::Streams parts{65536, 3};
    std::vector<std::int32_t> storage(2 * parts.size);
    Bytes encoded;
    parts.encode(
        encoded, {2, 1}, 2,
        [&](unsigned i) { return std::span(storage).subspan(2 * parts.begin(i), 2 * parts.length(i)); },
        [&](unsigned i, ans::Encoder& encoder, Bytes&) {
            for (unsigned j = parts.begin(i); j < parts.begin(i + 1); ++j) {
                encoder.put(0, std::uint16_t(65535 - j));
                encoder.put<true>(1, std::uint16_t(j));
            }
        });
    ans::Reader input{encoded};
    parts.decode(input, {2, 1}, 3, [&](unsigned i, ans::Reader in, const ans::DecodeTable& tables) {
        ans::Decoder decoder(in, tables);
        for (unsigned j = parts.begin(i); j < parts.begin(i + 1); ++j) {
            check(decoder.get(0) == 65535 - j);
            check(decoder.get(1) == j);
        }
        decoder.finish();
    });
    rejects([] { ans::DecodeTable({1, 0}, [](unsigned) { return 35u; }); });
}

void check_striped_runs(std::mt19937& rng) {
    // Split runs across slices with more streams than available workers.
    using Model = sorted::Striped;
    Bytes data(17 * sorted::interval + 1, 'a');
    for (unsigned i = data.size() / 2; i < data.size(); ++i) data[i] = Byte(rng());
    auto stream = sorted::encode<Model>(data);
    for (auto budget : {1u, 2u, 4u, 6u}) {
        check(stream == sorted::encode<Model>(data, budget));
        check(sorted::decode<Model>(stream, data.size(), budget) == data);
    }
    unsigned header = 3 * 18;
    check((stream[header] & 15) == 6);
    check(!(stream[header] & Model::reversed));
    auto backwards = sorted::encode<Model>(data, 3, true);
    check(backwards[header] & Model::reversed);
    check(sorted::decode<Model>(backwards, data.size(), 1) == data);
    check(sorted::decode<Model>(backwards, data.size(), 6) == data);
    rejects([&] { sorted::encode(data, 1, true); });
    backwards[header] |= 0x40;
    rejects([&] { sorted::decode<Model>(backwards, data.size()); });
    Bytes bad = stream;
    bad[header + 1] = 0;
    rejects([&] { sorted::decode<Model>(bad, data.size(), 3); });
    std::fill_n(bad.begin() + header + 1, 4, Byte(255));
    rejects([&] { sorted::decode<Model>(bad, data.size(), 3); });
    stream.pop_back();
    rejects([&] { sorted::decode<Model>(stream, data.size(), 3); });
}

void check_striped_samples(std::mt19937& rng) {
    for (unsigned mode = 0; mode < 3; ++mode) {
        Bytes input;
        for (unsigned i = 0; i < 32769 + mode; ++i) {
            unsigned value = mode ? 4 * (i % 127) + rng() % 3 + (mode == 2 ? 12000 : 0)
                                  : (i % 2 ? 64000 - i / 2 : i / 2);
            ans::put16(input, value);
        }
        if (mode != 1) input.push_back(187);
        auto body = numeric::encode<true>(input, 4);
        ans::Reader reader{body};
        unsigned w = reader.word();
        check((w == 2) == (mode == 0) && (w >> 15) == (mode == 2));
        for (auto budget : {1u, 3u, 6u}) {
            check(body == numeric::encode<true>(input, budget));
            check(numeric::decode<true>(body, input.size(), budget) == input);
        }
        body.pop_back();
        rejects([&] { numeric::decode<true>(body, input.size(), 4); });
    }
}

void check_halfband() {
    std::mt19937 rng(121);
    for (unsigned stride : {6u, 12u}) {
        for (unsigned n : {0, 1, 15, 16, 17, 31, 32, 33, 191, 192, 193, 513}) {
            Bytes samples(stride * n + stride - 1);
            for (auto& b : samples) b = Byte(rng());
            for (unsigned i = 0; i < n; i += 3) {
                // The two signed 24-bit extremes, in opposite channels.
                constexpr Byte limits[]{0, 0, 128, 255, 255, 127};
                std::copy_n(limits, 6, samples.begin() + i * stride);
            }
            halfband::Predictor predict(samples, stride);
            unsigned count = 0;
            predict.for_each(
                [&](unsigned i, int value) { check(i == count++ && value == predict(i)); });
            check(count == 2 * n);
        }
    }
    // Partitions need not start on a vector boundary or even on the left channel.
    Bytes data(12 * 65539 + 11);
    for (auto& b : data) b = Byte(rng());
    auto encoded = lanes::encode_split(data, 2);
    check(lanes::encode_split(data, 2, {4}) == encoded);
    for (auto workers : {1u, 2u, 3u, 4u})
        check(lanes::decode_split(encoded, data.size(), {workers}) == data);
    encoded.pop_back();
    rejects([&] { lanes::decode_split(encoded, data.size(), {4}); });
#if defined(SHOVE_METAL)
    // End midway through a thread group. CPU fallback must have the same wire format.
    data.resize((9u << 20) + 37);
    for (auto& b : data) b = Byte(rng());
    auto cpu = lanes::encode_split(data, 1);
    auto gpu = lanes::encode_split(data, 1, {1, true});
    check(gpu == cpu);
    check(lanes::decode_split(gpu, data.size(), {1, true}) == data);
    check(lanes::encode_split(data, 1, {3, true}) == cpu);
    check(lanes::decode_split(gpu, data.size(), {3, true}) == data);
#endif
}

void check_fields() {
    for (unsigned lane = 0; lane < 8; ++lane) {
        for (unsigned b = 0; b < 256; ++b) {
            std::array<Byte, 8> bytes{0, 0x80, 255, 13, 32, 47, 58, 254};
            bytes[lane] = Byte(b);
            check(fields::has_range(bytes.data(), 14, 31) == (b >= 14 && b <= 31));
            check(fields::has_range(bytes.data(), '0', '9') == digit(Byte(b)));
        }
    }
    Bytes data;
    for (auto c : {'0', '9', '1'}) {
        for (unsigned i = 0; i < 80; ++i) {
            data.insert(data.end(), 1 + i % 20, Byte(c));
            data.push_back(',');
        }
        data.push_back('\r');
        data.push_back('\n');
    }
    for (auto mode : {fields::text, fields::rows, fields::planes, fields::decimal, fields::absolute}) {
        auto coded = fields::layout<false>(data, data.size(), mode);
        check(!coded.empty() && fields::layout<true>(coded, data.size(), mode) == data);
        coded.back() = 255;
        rejects([&] { fields::layout<true>(coded, data.size(), mode); });
        coded.pop_back();
        rejects([&] { fields::layout<true>(coded, data.size(), mode); });
    }
    for (unsigned marker = 14; marker <= 31; ++marker) {
        data.back() = Byte(marker);
        check(fields::layout<false>(data, data.size(), fields::rows).empty());
    }
    rejects([] { fields::layout<true>(Bytes{31, 128}, 1, fields::text); });

    // Both ends can be single digits, each needing a marker and a value.
    Bytes odd{'1', ' ', '2', ' ', '3'};
    auto layout = fields::layout<false>(odd, odd.size(), fields::rows);
    check(layout.size() == 8);
    auto payload = sorted::encode<fields::FieldHistory>(layout);
    payload.insert(payload.end(), {8, 0, 0});
    check(fields::unpack({fields::rows, std::move(payload)}, odd.size(), 1) == odd);

    // Both representations advance the column when a single digit is literal.
    Bytes row{'1', ',', '3', '4', ',', '5', '\n', '7', ',', '1', '2', ',', '9'};
    for (auto mode : {fields::rows, fields::planes, fields::absolute}) {
        auto small = fields::layout<false>(row, row.size(), mode, row.size());
        auto large = fields::layout<false>(row, row.size(), mode);
        check(small.size() == row.size() && large.size() == row.size() + 4);
        check(fields::layout<true>(small, row.size(), mode) == row);
        check(fields::layout<true>(large, row.size(), mode) == row);
    }
}

void check_legacy_fields() {
    // Unflagged SHX1 fields used a different rank model above 4 MiB.
    Bytes table;
    for (unsigned i = 0; i < (1u << 19); ++i) {
        table.insert(table.end(), {'A', Byte('0' + i % 10), ',', '1', '2', ',', '3', '4', '\n'});
    }
    auto adjusted = fields::layout<false>(table, table.size(), fields::rows);
    check(adjusted.size() >= fields::fine_threshold);
    auto old = sorted::encode<fields::FieldHistory>(adjusted);
    ans::put24(old, adjusted.size());
    check(fields::unpack({fields::rows, std::move(old)}, table.size(), 2) == table);

    // Two width markers bring the transformed block exactly to the threshold.
    Bytes smaller(fields::fine_threshold - 2, ' ');
    smaller.front() = '1';
    smaller.back() = '2';
    auto columns = fields::layout<false>(smaller, smaller.size(), fields::absolute);
    check(columns.size() == fields::fine_threshold);
    auto fine = sorted::encode<sorted::FineHistory>(columns);
    ans::put24(fine, columns.size());
    check(fields::unpack({fields::fine | fields::absolute, std::move(fine)}, smaller.size(), 2) ==
          smaller);
}

void check_records() {
    for (Byte sep : records::separators) {
        std::string text;
        for (unsigned i = 0; i < 400; ++i) {
            text += "domain-" + std::to_string(i % 29) + ".example";
            text += sep;
            text += sep; // Empty field.
            text += "common-long-prefix-" + std::to_string(i % 7) + "\r\n";
        }
        // More fields than slots, then an unterminated prefix of an old field.
        for (unsigned i = 0; i < 35; ++i) text += std::string("item") + char(sep);
        text += "item\ndomain-0";
        Bytes data(text.begin(), text.end());
        check(records::separator(data) == sep);
        auto packed = records::encode(data, sep);
        check(!packed.empty() && records::decode(packed, data.size()) == data);
        rejects([&] { records::decode(packed, data.size() - 1); });
        packed.push_back(0);
        rejects([&] { records::decode(packed, data.size()); });
        packed.resize(packed.size() - 2);
        rejects([&] { records::decode(packed, data.size()); });
    }
    // Empty dictionaries have neither a recent entry nor an absolute ID.
    Bytes empty(2 + records::slots);
    empty.front() = ' ';
    for (auto code : {0, 15, 16, 17}) {
        empty.back() = Byte(code);
        rejects([&] { records::decode(empty, 100); });
    }
    // A prefix cannot copy a delimiter from the previous literal.
    Bytes bad{' ', 6, 0, 'a', '\n', 2, 'b', '\n'};
    bad.resize(bad.size() + records::slots - 1);
    bad.insert(bad.end(), {16, 16});
    rejects([&] { records::decode(bad, 100); });
}

void check_columns() {
    for (auto value : std::array<std::uint64_t, 6>{0, 127, 128, UINT32_MAX, 1ull << 63, UINT64_MAX}) {
        Bytes bytes;
        write_int(bytes, value);
        View in = bytes;
        check(read_int<10>(in) == value && in.empty());
        in = bytes;
        if (value > (1ull << 35)) rejects([&] { read_int(in); });
    }
    for (auto end : {0, 2, 128}) {
        Bytes overflow(10, 255);
        overflow.back() = Byte(end);
        View in = overflow;
        rejects([&] { read_int<10>(in); });
    }
    // A raw, irregular line with the same hash must leave the last
    // numeric template in the cache.
    const std::string row = "0001,02,000002\n";
    Bytes shape;
    columns::Number values[columns::limit];
    check(columns::parse(Bytes(row.begin(), row.end()), shape, values) == 3);
    std::string text = "partial\n";
    for (int i = 0; i < 100; ++i) text += row;
    bool collision = false;
    for (int i = 0; i < 10000 && !collision; ++i) {
        auto line = "single" + std::to_string(i) + "\n";
        collision = columns::slot(Bytes(line.begin(), line.end())) == columns::slot(shape);
        if (collision) text += line;
    }
    check(collision);
    text += row;
    text += "9999999999999999999,00,3\n"; // Over 18 digits, kept verbatim.
    for (int i = 0; i < 100; ++i) {
        text += "-001.0400,0.00,999999999999999999\r\n";
        text += "1.00.20,30\n";
    }
    text += "004,5";
    Bytes data(text.begin(), text.end());
    auto body = columns::encode(data);
    check(!body.empty() && columns::decode(body, data.size()) == data);
    rejects([&] { columns::decode(body, data.size() - 1); });
    View headers = View(body).subspan(1);
    auto rows = read_int(headers);
    auto first = body.size() - headers.size() + rows;
    for (auto code : {6, 7, 8 * 19, int(columns::sum)}) {
        auto bad = body;
        bad[first] = Byte(code);
        rejects([&] { columns::decode(bad, data.size()); });
    }
    body.pop_back();
    rejects([&] { columns::decode(body, data.size()); });
    data.back() = 14;
    check(columns::encode(data).empty());
}

void check_lanes() {
    std::mt19937 rng(558);
    Bytes data(65539);
    for (auto& b : data) b = Byte(rng());
    for (unsigned shift = 0; shift < 16; ++shift) {
        auto body = lanes::encode_words(data, shift, Byte(rng()));
        check(lanes::decode_words(body, data.size()) == data);
        body[0] = 16;
        rejects([&] { lanes::decode_words(body, data.size()); });
    }
    for (unsigned skip = 0; skip < 3; ++skip) {
        Bytes one(data.begin(), data.begin() + skip + 3);
        check(lanes::decode_color(lanes::encode_color(one, skip, 1), one.size()) == one);
        check(lanes::decode_pcm(lanes::encode_pcm(one, skip), one.size()) == one);
        auto sound = lanes::encode_pcm(data, skip);
        check(lanes::decode_pcm(sound, data.size()) == data);
        sound.pop_back();
        rejects([&] { lanes::decode_pcm(sound, data.size()); });
        // Two stereo frames take twelve bytes. Preserve every partial tail.
        for (unsigned tail = 0; tail < 12; ++tail) {
            Bytes tiny(data.begin(), data.begin() + skip + 12 + tail);
            auto piece = lanes::encode_split(tiny, skip);
            check(lanes::decode_split(piece, tiny.size()) == tiny);
        }
        auto split = lanes::encode_split(data, skip);
        check(lanes::decode_split(split, data.size()) == data);
        split.pop_back();
        rejects([&] { lanes::decode_split(split, data.size()); });
        for (auto width : {1u, 39u, lanes::max_width}) {
            auto image = lanes::encode_color(data, skip, width);
            check(lanes::decode_color(image, data.size()) == data);
            image[1] = image[2] = 0;
            rejects([&] { lanes::decode_color(image, data.size()); });
        }
    }
    rejects([] { lanes::decode_split(Bytes{0, 0}, 12); });
    rejects([] { lanes::decode_split(Bytes{0, 1, 1, 0}, 12); });
    rejects([] { lanes::decode_pcm(Bytes{3}, 50); });
    rejects([] { lanes::decode_color(Bytes{0, 1, 32}, 50); });

    // At low volume even the middle byte changes by only a few units.
    for (unsigned i = 0; i + 2 < data.size(); i += 3) {
        data[i + 1] = Byte(rng() % 12);
        data[i + 2] = 0;
    }
    auto quiet = lanes::detect(data);
    check(quiet.mode == lanes::wide_pcm && quiet.shift == 0);

    // Independent channel noise hides the pixel boundary on strongly tinted rows.
    for (unsigned i = 0; i < data.size(); ++i)
        data[i] = Byte(80 * (i % 3) + i / 3 % 79 / 4 + rng() % 10);
    check(lanes::detect(data).mode == lanes::color);
}

void check_repeats() {
    repeats::Distances offsets;
    for (unsigned d : {123u, 456u, 122u, 456u, 1u, 1u << 27, (1u << 27) + 1}) {
        auto [value, slot] = offsets.predict(d);
        check(offsets.restore(value, slot) == d);
        offsets.remember(d);
    }
    rejects([&] { offsets.restore(1, 17); });
    Bytes literal{'a', 'b', 'c'};
    Bytes command{0, 2, 0, 2};
    auto expanded = repeats::restore(literal, command, repeats::minimum + 3);
    for (unsigned i = 0; i < expanded.size() - 1; ++i) check(expanded[i] == literal[i % 2]);
    check(expanded.back() == 'c');
    for (Bytes bad : {Bytes{}, Bytes{2}, Bytes{1}, Bytes{0, 4, 0, 1}, Bytes{0, 1, 1, 1},
                      Bytes{0, 2, 0, 3}, Bytes{0, 2, 0, 0}, Bytes{0, 2, 0, 2, 0}}) {
        rejects([&] { repeats::restore(literal, bad, repeats::minimum + 3); });
    }

    // A three-byte overlap crosses the published prefixes at different phases.
    Bytes streamed((3u << 20) + 43);
    Bytes long_copy{0, 3};
    write_int(long_copy, streamed.size() - 4 - repeats::minimum);
    long_copy.push_back(3);
    std::size_t verified = 0;
    auto verify = [&](std::size_t end) {
        check(verified < end && end <= streamed.size());
        for (; verified < end; ++verified)
            check(streamed[verified] ==
                  (verified + 1 == streamed.size() ? '!' : literal[verified % 3]));
    };
    repeats::restore_to(Bytes{'a', 'b', 'c', '!'}, long_copy, streamed, verify);
    check(verified && verified < streamed.size());
    verify(streamed.size());
}

void check_edited_copies() {
    std::mt19937 rng(31);
    Bytes source(1 << 19);
    for (auto& b : source) b = Byte(rng());
    for (unsigned interval : {257, 512, 4096}) {
        Bytes edited = source;
        for (unsigned i = 0; i < source.size(); i += interval) {
            edited.insert(edited.end(), source.begin() + i,
                          source.begin() + std::min<std::size_t>(source.size(), i + interval));
            edited.push_back('!');
        }
        auto literals = edited;
        auto [commands, prefix] = repeats::strip(literals);
        check(!commands.empty() && prefix == source.size() && literals.size() < source.size() + 8192);
        check(repeats::restore(literals, commands, edited.size()) == edited);
    }

    // An insertion forces the full index to replace speculative commands.
    Bytes interrupted = source;
    auto middle = source.begin() + source.size() / 2;
    interrupted.insert(interrupted.end(), source.begin(), middle);
    for (unsigned i = 0; i < 8192; ++i) interrupted.push_back(Byte(rng()));
    interrupted.insert(interrupted.end(), middle, source.end());
    auto literals = interrupted;
    auto [commands, prefix] = repeats::strip(literals);
    check(prefix == source.size() && literals.size() <= source.size() + 8192);
    check(repeats::restore(literals, commands, interrupted.size()) == interrupted);

    Bytes mixed(sorted::block_size + 1);
    auto step = experimental::Parts{unsigned(mixed.size())}.step;
    std::generate_n(mixed.begin(), step, [&] { return Byte(rng()); });
    for (unsigned i = step; i < mixed.size(); ++i) mixed[i] = Byte(rng() % 3);
    auto block = experimental::pack(mixed, {2});
    check(block.mode == experimental::frame);
    check(experimental::unpack(std::move(block), mixed.size(), {2}) == mixed);
}

void check_residuals() {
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
}

void check_transforms(std::mt19937& random) {
    Bytes data(75001);
    for (auto& b : data) b = Byte(random());
    for (unsigned filter : {0, 1, 2, 13, 512, 514, 728, 1024}) {
        auto transformed = data;
        fast::transform(transformed, filter, false);
        fast::transform(transformed, filter, true);
        check(transformed == data);
    }

    for (unsigned n : {1, 17, 16383, 16384, 65537, 75001}) {
        auto values = View(data).first(n);
        auto restored = numeric::decode(numeric::encode(values), n);
        check(std::equal(restored.begin(), restored.end(), values.begin(), values.end()));
    }
}

void check_sort_boundaries(std::mt19937& random) {
    sorted::Queue queue{};
    for (unsigned i = 0; i < 256; ++i) check(sorted::push_front(queue, i, Byte(255 - i)) == i);
    for (unsigned i = 0; i < 256; ++i) check(sorted::push_front(queue, 256, Byte(i)) == i);

    for (unsigned n : {1, 2, 255, 256, 65535, 65536, 65537, 131070, 131071, 41 * 65536 + 1}) {
        Bytes block(n);
        for (int pattern = 0; pattern < 3; ++pattern) {
            if (pattern) {
                for (auto& b : block) b = Byte(pattern == 1 ? random() % 7 : random());
            }
            check(sorted::decode(sorted::encode(block), n, 2) == block);
            auto packed = sorted::encode<sorted::FineHistory>(block);
            check(sorted::decode<sorted::FineHistory>(packed, n, 2) == block);
            packed.pop_back();
            rejects([&] { sorted::decode<sorted::FineHistory>(packed, n); });
        }
    }
}

int main() {
    check_noise();
    check_copies();
    check_bitmap();
    check_bmp();
    check_adaptive();
    check_runs();
    check_entropy_headers();
    check_streams();
    check_residuals();
    std::mt19937 stripes(101);
    check_striped_runs(stripes);
    check_striped_samples(stripes);
    check_halfband();
    check_fields();
    check_legacy_fields();
    check_records();
    check_columns();
    check_repeats();
    check_edited_copies();
    check_lanes();
    std::mt19937 transforms(77);
    check_transforms(transforms);
    check_sort_boundaries(transforms);
}
