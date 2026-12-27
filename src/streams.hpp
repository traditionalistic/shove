#pragma once

#include "ans.hpp"
#include "parallel.hpp"

namespace shove::ans {

// A single frequency model for independently decodable streams. Positions
// are in units of the caller's choosing (bytes or pairs of samples).
struct Streams {
    static constexpr unsigned limit = 8;
    unsigned size, count;
    unsigned offsets[limit + 1]{};

    Streams(unsigned n, unsigned parts) : size(n), count(parts) {
        require(count && count <= limit && count <= size);
        for (unsigned i = 1; i <= count; ++i) offsets[i] = size * i / count;
    }

    unsigned begin(unsigned i) const { return offsets[i]; }
    unsigned length(unsigned i) const { return begin(i + 1) - begin(i); }

    template<class Storage, class Produce>
    void encode(Bytes& out, Layout layout, unsigned budget, Storage storage, Produce produce) const {
        std::vector<Encoder> coders;
        std::vector<Bytes> streams(count);
        coders.reserve(count);
        for (unsigned i = 0; i < count; ++i) coders.emplace_back(layout.contexts, storage(i));
        parallel::for_each(count, budget, [&](unsigned i) { produce(i, coders[i], streams[i]); });
        for (unsigned i = 1; i < count; ++i) coders[0].merge(coders[i]);
        Frequencies<false> frequencies;
        coders[0].normalize(layout, frequencies);
        frequencies.coder.finish();
        auto& header = frequencies.coder.output;
        write_int(out, header.size());
        out.insert(out.end(), header.begin(), header.end());
        parallel::for_each(count, budget, [&](unsigned i) { coders[i].flush(streams[i], coders[0]); });
        for (auto& stream : streams) {
            write_int(out, stream.size());
            out.insert(out.end(), stream.begin(), stream.end());
        }
    }

    template<class Consume>
    void decode(Reader& in, Layout layout, unsigned budget, Consume consume) const {
        Frequencies<true> frequencies(chunk(in.data));
        DecodeTable tables(layout, frequencies);
        frequencies.coder.finish();
        std::array<View, limit> streams;
        for (unsigned i = 0; i < count; ++i) streams[i] = chunk(in.data);
        require(in.data.empty());
        parallel::for_each(count, budget, [&](unsigned i) { consume(i, Reader{streams[i]}, tables); });
    }
};

} // namespace shove::ans
