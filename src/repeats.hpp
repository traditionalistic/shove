#pragma once

#include "fast.hpp"

#include <cstdlib>
#include <optional>
#include <string_view>

namespace shove::repeats {
using ans::require;

constexpr unsigned minimum = 96;
constexpr std::uint64_t mix = 0x9e3779b97f4a7c15ull;

// Index one position per page and probe all offsets on a few pages. The
// two copies can start at different offsets, even after a one-byte edit.
inline bool likely(View data) {
    constexpr unsigned page = 2048, extent = 8192;
    unsigned n = data.size();
    if (n < 65536) return false;
    unsigned bits = std::bit_width(n / page);
    std::vector<unsigned> index(1u << bits);
    auto slot = [&](unsigned i) { return (word(&data[i]) * mix) >> (64 - bits); };
    for (unsigned i = 0; i + extent <= n; i += page) index[slot(i)] = i + 1;
    auto step = std::clamp(n / 96, page, 128 * page);
    unsigned hits = 0, trials = 0;
    for (unsigned k = step / 2; k + page + extent <= n; k += step) {
        ++trials;
        for (unsigned i = k; i < k + page; ++i) {
            unsigned j = index[slot(i)] - 1;
            if (j >= n || i == j || !word(&data[i])) continue;
            if (!std::memcmp(&data[i], &data[j], extent)) {
                ++hits;
                break;
            }
        }
    }
    return hits * 16 > trials;
}

// A single long match can just be a header. Look for several regions
// where most of the data recurs, even if edits break up every page.
inline bool scattered(View sample, unsigned probes) {
    constexpr unsigned page = 2048, stride = 128;
    require(probes <= sample.size());
    unsigned n = sample.size(), bits = std::bit_width(n / stride) + 1;
    std::vector<unsigned> index(1u << bits);
    auto slot = [&](unsigned i) { return (word(&sample[i]) * mix) >> (64 - bits); };
    for (unsigned i = 0; i + minimum <= n; i += stride) index[slot(i)] = i + 1;
    unsigned hits = 0, step = probes == n ? std::max(8 * page, n / 96) : 8 * page;
    unsigned needed = 2 + probes / step / 128;
    for (unsigned k = step / 2; k + page + minimum <= probes; k += step) {
        unsigned count = 0;
        for (unsigned i = k; i < k + page; i += stride) {
            for (unsigned a = i; a < i + stride; ++a) {
                unsigned b = index[slot(a)] - 1;
                if (b >= n || std::abs(int(a) - int(b)) <= 32768 || !word(&sample[a])) continue;
                if (!std::memcmp(&sample[a], &sample[b], minimum)) {
                    ++count;
                    break;
                }
            }
            if (count * stride >= page / 2) {
                if (++hits >= needed) return true;
                break;
            }
        }
    }
    return false;
}

struct Match {
    unsigned at = 0, length = 0, distance = 0;
};

inline std::vector<Match> find(View data, bool align) {
    unsigned n = data.size();
    if (n < minimum) return {};
    std::vector<Match> matches;
    auto p = data.data();
    unsigned last = 0, distance = 0;
    auto extend = [&](Match& best, unsigned i, unsigned offset) {
        if (!offset || offset > i || word(p + i - offset) != word(p + i) ||
            word(p + i + 32 - offset) != word(p + i + 32))
            return;
        unsigned begin = i, end = i + 8;
        auto lower_bound = std::max(last, offset);
        while (begin >= lower_bound + 8 && word(p + begin - 8) == word(p + begin - 8 - offset))
            begin -= 8;
        while (begin > lower_bound && p[begin - 1] == p[begin - offset - 1]) --begin;
        while (end + 8 <= n && word(p + end) == word(p + end - offset)) end += 8;
        while (end < n && p[end] == p[end - offset]) ++end;
        if (align) end -= (end - begin) % 4;
        if (end - begin > best.length) best = {begin, end - begin, offset};
    };
    auto follow = [&](Match best, bool local) {
        do {
            matches.push_back(best);
            last = best.at + best.length;
            // Successive edits often change the offset by the same amount.
            auto next = distance ? 2 * best.distance - distance : best.distance;
            distance = best.distance;
            if (last + minimum > n) break;
            best = {};
            extend(best, last + 16, next);
            if (local && best.length < minimum) {
                for (int delta = -16; delta <= 16; ++delta) extend(best, last + 16, distance + delta);
            }
        } while (best.length >= minimum);
    };

    // Skip the full index if the prefix match covers all but a short tail.
    if (!align && n >= 65536 && noisy(data.first(65536))) {
        std::string_view bytes(reinterpret_cast<const char*>(p), n);
        auto d = bytes.substr(0, n - n / 4).find(bytes.substr(0, minimum), 1);
        if (d != std::string_view::npos) {
            Match first;
            extend(first, unsigned(d), unsigned(d));
            follow(first, true);
            if (last + minimum > n) return matches;
            matches.clear();
            last = distance = 0;
        }
    }

    unsigned bits = std::min<unsigned>(20, std::bit_width(n) - 4);
    std::vector<std::array<unsigned, 4>> index(1u << bits);
    for (unsigned base = 0; base + 47 <= n; base += 8) {
        auto key = word(p + base);
        if (!key) {
            unsigned start = base;
            do {
                base += 8;
            } while (base + 8 <= n && !word(p + base));
            if (start >= last && base - start > 8192) {
                unsigned length = base - start - (align ? 4 : 1);
                matches.push_back({start + 1, length, 1});
                last = start + 1 + length;
            }
            base -= 8;
            continue;
        }
        // Select roughly one anchor in 32 at any byte alignment. Test eight
        // positions at once, with five independent low bits per byte.
        constexpr auto ones = sorted::ones;
        auto h = key ^ (word(p + base + 5) >> 3) ^ word(p + base + 32) ^
                 ((word(p + base + 17) << 2) & (28 * ones));
        auto v = (h ^ (7 * ones)) & (31 * ones);
        auto mask = ~(v + 127 * ones) & (128 * ones);
        while (mask) {
            unsigned i = base + std::countr_zero(mask) / 8;
            mask &= mask - 1;
            auto hash = (word(p + i) ^ std::rotl(word(p + i + 32), 23)) * mix;
            auto& bucket = index[hash >> (64 - bits)];
            auto candidates = std::exchange(bucket, {i + 1, bucket[0], bucket[1], bucket[2]});
            if (i < last) continue;
            Match best;
            extend(best, i, distance);
            if (best.length < minimum) {
                for (auto candidate : candidates) {
                    if (candidate) extend(best, i, i - (candidate - 1));
                }
            }
            if (best.length < minimum) continue;
            follow(best, false);
            // Refresh anchors near the next edit, skipping long identical interiors.
            if (last > base + 1024) {
                base = (last - 1024) & ~7u;
                break;
            }
        }
    }
    return matches;
}

struct Distances {
    std::array<unsigned, 16> recent{};

    void remember(unsigned d) {
        if (d == recent[0]) return;
        std::copy_backward(recent.begin(), recent.end() - 1, recent.end());
        recent[0] = d;
    }

    std::pair<unsigned, unsigned> predict(unsigned d) const {
        unsigned value = d, slot = recent.size();
        unsigned previous = 0;
        for (unsigned i = 0; i < recent.size(); ++i) {
            int diff = int(d) - int(recent[i]);
            unsigned folded = diff < 0 ? -2 * diff - 1 : 2 * diff;
            if (!i) previous = folded;
            if (folded < value) {
                value = folded;
                slot = i;
            }
        }
        // The most recent offset has a much cheaper slot in the entropy
        // stream. Prefer it when the delta costs at most four extra bits.
        if (recent[0] && previous <= 16ull * value) return {previous, 0};
        return {value, slot};
    }

    std::int64_t restore(unsigned value, unsigned slot) const {
        require(slot <= recent.size());
        if (slot == recent.size()) return value;
        auto delta = std::int64_t(value >> 1) ^ -std::int64_t(value & 1);
        return recent[slot] + delta;
    }
};

struct Stripped {
    Bytes commands;
    unsigned prefix = 0; // Original literals before the first copy.
};

inline std::vector<Match> select(View data) {
    if (data.size() < 65536) return {};
    auto sample = fast::probe(data);
    bool wide = data.size() > sorted::block_size;
    if (!wide) {
        bool repeats = noisy(sample) ? scattered(data, data.size()) : likely(data);
        if (!repeats) return {};
    }
    auto matches = find(data, fast::signal(sample));
    unsigned removed = 0;
    for (auto m : matches) removed += m.length;
    if (removed < data.size() / (wide ? 16 : 8)) return {};

    // A short exact period already has a compact representation in SHV2.
    if (!wide && matches.size() == 1 && matches[0].at <= fast::max_period &&
        matches[0].at + removed == data.size())
        return {};

    return matches;
}

inline Stripped strip(Bytes& data, std::vector<Match> matches) {
    if (matches.empty()) return {};
    bool coded = matches.size() > 64;
    Bytes commands{Byte(coded)};
    ans::Encoder coder(7, matches.size() * 7);
    Distances offsets;
    auto put = [&](unsigned slot, unsigned v) {
        if (!coded)
            write_int(commands, v);
        else if (v < 32768)
            coder.put(slot, v);
        else {
            coder.put(slot, 32768 | (v & 32767));
            coder.put(slot + 3, v >> 15);
        }
    };
    unsigned last = 0, pos = 0;
    auto keep = [&](unsigned end) {
        std::memmove(data.data() + pos, data.data() + last, end - last);
        pos += end - last;
    };
    for (auto m : matches) {
        put(0, m.at - last);
        put(1, m.length - minimum);
        if (coded) {
            auto [value, slot] = offsets.predict(m.distance);
            put(2, value);
            coder.put(6, slot);
            offsets.remember(m.distance);
        } else {
            write_int(commands, m.distance);
        }
        keep(m.at);
        last = m.at + m.length;
    }
    keep(data.size());
    data.resize(pos);
    if (coded) coder.finish(commands);
    return {std::move(commands), matches.front().at};
}

inline Stripped strip(Bytes& data) {
    return strip(data, select(data));
}

template<class Publish>
inline void restore_to(View literals, View commands, std::span<Byte> out, Publish publish) {
    const auto size = out.size();
    ans::Reader in{commands};
    auto coded = in.byte();
    require(coded <= 1);
    std::optional<ans::Decoder> coder;
    if (coded) coder.emplace(in, 7);
    auto get = [&](unsigned slot) {
        if (!coder) {
            auto v = read_int(in.data);
            require(v <= size);
            return unsigned(v);
        }
        unsigned v = coder->get(slot);
        if (v < 32768) return v;
        unsigned hi = coder->get(slot + 3);
        require(hi && hi < 32768);
        return (hi << 15) | (v & 32767);
    };

    // Hash and output workers may read only completed prefixes.
    constexpr std::size_t step = 1u << 20;
    std::size_t pos = 0, next = step;
    auto advance = [&](std::size_t length, auto copy) {
        auto end = pos + length;
        while (pos < end) {
            auto cut = std::min(end, next);
            copy(cut);
            pos = cut;
            if (pos == next && pos < size) {
                publish(pos);
                next += step;
            }
        }
    };
    auto keep = [&](std::size_t end) {
        std::memcpy(out.data() + pos, literals.data(), end - pos);
        literals = literals.subspan(end - pos);
    };
    require(literals.size() < size);
    auto left = size - literals.size();
    Distances offsets;
    while (left) {
        unsigned gap = get(0);
        unsigned length = get(1) + minimum;
        unsigned value = get(2);
        auto distance = coder ? offsets.restore(value, coder->get(6)) : value;
        require(length <= left && gap <= literals.size());
        require(distance > 0 && std::uint64_t(distance) <= pos + gap);
        advance(gap, keep);
        offsets.remember(unsigned(distance));
        advance(length, [&](std::size_t end) { expand_copy(out.first(end), pos, distance); });
        left -= length;
    }
    if (coder)
        coder->finish();
    else
        require(in.data.empty());
    advance(literals.size(), keep);
    require(pos == size);
}

inline Bytes restore(View literals, View commands, unsigned size) {
    Bytes out(size);
    restore_to(literals, commands, out, [](unsigned) {});
    return out;
}

} // namespace shove::repeats
