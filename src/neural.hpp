#pragma once

#include "extended.hpp"

namespace shove {

// The output layer sees both the log odds and the sigmoid activations of
// six neurons selected by the current byte, bit and match contexts.
class NeuralContexts : public ExtendedContexts {
public:
    using Network = std::array<std::int16_t, 64>;

    static void feature(Network& signals, int i, Byte state) {
        if (i && !state) signals[i] = 0;
        signals[i + 32] = 512 * (int((state >> 4) != 0) - int((state & 15) != 0));
    }

private:
    using Readout = std::array<int, 16>;
    Readout by_match[11 * 9]{}, by_prefix[16 * 256]{};

    static int predict(const Network& weights, const Network& signals, int prior) {
        // The inputs have L1 norm below 108000, even at full match strength.
        int sum = prior;
        for (unsigned i = 0; i < signals.size(); ++i) sum += weights[i] * signals[i];
        return std::clamp(sum >> 13, -Tables::limit, Tables::limit);
    }

    static void train(Network& weights, const Network& signals, int error) {
        // Even the strongest match signal (12 * 256) rounds to a zero update here.
        if (error >= -42 && error <= 42) return;
        for (unsigned i = 0; i < signals.size(); ++i) {
            int delta = (error * signals[i] + (1 << 17)) >> 18;
            weights[i] = std::clamp(weights[i] + delta, -14900, 14900);
        }
    }

public:
    template<bool reading>
    int mix(RangeCoder<reading>& coder, const std::array<std::uint32_t, 31>& keys, unsigned position,
            unsigned prefix, int order, int strength, int actual, Network& signals,
            std::array<Network*, 6> weights) {
        signals.back() = 256;
        int prior = 4000 * signals[31];
        for (int i = 0; i < 32; ++i) prior += signals[i] * 320;
        Readout hidden;
        int probabilities[6], total = 0;
        for (int i = 0; i < 6; ++i) {
            hidden[i] = predict(*weights[i], signals, prior);
            probabilities[i] = tables.probability(hidden[i]);
            hidden[i + 6] = (probabilities[i] - 32768) >> 6;
            total += hidden[i];
        }
        hidden[12] = signals[31];
        hidden[13] = 256;
        hidden[14] = signals[0];
        hidden[15] = signals[1];

        auto& match = by_match[strength * 9 + order];
        auto& byte = by_prefix[(keys[1] >> 4) * 256 + prefix];
        std::int64_t sum = 0;
        for (unsigned i = 0; i < hidden.size(); ++i)
            sum += std::int64_t(match[i] + byte[i]) * hidden[i];
        int score = total / 6 + int(sum >> 16);
        int probability = tables.probability(score);
        int bit = code<6>(coder, keys, prefix, score, probability, actual);

        int target = bit << 16, error = target - probability;
        for (unsigned i = 0; i < hidden.size(); ++i) {
            int delta = (error * hidden[i] + (1 << 18)) >> 19;
            match[i] = std::clamp(match[i] + delta, -100000, 100000);
            byte[i] = std::clamp(byte[i] + delta, -100000, 100000);
        }
        // Start each neuron independently. Once the output layer has seen
        // enough data, favor its error and reduce the step on longer blocks.
        for (int i = 0; i < 6; ++i) {
            int update = target - probabilities[i];
            if (position >= 256u << 10)
                update = (update + 7 * error) >> 5;
            else if (position >= 64u << 10)
                update = (update + 3 * error) >> 3;
            train(*weights[i], signals, update);
        }
        return bit;
    }
};

} // namespace shove
