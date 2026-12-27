#pragma once

#include <algorithm>
#include <future>
#include <stdexcept>

namespace shove::parallel {

// A full sort may need eight bytes of scratch space per input byte. Limit
// concurrent blocks separately from the workers sharing a single model.
constexpr unsigned blocks = 4;
constexpr unsigned limit = 6;

struct Budget {
    unsigned cpu = 1;
    bool gpu = false;
};

// The caller participates. All jobs finish before their captures go out of scope.
template<class Work>
inline void run(unsigned workers, Work work) {
    if (!workers || workers > limit) throw std::logic_error("invalid worker count");
    std::future<void> jobs[limit - 1];
    for (unsigned i = 1; i < workers; ++i) jobs[i - 1] = std::async(std::launch::async, work, i);
    work(0);
    for (unsigned i = 1; i < workers; ++i) jobs[i - 1].get();
}

// Round-robin assignment keeps the model and stream layout independent
// of the CPU budget. Each job owns its output slot.
template<class Work>
inline void for_each(unsigned count, unsigned budget, Work work) {
    if (!count) return;
    auto workers = std::clamp(budget, 1u, std::min(count, limit));
    run(workers, [&](unsigned id) {
        for (; id < count; id += workers) work(id);
    });
}

} // namespace shove::parallel
