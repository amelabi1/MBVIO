#pragma once
#include <array>
#include <chrono>
namespace repropagation_diagnostics {
struct Data {
    std::array<double, 4> ms{};
    std::array<unsigned, 5> pade_steps{};
    unsigned squarings = 0;
};
inline thread_local Data* active = nullptr;
using Clock = std::chrono::steady_clock;
inline void record(unsigned index, Clock::time_point start) {
    if (active) active->ms[index] += std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}
}
