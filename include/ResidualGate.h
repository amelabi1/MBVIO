#pragma once
#include <Eigen/Dense>
#include <cmath>
#include <stdexcept>

namespace residual_gate {
enum class Mode { Disabled, Enabled };
struct Options {
    Mode mode = Mode::Disabled;
    double threshold = 0.01;
};
inline void validate(const Options& o) {
    if (o.mode == Mode::Enabled && (!std::isfinite(o.threshold) || o.threshold < 0.0))
        throw std::invalid_argument("Residual threshold must be finite and nonnegative");
}
inline double residual(const Eigen::Vector3d& b, const Eigen::Vector3d& bd,
                       const Eigen::Vector3d& omega_C, const Eigen::Vector3d& v_C) {
    return b.cross(bd + omega_C.cross(b)).dot(v_C);
}
inline bool accepts(double residual, const Options& o) {
    validate(o);
    return o.mode == Mode::Disabled || (std::isfinite(residual) && std::abs(residual) <= o.threshold);
}
}
