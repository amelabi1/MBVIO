#include "CovariancePropagation.h"
#include "RepropagationDiagnostics.h"
#include <cmath>
#include <unsupported/Eigen/MatrixFunctions>

namespace covariance_propagation {
DiscreteNoise vanLoan(const Matrix6& A, const Matrix6& V, double dt) {
    Eigen::Matrix<double, 12, 12> block = Eigen::Matrix<double, 12, 12>::Zero();
    block.topLeftCorner<6, 6>() = A;
    block.topRightCorner<6, 6>() = V;
    block.bottomRightCorner<6, 6>() = -A.transpose();
    using namespace repropagation_diagnostics;
    if (active) {
        const double norm = (block * dt).cwiseAbs().colwise().sum().maxCoeff();
        unsigned index = norm < 1.495585217958292e-2 ? 0 :
            norm < 2.539398330063230e-1 ? 1 :
            norm < 9.504178996162932e-1 ? 2 :
            norm < 2.097847961257068 ? 3 : 4;
        ++active->pade_steps[index];
        if (index == 4) { int count; std::frexp(norm/5.371920351148152, &count);
            active->squarings += std::max(0, count); }
    }
    auto diagnostic_start = active ? Clock::now() : Clock::time_point{};
    const Eigen::Matrix<double, 12, 12> exponential = (block * dt).exp();
    record(2, diagnostic_start);
    diagnostic_start = active ? Clock::now() : Clock::time_point{};
    DiscreteNoise result;
    result.Phi = exponential.topLeftCorner<6, 6>();
    result.Qd = exponential.topRightCorner<6, 6>() * result.Phi.transpose();
    result.Qd = (0.5 * (result.Qd + result.Qd.transpose())).eval();
    record(3, diagnostic_start);
    return result;
}
}
