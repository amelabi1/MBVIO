#pragma once

#include <Eigen/Core>

namespace covariance_propagation {
using Matrix6 = Eigen::Matrix<double, 6, 6>;

struct DiscreteNoise {
    Matrix6 Phi;
    Matrix6 Qd;
};

DiscreteNoise vanLoan(const Matrix6& A, const Matrix6& V, double dt);
}
