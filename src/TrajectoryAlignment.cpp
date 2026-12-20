#include "TrajectoryAlignment.h"

#include <cmath>
#include <limits>

namespace {

constexpr double kMinSpreadSquared = 0.01;
constexpr double kRotationTolerance = 1e-9;

Sim3Alignment makeInvalidSim3Alignment() {
    return Sim3Alignment{};
}

SE3Alignment makeInvalidAlignment() {
    return SE3Alignment{};
}

bool isFiniteVector(const Eigen::Vector3d& vector) {
    return vector.allFinite();
}

bool isValidRotation(const Eigen::Matrix3d& rotation) {
    if (!rotation.allFinite()) {
        return false;
    }

    const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();
    const Eigen::Matrix3d orthogonality = rotation.transpose() * rotation;
    if (!orthogonality.allFinite() || !orthogonality.isApprox(identity, kRotationTolerance)) {
        return false;
    }

    const double determinant = rotation.determinant();
    return std::isfinite(determinant) && std::abs(determinant - 1.0) <= kRotationTolerance;
}

}

Sim3Alignment alignUmeyamaSim3(const std::vector<Eigen::Vector3d>& estimated,
                               const std::vector<Eigen::Vector3d>& reference) {
    if (estimated.size() != reference.size() || estimated.empty() || estimated.size() < 20) {
        return makeInvalidSim3Alignment();
    }

    for (std::size_t i = 0; i < estimated.size(); ++i) {
        if (!isFiniteVector(estimated[i]) || !isFiniteVector(reference[i])) {
            return makeInvalidSim3Alignment();
        }
    }

    Eigen::Vector3d mu_est = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_ref = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < estimated.size(); ++i) {
        mu_est += estimated[i];
        mu_ref += reference[i];
    }

    const double num_points = static_cast<double>(estimated.size());
    mu_est /= num_points;
    mu_ref /= num_points;

    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    double estimated_spread = 0.0;
    double reference_spread = 0.0;
    for (std::size_t i = 0; i < estimated.size(); ++i) {
        const Eigen::Vector3d estimated_centered = estimated[i] - mu_est;
        const Eigen::Vector3d reference_centered = reference[i] - mu_ref;
        H += reference_centered * estimated_centered.transpose();
        estimated_spread += estimated_centered.squaredNorm();
        reference_spread += reference_centered.squaredNorm();
    }

    if (!H.allFinite() || estimated_spread < kMinSpreadSquared || reference_spread < kMinSpreadSquared) {
        return makeInvalidSim3Alignment();
    }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d V = svd.matrixV();
    if (!U.allFinite() || !V.allFinite()) {
        return makeInvalidSim3Alignment();
    }

    Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
    if ((U * V.transpose()).determinant() < 0.0) {
        D(2, 2) = -1.0;
    }

    const Eigen::Matrix3d R_align = U * D * V.transpose();
    const Eigen::Vector3d singular_values = svd.singularValues();
    const double scale =
        (singular_values.array() * D.diagonal().array()).sum() /
        estimated_spread;
    const Eigen::Vector3d t_align = mu_ref - scale * R_align * mu_est;

    if (!std::isfinite(scale) || scale <= 0.0 ||
        !isFiniteVector(t_align) || !isValidRotation(R_align)) {
        return makeInvalidSim3Alignment();
    }

    Sim3Alignment alignment;
    alignment.scale = scale;
    alignment.R = R_align;
    alignment.t = t_align;
    alignment.valid = true;
    alignment.num_points = estimated.size();
    return alignment;
}

SE3Alignment alignUmeyamaSE3(const std::vector<Eigen::Vector3d>& estimated,
                             const std::vector<Eigen::Vector3d>& reference) {
    if (estimated.size() != reference.size() || estimated.empty() || estimated.size() < 3) {
        return makeInvalidAlignment();
    }

    for (std::size_t i = 0; i < estimated.size(); ++i) {
        if (!isFiniteVector(estimated[i]) || !isFiniteVector(reference[i])) {
            return makeInvalidAlignment();
        }
    }

    Eigen::Vector3d mu_est = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_ref = Eigen::Vector3d::Zero();
    for (std::size_t i = 0; i < estimated.size(); ++i) {
        mu_est += estimated[i];
        mu_ref += reference[i];
    }

    const double num_points = static_cast<double>(estimated.size());
    mu_est /= num_points;
    mu_ref /= num_points;

    Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
    double estimated_spread = 0.0;
    double reference_spread = 0.0;
    for (std::size_t i = 0; i < estimated.size(); ++i) {
        const Eigen::Vector3d estimated_centered = estimated[i] - mu_est;
        const Eigen::Vector3d reference_centered = reference[i] - mu_ref;
        H += reference_centered * estimated_centered.transpose();
        estimated_spread += estimated_centered.squaredNorm();
        reference_spread += reference_centered.squaredNorm();
    }

    if (!H.allFinite() || estimated_spread < kMinSpreadSquared || reference_spread < kMinSpreadSquared) {
        return makeInvalidAlignment();
    }

    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d V = svd.matrixV();
    if (!U.allFinite() || !V.allFinite()) {
        return makeInvalidAlignment();
    }

    Eigen::Matrix3d D = Eigen::Matrix3d::Identity();
    if ((U * V.transpose()).determinant() < 0.0) {
        D(2, 2) = -1.0;
    }

    const Eigen::Matrix3d R_align = U * D * V.transpose();
    const Eigen::Vector3d t_align = mu_ref - R_align * mu_est;

    if (!isFiniteVector(t_align) || !isValidRotation(R_align)) {
        return makeInvalidAlignment();
    }

    SE3Alignment alignment;
    alignment.R = R_align;
    alignment.t = t_align;
    alignment.valid = true;
    alignment.num_points = estimated.size();
    return alignment;
}
