#pragma once
#include "TrajectoryAlignment.h"
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
class LiveRigidAlignment {
public:
    void add(const Eigen::Vector3d& estimated, const Eigen::Vector3d& reference) {
        ++count_;
        const Eigen::Vector3d de = estimated - mean_est_;
        const Eigen::Vector3d dr = reference - mean_ref_;
        mean_est_ += de / static_cast<double>(count_);
        mean_ref_ += dr / static_cast<double>(count_);
        cross_ += de * (reference - mean_ref_).transpose();
        spread_est_ += de * (estimated - mean_est_).transpose();
        spread_ref_ += dr * (reference - mean_ref_).transpose();
    }
    bool target(SE3Alignment& result) const {
        if (count_ < 30) return false;
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> se(spread_est_ / count_);
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> sr(spread_ref_ / count_);
        if (se.info() != Eigen::Success || sr.info() != Eigen::Success ||
            se.eigenvalues()(1) < 0.0025 || sr.eigenvalues()(1) < 0.0025)
            return false;
        const Eigen::Matrix3d& h = cross_;
        Eigen::Matrix4d horn;
        const Eigen::Vector3d skew_part(h(1,2)-h(2,1), h(2,0)-h(0,2), h(0,1)-h(1,0));
        horn(0,0) = h.trace();
        horn.block<1,3>(0,1) = skew_part.transpose();
        horn.block<3,1>(1,0) = skew_part;
        horn.block<3,3>(1,1) = h + h.transpose() - h.trace()*Eigen::Matrix3d::Identity();
        const Eigen::SelfAdjointEigenSolver<Eigen::Matrix4d> solver(horn);
        if (solver.info() != Eigen::Success) return false;
        const Eigen::Vector4d q = solver.eigenvectors().col(3);
        result.R = Eigen::Quaterniond(q(0), q(1), q(2), q(3)).normalized().toRotationMatrix();
        result.t = mean_ref_ - result.R * mean_est_;
        result.valid = result.R.allFinite() && result.t.allFinite();
        return result.valid;
    }
private:
    std::size_t count_ = 0;
    Eigen::Vector3d mean_est_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d mean_ref_ = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cross_ = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d spread_est_ = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d spread_ref_ = Eigen::Matrix3d::Zero();
};
inline void smoothDisplayAlignment(SE3Alignment& current, const SE3Alignment& target, double dt) {
    dt = std::clamp(dt, 0.001, 0.2);
    const double alpha = 1.0 - std::exp(-dt / 1.0);
    const Eigen::Quaterniond before(current.R), after(target.R);
    const double angle = before.angularDistance(after);
    const double rotation_fraction = angle > 1e-12
        ? std::min(alpha, (10.0 * std::acos(-1.0) / 180.0) * dt / angle) : alpha;
    current.R = before.slerp(rotation_fraction, after).normalized().toRotationMatrix();
    Eigen::Vector3d translation_step = alpha * (target.t - current.t);
    const double maximum_step = 0.25 * dt;
    if (translation_step.norm() > maximum_step)
        translation_step *= maximum_step / translation_step.norm();
    current.t += translation_step;
    current.valid = true;
}
