#pragma once

#include "EurocTypes.h"
#include "State.h"
#include "ResidualGate.h"
#ifdef MBVIO_FRAME_TIMING
#include "FrameTiming.h"
#endif

#include <Eigen/Dense>
#include <vector>
#include <limits>
#include <cmath>
#include <stdexcept>
#include <string>

struct ObserverSettings {
    double gyro_noise_density = 1.6968e-4;
    double accel_noise_density = 2e-3;
    double process_noise_floor_v = 1e-8;
    double process_noise_floor_eta = 1e-8;
    double measurement_covariance_floor = 1e-12;
    double pixel_noise_std = 2.0;
    double initial_covariance = 1e-2;
    double initial_covariance_velocity = std::numeric_limits<double>::quiet_NaN();
    double initial_covariance_eta = std::numeric_limits<double>::quiet_NaN();
    double attitude_gain = 0.0;
    std::string covariance_propagation = "van_loan";
    std::string covariance_correction = "joseph";
    residual_gate::Options residual_gate;
    bool automatic_residual_gate_adaptation = true;
};
struct PixelDerivativeInput {
    Eigen::Vector2d current = Eigen::Vector2d::Zero();
    Eigen::Vector2d previous = Eigen::Vector2d::Zero();
    Eigen::Vector2d previous2 = Eigen::Vector2d::Zero();
    double current_time = 0.0;
    double previous_time = 0.0;
    double previous2_time = 0.0; };

inline Eigen::Matrix<double,6,6> initialObserverCovariance(const ObserverSettings& settings) {
    const double v = std::isnan(settings.initial_covariance_velocity) ?
        settings.initial_covariance : settings.initial_covariance_velocity;
    const double eta = std::isnan(settings.initial_covariance_eta) ?
        settings.initial_covariance : settings.initial_covariance_eta;
    if (!std::isfinite(v) || !std::isfinite(eta) || v<=0 || eta<=0)
        throw std::invalid_argument("Initial velocity and gravity covariances must be finite and positive");
    Eigen::Matrix<double,6,6> P=Eigen::Matrix<double,6,6>::Zero();
    P.block<3,3>(0,0)=v*Eigen::Matrix3d::Identity();
    P.block<3,3>(3,3)=eta*Eigen::Matrix3d::Identity();
    return P; }

class Observer {
public:
    explicit Observer(const ObserverSettings& settings = ObserverSettings{});

    void setState(const State& initial_state);
    const State& state() const { return state_; }

    void propagate(
        const IMUMeasurement& imu,
        double dt);

    void update(const std::vector<Eigen::Vector3d>& unit_bearings_C,
                const std::vector<Eigen::Vector3d>& unit_bearing_derivatives_C,
                const std::vector<double>& weights,
                const Eigen::Matrix3d& R_BC,
                const Eigen::Vector3d& p_BC,
                const Eigen::Vector3d& omega_B,
                double gyro_variance,
                const Eigen::Matrix3d& K_inv,
                const std::vector<PixelDerivativeInput>& pixel_inputs
#ifdef MBVIO_FRAME_TIMING
                , frame_timing::Frame* timing = nullptr
#endif
                );

    void resetGateRejectionStreak() { consecutive_gate_rejections_ = 0; }
    void setResidualGateEnabled(bool enabled) {
        settings_.residual_gate.mode = enabled
            ? residual_gate::Mode::Enabled : residual_gate::Mode::Disabled; }

private:

    Eigen::MatrixXd constructQBar(
        const std::vector<Eigen::Vector3d>& unit_bearings_C,
        const std::vector<Eigen::Vector3d>& unit_bearing_derivatives_C,
        const Eigen::Vector3d& omega_C) const;

    ObserverSettings settings_;
    State state_;
    int consecutive_gate_rejections_ = 0;
    int gate_threshold_stage_ = 0;
};
