#include "Observer.h"
#include "MeasurementCovariance.h"
#include "RepropagationDiagnostics.h"
#include "CovariancePropagation.h"
#include <stdexcept>
#include <Eigen/Geometry>
#include <algorithm>
#include <cassert>
#include <cmath>

namespace {
Eigen::Matrix3d skew(const Eigen::Vector3d& x)
{ Eigen::Matrix3d m;
    m << 0.0,-x.z(),x.y(), x.z(),0.0,-x.x(), -x.y(),x.x(),0.0;
    return m;}

Eigen::Matrix<double,6,6> processNoise(
    const Eigen::Vector3d& velocity,const Eigen::Vector3d& eta,
    double gyro_density,double accel_density,
    double velocity_floor,double eta_floor) {
    Eigen::Matrix<double,6,6> G=Eigen::Matrix<double,6,6>::Zero();
    G.block<3,3>(0,0)=-skew(velocity);
    G.block<3,3>(0,3)=-Eigen::Matrix3d::Identity();
    G.block<3,3>(3,0)=-skew(eta);
    Eigen::Matrix<double,6,6> noise=Eigen::Matrix<double,6,6>::Zero();
    noise.block<3,3>(0,0)=gyro_density*gyro_density*Eigen::Matrix3d::Identity();
    noise.block<3,3>(3,3)=accel_density*accel_density*Eigen::Matrix3d::Identity();
    Eigen::Matrix<double,6,6> V=G*noise*G.transpose();
    V.block<3,3>(0,0)+=velocity_floor*Eigen::Matrix3d::Identity();
    V.block<3,3>(3,3)+=eta_floor*Eigen::Matrix3d::Identity();
    return (0.5*(V+V.transpose())).eval();
}

struct PixelQLinearization {
    Eigen::Vector3d q;
    std::vector<Eigen::Matrix<double,3,2>> jacobians;};
PixelQLinearization linearizePixelQ(const PixelDerivativeInput& input, const Eigen::Matrix3d& K_inv,
                                    const Eigen::Vector3d& omega_C)
{
    const Eigen::Vector3d weights = measurement_covariance::middlePixelWeights(
        input.current_time, input.previous_time, input.previous2_time);
    const Eigen::Vector3d z(input.previous.x(), input.previous.y(), 1.0);
    const Eigen::Vector2d pixel_dot = weights.x()*input.current +
        weights.y()*input.previous + weights.z()*input.previous2;
    const Eigen::Vector3d z_dot(pixel_dot.x(), pixel_dot.y(), 0.0);
    const Eigen::Vector3d derivative_weights = weights;
    const Eigen::Vector3d bearing_weights(0.0, 1.0, 0.0);

    const Eigen::Vector3d r = K_inv*z;
    const Eigen::Vector3d r_dot = K_inv*z_dot;
    const double r_norm = r.norm();
    const Eigen::Vector3d bearing = r/r_norm;
    const Eigen::Matrix3d Pi = Eigen::Matrix3d::Identity()-bearing*bearing.transpose();
    const Eigen::Vector3d bearing_dot = Pi*r_dot/r_norm;
    const Eigen::Matrix<double,3,2> D = K_inv.leftCols<2>();
    const Eigen::Matrix<double,3,2> J_b_base = Pi*D/r_norm;
    const Eigen::Matrix3d J_bdot_r =  -((Pi*r_dot)*bearing.transpose()+bearing.dot(r_dot)*Pi+
          bearing*r_dot.transpose()*Pi)/(r_norm*r_norm);
    const Eigen::Matrix3d J_q_b = -skew(bearing_dot+omega_C.cross(bearing))+ skew(bearing)*skew(omega_C);

    PixelQLinearization result;
    result.q = bearing.cross(bearing_dot+omega_C.cross(bearing));
    result.jacobians.reserve(derivative_weights.size());
    for (std::size_t j=0; j<derivative_weights.size(); ++j) {
        const Eigen::Matrix<double,3,2> J_b = bearing_weights[j]*J_b_base;
        const Eigen::Matrix<double,3,2> J_bdot =  bearing_weights[j]*J_bdot_r*D + derivative_weights[j]*Pi*D/r_norm;
        result.jacobians.push_back( J_q_b*J_b + skew(bearing)*J_bdot);} return result; }}


Observer::Observer(const ObserverSettings& settings) : settings_(settings)
{
    residual_gate::validate(settings_.residual_gate);
    if (settings_.covariance_propagation != "euler" &&
        settings_.covariance_propagation != "van_loan") {
        throw std::invalid_argument("covariancePropagation must be 'euler' or 'van_loan'");
    }
    if (settings_.covariance_correction != "simple" &&
        settings_.covariance_correction != "joseph") {
        throw std::invalid_argument("covarianceCorrection must be 'simple' or 'joseph'");
    }
    if (!std::isfinite(settings_.gyro_noise_density) || settings_.gyro_noise_density<0 ||
         !std::isfinite(settings_.accel_noise_density) || settings_.accel_noise_density<0 ||
         !std::isfinite(settings_.process_noise_floor_v) || settings_.process_noise_floor_v<=0 ||
         !std::isfinite(settings_.process_noise_floor_eta) || settings_.process_noise_floor_eta<=0) {
        throw std::invalid_argument("IMU process noise requires finite nonnegative densities and strictly positive floor");}
    state_.P = initialObserverCovariance(settings_);
}

void Observer::setState(const State& initial_state)
{   state_ = initial_state;
    state_.P = 0.5 * (state_.P + state_.P.transpose());
}
void Observer::propagate( const IMUMeasurement& imu,  double dt)
{
    if (dt <= 0.0) {return; }
    using namespace repropagation_diagnostics;
    auto diagnostic_start = active ? Clock::now() : Clock::time_point{};
    const Eigen::Vector3d noise_velocity=state_.v;
    const Eigen::Vector3d noise_eta=state_.eta;
    Eigen::Vector3d sigma_R = Eigen::Vector3d::Zero();
    if (settings_.attitude_gain != 0.0 &&
        state_.eta.norm() > 1e-9) {
        const Eigen::Vector3d gravity_B = state_.R.transpose() * Eigen::Vector3d(0.0, 0.0, -9.81);
        if (gravity_B.norm() > 1e-9) { sigma_R = settings_.attitude_gain * state_.eta.cross(gravity_B);
        } }
    const Eigen::Vector3d omega_corrected = imu.gyr + sigma_R;
    const double angle = omega_corrected.norm() * dt;
    Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
    if (angle > 1e-12) {  dR = Eigen::AngleAxisd( angle, omega_corrected.normalized()).toRotationMatrix(); }
    const double gyro_angle = imu.gyr.norm() * dt;
    Eigen::Matrix3d dR_gyro = Eigen::Matrix3d::Identity();
    if (gyro_angle > 1e-12) {
        dR_gyro = Eigen::AngleAxisd(gyro_angle, imu.gyr.normalized()).toRotationMatrix(); }
    const Eigen::Vector3d v_dot =-skew(imu.gyr) * state_.v + state_.eta + imu.acc;
    const Eigen::Vector3d p_dot =state_.R * state_.v +skew(state_.R * sigma_R) * state_.p;

    state_.R = state_.R * dR;
    state_.p += p_dot * dt;
    state_.v += v_dot * dt;
    state_.eta = dR_gyro.transpose() * state_.eta;

    Eigen::Matrix<double, 6, 6> A = Eigen::Matrix<double, 6, 6>::Zero();
    A.block<3, 3>(0, 0) = -skew(imu.gyr);
    A.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
    A.block<3, 3>(3, 3) = -skew(imu.gyr);

    record(0, diagnostic_start);
    diagnostic_start = active ? Clock::now() : Clock::time_point{};
    const Eigen::Matrix<double, 6, 6> V = processNoise(noise_velocity, noise_eta, settings_.gyro_noise_density,
            settings_.accel_noise_density, settings_.process_noise_floor_v,
            settings_.process_noise_floor_eta);
    record(1, diagnostic_start);
    if (settings_.covariance_propagation == "van_loan") {
        const auto discrete = covariance_propagation::vanLoan(A, V, dt);
        diagnostic_start = active ? Clock::now() : Clock::time_point{};
        state_.P = (discrete.Phi * state_.P * discrete.Phi.transpose() + discrete.Qd).eval();
    } else {
        state_.P += (A * state_.P + state_.P * A.transpose() + V) * dt;
    }
    state_.P = 0.5 * (state_.P + state_.P.transpose());
    record(3, diagnostic_start);
}

Eigen::MatrixXd Observer::constructQBar(
    const std::vector<Eigen::Vector3d>& unit_bearings_C,
    const std::vector<Eigen::Vector3d>& unit_bearing_derivatives_C,
    const Eigen::Vector3d& omega_C) const
{
    assert(unit_bearings_C.size() == unit_bearing_derivatives_C.size());

    Eigen::MatrixXd Q_bar(
        static_cast<Eigen::Index>(unit_bearings_C.size()), 3);
    for (std::size_t i = 0; i < unit_bearings_C.size(); ++i) {
        const Eigen::Vector3d& bearing_C = unit_bearings_C[i];
        const Eigen::Vector3d& bearing_dot_C = unit_bearing_derivatives_C[i];
        const Eigen::Vector3d q_i = skew(bearing_C) * (bearing_dot_C + skew(omega_C) * bearing_C);
        Q_bar.row(static_cast<Eigen::Index>(i)) = q_i.transpose(); }
    return Q_bar;
}

void Observer::update(
    const std::vector<Eigen::Vector3d>& unit_bearings_C,
    const std::vector<Eigen::Vector3d>& unit_bearing_derivatives_C,
    const std::vector<double>& weights,
    const Eigen::Matrix3d& R_BC,
    const Eigen::Vector3d& p_BC,
    const Eigen::Vector3d& omega_B,
    double gyro_variance,
    const Eigen::Matrix3d& K_inv,
    const std::vector<PixelDerivativeInput>& pixel_inputs
#ifdef MBVIO_FRAME_TIMING
    , frame_timing::Frame* timing
#endif
    ) {
#ifdef MBVIO_FRAME_TIMING
    frame_timing::Frame::Scope update_timing(timing, frame_timing::Phase::Preprocessing);
#endif
    if (pixel_inputs.size() != unit_bearings_C.size() ||
        unit_bearing_derivatives_C.size() != unit_bearings_C.size() ||
        weights.size() != unit_bearings_C.size())
        throw std::invalid_argument("Visual measurements, weights and pixels must have matching sizes");
    const std::size_t count = unit_bearings_C.size();
    if (count == 0) { resetGateRejectionStreak(); return; }
    const Eigen::Vector3d omega_C = R_BC.transpose() * omega_B;
    const Eigen::Vector3d velocity_C = R_BC.transpose() * (state_.v + omega_B.cross(p_BC));

    std::vector<Eigen::Vector3d> b;
    std::vector<Eigen::Vector3d> b_dot;
    std::vector<double> gamma;
    std::vector<std::size_t> selected_indices;
    selected_indices.reserve(count);
    b.reserve(count);
    b_dot.reserve(count);
    gamma.reserve(count);
    bool have_eligible_landmark = false;
    for (std::size_t i = 0; i < count; ++i) {
        if (!unit_bearings_C[i].allFinite() || !unit_bearing_derivatives_C[i].allFinite() || !std::isfinite(weights[i]) ||
            weights[i] <= 0.0 || unit_bearings_C[i].norm() < 1e-9) {
            continue; }
        have_eligible_landmark = true;
        const Eigen::Vector3d& bearing_C = unit_bearings_C[i];
        const Eigen::Matrix3d Pi = Eigen::Matrix3d::Identity() - bearing_C * bearing_C.transpose();
        const Eigen::Vector3d tangent_derivative = Pi * unit_bearing_derivatives_C[i];
        if (settings_.residual_gate.mode == residual_gate::Mode::Enabled &&
            !residual_gate::accepts(residual_gate::residual(bearing_C, tangent_derivative,
                omega_C, velocity_C), settings_.residual_gate)) continue;
        b.push_back(bearing_C);
        b_dot.push_back(tangent_derivative);
        gamma.push_back(weights[i]);
        selected_indices.push_back(i);
    }
    if (b.empty()) {
        if (have_eligible_landmark &&
            settings_.residual_gate.mode == residual_gate::Mode::Enabled &&
            settings_.automatic_residual_gate_adaptation) {
            if (gate_threshold_stage_ < 2) {
                ++consecutive_gate_rejections_;
                const int required_frames = gate_threshold_stage_ == 0 ? 2 : 3;
                if (consecutive_gate_rejections_ >= required_frames) {
                    const double next_threshold = gate_threshold_stage_ == 0 ? 0.015 : 0.02;
                    settings_.residual_gate.threshold = std::max(settings_.residual_gate.threshold, next_threshold);
                    ++gate_threshold_stage_;
                    resetGateRejectionStreak();
                }
            }
        } else resetGateRejectionStreak();
        return;
    }
    resetGateRejectionStreak();

#ifdef MBVIO_FRAME_TIMING
    update_timing.switchTo(frame_timing::Phase::Correction);
#endif
    Eigen::MatrixXd Q_bar = constructQBar(b, b_dot, omega_C);
    Eigen::Matrix3d M_C = Eigen::Matrix3d::Zero();
    for (Eigen::Index i = 0; i < Q_bar.rows(); ++i) {
        const Eigen::Vector3d q_i = Q_bar.row(i).transpose();
        M_C += gamma[static_cast<std::size_t>(i)] * q_i * q_i.transpose();
    }
    M_C = 0.5 * (M_C + M_C.transpose());
    if (!M_C.allFinite() || M_C.norm() < 1e-12) {
        return;
    }

    const Eigen::Matrix3d M_bar = R_BC * M_C * R_BC.transpose();

    const Eigen::Vector3d y_r = -M_bar * skew(omega_B) * p_BC;
    Eigen::Matrix<double, 3, 6> C = Eigen::Matrix<double, 3, 6>::Zero();
    C.block<3, 3>(0, 0) = M_bar;

    Eigen::Matrix<double, 6, 1> x_r;
    x_r << state_.v, state_.eta;
    const Eigen::Vector3d innovation = y_r - C * x_r;

    if (!(gyro_variance >= 0.0) || !std::isfinite(gyro_variance) ||
        !(settings_.pixel_noise_std > 0.0) || !std::isfinite(settings_.pixel_noise_std) ||
        !(settings_.measurement_covariance_floor > 0.0) ||
        !std::isfinite(settings_.measurement_covariance_floor)) {
        throw std::runtime_error("Invalid measurement covariance parameters");
    }
    Eigen::Matrix3d trm = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d Q_pixel_C = Eigen::Matrix3d::Zero();
    for (Eigen::Index i = 0; i < Q_bar.rows(); ++i) {
        const Eigen::Vector3d q_i = Q_bar.row(i).transpose();
        const Eigen::Vector3d& bearing_C = b[static_cast<std::size_t>(i)];
        const Eigen::Matrix3d H_i = (Eigen::Matrix3d::Identity() - bearing_C * bearing_C.transpose()) * R_BC.transpose();
        const Eigen::Matrix3d q_velocity_sensitivity =
            q_i.dot(velocity_C) * Eigen::Matrix3d::Identity()
            + q_i * velocity_C.transpose();
        trm += gamma[static_cast<std::size_t>(i)] * q_velocity_sensitivity * H_i;
        const PixelQLinearization pixel = linearizePixelQ(
            pixel_inputs[selected_indices[static_cast<std::size_t>(i)]], K_inv, omega_C);
        if ((pixel.q-q_i).norm() > 1e-8*(1.0+q_i.norm()))
            throw std::runtime_error("Pixel and bearing derivative mismatch");
        Eigen::Matrix3d Sigma_q = Eigen::Matrix3d::Zero();
        for (const auto& J_q : pixel.jacobians)
            Sigma_q += settings_.pixel_noise_std*settings_.pixel_noise_std *
                J_q*J_q.transpose();
        const Eigen::Matrix3d J_rq = -gamma[static_cast<std::size_t>(i)] *
            (q_i.dot(velocity_C)*Eigen::Matrix3d::Identity()+q_i*velocity_C.transpose());
        Q_pixel_C += J_rq*Sigma_q*J_rq.transpose();
    }
    const Eigen::Matrix3d H_gyro = M_bar * skew(p_BC) - R_BC * trm;
    Eigen::Matrix3d Q = R_BC*Q_pixel_C*R_BC.transpose() +
        gyro_variance * H_gyro * H_gyro.transpose() +
        settings_.measurement_covariance_floor * Eigen::Matrix3d::Identity();
    Q = 0.5 * (Q + Q.transpose());
    Eigen::Matrix3d S = C * state_.P * C.transpose() + Q;

    const Eigen::LDLT<Eigen::Matrix3d> factor(S);
    if (factor.info()!=Eigen::Success || !factor.isPositive())
        throw std::runtime_error("Q is not SPD");
    Eigen::Matrix<double, 6, 3> K =
        factor.solve((state_.P*C.transpose()).transpose()).transpose();
    const Eigen::Matrix<double, 6, 1> sigma = K * innovation;

    state_.v += sigma.segment<3>(0);
    state_.eta += sigma.segment<3>(3);

    const Eigen::Matrix<double, 6, 6> I =
        Eigen::Matrix<double, 6, 6>::Identity();
    const Eigen::Matrix<double, 6, 6> I_minus_KC = I - K * C;
    if (settings_.covariance_correction == "joseph") {
        const Eigen::Matrix<double, 6, 6> prior = state_.P;
        state_.P = I_minus_KC * prior * I_minus_KC.transpose() + K * Q * K.transpose();
    } else {
        state_.P = I_minus_KC * state_.P;
    }
    state_.P = 0.5 * (state_.P + state_.P.transpose());
}


