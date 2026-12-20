#pragma once
#include "EurocTypes.h"
#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <deque>
#include <string>

struct GravityInitialization {
    bool valid = false;
    std::string reason;
    Eigen::Vector3d mean = Eigen::Vector3d::Zero();
    double gyro_rms = 0.0;
    double block_std = 0.0;
    double observed_span = 0.0;
    int samples = 0; };

inline GravityInitialization initializeGravity(
    const std::deque<IMUMeasurement>& imu, double t0, double duration) {
    GravityInitialization result;
    if (!std::isfinite(t0) || !std::isfinite(duration) || duration < 0.1 || duration > 2.0) {result.reason = "invalid window"; return result;}
    const double end = t0 + duration;
    if (imu.empty() || imu.back().timestamp < end) { result.reason = "incomplete IMU window"; return result;}
    std::array<Eigen::Vector3d,5> means;
    for(auto& mean:means) mean.setZero();
    std::array<int,5> counts{};
    Eigen::Quaterniond transport = Eigen::Quaterniond::Identity();
    Eigen::Vector3d previous_gyro = Eigen::Vector3d::Zero();
    double previous_time = t0, first_time = 0.0, last_time = 0.0, gyro_sum = 0.0;
    bool have_previous = false;
    for(const auto& sample:imu) {
        if(sample.timestamp < t0 || sample.timestamp >= end) continue;
        if(!std::isfinite(sample.timestamp) || !sample.acc.allFinite() || !sample.gyr.allFinite() ||sample.timestamp < previous_time) {
            result.reason = "invalid IMU sample"; return result;}
        if(!have_previous) first_time = sample.timestamp;
        const double dt = sample.timestamp - previous_time;
        const Eigen::Vector3d omega = have_previous ?
            Eigen::Vector3d(0.5*(previous_gyro + sample.gyr)) : sample.gyr;
        const double angle = omega.norm()*dt;
        if(angle > 1e-12) transport = (transport * Eigen::Quaterniond( Eigen::AngleAxisd(angle, omega.normalized()))).normalized();
        const Eigen::Vector3d acceleration_at_t0 = transport * sample.acc;
        const int bin = std::min(4,static_cast<int>(5*(sample.timestamp-t0)/duration));
        means[bin] += acceleration_at_t0; ++counts[bin];
        result.mean += acceleration_at_t0; gyro_sum += sample.gyr.squaredNorm();
        ++result.samples;
        previous_time=last_time=sample.timestamp; previous_gyro=sample.gyr; have_previous=true;}
    result.observed_span=last_time-first_time;
    if(result.samples<20 || result.observed_span<0.8*duration) {
        result.reason="too little IMU coverage"; return result;  }
    result.mean/=result.samples;
    result.gyro_rms=std::sqrt(gyro_sum/result.samples);
    Eigen::Vector3d block_mean=Eigen::Vector3d::Zero();
    for(int b=0;b<5;++b) {
        if(counts[b]<3) { result.reason="sparse IMU block"; return result; }
        means[b]/=counts[b]; block_mean+=means[b]/5.;  }
    for(const auto& mean:means) result.block_std+=(mean-block_mean).squaredNorm()/5.;
    result.block_std=std::sqrt(result.block_std);
    if(result.gyro_rms>0.15) result.reason="angular motion too high";
    else if(std::abs(result.mean.norm()-9.81)>0.5) result.reason="mean acceleration inconsistent with gravity";
    else if(result.block_std>0.5) result.reason="changing acceleration";
    else {result.valid=true; result.reason="low-motion IMU window accepted";}
    return result; }
