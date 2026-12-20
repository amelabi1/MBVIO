#pragma once
#include "EurocReader.h"
#include "Observer.h"
#include "GravityInitialization.h"
#include <Eigen/Geometry>
#include <deque>
#include <limits>
#include <stdexcept>

struct StationaryStartup {
    State initial;
    double ready_time=0, candidate_time=0, confirmation_time=0, anchor_time=0;
    Eigen::Vector3d mean_acc=Eigen::Vector3d::Zero(), mean_gyro=Eigen::Vector3d::Zero();
    double accel_std=0, gyro_rms=0;
    int initial_samples=0;
    std::deque<IMUMeasurement> motion_window;
    int consecutive_motion=0;
    double first_motion_candidate=0;
};
inline StationaryStartup inspectStationaryStartup(const std::string& sequence,
                                                 double t0, const ObserverSettings& settings) {
    StationaryStartup s;
    s.ready_time=t0+0.5;
    s.candidate_time=s.confirmation_time=s.anchor_time=std::numeric_limits<double>::infinity();
    EurocReader scan(sequence); IMUMeasurement m; std::vector<IMUMeasurement> initial;
    while(scan.getNextIMU(m)) {
        if(m.timestamp<t0) continue;
        if(m.timestamp>=s.ready_time) break;
        initial.push_back(m);s.mean_acc+=m.acc;s.mean_gyro+=m.gyr;
    }
    if(initial.size()<80 || initial.back().timestamp-initial.front().timestamp<0.45)
        throw std::runtime_error("Startup requires 0.5 s initial IMU coverage");
    s.initial_samples=static_cast<int>(initial.size());
    s.mean_acc/=s.initial_samples;s.mean_gyro/=s.initial_samples;
    for(const auto& sample:initial)
        s.gyro_rms+=sample.gyr.squaredNorm();
    s.gyro_rms=std::sqrt(s.gyro_rms/s.initial_samples);
    std::deque<IMUMeasurement> gravity_samples(initial.begin(),initial.end());
    gravity_samples.push_back(m);
    const GravityInitialization gravity=initializeGravity(gravity_samples,t0,0.5);
    if(!gravity.valid)throw std::runtime_error("MBVIO gravity initialization rejected: "+gravity.reason);
    s.accel_std=gravity.block_std;
    if(std::abs(s.mean_acc.norm()-9.81)>0.5 || s.accel_std>0.5 || s.gyro_rms>0.15)
        throw std::runtime_error("Initial-rest assumption failed; refusing startup");
    s.initial.R=Eigen::Quaterniond::FromTwoVectors(gravity.mean.normalized(),Eigen::Vector3d::UnitZ()).normalized().toRotationMatrix();
    s.initial.p.setZero();s.initial.v.setZero();
    s.initial.eta=s.initial.R.transpose()*Eigen::Vector3d(0,0,-9.81);
    s.initial.P=initialObserverCovariance(settings);
    return s;
}
inline void observeStartupMotion(StationaryStartup& s, const IMUMeasurement& m) {
    if(std::isfinite(s.confirmation_time) || m.timestamp<s.ready_time)return;
    auto& motion_window=s.motion_window;
    motion_window.push_back(m);
    while(motion_window.size()>1 && motion_window.front().timestamp<m.timestamp-0.20)motion_window.pop_front();
    if(motion_window.back().timestamp-motion_window.front().timestamp<0.19)return;
    Eigen::Vector3d average_acc=Eigen::Vector3d::Zero(),average_gyro=Eigen::Vector3d::Zero();
    for(const auto& sample:motion_window){average_acc+=sample.acc;average_gyro+=sample.gyr;}
    average_acc/=motion_window.size();average_gyro/=motion_window.size();
    const bool changed=(average_gyro-s.mean_gyro).norm()>0.05 || (average_acc-s.mean_acc).norm()>0.30;
    if(changed){
        if(s.consecutive_motion==0)s.first_motion_candidate=m.timestamp;
        if(++s.consecutive_motion>=10){s.candidate_time=s.first_motion_candidate;s.confirmation_time=m.timestamp;s.anchor_time=std::max(s.ready_time,s.candidate_time-0.25);}
    }else s.consecutive_motion=0;
}
inline std::pair<int,double> replayStartup(Observer& observer,
    const std::deque<IMUMeasurement>& samples,double begin,double end) {
    if(end<begin)throw std::runtime_error("Invalid startup replay timestamps");
    if(samples.empty() || samples.front().timestamp>begin || samples.back().timestamp<end-0.006)
        throw std::runtime_error("Insufficient buffered startup IMU coverage");
    double time=begin, duration=0;int steps=0;IMUMeasurement last=samples.front();
    for(const auto& sample:samples) {
        if(sample.timestamp<=begin){last=sample;continue;}
        if(sample.timestamp>end)break;
        const double dt=sample.timestamp-time;
        if(dt>0){observer.propagate(sample,dt);++steps;duration+=dt;}
        time=sample.timestamp;last=sample;
    }
    if(end>time){observer.propagate(last,end-time);++steps;duration+=end-time;}
    return {steps,duration};
}
