#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Dense>

struct Sim3Alignment {
    double scale = 1.0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    bool valid = false;
    std::size_t num_points = 0;
};

struct SE3Alignment {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    bool valid = false;
    std::size_t num_points = 0;
};

Sim3Alignment alignUmeyamaSim3(const std::vector<Eigen::Vector3d>& estimated,
                               const std::vector<Eigen::Vector3d>& reference);
SE3Alignment alignUmeyamaSE3(const std::vector<Eigen::Vector3d>& estimated,
                             const std::vector<Eigen::Vector3d>& reference);
