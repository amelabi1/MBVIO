#pragma once

#include "EurocTypes.h"
#include "State.h"
#include <string>
#include <fstream>
#include <vector>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>

struct GTRawEntry {
    double timestamp;
    Eigen::Vector3d p;
    Eigen::Quaterniond q;
    Eigen::Vector3d v;
    Eigen::Vector3d b_w;
    Eigen::Vector3d b_a; };

class EurocReader {
public:
    EurocReader(const std::string& path);
    bool getNextIMU(IMUMeasurement& data);
    bool getNextImage(ImageMeasurement& data);
    const std::vector<GTRawEntry>& getAllGroundTruth() const;
    State getGroundTruthState(double timestamp);

private:
    std::string rootPath;
    std::ifstream imuFile;
    std::ifstream imageFile;
    std::vector<GTRawEntry> gt_database;
    void loadGroundTruth();
    Eigen::Vector3d currentBiasAcc;
    Eigen::Vector3d currentBiasGyr;
    void updateBiasVariables(double t);
};
