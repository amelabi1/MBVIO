#pragma once

#include <string>
#include <Eigen/Core>
#include <opencv2/opencv.hpp>

struct IMUMeasurement {
    double timestamp;
    Eigen::Vector3d gyr;
    Eigen::Vector3d acc;
};

struct ImageMeasurement {
    double timestamp;
    std::string filename;
    cv::Mat image;
};

