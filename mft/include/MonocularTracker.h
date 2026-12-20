#pragma once
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include <vector>
#include <unordered_map>
#include <deque>
#include "MonocularTrackerConfig.h"
#include "EurocTypes.h"
#include "FrameTiming.h"

struct TrackedLandmark {
    int id;
    cv::Point2f px_left;
    Eigen::Vector3d p_cam_rect;
    int lifetime;
    float forward_backward_error;
    float detector_response;
    bool has_middle_bearing_derivative = false;
    Eigen::Vector3d unit_bearing_C = Eigen::Vector3d::Zero();
    Eigen::Vector3d unit_bearing_derivative_C = Eigen::Vector3d::Zero();
    Eigen::Vector2d pixel_current = Eigen::Vector2d::Zero();
    Eigen::Vector2d pixel_previous = Eigen::Vector2d::Zero();
    Eigen::Vector2d pixel_previous2 = Eigen::Vector2d::Zero();
    double time_current = 0.0;
    double time_previous = 0.0;
    double time_previous2 = 0.0;
};

struct TrackerOutput {
    std::vector<TrackedLandmark> landmarks;
};

struct Feature {
    enum Status { CANDIDATE, ACTIVE } status;

    int id;
    cv::Point2f px_left;
    Eigen::Vector3d p_cam_rect;
    int lifetime;
    bool has_bearing;
    float forward_backward_error;
    float detector_response;
};

class MonocularTracker {
    void replenishFeatures();
public:
    MonocularTracker();
    const cv::Mat& rectifiedImage() const { return cur_left_; }
    void setTiming(frame_timing::Frame* timing) { timing_ = timing; }

    bool loadConfig(const std::string& config_file_path);

    void setCameraParams(const cv::Mat& K_l, const cv::Mat& D_l,
                         const Eigen::Matrix4d& T_body_left,
                         const cv::Size& img_size);

    TrackerOutput processMonocular(const cv::Mat& img_left, double timestamp,
                                   const std::deque<IMUMeasurement>& imu_buffer);

private:
    frame_timing::Frame* timing_ = nullptr;
    void detectNewFeatures(int max_to_add = -1);
    void trackFeaturesTemporal();
    void updateMonocularBearings();
    void removeLandmarksTooClose();
    void promoteCandidates();
    void updatePixelHistories(double timestamp);
    std::vector<cv::Point2f> predictPixelsFromIMU(const std::vector<cv::Point2f>& prev_pts) const;
    void integrateGyroBuffer(const std::deque<IMUMeasurement>& imu_buffer, double t_prev, double t_curr);
    std::vector<TrackedLandmark> collectActiveLandmarks() const;
    Eigen::Matrix3d R_cam_prev_to_cur_rect_ = Eigen::Matrix3d::Identity();
    double prev_frame_timestamp_ = 0.0;
    MonocularTrackerConfig config_;
    cv::Mat cur_left_;
    cv::Mat prev_left_;
    cv::Mat rectified_buffer_;
    std::vector<cv::Mat> previous_pyramid_, current_pyramid_;
    bool previous_pyramid_valid_ = false, current_pyramid_valid_ = false;
    int pyramid_window_ = -1, pyramid_levels_ = -1;
    std::unordered_map<int, Feature> features_;
    struct TimedPixel {
        double timestamp;
        Eigen::Vector2d pixel;
    };
    std::unordered_map<int, std::deque<TimedPixel>> pixel_histories_;
    int next_feature_id_;
    Eigen::Matrix4d T_body_left_;
    cv::Mat map_l1_, map_l2_;
    Eigen::Matrix3d P_l_K_;
    Eigen::Matrix3d P_l_K_inv_;
    bool low_feature_mode_active_ = false;

    int current_klt_win_size_ = -1;
};
