#pragma once
#include "TrajectoryAlignment.h"
#include "LiveRigidAlignment.h"
#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <string>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
class TrajectoryVisualizer {
public:
    TrajectoryVisualizer();
    ~TrajectoryVisualizer();
    void setFullTrajectoryView(const std::vector<Eigen::Vector3d>& trajectory,
                               bool lock_camera);
    void setDisplayAlignment(const Sim3Alignment& alignment);
    void setPositionErrorAxisMaximum(double maximum);
    bool loadCameraView(const std::string& path, bool lock_camera = true);
    void setCameraViewSavePath(const std::string& path);
    TrajectoryVisualizer(const TrajectoryVisualizer&) = delete;
    TrajectoryVisualizer& operator=(const TrajectoryVisualizer&) = delete;
    void update(const Eigen::Vector3d& p_est, const Eigen::Matrix3d& R_est,
                const Eigen::Vector3d& p_gt, const Eigen::Matrix3d& R_gt,
                const cv::Mat& frontend_image = cv::Mat(),
                const std::vector<cv::Point2f>& tracked_pixels = {},
                const std::string& sequence_name = "",
                double dataset_time = 0.0,
                const Eigen::Matrix4d& camera_extrinsic = Eigen::Matrix4d::Identity(),
                bool valid_ground_truth = true);
private:
    void threadLoop();
    void render();
    void drawAxes(const Eigen::Vector3d& p, const Eigen::Matrix3d& R);
    void fitView(bool include_full_trajectory);
    bool saveCameraView();
    void toggleCameraLock();
    static void keyboardCallback(unsigned char key, int x, int y);
    static void displayCallback();
    static void reshapeCallback(int w, int h);
    static void mouseClickCallback(int button, int state, int x, int y);
    static void mouseMotionCallback(int x, int y);
    static TrajectoryVisualizer* instance;
    std::atomic<bool> running{false};
    std::thread render_thread;
    std::mutex data_mutex;
    Eigen::Matrix4d camera_extrinsic_B = Eigen::Matrix4d::Identity();
    cv::Mat frontend_rgb;
    std::string sequence_label;
    double image_dataset_time = 0.0;
    unsigned int frontend_texture = 0;
    std::size_t uploaded_image_version = 0;
    std::vector<Eigen::Vector3d> raw_path_est;
    std::vector<Eigen::Vector3d> path_gt;
    std::vector<Eigen::Vector3d> display_path_est;
    std::vector<Eigen::Vector2d> position_error_history;
    Eigen::Vector3d raw_current_p_est = Eigen::Vector3d::Zero();
    Eigen::Vector3d raw_current_p_gt = Eigen::Vector3d::Zero();
    Eigen::Vector3d display_current_p_est = Eigen::Vector3d::Zero();
    Eigen::Vector3d display_current_p_gt = Eigen::Vector3d::Zero();
    Eigen::Matrix3d raw_current_R_est = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d raw_current_R_gt = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d display_current_R_est = Eigen::Matrix3d::Identity();
    Eigen::Matrix3d display_current_R_gt = Eigen::Matrix3d::Identity();
    LiveRigidAlignment live_alignment;
    double last_alignment_time = 0.0;
    SE3Alignment current_alignment;
    double display_scale = 1.0;
    bool fixed_display_alignment = false;
    double position_error_axis_max = 0.5;
    Eigen::Vector3d cam_focus = Eigen::Vector3d::Zero();
    float cam_dist = 20.0f;
    float cam_azimuth = 45.0f;
    float cam_elevation = 30.0f;
    std::vector<Eigen::Vector3d> fit_reference_path;
    std::string camera_view_save_path;
    bool fit_view_pending = false;
    bool camera_locked = false;
    bool left_click_down = false;
    bool right_click_down = false;
    int prev_mouse_x = 0;
    int prev_mouse_y = 0;
    bool camera_initialized = false;
    std::size_t update_count = 0;
};
