#include "TrajectoryVisualizer.h"
#include <GL/freeglut.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <unordered_set>
#include <array>
#include <limits>
namespace {
constexpr float kPi = 3.14159265358979323846f;
constexpr std::array<float, 3> kLightBlue = {188.0f / 255.0f, 202.0f / 255.0f, 214.0f / 255.0f};
constexpr std::array<float, 3> kMidBlue = {141.0f / 255.0f, 157.0f / 255.0f, 182.0f / 255.0f};
constexpr std::array<float, 3> kDarkBlue = {102.0f / 255.0f, 114.0f / 255.0f, 146.0f / 255.0f};
constexpr std::array<float, 3> kCream = {241.0f / 255.0f, 227.0f / 255.0f, 221.0f / 255.0f};
constexpr std::array<float, 3> kGroundTruthPink = {214.0f / 255.0f, 76.0f / 255.0f, 126.0f / 255.0f};
constexpr std::array<float, 3> kCameraOrange = {245.0f / 255.0f, 158.0f / 255.0f, 11.0f / 255.0f};
std::vector<Eigen::Vector3d> transformPoints(const std::vector<Eigen::Vector3d>& points,
                                            const SE3Alignment& alignment, double scale) {
    std::vector<Eigen::Vector3d> transformed;
    transformed.reserve(points.size());
    for (const Eigen::Vector3d& point : points) {
        transformed.push_back(scale * alignment.R * point + alignment.t);
    }
    return transformed;
}
void drawCameraMarker(const Eigen::Vector3d& position, const Eigen::Matrix3d& rotation) {
    const std::array<Eigen::Vector3d, 4> corners = {
        Eigen::Vector3d(-0.28, -0.18, 0.50), Eigen::Vector3d(0.28, -0.18, 0.50),
        Eigen::Vector3d(0.28, 0.18, 0.50), Eigen::Vector3d(-0.28, 0.18, 0.50)};
    glColor3fv(kCameraOrange.data());
    glLineWidth(2.5f);
    glBegin(GL_LINES);
    for (std::size_t i = 0; i < corners.size(); ++i) {
        const Eigen::Vector3d corner = position + rotation * corners[i];
        const Eigen::Vector3d next = position + rotation * corners[(i + 1) % corners.size()];
        glVertex3dv(position.data()); glVertex3dv(corner.data());
        glVertex3dv(corner.data()); glVertex3dv(next.data());
    }
    glEnd();
}
void screenText(float x, float y, const std::string& text,
                float r = kDarkBlue[0], float g = kDarkBlue[1], float b = kDarkBlue[2]) {
    glColor3f(r, g, b);
    glRasterPos2f(x, y);
    for (unsigned char character : text) glutBitmapCharacter(GLUT_BITMAP_HELVETICA_18, character);
}
void screenTextBold(float x, float y, const std::string& text,
                    float r = kDarkBlue[0], float g = kDarkBlue[1], float b = kDarkBlue[2]) {
    screenText(x, y, text, r, g, b);
    screenText(x + 1.0f, y, text, r, g, b);
}
void screenTextOutlined(float x, float y, const std::string& text,
                        float r, float g, float b) {
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx != 0 || dy != 0) {
                screenText(x + dx, y + dy, text, kCream[0], kCream[1], kCream[2]);
            }
        }
    }
    screenTextBold(x, y, text, r, g, b);
}
}
TrajectoryVisualizer* TrajectoryVisualizer::instance = nullptr;
TrajectoryVisualizer::TrajectoryVisualizer() {
    instance = this;
    running = true;
    cam_focus = Eigen::Vector3d::Zero();
    render_thread = std::thread(&TrajectoryVisualizer::threadLoop, this);
}
TrajectoryVisualizer::~TrajectoryVisualizer() {
    running = false;
    if (render_thread.joinable()) {
        render_thread.join();
    }
}
void TrajectoryVisualizer::setFullTrajectoryView(
    const std::vector<Eigen::Vector3d>& trajectory, bool lock_camera) {
    std::lock_guard<std::mutex> lock(data_mutex);
    fit_reference_path = trajectory;
    fit_view_pending = !fit_reference_path.empty();
    camera_locked = lock_camera;
}
void TrajectoryVisualizer::setDisplayAlignment(const Sim3Alignment& alignment) {
    if (!alignment.valid || !alignment.R.allFinite() || !alignment.t.allFinite() ||
        !std::isfinite(alignment.scale) || alignment.scale <= 0.0)
        throw std::invalid_argument("Invalid trajectory display alignment");
    std::lock_guard<std::mutex> lock(data_mutex);
    current_alignment.R = alignment.R;
    current_alignment.t = alignment.t;
    current_alignment.valid = true;
    display_scale = alignment.scale;
    fixed_display_alignment = true;
}
void TrajectoryVisualizer::setPositionErrorAxisMaximum(double maximum) {
    if (!std::isfinite(maximum) || maximum <= 0.0)
        throw std::invalid_argument("Invalid position error axis maximum");
    std::lock_guard<std::mutex> lock(data_mutex);
    position_error_axis_max = maximum;
}
bool TrajectoryVisualizer::loadCameraView(const std::string& path, bool lock_camera) {
    std::ifstream input(path);
    if (!input) return false;
    std::string key;
    Eigen::Vector3d focus;
    float distance = 0.0f, azimuth = 0.0f, elevation = 0.0f;
    if (!(input >> key) || key != "focus" ||
        !(input >> focus.x() >> focus.y() >> focus.z()) ||
        !(input >> key) || key != "distance" || !(input >> distance) ||
        !(input >> key) || key != "azimuth" || !(input >> azimuth) ||
        !(input >> key) || key != "elevation" || !(input >> elevation) ||
        !focus.allFinite() || !std::isfinite(distance) || distance <= 0.0f ||
        !std::isfinite(azimuth) || !std::isfinite(elevation)) return false;
    std::lock_guard<std::mutex> lock(data_mutex);
    cam_focus = focus;
    cam_dist = distance;
    cam_azimuth = azimuth;
    cam_elevation = std::max(-89.0f, std::min(89.0f, elevation));
    camera_initialized = true;
    fit_view_pending = false;
    camera_locked = lock_camera;
    return true;
}
void TrajectoryVisualizer::setCameraViewSavePath(const std::string& path) {
    std::lock_guard<std::mutex> lock(data_mutex);
    camera_view_save_path = path;
}
bool TrajectoryVisualizer::saveCameraView() {
    Eigen::Vector3d focus;
    float distance, azimuth, elevation;
    std::string path;
    {
        std::lock_guard<std::mutex> lock(data_mutex);
        focus = cam_focus;
        distance = cam_dist;
        azimuth = cam_azimuth;
        elevation = cam_elevation;
        path = camera_view_save_path;
    }
    if (path.empty()) return false;
    std::ofstream output(path);
    if (!output) return false;
    output << std::setprecision(17)
           << "focus " << focus.x() << ' ' << focus.y() << ' ' << focus.z() << '\n'
           << "distance " << distance << '\n'
           << "azimuth " << azimuth << '\n'
           << "elevation " << elevation << '\n';
    return static_cast<bool>(output);
}
void TrajectoryVisualizer::toggleCameraLock() {
    std::lock_guard<std::mutex> lock(data_mutex);
    camera_locked = !camera_locked;
    std::cout << "[Visualization] camera "
              << (camera_locked ? "locked" : "unlocked") << std::endl;
}
void TrajectoryVisualizer::update(const Eigen::Vector3d& p_est, const Eigen::Matrix3d& R_est,
                                  const Eigen::Vector3d& p_gt, const Eigen::Matrix3d& R_gt,
                                  const cv::Mat& frontend_image,
                                  const std::vector<cv::Point2f>& tracked_pixels,
                                  const std::string& sequence_name,
                                  double dataset_time,
                                  const Eigen::Matrix4d& camera_extrinsic,
                                  bool valid_ground_truth) {
    std::lock_guard<std::mutex> lock(data_mutex);
    if (!frontend_image.empty()) {
        cv::Mat annotated;
        cv::cvtColor(frontend_image, annotated, cv::COLOR_GRAY2RGB);
        for (const auto& point : tracked_pixels) {
            cv::circle(annotated, point, 6, cv::Scalar(20, 20, 20), 1, cv::LINE_AA);
            cv::circle(annotated, point, 5, cv::Scalar(255, 255, 0), -1, cv::LINE_AA);
        }
        frontend_rgb = std::move(annotated);
    }
    camera_extrinsic_B = camera_extrinsic;
    sequence_label = sequence_name;
    image_dataset_time = dataset_time;
    raw_path_est.push_back(p_est);
    path_gt.push_back(p_gt);
    ++update_count;
    raw_current_p_est = p_est;
    raw_current_R_est = R_est;
    raw_current_p_gt = p_gt;
    raw_current_R_gt = R_gt;
    if (!fixed_display_alignment) {
        live_alignment.add(p_est, p_gt);
        if (raw_path_est.size() == 1) {
            current_alignment.R = R_gt * R_est.transpose();
            current_alignment.t = p_gt - current_alignment.R * p_est;
            current_alignment.valid = true;
        } else {
            SE3Alignment target;
            if (live_alignment.target(target)) {
                smoothDisplayAlignment(current_alignment, target, dataset_time - last_alignment_time);
            }
        }
    }
    last_alignment_time = dataset_time;
    display_path_est = transformPoints(raw_path_est, current_alignment, display_scale);
    display_current_p_est = display_scale * current_alignment.R * raw_current_p_est + current_alignment.t;
    display_current_R_est = current_alignment.R * raw_current_R_est;
    display_current_p_gt = raw_current_p_gt;
    display_current_R_gt = raw_current_R_gt;
    if (valid_ground_truth) {
        if (!position_error_history.empty() && dataset_time <= position_error_history.back().x())
            position_error_history.clear();
        position_error_history.emplace_back(
            dataset_time, (display_current_p_est - display_current_p_gt).norm());
    }
    if (!camera_initialized) {
        cam_focus = 0.5 * (display_current_p_est + display_current_p_gt);
        cam_dist = 25.0f;
        camera_initialized = true;
    }
}
void TrajectoryVisualizer::threadLoop() {
    int argc = 1;
    char* argv[1] = {const_cast<char*>("VIO_Viz")};
    glutInit(&argc, argv);
    glutInitDisplayMode(GLUT_DOUBLE | GLUT_RGB | GLUT_DEPTH);
    glutInitWindowSize(1600, 900);
    glutCreateWindow("VIO trajectory visualizer");
    glClearColor(kLightBlue[0], kLightBlue[1], kLightBlue[2], 1.0f);
    glEnable(GL_DEPTH_TEST);
    glutDisplayFunc(TrajectoryVisualizer::displayCallback);
    glutReshapeFunc(TrajectoryVisualizer::reshapeCallback);
    glutMouseFunc(TrajectoryVisualizer::mouseClickCallback);
    glutMotionFunc(TrajectoryVisualizer::mouseMotionCallback);
    glutKeyboardFunc(TrajectoryVisualizer::keyboardCallback);
    while (running) {
        glutMainLoopEvent();
        glutPostRedisplay();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (frontend_texture) glDeleteTextures(1, &frontend_texture);
}
void TrajectoryVisualizer::render() {
    bool pending_fit = false;
    {
        std::lock_guard<std::mutex> lock(data_mutex);
        pending_fit = fit_view_pending;
        fit_view_pending = false;
    }
    if (pending_fit) fitView(true);
    cv::Mat image_copy;
    Eigen::Matrix4d camera_extrinsic_copy;
    std::string sequence_copy;
    double dataset_time_copy = 0.0;
    std::vector<Eigen::Vector3d> path_gt_copy;
    std::vector<Eigen::Vector3d> path_est_copy;
    std::vector<Eigen::Vector2d> position_error_copy;
    Eigen::Vector3d current_p_est;
    Eigen::Vector3d current_p_gt;
    Eigen::Matrix3d current_R_est;
    Eigen::Matrix3d current_R_gt;
    Eigen::Vector3d cam_focus_copy;
    float cam_dist_copy = 20.0f;
    float cam_azimuth_copy = 45.0f;
    float cam_elevation_copy = 30.0f;
    std::size_t update_count_copy = 0;
    double error_axis_max_copy = 0.5;
    double display_scale_copy = 1.0;
    {
        std::lock_guard<std::mutex> lock(data_mutex);
        image_copy = frontend_rgb;
        camera_extrinsic_copy = camera_extrinsic_B;
        sequence_copy = sequence_label;
        dataset_time_copy = image_dataset_time;
        path_gt_copy = path_gt;
        path_est_copy = display_path_est;
        position_error_copy = position_error_history;
        current_p_est = display_current_p_est;
        current_p_gt = display_current_p_gt;
        current_R_est = display_current_R_est;
        current_R_gt = display_current_R_gt;
        cam_focus_copy = cam_focus;
        cam_dist_copy = cam_dist;
        cam_azimuth_copy = cam_azimuth;
        cam_elevation_copy = cam_elevation;
        update_count_copy = update_count;
        error_axis_max_copy = position_error_axis_max;
        display_scale_copy = display_scale;
    }
    glutSetWindowTitle("MBVIO 3D trajectory");
    const int width = std::max(2, glutGet(GLUT_WINDOW_WIDTH));
    const int height = std::max(2, glutGet(GLUT_WINDOW_HEIGHT));
    const int panel_width = std::max(1, static_cast<int>(width * 0.45));
    const int trajectory_width = std::max(1, width - panel_width - 32);
    const int trajectory_height = std::max(1, height - 160);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_SCISSOR_TEST);
    glScissor(panel_width + 16, 80, trajectory_width, trajectory_height);
    glClearColor(1.0f, 1.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glClearColor(kLightBlue[0], kLightBlue[1], kLightBlue[2], 1.0f);
    glDisable(GL_SCISSOR_TEST);
    glViewport(panel_width + 16, 80, trajectory_width, trajectory_height);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0, static_cast<double>(trajectory_width) / trajectory_height, 0.1, 10000.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    const float x_offset = cam_dist_copy * std::cos(cam_elevation_copy * kPi / 180.0f) *
                           std::cos(cam_azimuth_copy * kPi / 180.0f);
    const float y_offset = cam_dist_copy * std::cos(cam_elevation_copy * kPi / 180.0f) *
                           std::sin(cam_azimuth_copy * kPi / 180.0f);
    const float z_offset = cam_dist_copy * std::sin(cam_elevation_copy * kPi / 180.0f);
    const float cam_x = cam_focus_copy.x() + x_offset;
    const float cam_y = cam_focus_copy.y() + y_offset;
    const float cam_z = cam_focus_copy.z() + z_offset;
    gluLookAt(cam_x, cam_y, cam_z,
              cam_focus_copy.x(), cam_focus_copy.y(), cam_focus_copy.z(),
              0.0, 0.0, 1.0);
    glLineWidth(0.6f);
    glBegin(GL_LINES);
    glColor3fv(kLightBlue.data());
    for (int i = -100; i <= 100; i += 2) {
        glVertex3f(static_cast<float>(i), -100.0f, 0.0f);
        glVertex3f(static_cast<float>(i), 100.0f, 0.0f);
        glVertex3f(-100.0f, static_cast<float>(i), 0.0f);
        glVertex3f(100.0f, static_cast<float>(i), 0.0f);
    }
    glEnd();
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    glColor3f(1.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(1.0f, 0.0f, 0.0f);
    glColor3f(0.0f, 1.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 1.0f, 0.0f);
    glColor3f(0.0f, 0.0f, 1.0f);
    glVertex3f(0.0f, 0.0f, 0.0f);
    glVertex3f(0.0f, 0.0f, 1.0f);
    glEnd();
    glLineWidth(2.2f);
    glColor3fv(kGroundTruthPink.data());
    glBegin(GL_LINE_STRIP);
    for (const Eigen::Vector3d& point : path_gt_copy) {
        glVertex3f(point.x(), point.y(), point.z());
    }
    glEnd();
    glLineWidth(2.2f);
    glColor3fv(kDarkBlue.data());
    glBegin(GL_LINE_STRIP);
    for (const Eigen::Vector3d& point : path_est_copy) {
        glVertex3f(point.x(), point.y(), point.z());
    }
    glEnd();
    drawAxes(current_p_gt, current_R_gt);
    drawAxes(current_p_est, current_R_est);
    const Eigen::Vector3d camera_position = current_p_est +
        display_scale_copy * current_R_est * camera_extrinsic_copy.block<3,1>(0,3);
    const Eigen::Matrix3d camera_rotation = current_R_est * camera_extrinsic_copy.block<3,3>(0,0);
    drawCameraMarker(camera_position, camera_rotation);
    glViewport(0, 0, width, height);
    glDisable(GL_DEPTH_TEST);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, width, height, 0, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    screenTextBold(28, 34, "MBVIO  |  " + sequence_copy);
    screenTextOutlined(28, 76, "LEFT CAMERA  /  TRACKED FEATURES", kDarkBlue[0], kDarkBlue[1], kDarkBlue[2]);
    screenTextBold(panel_width + 28, 60, "TRAJECTORY");
    if (!image_copy.empty()) {
        if (!frontend_texture) glGenTextures(1, &frontend_texture);
        glBindTexture(GL_TEXTURE_2D, frontend_texture);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        if (uploaded_image_version != update_count_copy) {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, image_copy.cols, image_copy.rows,
                         0, GL_RGB, GL_UNSIGNED_BYTE, image_copy.data);
            uploaded_image_version = update_count_copy;
        }
        const double factor = std::max(0.001, std::min(
            static_cast<double>(std::max(1, panel_width - 56)) / image_copy.cols,
            static_cast<double>(std::max(1, height - 220)) / image_copy.rows));
        const float image_width = static_cast<float>(factor * image_copy.cols);
        const float image_height = static_cast<float>(factor * image_copy.rows);
        const float x = (panel_width - image_width) / 2.0f;
        const float y = 140.0f;
        glEnable(GL_TEXTURE_2D);
        glColor3f(1.0f, 1.0f, 1.0f);
        glBegin(GL_QUADS);
        glTexCoord2f(0, 0); glVertex2f(x, y);
        glTexCoord2f(1, 0); glVertex2f(x + image_width, y);
        glTexCoord2f(1, 1); glVertex2f(x + image_width, y + image_height);
        glTexCoord2f(0, 1); glVertex2f(x, y + image_height);
        glEnd();
        glDisable(GL_TEXTURE_2D);
        glColor3fv(kMidBlue.data());
        glLineWidth(1.2f);
        glBegin(GL_LINE_LOOP);
        glVertex2f(x - 2.0f, y - 2.0f);
        glVertex2f(x + image_width + 2.0f, y - 2.0f);
        glVertex2f(x + image_width + 2.0f, y + image_height + 2.0f);
        glVertex2f(x - 2.0f, y + image_height + 2.0f);
        glEnd();
        const float graph_left = x + 38.0f;
        const float graph_right = x + image_width;
        const float graph_top = y + image_height + 52.0f;
        const float graph_bottom = static_cast<float>(height - 110);
        if (graph_bottom - graph_top >= 70.0f && position_error_copy.size() >= 2) {
            const double error_max = error_axis_max_copy;
            const double error_tick = error_max <= 1.0 ? 0.1 :
                                      error_max <= 2.0 ? 0.2 :
                                      error_max <= 5.0 ? 0.5 : 1.0;
            const int error_steps = static_cast<int>(std::lround(error_max / error_tick));
            const double time_start = position_error_copy.front().x();
            const double time_span = std::max(
                1e-6, position_error_copy.back().x() - time_start);
            screenTextBold(graph_left, graph_top - 14.0f,
                           "ALIGNED POSITION ERROR (m)");
            glColor3f(1.0f, 1.0f, 1.0f);
            glBegin(GL_QUADS);
            glVertex2f(graph_left, graph_top);
            glVertex2f(graph_right, graph_top);
            glVertex2f(graph_right, graph_bottom);
            glVertex2f(graph_left, graph_bottom);
            glEnd();
            glColor3fv(kLightBlue.data());
            glLineWidth(0.7f);
            glBegin(GL_LINES);
            for (int tick = 1; tick < error_steps; ++tick) {
                const float tick_y = graph_bottom -
                    (graph_bottom - graph_top) * static_cast<float>(tick) /
                    static_cast<float>(error_steps);
                glVertex2f(graph_left, tick_y);
                glVertex2f(graph_right, tick_y);
            }
            glEnd();
            glColor3fv(kMidBlue.data());
            glLineWidth(1.2f);
            glBegin(GL_LINE_LOOP);
            glVertex2f(graph_left, graph_top);
            glVertex2f(graph_right, graph_top);
            glVertex2f(graph_right, graph_bottom);
            glVertex2f(graph_left, graph_bottom);
            glEnd();
            glColor3fv(kDarkBlue.data());
            glLineWidth(1.8f);
            glBegin(GL_LINE_STRIP);
            for (const auto& sample : position_error_copy) {
                const float graph_x = graph_left + static_cast<float>(
                    (sample.x() - time_start) / time_span) * (graph_right - graph_left);
                const float graph_y = graph_bottom - static_cast<float>(
                    std::min(sample.y(), error_max) / error_max) *
                    (graph_bottom - graph_top);
                glVertex2f(graph_x, graph_y);
            }
            glEnd();
            char upper_error[32];
            std::snprintf(upper_error, sizeof(upper_error), "%.1f", error_max);
            screenText(graph_left - 34.0f, graph_top + 6.0f,
                       upper_error);
            for (int tick = 1; tick < error_steps; ++tick) {
                const float tick_y = graph_bottom -
                    (graph_bottom - graph_top) * static_cast<float>(tick) /
                    static_cast<float>(error_steps);
                char tick_label[16];
                std::snprintf(tick_label, sizeof(tick_label), "%.1f", error_tick * tick);
                screenText(graph_left - 34.0f, tick_y + 6.0f,
                           tick_label);
            }
            screenText(graph_left - 22.0f, graph_bottom,
                       "0");
            char elapsed_time[32];
            std::snprintf(elapsed_time, sizeof(elapsed_time), "%.0f",
                          position_error_copy.back().x() - time_start);
            screenText(graph_left, graph_bottom + 21.0f,
                       "0");
            screenText(graph_right - 50.0f, graph_bottom + 21.0f,
                       elapsed_time);
            screenText(0.5f * (graph_left + graph_right) - 65.0f,
                       graph_bottom + 21.0f,
                       "Elapsed time (s)");
        }
    }
    glColor3fv(kMidBlue.data());
    glLineWidth(1.2f);
    glBegin(GL_LINE_LOOP);
    glVertex2f(static_cast<float>(panel_width + 16), 80.0f);
    glVertex2f(static_cast<float>(width - 16), 80.0f);
    glVertex2f(static_cast<float>(width - 16), static_cast<float>(height - 80));
    glVertex2f(static_cast<float>(panel_width + 16), static_cast<float>(height - 80));
    glEnd();
    screenText(panel_width + 28, height - 96, "MBVIO", kDarkBlue[0], kDarkBlue[1], kDarkBlue[2]);
    screenText(panel_width + 150, height - 96, "Ground truth", kGroundTruthPink[0], kGroundTruthPink[1], kGroundTruthPink[2]);
    screenText(28, height - 32,
               "R: refit view   Left drag: rotate   Right drag: pan   Wheel: zoom");
    if (dataset_time_copy < 2.0) {
        const float card_left = static_cast<float>(panel_width + 55);
        const float card_right = static_cast<float>(width - 40);
        const float card_top = 125.0f;
        const float card_bottom = 215.0f;
        glColor3fv(kCream.data());
        glBegin(GL_QUADS);
        glVertex2f(card_left, card_top);
        glVertex2f(card_right, card_top);
        glVertex2f(card_right, card_bottom);
        glVertex2f(card_left, card_bottom);
        glEnd();
        glColor3fv(kMidBlue.data());
        glLineWidth(1.2f);
        glBegin(GL_LINE_LOOP);
        glVertex2f(card_left, card_top);
        glVertex2f(card_right, card_top);
        glVertex2f(card_right, card_bottom);
        glVertex2f(card_left, card_bottom);
        glEnd();
        screenText(static_cast<int>(card_left + 24), 160,
                   "MBVIO  -  EuRoC " + sequence_copy, kDarkBlue[0], kDarkBlue[1], kDarkBlue[2]);
        screenText(static_cast<int>(card_left + 24), 194,
                   "Stationary-start initialization", kDarkBlue[0], kDarkBlue[1], kDarkBlue[2]);
    }
    glEnable(GL_DEPTH_TEST);
    glutSwapBuffers();
}
void TrajectoryVisualizer::drawAxes(const Eigen::Vector3d& p, const Eigen::Matrix3d& R) {
    const float scale = 0.22f;
    const Eigen::Vector3d ax_x = p + R.col(0) * scale;
    const Eigen::Vector3d ax_y = p + R.col(1) * scale;
    const Eigen::Vector3d ax_z = p + R.col(2) * scale;
    glLineWidth(2.0f);
    glBegin(GL_LINES);
    glColor3f(1.0f, 0.0f, 0.0f);
    glVertex3f(p.x(), p.y(), p.z());
    glVertex3f(ax_x.x(), ax_x.y(), ax_x.z());
    glColor3f(0.0f, 1.0f, 0.0f);
    glVertex3f(p.x(), p.y(), p.z());
    glVertex3f(ax_y.x(), ax_y.y(), ax_y.z());
    glColor3f(0.0f, 0.0f, 1.0f);
    glVertex3f(p.x(), p.y(), p.z());
    glVertex3f(ax_z.x(), ax_z.y(), ax_z.z());
    glEnd();
}
void TrajectoryVisualizer::fitView(bool include_full_trajectory) {
    std::lock_guard<std::mutex> lock(data_mutex);
    if ((fit_reference_path.empty() || !include_full_trajectory) &&
        display_path_est.empty() && path_gt.empty()) return;
    Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
    Eigen::Vector3d high = -low;
    const std::array<const std::vector<Eigen::Vector3d>*, 3> paths = {
        include_full_trajectory ? &fit_reference_path : nullptr, &display_path_est, &path_gt};
    for (const auto* path : paths) {
        if (!path) continue;
        for (const auto& point : *path) {
            low = low.cwiseMin(point);
            high = high.cwiseMax(point);
        }
    }
    cam_focus = 0.5 * (low + high);
    const double radius = std::max(0.75, 0.5 * (high - low).norm() + 0.6);
    const int width = std::max(2, glutGet(GLUT_WINDOW_WIDTH));
    const int height = std::max(2, glutGet(GLUT_WINDOW_HEIGHT));
    const double aspect = static_cast<double>(std::max(1, width - static_cast<int>(width * 0.45) - 32)) /
                          std::max(1, height - 160);
    const double vertical_half_angle = 22.5 * std::acos(-1.0) / 180.0;
    const double limiting_angle = std::min(vertical_half_angle, std::atan(std::tan(vertical_half_angle) * aspect));
    cam_dist = static_cast<float>(0.88 * radius / std::sin(limiting_angle));
    cam_azimuth = 45.0f;
    cam_elevation = 30.0f;
}
void TrajectoryVisualizer::keyboardCallback(unsigned char key, int, int) {
    if (!instance) return;
    if (key == 'r' || key == 'R') instance->fitView(false);
    else if (key == 's' || key == 'S') {
        std::cout << "[Visualization] camera view "
                  << (instance->saveCameraView() ? "saved" : "not saved; provide --save-camera-view")
                  << std::endl;
    } else if (key == 'l' || key == 'L') instance->toggleCameraLock();
}
void TrajectoryVisualizer::displayCallback() {
    if (instance) {
        instance->render();
    }
}
void TrajectoryVisualizer::reshapeCallback(int w, int h) {
    glViewport(0, 0, w, h);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0, static_cast<double>(w) / h, 0.1, 10000.0);
    glMatrixMode(GL_MODELVIEW);
}
void TrajectoryVisualizer::mouseClickCallback(int button, int state, int x, int y) {
    if (!instance) {
        return;
    }
    if (instance->camera_locked) return;
    if (button == GLUT_LEFT_BUTTON) {
        instance->left_click_down = (state == GLUT_DOWN);
    }
    if (button == GLUT_RIGHT_BUTTON) {
        instance->right_click_down = (state == GLUT_DOWN);
    }
    instance->prev_mouse_x = x;
    instance->prev_mouse_y = y;
    if (state == GLUT_DOWN) {
        if (button == 3) {
            instance->cam_dist -= 2.0f;
            if (instance->cam_dist < 1.0f) {
                instance->cam_dist = 1.0f;
            }
        } else if (button == 4) {
            instance->cam_dist += 2.0f;
        }
    }
}
void TrajectoryVisualizer::mouseMotionCallback(int x, int y) {
    if (!instance) {
        return;
    }
    if (instance->camera_locked) return;
    const int dx = x - instance->prev_mouse_x;
    const int dy = y - instance->prev_mouse_y;
    if (instance->left_click_down) {
        instance->cam_azimuth += dx * 0.05f;
        instance->cam_elevation += dy * 0.05f;
        if (instance->cam_elevation > 89.0f) {
            instance->cam_elevation = 89.0f;
        }
        if (instance->cam_elevation < -89.0f) {
            instance->cam_elevation = -89.0f;
        }
    } else if (instance->right_click_down) {
        const float az_rad = instance->cam_azimuth * kPi / 180.0f;
        const float rx = -std::sin(az_rad);
        const float ry = std::cos(az_rad);
        const float ux = -std::cos(az_rad);
        const float uy = -std::sin(az_rad);
        const float sensitivity = instance->cam_dist * 0.0005f;
        instance->cam_focus.x() += (rx * dx * sensitivity) + (ux * dy * sensitivity);
        instance->cam_focus.y() += (ry * dx * sensitivity) + (uy * dy * sensitivity);
    }
    instance->prev_mouse_x = x;
    instance->prev_mouse_y = y;
}
