#include "EurocReader.h"
#include "MonocularTracker.h"
#include "MeasurementCovariance.h"
#include "Observer.h"
#include "StationaryStartup.h"
#include "FrameTiming.h"
#include "TrajectoryAlignment.h"
#include "TrajectoryVisualizer.h"
#include <chrono>
#include <thread>
#include <algorithm>
#include <cmath>
#include <deque>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <memory>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <sys/wait.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#ifndef MBVIO_SETTINGS_PATH
#define MBVIO_SETTINGS_PATH "../config/settings.yaml"
#endif
namespace fs = std::filesystem;
namespace {
struct Calibration {
    cv::Mat K, D;
    Eigen::Matrix3d Ki;
    Eigen::Matrix4d T;
};
Calibration calibration(const fs::path &sequence) {
    auto n = YAML::LoadFile((sequence / "mav0/cam0/sensor.yaml").string());
    auto in = n["intrinsics"].as<std::vector<double>>();
    auto dn = n["distortion_coefficients"] ? n["distortion_coefficients"] : n["distortion_coeffs"];
    auto d = dn ? dn.as<std::vector<double>>() : std::vector<double>{0, 0, 0, 0};
    Calibration c;
    c.K = (cv::Mat_<double>(3, 3) << in[0], 0, in[2], 0, in[1], in[3], 0, 0, 1);
    c.D = cv::Mat(d, true).reshape(1, 1);
    c.Ki << in[0], 0, in[2], 0, in[1], in[3], 0, 0, 1;
    c.Ki = c.Ki.inverse().eval();
    c.T = Eigen::Matrix4d::Identity();
    if (n["T_BS"] && n["T_BS"]["data"]) {
        auto a = n["T_BS"]["data"].as<std::vector<double>>();
        if (a.size() != 16)
            throw std::runtime_error("invalid T_BS");
        for (int r = 0; r < 4; ++r)
            for (int k = 0; k < 4; ++k)
                c.T(r, k) = a[4 * r + k];
    }
    return c;
}
cv::Size imageSize(const fs::path &sequence) {
    auto n = YAML::LoadFile((sequence / "mav0/cam0/sensor.yaml").string())["resolution"]
                 .as<std::vector<int>>();
    return {n[0], n[1]};
}
ObserverSettings observerSettings(const std::string &path) {
    ObserverSettings s;
    cv::FileStorage f(path, cv::FileStorage::READ);
    if (!f.isOpened())
        throw std::runtime_error("cannot open settings");
    auto n = f["Observer"];
    if (!n["covariancePropagation"].empty())
        n["covariancePropagation"] >> s.covariance_propagation;
    if (!n["covarianceCorrection"].empty())
        n["covarianceCorrection"] >> s.covariance_correction;
    n["attitudeGain"] >> s.attitude_gain;
    if (!n["measurementCovarianceFloor"].empty())
        n["measurementCovarianceFloor"] >> s.measurement_covariance_floor;
    if (!n["pixelNoiseStd"].empty())
        n["pixelNoiseStd"] >> s.pixel_noise_std;
    if (!n["gyroNoiseDensity"].empty())
        n["gyroNoiseDensity"] >> s.gyro_noise_density;
    if (!n["accelNoiseDensity"].empty())
        n["accelNoiseDensity"] >> s.accel_noise_density;
    if (!n["processNoiseFloorVelocity"].empty())
        n["processNoiseFloorVelocity"] >> s.process_noise_floor_v;
    if (!n["processNoiseFloorEta"].empty())
        n["processNoiseFloorEta"] >> s.process_noise_floor_eta;
    if (!n["initialCovariance"].empty())
        n["initialCovariance"] >> s.initial_covariance;
    if (!n["initialCovarianceVelocity"].empty())
        n["initialCovarianceVelocity"] >> s.initial_covariance_velocity;
    if (!n["initialCovarianceEta"].empty())
        n["initialCovarianceEta"] >> s.initial_covariance_eta;
    return s;
}
double rmse(const std::vector<Eigen::Vector3d> &estimate, const std::vector<Eigen::Vector3d> &truth) {
    auto a = alignUmeyamaSim3(estimate, truth);
    if (!a.valid)
        return NAN;
    double sum = 0;
    for (size_t i = 0; i < estimate.size(); ++i)
        sum += (a.scale * a.R * estimate[i] + a.t - truth[i]).squaredNorm();
    return std::sqrt(sum / estimate.size());
}
double sequenceStartOffset(const fs::path& settings, const fs::path& sequence) {
    const fs::path offsets_path = fs::path(settings).parent_path() / "euroc_sequence_starts.yaml";
    const std::string sequence_name = sequence.lexically_normal().filename().string();
    if (sequence_name.empty())
        throw std::runtime_error("Cannot determine EuRoC sequence name from: " + sequence.string());
    if (!fs::is_regular_file(offsets_path))
        throw std::runtime_error("Sequence start offsets file not found: " + offsets_path.string());
    const YAML::Node offsets = YAML::LoadFile(offsets_path.string());
    const YAML::Node entry = offsets[sequence_name];
    if (!entry || !entry["start"])
        throw std::runtime_error("Missing start offset for " + sequence_name + " in " + offsets_path.string());
    const double offset = entry["start"].as<double>();
    if (!std::isfinite(offset) || offset < 0.0)
        throw std::runtime_error("Invalid start offset for " + sequence_name + " in " + offsets_path.string());
    return offset;
}
struct TrajectoryPreview {
    std::vector<Eigen::Vector3d> bounds;
    Sim3Alignment alignment;
    double error_axis_max = 0.0;
};
TrajectoryPreview previewTrajectory(int argc, char** argv) {
    char path[] = "/tmp/mbvio_trajectory_XXXXXX";
    const int descriptor = mkstemp(path);
    if (descriptor < 0)
        throw std::runtime_error("Cannot create temporary trajectory preview");
    close(descriptor);
    const std::string preview_path(path);
    const pid_t child = fork();
    if (child < 0) {
        fs::remove(preview_path);
        throw std::runtime_error("Cannot start trajectory preview");
    }
    if (child == 0) {
        std::vector<char*> arguments(argv, argv + argc);
        char option[] = "--trajectory-preview-output";
        arguments.push_back(option);
        arguments.push_back(path);
        arguments.push_back(nullptr);
        execv(argv[0], arguments.data());
        _exit(127);
    }
    int status = 0;
    if (waitpid(child, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fs::remove(preview_path);
        throw std::runtime_error("Trajectory preview pass failed");
    }
    std::ifstream input(preview_path);
    TrajectoryPreview preview;
    preview.bounds.resize(2);
    bool valid = true;
    for (Eigen::Vector3d& point : preview.bounds)
        valid = valid && static_cast<bool>(input >> point.x() >> point.y() >> point.z());
    for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
            valid = valid && static_cast<bool>(input >> preview.alignment.R(row, column));
    valid = valid && static_cast<bool>(input >> preview.alignment.t.x()
                                           >> preview.alignment.t.y()
                                           >> preview.alignment.t.z());
    valid = valid && static_cast<bool>(input >> preview.alignment.scale);
    valid = valid && static_cast<bool>(input >> preview.error_axis_max);
    fs::remove(preview_path);
    if (!valid || !preview.bounds[0].allFinite() || !preview.bounds[1].allFinite() ||
        !preview.alignment.R.allFinite() || !preview.alignment.t.allFinite() ||
        !std::isfinite(preview.alignment.scale) || preview.alignment.scale <= 0.0 ||
        !std::isfinite(preview.error_axis_max) || preview.error_axis_max <= 0.0)
        throw std::runtime_error("Invalid trajectory preview");
    preview.alignment.valid = true;
    return preview;
}
void printUsage(std::ostream& output, const char* program) {
    output << "Usage: " << program << " <sequence_directory> [options]\n"
           << "  --settings path                 Observer and tracker settings YAML\n"
           << "  --visualizer                   Show the camera and trajectory display\n"
           << "  --timing output.csv            Write per-frame processing times\n"
           << "  --export-dir directory         Write trajectory, velocity, gravity, and attitude CSVs\n"
           << "  --eligible-count-log output.csv\n"
           << "  --state-error-log output.csv\n"
           << "  --residual-gate off|enabled\n"
           << "  --residual-threshold value\n"
           << "  --feature-quality-gate off|quality|combined|ranked\n"
           << "  --load-camera-view path\n"
           << "  --save-camera-view path\n"
           << "  --help, -h                     Show this help\n";
}
}

int main(int argc, char **argv) try {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
            printUsage(std::cout, argv[0]);
            return 0;
        }
    }
    if (argc < 2) {
        printUsage(std::cerr, argv[0]);
        return 1;
    }
    fs::path sequence = fs::path(argv[1]).lexically_normal();
    while (sequence.filename().empty() && sequence.has_parent_path() &&
           sequence != sequence.root_path())
        sequence = sequence.parent_path();
    std::string settings = MBVIO_SETTINGS_PATH;
    bool show = false;
    std::string load_camera_view_path;
    std::string save_camera_view_path;
    std::string timing_path;
    std::string eligible_count_path;
    std::string state_error_path;
    std::string export_directory;
    std::string preview_output_path;
    std::string gate_mode = "off";
    double gate_threshold = 0.01;
    std::string feature_quality_gate_mode = "ranked";
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--settings" && ++i < argc)
            settings = argv[i];
        else if (a == "--residual-gate" && ++i < argc)
            gate_mode = argv[i];
        else if (a == "--residual-threshold" && ++i < argc)
            gate_threshold = std::stod(argv[i]);
        else if (a == "--feature-quality-gate" && ++i < argc)
            feature_quality_gate_mode = argv[i];
        else if (a == "--timing" && ++i < argc)
            timing_path = argv[i];
        else if (a == "--eligible-count-log" && ++i < argc)
            eligible_count_path = argv[i];
        else if (a == "--state-error-log" && ++i < argc)
            state_error_path = argv[i];
        else if (a == "--export-dir" && ++i < argc)
            export_directory = argv[i];
        else if (a == "--trajectory-preview-output" && ++i < argc)
            preview_output_path = argv[i];
        else if (a == "--visualization" || a == "--visualizer")
            show = true;
        else if (a == "--no-visualization")
            show = false;
        else if (a == "--load-camera-view" && ++i < argc)
            load_camera_view_path = argv[i];
        else if (a == "--save-camera-view" && ++i < argc)
            save_camera_view_path = argv[i];
        else
            throw std::runtime_error("unknown argument: " + a);
    }
    if (!preview_output_path.empty()) {
        show = false;
        timing_path.clear();
        eligible_count_path.clear();
        state_error_path.clear();
        export_directory.clear();
    }
    if (!fs::is_directory(sequence))
        throw std::runtime_error("EuRoC sequence directory not found: " + sequence.string());
    if (!fs::is_regular_file(settings))
        throw std::runtime_error("Settings file not found: " + settings);
    const double stationary_start_offset = sequenceStartOffset(settings, sequence);
    for (const char* relative_path : {
             "mav0/cam0/sensor.yaml", "mav0/cam0/data.csv",
             "mav0/imu0/data.csv", "mav0/state_groundtruth_estimate0/data.csv"}) {
        if (!fs::is_regular_file(sequence / relative_path))
            throw std::runtime_error("Required EuRoC file not found: " +
                                     (sequence / relative_path).string());
    }
    const bool show_terminal_progress = timing_path.empty() && preview_output_path.empty();
    if (!timing_path.empty() && (fs::exists(timing_path) || fs::exists(timing_path + ".summary.json")))
        throw std::runtime_error("Timing output already exists; choose a new path");
    if (!eligible_count_path.empty() && fs::exists(eligible_count_path))
        throw std::runtime_error("Eligible-count output already exists; choose a new path");
    if (!state_error_path.empty() &&
        (fs::exists(state_error_path) || fs::exists(state_error_path + ".init.yaml")))
        throw std::runtime_error("State-error output already exists; choose a new path");
    if (!export_directory.empty() && fs::exists(export_directory))
        throw std::runtime_error("Export directory already exists; choose a new path: " +
                                 export_directory);
    if (show_terminal_progress)
        std::cout << "Running MBVIO on " << sequence.filename().string()
                  << "..." << std::endl;
    const TrajectoryPreview preview = show ? previewTrajectory(argc, argv) : TrajectoryPreview{};
    std::ofstream eligible_count_log;
    if (!eligible_count_path.empty()) {
        eligible_count_log.open(eligible_count_path);
        if (!eligible_count_log)
            throw std::runtime_error("Cannot create eligible-count output: " + eligible_count_path);
        eligible_count_log << "frame,image_time,correction_time,eligible_before_gate\n";
        eligible_count_log << std::setprecision(17);
    }
    std::ofstream state_error_log;
    if (!state_error_path.empty()) {
        state_error_log.open(state_error_path);
        if (!state_error_log)
            throw std::runtime_error("Cannot create state-error output: " + state_error_path);
        state_error_log
            << "frame,timestamp,estimate_px,estimate_py,estimate_pz,"
            << "ground_truth_px,ground_truth_py,ground_truth_pz,raw_squared_position_error\n";
        state_error_log << std::setprecision(17);
    }
    std::ofstream trajectory_log, velocity_log, gravity_log, attitude_log;
    if (!export_directory.empty()) {
        if (!fs::create_directories(export_directory))
            throw std::runtime_error("Cannot create fresh export directory: " +
                                     export_directory);
        trajectory_log.open(fs::path(export_directory) / "trajectory.csv");
        velocity_log.open(fs::path(export_directory) / "velocity.csv");
        gravity_log.open(fs::path(export_directory) / "gravity.csv");
        attitude_log.open(fs::path(export_directory) / "attitude.csv");
        if (!trajectory_log || !velocity_log || !gravity_log || !attitude_log)
            throw std::runtime_error("Cannot create experimental CSV files in: " + export_directory);
        trajectory_log << "timestamp,px,py,pz,px_gt,py_gt,pz_gt\n" << std::setprecision(17);
        velocity_log << "timestamp,vx_hat,vy_hat,vz_hat,vx_gt,vy_gt,vz_gt\n" << std::setprecision(17);
        gravity_log << "timestamp,eta_x_hat,eta_y_hat,eta_z_hat,eta_x_gt,eta_y_gt,eta_z_gt\n" << std::setprecision(17);
        attitude_log << "timestamp,Rhat_11,Rhat_12,Rhat_13,Rhat_21,Rhat_22,Rhat_23,Rhat_31,Rhat_32,Rhat_33,Rgt_11,Rgt_12,Rgt_13,Rgt_21,Rgt_22,Rgt_23,Rgt_31,Rgt_32,Rgt_33\n" << std::setprecision(17);
    }
    std::vector<frame_timing::Row> timing_rows;
    residual_gate::Options gate_options;
    if (gate_mode == "enabled") gate_options.mode = residual_gate::Mode::Enabled;
    else if (gate_mode != "off") throw std::invalid_argument("Residual gate must be off or enabled");
    gate_options.threshold = gate_threshold;
    residual_gate::validate(gate_options);
    if (feature_quality_gate_mode != "off" &&
        feature_quality_gate_mode != "quality" &&
        feature_quality_gate_mode != "combined" &&
        feature_quality_gate_mode != "ranked")
        throw std::invalid_argument(
            "Feature quality gate must be off, quality, combined, or ranked");
    EurocReader reader(sequence.string());
    const auto& ground_truth_samples = reader.getAllGroundTruth();
    if (ground_truth_samples.empty())
        throw std::runtime_error("Cannot evaluate position RMSE: no ground-truth samples");
    const double first_ground_truth_time = ground_truth_samples.front().timestamp;
    const double last_ground_truth_time = ground_truth_samples.back().timestamp;
    auto cal = calibration(sequence);
    auto R_BC = cal.T.block<3, 3>(0, 0);
    auto p_BC = cal.T.block<3, 1>(0, 3);
    MonocularTracker tracker;
    if (!tracker.loadConfig(settings))
        throw std::runtime_error("Cannot load frontend configuration");
    tracker.setCameraParams(cal.K, cal.D, cal.T, imageSize(sequence));
    ImageMeasurement image;
    IMUMeasurement imu;
    if (!reader.getNextImage(image) || !reader.getNextIMU(imu))
        throw std::runtime_error("missing sensor data");
    const double dataset_start_timestamp = image.timestamp;
    const double start = image.timestamp + stationary_start_offset;
    while (image.timestamp < start)
        if (!reader.getNextImage(image))
            throw std::runtime_error("no image at start time");
    while (image.timestamp < imu.timestamp)
        if (!reader.getNextImage(image))
            throw std::runtime_error("no image with IMU coverage");
    bool have_imu = true, have_last = false;
    IMUMeasurement last;
    while (have_imu && imu.timestamp <= image.timestamp) {
        last = imu;
        have_last = true;
        have_imu = reader.getNextIMU(imu);
    }
    if (!have_last)
        throw std::runtime_error("no preceding IMU");
    auto os = observerSettings(settings);
    os.residual_gate = gate_options;
    Observer observer(os);
    StationaryStartup startup = inspectStationaryStartup(sequence.string(), image.timestamp, os);
    const State initial_state = startup.initial;
    observer.setState(initial_state);
    if (!state_error_path.empty()) {
        std::ofstream initialization_log(state_error_path + ".init.yaml");
        if (!initialization_log)
            throw std::runtime_error("Cannot create initialization output: " +
                                     state_error_path + ".init.yaml");
        initialization_log << std::setprecision(17)
            << "sequence: \"" << sequence.string() << "\"\n"
            << "settings_file: \"" << settings << "\"\n"
            << "selected_initial_image_timestamp: " << image.timestamp << "\n"
            << "configured_time_offset_seconds: " << stationary_start_offset << "\n"
            << "residual_gate_mode: \"" << gate_mode << "\"\n"
            << "initial_residual_threshold: " << gate_threshold << "\n"
            << "derivative_method: \"three_frame_delayed_midpoint\"\n"
            << "position_frame: \"EuRoC ground-truth world frame; no trajectory alignment\"\n"
            << "initial_position_W: [" << initial_state.p.x() << ", "
            << initial_state.p.y() << ", " << initial_state.p.z() << "]\n"
            << "initial_velocity_B: [" << initial_state.v.x() << ", "
            << initial_state.v.y() << ", " << initial_state.v.z() << "]\n"
            << "initial_eta_B: [" << initial_state.eta.x() << ", "
            << initial_state.eta.y() << ", " << initial_state.eta.z() << "]\n"
            << "initial_rotation_B_to_W_row_major: [";
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                initialization_log << initial_state.R(row, column)
                    << (row == 2 && column == 2 ? "]\n" : ", ");
        initialization_log << "initial_P_row_major: [";
        for (int row = 0; row < 6; ++row)
            for (int column = 0; column < 6; ++column)
                initialization_log << initial_state.P(row, column)
                    << (row == 5 && column == 5 ? "]\n" : ", ");
    }
    std::unique_ptr<TrajectoryVisualizer> visualizer;
    if (show) {
        visualizer = std::make_unique<TrajectoryVisualizer>();
        visualizer->setFullTrajectoryView(preview.bounds, false);
        visualizer->setDisplayAlignment(preview.alignment);
        visualizer->setPositionErrorAxisMaximum(preview.error_axis_max);
        if (!save_camera_view_path.empty())
            visualizer->setCameraViewSavePath(save_camera_view_path);
        if (!load_camera_view_path.empty()) {
            if (save_camera_view_path.empty())
                visualizer->setCameraViewSavePath(load_camera_view_path);
            if (!visualizer->loadCameraView(load_camera_view_path, true))
                throw std::runtime_error("Cannot load camera view: " + load_camera_view_path);
        }
    }
    bool startup_released = false;
    bool startup_visual_enabled = false;
    int startup_excited_frames = 0;
    std::deque<IMUMeasurement> startup_imu_history{last};
    double previous_time = image.timestamp, filter_time = image.timestamp;
    std::deque<IMUMeasurement> gyro_history{last};
    std::vector<Eigen::Vector3d> estimate, truth;
    std::vector<Eigen::Vector3d> preview_estimate, preview_truth;
    std::vector<bool> preview_valid;
    std::size_t frame_index = 0;
    const double presentation_start_timestamp = image.timestamp;
    const auto presentation_wall_start = std::chrono::steady_clock::now();
    do {
        double startup_q_rms = 0.0, startup_speed_C = 0.0;
        std::vector<cv::Point2f> presentation_pixels;
        frame_timing::Frame frame_timing_record(!timing_path.empty());
        auto* timing = timing_path.empty() ? nullptr : &frame_timing_record;
        frame_timing::Row diagnostic_row;
        {
        frame_timing::Frame::Scope preprocessing(timing, frame_timing::Phase::Preprocessing);
        double frame_dt = image.timestamp - previous_time;
        if (!startup_released && image.timestamp >= startup.confirmation_time && previous_time >= startup.anchor_time) {
            observer.setState(startup.initial);
            {
                frame_timing::Frame::Scope propagation(timing, frame_timing::Phase::Propagation);
                replayStartup(observer, startup_imu_history, startup.anchor_time, previous_time);
            }
            startup_released=true;
        }
        Observer observer_at_middle_frame = observer;
        std::vector<std::tuple<IMUMeasurement, double>> replay;
        std::deque<IMUMeasurement> imu_buffer{last};
        auto propagate = [&](Observer &o, const IMUMeasurement &m, double dt) {
            if (dt > 0 && startup_released) {
                frame_timing::Frame::Scope propagation(timing, frame_timing::Phase::Propagation);
                o.propagate(m, dt);
            }
        };
        while (have_imu && imu.timestamp <= image.timestamp) {
            double dt = imu.timestamp - filter_time;
            if (dt > 0) {
                propagate(observer, imu, dt);
                replay.emplace_back(imu, dt);
            }
            filter_time = imu.timestamp;
            last = imu;
            if (!startup_released) {
                observeStartupMotion(startup,last);
                startup_imu_history.push_back(last);
                while(startup_imu_history.size()>2 && startup_imu_history[1].timestamp<last.timestamp-0.5)startup_imu_history.pop_front();
            }
            imu_buffer.push_back(last);
            gyro_history.push_back(last);
            {
                frame_timing::Frame::Scope loading(timing, frame_timing::Phase::Excluded);
                have_imu = reader.getNextIMU(imu);
            }
        }
        double tail = image.timestamp - filter_time;
        if (tail > 0) {
            propagate(observer, last, tail);
            replay.emplace_back(last, tail);
            filter_time = image.timestamp;
        }
        TrackerOutput output;
        {
            frame_timing::Frame::Scope features(timing, frame_timing::Phase::Features);
            tracker.setTiming(timing);
            output = tracker.processMonocular(image.image, image.timestamp, imu_buffer);
        }

        if (visualizer) {
            presentation_pixels.reserve(output.landmarks.size());
            for (const auto& landmark : output.landmarks) {
                presentation_pixels.push_back(landmark.px_left);
            }
        }

        std::vector<Eigen::Vector3d> unit_bearings_C, unit_bearing_derivatives_C;
        std::vector<double> weights;
        std::vector<PixelDerivativeInput> pixel_inputs;
        std::vector<float> eligible_fb_errors;
        std::vector<float> eligible_detector_responses;
        if (frame_dt > 0)
            for (const auto &landmark : output.landmarks) {
                if (!landmark.has_middle_bearing_derivative) continue;
                unit_bearings_C.push_back(landmark.unit_bearing_C);
                unit_bearing_derivatives_C.push_back(landmark.unit_bearing_derivative_C);
                weights.push_back(1);
                eligible_fb_errors.push_back(landmark.forward_backward_error);
                eligible_detector_responses.push_back(landmark.detector_response);
                pixel_inputs.push_back({landmark.pixel_current, landmark.pixel_previous,
                    landmark.pixel_previous2, landmark.time_current,
                    landmark.time_previous, landmark.time_previous2});
            }
        if (eligible_count_log) {
            eligible_count_log << frame_index << ',' << image.timestamp << ','
                               << previous_time << ','
                               << unit_bearings_C.size() << '\n';
        }
        if (!unit_bearings_C.empty()) {
            const Eigen::Vector3d omega_C=R_BC.transpose()*last.gyr;
            startup_speed_C=(R_BC.transpose()*(observer_at_middle_frame.state().v+last.gyr.cross(p_BC))).norm();
            for(std::size_t i=0;i<unit_bearings_C.size();++i) {
                const Eigen::Vector3d q=unit_bearings_C[i].cross(unit_bearing_derivatives_C[i]+omega_C.cross(unit_bearings_C[i]));
                startup_q_rms+=q.squaredNorm();
            }
            startup_q_rms=std::sqrt(startup_q_rms/unit_bearings_C.size());
            if (startup_released && !startup_visual_enabled) {
            if(startup_speed_C>0.05 && startup_q_rms>0.01)++startup_excited_frames;
            else startup_excited_frames=0;
            if(startup_excited_frames>=3) {
                startup_visual_enabled=true;
            }
            }
        }
        if (!unit_bearings_C.empty() && startup_visual_enabled) {
            const double window_start = pixel_inputs.front().previous2_time;
            const double window_duration = image.timestamp - window_start;
            Eigen::Vector3d gyro_sum = Eigen::Vector3d::Zero();
            measurement_covariance::GyroAverageCovariance gyro_average_covariance;
            for (std::size_t j = 1; j < gyro_history.size(); ++j) {
                const auto &a = gyro_history[j - 1];
                const auto &b = gyro_history[j];
                const double duration = std::min(b.timestamp, image.timestamp) -
                                        std::max(a.timestamp, window_start);
                if (duration > 0.0) {
                    gyro_sum += duration * b.gyr;
                    gyro_average_covariance.add(b.timestamp, duration,
                                                b.timestamp - a.timestamp);
                }
            }
            const auto &last_sample = gyro_history.back();
            if (last_sample.timestamp < image.timestamp) {
                const double duration = image.timestamp -
                                        std::max(last_sample.timestamp, window_start);
                const double interval = last_sample.timestamp -
                    gyro_history.at(gyro_history.size() - 2).timestamp;
                gyro_sum += duration * last_sample.gyr;
                gyro_average_covariance.add(last_sample.timestamp, duration, interval);
            }
            const Eigen::Vector3d average_gyro = gyro_sum / window_duration;
            const double gyro_variance = gyro_average_covariance.variance(
                window_duration, os.gyro_noise_density);
            observer = observer_at_middle_frame;
            if (feature_quality_gate_mode != "off") {
                std::vector<float> responses = eligible_detector_responses;
                auto response_middle = responses.begin() + responses.size() / 2;
                std::nth_element(responses.begin(), response_middle, responses.end());
                const double median_response = *response_middle;
                if (feature_quality_gate_mode == "ranked")
                    observer.setResidualGateEnabled(median_response < 50.0);
                if (median_response >= 50.0) {
                    const Eigen::Vector3d quality_omega_C =
                        R_BC.transpose() * average_gyro;
                    const Eigen::Vector3d quality_velocity_C = R_BC.transpose() *
                        (observer.state().v + average_gyro.cross(p_BC));
                    struct ProposedRejection {
                        std::size_t index;
                        double severity;
                    };
                    std::vector<ProposedRejection> proposed;
                    for (std::size_t i = 0; i < unit_bearings_C.size(); ++i) {
                        const bool weak_response =
                            eligible_detector_responses[i] < 20.0f;
                        const bool weak_tracking = eligible_fb_errors[i] > 0.02f;
                        double severity = 0.0;
                        if (weak_response)
                            severity = std::max(severity,
                                (20.0 - eligible_detector_responses[i]) / 20.0);
                        if (weak_tracking)
                            severity = std::max(severity,
                                static_cast<double>(eligible_fb_errors[i]) / 0.02 - 1.0);
                        if (feature_quality_gate_mode == "combined" ||
                            feature_quality_gate_mode == "ranked") {
                            const Eigen::Vector3d& bearing = unit_bearings_C[i];
                            const Eigen::Matrix3d projection =
                                Eigen::Matrix3d::Identity() -
                                bearing * bearing.transpose();
                            const Eigen::Vector3d tangent_derivative =
                                projection * unit_bearing_derivatives_C[i];
                            const double residual = residual_gate::residual(
                                bearing, tangent_derivative, quality_omega_C,
                                quality_velocity_C);
                            if (!std::isfinite(residual) ||
                                std::abs(residual) <= gate_threshold)
                                continue;
                            const double residual_severity = std::abs(residual) /
                                std::max(1e-12, gate_threshold) - 1.0;
                            if (feature_quality_gate_mode == "ranked")
                                severity = residual_severity + 0.25 * severity;
                        }
                        if (feature_quality_gate_mode != "ranked" &&
                            !weak_response && !weak_tracking)
                            continue;
                        proposed.push_back({i, severity});
                    }
                    std::sort(proposed.begin(), proposed.end(),
                        [](const ProposedRejection& first,
                           const ProposedRejection& second) {
                            if (first.severity != second.severity)
                                return first.severity > second.severity;
                            return first.index > second.index;
                        });
                    const std::size_t maximum_rejections =
                        static_cast<std::size_t>(std::floor(
                            0.10 * static_cast<double>(unit_bearings_C.size())));
                    proposed.resize(std::min(proposed.size(), maximum_rejections));
                    std::vector<std::size_t> rejected_indices;
                    rejected_indices.reserve(proposed.size());
                    for (const auto& rejection : proposed)
                        rejected_indices.push_back(rejection.index);
                    std::sort(rejected_indices.rbegin(), rejected_indices.rend());
                    for (const std::size_t index : rejected_indices) {
                        unit_bearings_C.erase(unit_bearings_C.begin() + index);
                        unit_bearing_derivatives_C.erase(
                            unit_bearing_derivatives_C.begin() + index);
                        weights.erase(weights.begin() + index);
                        pixel_inputs.erase(pixel_inputs.begin() + index);
                        eligible_fb_errors.erase(
                            eligible_fb_errors.begin() + index);
                        eligible_detector_responses.erase(
                            eligible_detector_responses.begin() + index);
                    }
                }
            }
            observer.update(unit_bearings_C, unit_bearing_derivatives_C, weights, R_BC, p_BC,
                            average_gyro, gyro_variance, cal.Ki, pixel_inputs, timing);
            {
                frame_timing::Frame::Scope repropagation(timing, frame_timing::Phase::Repropagation);
                repropagation_diagnostics::active = timing ? &diagnostic_row.substage : nullptr;
                for (const auto &[sample, duration] : replay)
                    if (duration > 0) {
                        observer.propagate(sample, duration);
                        ++diagnostic_row.repropagation_imu_steps;
                        diagnostic_row.repropagation_duration_s += duration;
                    }
                repropagation_diagnostics::active = nullptr;
            }
            diagnostic_row.repropagation_executed = diagnostic_row.repropagation_imu_steps > 0;
            diagnostic_row.repropagation_covariance_steps = diagnostic_row.repropagation_imu_steps;
        } else {
            observer.resetGateRejectionStreak();
        }
        while (gyro_history.size() > 3 && gyro_history[2].timestamp <= previous_time)
            gyro_history.pop_front();
        previous_time = image.timestamp;
        }
        if (timing) {
            diagnostic_row.image_time = image.timestamp;
            diagnostic_row.ms = frame_timing_record.milliseconds();
            timing_rows.push_back(diagnostic_row);
        }
        {
            const auto& ss=observer.state();
            const bool held=!startup_released;
            const bool violated=held && ((ss.p-initial_state.p).norm()>1e-12 || ss.v.norm()>1e-12 || (ss.R-initial_state.R).norm()>1e-12 || (ss.P-initial_state.P).norm()>1e-12);
            if(violated)throw std::runtime_error("Stationary-hold invariant violated");
        }
        auto gt = reader.getGroundTruthState(image.timestamp);
        if (trajectory_log) {
            const State& state = observer.state();
            const double relative_time = image.timestamp - dataset_start_timestamp;
            const Eigen::Vector3d velocity_gt_body = gt.R.transpose() * gt.v;
            const Eigen::Vector3d eta_gt_body = gt.R.transpose() * Eigen::Vector3d(0.0, 0.0, -9.81);
            if (!state.p.allFinite() || !state.v.allFinite() || !state.eta.allFinite() ||
                !state.R.allFinite() || !gt.p.allFinite() || !velocity_gt_body.allFinite() ||
                !eta_gt_body.allFinite() || !gt.R.allFinite())
                throw std::runtime_error("Non-finite experimental sample at timestamp " + std::to_string(image.timestamp));
            trajectory_log << relative_time << ',' << state.p.x() << ',' << state.p.y() << ',' << state.p.z()
                           << ',' << gt.p.x() << ',' << gt.p.y() << ',' << gt.p.z() << '\n';
            velocity_log << relative_time << ',' << state.v.x() << ',' << state.v.y() << ',' << state.v.z()
                         << ',' << velocity_gt_body.x() << ',' << velocity_gt_body.y() << ',' << velocity_gt_body.z() << '\n';
            gravity_log << relative_time << ',' << state.eta.x() << ',' << state.eta.y() << ',' << state.eta.z()
                        << ',' << eta_gt_body.x() << ',' << eta_gt_body.y() << ',' << eta_gt_body.z() << '\n';
            attitude_log << relative_time;
            for (int row = 0; row < 3; ++row) for (int col = 0; col < 3; ++col) attitude_log << ',' << state.R(row, col);
            for (int row = 0; row < 3; ++row) for (int col = 0; col < 3; ++col) attitude_log << ',' << gt.R(row, col);
            attitude_log << '\n';
        }
        if (state_error_log) {
            const Eigen::Vector3d& estimate_position = observer.state().p;
            const double squared_error = (estimate_position - gt.p).squaredNorm();
            state_error_log << frame_index << ',' << image.timestamp << ','
                            << estimate_position.x() << ','
                            << estimate_position.y() << ','
                            << estimate_position.z() << ','
                            << gt.p.x() << ',' << gt.p.y() << ',' << gt.p.z()
                            << ',' << squared_error << '\n';
        }
        const bool valid_ground_truth = image.timestamp >= first_ground_truth_time &&
            image.timestamp <= last_ground_truth_time;
        if (valid_ground_truth) {
            estimate.push_back(observer.state().p);
            truth.push_back(gt.p);
        }
        if (!preview_output_path.empty()) {
            preview_estimate.push_back(observer.state().p);
            preview_truth.push_back(gt.p);
            preview_valid.push_back(valid_ground_truth);
        }
        if (visualizer) {
            const auto presentation_time = presentation_wall_start +
                std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(
                        image.timestamp - presentation_start_timestamp));
            std::this_thread::sleep_until(presentation_time);
            visualizer->update(observer.state().p, observer.state().R, gt.p, gt.R,
                tracker.rectifiedImage(), presentation_pixels, sequence.filename().string(),
                image.timestamp - dataset_start_timestamp, cal.T, valid_ground_truth);
        }
        ++frame_index;
        if (show_terminal_progress && !visualizer && frame_index % 500 == 0)
            std::cout << "Processed " << frame_index << " camera frames..." << std::endl;
    } while (reader.getNextImage(image));
    if (visualizer) std::this_thread::sleep_for(std::chrono::seconds(3));
    if (!timing_path.empty()) frame_timing::write(timing_path, timing_rows);
    if (estimate.empty())
        throw std::runtime_error("Cannot compute position RMSE: no frames within ground-truth interval");
    if (!preview_output_path.empty()) {
        const Sim3Alignment alignment = alignUmeyamaSim3(estimate, truth);
        if (!alignment.valid)
            throw std::runtime_error("Cannot align trajectory preview");
        Eigen::Vector3d low = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity());
        Eigen::Vector3d high = -low;
        double maximum_error = 0.0;
        for (std::size_t i = 0; i < preview_estimate.size(); ++i) {
            const Eigen::Vector3d aligned = alignment.scale * alignment.R * preview_estimate[i] + alignment.t;
            low = low.cwiseMin(aligned).cwiseMin(preview_truth[i]);
            high = high.cwiseMax(aligned).cwiseMax(preview_truth[i]);
            if (preview_valid[i])
                maximum_error = std::max(maximum_error, (aligned - preview_truth[i]).norm());
        }
        const double padded_error = maximum_error * 1.05;
        const double error_tick = padded_error <= 1.0 ? 0.1 :
                                  padded_error <= 2.0 ? 0.2 :
                                  padded_error <= 5.0 ? 0.5 : 1.0;
        const double error_axis_max = error_tick *
            std::max(1.0, std::ceil(padded_error / error_tick));
        std::ofstream output(preview_output_path);
        if (!output)
            throw std::runtime_error("Cannot write trajectory preview bounds");
        output << std::setprecision(17) << low.transpose() << '\n' << high.transpose() << '\n';
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < 3; ++column)
                output << alignment.R(row, column) << ' ';
        output << '\n' << alignment.t.transpose() << '\n' << alignment.scale
               << '\n' << error_axis_max << '\n';
        return 0;
    }
    const double aligned_rmse = rmse(estimate, truth);
    std::cout << std::fixed << std::setprecision(4)
              << "Aligned position RMSE: " << aligned_rmse << " m\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "[Error] " << e.what() << '\n';
    return 1;
}
