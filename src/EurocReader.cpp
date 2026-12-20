#include "EurocReader.h"
#include <sstream>
#include <algorithm>
#include <iostream>
#include <stdexcept>

EurocReader::EurocReader(const std::string& path) {
    if (path.empty()) throw std::invalid_argument("EuRoC sequence path is empty");
    rootPath = path;
    if (rootPath.back() != '/') rootPath += "/";
    std::string imuPath = rootPath + "mav0/imu0/data.csv";
    imuFile.open(imuPath);
    if (!imuFile.is_open()) {
        std::cerr << "ERROR: Could not open IMU file: " << imuPath << std::endl;
    } else {
        std::string header;
        std::getline(imuFile, header);
    }
    std::string imageTxtPath = rootPath + "mav0/cam0/data.csv";
    imageFile.open(imageTxtPath);
    if (!imageFile.is_open()) {
        std::cerr << "ERROR: Could not open Image list: " << imageTxtPath << std::endl;
    } else {
        std::string header;
        std::getline(imageFile, header);
    }
    currentBiasAcc.setZero();
    currentBiasGyr.setZero();
    loadGroundTruth();
}

void EurocReader::loadGroundTruth() {
    std::string gtPath = rootPath + "mav0/state_groundtruth_estimate0/data.csv";
    std::ifstream gtFile(gtPath);
    if (!gtFile.is_open()) {
        std::cerr << "warning: No Ground Truth file found." << std::endl;
        return; }
    std::string line, segment;
    std::getline(gtFile, line);

    while (std::getline(gtFile, line)) {
        std::stringstream ss(line);
        std::vector<double> val;
        while(std::getline(ss, segment, ',')) {
            val.push_back(std::stod(segment)); }

        if (val.size() >= 17) {
            GTRawEntry entry;
            entry.timestamp = val[0] * 1e-9;
            entry.p   << val[1], val[2], val[3];
            entry.q   = Eigen::Quaterniond(val[4], val[5], val[6], val[7]);
            entry.v   << val[8], val[9], val[10];
            entry.b_w << val[11], val[12], val[13];
            entry.b_a << val[14], val[15], val[16];

            gt_database.push_back(entry);}}
}

bool EurocReader::getNextIMU(IMUMeasurement& data) {
    if (!imuFile.is_open())
        throw std::runtime_error("IMU data file is not open: " + rootPath + "mav0/imu0/data.csv");
    std::string line;
    if (!std::getline(imuFile, line)) {
        if (imuFile.eof()) return false;
        throw std::runtime_error("Error reading IMU data: " + rootPath + "mav0/imu0/data.csv");
    }
    std::stringstream ss(line);
    std::string segment;
    std::vector<double> values;

    while(std::getline(ss, segment, ',')) {
        values.push_back(std::stod(segment)); }

    if (values.size() < 7)
        throw std::runtime_error("Malformed IMU row in " + rootPath + "mav0/imu0/data.csv");
    data.timestamp = values[0] * 1e-9;
    updateBiasVariables(data.timestamp);
    Eigen::Vector3d rawGyr(values[1], values[2], values[3]);
    Eigen::Vector3d rawAcc(values[4], values[5], values[6]);
    data.gyr = rawGyr - currentBiasGyr;

    data.acc = rawAcc - currentBiasAcc;
    return true;
}

bool EurocReader::getNextImage(ImageMeasurement& data) {
    if (!imageFile.is_open())
        throw std::runtime_error("Camera image list is not open: " + rootPath + "mav0/cam0/data.csv");

    std::string line;
    if (!std::getline(imageFile, line)) {
        if (imageFile.eof()) return false;
        throw std::runtime_error("Error reading camera image list: " + rootPath + "mav0/cam0/data.csv");
    }

    std::stringstream ss(line);
    std::string segment;

    if (!std::getline(ss, segment, ','))
        throw std::runtime_error("Malformed camera row in " + rootPath + "mav0/cam0/data.csv");
    data.timestamp = std::stod(segment) * 1e-9;

    if (!std::getline(ss, segment, ','))
        throw std::runtime_error("Missing filename in camera row: " + line);
    segment.erase(std::remove(segment.begin(), segment.end(), '\r'), segment.end());
    segment.erase(std::remove(segment.begin(), segment.end(), '\n'), segment.end());
    segment.erase(std::remove(segment.begin(), segment.end(), ' '), segment.end());
    data.filename = segment;
    if (data.filename.empty())
        throw std::runtime_error("Empty filename in camera row: " + line);

    std::string fullImagePath = rootPath + "mav0/cam0/data/" + data.filename;
    data.image = cv::imread(fullImagePath, cv::IMREAD_GRAYSCALE);

    if (data.image.empty())
        throw std::runtime_error("Cannot read camera image listed in data.csv: " + fullImagePath);
    return true;}

void EurocReader::updateBiasVariables(double t) {
    if (gt_database.empty()) return;
    auto it = std::lower_bound(gt_database.begin(), gt_database.end(), t,
        [](const GTRawEntry& entry, double val) {
            return entry.timestamp < val;});
    if (it != gt_database.end()) {
        currentBiasAcc = it->b_a;
        currentBiasGyr = it->b_w;
    } else {
        currentBiasAcc = gt_database.back().b_a;
        currentBiasGyr = gt_database.back().b_w;
    }}

const std::vector<GTRawEntry>& EurocReader::getAllGroundTruth() const {
    return gt_database; }

State EurocReader::getGroundTruthState(double timestamp) {
    State state;
    if (gt_database.empty()) {
        state.R.setIdentity();
        state.p.setZero();
        state.v.setZero();
        return state; }

    auto it = std::lower_bound(gt_database.begin(), gt_database.end(), timestamp,
        [](const GTRawEntry& entry, double val) {
            return entry.timestamp < val;  });

    if (it == gt_database.end()) {
        const GTRawEntry& entry = gt_database.back();
        state.R = entry.q.toRotationMatrix();
        state.p = entry.p;
        state.v = entry.v;
        return state;
    } else if (it == gt_database.begin()) {
        state.R = it->q.toRotationMatrix();
        state.p = it->p;
        state.v = it->v;
        return state; }

    const auto prev_it = std::prev(it);
    const double interval = it->timestamp - prev_it->timestamp;
    const double alpha = interval > 0.0
        ? std::clamp((timestamp - prev_it->timestamp) / interval, 0.0, 1.0)
        : 0.0;
    state.R = prev_it->q.slerp(alpha, it->q).normalized().toRotationMatrix();
    state.p = (1.0 - alpha) * prev_it->p + alpha * it->p;
    state.v = (1.0 - alpha) * prev_it->v + alpha * it->v;
    return state;}
