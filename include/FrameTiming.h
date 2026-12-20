#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "RepropagationDiagnostics.h"

namespace frame_timing {
enum class Phase { Features, Propagation, Preprocessing, Correction, BearingDerivative, Repropagation, Excluded };

class Frame {
public:
    using Clock = std::chrono::steady_clock;
    using Now = Clock::time_point (*)();
    explicit Frame(bool enabled, Now now = &Clock::now) : enabled_(enabled), now_(now) {}
    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;

    class Scope {
    public:
        Scope(Frame* frame, Phase phase) : frame_(frame), previous_(frame ? frame->phase_ : Phase::Excluded) {
            if (frame_) frame_->switchTo(phase);
        }
        ~Scope() { if (frame_) frame_->switchTo(previous_); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        void switchTo(Phase phase) { if (frame_) frame_->switchTo(phase); }
    private:
        Frame* frame_;
        Phase previous_;
    };

    const std::array<double, 6>& milliseconds() const { return ms_; }
private:
    void switchTo(Phase next) {
        if (!enabled_) return;
        const auto time = now_();
        if (phase_ != Phase::Excluded)
            ms_[static_cast<std::size_t>(phase_)] +=
                std::chrono::duration<double, std::milli>(time - last_).count();
        phase_ = next;
        last_ = time;
    }
    bool enabled_;
    Now now_;
    Phase phase_ = Phase::Excluded;
    Clock::time_point last_{};
    std::array<double, 6> ms_{};
};

struct Row {
    double image_time = 0.0;
    std::array<double, 6> ms{};
    std::size_t repropagation_imu_steps = 0;
    double repropagation_duration_s = 0;
    bool repropagation_executed = false;
    std::size_t repropagation_covariance_steps = 0;
    repropagation_diagnostics::Data substage;
    double total() const { double sum = 0; for (double value : ms) sum += value; return sum; }
};
struct Statistics {
    std::size_t recorded = 0, excluded = 0, included = 0;
    std::array<double, 6> mean_components{};
    double mean = NAN;
};
inline Statistics summarize(const std::vector<Row>& rows) {
    Statistics result;
    result.recorded = rows.size();
    result.excluded = std::min<std::size_t>(10, rows.size());
    result.included = result.recorded - result.excluded;
    if (!result.included) return result;
    for (std::size_t i = result.excluded; i < rows.size(); ++i) {
        for (std::size_t j = 0; j < 6; ++j) result.mean_components[j] += rows[i].ms[j];
    }
    result.mean = 0;
    for (auto& mean : result.mean_components) {
        mean /= result.included;
        result.mean += mean;
    }
    return result;
}
inline void write(const std::string& path, const std::vector<Row>& rows) {
    std::ofstream csv(path);
    if (!csv) throw std::runtime_error("Cannot write frame timing CSV: " + path);
    csv << std::setprecision(17)
        << "frame,image_timestamp,features_ms,propagation_ms,preprocessing_ms,correction_ms,bearing_derivative_ms,repropagation_ms,total_ms,included_in_statistics,repropagation_imu_steps,repropagation_duration_s,repropagation_executed,repropagation_covariance_steps,reprop_state_ms,reprop_process_noise_ms,reprop_matrix_exp_ms,reprop_covariance_remaining_ms,reprop_pade3_steps,reprop_pade5_steps,reprop_pade7_steps,reprop_pade9_steps,reprop_pade13_steps,reprop_squarings\n";
    for (std::size_t i = 0; i < rows.size(); ++i) {
        csv << i << ',' << rows[i].image_time;
        for (double value : rows[i].ms) csv << ',' << value;
        csv << ',' << rows[i].total() << ',' << (i >= 10)
            << ',' << rows[i].repropagation_imu_steps
            << ',' << rows[i].repropagation_duration_s
            << ',' << rows[i].repropagation_executed
            << ',' << rows[i].repropagation_covariance_steps;
        for (double value : rows[i].substage.ms) csv << ',' << value;
        for (unsigned value : rows[i].substage.pade_steps) csv << ',' << value;
        csv << ',' << rows[i].substage.squarings << '\n';
    }
    csv.close();
    if (!csv) throw std::runtime_error("Failed writing frame timing CSV");
    const auto stats = summarize(rows);
    std::ofstream summary(path + ".summary.json");
    if (!summary) throw std::runtime_error("Cannot write frame timing summary");
    summary << std::setprecision(17)
        << "{\n  \"recorded_frames\": " << stats.recorded
        << ",\n  \"excluded_first_frames\": " << stats.excluded
        << ",\n  \"included_frames\": " << stats.included;
    const auto number = [&](const char* name, double value) {
        summary << ",\n  \"" << name << "\": ";
        if (std::isfinite(value)) summary << value; else summary << "null";
    };
    const char* names[] = {"mean_features_ms", "mean_propagation_ms", "mean_preprocessing_ms", "mean_correction_ms", "mean_bearing_derivative_ms", "mean_repropagation_ms"};
    for (std::size_t j = 0; j < 6; ++j)
        number(names[j], stats.included ? stats.mean_components[j] : NAN);
    number("mean_total_ms", stats.mean);
    summary << "\n}\n";
    summary.close();
    if (!summary) throw std::runtime_error("Failed writing frame timing summary");
    std::cout << "[Timing] recorded=" << stats.recorded << " included=" << stats.included
              << " mean_ms=" << stats.mean << '\n';
}
}
