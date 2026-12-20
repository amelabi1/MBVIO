#pragma once

#include <string>

struct MonocularTrackerConfig {
    int max_features = 75;
    int feature_spacing = 25;
    int fast_threshold = 15;
    std::string feature_detector = "fast";
    double shi_tomasi_quality = 0.01;
    double low_feature_shi_tomasi_quality = 0.005;
    double pixel_distance_threshold = 40.0;
    int win_size = 21;
    int klt_pyramid_levels = 2;
    int max_iteration = 30;
    double track_precision = 0.01;
    double temporal_fb_threshold = 0.2;


    bool use_low_feature_mode = false;
    int low_feature_enter_active_count = 3;
    int low_feature_target_active_count = 30;
    int low_feature_target_total_features = 80;

    int low_feature_feature_spacing = 18;
    double low_feature_pixel_distance_threshold = 15.0;

};
