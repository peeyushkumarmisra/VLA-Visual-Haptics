/**
 * test_hsv_probe_geometry.cpp
 * What:  Offline GTest suite verifying sub-pixel marker gap extraction, FOV border-margin clipping
 *        detection and missing-marker rejection on synthetic RGB8 cam_side tiles.
 * Core:  HsvProbeGeometryTest GTest suite
 * Shell: Loads root params.yaml on disk.
 */

#include <gtest/gtest.h>

#include <opencv2/imgproc.hpp>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_perception/hsv_probe_geometry.hpp"

namespace {

using vh_control::core::ProbeStatus;
using vh_control::core::SystemConfig;
using vh_perception::measure_side_tile;
using vh_perception::ProbeGeometryConfig;

#ifndef VH_PARAMS_YAML_PATH
#error "VH_PARAMS_YAML_PATH must be defined by CMakeLists.txt"
#endif

constexpr double kBgRed = 200.0;
constexpr double kBgGreen = 200.0;
constexpr double kBgBlue = 205.0;
constexpr double kBlockRed = 140.0;
constexpr double kBlockGreen = 50.0;
constexpr double kBlockBlue = 190.0;
constexpr double kMarkerGreen = 230.0;

constexpr int kBlockX = 97;
constexpr int kBlockY = 45;
constexpr int kBlockWidth = 30;
constexpr int kBlockHeight = 30;
constexpr int kClippedBlockY = 1;
constexpr int kClippedBlockHeight = 25;

constexpr int kLeftMarkerX = 60;
constexpr int kRightMarkerX = 158;
constexpr int kMarkerY = 54;
constexpr int kClippedMarkerY = 12;
constexpr int kMarkerWidth = 6;
constexpr int kMarkerHeight = 8;

constexpr double kExpectedGapPx = 98.0;
constexpr double kExpectedFingerCyPx = 57.5;
constexpr double kExpectedBlockCyPx = 59.5;
constexpr double kExpectedMarkerAreaPx = 48.0;
constexpr double kExpectedBlockAreaPx = 900.0;
constexpr double kSubpixelTol = 1.0e-6;

/**
 * Purpose:    Creates a neutral grey RGB8 synthetic cam_side tile sized from params.yaml.
 * Input:      sys_cfg SystemConfig owning perception.tile_width and perception.tile_height.
 * Output:     cv::Mat (CV_8UC3).
 * Complexity: O(W * H) time and memory.
 * Hazards:    None.
 */
cv::Mat make_blank_tile(const SystemConfig& sys_cfg) {
    return {sys_cfg.perception.tile_height, sys_cfg.perception.tile_width, CV_8UC3,
            cv::Scalar(kBgRed, kBgGreen, kBgBlue)};
}

/**
 * Purpose:    Proves interior green markers and purple block produce exact sub-pixel gap, centroids
 *             and areas with ProbeStatus::kValid.
 * Input:      None.
 * Output:     None.
 * Complexity: O(W * H) time and memory.
 * Hazards:    None.
 */
TEST(HsvProbeGeometryTest, InteriorMarkersAndBlockProduceExactSubpixelGapAndValidStatus) {
    const auto sys_cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto cfg = ProbeGeometryConfig::from_system_config(sys_cfg);

    cv::Mat tile = make_blank_tile(sys_cfg);
    cv::rectangle(tile, cv::Rect(kBlockX, kBlockY, kBlockWidth, kBlockHeight),
                  cv::Scalar(kBlockRed, kBlockGreen, kBlockBlue), cv::FILLED);
    cv::rectangle(tile, cv::Rect(kLeftMarkerX, kMarkerY, kMarkerWidth, kMarkerHeight),
                  cv::Scalar(0.0, kMarkerGreen, 0.0), cv::FILLED);
    cv::rectangle(tile, cv::Rect(kRightMarkerX, kMarkerY, kMarkerWidth, kMarkerHeight),
                  cv::Scalar(0.0, kMarkerGreen, 0.0), cv::FILLED);

    const auto meas = measure_side_tile(tile, cfg);
    EXPECT_EQ(meas.status, ProbeStatus::kValid);
    EXPECT_NEAR(meas.d_px, kExpectedGapPx, kSubpixelTol);
    EXPECT_NEAR(meas.fingers_cy_px, kExpectedFingerCyPx, kSubpixelTol);
    EXPECT_NEAR(meas.block_cy_px, kExpectedBlockCyPx, kSubpixelTol);
    EXPECT_DOUBLE_EQ(meas.left_marker_area_px, kExpectedMarkerAreaPx);
    EXPECT_DOUBLE_EQ(meas.right_marker_area_px, kExpectedMarkerAreaPx);
    EXPECT_DOUBLE_EQ(meas.block_area_px, kExpectedBlockAreaPx);
}

/**
 * Purpose:    Proves top-border contact triggers ProbeStatus::kFovClipped and a missing marker
 *             triggers ProbeStatus::kNotFound.
 * Input:      None.
 * Output:     None.
 * Complexity: O(W * H) time and memory.
 * Hazards:    None.
 */
TEST(HsvProbeGeometryTest, TopBorderTouchFlagsFovClippedAndMissingMarkerFlagsNotFound) {
    const auto sys_cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto cfg = ProbeGeometryConfig::from_system_config(sys_cfg);

    cv::Mat clipped = make_blank_tile(sys_cfg);
    cv::rectangle(clipped, cv::Rect(kBlockX, kClippedBlockY, kBlockWidth, kClippedBlockHeight),
                  cv::Scalar(kBlockRed, kBlockGreen, kBlockBlue), cv::FILLED);
    cv::rectangle(clipped, cv::Rect(kLeftMarkerX, kClippedMarkerY, kMarkerWidth, kMarkerHeight),
                  cv::Scalar(0.0, kMarkerGreen, 0.0), cv::FILLED);
    cv::rectangle(clipped, cv::Rect(kRightMarkerX, kClippedMarkerY, kMarkerWidth, kMarkerHeight),
                  cv::Scalar(0.0, kMarkerGreen, 0.0), cv::FILLED);

    const auto meas_clip = measure_side_tile(clipped, cfg);
    EXPECT_EQ(meas_clip.status, ProbeStatus::kFovClipped);

    cv::Mat one_marker = make_blank_tile(sys_cfg);
    cv::rectangle(one_marker, cv::Rect(kBlockX, kBlockY, kBlockWidth, kBlockHeight),
                  cv::Scalar(kBlockRed, kBlockGreen, kBlockBlue), cv::FILLED);
    cv::rectangle(one_marker, cv::Rect(kLeftMarkerX, kMarkerY, kMarkerWidth, kMarkerHeight),
                  cv::Scalar(0.0, kMarkerGreen, 0.0), cv::FILLED);

    const auto meas_missing = measure_side_tile(one_marker, cfg);
    EXPECT_EQ(meas_missing.status, ProbeStatus::kNotFound);
}

}  // namespace
