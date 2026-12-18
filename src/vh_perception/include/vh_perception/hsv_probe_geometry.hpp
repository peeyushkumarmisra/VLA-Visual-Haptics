/**
 * hsv_probe_geometry.hpp
 * What:  Stateless OpenCV HSV optical-haptic feature extractor with FOV border-margin clipping
 *        detection for the cam_side tile.
 * Core:  ProbeGeometryConfig::from_system_config, measure_side_tile
 * Shell: None (pure image processing; DualCamPerceptionNode wraps ROS 2 camera sync and topics).
 */

#pragma once

#include <opencv2/core.hpp>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/system_config.hpp"

namespace vh_perception {

/** Lower and upper OpenCV 8-bit HSV thresholds loaded from params.yaml. */
// TYPED
struct HsvBand {
    cv::Scalar lower{0.0, 0.0, 0.0};
    cv::Scalar upper{0.0, 0.0, 0.0};
};

/** Stateless HSV segmentation and FOV border-margin configuration from SystemConfig. */
// TYPED
struct ProbeGeometryConfig {
    HsvBand marker_hsv{};
    HsvBand block_hsv{};
    int border_margin_px{0};
    double min_marker_area_px{0.0};
    double min_block_area_px{0.0};

    /**
     * Purpose:    Builds a validated ProbeGeometryConfig directly from SystemConfig (params.yaml).
     * Input:      sys_cfg SystemConfig owning HSV bands, border_margin and minimum blob areas.
     * Output:     ProbeGeometryConfig with zero hardcoded thresholds.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError if sys_cfg fails validation.
     */
    [[nodiscard]] static ProbeGeometryConfig from_system_config(
        const vh_control::core::SystemConfig& sys_cfg);
};

/** Per-frame stateless marker gap, vertical centroids, blob areas and validity status. */
// TYPED
struct SideTileMeasurement {
    vh_control::core::ProbeStatus status{vh_control::core::ProbeStatus::kNotFound};
    double d_px{0.0};
    double fingers_cy_px{0.0};
    double block_cy_px{0.0};
    double left_marker_area_px{0.0};
    double right_marker_area_px{0.0};
    double block_area_px{0.0};
};

/**
 * Purpose:    Extracts sub-pixel fingertip marker gap, centroids and FOV clipping status from one
 *             8-bit RGB cam_side tile without keeping any mutable cross-frame state.
 * Input:      side_tile_rgb cv::Mat (CV_8UC3) and cfg ProbeGeometryConfig from params.yaml.
 * Output:     SideTileMeasurement with kValid, kFovClipped or kNotFound status.
 * Complexity: O(W * H) time and memory in tile pixel dimensions.
 * Hazards:    ContractViolationError if side_tile_rgb is empty, not CV_8UC3 or border_margin < 0.
 */
[[nodiscard]] SideTileMeasurement measure_side_tile(const cv::Mat& side_tile_rgb,
                                                    const ProbeGeometryConfig& cfg);

}  // namespace vh_perception
