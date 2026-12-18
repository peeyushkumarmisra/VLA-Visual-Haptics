/**
 * hsv_probe_geometry.cpp
 * What:  Implements 8-connected HSV blob segmentation, sub-pixel centroid extraction and
 *        bounding-box border-margin clipping detection on the cam_side RGB tile.
 * Core:  ProbeGeometryConfig::from_system_config, measure_side_tile
 * Shell: None (pure OpenCV computation).
 */

#include "vh_perception/hsv_probe_geometry.hpp"

#include <algorithm>
#include <cstddef>
#include <opencv2/imgproc.hpp>
#include <utility>
#include <vector>

namespace vh_perception {

namespace {

using vh_control::core::invariant;
using vh_control::core::ProbeStatus;

constexpr int kEightConnected = 8;
constexpr std::size_t kRequiredMarkerCount = 2U;
constexpr double kMidpointHalfScale = 0.5;

/** One segmented HSV blob with sub-pixel centroid, pixel area and bounding box. */
// TYPED
struct SegmentedBlob {
    cv::Point2d centroid_px{0.0, 0.0};
    double area_px{0.0};
    cv::Rect bbox;
};

/**
 * Purpose:    Checks whether a blob bounding box enters the border_margin band on any image edge.
 * Input:      box cv::Rect, width_px/height_px tile dimensions and margin_px border band.
 * Output:     bool true when any edge of box lies within margin_px of the tile border.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
bool touches_border(const cv::Rect& box, int width_px, int height_px, int margin_px) {
    return (box.x < margin_px) || (box.y < margin_px) ||
           ((box.x + box.width) > (width_px - margin_px)) ||
           ((box.y + box.height) > (height_px - margin_px));
}

/**
 * Purpose:    Segments 8-connected blobs inside an HSV band, filters by min_area_px and sorts
 *             descending by area.
 * Input:      hsv_img CV_8UC3 HSV image, band HsvBand and min_area_px threshold.
 * Output:     std::vector<SegmentedBlob> sorted largest-first.
 * Complexity: O(W * H + B log B) in pixels and surviving blob count B.
 * Hazards:    None.
 */
std::vector<SegmentedBlob> extract_blobs(const cv::Mat& hsv_img, const HsvBand& band,
                                         double min_area_px) {
    cv::Mat mask;
    cv::inRange(hsv_img, band.lower, band.upper, mask);

    cv::Mat labels;
    cv::Mat stats;
    cv::Mat centroids;
    const int count =
        cv::connectedComponentsWithStats(mask, labels, stats, centroids, kEightConnected, CV_32S);

    std::vector<SegmentedBlob> blobs;
    for (int label = 1; label < count; ++label) {
        const auto area = static_cast<double>(stats.at<int>(label, cv::CC_STAT_AREA));
        if (area < min_area_px) {
            continue;
        }
        SegmentedBlob blob;
        blob.centroid_px =
            cv::Point2d(centroids.at<double>(label, 0), centroids.at<double>(label, 1));
        blob.area_px = area;
        blob.bbox = cv::Rect(
            stats.at<int>(label, cv::CC_STAT_LEFT), stats.at<int>(label, cv::CC_STAT_TOP),
            stats.at<int>(label, cv::CC_STAT_WIDTH), stats.at<int>(label, cv::CC_STAT_HEIGHT));
        blobs.push_back(blob);
    }

    std::sort(blobs.begin(), blobs.end(),
              [](const SegmentedBlob& a, const SegmentedBlob& b) { return a.area_px > b.area_px; });
    return blobs;
}

/**
 * Purpose:    Converts a 3-element HsvTriple from params.yaml into a cv::Scalar.
 * Input:      triple HsvTriple (H, S, V).
 * Output:     cv::Scalar.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
cv::Scalar to_scalar(const vh_control::core::HsvTriple& triple) {
    return {triple[0], triple[1], triple[2]};
}

}  // namespace

ProbeGeometryConfig ProbeGeometryConfig::from_system_config(
    const vh_control::core::SystemConfig& sys_cfg) {
    sys_cfg.validate();
    ProbeGeometryConfig cfg;
    cfg.marker_hsv.lower = to_scalar(sys_cfg.perception.marker_hsv_lower);
    cfg.marker_hsv.upper = to_scalar(sys_cfg.perception.marker_hsv_upper);
    cfg.block_hsv.lower = to_scalar(sys_cfg.perception.block_hsv_lower);
    cfg.block_hsv.upper = to_scalar(sys_cfg.perception.block_hsv_upper);
    cfg.border_margin_px = sys_cfg.border_margin;
    cfg.min_marker_area_px = sys_cfg.min_marker_area;
    cfg.min_block_area_px = sys_cfg.min_block_area;
    return cfg;
}

SideTileMeasurement measure_side_tile(const cv::Mat& side_tile_rgb,
                                      const ProbeGeometryConfig& cfg) {
    // NEGATIVE SPACE
    invariant(!side_tile_rgb.empty(), "side_tile_rgb must not be empty");
    invariant(side_tile_rgb.type() == CV_8UC3,
              "side_tile_rgb must be 8-bit 3-channel RGB (CV_8UC3)");
    invariant(cfg.border_margin_px >= 0, "border_margin_px must be >= 0");

    cv::Mat hsv;
    cv::cvtColor(side_tile_rgb, hsv, cv::COLOR_RGB2HSV);

    const std::vector<SegmentedBlob> markers =
        extract_blobs(hsv, cfg.marker_hsv, cfg.min_marker_area_px);
    const std::vector<SegmentedBlob> blocks =
        extract_blobs(hsv, cfg.block_hsv, cfg.min_block_area_px);

    SideTileMeasurement out;
    if (markers.size() < kRequiredMarkerCount || blocks.empty()) {
        out.status = ProbeStatus::kNotFound;
        return out;
    }

    SegmentedBlob left_m = markers[0];
    SegmentedBlob right_m = markers[1];
    if (left_m.centroid_px.x > right_m.centroid_px.x) {
        std::swap(left_m, right_m);
    }
    const SegmentedBlob& block = blocks.front();

    // CONTRACT
    out.d_px = right_m.centroid_px.x - left_m.centroid_px.x;
    out.fingers_cy_px = kMidpointHalfScale * (left_m.centroid_px.y + right_m.centroid_px.y);
    out.block_cy_px = block.centroid_px.y;
    out.left_marker_area_px = left_m.area_px;
    out.right_marker_area_px = right_m.area_px;
    out.block_area_px = block.area_px;

    const int width_px = side_tile_rgb.cols;
    const int height_px = side_tile_rgb.rows;
    const int margin_px = cfg.border_margin_px;
    if (touches_border(left_m.bbox, width_px, height_px, margin_px) ||
        touches_border(right_m.bbox, width_px, height_px, margin_px) ||
        touches_border(block.bbox, width_px, height_px, margin_px)) {
        out.status = ProbeStatus::kFovClipped;
    } else {
        out.status = ProbeStatus::kValid;
    }
    return out;
}

}  // namespace vh_perception
