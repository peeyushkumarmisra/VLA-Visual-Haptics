/**
 * dual_cam_perception_node.cpp
 * What:  Single-process zero-copy C++17 perception node synchronizing cam_side and cam_top,
 *        stitching the 224x224 RGB canvas and publishing stateless HSV ProbeObservation messages.
 * Core:  Delegates HSV blob segmentation and border-margin checks to measure_side_tile().
 * Shell: DualCamPerceptionNode (ApproximateTime sync, cv_bridge, ROS 2 publishers and parameters)
 */

#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>

#include <cstddef>
#include <cstdint>
#include <cv_bridge/cv_bridge.hpp>
#include <functional>
#include <memory>
#include <opencv2/imgproc.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <string>

#include "vh_control/core/system_config.hpp"
#include "vh_interfaces/msg/probe_observation.hpp"
#include "vh_perception/hsv_probe_geometry.hpp"

namespace vh_perception {

namespace {

constexpr int kStackedTileCount = 2;

}  // namespace

/** Synchronized dual-camera stitcher and stateless optical-haptic probe publisher. */
class DualCamPerceptionNode : public rclcpp::Node {
  public:
    using ImageMsg = sensor_msgs::msg::Image;
    using ApproxPolicy = message_filters::sync_policies::ApproximateTime<ImageMsg, ImageMsg>;

    /**
     * Purpose:    Loads params.yaml via params_yaml_path, initializes ApproximateTime sync for
     *             cam_side + cam_top and creates stitched_canvas and probe_observation publishers.
     * Input:      None (reads ROS 2 parameters params_yaml_path and topic names).
     * Output:     Initialized DualCamPerceptionNode.
     * Complexity: O(n) in params.yaml file size.
     * Hazards:    ContractViolationError if params.yaml cannot be loaded or fails validation.
     *             The sync callback needs std::bind: message_filters calls it with nine arguments,
     *             and only std::bind drops the extra ones.
     */
    DualCamPerceptionNode() : rclcpp::Node("dual_cam_perception_node") {
        const auto params_path = declare_parameter<std::string>("params_yaml_path", "");
        const auto side_topic = declare_parameter<std::string>("side_topic", "/cam_side/image");
        const auto top_topic = declare_parameter<std::string>("top_topic", "/cam_top/image");
        const auto canvas_topic =
            declare_parameter<std::string>("canvas_topic", "/perception/stitched_canvas");
        const auto probe_topic =
            declare_parameter<std::string>("probe_topic", "/perception/probe_observation");

        const auto sys_cfg = vh_control::core::SystemConfig::from_yaml_file(params_path);
        probe_cfg_ = ProbeGeometryConfig::from_system_config(sys_cfg);
        tile_width_px_ = sys_cfg.perception.tile_width;
        tile_height_px_ = sys_cfg.perception.tile_height;
        error_throttle_ms_ = sys_cfg.perception.error_throttle_ms;

        side_sub_.subscribe(this, side_topic, rmw_qos_profile_sensor_data);
        top_sub_.subscribe(this, top_topic, rmw_qos_profile_sensor_data);

        const auto sync_queue = static_cast<std::uint32_t>(sys_cfg.perception.sync_queue_size);
        sync_ = std::make_shared<message_filters::Synchronizer<ApproxPolicy>>(
            ApproxPolicy(sync_queue), side_sub_, top_sub_);
        sync_->setMaxIntervalDuration(rclcpp::Duration::from_seconds(sys_cfg.perception.sync_slop));
        sync_->registerCallback(std::bind(&DualCamPerceptionNode::on_synced_pair, this,
                                          std::placeholders::_1, std::placeholders::_2));

        const auto qos_depth = static_cast<std::size_t>(sys_cfg.perception.qos_depth);
        canvas_pub_ = create_publisher<ImageMsg>(canvas_topic, rclcpp::QoS(qos_depth));
        probe_pub_ = create_publisher<vh_interfaces::msg::ProbeObservation>(probe_topic,
                                                                            rclcpp::QoS(qos_depth));

        RCLCPP_INFO(get_logger(),
                    "DualCamPerceptionNode active: [%s + %s] -> %dx%d canvas & ProbeObservation "
                    "(margin=%d px)",
                    side_topic.c_str(), top_topic.c_str(), tile_width_px_,
                    kStackedTileCount * tile_height_px_, probe_cfg_.border_margin_px);
    }

  private:
    /**
     * Purpose:    Resizes synchronized cam_side and cam_top frames, extracts stateless HSV probe
     *             geometry on cam_side and publishes both ProbeObservation and 224x224 canvas.
     * Input:      side_msg and top_msg synchronized RGB8 Image shared pointers.
     * Output:     None.
     * Complexity: O(W * H) in frame pixels.
     * Hazards:    Logs throttled error and drops the pair if cv_bridge conversion fails.
     */
    void on_synced_pair(const ImageMsg::ConstSharedPtr& side_msg,
                        const ImageMsg::ConstSharedPtr& top_msg) {
        cv_bridge::CvImageConstPtr side_cv;
        cv_bridge::CvImageConstPtr top_cv;
        try {
            side_cv = cv_bridge::toCvShare(side_msg, "rgb8");
            top_cv = cv_bridge::toCvShare(top_msg, "rgb8");
        } catch (const cv_bridge::Exception& ex) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), error_throttle_ms_,
                                  "cv_bridge toCvShare failed: %s", ex.what());
            return;
        }

        const cv::Size tile_sz(tile_width_px_, tile_height_px_);
        cv::Mat side_tile;
        cv::Mat top_tile;
        cv::resize(side_cv->image, side_tile, tile_sz, 0.0, 0.0, cv::INTER_AREA);
        cv::resize(top_cv->image, top_tile, tile_sz, 0.0, 0.0, cv::INTER_AREA);

        const SideTileMeasurement meas = measure_side_tile(side_tile, probe_cfg_);

        // CONTRACT
        const rclcpp::Time t_side(side_msg->header.stamp);
        const rclcpp::Time t_top(top_msg->header.stamp);
        std_msgs::msg::Header hdr;
        hdr.stamp = (t_side < t_top) ? side_msg->header.stamp : top_msg->header.stamp;
        hdr.frame_id = "stitched_canvas";

        vh_interfaces::msg::ProbeObservation obs;
        obs.header = hdr;
        obs.status = static_cast<std::uint8_t>(meas.status);
        obs.d_px = meas.d_px;
        obs.fingers_cy_px = meas.fingers_cy_px;
        obs.block_cy_px = meas.block_cy_px;
        obs.left_marker_area_px = meas.left_marker_area_px;
        obs.right_marker_area_px = meas.right_marker_area_px;
        obs.block_area_px = meas.block_area_px;
        probe_pub_->publish(obs);

        cv::Mat canvas_rgb;
        cv::vconcat(side_tile, top_tile, canvas_rgb);
        canvas_pub_->publish(*cv_bridge::CvImage(hdr, "rgb8", canvas_rgb).toImageMsg());
    }

    ProbeGeometryConfig probe_cfg_{};
    int tile_width_px_{0};
    int tile_height_px_{0};
    int error_throttle_ms_{0};

    message_filters::Subscriber<ImageMsg> side_sub_;
    message_filters::Subscriber<ImageMsg> top_sub_;
    std::shared_ptr<message_filters::Synchronizer<ApproxPolicy>> sync_;
    rclcpp::Publisher<ImageMsg>::SharedPtr canvas_pub_;
    rclcpp::Publisher<vh_interfaces::msg::ProbeObservation>::SharedPtr probe_pub_;
};

}  // namespace vh_perception

/**
 * Purpose:    Entry point spinning DualCamPerceptionNode until ROS 2 shutdown.
 * Input:      argc and argv CLI arguments forwarded to rclcpp::init.
 * Output:     int process exit code 0.
 * Complexity: O(1) startup plus ROS 2 executor loop.
 * Hazards:    None.
 */
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<vh_perception::DualCamPerceptionNode>());
    rclcpp::shutdown();
    return 0;
}
