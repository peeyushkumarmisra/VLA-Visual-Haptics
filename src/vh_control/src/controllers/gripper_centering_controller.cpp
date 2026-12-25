/**
 * gripper_centering_controller.cpp
 * What:  Implements the real-time 1 kHz ros2_control GripperCenteringController plugin.
 * Core:  Delegates effort computation to vh_control::core::compute_gripper_efforts.
 * Shell: Manages ros2_control lifecycle hooks, lock-free atomic bridge and ROS 2 force topic.
 */

#include "vh_control/controllers/gripper_centering_controller.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <hardware_interface/types/hardware_interface_type_values.hpp>
#include <initializer_list>
#include <pluginlib/class_list_macros.hpp>
#include <string>
#include <string_view>

#include "vh_control/core/gripper_law.hpp"

namespace vh_control::controllers {

namespace {

using controller_interface::CallbackReturn;
using controller_interface::interface_configuration_type;
using controller_interface::InterfaceConfiguration;

constexpr double kNsToSeconds = 1.0e-9;

/**
 * Purpose:    Concatenates string_view segments into one pre-reserved std::string.
 * Input:      parts initializer_list of string_view fragments.
 * Output:     std::string.
 * Complexity: O(n) in total string length.
 * Hazards:    None.
 */
std::string join_parts(std::initializer_list<std::string_view> parts) {
    std::size_t total = 0;
    for (const auto part : parts) {
        total += part.size();
    }
    std::string out;
    out.reserve(total);
    for (const auto part : parts) {
        out.append(part);
    }
    return out;
}

/**
 * Purpose:    Finds the flat vector index of a named ros2_control joint interface.
 * Input:      interfaces loaned interface container, joint_name and iface_type strings.
 * Output:     int non-negative index, or -1 if not found.
 * Complexity: O(I) over interface count I.
 * Hazards:    None.
 */
template <typename InterfaceVec>
int find_interface_index(const InterfaceVec& interfaces, const std::string& joint_name,
                         const std::string& iface_type) {
    for (std::size_t idx = 0; idx < interfaces.size(); ++idx) {
        if (interfaces[idx].get_prefix_name() == joint_name &&
            interfaces[idx].get_interface_name() == iface_type) {
            return static_cast<int>(idx);
        }
    }
    return -1;
}

}  // namespace

CallbackReturn GripperCenteringController::on_init() {
    auto node = get_node();
    node->declare_parameter<std::string>("params_yaml_path", "");
    node->declare_parameter<std::string>("left_joint", "gripper_left_joint");
    node->declare_parameter<std::string>("right_joint", "gripper_right_joint");
    node->declare_parameter<std::string>("force_topic", "/gripper/force_cmd");
    return CallbackReturn::SUCCESS;
}

CallbackReturn GripperCenteringController::on_configure(
    const rclcpp_lifecycle::State& previous_state) {
    (void)previous_state;
    auto node = get_node();
    const std::string params_path = node->get_parameter("params_yaml_path").as_string();
    // NEGATIVE SPACE
    if (params_path.empty()) {
        RCLCPP_ERROR(node->get_logger(),
                     "GripperCenteringController requires non-empty 'params_yaml_path' parameter");
        return CallbackReturn::ERROR;
    }

    try {
        cfg_ = vh_control::core::SystemConfig::from_yaml_file(params_path);
    } catch (const std::exception& ex) {
        RCLCPP_ERROR(node->get_logger(), "Failed to load params.yaml: %s", ex.what());
        return CallbackReturn::ERROR;
    }

    left_joint_ = node->get_parameter("left_joint").as_string();
    right_joint_ = node->get_parameter("right_joint").as_string();
    force_topic_ = node->get_parameter("force_topic").as_string();

    has_cmd_.store(false, std::memory_order_relaxed);
    raw_squeeze_cmd_n_.store(cfg_.open_force, std::memory_order_relaxed);
    last_cmd_ns_.store(0, std::memory_order_relaxed);

    const auto qos_depth = static_cast<std::size_t>(cfg_.perception.qos_depth);
    force_sub_ = node->create_subscription<std_msgs::msg::Float64>(
        force_topic_, rclcpp::QoS(qos_depth),
        [this](const std_msgs::msg::Float64::ConstSharedPtr& msg) {
            // NEGATIVE SPACE
            if (!std::isfinite(msg->data)) {
                return;
            }
            const std::int64_t stamp_ns = get_node()->get_clock()->now().nanoseconds();
            raw_squeeze_cmd_n_.store(msg->data, std::memory_order_relaxed);
            last_cmd_ns_.store(stamp_ns, std::memory_order_relaxed);
            has_cmd_.store(true, std::memory_order_release);
        });

    return CallbackReturn::SUCCESS;
}

InterfaceConfiguration GripperCenteringController::command_interface_configuration() const {
    return {
        interface_configuration_type::INDIVIDUAL,
        {
            join_parts({left_joint_, "/", hardware_interface::HW_IF_EFFORT}),
            join_parts({right_joint_, "/", hardware_interface::HW_IF_EFFORT}),
        },
    };
}

InterfaceConfiguration GripperCenteringController::state_interface_configuration() const {
    return {
        interface_configuration_type::INDIVIDUAL,
        {
            join_parts({left_joint_, "/", hardware_interface::HW_IF_POSITION}),
            join_parts({left_joint_, "/", hardware_interface::HW_IF_VELOCITY}),
            join_parts({right_joint_, "/", hardware_interface::HW_IF_POSITION}),
            join_parts({right_joint_, "/", hardware_interface::HW_IF_VELOCITY}),
        },
    };
}

CallbackReturn GripperCenteringController::on_activate(
    const rclcpp_lifecycle::State& previous_state) {
    (void)previous_state;
    left_effort_idx_ =
        find_interface_index(command_interfaces_, left_joint_, hardware_interface::HW_IF_EFFORT);
    right_effort_idx_ =
        find_interface_index(command_interfaces_, right_joint_, hardware_interface::HW_IF_EFFORT);
    left_pos_idx_ =
        find_interface_index(state_interfaces_, left_joint_, hardware_interface::HW_IF_POSITION);
    left_vel_idx_ =
        find_interface_index(state_interfaces_, left_joint_, hardware_interface::HW_IF_VELOCITY);
    right_pos_idx_ =
        find_interface_index(state_interfaces_, right_joint_, hardware_interface::HW_IF_POSITION);
    right_vel_idx_ =
        find_interface_index(state_interfaces_, right_joint_, hardware_interface::HW_IF_VELOCITY);

    // NEGATIVE SPACE
    if (left_effort_idx_ < 0 || right_effort_idx_ < 0 || left_pos_idx_ < 0 || left_vel_idx_ < 0 ||
        right_pos_idx_ < 0 || right_vel_idx_ < 0) {
        RCLCPP_ERROR(get_node()->get_logger(), "Missing required gripper state/command interface");
        return CallbackReturn::ERROR;
    }

    RCLCPP_INFO(
        get_node()->get_logger(),
        "1 kHz GripperCenteringController active (K=%.1f N/m, D=%.1f N*s/m, timeout=%.2f s)",
        cfg_.centering_stiffness, cfg_.centering_damping, cfg_.cmd_timeout);
    return CallbackReturn::SUCCESS;
}

CallbackReturn GripperCenteringController::on_deactivate(
    const rclcpp_lifecycle::State& previous_state) {
    (void)previous_state;
    if (left_effort_idx_ >= 0 && right_effort_idx_ >= 0) {
        [[maybe_unused]] const bool l_ok =
            command_interfaces_[static_cast<std::size_t>(left_effort_idx_)].set_value(0.0);
        [[maybe_unused]] const bool r_ok =
            command_interfaces_[static_cast<std::size_t>(right_effort_idx_)].set_value(0.0);
    }
    return CallbackReturn::SUCCESS;
}

controller_interface::return_type GripperCenteringController::update(
    const rclcpp::Time& time, const rclcpp::Duration& period) {
    (void)period;
    const auto l_pos = state_interfaces_[static_cast<std::size_t>(left_pos_idx_)].get_optional();
    const auto r_pos = state_interfaces_[static_cast<std::size_t>(right_pos_idx_)].get_optional();
    const auto l_vel = state_interfaces_[static_cast<std::size_t>(left_vel_idx_)].get_optional();
    const auto r_vel = state_interfaces_[static_cast<std::size_t>(right_vel_idx_)].get_optional();
    if (!l_pos.has_value() || !r_pos.has_value() || !l_vel.has_value() || !r_vel.has_value()) {
        return controller_interface::return_type::OK;
    }

    // CONTRACT
    const bool has_cmd = has_cmd_.load(std::memory_order_acquire);
    const double raw_cmd = raw_squeeze_cmd_n_.load(std::memory_order_relaxed);
    const std::int64_t cmd_ns = last_cmd_ns_.load(std::memory_order_relaxed);
    const double age_s = static_cast<double>(time.nanoseconds() - cmd_ns) * kNsToSeconds;

    const auto efforts = vh_control::core::compute_gripper_efforts(cfg_, has_cmd, raw_cmd, age_s,
                                                                   *l_pos, *r_pos, *l_vel, *r_vel);

    [[maybe_unused]] const bool l_ok =
        command_interfaces_[static_cast<std::size_t>(left_effort_idx_)].set_value(
            efforts.left_effort_n);
    [[maybe_unused]] const bool r_ok =
        command_interfaces_[static_cast<std::size_t>(right_effort_idx_)].set_value(
            efforts.right_effort_n);
    return controller_interface::return_type::OK;
}

}  // namespace vh_control::controllers

PLUGINLIB_EXPORT_CLASS(vh_control::controllers::GripperCenteringController,
                       controller_interface::ControllerInterface)
