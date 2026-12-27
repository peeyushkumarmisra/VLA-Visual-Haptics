/**
 * gripper_centering_controller.hpp
 * What:  Real-time 1 kHz ros2_control effort plugin coupling the two independent prismatic fingers
 *        via compute_gripper_efforts() (squeeze conservation, opening-jam guard and watchdog).
 * Core:  vh_control::core::compute_gripper_efforts (called inside update())
 * Shell: GripperCenteringController (ros2_control lifecycle, lock-free atomics, ROS subscription)
 */

#pragma once

#include <atomic>
#include <controller_interface/controller_interface.hpp>
#include <cstdint>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <string>

#include "vh_control/core/system_config.hpp"

namespace vh_control::controllers {

/** Real-time 1 kHz effort controller plugin for finger centering with a command watchdog. */
class GripperCenteringController : public controller_interface::ControllerInterface {
  public:
    /**
     * Purpose:    Declares node parameters for params_yaml_path, finger joint names and
     *             force topic.
     * Input:      None.
     * Output:     CallbackReturn::SUCCESS on declaration.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    controller_interface::CallbackReturn on_init() override;

    /**
     * Purpose:    Loads params.yaml via SystemConfig::from_yaml_file and subscribes to force_topic.
     * Input:      previous_state rclcpp_lifecycle::State (unused).
     * Output:     CallbackReturn::SUCCESS or CallbackReturn::ERROR on invalid config path.
     * Complexity: O(n) in params.yaml file size.
     * Hazards:    Returns ERROR and logs when params_yaml_path is empty or fails validation.
     */
    controller_interface::CallbackReturn on_configure(
        const rclcpp_lifecycle::State& previous_state) override;

    /**
     * Purpose:    Claims effort command interfaces for left and right gripper prismatic joints.
     * Input:      None.
     * Output:     InterfaceConfiguration listing both effort interfaces.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] controller_interface::InterfaceConfiguration command_interface_configuration()
        const override;

    /**
     * Purpose:    Claims position and velocity state interfaces for both gripper prismatic joints.
     * Input:      None.
     * Output:     InterfaceConfiguration listing four state interfaces.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] controller_interface::InterfaceConfiguration state_interface_configuration()
        const override;

    /**
     * Purpose:    Caches flat hardware interface indices once so update() performs zero lookups.
     * Input:      previous_state rclcpp_lifecycle::State (unused).
     * Output:     CallbackReturn::SUCCESS or CallbackReturn::ERROR if any interface is missing.
     * Complexity: O(I) over exported hardware interfaces I.
     * Hazards:    Returns ERROR if either finger effort, position or velocity handle is absent.
     */
    controller_interface::CallbackReturn on_activate(
        const rclcpp_lifecycle::State& previous_state) override;

    /**
     * Purpose:    Zeroes both finger effort command interfaces cleanly on controller deactivation.
     * Input:      previous_state rclcpp_lifecycle::State (unused).
     * Output:     CallbackReturn::SUCCESS.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    controller_interface::CallbackReturn on_deactivate(
        const rclcpp_lifecycle::State& previous_state) override;

    /**
     * Purpose:    Executes one lock-free, allocation-free 1 kHz finger centering and watchdog tick.
     * Input:      time current controller clock time, period control step duration (unused).
     * Output:     return_type::OK.
     * Complexity: O(1) time, O(0) heap allocation.
     * Hazards:    Skips writing efforts when hardware state optionals are temporarily unavailable.
     */
    controller_interface::return_type update(const rclcpp::Time& time,
                                             const rclcpp::Duration& period) override;

  private:
    static constexpr int kUnboundIndex = -1;

    vh_control::core::SystemConfig cfg_{};
    std::string left_joint_{"gripper_left_joint"};
    std::string right_joint_{"gripper_right_joint"};
    std::string force_topic_{"/gripper/force_cmd"};

    std::atomic<bool> has_cmd_{false};
    std::atomic<double> raw_squeeze_cmd_n_{0.0};
    std::atomic<std::int64_t> last_cmd_ns_{0};

    int left_effort_idx_{kUnboundIndex};
    int right_effort_idx_{kUnboundIndex};
    int left_pos_idx_{kUnboundIndex};
    int left_vel_idx_{kUnboundIndex};
    int right_pos_idx_{kUnboundIndex};
    int right_vel_idx_{kUnboundIndex};

    rclcpp::Subscription<std_msgs::msg::Float64>::SharedPtr force_sub_;
};

}  // namespace vh_control::controllers
