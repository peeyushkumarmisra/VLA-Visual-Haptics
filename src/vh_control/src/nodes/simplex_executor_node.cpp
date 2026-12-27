/**
 * simplex_executor_node.cpp
 * What:  Unified 50 Hz ROS 2 executor node wrapping SystemConfig, UrdfKinematics, HapticTracker,
 *        SimplexShield and ExpertFsm for both expert data collection and closed-loop VLA policy.
 * Core:  Delegates all kinematics, haptic latching, safety projection and FSM steps to vh_control.
 * Shell: SimplexExecutorNode (ROS 2 parameters, topics, /control/start_episode service, 50 Hz loop)
 */

#include <algorithm>
#include <array>
#include <builtin_interfaces/msg/duration.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64.hpp>
#include <string>
#include <string_view>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <trajectory_msgs/msg/joint_trajectory_point.hpp>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/expert_fsm.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/simplex_shield.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"
#include "vh_interfaces/msg/desired_action.hpp"
#include "vh_interfaces/msg/executor_status.hpp"
#include "vh_interfaces/msg/probe_observation.hpp"
#include "vh_interfaces/srv/start_episode.hpp"

namespace vh_control::nodes {

namespace {

using vh_control::core::BinId;
using vh_control::core::ContractViolationError;
using vh_control::core::EpisodePhase;
using vh_control::core::ExecutionMode;
using vh_control::core::ExpertFsm;
using vh_control::core::ExpertTickOutput;
using vh_control::core::FingerPair;
using vh_control::core::HapticSnapshot;
using vh_control::core::HapticTracker;
using vh_control::core::JointAngles;
using vh_control::core::kArmDof;
using vh_control::core::kPromptCount;
using vh_control::core::MassClass;
using vh_control::core::ProbeStatus;
using vh_control::core::PromptId;
using vh_control::core::RawProbeSample;
using vh_control::core::SafeArmCommand;
using vh_control::core::SafeForceCommand;
using vh_control::core::ShadowInput;
using vh_control::core::SimplexShield;
using vh_control::core::StiffnessClass;
using vh_control::core::SystemConfig;
using vh_control::core::TrajectoryWaypoint;
using vh_control::core::UrdfKinematics;

constexpr double kSecToNs = 1.0e9;
constexpr double kPolicyRouteYawFraction = 0.72;
constexpr double kPolicyCenterYawScale = 2.0;
constexpr std::size_t kRetreatHighCheckIdx = 3U;

/**
 * Purpose:    Joins string fragments into one pre-reserved std::string without reallocations.
 * Input:      parts initializer_list of string_view segments.
 * Output:     std::string concatenation.
 * Complexity: O(n) in total byte length.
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
 * Purpose:    Converts a non-negative duration in seconds into builtin_interfaces::msg::Duration.
 * Input:      seconds double duration in s.
 * Output:     builtin_interfaces::msg::Duration.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    Negative values clamp cleanly to zero.
 */
builtin_interfaces::msg::Duration to_ros_duration(double seconds) {
    const double clamped = std::max(0.0, seconds);
    const auto sec = static_cast<std::int32_t>(std::floor(clamped));
    const auto nsec = static_cast<std::uint32_t>(std::round((clamped - sec) * kSecToNs));
    builtin_interfaces::msg::Duration out;
    out.sec = sec;
    out.nanosec = nsec;
    return out;
}

/**
 * Purpose:    Decodes a ProbeObservation wire status code into the typed ProbeStatus enum.
 * Input:      wire uint8 status byte and out ProbeStatus pointer.
 * Output:     bool true when wire matches a defined ProbeStatus constant.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
bool decode_probe_status(std::uint8_t wire, ProbeStatus* out) {
    switch (wire) {
        case vh_interfaces::msg::ProbeObservation::STATUS_VALID:
            *out = ProbeStatus::kValid;
            return true;
        case vh_interfaces::msg::ProbeObservation::STATUS_NOT_FOUND:
            *out = ProbeStatus::kNotFound;
            return true;
        case vh_interfaces::msg::ProbeObservation::STATUS_OCCLUDED:
            *out = ProbeStatus::kOccluded;
            return true;
        case vh_interfaces::msg::ProbeObservation::STATUS_FOV_CLIPPED:
            *out = ProbeStatus::kFovClipped;
            return true;
        default:
            return false;
    }
}

/**
 * Purpose:    Verifies every floating-point measurement in a ProbeObservation is finite.
 * Input:      msg ProbeObservation ROS message.
 * Output:     bool true when all six scalar measurements are finite.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
bool probe_fields_finite(const vh_interfaces::msg::ProbeObservation& msg) {
    return std::isfinite(msg.d_px) && std::isfinite(msg.fingers_cy_px) &&
           std::isfinite(msg.block_cy_px) && std::isfinite(msg.left_marker_area_px) &&
           std::isfinite(msg.right_marker_area_px) && std::isfinite(msg.block_area_px);
}

}  // namespace

/** Unified 50 Hz ROS 2 executor node for both scripted expert episodes and closed-loop policies. */
class SimplexExecutorNode : public rclcpp::Node {
  public:
    /**
     * Purpose:    Loads params.yaml and the robot URDF, initializes the pure control core and
     *             wires ROS 2 subscriptions, publishers, start service and 50 Hz timer.
     * Input:      None (reads params_yaml_path, robot_description and urdf_path ROS parameters).
     * Output:     Initialized SimplexExecutorNode.
     * Complexity: O(I * W) startup IK time inside ExpertFsm.
     * Hazards:    ContractViolationError if params.yaml or robot URDF cannot be loaded or
     * validated.
     */
    SimplexExecutorNode() : rclcpp::Node("simplex_executor_node") {
        const auto params_path = declare_parameter<std::string>("params_yaml_path", "");
        const auto urdf_xml = declare_parameter<std::string>("robot_description", "");
        const auto urdf_path = declare_parameter<std::string>("urdf_path", "");

        cfg_ = SystemConfig::from_yaml_file(params_path);
        kin_ = std::make_unique<UrdfKinematics>(!urdf_xml.empty()
                                                    ? UrdfKinematics::from_urdf_xml(urdf_xml)
                                                    : UrdfKinematics::from_urdf_file(urdf_path));
        tracker_ = std::make_unique<HapticTracker>(cfg_);
        shield_ = std::make_unique<SimplexShield>(cfg_, *kin_);
        expert_ = std::make_unique<ExpertFsm>(cfg_, *kin_);

        init_runtime_limits();
        wire_ros_interfaces();

        RCLCPP_INFO(get_logger(), "SimplexExecutorNode ready at %.0f Hz (policy %.0f Hz)",
                    cfg_.control_rate, cfg_.policy_rate);
    }

  private:
    /**
     * Purpose:    Initializes cached periods, step limits and safe initial command telemetry from
     *             cfg_.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void init_runtime_limits() {
        const double max_step = cfg_.expert.max_policy_step;
        max_policy_step_rad_ = {max_step, max_step, max_step, max_step};
        max_policy_steps_ = cfg_.expert.max_policy_steps;
        policy_home_time_s_ = cfg_.expert.policy_home_time;
        policy_done_tol_rad_ = cfg_.expert.policy_done_tol;
        policy_requested_force_n_ = cfg_.open_force;

        const double bin_yaw_rad =
            std::atan2(std::abs(cfg_.expert.blue_bin_xy[1]), cfg_.expert.blue_bin_xy[0]);
        policy_route_yaw_rad_ = kPolicyRouteYawFraction * bin_yaw_rad;
        policy_center_yaw_rad_ = kPolicyCenterYawScale * cfg_.carry_yaw;
        policy_retreat_z_m_ = cfg_.expert.retreat_rise_z[kRetreatHighCheckIdx];

        control_period_s_ = 1.0 / cfg_.control_rate;
        policy_period_s_ = 1.0 / cfg_.policy_rate;
        q_ref_ = cfg_.pose_home;
        last_arm_cmd_.q_cmd_rad = cfg_.pose_home;
        last_arm_cmd_.tip_z_m = kin_->tip_z(cfg_.pose_home);
        last_arm_cmd_.pad_z_m = kin_->pad_center_pose(cfg_.pose_home).translation().z();
        last_force_cmd_.requested_force_n = cfg_.open_force;
        last_force_cmd_.safe_force_n = cfg_.open_force;
    }

    /**
     * Purpose:    Creates all ROS 2 subscriptions, publishers, start service and 50 Hz timer.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void wire_ros_interfaces() {
        const auto qos_depth = static_cast<std::size_t>(cfg_.perception.qos_depth);
        joint_sub_ = create_subscription<sensor_msgs::msg::JointState>(
            "/joint_states", rclcpp::QoS(qos_depth),
            [this](const sensor_msgs::msg::JointState::ConstSharedPtr& msg) {
                on_joint_state(*msg);
            });

        probe_sub_ = create_subscription<vh_interfaces::msg::ProbeObservation>(
            "/perception/probe_observation", rclcpp::QoS(qos_depth),
            [this](const vh_interfaces::msg::ProbeObservation::ConstSharedPtr& msg) {
                on_probe_observation(*msg);
            });

        action_sub_ = create_subscription<vh_interfaces::msg::DesiredAction>(
            "/policy/desired_action", rclcpp::QoS(qos_depth),
            [this](const vh_interfaces::msg::DesiredAction::ConstSharedPtr& msg) {
                on_desired_action(*msg);
            });

        traj_pub_ = create_publisher<trajectory_msgs::msg::JointTrajectory>(
            "/arm_controller/joint_trajectory", rclcpp::QoS(qos_depth));
        grip_pub_ =
            create_publisher<std_msgs::msg::Float64>("/gripper/force_cmd", rclcpp::QoS(qos_depth));
        status_pub_ = create_publisher<vh_interfaces::msg::ExecutorStatus>("/control/status",
                                                                           rclcpp::QoS(qos_depth));

        start_srv_ = create_service<vh_interfaces::srv::StartEpisode>(
            "/control/start_episode",
            [this](const std::shared_ptr<vh_interfaces::srv::StartEpisode::Request>& req,
                   const std::shared_ptr<vh_interfaces::srv::StartEpisode::Response>& resp) {
                on_start_episode(*req, *resp);
            });

        timer_ = rclcpp::create_timer(this, get_clock(),
                                      rclcpp::Duration::from_seconds(control_period_s_),
                                      [this]() { on_control_tick(); });
    }

    /**
     * Purpose:    Reports whether the executor is parked in kIdle, kDone or kFailed.
     * Input:      None.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool is_resting_phase() const noexcept {
        return phase_ == EpisodePhase::kIdle || phase_ == EpisodePhase::kDone ||
               phase_ == EpisodePhase::kFailed;
    }

    /**
     * Purpose:    Publishes a projected JointTrajectory message to the arm controller.
     * Input:      points vector of TrajectoryWaypoint.
     * Output:     None.
     * Complexity: O(P) over trajectory points P.
     * Hazards:    No-op when points is empty.
     */
    void publish_trajectory(const std::vector<TrajectoryWaypoint>& points) {
        if (points.empty()) {
            return;
        }
        trajectory_msgs::msg::JointTrajectory msg;
        msg.joint_names = {"joint1", "joint2", "joint3", "joint4"};
        msg.points.reserve(points.size());
        for (const TrajectoryWaypoint& wp : points) {
            trajectory_msgs::msg::JointTrajectoryPoint pt;
            pt.positions.assign(wp.positions.begin(), wp.positions.end());
            pt.velocities.assign(wp.velocities.begin(), wp.velocities.end());
            pt.time_from_start = to_ros_duration(wp.time_from_start_s);
            msg.points.push_back(std::move(pt));
        }
        traj_pub_->publish(msg);
    }

    /**
     * Purpose:    Publishes the safe gripper squeeze force command in N to /gripper/force_cmd.
     * Input:      force_n double squeeze force in N.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void publish_grip_force(double force_n) {
        std_msgs::msg::Float64 msg;
        msg.data = force_n;
        grip_pub_->publish(msg);
    }

    /**
     * Purpose:    Caches latest finite arm/finger joint states, the arm joint torques and the
     *             force measured on each finger (positive squeezes), then updates HapticTracker
     *             stillness.
     * Input:      msg JointState ROS message.
     * Output:     None.
     * Complexity: O(J) over reported joints J.
     * Hazards:    Ignores incomplete joint state frames until all 4 arm + 2 finger joints exist.
     */
    void on_joint_state(const sensor_msgs::msg::JointState& msg) {
        const std::size_t count = std::min(msg.name.size(), msg.position.size());
        for (std::size_t idx = 0; idx < count; ++idx) {
            if (std::isfinite(msg.position[idx])) {
                joint_map_[msg.name[idx]] = msg.position[idx];
            }
            if (idx < msg.effort.size() && std::isfinite(msg.effort[idx])) {
                effort_map_[msg.name[idx]] = msg.effort[idx];
            }
        }

        static constexpr std::array<const char*, kArmDof> kArmNames = {"joint1", "joint2", "joint3",
                                                                       "joint4"};
        JointAngles q{};
        for (std::size_t j = 0; j < kArmDof; ++j) {
            const auto it = joint_map_.find(kArmNames[j]);
            if (it == joint_map_.end()) {
                return;
            }
            q[j] = it->second;
            joint_torque_nm_[j] = effort_map_[kArmNames[j]];
        }
        const auto it_l = joint_map_.find("gripper_left_joint");
        const auto it_r = joint_map_.find("gripper_right_joint");
        if (it_l == joint_map_.end() || it_r == joint_map_.end()) {
            return;
        }

        q_measured_ = q;
        fingers_m_ = {it_l->second, it_r->second};
        finger_force_n_ = {-effort_map_["gripper_left_joint"], -effort_map_["gripper_right_joint"]};
        have_joints_ = true;

        double stamp_s = rclcpp::Time(msg.header.stamp).seconds();
        if (stamp_s <= 0.0) {
            stamp_s = now().seconds();
        }
        tracker_->update_kinematics(stamp_s, q_measured_, fingers_m_, shield_->applied_force_n());
    }

    /**
     * Purpose:    Validates an incoming ProbeObservation and forwards it into HapticTracker.
     * Input:      msg ProbeObservation ROS message.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Drops messages with invalid status codes or non-finite fields.
     */
    void on_probe_observation(const vh_interfaces::msg::ProbeObservation& msg) {
        ProbeStatus st = ProbeStatus::kNotFound;
        // NEGATIVE SPACE
        if (!decode_probe_status(msg.status, &st) || !probe_fields_finite(msg)) {
            return;
        }

        RawProbeSample sample;
        sample.stamp_s = rclcpp::Time(msg.header.stamp).seconds();
        if (sample.stamp_s <= 0.0) {
            sample.stamp_s = now().seconds();
        }
        sample.status = st;
        sample.d_px = msg.d_px;
        sample.fingers_cy_px = msg.fingers_cy_px;
        sample.block_cy_px = msg.block_cy_px;
        sample.left_marker_area_px = msg.left_marker_area_px;
        sample.right_marker_area_px = msg.right_marker_area_px;
        sample.block_area_px = msg.block_area_px;

        const bool allow_latch =
            (mode_ == ExecutionMode::kExpert)
                ? (phase_ == EpisodePhase::kPinchProbe || phase_ == EpisodePhase::kMicroLift)
                : (phase_ == EpisodePhase::kApproach);
        tracker_->update_observation(sample, allow_latch);
    }

    /**
     * Purpose:    Gates async 5 Hz policy actions by episode_id, projects them through
     *             SimplexShield and publishes the 2-point trajectory.
     * Input:      msg DesiredAction ROS message.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Drops out-of-episode, wrong-mode or NaN/Inf actions safely.
     */
    void on_desired_action(const vh_interfaces::msg::DesiredAction& msg) {
        // NEGATIVE SPACE
        if (!have_joints_ || mode_ == ExecutionMode::kExpert || phase_ != EpisodePhase::kApproach ||
            msg.episode_id != episode_id_) {
            return;
        }
        JointAngles dq{};
        for (std::size_t j = 0; j < kArmDof; ++j) {
            if (!std::isfinite(msg.delta_q_rad[j])) {
                return;
            }
            dq[j] = msg.delta_q_rad[j];
        }
        if (!std::isfinite(msg.grip_force_n)) {
            return;
        }

        const double now_s = now().seconds();
        q_policy_from_ = commanded_pose(now_s);
        last_arm_cmd_ =
            shield_->step_policy_arm(dq, max_policy_step_rad_, q_measured_, policy_period_s_);
        publish_trajectory(last_arm_cmd_.trajectory);
        policy_requested_force_n_ = msg.grip_force_n;
        ++policy_steps_;
        last_policy_action_s_ = now_s;

        if (policy_steps_ >= max_policy_steps_) {
            finish_policy_episode(EpisodePhase::kFailed, "POLICY_MAX_STEPS",
                                  cfg_.expert.fail_home_duration);
        }
    }

    /**
     * Purpose:    Handles /control/start_episode requests without accepting ground-truth physics.
     * Input:      req StartEpisode::Request and resp StartEpisode::Response.
     * Output:     Populates resp.accepted and resp.message.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Rejects requests when busy, before /joint_states arrives, on invalid IDs or
     *             when the expert cannot reach block_xy_m.
     */
    void on_start_episode(const vh_interfaces::srv::StartEpisode::Request& req,
                          vh_interfaces::srv::StartEpisode::Response& resp) {
        // NEGATIVE SPACE
        if (!is_resting_phase()) {
            resp.accepted = false;
            resp.message = "Executor is busy running an active episode";
            return;
        }
        if (!have_joints_) {
            resp.accepted = false;
            resp.message = "No /joint_states received yet";
            return;
        }
        if (req.mode > static_cast<std::uint8_t>(ExecutionMode::kDagger) ||
            req.prompt_id >= static_cast<std::uint8_t>(kPromptCount)) {
            resp.accepted = false;
            resp.message = "Invalid mode or prompt_id in StartEpisode request";
            return;
        }

        const double now_s = now().seconds();
        const auto prompt_id = static_cast<PromptId>(req.prompt_id);
        if (req.mode != static_cast<std::uint8_t>(ExecutionMode::kPolicy)) {
            try {
                expert_->start_episode(req.episode_id, prompt_id, q_measured_, now_s,
                                       req.block_xy_m, req.variation_seed);
            } catch (const ContractViolationError& err) {
                resp.accepted = false;
                resp.message = join_parts({"Expert cannot start: ", err.what()});
                return;
            }
        }
        episode_id_ = req.episode_id;
        mode_ = static_cast<ExecutionMode>(req.mode);
        prompt_id_ = prompt_id;
        shield_enabled_ = req.enable_shield;
        failure_code_.clear();
        step_label_ = "homing";
        decided_stiffness_ = StiffnessClass::kUnknown;
        decided_mass_ = MassClass::kUnknown;
        decided_bin_ = BinId::kUnknown;
        label_ = ExpertTickOutput{};
        label_.phase = EpisodePhase::kHoming;

        tracker_->reset();
        shield_->reset(q_measured_);

        if (mode_ == ExecutionMode::kExpert) {
            phase_ = expert_->phase();
        } else {
            phase_ = EpisodePhase::kHoming;
            phase_start_s_ = now_s;
            policy_requested_force_n_ = cfg_.open_force;
            policy_steps_ = 0;
            seen_grip_ = false;
            seen_route_ = false;
            seen_release_ = false;
            last_arm_cmd_ =
                shield_->command_arm_waypoint(cfg_.pose_home, q_measured_, policy_home_time_s_);
            publish_trajectory(last_arm_cmd_.trajectory);
        }

        resp.accepted = true;
        resp.message = join_parts({"Started episode ", std::to_string(episode_id_)});
    }

    /**
     * Purpose:    Transitions a policy episode into a terminal phase and parks the arm at home.
     * Input:      terminal EpisodePhase, failure code string and park_time_s duration in s.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void finish_policy_episode(EpisodePhase terminal, const std::string& code, double park_time_s) {
        phase_ = terminal;
        failure_code_ = code;
        label_ = ExpertTickOutput{};
        if (mode_ == ExecutionMode::kDagger) {
            label_.phase = terminal;
            expert_->stop();
        }
        step_label_ = code.empty() ? "done" : code;
        policy_requested_force_n_ = cfg_.open_force;
        last_arm_cmd_ = shield_->command_arm_waypoint(cfg_.pose_home, q_measured_, park_time_s);
        publish_trajectory(last_arm_cmd_.trajectory);
        publish_grip_force(cfg_.open_force);
    }

    /**
     * Purpose:    Detects when a closed-loop policy completes grasp -> route -> release -> retreat.
     * Input:      None.
     * Output:     None.
     * Complexity: O(kArmDof) time, O(1) memory.
     * Hazards:    None.
     */
    void update_policy_completion() {
        if (last_force_cmd_.safe_force_n >= cfg_.contact_force) {
            seen_grip_ = true;
        }
        if (seen_grip_ && std::abs(q_measured_[0]) > policy_route_yaw_rad_) {
            seen_route_ = true;
        }
        if (seen_route_ && last_force_cmd_.safe_force_n < 0.0 &&
            std::abs(q_measured_[0]) > policy_route_yaw_rad_) {
            seen_release_ = true;
        }
        if (!seen_release_ || last_force_cmd_.safe_force_n >= 0.0) {
            return;
        }

        double max_home_err = 0.0;
        for (std::size_t j = 0; j < kArmDof; ++j) {
            max_home_err = std::max(max_home_err, std::abs(q_measured_[j] - cfg_.pose_home[j]));
        }
        const bool at_home = (max_home_err < policy_done_tol_rad_);
        const bool high_retreated = (std::abs(q_measured_[0]) < policy_center_yaw_rad_) &&
                                    (kin_->tip_z(q_measured_) > policy_retreat_z_m_);
        if (at_home || high_retreated) {
            finish_policy_episode(EpisodePhase::kDone, "", cfg_.expert.home_duration);
        }
    }

    /**
     * Purpose:    Advances one 50 Hz tick in scripted expert demonstration mode.
     * Input:      now_s timestamp in s, haptic snapshot and in_carry zone flag.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void step_expert_tick(double now_s, const HapticSnapshot& haptic, bool in_carry) {
        const auto exp = expert_->tick(now_s, q_measured_, haptic);
        phase_ = exp.phase;
        step_label_ = exp.step_label;
        failure_code_ = exp.failure_code;
        decided_stiffness_ = exp.decided_stiffness;
        decided_mass_ = exp.decided_mass;
        decided_bin_ = exp.decided_bin;

        if (exp.clear_haptic_reference) {
            tracker_->clear_reference();
        }
        if (exp.emit_new_trajectory) {
            publish_trajectory(shield_->command_arm_path(exp.trajectory, q_measured_).trajectory);
        }
        q_ref_ = exp.q_ref_smooth;
        last_arm_cmd_ =
            exp.following_path
                ? shield_->track_arm_path(exp.path_elapsed_s, q_measured_, control_period_s_)
                : shield_->command_arm_waypoint(exp.q_ref_smooth, q_measured_, control_period_s_);
        last_force_cmd_ =
            shield_->step_force(exp.requested_force_n, haptic, in_carry, shield_enabled_, now_s);
        publish_grip_force(last_force_cmd_.safe_force_n);
    }

    /**
     * Purpose:    Advances one 50 Hz tick in closed-loop neural policy execution mode.
     * Input:      now_s timestamp in s, haptic snapshot and in_carry zone flag.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void step_policy_tick(double now_s, const HapticSnapshot& haptic, bool in_carry) {
        if (phase_ == EpisodePhase::kHoming) {
            publish_grip_force(cfg_.open_force);
            if ((now_s - phase_start_s_) >= (policy_home_time_s_ + cfg_.expert.settle_probe_wait)) {
                shield_->reset(q_measured_);
                last_arm_cmd_.q_cmd_rad = q_measured_;
                phase_ = EpisodePhase::kApproach;
                last_policy_action_s_ = now_s;
                q_policy_from_ = last_arm_cmd_.q_cmd_rad;
                step_label_ = "policy_closed_loop";
                if (mode_ == ExecutionMode::kDagger) {
                    expert_->begin_shadow(last_arm_cmd_.q_cmd_rad, now_s);
                }
            }
            return;
        }
        if (phase_ == EpisodePhase::kApproach) {
            // NEGATIVE SPACE
            if ((now_s - last_policy_action_s_) > cfg_.expert.policy_action_timeout) {
                finish_policy_episode(EpisodePhase::kFailed, "POLICY_ACTION_TIMEOUT",
                                      cfg_.expert.fail_home_duration);
                return;
            }
            last_force_cmd_ = shield_->step_force(policy_requested_force_n_, haptic, in_carry,
                                                  shield_enabled_, now_s);
            publish_grip_force(last_force_cmd_.safe_force_n);
            if (mode_ == ExecutionMode::kDagger) {
                step_shadow_expert(now_s, haptic);
            }
            if (phase_ == EpisodePhase::kApproach) {
                update_policy_completion();
            }
        }
    }

    /**
     * Purpose:    Returns the pose the policy trajectory asks for at this moment, on the way from
     *             the previous command to the last one.
     * Input:      now_s timestamp in s.
     * Output:     (4,) double rad.
     * Complexity: O(kArmDof) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] JointAngles commanded_pose(double now_s) const {
        const double part =
            std::clamp((now_s - last_policy_action_s_) / policy_period_s_, 0.0, 1.0);
        JointAngles out{};
        for (std::size_t j = 0; j < kArmDof; ++j) {
            const double span = last_arm_cmd_.q_cmd_rad[j] - q_policy_from_[j];
            out[j] = q_policy_from_[j] + (part * span);
        }
        return out;
    }

    /**
     * Purpose:    Lets the expert label the current policy state, and ends the episode once the
     *             block is lost because no useful label can follow.
     * Input:      now_s timestamp in s and haptic snapshot.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Never moves the arm. Clears the touch reference when a re-grasp opens.
     */
    void step_shadow_expert(double now_s, const HapticSnapshot& haptic) {
        ShadowInput input;
        input.q_cmd = commanded_pose(now_s);
        input.q_measured = q_measured_;
        input.haptic = haptic;
        input.requested_force_n = last_force_cmd_.requested_force_n;
        input.applied_force_n = last_force_cmd_.safe_force_n;
        label_ = expert_->tick_shadow(now_s, input);
        decided_stiffness_ = label_.decided_stiffness;
        decided_mass_ = label_.decided_mass;
        decided_bin_ = label_.decided_bin;
        if (label_.clear_haptic_reference) {
            tracker_->clear_reference();
        }
        if (label_.phase == EpisodePhase::kFailed) {
            const std::string loss_code = label_.failure_code;
            finish_policy_episode(EpisodePhase::kFailed, loss_code, cfg_.expert.fail_home_duration);
        } else if (label_.phase == EpisodePhase::kDone) {
            finish_policy_episode(EpisodePhase::kDone, "", cfg_.expert.home_duration);
        }
    }

    /**
     * Purpose:    Executes the 50 Hz control heartbeat, shielding commands and emitting telemetry.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Publishes cfg_.open_force whenever idle or waiting for initial /joint_states.
     */
    void on_control_tick() {
        const rclcpp::Time tick_time = now();
        const double now_s = tick_time.seconds();
        const auto haptic = tracker_->evaluate(now_s);

        if (!have_joints_ || is_resting_phase()) {
            publish_grip_force(cfg_.open_force);
            publish_status(tick_time, haptic);
            return;
        }

        const bool in_carry = kin_->is_in_carry_zone(q_measured_, cfg_.carry_z, cfg_.carry_yaw);
        if (mode_ == ExecutionMode::kExpert) {
            step_expert_tick(now_s, haptic, in_carry);
        } else {
            step_policy_tick(now_s, haptic, in_carry);
        }
        publish_status(tick_time, haptic);
    }

    /**
     * Purpose:    Publishes full 50 Hz ExecutorStatus telemetry on /control/status.
     * Input:      stamp ROS clock timestamp and haptic HapticSnapshot.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void publish_status(const rclcpp::Time& stamp, const HapticSnapshot& haptic) {
        vh_interfaces::msg::ExecutorStatus st;
        st.header.stamp = stamp;
        st.header.frame_id = kin_->root_link_name();
        st.episode_id = episode_id_;
        st.mode = static_cast<std::uint8_t>(mode_);
        st.prompt_id = static_cast<std::uint8_t>(prompt_id_);
        st.phase = static_cast<std::uint8_t>(phase_);
        st.shield_enabled = shield_enabled_;
        st.step_label = step_label_;
        st.failure_code = failure_code_;

        const bool labelling = mode_ == ExecutionMode::kDagger && phase_ == EpisodePhase::kApproach;
        st.q_cmd_rad = labelling ? commanded_pose(stamp.seconds()) : last_arm_cmd_.q_cmd_rad;
        st.q_ref_rad = st.q_cmd_rad;
        if (mode_ == ExecutionMode::kExpert) {
            st.q_ref_rad = q_ref_;
        } else if (labelling) {
            st.q_ref_rad = label_.q_ref_smooth;
        }
        st.q_measured_rad = q_measured_;
        st.joint_torque_nm = joint_torque_nm_;
        const Eigen::Vector3d pad = kin_->pad_center_pose(q_measured_).translation();
        st.pad_xyz_m = {pad.x(), pad.y(), pad.z()};
        st.finger_pos_m = fingers_m_;
        st.finger_force_n = finger_force_n_;
        st.tip_z_m = last_arm_cmd_.tip_z_m;
        st.pad_z_m = last_arm_cmd_.pad_z_m;
        st.floor_clamped = last_arm_cmd_.floor_clamped;
        st.joint_limit_clamped = last_arm_cmd_.joint_limit_clamped;
        st.windup_clamped = last_arm_cmd_.windup_clamped;
        st.grip_lost =
            have_joints_ && tracker_->is_grip_lost(fingers_m_, last_force_cmd_.safe_force_n);

        st.requested_force_n = last_force_cmd_.requested_force_n;
        st.safe_force_n = last_force_cmd_.safe_force_n;
        st.shield_rule = static_cast<std::uint8_t>(last_force_cmd_.rule);

        st.label_valid = labelling && label_.label_valid;
        st.shadow_phase =
            static_cast<std::uint8_t>(mode_ == ExecutionMode::kDagger ? label_.phase : phase_);
        st.q_label_rad = labelling ? label_.q_label : st.q_cmd_rad;
        st.force_label_n = labelling ? label_.requested_force_n : last_force_cmd_.safe_force_n;

        st.probe_status = static_cast<std::uint8_t>(haptic.effective_status);
        st.reference_latched = haptic.reference_latched;
        st.d_px = haptic.d_px;
        st.w0_px = haptic.w0_px;
        st.eps_vis = haptic.eps_vis;
        st.dy_rel_px = haptic.dy_rel_px;
        st.soft_seen = last_force_cmd_.soft_seen;
        st.slip_seen = last_force_cmd_.slip_seen;
        st.regrasp_count =
            (mode_ == ExecutionMode::kExpert)
                ? std::max(last_force_cmd_.regrasp_count,
                           static_cast<std::uint8_t>(decided_mass_ == MassClass::kHeavy ? 1U : 0U))
                : last_force_cmd_.regrasp_count;
        st.decided_stiffness = static_cast<std::uint8_t>(decided_stiffness_);
        st.decided_mass = static_cast<std::uint8_t>(decided_mass_);
        st.decided_bin = static_cast<std::uint8_t>(decided_bin_);
        status_pub_->publish(st);
    }

    SystemConfig cfg_{};
    std::unique_ptr<UrdfKinematics> kin_;
    std::unique_ptr<HapticTracker> tracker_;
    std::unique_ptr<SimplexShield> shield_;
    std::unique_ptr<ExpertFsm> expert_;

    JointAngles max_policy_step_rad_{0.0, 0.0, 0.0, 0.0};
    double control_period_s_{0.0};
    double policy_period_s_{0.0};
    int max_policy_steps_{0};
    double policy_home_time_s_{0.0};
    double policy_done_tol_rad_{0.0};
    double policy_route_yaw_rad_{0.0};
    double policy_center_yaw_rad_{0.0};
    double policy_retreat_z_m_{0.0};

    std::unordered_map<std::string, double> joint_map_;
    std::unordered_map<std::string, double> effort_map_;
    bool have_joints_{false};
    JointAngles q_measured_{0.0, 0.0, 0.0, 0.0};
    JointAngles joint_torque_nm_{0.0, 0.0, 0.0, 0.0};
    FingerPair fingers_m_{0.0, 0.0};
    FingerPair finger_force_n_{0.0, 0.0};

    std::uint32_t episode_id_{0};
    ExecutionMode mode_{ExecutionMode::kExpert};
    PromptId prompt_id_{PromptId::kStiff0};
    EpisodePhase phase_{EpisodePhase::kIdle};
    bool shield_enabled_{true};
    double phase_start_s_{0.0};
    std::string step_label_;
    std::string failure_code_;

    double policy_requested_force_n_{0.0};
    int policy_steps_{0};
    double last_policy_action_s_{0.0};
    JointAngles q_policy_from_{0.0, 0.0, 0.0, 0.0};
    ExpertTickOutput label_{};
    bool seen_grip_{false};
    bool seen_route_{false};
    bool seen_release_{false};

    StiffnessClass decided_stiffness_{StiffnessClass::kUnknown};
    MassClass decided_mass_{MassClass::kUnknown};
    BinId decided_bin_{BinId::kUnknown};

    JointAngles q_ref_{0.0, 0.0, 0.0, 0.0};
    SafeArmCommand last_arm_cmd_{};
    SafeForceCommand last_force_cmd_{};

    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_sub_;
    rclcpp::Subscription<vh_interfaces::msg::ProbeObservation>::SharedPtr probe_sub_;
    rclcpp::Subscription<vh_interfaces::msg::DesiredAction>::SharedPtr action_sub_;
    rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr traj_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr grip_pub_;
    rclcpp::Publisher<vh_interfaces::msg::ExecutorStatus>::SharedPtr status_pub_;
    rclcpp::Service<vh_interfaces::srv::StartEpisode>::SharedPtr start_srv_;
    rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace vh_control::nodes

/**
 * Purpose:    Entry point spinning SimplexExecutorNode until ROS 2 shutdown.
 * Input:      argc and argv CLI arguments forwarded to rclcpp::init.
 * Output:     int process exit code 0.
 * Complexity: O(1) startup plus ROS 2 executor loop.
 * Hazards:    None.
 */
int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<vh_control::nodes::SimplexExecutorNode>());
    rclcpp::shutdown();
    return 0;
}
