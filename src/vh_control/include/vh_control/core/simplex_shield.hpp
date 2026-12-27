/**
 * simplex_shield.hpp
 * What:  Unified 50 Hz C++17 Simplex safety shield gating both the scripted expert and the
 *        untrusted 5 Hz ONNX policy with Rule-A force guardrails and URDF SE(3) floor barriers.
 * Core:  every function and method
 * Shell: none
 */

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace vh_control::core {

/** Sans-I/O mirror of trajectory_msgs/msg/JointTrajectoryPoint. */
// TYPED
struct TrajectoryWaypoint {
    JointAngles positions{0.0, 0.0, 0.0, 0.0};
    JointAngles velocities{0.0, 0.0, 0.0, 0.0};
    double time_from_start_s{0.0};
};

/**
 * Purpose:    Reads the pose of a trajectory at one moment, cubic between waypoints like the arm
 *             controller does.
 * Input:      path vector of TrajectoryWaypoint with increasing times, elapsed_s double s.
 * Output:     (4,) double rad, held at the first and last waypoint outside the time range.
 * Complexity: O(log P) time, O(1) memory, P = waypoints.
 * Hazards:    ContractViolationError on an empty path or non-finite elapsed_s.
 */
[[nodiscard]] JointAngles sample_trajectory(const std::vector<TrajectoryWaypoint>& path,
                                            double elapsed_s);

/** Result of one 50 Hz haptic force guardrail tick. */
// TYPED
struct SafeForceCommand {
    double requested_force_n{0.0};
    double safe_force_n{0.0};
    ShieldRule rule{ShieldRule::kNone};
    bool soft_seen{false};
    bool slip_seen{false};
    bool slip_latched{false};
    std::uint8_t regrasp_count{0};
};

/** Result of one shielded arm command, including trajectory points and clamp telemetry. */
// TYPED
struct SafeArmCommand {
    JointAngles q_cmd_rad{0.0, 0.0, 0.0, 0.0};
    double tip_z_m{0.0};
    double pad_z_m{0.0};
    bool floor_clamped{false};
    bool joint_limit_clamped{false};
    std::array<bool, kArmDof> windup_clamped{false, false, false, false};
    std::vector<TrajectoryWaypoint> trajectory;
};

/** Pure Sans-I/O 50 Hz safety supervisor for gripper force and arm trajectories. */
class SimplexShield {
  public:
    /**
     * Purpose:    Binds validated params.yaml thresholds and compiled URDF kinematics into the
     *             50 Hz safety shield.
     * Input:      config SystemConfig, loaded from params.yaml.
     *             kinematics UrdfKinematics, 4-DOF arm model (must outlive SimplexShield).
     * Output:     SimplexShield reset to config.pose_home and config.open_force.
     * Complexity: O(n) time, O(n) memory, n = config interval count.
     * Hazards:    ContractViolationError if config is invalid or kinematics is not 4-DOF.
     */
    SimplexShield(SystemConfig config, const UrdfKinematics& kinematics);

    /**
     * Purpose:    Clears episode haptic belief and synchronizes initial q_cmd and open force.
     * Input:      q_initial (4,) double rad, initial arm joint positions.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on non-finite q_initial.
     */
    void reset(const JointAngles& q_initial);

    /**
     * Purpose:    Updates episode haptic belief (soft, slip, regrasp) on every 50 Hz tick and
     *             enforces the 5-rule force guardrail when enable_haptic_shield is true.
     * Input:      requested_force_n double N, untrusted force command.
     *             haptic HapticSnapshot, evaluated at now_s.
     *             in_carry_zone bool, true when lifted or rotated toward a bin.
     *             enable_haptic_shield bool, false only for unshielded ablation experiments.
     *             now_s double s, current monotonic control time.
     * Output:     SafeForceCommand, safe force and rule telemetry.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on non-finite requested_force_n or now_s.
     */
    [[nodiscard]] SafeForceCommand step_force(double requested_force_n,
                                              const HapticSnapshot& haptic, bool in_carry_zone,
                                              bool enable_haptic_shield, double now_s);

    /**
     * Purpose:    Integrates a 5 Hz policy delta-q onto q_cmd, projects onto wind-up, URDF limits
     *             and workspace_floor_z, and builds a 2-point (T, 2T) continuous-velocity spline.
     * Input:      delta_q_rad (4,) double rad, policy increment.
     *             max_step_rad (4,) double rad, per-joint positive step limit.
     *             q_measured (4,) double rad, current arm joints.
     *             period_s double s, policy period (1 / policy_rate).
     * Output:     SafeArmCommand, 2-point trajectory with both points floor-projected.
     * Complexity: O(d) time, O(1) memory, d = URDF chain depth.
     * Hazards:    ContractViolationError on non-finite inputs or non-positive step/period.
     */
    [[nodiscard]] SafeArmCommand step_policy_arm(const JointAngles& delta_q_rad,
                                                 const JointAngles& max_step_rad,
                                                 const JointAngles& q_measured, double period_s);

    /**
     * Purpose:    Shields a multi-second homing or expert waypoint against URDF joint limits and
     *             workspace_floor_z and emits a single rest waypoint over duration_s.
     * Input:      q_target (4,) double rad, desired waypoint.
     *             q_measured (4,) double rad, current arm joints.
     *             duration_s double s, move duration (> 0).
     * Output:     SafeArmCommand, 1-point trajectory ending at zero velocity.
     * Complexity: O(d) time, O(1) memory, d = URDF chain depth.
     * Hazards:    ContractViolationError on non-finite inputs or duration_s <= 0.
     */
    [[nodiscard]] SafeArmCommand command_arm_waypoint(const JointAngles& q_target,
                                                      const JointAngles& q_measured,
                                                      double duration_s);

    /**
     * Purpose:    Shields every waypoint of a planned expert move against joint limits and floor,
     *             and keeps the safe path so track_arm_path follows exactly what was published.
     * Input:      path vector of TrajectoryWaypoint, first one at 0 s, times increasing.
     *             q_measured (4,) double rad, current arm joints.
     * Output:     SafeArmCommand, trajectory without the start waypoint, q_cmd at the start.
     * Complexity: O(P * d) time, O(P) memory, P = waypoints, d = URDF chain depth.
     * Hazards:    ContractViolationError on fewer than 2 waypoints, bad times or non-finite input.
     */
    [[nodiscard]] SafeArmCommand command_arm_path(const std::vector<TrajectoryWaypoint>& path,
                                                  const JointAngles& q_measured);

    /**
     * Purpose:    Moves q_cmd to the pose the last commanded path has reached.
     * Input:      elapsed_s double s, time since command_arm_path.
     *             q_measured (4,) double rad, current arm joints.
     *             period_s double s, control period (> 0).
     * Output:     SafeArmCommand, 1-point trajectory at that pose.
     * Complexity: O(d + log P) time, O(1) memory, P = waypoints, d = URDF chain depth.
     * Hazards:    ContractViolationError before the first command_arm_path or on bad input.
     */
    [[nodiscard]] SafeArmCommand track_arm_path(double elapsed_s, const JointAngles& q_measured,
                                                double period_s);

    /**
     * Purpose:    Returns the current integrated safe arm setpoint q_cmd.
     * Input:      None.
     * Output:     const JointAngles& rad.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] const JointAngles& q_cmd() const noexcept { return q_cmd_; }

    /**
     * Purpose:    Returns the most recent safe gripper force applied by step_force.
     * Input:      None.
     * Output:     double N.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] double applied_force_n() const noexcept { return applied_force_n_; }

    /**
     * Purpose:    Reports whether soft-block strain was observed at <= soft_probe_max_force.
     * Input:      None.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool soft_seen() const noexcept { return soft_seen_; }

    /**
     * Purpose:    Reports whether Coulomb gravitational slip was observed in this episode.
     * Input:      None.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool slip_seen() const noexcept { return slip_seen_; }

    /**
     * Purpose:    Reports whether the regrasp force floor is currently latched.
     * Input:      None.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool slip_latched() const noexcept { return slip_latched_; }

    /**
     * Purpose:    Returns the count of distinct slip-triggered regrasp latch events.
     * Input:      None.
     * Output:     uint8_t.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] std::uint8_t regrasp_count() const noexcept { return regrasp_count_; }

  private:
    /**
     * Purpose:    Updates soft_seen_, slip_seen_, slip_latched_, cooldown and pre-latch dwell.
     * Input:      requested_force_n double N, haptic HapticSnapshot, now_s double s.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void update_haptic_belief(double requested_force_n, const HapticSnapshot& haptic, double now_s);

    /**
     * Purpose:    Applies the 5 prioritized force-shield rules to requested_force_n.
     * Input:      requested_force_n double N, haptic HapticSnapshot, in_carry_zone bool,
     *             now_s double s.
     * Output:     pair of (safe_force_n, ShieldRule).
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] std::pair<double, ShieldRule> apply_force_rules(double requested_force_n,
                                                                  const HapticSnapshot& haptic,
                                                                  bool in_carry_zone,
                                                                  double now_s) const;

    SystemConfig cfg_;
    const UrdfKinematics* kin_{nullptr};

    JointAngles q_cmd_{0.0, 0.0, 0.0, 0.0};
    std::vector<TrajectoryWaypoint> path_;
    double applied_force_n_{0.0};

    bool soft_seen_{false};
    bool slip_seen_{false};
    bool slip_latched_{false};
    int soft_cooldown_remaining_{0};
    std::uint8_t regrasp_count_{0};
    std::optional<double> pre_latch_waiting_since_s_;
};

}  // namespace vh_control::core
