/**
 * expert_fsm.hpp
 * What:  Pure C++17 task-space expert demonstrator FSM with URDF IK waypoints, smooth cubic
 *        reference interpolation, causal W0 contact latching and single-retry slip re-grasp.
 * Core:  ExpertFsm
 * Shell: None (pure logic; SimplexExecutorNode drives ticks and publishes ROS trajectories).
 */

#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace vh_control::core {

/** Pre-solved joint-space arena waypoints verified against the URDF and workspace floor. */
// TYPED
struct ExpertWaypoints {
    JointAngles home{0.0, 0.0, 0.0, 0.0};
    JointAngles pregrasp{0.0, 0.0, 0.0, 0.0};
    JointAngles grasp{0.0, 0.0, 0.0, 0.0};
    JointAngles lift{0.0, 0.0, 0.0, 0.0};
    JointAngles carry{0.0, 0.0, 0.0, 0.0};
    JointAngles retreat_high{0.0, 0.0, 0.0, 0.0};
    JointAngles place_high_blue{0.0, 0.0, 0.0, 0.0};
    JointAngles place_low_blue{0.0, 0.0, 0.0, 0.0};
    JointAngles place_high_red{0.0, 0.0, 0.0, 0.0};
    JointAngles place_low_red{0.0, 0.0, 0.0, 0.0};
    std::array<JointAngles, kRetreatRiseSteps> rise_blue{};
    std::array<JointAngles, kRetreatRiseSteps> rise_red{};
};

/** Output emitted by ExpertFsm on every 50 Hz control tick. */
// TYPED
struct ExpertTickOutput {
    EpisodePhase phase{EpisodePhase::kIdle};
    std::string step_label;
    std::string failure_code;
    JointAngles q_ref_smooth{0.0, 0.0, 0.0, 0.0};
    bool emit_new_trajectory{false};
    JointAngles trajectory_goal{0.0, 0.0, 0.0, 0.0};
    double trajectory_duration_s{0.0};
    double requested_force_n{0.0};
    bool clear_haptic_reference{false};
    StiffnessClass decided_stiffness{StiffnessClass::kUnknown};
    MassClass decided_mass{MassClass::kUnknown};
    BinId decided_bin{BinId::kUnknown};
    double eps_at_decision{0.0};
    std::uint8_t regrasp_count{0};
};

/**
 * Deterministic visual-haptic probing and sorting demonstrator driven purely by observable
 * HapticSnapshot evidence and params.yaml timings/geometry.
 */
class ExpertFsm {
  public:
    /**
     * Purpose:    Validates config and kinematics, then solves every arena waypoint via URDF IK.
     * Input:      config SystemConfig owning expert timings, arena coordinates and IK settings.
     *             kinematics UrdfKinematics reference outliving this FSM instance.
     * Output:     Initialized idle ExpertFsm with pre-solved waypoints.
     * Complexity: O(I * W) startup IK time over arena waypoints W and IK iterations I.
     * Hazards:    ContractViolationError if any waypoint fails IK convergence or violates floor Z.
     */
    ExpertFsm(SystemConfig config, const UrdfKinematics& kinematics);

    /**
     * Purpose:    Reports whether the FSM is parked (kIdle, kDone or kFailed) and ready to start.
     * Input:      None.
     * Output:     bool, true when no episode is currently active.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool is_resting() const noexcept;

    /**
     * Purpose:    Begins a new scripted expert episode without accepting any ground-truth physics.
     * Input:      episode_id uint32, monotonic episode tag.
     *             prompt_id PromptId, sorting instruction for this episode.
     *             q_measured JointAngles, current measured 4-DOF arm pose in rad.
     *             now_s double, current monotonic time in s.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError when already active, prompt is invalid or inputs are NaN.
     */
    void start_episode(std::uint32_t episode_id, PromptId prompt_id, const JointAngles& q_measured,
                       double now_s);

    /**
     * Purpose:    Advances the expert state machine by one 50 Hz tick and evaluates the smooth
     *             cubic arm reference and requested gripper force.
     * Input:      now_s double, monotonic simulation or clock time in s.
     *             q_measured JointAngles, measured 4-DOF arm pose in rad.
     *             haptic HapticSnapshot, observable visual-haptic state from HapticTracker.
     * Output:     ExpertTickOutput containing trajectories, forces and classified haptic beliefs.
     * Complexity: O(1) time (bounded by max_fsm_transitions_per_tick), O(1) amortized memory.
     * Hazards:    ContractViolationError when now_s or q_measured contains NaN/Inf.
     */
    [[nodiscard]] ExpertTickOutput tick(double now_s, const JointAngles& q_measured,
                                        const HapticSnapshot& haptic);

    /**
     * Purpose:    Returns the current episode phase.
     * Input:      None.
     * Output:     EpisodePhase.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] EpisodePhase phase() const noexcept { return phase_; }

    /**
     * Purpose:    Returns the active or most recent episode identifier.
     * Input:      None.
     * Output:     uint32 episode id.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] std::uint32_t episode_id() const noexcept { return episode_id_; }

    /**
     * Purpose:    Returns the active or most recent sorting prompt identifier.
     * Input:      None.
     * Output:     PromptId.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] PromptId prompt_id() const noexcept { return prompt_id_; }

    /**
     * Purpose:    Returns the pre-solved arena joint waypoints.
     * Input:      None.
     * Output:     const ExpertWaypoints&.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] const ExpertWaypoints& waypoints() const noexcept { return wp_; }

    /**
     * Purpose:    Returns the classified stiffness class for the current episode.
     * Input:      None.
     * Output:     StiffnessClass.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] StiffnessClass decided_stiffness() const noexcept { return decided_stiffness_; }

    /**
     * Purpose:    Returns the classified mass class for the current episode.
     * Input:      None.
     * Output:     MassClass.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] MassClass decided_mass() const noexcept { return decided_mass_; }

    /**
     * Purpose:    Returns the target bin decided from prompt_id and haptic beliefs.
     * Input:      None.
     * Output:     BinId.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] BinId decided_bin() const noexcept { return decided_bin_; }

  private:
    struct StepAction {
        std::string label;
        std::function<void(double)> on_start;
        std::function<bool(double)> on_tick;
        double timeout_s{0.0};
    };

    [[nodiscard]] static ExpertWaypoints solve_arena_waypoints(const SystemConfig& cfg,
                                                               const UrdfKinematics& kin);

    void enter_phase(EpisodePhase next_phase);
    void queue_homing_steps();
    void queue_approach_steps();
    void queue_pinch_probe_steps();
    void queue_micro_lift_steps();
    void queue_carry_steps();
    void queue_release_steps();
    void queue_retreat_steps();
    void on_phase_complete();
    [[nodiscard]] bool run_single_fsm_step(double now_s, const JointAngles& q_measured);
    void advance_fsm_queue(double now_s, const JointAngles& q_measured);
    void fail_episode(const std::string& code, const JointAngles& q_measured, double now_s);
    [[nodiscard]] static double max_joint_error(const JointAngles& a, const JointAngles& b);

    [[nodiscard]] StepAction make_arm_step(const std::string& label, const JointAngles& goal,
                                           double base_duration_s, bool abort_on_slip = false,
                                           bool must_reach = true);
    [[nodiscard]] StepAction make_grip_step(const std::string& label, double force_n);
    [[nodiscard]] StepAction make_wait_step(const std::string& label, double duration_s,
                                            bool abort_on_slip = false);
    [[nodiscard]] StepAction make_wait_latch_step();
    [[nodiscard]] StepAction make_measure_stiffness_step();

    SystemConfig cfg_;
    const UrdfKinematics* kin_{nullptr};
    ExpertWaypoints wp_{};
    double motion_time_scale_{0.0};
    double joint_tolerance_rad_{0.0};

    std::uint32_t episode_id_{0};
    PromptId prompt_id_{PromptId::kStiff0};
    EpisodePhase phase_{EpisodePhase::kIdle};
    std::deque<StepAction> steps_;
    bool step_active_{false};
    double step_start_s_{0.0};
    std::string current_label_;
    std::string failure_code_;

    JointAngles latest_q_measured_{0.0, 0.0, 0.0, 0.0};
    HapticSnapshot latest_haptic_{};
    JointAngles move_start_q_{0.0, 0.0, 0.0, 0.0};
    JointAngles move_goal_q_{0.0, 0.0, 0.0, 0.0};
    double move_start_s_{0.0};
    double move_duration_s_{0.0};
    bool move_interpolating_{false};

    bool tick_emit_traj_{false};
    JointAngles tick_traj_goal_{0.0, 0.0, 0.0, 0.0};
    double tick_traj_duration_s_{0.0};
    bool tick_clear_ref_{false};
    double requested_force_n_{0.0};

    std::vector<double> eps_samples_;
    double eps_at_decision_{0.0};
    bool monitoring_slip_{false};
    bool slip_detected_in_lift_{false};
    std::uint8_t regrasp_count_{0};
    StiffnessClass decided_stiffness_{StiffnessClass::kUnknown};
    MassClass decided_mass_{MassClass::kUnknown};
    BinId decided_bin_{BinId::kUnknown};
};

}  // namespace vh_control::core
