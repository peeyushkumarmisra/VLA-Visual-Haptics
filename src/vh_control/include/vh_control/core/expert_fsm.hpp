/**
 * expert_fsm.hpp
 * What:  Pure C++17 task-space expert demonstrator FSM with URDF IK waypoints, smooth cubic
 *        reference interpolation, causal W0 contact latching and single-retry slip re-grasp.
 *        In shadow mode the same steps only label a policy that drives the arm (DAgger).
 * Core:  ExpertFsm
 * Shell: None (pure logic; SimplexExecutorNode drives ticks and publishes ROS trajectories).
 */

#pragma once

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/simplex_shield.hpp"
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
    std::vector<TrajectoryWaypoint> trajectory;
    bool following_path{false};
    double path_elapsed_s{0.0};
    double requested_force_n{0.0};
    bool clear_haptic_reference{false};
    StiffnessClass decided_stiffness{StiffnessClass::kUnknown};
    MassClass decided_mass{MassClass::kUnknown};
    BinId decided_bin{BinId::kUnknown};
    double eps_at_decision{0.0};
    std::uint8_t regrasp_count{0};
    JointAngles q_label{0.0, 0.0, 0.0, 0.0};
    bool label_valid{false};
};

/** What the shadow expert sees while a policy drives the arm. */
// TYPED
struct ShadowInput {
    JointAngles q_cmd{0.0, 0.0, 0.0, 0.0};
    JointAngles q_measured{0.0, 0.0, 0.0, 0.0};
    HapticSnapshot haptic{};
    double requested_force_n{0.0};
    double applied_force_n{0.0};
};

/**
 * One arm move: a clean cubic path plus a disturbance that fades in during the move and is steered
 * back to zero in settle_s after the clean path has ended.
 */
// TYPED
struct ArmMove {
    JointAngles start{0.0, 0.0, 0.0, 0.0};
    JointAngles goal{0.0, 0.0, 0.0, 0.0};
    JointAngles disturbance{0.0, 0.0, 0.0, 0.0};
    double duration_s{0.0};
    double settle_s{0.0};

    /**
     * Purpose:    Returns the clean pose the expert wants at one moment.
     * Input:      elapsed_s double s since the move started.
     * Output:     (4,) double rad.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] JointAngles clean_pose(double elapsed_s) const;

    /**
     * Purpose:    Finds how far along the clean path a pose is, as the time of the closest point.
     * Input:      q (4,) double rad.
     * Output:     double s in [0, duration_s].
     * Complexity: O(1) time, O(1) memory. The path is a straight line in joint space.
     * Hazards:    Returns duration_s when start and goal are the same pose.
     */
    [[nodiscard]] double closest_time(const JointAngles& q) const;

    /**
     * Purpose:    Returns the executed state, clean path plus weighted disturbance.
     * Input:      elapsed_s double s since the move started.
     * Output:     TrajectoryWaypoint with position, velocity and elapsed_s.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] TrajectoryWaypoint executed_state(double elapsed_s) const;

    /**
     * Purpose:    Samples the executed path as controller waypoints, start and end included.
     * Input:      None.
     * Output:     vector of TrajectoryWaypoint from 0 s to duration_s + settle_s.
     * Complexity: O(P) time and memory, P = waypoints.
     * Hazards:    None.
     */
    [[nodiscard]] std::vector<TrajectoryWaypoint> sample_path() const;
};

/**
 * Visual-haptic probing and sorting demonstrator driven by observable HapticSnapshot evidence and
 * params.yaml timings/geometry. The same variation_seed always gives the same disturbances.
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
     *             block_xy_m PlanarXY, where the block stands in m.
     *             variation_seed uint32, 0 = nominal home pose and no disturbance.
     * Output:     None.
     * Complexity: O(I) IK iterations over the four waypoints above the block.
     * Hazards:    ContractViolationError when already active, prompt is invalid, inputs are NaN or
     *             the block is out of reach. The FSM keeps its old state in that case.
     */
    void start_episode(std::uint32_t episode_id, PromptId prompt_id, const JointAngles& q_measured,
                       double now_s, const PlanarXY& block_xy_m, std::uint32_t variation_seed);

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
     * Purpose:    Turns a just started episode into a shadow: the arm is home, a policy drives it
     *             and the expert only labels. Steps then advance by arm pose, force and touch.
     * Input:      q_start (4,) double rad, pose where the policy takes over.
     *             now_s double, current time in s.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError unless start_episode was called just before.
     */
    void begin_shadow(const JointAngles& q_start, double now_s);

    /**
     * Purpose:    Advances the shadow by one 50 Hz tick and labels the current state.
     * Input:      now_s double in s, input ShadowInput with commanded pose, touch and forces.
     * Output:     ExpertTickOutput. q_label is the pose wanted one policy period ahead,
     *             requested_force_n the wanted force, q_ref_smooth the closest clean pose.
     * Complexity: O(1) time (bounded by max_fsm_transitions_per_tick), O(1) amortized memory.
     * Hazards:    ContractViolationError on NaN/Inf or without begin_shadow. label_valid stays
     *             false once the block is lost, and while opening for a re-grasp would drop it.
     */
    [[nodiscard]] ExpertTickOutput tick_shadow(double now_s, const ShadowInput& input);

    /**
     * Purpose:    Ends the active episode, so that the next one can start.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void stop() noexcept;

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
     * Purpose:    Returns the arena joint waypoints of the current episode.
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
    static void solve_block_waypoints(const SystemConfig& cfg, const UrdfKinematics& kin,
                                      const PlanarXY& block_xy_m, ExpertWaypoints* wp);
    [[nodiscard]] JointAngles draw_offsets(double max_rad);
    void begin_move(const JointAngles& start, const JointAngles& goal, double duration_s,
                    double disturb_max_rad, double now_s);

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
    [[nodiscard]] double move_time_s(double now_s) const;
    [[nodiscard]] bool shadow_move_done(double relax_s, bool must_reach);
    [[nodiscard]] bool shadow_force_met() const;
    [[nodiscard]] std::string shadow_loss_code() const;
    [[nodiscard]] bool opening_would_drop_block() const;
    [[nodiscard]] static double max_joint_error(const JointAngles& a, const JointAngles& b);

    [[nodiscard]] StepAction make_arm_step(const std::string& label, const JointAngles& goal,
                                           double base_duration_s, double disturb_max_rad = 0.0,
                                           bool abort_on_slip = false, bool must_reach = true);
    [[nodiscard]] StepAction make_grip_step(const std::string& label, double force_n);
    [[nodiscard]] StepAction make_wait_step(const std::string& label, double duration_s,
                                            bool abort_on_slip = false);
    [[nodiscard]] StepAction make_wait_latch_step();
    [[nodiscard]] StepAction make_measure_stiffness_step();

    SystemConfig cfg_;
    const UrdfKinematics* kin_{nullptr};
    ExpertWaypoints wp_nominal_{};
    ExpertWaypoints wp_{};
    std::uint32_t variation_seed_{0};
    std::mt19937 variation_rng_;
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
    double latest_now_s_{0.0};
    ArmMove move_{};
    double move_start_s_{0.0};
    bool move_interpolating_{false};

    bool shadow_{false};
    ShadowInput shadow_input_{};
    double progress_s_{0.0};
    std::optional<double> path_end_since_s_;

    bool tick_emit_traj_{false};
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
