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
};

/**
 * One arm move: a clean cubic path plus a disturbance that fades in within rise_s and is steered
 * back to zero in settle_s after the clean path has ended.
 */
// TYPED
struct ArmMove {
    JointAngles start{0.0, 0.0, 0.0, 0.0};
    JointAngles goal{0.0, 0.0, 0.0, 0.0};
    JointAngles disturbance{0.0, 0.0, 0.0, 0.0};
    double duration_s{0.0};
    double settle_s{0.0};
    double rise_s{0.0};

    /**
     * Purpose:    Returns the clean pose the expert wants at one moment.
     * Input:      elapsed_s double s since the move started.
     * Output:     (4,) double rad.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] JointAngles clean_pose(double elapsed_s) const;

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
     * Input:      sample_s double s between waypoints, > 0.
     * Output:     vector of TrajectoryWaypoint from 0 s to duration_s + settle_s.
     * Complexity: O(P) time and memory, P = waypoints.
     * Hazards:    ContractViolationError unless sample_s is positive.
     */
    [[nodiscard]] std::vector<TrajectoryWaypoint> sample_path(double sample_s) const;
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
     * Input:      prompt_id PromptId, sorting instruction for this episode.
     *             q_measured JointAngles, current measured 4-DOF arm pose in rad.
     *             now_s double, current monotonic time in s.
     *             block_xy_m PlanarXY, where the block stands in m.
     *             variation_seed uint32, 0 = nominal home pose and no disturbance.
     * Output:     None.
     * Complexity: O(I) IK iterations over the four waypoints above the block.
     * Hazards:    ContractViolationError when already active, prompt is invalid, inputs are NaN or
     *             the block is out of reach. The FSM keeps its old state in that case.
     */
    void start_episode(PromptId prompt_id, const JointAngles& q_measured, double now_s,
                       const PlanarXY& block_xy_m, std::uint32_t variation_seed);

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
    /** One queued step: on_start runs once, on_tick returns true when the step is done. */
    struct StepAction {
        std::string label;
        std::function<void(double)> on_start;
        std::function<bool(double)> on_tick;
        double timeout_s{0.0};
    };

    /**
     * Purpose:    Solves every arena waypoint for the nominal block position.
     * Input:      cfg SystemConfig, kin UrdfKinematics.
     * Output:     ExpertWaypoints, checked against floor and joint-limit margin.
     * Complexity: O(I * W) IK iterations I over waypoints W.
     * Hazards:    ContractViolationError when a waypoint is out of reach or unsafe.
     */
    [[nodiscard]] static ExpertWaypoints solve_arena_waypoints(const SystemConfig& cfg,
                                                               const UrdfKinematics& kin);

    /**
     * Purpose:    Solves the four waypoints above one block position.
     * Input:      cfg SystemConfig, kin UrdfKinematics, block_xy_m PlanarXY m.
     * Output:     None, fills pregrasp, grasp, lift and carry of wp.
     * Complexity: O(I) IK iterations.
     * Hazards:    ContractViolationError when the block is out of reach.
     */
    static void solve_block_waypoints(const SystemConfig& cfg, const UrdfKinematics& kin,
                                      const PlanarXY& block_xy_m, ExpertWaypoints* wp);

    /**
     * Purpose:    Draws one random offset per joint from the episode seed.
     * Input:      max_rad double rad, largest offset.
     * Output:     (4,) double rad, zeros for seed 0 or max_rad <= 0.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Advances variation_rng_, so the call order is part of the result.
     */
    [[nodiscard]] JointAngles draw_offsets(double max_rad);

    /**
     * Purpose:    Starts a clean cubic move with an optional seeded disturbance.
     * Input:      start and goal (4,) double rad, duration_s double s, disturb_max_rad double rad,
     *             now_s double s.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void begin_move(const JointAngles& start, const JointAngles& goal, double duration_s,
                    double disturb_max_rad, double now_s);

    /**
     * Purpose:    Switches the phase and queues its steps.
     * Input:      next_phase EpisodePhase.
     * Output:     None.
     * Complexity: O(S) time and memory, S = queued steps.
     * Hazards:    None.
     */
    void enter_phase(EpisodePhase next_phase);

    /**
     * Purpose:    Queues reference reset, open gripper and the move home.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    None.
     */
    void queue_homing_steps();

    /**
     * Purpose:    Queues the moves above and down to the block.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    None.
     */
    void queue_approach_steps();

    /**
     * Purpose:    Queues contact, W0 latch, squeeze and strain measurement.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    None.
     */
    void queue_pinch_probe_steps();

    /**
     * Purpose:    Queues the test lift with slip monitoring, on a retry after a firmer re-grasp.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    None.
     */
    void queue_micro_lift_steps();

    /**
     * Purpose:    Queues carry grip, raise, swing and lowering into the decided bin.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    None.
     */
    void queue_carry_steps();

    /**
     * Purpose:    Queues opening the gripper above the bin.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    None.
     */
    void queue_release_steps();

    /**
     * Purpose:    Queues the rise out of the bin and the way home.
     * Input:      None.
     * Output:     None.
     * Complexity: O(R) time and memory, R = kRetreatRiseSteps.
     * Hazards:    None.
     */
    void queue_retreat_steps();

    /**
     * Purpose:    Picks the next phase and decides mass and bin after the test lift.
     * Input:      None.
     * Output:     None.
     * Complexity: O(S) time and memory, S = queued steps.
     * Hazards:    None.
     */
    void on_phase_complete();

    /**
     * Purpose:    Runs the front step once and removes it when done.
     * Input:      now_s double s, q_measured (4,) double rad.
     * Output:     bool, true when the next step may run in the same tick.
     * Complexity: O(1) time, O(1) amortized memory.
     * Hazards:    Fails the episode when the step exceeds its timeout.
     */
    [[nodiscard]] bool run_single_fsm_step(double now_s, const JointAngles& q_measured);

    /**
     * Purpose:    Runs steps until one needs more time.
     * Input:      now_s double s, q_measured (4,) double rad.
     * Output:     None.
     * Complexity: O(G) time, G = max_fsm_transitions_per_tick.
     * Hazards:    None.
     */
    void advance_fsm_queue(double now_s, const JointAngles& q_measured);

    /**
     * Purpose:    Ends the episode as failed, opens the gripper and moves home.
     * Input:      code string, q_measured (4,) double rad, now_s double s.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void fail_episode(const std::string& code, const JointAngles& q_measured, double now_s);

    /**
     * Purpose:    Finds the largest joint difference between two poses.
     * Input:      a and b (4,) double rad.
     * Output:     double rad.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] static double max_joint_error(const JointAngles& a, const JointAngles& b);

    /**
     * Purpose:    Builds a step that moves the arm and waits until it arrives.
     * Input:      label string, goal (4,) double rad, base_duration_s double s,
     *             disturb_max_rad double rad, abort_on_slip bool,
     *             must_reach bool, false goes on after the relax time.
     * Output:     StepAction.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The step keeps a pointer to this FSM.
     */
    [[nodiscard]] StepAction make_arm_step(const std::string& label, const JointAngles& goal,
                                           double base_duration_s, double disturb_max_rad = 0.0,
                                           bool abort_on_slip = false, bool must_reach = true);

    /**
     * Purpose:    Builds a step that sets the requested grip force.
     * Input:      label string, force_n double N.
     * Output:     StepAction.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The step keeps a pointer to this FSM.
     */
    [[nodiscard]] StepAction make_grip_step(const std::string& label, double force_n);

    /**
     * Purpose:    Builds a step that waits a scaled time.
     * Input:      label string, duration_s double s, abort_on_slip bool.
     * Output:     StepAction.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The step keeps a pointer to this FSM.
     */
    [[nodiscard]] StepAction make_wait_step(const std::string& label, double duration_s,
                                            bool abort_on_slip = false);

    /**
     * Purpose:    Builds a step that waits until W0 is latched.
     * Input:      None.
     * Output:     StepAction.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The step keeps a pointer to this FSM.
     */
    [[nodiscard]] StepAction make_wait_latch_step();

    /**
     * Purpose:    Builds a step that averages the strain and decides soft or stiff.
     * Input:      None.
     * Output:     StepAction.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The step keeps a pointer to this FSM.
     */
    [[nodiscard]] StepAction make_measure_stiffness_step();

    SystemConfig cfg_;
    const UrdfKinematics* kin_{nullptr};
    ExpertWaypoints wp_nominal_{};
    ExpertWaypoints wp_{};
    std::uint32_t variation_seed_{0};
    std::mt19937 variation_rng_;
    double motion_time_scale_{0.0};
    double joint_tolerance_rad_{0.0};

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

    bool tick_emit_traj_{false};
    bool tick_clear_ref_{false};
    double requested_force_n_{0.0};

    std::vector<double> eps_samples_;
    bool monitoring_slip_{false};
    bool slip_detected_in_lift_{false};
    std::uint8_t regrasp_count_{0};
    StiffnessClass decided_stiffness_{StiffnessClass::kUnknown};
    MassClass decided_mass_{MassClass::kUnknown};
    BinId decided_bin_{BinId::kUnknown};
};

}  // namespace vh_control::core
