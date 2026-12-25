/**
 * expert_fsm.cpp
 * What:  Implements ExpertFsm URDF-IK arena waypoint solving, smooth cubic Hermite reference
 *        interpolation, causal W0 contact latching, multi-frame strain averaging and slip re-grasp.
 * Core:  ExpertFsm
 * Shell: None (pure logic).
 */

#include "vh_control/core/expert_fsm.hpp"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <numeric>
#include <string_view>
#include <utility>

namespace vh_control::core {

namespace {

constexpr double kMinDurationEpsS = 1.0e-9;
constexpr double kHermiteCubicC1 = 3.0;
constexpr double kHermiteCubicC2 = 2.0;

/**
 * Purpose:    Joins string parts into one pre-sized string without chained reallocations.
 * Input:      parts initializer_list of string_view fragments.
 * Output:     std::string concatenation.
 * Complexity: O(n) time and memory in total byte length.
 * Hazards:    None.
 */
std::string join_msg(std::initializer_list<std::string_view> parts) {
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
 * Purpose:    Solves one task-space waypoint with explicit IkOptions and checks floor safety.
 * Input:      kin UrdfKinematics, cfg SystemConfig, target_pos_m 3D target, pitch_rad target
 *             pitch, seed JointAngles and name string_view for diagnostics.
 * Output:     JointAngles verified above workspace_floor_z.
 * Complexity: O(I) in IK iterations.
 * Hazards:    ContractViolationError if IK fails to converge or violates workspace_floor_z.
 */
JointAngles solve_checked_waypoint(const UrdfKinematics& kin, const SystemConfig& cfg,
                                   const Eigen::Vector3d& target_pos_m, double pitch_rad,
                                   const JointAngles& seed, std::string_view name) {
    const IkResult res =
        kin.solve_task_ik(target_pos_m, pitch_rad, seed, IkOptions::from_spec(cfg.ik));
    invariant(res.converged, join_msg({"ExpertFsm startup IK failed on waypoint: ", name}));
    invariant(kin.tip_z(res.q) >= cfg.workspace_floor_z,
              join_msg({"ExpertFsm waypoint violates workspace_floor_z: ", name}));
    return res.q;
}

/**
 * Purpose:    Evaluates the zero-end-velocity cubic Hermite spline s(tau) = 3*tau^2 - 2*tau^3.
 * Input:      q0 start JointAngles, q1 goal JointAngles, elapsed_s and duration_s in s.
 * Output:     Interpolated JointAngles at elapsed_s.
 * Complexity: O(kArmDof) time, O(1) memory.
 * Hazards:    None.
 */
JointAngles cubic_hermite_interpolate(const JointAngles& q0, const JointAngles& q1,
                                      double elapsed_s, double duration_s) {
    if (duration_s <= kMinDurationEpsS || elapsed_s >= duration_s) {
        return q1;
    }
    if (elapsed_s <= 0.0) {
        return q0;
    }
    const double tau = std::clamp(elapsed_s / duration_s, 0.0, 1.0);
    const double s = tau * tau * (kHermiteCubicC1 - (kHermiteCubicC2 * tau));
    JointAngles out{};
    for (std::size_t j = 0; j < kArmDof; ++j) {
        out[j] = q0[j] + (s * (q1[j] - q0[j]));
    }
    return out;
}

}  // namespace

ExpertWaypoints ExpertFsm::solve_arena_waypoints(const SystemConfig& cfg,
                                                 const UrdfKinematics& kin) {
    const ExpertSpec& exp = cfg.expert;
    ExpertWaypoints wp;
    wp.home = cfg.pose_home;
    // NEGATIVE SPACE
    invariant(kin.tip_z(wp.home) >= cfg.workspace_floor_z,
              "pose_home in params.yaml violates workspace_floor_z");

    const double px = exp.pedestal_xy[0];
    const double py = exp.pedestal_xy[1];
    const double bx = exp.blue_bin_xy[0];
    const double by = exp.blue_bin_xy[1];
    const double rx = exp.red_bin_xy[0];
    const double ry = exp.red_bin_xy[1];

    wp.pregrasp = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.pregrasp_z),
                                         exp.grasp_pitch, wp.home, "pregrasp");
    wp.grasp = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.grasp_z),
                                      exp.grasp_pitch, wp.pregrasp, "grasp");
    wp.lift = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.lift_z), exp.grasp_pitch,
                                     wp.grasp, "lift");
    wp.carry = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.carry_waypoint_z),
                                      exp.grasp_pitch, wp.pregrasp, "carry");
    wp.retreat_high = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.retreat_high_z),
                                             exp.grasp_pitch, wp.carry, "retreat_high");

    wp.place_high_blue = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(bx, by, exp.place_high_z),
                                                exp.grasp_pitch, wp.carry, "place_high_blue");
    wp.place_low_blue =
        solve_checked_waypoint(kin, cfg, Eigen::Vector3d(bx, by, exp.place_low_z), exp.grasp_pitch,
                               wp.place_high_blue, "place_low_blue");

    wp.place_high_red = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(rx, ry, exp.place_high_z),
                                               exp.grasp_pitch, wp.carry, "place_high_red");
    wp.place_low_red = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(rx, ry, exp.place_low_z),
                                              exp.grasp_pitch, wp.place_high_red, "place_low_red");

    JointAngles seed_b = wp.place_low_blue;
    JointAngles seed_r = wp.place_low_red;
    for (std::size_t idx = 0; idx < kRetreatRiseSteps; ++idx) {
        const double z_m = exp.retreat_rise_z[idx];
        wp.rise_blue[idx] = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(bx, by, z_m),
                                                   exp.grasp_pitch, seed_b, "rise_blue");
        seed_b = wp.rise_blue[idx];

        wp.rise_red[idx] = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(rx, ry, z_m),
                                                  exp.grasp_pitch, seed_r, "rise_red");
        seed_r = wp.rise_red[idx];
    }
    return wp;
}

ExpertFsm::ExpertFsm(SystemConfig config, const UrdfKinematics& kinematics)
    : cfg_(std::move(config)),
      kin_(&kinematics),
      motion_time_scale_(cfg_.expert.motion_time_scale),
      joint_tolerance_rad_(cfg_.expert.expert_joint_tol),
      requested_force_n_(cfg_.open_force) {
    cfg_.validate();
    // NEGATIVE SPACE
    invariant(kin_->num_dof() == kArmDof, "ExpertFsm requires a 4-DOF UrdfKinematics model");
    wp_ = solve_arena_waypoints(cfg_, *kin_);
    move_start_q_ = wp_.home;
    move_goal_q_ = wp_.home;
}

bool ExpertFsm::is_resting() const noexcept {
    return phase_ == EpisodePhase::kIdle || phase_ == EpisodePhase::kDone ||
           phase_ == EpisodePhase::kFailed;
}

double ExpertFsm::max_joint_error(const JointAngles& a, const JointAngles& b) {
    double worst = 0.0;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        worst = std::max(worst, std::abs(a[j] - b[j]));
    }
    return worst;
}

void ExpertFsm::start_episode(std::uint32_t episode_id, PromptId prompt_id,
                              const JointAngles& q_measured, double now_s) {
    // NEGATIVE SPACE
    invariant(is_resting(), "Cannot start ExpertFsm episode while already active");
    require_joint_angles(q_measured, "q_measured");
    require_finite(now_s, "now_s");
    (void)cfg_.prompt_rule(prompt_id);

    episode_id_ = episode_id;
    prompt_id_ = prompt_id;
    failure_code_.clear();
    current_label_.clear();
    latest_q_measured_ = q_measured;
    move_start_q_ = q_measured;
    move_goal_q_ = q_measured;
    move_start_s_ = now_s;
    move_duration_s_ = 0.0;
    move_interpolating_ = false;
    requested_force_n_ = cfg_.open_force;

    eps_samples_.clear();
    eps_at_decision_ = 0.0;
    monitoring_slip_ = false;
    slip_detected_in_lift_ = false;
    regrasp_count_ = 0;
    decided_stiffness_ = StiffnessClass::kUnknown;
    decided_mass_ = MassClass::kUnknown;
    decided_bin_ = BinId::kUnknown;

    enter_phase(EpisodePhase::kHoming);
}

ExpertFsm::StepAction ExpertFsm::make_arm_step(const std::string& label, const JointAngles& goal,
                                               double base_duration_s, bool abort_on_slip,
                                               bool must_reach) {
    const ExpertSpec& exp = cfg_.expert;
    const double duration_s = base_duration_s * motion_time_scale_;
    const double relax_s = exp.arm_relax_extra_wait * motion_time_scale_;
    StepAction step;
    step.label = label;
    step.timeout_s = (duration_s * exp.arm_timeout_scale) + exp.arm_timeout_offset;
    step.on_start = [this, goal, duration_s](double now_s) {
        move_start_q_ = move_interpolating_
                            ? cubic_hermite_interpolate(move_start_q_, move_goal_q_,
                                                        now_s - move_start_s_, move_duration_s_)
                            : latest_q_measured_;
        move_goal_q_ = goal;
        move_start_s_ = now_s;
        move_duration_s_ = duration_s;
        move_interpolating_ = true;
        tick_emit_traj_ = true;
        tick_traj_goal_ = goal;
        tick_traj_duration_s_ = duration_s;
    };
    step.on_tick = [this, goal, duration_s, relax_s, abort_on_slip, must_reach](double elapsed_s) {
        if (abort_on_slip && slip_detected_in_lift_) {
            move_goal_q_ = latest_q_measured_;
            move_interpolating_ = false;
            return true;
        }
        if (!must_reach && elapsed_s >= (duration_s + relax_s)) {
            return true;
        }
        return (elapsed_s >= duration_s) &&
               (max_joint_error(latest_q_measured_, goal) < joint_tolerance_rad_);
    };
    return step;
}

ExpertFsm::StepAction ExpertFsm::make_grip_step(const std::string& label, double force_n) {
    StepAction step;
    step.label = label;
    step.timeout_s = cfg_.expert.grip_step_timeout;
    step.on_start = [this, force_n](double) { requested_force_n_ = force_n; };
    step.on_tick = [](double) { return true; };
    return step;
}

ExpertFsm::StepAction ExpertFsm::make_wait_step(const std::string& label, double duration_s,
                                                bool abort_on_slip) {
    const double scaled_s = duration_s * motion_time_scale_;
    StepAction step;
    step.label = label;
    step.timeout_s = scaled_s + cfg_.expert.wait_timeout_offset;
    step.on_tick = [this, scaled_s, abort_on_slip](double elapsed_s) {
        return (abort_on_slip && slip_detected_in_lift_) || (elapsed_s >= scaled_s);
    };
    return step;
}

ExpertFsm::StepAction ExpertFsm::make_wait_latch_step() {
    const ExpertSpec& exp = cfg_.expert;
    const double min_dwell_s = exp.latch_min_dwell * motion_time_scale_;
    StepAction step;
    step.label = "latch_w0";
    step.timeout_s = exp.probe_timeout_base + motion_time_scale_;
    step.on_tick = [this, min_dwell_s](double elapsed_s) {
        return (elapsed_s >= min_dwell_s) && latest_haptic_.reference_latched;
    };
    return step;
}

ExpertFsm::StepAction ExpertFsm::make_measure_stiffness_step() {
    const ExpertSpec& exp = cfg_.expert;
    const double min_window_s = exp.stiffness_min_window * motion_time_scale_;
    const auto min_samples = static_cast<std::size_t>(exp.min_eps_samples);
    StepAction step;
    step.label = "measure_eps";
    step.timeout_s = exp.probe_timeout_base + motion_time_scale_;
    step.on_start = [this](double) { eps_samples_.clear(); };
    step.on_tick = [this, min_window_s, min_samples](double elapsed_s) {
        if (latest_haptic_.fresh_valid && latest_haptic_.reference_latched) {
            eps_samples_.push_back(latest_haptic_.eps_vis);
        }
        if (elapsed_s < min_window_s || eps_samples_.size() < min_samples) {
            return false;
        }
        const double sum = std::accumulate(eps_samples_.begin(), eps_samples_.end(), 0.0);
        eps_at_decision_ = sum / static_cast<double>(eps_samples_.size());
        decided_stiffness_ = (eps_at_decision_ >= cfg_.soft_eps_threshold) ? StiffnessClass::kSoft
                                                                           : StiffnessClass::kStiff;
        return true;
    };
    return step;
}

void ExpertFsm::queue_homing_steps() {
    StepAction clear_step;
    clear_step.label = "clear_ref";
    clear_step.timeout_s = cfg_.expert.grip_step_timeout;
    clear_step.on_start = [this](double) { tick_clear_ref_ = true; };
    clear_step.on_tick = [](double) { return true; };
    steps_.push_back(std::move(clear_step));
    steps_.push_back(make_grip_step("open", cfg_.open_force));
    steps_.push_back(make_arm_step("home", wp_.home, cfg_.expert.home_duration));
}

void ExpertFsm::queue_approach_steps() {
    steps_.push_back(make_arm_step("pregrasp", wp_.pregrasp, cfg_.expert.pregrasp_duration));
    steps_.push_back(make_arm_step("grasp", wp_.grasp, cfg_.expert.grasp_duration));
}

void ExpertFsm::queue_pinch_probe_steps() {
    steps_.push_back(make_grip_step("contact", cfg_.contact_force));
    steps_.push_back(make_wait_latch_step());
    steps_.push_back(make_grip_step("probe_squeeze", cfg_.probe_force));
    steps_.push_back(make_wait_step("settle_probe", cfg_.expert.settle_probe_wait));
    steps_.push_back(make_measure_stiffness_step());
}

void ExpertFsm::queue_micro_lift_steps() {
    const ExpertSpec& exp = cfg_.expert;
    if (regrasp_count_ > 0U) {
        StepAction re_open;
        re_open.label = "open_for_regrasp";
        re_open.timeout_s = exp.grip_step_timeout;
        re_open.on_start = [this](double) {
            monitoring_slip_ = false;
            requested_force_n_ = cfg_.open_force;
            tick_clear_ref_ = true;
        };
        re_open.on_tick = [](double) { return true; };
        steps_.push_back(std::move(re_open));
        steps_.push_back(make_wait_step("wait_open", exp.open_wait));
        steps_.push_back(make_arm_step("regrasp_descend", wp_.grasp, exp.regrasp_descend_duration));
        steps_.push_back(make_grip_step("regrasp_contact", cfg_.contact_force));
        steps_.push_back(make_wait_latch_step());
        steps_.push_back(make_grip_step("regrasp_squeeze", cfg_.regrasp_force));
        steps_.push_back(make_wait_step("regrasp_settle", exp.settle_probe_wait));
    }
    StepAction arm_slip_on;
    arm_slip_on.label = "slip_monitor_on";
    arm_slip_on.timeout_s = exp.grip_step_timeout;
    arm_slip_on.on_start = [this](double) {
        slip_detected_in_lift_ = false;
        monitoring_slip_ = true;
    };
    arm_slip_on.on_tick = [](double) { return true; };
    steps_.push_back(std::move(arm_slip_on));
    steps_.push_back(make_arm_step("micro_lift", wp_.lift, exp.micro_lift_duration, true, true));
    steps_.push_back(make_wait_step("lift_hold", exp.lift_hold_wait, true));
    StepAction arm_slip_off;
    arm_slip_off.label = "slip_monitor_off";
    arm_slip_off.timeout_s = exp.grip_step_timeout;
    arm_slip_off.on_start = [this](double) { monitoring_slip_ = false; };
    arm_slip_off.on_tick = [](double) { return true; };
    steps_.push_back(std::move(arm_slip_off));
}

void ExpertFsm::queue_carry_steps() {
    const ExpertSpec& exp = cfg_.expert;
    const bool to_blue = (decided_bin_ == BinId::kBlue);
    const double carry_force =
        (decided_mass_ == MassClass::kHeavy || decided_stiffness_ == StiffnessClass::kStiff)
            ? cfg_.heavy_carry_force
            : cfg_.soft_carry_force;
    steps_.push_back(make_grip_step("carry_grip", carry_force));
    steps_.push_back(make_wait_step("carry_settle", exp.carry_settle_wait));
    steps_.push_back(make_arm_step("carry_raise", wp_.carry, exp.carry_raise_duration));
    steps_.push_back(make_arm_step("swing_to_bin",
                                   to_blue ? wp_.place_high_blue : wp_.place_high_red,
                                   exp.swing_to_bin_duration));
    steps_.push_back(make_arm_step("lower_into_bin",
                                   to_blue ? wp_.place_low_blue : wp_.place_low_red,
                                   exp.lower_into_bin_duration, false, false));
}

void ExpertFsm::queue_release_steps() {
    steps_.push_back(make_grip_step("release", cfg_.open_force));
    steps_.push_back(make_wait_step("wait_release", cfg_.expert.release_wait));
}

void ExpertFsm::queue_retreat_steps() {
    const ExpertSpec& exp = cfg_.expert;
    const auto& rise = (decided_bin_ == BinId::kBlue) ? wp_.rise_blue : wp_.rise_red;
    for (std::size_t idx = 0; idx < rise.size(); ++idx) {
        steps_.push_back(make_arm_step(join_msg({"rise_", std::to_string(idx)}), rise[idx],
                                       exp.rise_step_duration));
    }
    steps_.push_back(make_arm_step("retreat_high", wp_.retreat_high, exp.retreat_duration));
    steps_.push_back(make_arm_step("park_home", wp_.home, exp.retreat_duration));
}

void ExpertFsm::enter_phase(EpisodePhase next_phase) {
    phase_ = next_phase;
    steps_.clear();
    step_active_ = false;
    current_label_.clear();

    switch (next_phase) {
        case EpisodePhase::kHoming:
            queue_homing_steps();
            break;
        case EpisodePhase::kApproach:
            queue_approach_steps();
            break;
        case EpisodePhase::kPinchProbe:
            queue_pinch_probe_steps();
            break;
        case EpisodePhase::kMicroLift:
            queue_micro_lift_steps();
            break;
        case EpisodePhase::kCarryToBin:
            queue_carry_steps();
            break;
        case EpisodePhase::kRelease:
            queue_release_steps();
            break;
        case EpisodePhase::kRetreat:
            queue_retreat_steps();
            break;
        default:
            break;
    }
}

void ExpertFsm::on_phase_complete() {
    switch (phase_) {
        case EpisodePhase::kHoming:
            enter_phase(EpisodePhase::kApproach);
            break;
        case EpisodePhase::kApproach:
            enter_phase(EpisodePhase::kPinchProbe);
            break;
        case EpisodePhase::kPinchProbe:
            enter_phase(EpisodePhase::kMicroLift);
            break;
        case EpisodePhase::kMicroLift:
            if (slip_detected_in_lift_) {
                if (static_cast<int>(regrasp_count_) < cfg_.expert.max_regrasps) {
                    ++regrasp_count_;
                    enter_phase(EpisodePhase::kMicroLift);
                } else {
                    fail_episode("SLIP_UNRECOVERED", latest_q_measured_, move_start_s_);
                }
                return;
            }
            decided_mass_ = (regrasp_count_ > 0U) ? MassClass::kHeavy : MassClass::kLight;
            decided_bin_ =
                cfg_.prompt_rule(prompt_id_).target_bin_for(decided_stiffness_, decided_mass_);
            enter_phase(EpisodePhase::kCarryToBin);
            break;
        case EpisodePhase::kCarryToBin:
            enter_phase(EpisodePhase::kRelease);
            break;
        case EpisodePhase::kRelease:
            enter_phase(EpisodePhase::kRetreat);
            break;
        case EpisodePhase::kRetreat:
            phase_ = EpisodePhase::kDone;
            current_label_ = "done";
            break;
        default:
            break;
    }
}

void ExpertFsm::fail_episode(const std::string& code, const JointAngles& q_measured, double now_s) {
    failure_code_ = code;
    phase_ = EpisodePhase::kFailed;
    steps_.clear();
    step_active_ = false;
    monitoring_slip_ = false;
    requested_force_n_ = cfg_.open_force;
    move_start_q_ = q_measured;
    move_goal_q_ = wp_.home;
    move_start_s_ = now_s;
    move_duration_s_ = cfg_.expert.fail_home_duration;
    move_interpolating_ = true;
    tick_emit_traj_ = true;
    tick_traj_goal_ = wp_.home;
    tick_traj_duration_s_ = cfg_.expert.fail_home_duration;
}

bool ExpertFsm::run_single_fsm_step(double now_s, const JointAngles& q_measured) {
    if (steps_.empty()) {
        on_phase_complete();
        if (is_resting() || steps_.empty()) {
            return false;
        }
    }
    if (!step_active_) {
        step_active_ = true;
        step_start_s_ = now_s;
        current_label_ = steps_.front().label;
        if (steps_.front().on_start) {
            steps_.front().on_start(now_s);
        }
    }
    const double elapsed_s = std::max(0.0, now_s - step_start_s_);
    const bool done = steps_.front().on_tick ? steps_.front().on_tick(elapsed_s) : true;
    if (phase_ == EpisodePhase::kFailed) {
        return false;
    }
    if (done) {
        steps_.pop_front();
        step_active_ = false;
        return !tick_emit_traj_;
    }
    if (elapsed_s > steps_.front().timeout_s) {
        fail_episode(join_msg({"TIMEOUT_", current_label_}), q_measured, now_s);
    }
    return false;
}

void ExpertFsm::advance_fsm_queue(double now_s, const JointAngles& q_measured) {
    // CONTRACT
    for (int guard = 0; guard < cfg_.expert.max_fsm_transitions_per_tick && !is_resting();
         ++guard) {
        if (!run_single_fsm_step(now_s, q_measured)) {
            break;
        }
    }
}

ExpertTickOutput ExpertFsm::tick(double now_s, const JointAngles& q_measured,
                                 const HapticSnapshot& haptic) {
    // NEGATIVE SPACE
    require_finite(now_s, "now_s");
    require_joint_angles(q_measured, "q_measured");

    latest_q_measured_ = q_measured;
    latest_haptic_ = haptic;
    tick_emit_traj_ = false;
    tick_clear_ref_ = false;

    if (monitoring_slip_ && haptic.fresh_valid && haptic.reference_latched &&
        haptic.dy_rel_px > cfg_.slip_threshold) {
        slip_detected_in_lift_ = true;
    }

    // NEGATIVE SPACE
    if (phase_ == EpisodePhase::kCarryToBin && haptic.grip_lost) {
        fail_episode("GRIP_LOST", q_measured, now_s);
    } else {
        advance_fsm_queue(now_s, q_measured);
    }

    ExpertTickOutput out;
    out.phase = phase_;
    out.step_label = current_label_;
    out.failure_code = failure_code_;
    out.q_ref_smooth = move_interpolating_
                           ? cubic_hermite_interpolate(move_start_q_, move_goal_q_,
                                                       now_s - move_start_s_, move_duration_s_)
                           : move_goal_q_;
    out.emit_new_trajectory = tick_emit_traj_;
    out.trajectory_goal = tick_traj_goal_;
    out.trajectory_duration_s = tick_traj_duration_s_;
    out.requested_force_n = requested_force_n_;
    out.clear_haptic_reference = tick_clear_ref_;
    out.decided_stiffness = decided_stiffness_;
    out.decided_mass = decided_mass_;
    out.decided_bin = decided_bin_;
    out.eps_at_decision = eps_at_decision_;
    out.regrasp_count = regrasp_count_;
    return out;
}

}  // namespace vh_control::core
