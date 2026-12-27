/**
 * expert_fsm.cpp
 * What:  Implements ExpertFsm URDF-IK arena waypoint solving, smooth cubic Hermite reference
 *        interpolation, seeded start-pose and path disturbances with recovery, causal W0 contact
 *        latching, multi-frame strain averaging and slip re-grasp.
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
constexpr double kHalf = 0.5;
constexpr double kHermiteCubicC1 = 3.0;
constexpr double kHermiteCubicC2 = 2.0;
constexpr double kHermiteRateScale = 6.0;
constexpr double kDisturbRiseFraction = 0.25;
constexpr double kPathSampleS = 0.1;
constexpr double kInverseBlendScale = 3.0;
constexpr double kPathEndTolRad = 0.01;
constexpr double kShadowForceTolN = 0.25;
constexpr std::string_view kLowerLabel = "lower_into_bin";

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
 * Purpose:    Rejects a planned pose that the shield would clamp at the joint-limit margin.
 * Input:      kin UrdfKinematics, cfg SystemConfig, q JointAngles and name for diagnostics.
 * Output:     None.
 * Complexity: O(kArmDof) time, O(1) memory.
 * Hazards:    ContractViolationError if any joint is closer than joint_limit_margin to its limit.
 */
void require_inside_margin(const UrdfKinematics& kin, const SystemConfig& cfg, const JointAngles& q,
                           std::string_view name) {
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const Interval& lim = kin.joint_limit(j);
        invariant(
            q[j] >= lim.low + cfg.joint_limit_margin && q[j] <= lim.high - cfg.joint_limit_margin,
            join_msg({"ExpertFsm pose is inside joint_limit_margin: ", name}));
    }
}

/**
 * Purpose:    Solves one task-space waypoint with explicit IkOptions and checks floor safety.
 * Input:      kin UrdfKinematics, cfg SystemConfig, target_pos_m 3D target, pitch_rad target
 *             pitch, seed JointAngles and name string_view for diagnostics.
 * Output:     JointAngles verified above workspace_floor_z.
 * Complexity: O(I) in IK iterations.
 * Hazards:    ContractViolationError if IK fails to converge, the pose violates
 *             workspace_floor_z or lies inside joint_limit_margin.
 */
JointAngles solve_checked_waypoint(const UrdfKinematics& kin, const SystemConfig& cfg,
                                   const Eigen::Vector3d& target_pos_m, double pitch_rad,
                                   const JointAngles& seed, std::string_view name) {
    const IkResult res =
        kin.solve_task_ik(target_pos_m, pitch_rad, seed, IkOptions::from_spec(cfg.ik));
    invariant(res.converged, join_msg({"ExpertFsm IK failed on waypoint: ", name}));
    invariant(kin.tip_z(res.q) >= cfg.workspace_floor_z,
              join_msg({"ExpertFsm waypoint violates workspace_floor_z: ", name}));
    require_inside_margin(kin, cfg, res.q, name);
    return res.q;
}

/**
 * Purpose:    Evaluates the zero-end-velocity cubic blend s(tau) = 3*tau^2 - 2*tau^3.
 * Input:      elapsed_s and duration_s in s.
 * Output:     double from 0 at the start to 1 at the end.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    Returns 1 when duration_s is close to zero.
 */
double smooth_blend(double elapsed_s, double duration_s) {
    if (duration_s <= kMinDurationEpsS || elapsed_s >= duration_s) {
        return 1.0;
    }
    const double tau = std::max(0.0, elapsed_s / duration_s);
    return tau * tau * (kHermiteCubicC1 - (kHermiteCubicC2 * tau));
}

/**
 * Purpose:    Evaluates the time derivative of smooth_blend.
 * Input:      elapsed_s and duration_s in s.
 * Output:     double in 1/s, zero outside the blend.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
double smooth_blend_rate(double elapsed_s, double duration_s) {
    if (duration_s <= kMinDurationEpsS || elapsed_s <= 0.0 || elapsed_s >= duration_s) {
        return 0.0;
    }
    const double tau = elapsed_s / duration_s;
    return kHermiteRateScale * tau * (1.0 - tau) / duration_s;
}

}  // namespace

JointAngles ArmMove::clean_pose(double elapsed_s) const {
    const double s = smooth_blend(elapsed_s, duration_s);
    if (s >= 1.0) {
        return goal;
    }
    JointAngles out{};
    for (std::size_t j = 0; j < kArmDof; ++j) {
        out[j] = start[j] + (s * (goal[j] - start[j]));
    }
    return out;
}

double ArmMove::closest_time(const JointAngles& q) const {
    double along = 0.0;
    double length_sq = 0.0;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const double span = goal[j] - start[j];
        along += span * (q[j] - start[j]);
        length_sq += span * span;
    }
    if (length_sq <= kMinDurationEpsS) {
        return duration_s;
    }
    const double s = std::clamp(along / length_sq, 0.0, 1.0);
    return duration_s * (kHalf - std::sin(std::asin(1.0 - (2.0 * s)) / kInverseBlendScale));
}

TrajectoryWaypoint ArmMove::executed_state(double elapsed_s) const {
    const double rise_s = kDisturbRiseFraction * duration_s;
    const double after_s = elapsed_s - duration_s;
    const bool settling = after_s > 0.0;
    const double weight =
        settling ? 1.0 - smooth_blend(after_s, settle_s) : smooth_blend(elapsed_s, rise_s);
    const double weight_rate =
        settling ? -smooth_blend_rate(after_s, settle_s) : smooth_blend_rate(elapsed_s, rise_s);
    const double clean_rate = smooth_blend_rate(elapsed_s, duration_s);

    TrajectoryWaypoint out;
    out.positions = clean_pose(elapsed_s);
    out.time_from_start_s = elapsed_s;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        out.positions[j] += weight * disturbance[j];
        out.velocities[j] = (clean_rate * (goal[j] - start[j])) + (weight_rate * disturbance[j]);
    }
    return out;
}

std::vector<TrajectoryWaypoint> ArmMove::sample_path() const {
    const double total_s = duration_s + settle_s;
    const auto spans = std::max<std::size_t>(
        1U, static_cast<std::size_t>(std::ceil((total_s / kPathSampleS) - kMinDurationEpsS)));
    std::vector<TrajectoryWaypoint> path;
    path.reserve(spans + 1U);
    for (std::size_t idx = 0; idx < spans; ++idx) {
        path.push_back(executed_state(static_cast<double>(idx) * kPathSampleS));
    }
    path.push_back(executed_state(total_s));
    return path;
}

ExpertWaypoints ExpertFsm::solve_arena_waypoints(const SystemConfig& cfg,
                                                 const UrdfKinematics& kin) {
    const ExpertSpec& exp = cfg.expert;
    ExpertWaypoints wp;
    wp.home = cfg.pose_home;
    // NEGATIVE SPACE
    invariant(kin.tip_z(wp.home) >= cfg.workspace_floor_z,
              "pose_home in params.yaml violates workspace_floor_z");

    const double bx = exp.blue_bin_xy[0];
    const double by = exp.blue_bin_xy[1];
    const double rx = exp.red_bin_xy[0];
    const double ry = exp.red_bin_xy[1];

    require_inside_margin(kin, cfg, wp.home, "home");
    solve_block_waypoints(cfg, kin, exp.pedestal_xy, &wp);
    wp.retreat_high = solve_checked_waypoint(
        kin, cfg, Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.retreat_high_z),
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

void ExpertFsm::solve_block_waypoints(const SystemConfig& cfg, const UrdfKinematics& kin,
                                      const PlanarXY& block_xy_m, ExpertWaypoints* wp) {
    const ExpertSpec& exp = cfg.expert;
    const double px = block_xy_m[0];
    const double py = block_xy_m[1];
    wp->pregrasp = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.pregrasp_z),
                                          exp.grasp_pitch, cfg.pose_home, "pregrasp");
    wp->grasp = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.grasp_z),
                                       exp.grasp_pitch, wp->pregrasp, "grasp");
    wp->lift = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.lift_z),
                                      exp.grasp_pitch, wp->grasp, "lift");
    wp->carry = solve_checked_waypoint(kin, cfg, Eigen::Vector3d(px, py, exp.carry_waypoint_z),
                                       exp.grasp_pitch, wp->pregrasp, "carry");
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
    wp_nominal_ = solve_arena_waypoints(cfg_, *kin_);
    wp_ = wp_nominal_;
    move_.start = wp_.home;
    move_.goal = wp_.home;
}

JointAngles ExpertFsm::draw_offsets(double max_rad) {
    JointAngles out{0.0, 0.0, 0.0, 0.0};
    if (variation_seed_ == 0U || max_rad <= 0.0) {
        return out;
    }
    std::uniform_real_distribution<double> dist(-max_rad, max_rad);
    for (double& value : out) {
        value = dist(variation_rng_);
    }
    return out;
}

void ExpertFsm::begin_move(const JointAngles& start, const JointAngles& goal, double duration_s,
                           double disturb_max_rad, double now_s) {
    const bool disturbed = variation_seed_ != 0U && disturb_max_rad > 0.0;
    move_ = ArmMove{start, goal, draw_offsets(disturb_max_rad), duration_s,
                    disturbed ? cfg_.expert.disturb_settle_time : 0.0};
    move_start_s_ = now_s;
    move_interpolating_ = true;
    tick_emit_traj_ = true;
    progress_s_ = 0.0;
    path_end_since_s_.reset();
}

double ExpertFsm::move_time_s(double now_s) const {
    return shadow_ ? progress_s_ : now_s - move_start_s_;
}

bool ExpertFsm::shadow_move_done(double relax_s, bool must_reach) {
    progress_s_ = std::max(progress_s_, move_.closest_time(shadow_input_.q_cmd));
    if (max_joint_error(move_.clean_pose(progress_s_), move_.goal) > kPathEndTolRad) {
        return false;
    }
    if (!path_end_since_s_.has_value()) {
        path_end_since_s_ = latest_now_s_;
    }
    const bool reached = max_joint_error(latest_q_measured_, move_.goal) < joint_tolerance_rad_;
    const bool relaxed = !must_reach && (latest_now_s_ - *path_end_since_s_) >= relax_s;
    if (!reached && !relaxed) {
        return false;
    }
    progress_s_ = move_.duration_s;
    return true;
}

bool ExpertFsm::shadow_force_met() const {
    const double wanted = requested_force_n_;
    const double applied = shadow_input_.applied_force_n;
    if (wanted < 0.0) {
        return applied < 0.0;
    }
    const bool capped_by_shield =
        wanted > cfg_.probe_force &&
        std::abs(shadow_input_.requested_force_n - wanted) <= kShadowForceTolN;
    return capped_by_shield || std::abs(applied - wanted) <= kShadowForceTolN;
}

std::string ExpertFsm::shadow_loss_code() const {
    const bool lifting = monitoring_slip_ && !slip_detected_in_lift_;
    const bool holding = lifting || phase_ == EpisodePhase::kCarryToBin;
    if ((holding || phase_ == EpisodePhase::kPinchProbe || phase_ == EpisodePhase::kMicroLift) &&
        latest_haptic_.grip_lost) {
        return "GRIP_LOST";
    }
    if (holding && shadow_input_.applied_force_n < 0.0) {
        return "BLOCK_RELEASED";
    }
    return "";
}

bool ExpertFsm::opening_would_drop_block() const {
    return phase_ == EpisodePhase::kMicroLift && requested_force_n_ < 0.0 &&
           shadow_input_.applied_force_n > 0.0 &&
           max_joint_error(shadow_input_.q_cmd, wp_.grasp) >
               max_joint_error(wp_.lift, wp_.grasp) + joint_tolerance_rad_;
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
                              const JointAngles& q_measured, double now_s,
                              const PlanarXY& block_xy_m, std::uint32_t variation_seed) {
    // NEGATIVE SPACE
    invariant(is_resting(), "Cannot start ExpertFsm episode while already active");
    require_joint_angles(q_measured, "q_measured");
    require_finite(now_s, "now_s");
    (void)cfg_.prompt_rule(prompt_id);
    ExpertWaypoints wp = wp_nominal_;
    solve_block_waypoints(cfg_, *kin_, block_xy_m, &wp);

    variation_seed_ = variation_seed;
    variation_rng_.seed(variation_seed);
    wp_ = wp;
    const JointAngles home_offset = draw_offsets(cfg_.expert.home_jitter_max);
    for (std::size_t j = 0; j < kArmDof; ++j) {
        wp_.home[j] += home_offset[j];
    }

    shadow_ = false;
    episode_id_ = episode_id;
    prompt_id_ = prompt_id;
    failure_code_.clear();
    current_label_.clear();
    latest_q_measured_ = q_measured;
    latest_now_s_ = now_s;
    move_ = ArmMove{};
    move_.start = q_measured;
    move_.goal = q_measured;
    move_start_s_ = now_s;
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

void ExpertFsm::begin_shadow(const JointAngles& q_start, double now_s) {
    // NEGATIVE SPACE
    invariant(phase_ == EpisodePhase::kHoming, "begin_shadow needs a just started episode");
    require_joint_angles(q_start, "q_start");
    require_finite(now_s, "now_s");
    shadow_ = true;
    begin_move(q_start, q_start, 0.0, 0.0, now_s);
    enter_phase(EpisodePhase::kApproach);
}

void ExpertFsm::stop() noexcept {
    phase_ = EpisodePhase::kIdle;
    steps_.clear();
    step_active_ = false;
}

ExpertFsm::StepAction ExpertFsm::make_arm_step(const std::string& label, const JointAngles& goal,
                                               double base_duration_s, double disturb_max_rad,
                                               bool abort_on_slip, bool must_reach) {
    const ExpertSpec& exp = cfg_.expert;
    const double duration_s = base_duration_s * motion_time_scale_;
    const double relax_s = exp.arm_relax_extra_wait * motion_time_scale_;
    StepAction step;
    step.label = label;
    step.timeout_s = (duration_s * exp.arm_timeout_scale) + exp.arm_timeout_offset +
                     (disturb_max_rad > 0.0 ? exp.disturb_settle_time : 0.0);
    step.on_start = [this, goal, duration_s, disturb_max_rad](double now_s) {
        const JointAngles start =
            move_interpolating_ ? move_.clean_pose(move_time_s(now_s)) : latest_q_measured_;
        begin_move(start, goal, duration_s, disturb_max_rad, now_s);
    };
    step.on_tick = [this, goal, relax_s, abort_on_slip, must_reach](double elapsed_s) {
        if (abort_on_slip && slip_detected_in_lift_) {
            move_.goal = latest_q_measured_;
            move_interpolating_ = false;
            return true;
        }
        if (shadow_) {
            return shadow_move_done(relax_s, must_reach);
        }
        const double settled_s = move_.duration_s + move_.settle_s;
        if (!must_reach && elapsed_s >= (settled_s + relax_s)) {
            return true;
        }
        return (elapsed_s >= settled_s) &&
               (max_joint_error(latest_q_measured_, goal) < joint_tolerance_rad_);
    };
    return step;
}

ExpertFsm::StepAction ExpertFsm::make_grip_step(const std::string& label, double force_n) {
    StepAction step;
    step.label = label;
    step.timeout_s = cfg_.expert.grip_step_timeout;
    step.on_start = [this, force_n](double) { requested_force_n_ = force_n; };
    step.on_tick = [this](double) { return !shadow_ || shadow_force_met(); };
    return step;
}

ExpertFsm::StepAction ExpertFsm::make_wait_step(const std::string& label, double duration_s,
                                                bool abort_on_slip) {
    const double scaled_s = duration_s * motion_time_scale_;
    StepAction step;
    step.label = label;
    step.timeout_s = scaled_s + cfg_.expert.wait_timeout_offset;
    step.on_tick = [this, scaled_s, abort_on_slip](double elapsed_s) {
        if (shadow_ && !shadow_force_met() && !slip_detected_in_lift_) {
            step_start_s_ = latest_now_s_;
            return false;
        }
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
        if (shadow_ && !shadow_force_met()) {
            step_start_s_ = latest_now_s_;
            eps_samples_.clear();
            return false;
        }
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
    steps_.push_back(make_arm_step("pregrasp", wp_.pregrasp, cfg_.expert.pregrasp_duration,
                                   cfg_.expert.disturb_approach_max));
    steps_.push_back(make_arm_step("grasp", wp_.grasp, cfg_.expert.grasp_duration,
                                   cfg_.expert.disturb_grasp_max));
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
            tick_clear_ref_ = !shadow_;
        };
        re_open.on_tick = [this](double) {
            if (!shadow_) {
                return true;
            }
            tick_clear_ref_ = shadow_force_met();
            return tick_clear_ref_;
        };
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
    steps_.push_back(make_arm_step("micro_lift", wp_.lift, exp.micro_lift_duration, 0.0, true));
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
    steps_.push_back(
        make_arm_step("carry_raise", wp_.carry, exp.carry_raise_duration, exp.disturb_carry_max));
    steps_.push_back(make_arm_step("swing_to_bin",
                                   to_blue ? wp_.place_high_blue : wp_.place_high_red,
                                   exp.swing_to_bin_duration, exp.disturb_carry_max));
    steps_.push_back(
        make_arm_step(std::string(kLowerLabel), to_blue ? wp_.place_low_blue : wp_.place_low_red,
                      exp.lower_into_bin_duration, exp.disturb_carry_max, false, false));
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
    steps_.push_back(make_arm_step("retreat_high", wp_.retreat_high, exp.retreat_duration,
                                   exp.disturb_approach_max));
    steps_.push_back(make_arm_step("park_home", wp_nominal_.home, exp.retreat_duration));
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
                    fail_episode("SLIP_UNRECOVERED", latest_q_measured_, latest_now_s_);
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
    begin_move(q_measured, wp_nominal_.home, cfg_.expert.fail_home_duration, 0.0, now_s);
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
    if (!shadow_ && elapsed_s > steps_.front().timeout_s) {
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
    latest_now_s_ = now_s;
    tick_emit_traj_ = false;
    tick_clear_ref_ = false;

    if (monitoring_slip_ && haptic.fresh_valid && haptic.reference_latched &&
        haptic.dy_rel_px > cfg_.slip_threshold) {
        slip_detected_in_lift_ = true;
    }

    if (shadow_ && current_label_ == kLowerLabel && shadow_input_.applied_force_n < 0.0) {
        enter_phase(EpisodePhase::kRelease);
    }

    const std::string loss_code = shadow_ ? shadow_loss_code() : "";
    // NEGATIVE SPACE
    if (!loss_code.empty()) {
        fail_episode(loss_code, q_measured, now_s);
    } else if (!shadow_ && phase_ == EpisodePhase::kCarryToBin && haptic.grip_lost) {
        fail_episode("GRIP_LOST", q_measured, now_s);
    } else {
        advance_fsm_queue(now_s, q_measured);
    }

    ExpertTickOutput out;
    out.phase = phase_;
    out.step_label = current_label_;
    out.failure_code = failure_code_;
    out.following_path = move_interpolating_;
    out.path_elapsed_s = move_time_s(now_s);
    out.q_ref_smooth = move_interpolating_ ? move_.clean_pose(out.path_elapsed_s) : move_.goal;
    out.emit_new_trajectory = tick_emit_traj_;
    if (tick_emit_traj_) {
        out.trajectory = move_.sample_path();
    }
    out.requested_force_n = requested_force_n_;
    out.clear_haptic_reference = tick_clear_ref_;
    out.decided_stiffness = decided_stiffness_;
    out.decided_mass = decided_mass_;
    out.decided_bin = decided_bin_;
    out.eps_at_decision = eps_at_decision_;
    out.regrasp_count = regrasp_count_;
    return out;
}

ExpertTickOutput ExpertFsm::tick_shadow(double now_s, const ShadowInput& input) {
    // NEGATIVE SPACE
    invariant(shadow_, "tick_shadow needs begin_shadow first");
    require_joint_angles(input.q_cmd, "shadow q_cmd");
    require_finite(input.requested_force_n, "shadow requested_force_n");
    require_finite(input.applied_force_n, "shadow applied_force_n");
    shadow_input_ = input;

    ExpertTickOutput out = tick(now_s, input.q_measured, input.haptic);
    out.q_label =
        move_interpolating_ ? move_.clean_pose(progress_s_ + (1.0 / cfg_.policy_rate)) : move_.goal;
    out.label_valid = phase_ != EpisodePhase::kIdle && phase_ != EpisodePhase::kFailed &&
                      !opening_would_drop_block();
    return out;
}

}  // namespace vh_control::core
