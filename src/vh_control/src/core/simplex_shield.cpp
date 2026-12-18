/**
 * simplex_shield.cpp
 * What:  Implements the 50 Hz haptic force guardrail and F5/F6/F7 URDF SE(3) trajectory shield
 *        with zero ROS runtime dependencies.
 * Core:  every function and method
 * Shell: none
 */

#include "vh_control/core/simplex_shield.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace vh_control::core {
namespace {

constexpr double kForceEpsN = 1.0e-9;
constexpr double kClampEps = 1.0e-12;
constexpr double kHalfStep = 0.5;
constexpr double kTwo = 2.0;
constexpr double kFullRangeWindupRad = 100.0;

}  // namespace

SimplexShield::SimplexShield(SystemConfig config, const UrdfKinematics& kinematics)
    : cfg_(std::move(config)), kin_(&kinematics) {
    cfg_.validate();
    // CONTRACT
    invariant(kin_->num_dof() == kArmDof, "SimplexShield requires a 4-DOF UrdfKinematics model");
    reset(cfg_.pose_home);
}

void SimplexShield::reset(const JointAngles& q_initial) {
    // CONTRACT
    require_joint_angles(q_initial, "q_initial");
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const Interval& lim = kin_->joint_limit(j);
        q_cmd_[j] = std::clamp(q_initial[j], lim.low, lim.high);
    }
    applied_force_n_ = cfg_.open_force;
    soft_seen_ = false;
    slip_seen_ = false;
    slip_latched_ = false;
    soft_cooldown_remaining_ = 0;
    regrasp_count_ = 0;
    pre_latch_waiting_since_s_.reset();
}

void SimplexShield::update_haptic_belief(double requested_force_n, const HapticSnapshot& haptic,
                                         double now_s) {
    const bool measured = haptic.fresh_valid && haptic.reference_latched;
    const bool holding_intent = (requested_force_n >= cfg_.contact_force - kForceEpsN);
    const bool gripping_now = (applied_force_n_ >= cfg_.contact_force - kForceEpsN) &&
                              (haptic.eps_vis >= cfg_.min_grip_eps);

    bool soft_now = false;
    if (applied_force_n_ > cfg_.soft_probe_max_force + kForceEpsN) {
        soft_cooldown_remaining_ = cfg_.soft_cooldown_ticks;
    } else {
        soft_now = (soft_cooldown_remaining_ == 0) && measured && (applied_force_n_ > 0.0) &&
                   (applied_force_n_ <= cfg_.soft_probe_max_force + kForceEpsN) &&
                   (haptic.eps_vis >= cfg_.soft_eps_threshold);
        if (soft_cooldown_remaining_ > 0) {
            --soft_cooldown_remaining_;
        }
    }
    if (soft_now) {
        soft_seen_ = true;
    }

    const bool in_soft_carry =
        soft_seen_ && (applied_force_n_ > cfg_.soft_probe_max_force + kForceEpsN);
    const bool slipping_now =
        (!in_soft_carry) && measured && gripping_now && (haptic.dy_rel_px > cfg_.slip_threshold);

    if (slipping_now) {
        if (!slip_latched_ && regrasp_count_ < std::numeric_limits<std::uint8_t>::max()) {
            ++regrasp_count_;
        }
        slip_seen_ = true;
    }
    slip_latched_ = holding_intent && (slip_latched_ || slipping_now);

    if (!haptic.reference_latched && requested_force_n > cfg_.contact_force) {
        if (!pre_latch_waiting_since_s_.has_value()) {
            pre_latch_waiting_since_s_ = now_s;
        }
    } else {
        pre_latch_waiting_since_s_.reset();
    }
}

std::pair<double, ShieldRule> SimplexShield::apply_force_rules(double requested_force_n,
                                                               const HapticSnapshot& haptic,
                                                               bool in_carry_zone,
                                                               double now_s) const {
    double f = requested_force_n;
    ShieldRule rule = ShieldRule::kNone;

    if (f > cfg_.max_squeeze_force) {
        f = cfg_.max_squeeze_force;
        rule = ShieldRule::kForceCap;
    }

    const bool pre_latch_expired =
        pre_latch_waiting_since_s_.has_value() &&
        ((now_s - *pre_latch_waiting_since_s_) >= cfg_.pre_latch_timeout);
    if (!haptic.reference_latched && !pre_latch_expired && !in_carry_zone &&
        f > cfg_.contact_force) {
        f = cfg_.contact_force;
        rule = ShieldRule::kPreLatchCap;
    }

    if (slip_latched_ && f < cfg_.regrasp_force) {
        f = cfg_.regrasp_force;
        rule = ShieldRule::kSlipFloor;
    }

    if (soft_seen_ && !slip_seen_ && f > cfg_.soft_carry_force) {
        f = cfg_.soft_carry_force;
        rule = ShieldRule::kSoftOvergrip;
    }

    if (f <= applied_force_n_) {
        return {f, rule};
    }

    const bool carry_out_of_fov = in_carry_zone && haptic.reference_latched && haptic.topic_fresh &&
                                  (applied_force_n_ >= cfg_.contact_force - kForceEpsN);
    if (!haptic.fresh_valid && !carry_out_of_fov) {
        const double allowed = std::max(applied_force_n_, std::min(f, cfg_.contact_force));
        if (allowed < f - kClampEps) {
            f = allowed;
            rule = ShieldRule::kStaleHold;
        }
    }
    return {f, rule};
}

SafeForceCommand SimplexShield::step_force(double requested_force_n, const HapticSnapshot& haptic,
                                           bool in_carry_zone, bool enable_haptic_shield,
                                           double now_s) {
    // CONTRACT
    require_finite(requested_force_n, "requested_force_n");
    require_finite(now_s, "now_s");

    update_haptic_belief(requested_force_n, haptic, now_s);

    SafeForceCommand out;
    out.requested_force_n = requested_force_n;
    out.soft_seen = soft_seen_;
    out.slip_seen = slip_seen_;
    out.slip_latched = slip_latched_;
    out.regrasp_count = regrasp_count_;

    if (!enable_haptic_shield) {
        applied_force_n_ = requested_force_n;
        out.safe_force_n = requested_force_n;
        out.rule = ShieldRule::kNone;
        return out;
    }

    const auto [safe_f, rule] = apply_force_rules(requested_force_n, haptic, in_carry_zone, now_s);
    applied_force_n_ = safe_f;
    out.safe_force_n = safe_f;
    out.rule = rule;
    return out;
}

SafeArmCommand SimplexShield::step_policy_arm(const JointAngles& delta_q_rad,
                                              const JointAngles& max_step_rad,
                                              const JointAngles& q_measured, double period_s) {
    // CONTRACT
    require_joint_angles(delta_q_rad, "delta_q_rad");
    require_joint_angles(max_step_rad, "max_step_rad");
    require_joint_angles(q_measured, "q_measured");
    require_finite(period_s, "period_s");
    invariant(period_s > 0.0, "period_s must be > 0 in step_policy_arm");

    JointAngles q_desired{};
    std::array<bool, kArmDof> per_joint_windup{false, false, false, false};
    for (std::size_t j = 0; j < kArmDof; ++j) {
        invariant(max_step_rad[j] > 0.0, "max_step_rad[j] must be > 0");
        const double step = std::clamp(delta_q_rad[j], -max_step_rad[j], max_step_rad[j]);
        q_desired[j] = q_cmd_[j] + step;
        if (std::abs(q_desired[j] - q_measured[j]) > cfg_.windup_guard + kClampEps) {
            per_joint_windup[j] = true;
        }
    }

    const JointAngles q_prev = q_cmd_;
    const ProjectedArmCommand proj1 =
        kin_->project_arm_command(q_desired, q_prev, q_measured, cfg_.windup_guard,
                                  cfg_.workspace_floor_z, cfg_.floor_near_table_margin);
    q_cmd_ = proj1.q_safe;

    JointAngles dq_applied{};
    JointAngles vel1{};
    JointAngles q_extrap_raw{};
    for (std::size_t j = 0; j < kArmDof; ++j) {
        dq_applied[j] = q_cmd_[j] - q_prev[j];
        vel1[j] = dq_applied[j] / period_s;
        q_extrap_raw[j] = q_cmd_[j] + (kHalfStep * dq_applied[j]);
    }

    const ProjectedArmCommand proj2 =
        kin_->project_arm_command(q_extrap_raw, q_cmd_, q_measured, cfg_.windup_guard,
                                  cfg_.workspace_floor_z, cfg_.floor_near_table_margin);

    SafeArmCommand out;
    out.q_cmd_rad = q_cmd_;
    out.tip_z_m = proj1.tip_z_m;
    out.pad_z_m = kin_->pad_center_pose(q_cmd_).translation().z();
    out.floor_clamped = proj1.floor_clamped;
    out.joint_limit_clamped = proj1.joint_limit_clamped;
    out.windup_clamped = per_joint_windup;
    out.trajectory.push_back(TrajectoryWaypoint{q_cmd_, vel1, period_s});
    out.trajectory.push_back(
        TrajectoryWaypoint{proj2.q_safe, {0.0, 0.0, 0.0, 0.0}, kTwo * period_s});
    return out;
}

SafeArmCommand SimplexShield::command_arm_waypoint(const JointAngles& q_target,
                                                   const JointAngles& q_measured,
                                                   double duration_s) {
    // CONTRACT
    require_joint_angles(q_target, "q_target");
    require_joint_angles(q_measured, "q_measured");
    require_finite(duration_s, "duration_s");
    invariant(duration_s > 0.0, "duration_s must be > 0 in command_arm_waypoint");

    const ProjectedArmCommand proj =
        kin_->project_arm_command(q_target, q_cmd_, q_measured, kFullRangeWindupRad,
                                  cfg_.workspace_floor_z, cfg_.floor_near_table_margin);
    q_cmd_ = proj.q_safe;

    SafeArmCommand out;
    out.q_cmd_rad = q_cmd_;
    out.tip_z_m = proj.tip_z_m;
    out.pad_z_m = kin_->pad_center_pose(q_cmd_).translation().z();
    out.floor_clamped = proj.floor_clamped;
    out.joint_limit_clamped = proj.joint_limit_clamped;
    out.windup_clamped = {false, false, false, false};
    out.trajectory.push_back(TrajectoryWaypoint{q_cmd_, {0.0, 0.0, 0.0, 0.0}, duration_s});
    return out;
}

}  // namespace vh_control::core
