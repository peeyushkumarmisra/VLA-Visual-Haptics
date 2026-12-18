/**
 * gripper_law.hpp
 * What:  Pure 1 kHz differential-centering and fail-safe watchdog law for the gripper fingers.
 * Core:  compute_gripper_efforts
 * Shell: None (header-only pure function shared by GripperCenteringController and tests).
 */

#pragma once

#include <algorithm>
#include <cmath>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/system_config.hpp"

namespace vh_control::core {

constexpr double kGripperModeHalfScale = 0.5;
constexpr double kGripperClockJitterTolS = -1.0e-6;

/** Commanded squeeze force, left/right finger efforts and watchdog state for one 1 kHz tick. */
// TYPED
struct FingerEffortCommand {
    double effective_squeeze_n{0.0};
    double left_effort_n{0.0};
    double right_effort_n{0.0};
    bool watchdog_tripped{false};
};

/**
 * Purpose:    Computes symmetric squeeze plus differential lateral-centering efforts while
 *             conserving u_L + u_R = -2*F, disabling lateral PD while opening and opening the
 *             fingers automatically whenever the command is missing, stale or non-finite.
 * Input:      cfg SystemConfig with centering PD gains, effort caps and watchdog timeout.
 *             has_command bool, false before the first squeeze command arrives.
 *             raw_squeeze_cmd_n double, requested inward squeeze force in N.
 *             cmd_age_s double, elapsed time since the latest command in s.
 *             left_pos_m/right_pos_m double, measured outward prismatic finger positions in m.
 *             left_vel_mps/right_vel_mps double, measured finger velocities in m/s.
 * Output:     FingerEffortCommand with clamped efforts in [-max_finger_effort, max_finger_effort].
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError when any measured finger state is NaN or Inf.
 */
[[nodiscard]] inline FingerEffortCommand compute_gripper_efforts(
    const SystemConfig& cfg, bool has_command, double raw_squeeze_cmd_n, double cmd_age_s,
    double left_pos_m, double right_pos_m, double left_vel_mps, double right_vel_mps) {
    // NEGATIVE SPACE
    require_finite(left_pos_m, "left_pos_m");
    require_finite(right_pos_m, "right_pos_m");
    require_finite(left_vel_mps, "left_vel_mps");
    require_finite(right_vel_mps, "right_vel_mps");

    FingerEffortCommand out;
    // NEGATIVE SPACE
    const bool stale_or_invalid =
        (!has_command) || (!std::isfinite(raw_squeeze_cmd_n)) || (!std::isfinite(cmd_age_s)) ||
        (cmd_age_s < kGripperClockJitterTolS) || (cmd_age_s > cfg.cmd_timeout);

    if (stale_or_invalid) {
        out.watchdog_tripped = true;
        out.effective_squeeze_n = cfg.open_force;
    } else {
        out.effective_squeeze_n =
            std::clamp(raw_squeeze_cmd_n, -cfg.max_squeeze_force, cfg.max_squeeze_force);
    }

    // CONTRACT
    const double lateral_offset_m = kGripperModeHalfScale * (left_pos_m - right_pos_m);
    const double lateral_rate_mps = kGripperModeHalfScale * (left_vel_mps - right_vel_mps);
    const double centering_n = (out.effective_squeeze_n > 0.0)
                                   ? ((cfg.centering_stiffness * lateral_offset_m) +
                                      (cfg.centering_damping * lateral_rate_mps))
                                   : 0.0;

    out.left_effort_n = std::clamp(-out.effective_squeeze_n - centering_n, -cfg.max_finger_effort,
                                   cfg.max_finger_effort);
    out.right_effort_n = std::clamp(-out.effective_squeeze_n + centering_n, -cfg.max_finger_effort,
                                    cfg.max_finger_effort);
    return out;
}

}  // namespace vh_control::core
