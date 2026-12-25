/**
 * haptic_tracker.hpp
 * What:  Pure C++17 stamp-causal W0 reference latch, visual strain eps_vis and slip dy_rel tracker.
 * Core:  every function and method
 * Shell: none
 */

#pragma once

#include <optional>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/system_config.hpp"

namespace vh_control::core {

/** Sans-I/O mirror of ProbeObservation.msg; stamp_s is monotonic sim time in seconds. */
// TYPED
struct RawProbeSample {
    double stamp_s{0.0};
    ProbeStatus status{ProbeStatus::kNotFound};
    double d_px{0.0};
    double fingers_cy_px{0.0};
    double block_cy_px{0.0};
    double left_marker_area_px{0.0};
    double right_marker_area_px{0.0};
    double block_area_px{0.0};
};

/** Baseline pixel geometry captured once at settled gentle contact (contact_force). */
// TYPED
struct LatchedReference {
    double stamp_s{0.0};
    double w0_px{0.0};
    double dy0_px{0.0};
    double left_marker_area_px{0.0};
    double right_marker_area_px{0.0};
};

/** Complete optical-haptic state evaluated at control timestamp now_s. */
// TYPED
struct HapticSnapshot {
    bool has_observation{false};
    ProbeStatus effective_status{ProbeStatus::kNotFound};
    double age_s{0.0};
    bool topic_fresh{false};
    bool fresh_valid{false};
    bool is_settled{false};
    bool reference_latched{false};
    double d_px{0.0};
    double w0_px{0.0};
    double eps_vis{0.0};
    double dy_rel_px{0.0};
    bool grip_lost{false};
};

/** Stamp-deterministic haptic state tracker with causal W0 latching and occlusion checks. */
class HapticTracker {
  public:
    /**
     * Purpose:    Stores validated config thresholds from params.yaml for all haptic checks.
     * Input:      config SystemConfig.
     * Output:     HapticTracker object in reset state.
     * Complexity: O(n) time, O(n) memory, n = config interval count.
     * Hazards:    ContractViolationError if config fails validate().
     */
    explicit HapticTracker(SystemConfig config);

    /**
     * Purpose:    Clears stillness history, latest observation and latched W0 between episodes.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void reset();

    /**
     * Purpose:    Drops only the latched (W0, dy0) baseline before a re-grasp attempt.
     * Input:      None.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void clear_reference();

    /**
     * Purpose:    Ingests a joint-state sample and advances stillness only on strictly newer
     *             timestamps while squeeze force is positive and both fingers clear the stops.
     * Input:      joint_stamp_s double s, monotonic sim stamp.
     *             q_measured (4,) double rad.
     *             fingers_m (2,) double m, left then right.
     *             applied_force_n double N, current safe squeeze command.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on any non-finite input. Duplicate or older stamps are
     *             ignored so they cannot artificially inflate stillness ticks.
     */
    void update_kinematics(double joint_stamp_s, const JointAngles& q_measured,
                           const FingerPair& fingers_m, double applied_force_n);

    /**
     * Purpose:    Stores the latest stateless camera measurement and optionally latches W0 if
     *             kinematics are settled and sample.stamp_s >= settled_since_s.
     * Input:      sample RawProbeSample.
     *             allow_auto_latch bool, true to latch immediately when causal criteria hold.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on any non-finite field in sample.
     */
    void update_observation(const RawProbeSample& sample, bool allow_auto_latch = true);

    /**
     * Purpose:    Attempts to latch (W0, dy0) on the stored observation if still fresh at now_s.
     * Input:      now_s double s, current control clock.
     * Output:     bool, true if a reference is latched on return.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on non-finite now_s.
     */
    [[nodiscard]] bool try_latch(double now_s);

    /**
     * Purpose:    Computes freshness, partial-occlusion promotion, visual strain eps_vis and
     *             relative gravitational slip dy_rel_px at control timestamp now_s.
     * Input:      now_s double s, current control clock.
     * Output:     HapticSnapshot.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on non-finite now_s.
     */
    [[nodiscard]] HapticSnapshot evaluate(double now_s) const;

    /**
     * Purpose:    Detects an empty squeeze where both fingers sit against the closed stop.
     * Input:      fingers_m (2,) double m.
     *             applied_force_n double N.
     * Output:     bool, true when squeezing positively with both fingers at the closed stop.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on non-finite inputs.
     */
    [[nodiscard]] bool is_grip_lost(const FingerPair& fingers_m, double applied_force_n) const;

    /**
     * Purpose:    Reports whether fingers and arm have settled clear of mechanical stops.
     * Input:      None.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool is_settled() const noexcept { return settled_since_s_.has_value(); }

    /**
     * Purpose:    Reports whether the baseline (W0, dy0) reference has been latched.
     * Input:      None.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool reference_latched() const noexcept { return reference_.has_value(); }

    /**
     * Purpose:    Exposes the latched baseline geometry for telemetry and unit tests.
     * Input:      None.
     * Output:     const optional<LatchedReference>&, owned by this tracker.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Reference dies with this object.
     */
    [[nodiscard]] const std::optional<LatchedReference>& reference() const noexcept {
        return reference_;
    }

    /**
     * Purpose:    Returns consecutive distinct stationary joint-state ticks counted so far.
     * Input:      None.
     * Output:     int, tick count.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] int still_ticks() const noexcept { return still_ticks_; }

  private:
    /**
     * Purpose:    Checks that both fingers sit strictly inside [low + margin, high - margin].
     * Input:      fingers_m (2,) double m.
     * Output:     bool.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool fingers_clear_of_stops(const FingerPair& fingers_m) const;

    /**
     * Purpose:    Checks causal timestamp, ProbeStatus::kValid, width and blob areas for latching.
     * Input:      sample RawProbeSample.
     * Output:     bool, true when sample may define (W0, dy0).
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool can_latch_sample(const RawProbeSample& sample) const;

    /**
     * Purpose:    Records (W0, dy0) and marker areas from a validated sample.
     * Input:      sample RawProbeSample.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    Caller must ensure can_latch_sample(sample) is true.
     */
    void latch_from_sample(const RawProbeSample& sample);

    SystemConfig cfg_;

    std::optional<double> last_joint_stamp_s_;
    JointAngles last_q_{0.0, 0.0, 0.0, 0.0};
    FingerPair last_fingers_{0.0, 0.0};
    bool fingers_clear_{false};
    double last_applied_force_n_{0.0};
    int still_ticks_{0};
    std::optional<double> settled_since_s_;

    std::optional<RawProbeSample> latest_sample_;
    std::optional<LatchedReference> reference_;
};

}  // namespace vh_control::core
