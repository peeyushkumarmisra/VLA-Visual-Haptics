/**
 * haptic_tracker.cpp
 * What:  Implements causal W0 reference latching, post-latch partial-occlusion promotion,
 *        FOV-clip filtering, visual strain eps_vis and relative gravitational slip dy_rel_px.
 * Core:  every function and method
 * Shell: none
 */

#include "vh_control/core/haptic_tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

namespace vh_control::core {
namespace {

constexpr double kStampEpsS = 1.0e-9;

/**
 * Purpose:    Rejects NaN and Inf across all numeric fields of an incoming camera observation.
 * Input:      sample RawProbeSample.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on any non-finite field.
 */
void validate_probe_sample(const RawProbeSample& sample) {
    // CONTRACT
    require_finite(sample.stamp_s, "sample.stamp_s");
    require_finite(sample.d_px, "sample.d_px");
    require_finite(sample.fingers_cy_px, "sample.fingers_cy_px");
    require_finite(sample.block_cy_px, "sample.block_cy_px");
    require_finite(sample.left_marker_area_px, "sample.left_marker_area_px");
    require_finite(sample.right_marker_area_px, "sample.right_marker_area_px");
    require_finite(sample.block_area_px, "sample.block_area_px");
}

}  // namespace

HapticTracker::HapticTracker(SystemConfig config) : cfg_(std::move(config)) { cfg_.validate(); }

void HapticTracker::reset() {
    last_joint_stamp_s_.reset();
    last_q_ = {0.0, 0.0, 0.0, 0.0};
    last_fingers_ = {0.0, 0.0};
    fingers_clear_ = false;
    last_applied_force_n_ = 0.0;
    still_ticks_ = 0;
    settled_since_s_.reset();
    latest_sample_.reset();
    reference_.reset();
}

void HapticTracker::clear_reference() { reference_.reset(); }

bool HapticTracker::fingers_clear_of_stops(const FingerPair& fingers_m) const {
    const double low_safe = cfg_.finger_limits[0] + cfg_.finger_stop_margin;
    const double high_safe = cfg_.finger_limits[1] - cfg_.finger_stop_margin;
    return (fingers_m[0] > low_safe && fingers_m[0] < high_safe) &&
           (fingers_m[1] > low_safe && fingers_m[1] < high_safe);
}

void HapticTracker::update_kinematics(double joint_stamp_s, const JointAngles& q_measured,
                                      const FingerPair& fingers_m, double applied_force_n) {
    // CONTRACT
    require_finite(joint_stamp_s, "joint_stamp_s");
    require_joint_angles(q_measured, "q_measured");
    require_finger_pair(fingers_m, "fingers_m");
    require_finite(applied_force_n, "applied_force_n");

    last_applied_force_n_ = applied_force_n;
    fingers_clear_ = fingers_clear_of_stops(fingers_m);

    if (applied_force_n <= 0.0 || !fingers_clear_) {
        still_ticks_ = 0;
        settled_since_s_.reset();
        if (!last_joint_stamp_s_.has_value() || joint_stamp_s > *last_joint_stamp_s_) {
            last_joint_stamp_s_ = joint_stamp_s;
            last_q_ = q_measured;
            last_fingers_ = fingers_m;
        }
        return;
    }

    if (!last_joint_stamp_s_.has_value()) {
        last_joint_stamp_s_ = joint_stamp_s;
        last_q_ = q_measured;
        last_fingers_ = fingers_m;
        still_ticks_ = 0;
        settled_since_s_.reset();
        return;
    }

    if (joint_stamp_s <= *last_joint_stamp_s_) {
        return;
    }

    const double df_max = std::max(std::abs(fingers_m[0] - last_fingers_[0]),
                                   std::abs(fingers_m[1] - last_fingers_[1]));
    double dq_max = 0.0;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        dq_max = std::max(dq_max, std::abs(q_measured[j] - last_q_[j]));
    }

    last_joint_stamp_s_ = joint_stamp_s;
    last_q_ = q_measured;
    last_fingers_ = fingers_m;

    if (df_max < cfg_.finger_still && dq_max < cfg_.arm_still) {
        ++still_ticks_;
        if (still_ticks_ >= cfg_.finger_still_ticks && !settled_since_s_.has_value()) {
            settled_since_s_ = joint_stamp_s;
        }
    } else {
        still_ticks_ = 0;
        settled_since_s_.reset();
    }
}

bool HapticTracker::can_latch_sample(const RawProbeSample& sample) const {
    if (!settled_since_s_.has_value() || !fingers_clear_ || last_applied_force_n_ <= 0.0) {
        return false;
    }
    if (sample.stamp_s < *settled_since_s_ - kStampEpsS) {
        return false;
    }
    if (sample.status != ProbeStatus::kValid || sample.d_px <= cfg_.min_reference_width) {
        return false;
    }
    if (sample.left_marker_area_px < cfg_.min_marker_area ||
        sample.right_marker_area_px < cfg_.min_marker_area ||
        sample.block_area_px < cfg_.min_block_area) {
        return false;
    }
    return true;
}

void HapticTracker::latch_from_sample(const RawProbeSample& sample) {
    LatchedReference ref;
    ref.stamp_s = sample.stamp_s;
    ref.w0_px = sample.d_px;
    ref.dy0_px = sample.block_cy_px - sample.fingers_cy_px;
    ref.left_marker_area_px = sample.left_marker_area_px;
    ref.right_marker_area_px = sample.right_marker_area_px;
    reference_ = ref;
}

void HapticTracker::update_observation(const RawProbeSample& sample, bool allow_auto_latch) {
    validate_probe_sample(sample);
    latest_sample_ = sample;

    if (allow_auto_latch && !reference_.has_value() && can_latch_sample(sample)) {
        latch_from_sample(sample);
    }
}

bool HapticTracker::try_latch(double now_s) {
    // CONTRACT
    require_finite(now_s, "now_s");
    if (reference_.has_value()) {
        return true;
    }
    if (!latest_sample_.has_value()) {
        return false;
    }
    const double age_s = now_s - latest_sample_->stamp_s;
    if (age_s < -kStampEpsS || age_s > cfg_.metrics_max_age) {
        return false;
    }
    if (!can_latch_sample(*latest_sample_)) {
        return false;
    }
    latch_from_sample(*latest_sample_);
    return true;
}

HapticSnapshot HapticTracker::evaluate(double now_s) const {
    // CONTRACT
    require_finite(now_s, "now_s");
    HapticSnapshot snap;
    snap.is_settled = settled_since_s_.has_value();
    snap.reference_latched = reference_.has_value();
    snap.grip_lost =
        last_joint_stamp_s_.has_value() && is_grip_lost(last_fingers_, last_applied_force_n_);
    if (reference_.has_value()) {
        snap.w0_px = reference_->w0_px;
    }

    if (!latest_sample_.has_value()) {
        snap.age_s = std::numeric_limits<double>::infinity();
        return snap;
    }

    snap.has_observation = true;
    snap.d_px = latest_sample_->d_px;
    snap.age_s = std::max(0.0, now_s - latest_sample_->stamp_s);
    snap.topic_fresh =
        (now_s + kStampEpsS >= latest_sample_->stamp_s) && (snap.age_s <= cfg_.metrics_max_age);
    snap.effective_status = latest_sample_->status;

    if (snap.effective_status == ProbeStatus::kValid) {
        if (latest_sample_->left_marker_area_px < cfg_.min_marker_area ||
            latest_sample_->right_marker_area_px < cfg_.min_marker_area ||
            latest_sample_->block_area_px < cfg_.min_block_area) {
            snap.effective_status = ProbeStatus::kNotFound;
        } else if (reference_.has_value()) {
            const double min_left = cfg_.min_marker_area_ratio * reference_->left_marker_area_px;
            const double min_right = cfg_.min_marker_area_ratio * reference_->right_marker_area_px;
            if (latest_sample_->left_marker_area_px < min_left ||
                latest_sample_->right_marker_area_px < min_right) {
                snap.effective_status = ProbeStatus::kOccluded;
            }
        }
    }

    snap.fresh_valid = snap.topic_fresh && (snap.effective_status == ProbeStatus::kValid);

    if (reference_.has_value() && snap.effective_status == ProbeStatus::kValid) {
        snap.eps_vis = (reference_->w0_px - latest_sample_->d_px) / reference_->w0_px;
        snap.dy_rel_px =
            (latest_sample_->block_cy_px - latest_sample_->fingers_cy_px) - reference_->dy0_px;
    }
    return snap;
}

bool HapticTracker::is_grip_lost(const FingerPair& fingers_m, double applied_force_n) const {
    // CONTRACT
    require_finger_pair(fingers_m, "fingers_m");
    require_finite(applied_force_n, "applied_force_n");
    const double closed_threshold = cfg_.finger_limits[0] + cfg_.closed_stop_grip_lost_margin;
    return (applied_force_n > 0.0) && (fingers_m[0] <= closed_threshold) &&
           (fingers_m[1] <= closed_threshold);
}

}  // namespace vh_control::core
