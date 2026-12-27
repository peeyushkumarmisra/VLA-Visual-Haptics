/**
 * contracts.hpp
 * What:  Shared enums, fixed-size value types and checks that all C++ code relies on.
 * Core:  invariant, require_finite, require_joint_angles, require_finger_pair, opposite_bin
 * Shell: none
 */

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vh_control::core {

/** Compile-time array dimensions verified against params.yaml fixed values at startup. */
inline constexpr std::size_t kArmDof = 4;
inline constexpr std::size_t kFingerDof = 2;
inline constexpr std::size_t kSpatialXyDim = 2;
inline constexpr std::size_t kHsvChannels = 3;
inline constexpr std::size_t kPromptCount = 4;
inline constexpr std::size_t kRetreatRiseSteps = 5;
inline constexpr std::uint8_t kUnknownClassCode = 255;

/** Raised when our own code or params.yaml breaks a rule that must always hold. */
class ContractViolationError : public std::runtime_error {
  public:
    /**
     * Purpose:    Carries the reason for the stop to whoever catches it.
     * Input:      message string, says what went wrong.
     * Output:     ContractViolationError exception object.
     * Complexity: O(n) time, O(n) memory, n = message length.
     * Hazards:    None.
     */
    explicit ContractViolationError(const std::string& message) : std::runtime_error(message) {}
};

/**
 * Purpose:    Stops the program the moment a rule breaks. Release builds remove assert, not this.
 * Input:      condition bool, must be true.
 *             message string_view, says what went wrong.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory when the check passes.
 * Hazards:    ContractViolationError when condition is false. Callers that build strings pay for
 *             that allocation even when the check passes.
 */
inline void invariant(bool condition, std::string_view message) {
    // NEGATIVE SPACE
    if (!condition) {
        std::string full("INVARIANT VIOLATED: ");
        full.append(message);
        throw ContractViolationError(full);
    }
}

/**
 * Purpose:    Keeps NaN and Inf out of commands and config, where they would spread silently.
 * Input:      value double, any unit.
 *             name string_view, label used in the error.
 * Output:     double, same value and unit.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on NaN or Inf.
 */
inline double require_finite(double value, std::string_view name) {
    // CONTRACT
    if (!std::isfinite(value)) {
        std::string msg("INVARIANT VIOLATED: ");
        msg.append(name);
        msg.append(" must be finite, got non-finite double");
        throw ContractViolationError(msg);
    }
    return value;
}

/** Fixed-length stack value types for real-time loops without heap allocation. */
// TYPED
using JointAngles = std::array<double, kArmDof>;
using FingerPair = std::array<double, kFingerDof>;
using PlanarXY = std::array<double, kSpatialXyDim>;
using HsvTriple = std::array<double, kHsvChannels>;
using RiseHeights = std::array<double, kRetreatRiseSteps>;

/** Closed range [low, high]. The unit depends on where it is used. */
// TYPED
struct Interval {
    double low{0.0};
    double high{0.0};
};

/**
 * Purpose:    Checks a whole arm pose before it enters kinematics or trajectory generation.
 * Input:      q (4,) double rad.
 *             name string_view, label used in the error.
 * Output:     (4,) double rad, same values.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on NaN or Inf. Joint limits are not checked here.
 */
inline JointAngles require_joint_angles(const JointAngles& q, std::string_view name) {
    // CONTRACT
    for (std::size_t idx = 0; idx < q.size(); ++idx) {
        std::string label(name);
        label.push_back('[');
        label.append(std::to_string(idx));
        label.push_back(']');
        require_finite(q[idx], label);
    }
    return q;
}

/**
 * Purpose:    Checks both finger positions before they enter tracking or force control.
 * Input:      fingers (2,) double m, left then right.
 *             name string_view, label used in the error.
 * Output:     (2,) double m, same values.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on NaN or Inf. Travel limits are not checked here.
 */
inline FingerPair require_finger_pair(const FingerPair& fingers, std::string_view name) {
    // CONTRACT
    for (std::size_t idx = 0; idx < fingers.size(); ++idx) {
        std::string label(name);
        label.push_back('[');
        label.append(std::to_string(idx));
        label.push_back(']');
        require_finite(fingers[idx], label);
    }
    return fingers;
}

/**
 * Result of measuring one cam_side frame. Same values as ProbeObservation.msg and contracts.py.
 *
 * kValid:      both markers and the block are fully inside the image.
 * kNotFound:   a marker or the block is missing.
 * kOccluded:   a marker shrank below min_marker_area_ratio of its latched area.
 * kFovClipped: a marker or the block touches the image border, which can look like a slip.
 */
// TYPED
enum class ProbeStatus : std::uint8_t { kValid = 0, kNotFound = 1, kOccluded = 2, kFovClipped = 3 };

/** Soft or stiff block. kUnknown means not decided yet. */
// TYPED
enum class StiffnessClass : std::uint8_t { kSoft = 0, kStiff = 1, kUnknown = kUnknownClassCode };

/** Light or heavy block. kUnknown means not decided yet. */
// TYPED
enum class MassClass : std::uint8_t { kLight = 0, kHeavy = 1, kUnknown = kUnknownClassCode };

/** The property a prompt asks the robot to sort by. */
// TYPED
enum class SortingAxis : std::uint8_t { kStiffness = 0, kMass = 1 };

/** Target bin: blue sits at +Y, red at -Y. kUnknown means not decided yet. */
// TYPED
enum class BinId : std::uint8_t { kBlue = 0, kRed = 1, kUnknown = kUnknownClassCode };

/**
 * Purpose:    Picks the bin for blocks outside the prompt's special class.
 * Input:      bin BinId, kBlue or kRed.
 * Output:     BinId, the other bin.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on kUnknown.
 */
[[nodiscard]] inline BinId opposite_bin(BinId bin) {
    // CONTRACT
    invariant(bin == BinId::kBlue || bin == BinId::kRed, "Cannot invert BinId::kUnknown");
    return (bin == BinId::kBlue) ? BinId::kRed : BinId::kBlue;
}

/** ID of each language instruction. Same values as StartEpisode.srv. */
// TYPED
enum class PromptId : std::uint8_t { kStiff0 = 0, kStiff1 = 1, kMass0 = 2, kMass1 = 3 };

/**
 * Which safety-shield rule changed the command. Same values as ExecutorStatus.msg.
 *
 * kNone:         the command passed unchanged.
 * kForceCap:     the force was above max_squeeze_force.
 * kPreLatchCap:  held at contact_force until the start width W0 is latched.
 * kStaleHold:    no further closing on old or invalid camera data.
 * kSlipFloor:    grip raised to at least regrasp_force after a slip.
 * kSoftOvergrip: soft block without a slip, capped at soft_carry_force (Rule A).
 */
// TYPED
enum class ShieldRule : std::uint8_t {
    kNone = 0,
    kForceCap = 1,
    kPreLatchCap = 2,
    kStaleHold = 3,
    kSlipFloor = 4,
    kSoftOvergrip = 5
};

/** Who drives the arm: the scripted expert or the trained policy. */
// TYPED
enum class ExecutionMode : std::uint8_t { kExpert = 0, kPolicy = 1, kDagger = 2 };

/** Steps of one pick-and-place episode. Same values as ExecutorStatus.msg. */
// TYPED
enum class EpisodePhase : std::uint8_t {
    kIdle = 0,
    kHoming = 1,
    kApproach = 2,
    kPinchProbe = 3,
    kMicroLift = 4,
    kCarryToBin = 5,
    kRelease = 6,
    kRetreat = 7,
    kDone = 8,
    kFailed = 9
};

}  // namespace vh_control::core
