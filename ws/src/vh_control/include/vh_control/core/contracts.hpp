// =================================================================================================
// FILE: ws/src/vh_control/include/vh_control/core/contracts.hpp
// BIG PICTURE:
//   C++17 bedrock of our "Negative Space" and "Parse, Don't Validate" robotics architecture.
//   Notice there is ZERO `rclcpp`, `gz` or dynamic framework header included here!
//
//   What production failures does this header make impossible?
//     1. C `<cassert>` (`assert(...)`) silently compiles to a no-op under `-DCMAKE_BUILD_TYPE=
//        Release` (`-DNDEBUG`). Our `invariant()` function NEVER turns off in Release builds.
//     2. `NaN` or `Inf` sensor glitches cannot silently poison 50 Hz setpoints or 1 kHz efforts
//        because `require_finite()` gates every numeric boundary.
//     3. `enum class ... : std::uint8_t` values match `vh_interfaces` `.msg`/`.srv` wire constants
//        and Python `contracts.py` IntEnums 1-for-1 (enforced by compile-time `static_assert`).
// =================================================================================================

#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace vh_control::core
{

// 1. NEGATIVE-SPACE PRODUCTION ASSERTIONS ========================================================

class ContractViolationError : public std::runtime_error
{
public:
    // Thrown whenever an internal promise, schema rule or physics invariant is broken.
    // BIG PICTURE - Unlike transient external sensor dropouts (which the Simplex Shield absorbs
    // safely), a ContractViolationError means code or configuration entered an IMPOSSIBLE state and
    // must halt immediately rather than driving the manipulator blindly.
    explicit ContractViolationError(const std::string& message): std::runtime_error(message)
    {   }
};

inline void invariant(bool condition, std::string_view message)
{
    // Production assertion that remains active even when compiled with `-O3 -DNDEBUG`.
    if (!condition) 
    {
        throw ContractViolationError("INVARIANT VIOLATED: " + std::string(message));
    }
}

inline double require_finite(double value, std::string_view name)
{
    // Reject NaN / +-Inf at module boundaries before they can propagate into trajectories.
    if (!std::isfinite(value)) 
    {
        throw ContractViolationError(
            "INVARIANT VIOLATED: " + 
            std::string(name) + 
            " must be finite, got non-finite double"
        );
    }
    return value;
}

// 2. FIXED-DIMENSION KINEMATIC & INTERVAL VALUE TYPES ============================================

using JointAngles   = std::array<double, 4>;
using FingerPair    = std::array<double, 2>;

struct Interval
{
    double low{0.0};
    double high{0.0};
};

inline JointAngles require_joint_angles(const JointAngles& q, std::string_view name)
{
    // Validate all 4 revolute joint angles [rad] at once.
    for (std::size_t idx = 0; idx < q.size(); ++idx) 
    {
        require_finite(
            q[idx], 
            std::string(name) + "[" + std::to_string(idx) + "]"
        );
    }
    return q;
}

inline FingerPair require_finger_pair(const FingerPair& fingers, std::string_view name)
{
    // Validate [left, right] prismatic finger positions [m] at once.
    require_finite(fingers[0], std::string(name) + "[0]");
    require_finite(fingers[1], std::string(name) + "[1]");
    return fingers;
}

// 3. STRICT WIRE-ALIGNED DOMAIN ENUMS (1-FOR-1 WITH vh_interfaces & Python contracts.py) =========

enum class ProbeStatus : std::uint8_t
{
    kValid        = 0,    // Both fingertip markers + block inside FOV and unoccluded
    kNotFound     = 1,    // Missing marker(s) or block in cam_side HSV segmentation
    kOccluded     = 2,    // Marker area dropped below min_marker_area_ratio * latched area
    kFovClipped   = 3     // Blob bounding box entered border_margin (prevents fake crop-slip!)
};

enum class StiffnessClass : std::uint8_t
{
    kSoft       = 0,
    kStiff      = 1,
    kUnknown    = 255
};

enum class MassClass : std::uint8_t
{
    kLight      = 0,
    kHeavy      = 1,
    kUnknown    = 255
};

enum class SortingAxis : std::uint8_t
{
    kStiffness    = 0,
    kMass         = 1
    };

enum class BinId : std::uint8_t
{
    kBlue     = 0,
    kRed      = 1,
    kUnknown  = 255
};

inline BinId opposite_bin(BinId bin)
{
    // Deterministic complement bin; refuses to flip an undecided `kUnknown` bin!
    invariant(
        bin == BinId::kBlue || bin == BinId::kRed, 
        "Cannot invert BinId::kUnknown"
    );
    return (bin == BinId::kBlue) ? BinId::kRed : BinId::kBlue;
}

enum class PromptId : std::uint8_t
{
    kStiff0 = 0,
    kStiff1 = 1,
    kMass0  = 2,
    kMass1  = 3
};

enum class ShieldRule : std::uint8_t
{
    kNone         = 0,
    kForceCap     = 1,    // Requested force exceeded max_squeeze_force (7 N)
    kPreLatchCap  = 2,    // Capped at contact_force (0.3 N) until W0 is latched
    kStaleHold    = 3,    // Refused to close further on stale/invalid camera metrics
    kSlipFloor    = 4,    // Raised grip to >= regrasp_force (4.5 N) on Coulomb slip
    kSoftOvergrip = 5     // Capped soft block without slip evidence at 3.0 N (Rule A)
};

enum class ExecutionMode : std::uint8_t
{
    kExpert = 0,
    kPolicy = 1
};

enum class EpisodePhase : std::uint8_t
{
    kIdle       = 0,
    kHoming     = 1,
    kApproach   = 2,
    kPinchProbe = 3,
    kMicroLift  = 4,
    kCarryToBin = 5,
    kRelease    = 6,
    kRetreat    = 7,
    kDone       = 8,
    kFailed     = 9
};
}  // namespace vh_control::core