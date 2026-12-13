// =================================================================================================
// FILE: ws/src/vh_control/include/vh_control/core/system_config.hpp
// BIG PICTURE:
//    C++17 "Parse, Don't Validate" loader for `ws/src/vh_vla/config/system_spec.toml`.
//    Guarantees that C++17 nodes (`SimplexExecutorNode`, `ExpertFsm`, `HapticTracker`,
//    `vh_perception`) and Python ML/supervision scripts share ONE physical source of truth with
//    ZERO fallback defaults in C++ code. If any key is missing, mistyped or violates Coulomb slip
//    physics, startup halts before any motor is energized.
// =================================================================================================

#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "vh_control/core/contracts.hpp"

namespace vh_control::core
{

struct PromptRuleSpec
{
    // Immutable routing rule linking a PromptId to its target bin decision logic.
    // BIG PICTURE - Zero string comparisons at runtime: once parsed at startup, the C++17 Expert FSM
    // routes blocks strictly through `target_bin_for(stiffness, mass)`.
    PromptId prompt_id{PromptId::kStiff0};
    SortingAxis axis{SortingAxis::kStiffness};
    std::string special_class_name{};
    BinId special_bin{BinId::kBlue};
    std::string text{};
    BinId target_bin_for(StiffnessClass stiffness, MassClass mass) const;
};

struct SystemConfig
{
    // 1. PHYSICS =================================================================================
    double gravity{0.0};
    double plate_mass{0.0};
    double friction_mu{0.0};
    // 2. FORCES [N] ==============================================================================
    double open_force{0.0};
    double contact_force{0.0};
    double probe_force{0.0};
    double soft_probe_max_force{0.0};
    double soft_carry_force{0.0};
    double regrasp_force{0.0};
    double heavy_carry_force{0.0};
    double max_squeeze_force{0.0};
    // 3. 1 kHz GRIPPER CONTROLLER ================================================================
    double centering_stiffness{0.0};
    double centering_damping{0.0};
    double max_finger_effort{0.0};
    double cmd_timeout{0.0};
    // 4. HAPTICS & VISION ========================================================================
    double soft_eps_threshold{0.0};
    double slip_threshold{0.0};
    double min_grip_eps{0.0};
    int soft_cooldown_ticks{0};
    double metrics_max_age{0.0};
    double max_frame_age{0.0};
    int border_margin{0};
    double min_marker_area{0.0};
    double min_block_area{0.0};
    double min_marker_area_ratio{0.0};
    // 5. CONTROL & KINEMATICS ====================================================================
    double control_rate{0.0};
    double policy_rate{0.0};
    double windup_guard{0.0};
    double workspace_floor_z{0.0};
    double carry_z{0.0};
    double carry_yaw{0.0};
    JointAngles pose_home{0.0, 0.0, 0.0, 0.0};
    FingerPair finger_limits{0.0, 0.0};
    double finger_stop_margin{0.0};
    double finger_still{0.0};
    double arm_still{0.0};
    int finger_still_ticks{0};
    // 6. DATASET INTERVALS & PROMPTS =============================================================
    std::vector<Interval> train_soft{};
    std::vector<Interval> train_stiff{};
    std::vector<Interval> eval_soft{};
    std::vector<Interval> eval_stiff{};
    std::vector<Interval> train_light_mass{};
    std::vector<Interval> train_heavy_mass{};
    std::vector<Interval> eval_light_mass{};
    std::vector<Interval> eval_heavy_mass{};
    std::array<PromptRuleSpec, 4> prompts{};

    // Enforce every cross-field physics, Coulomb friction, stiffness and timing invariant.
    void validate() const;

    // Lookup prompt rule by typed PromptId (O(1) indexed access, zero heap allocation).
    const PromptRuleSpec& prompt_rule(PromptId id) const;

    // Parse and validate from raw TOML text (ideal for fast negative-space unit tests).
    static SystemConfig from_toml_text(std::string_view toml_text);

    // Parse and validate directly from `system_spec.toml` on disk.
    static SystemConfig from_toml_file(const std::filesystem::path& path);
};

}  // namespace vh_control::core