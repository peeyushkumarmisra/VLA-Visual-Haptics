/**
 * system_config.hpp
 * What:  The typed config that C++ nodes read from system_spec.toml. Missing keys have no default.
 * Core:  PromptRuleSpec::target_bin_for, SystemConfig::validate, SystemConfig::prompt_rule,
 *        SystemConfig::from_toml_text
 * Shell: SystemConfig::from_toml_file
 */

#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "vh_control/core/contracts.hpp"

namespace vh_control::core {

/**
 * Links one prompt to its target-bin rule.
 *
 * special_class_name is SOFT or STIFF for kStiffness prompts, LIGHT or HEAVY for kMass prompts.
 */
// TYPED
struct PromptRuleSpec {
    PromptId prompt_id{PromptId::kStiff0};
    SortingAxis axis{SortingAxis::kStiffness};
    std::string special_class_name{};
    BinId special_bin{BinId::kBlue};
    std::string text{};

    /**
     * Purpose:    The one rule for "which bin is correct?".
     * Input:      stiffness StiffnessClass.
     *             mass MassClass.
     * Output:     BinId, special_bin for the special class, the opposite bin for the rest.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError when the property named by axis is kUnknown. The other
     *             property is ignored.
     */
    BinId target_bin_for(StiffnessClass stiffness, MassClass mass) const;
};

/**
 * Every value of system_spec.toml, typed and checked.
 *
 * Units: forces N, masses kg, stiffness N/m, damping N*s/m, lengths m, angles rad, rates Hz,
 * ages and timeouts s, slip_threshold and border_margin px, areas px^2.
 * The zeros are placeholders; the from_toml functions overwrite every field or fail.
 */
// TYPED
struct SystemConfig {
    double gravity{0.0};
    double plate_mass{0.0};
    double friction_mu{0.0};

    double open_force{0.0};
    double contact_force{0.0};
    double probe_force{0.0};
    double soft_probe_max_force{0.0};
    double soft_carry_force{0.0};
    double regrasp_force{0.0};
    double heavy_carry_force{0.0};
    double max_squeeze_force{0.0};

    double centering_stiffness{0.0};
    double centering_damping{0.0};
    double max_finger_effort{0.0};
    double cmd_timeout{0.0};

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

    std::vector<Interval> train_soft{};
    std::vector<Interval> train_stiff{};
    std::vector<Interval> eval_soft{};
    std::vector<Interval> eval_stiff{};
    std::vector<Interval> train_light_mass{};
    std::vector<Interval> train_heavy_mass{};
    std::vector<Interval> eval_light_mass{};
    std::vector<Interval> eval_heavy_mass{};
    std::array<PromptRuleSpec, 4> prompts{};

    /**
     * Purpose:    Rejects a config the robot could not work with: wrong force order, blocks that
     *             slip or hold when they shouldn't, soft and stiff too close, bad timing or
     *             geometry. Friction margins: at probe_force light blocks hold and heavy ones slip
     *             (15 % each), and regrasp_force holds the heaviest block (25 %).
     * Input:      None, uses the fields.
     * Output:     None.
     * Complexity: O(n) time, O(1) memory, n = number of dataset intervals.
     * Hazards:    ContractViolationError on the first broken rule. Fields can be changed later, so
     *             call it again after editing one by hand.
     */
    void validate() const;

    /**
     * Purpose:    Looks up the rule of one prompt without comparing strings.
     * Input:      id PromptId.
     * Output:     const PromptRuleSpec&, owned by this config.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on an invalid id. The reference dies with the config.
     */
    const PromptRuleSpec& prompt_rule(PromptId id) const;

    /**
     * Purpose:    Builds the config from text, so tests can feed in broken versions.
     * Input:      toml_text string_view, content of system_spec.toml.
     * Output:     SystemConfig, checked.
     * Complexity: O(n) time, O(n) memory, n = text length.
     * Hazards:    ContractViolationError on a missing section or key, wrong type or broken rule.
     *             Reads only the TOML features that system_spec.toml uses.
     */
    static SystemConfig from_toml_text(std::string_view toml_text);

    /**
     * Purpose:    Loads the config from disk at startup, before any motor moves.
     * Input:      path, location of system_spec.toml.
     * Output:     SystemConfig, checked.
     * Complexity: O(n) time, O(n) memory, n = file size.
     * Hazards:    ContractViolationError when the file is missing or unreadable, or its content is
     *             invalid.
     */
    static SystemConfig from_toml_file(const std::filesystem::path& path);
};

}  // namespace vh_control::core
