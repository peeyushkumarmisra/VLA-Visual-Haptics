/**
 * system_config.hpp
 * What:  Typed C++17 config loaded from root params.yaml (tunable and fixed blocks, zero defaults).
 * Core:  PromptRuleSpec::target_bin_for, SystemConfig::validate, SystemConfig::prompt_rule,
 *        SystemConfig::from_yaml_text
 * Shell: SystemConfig::from_yaml_file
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
    SortingAxis axis{SortingAxis::kStiffness};
    std::string special_class_name;
    BinId special_bin{BinId::kBlue};

    /**
     * Purpose:    The one rule for "which bin is correct?".
     * Input:      stiffness StiffnessClass, kSoft or kStiff.
     *             mass MassClass, kLight or kHeavy.
     * Output:     BinId, special_bin for the special class, the opposite bin for the rest.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError when the property named by axis is kUnknown.
     */
    [[nodiscard]] BinId target_bin_for(StiffnessClass stiffness, MassClass mass) const;
};

/** Tunable damped-least-squares inverse-kinematics settings from params.yaml. */
// TYPED
struct IkSpec {
    double damping_lambda{0.0};
    double max_step{0.0};
    double pos_tol{0.0};
    double rot_tol{0.0};
    int max_iters{0};
    double pos_weight{0.0};
    double rot_weight{0.0};
};

/** Tunable motion timings and fixed arena geometry for ExpertFsm and SimplexExecutorNode. */
// TYPED
struct ExpertSpec {
    double motion_time_scale{0.0};
    double expert_joint_tol{0.0};
    int min_eps_samples{0};
    double home_duration{0.0};
    double pregrasp_duration{0.0};
    double grasp_duration{0.0};
    double regrasp_descend_duration{0.0};
    double micro_lift_duration{0.0};
    double carry_raise_duration{0.0};
    double swing_to_bin_duration{0.0};
    double lower_into_bin_duration{0.0};
    double rise_step_duration{0.0};
    double retreat_duration{0.0};
    double fail_home_duration{0.0};
    double settle_probe_wait{0.0};
    double open_wait{0.0};
    double lift_hold_wait{0.0};
    double carry_settle_wait{0.0};
    double release_wait{0.0};
    double latch_min_dwell{0.0};
    double stiffness_min_window{0.0};
    double arm_relax_extra_wait{0.0};
    double arm_timeout_scale{0.0};
    double arm_timeout_offset{0.0};
    double grip_step_timeout{0.0};
    double wait_timeout_offset{0.0};
    double probe_timeout_base{0.0};
    double max_policy_step{0.0};
    int max_policy_steps{0};
    double policy_action_timeout{0.0};
    double policy_home_time{0.0};
    double policy_done_tol{0.0};
    double policy_route_yaw_fraction{0.0};
    double policy_center_yaw_scale{0.0};
    int policy_retreat_rise_idx{0};
    double home_jitter_max{0.0};
    double disturb_approach_max{0.0};
    double disturb_grasp_max{0.0};
    double disturb_carry_max{0.0};
    double disturb_settle_time{0.0};
    double disturb_rise_fraction{0.0};
    double path_sample_time{0.0};
    int max_regrasps{0};
    int max_fsm_transitions_per_tick{0};
    int retreat_rise_steps{0};
    double grasp_pitch{0.0};
    PlanarXY pedestal_xy{0.0, 0.0};
    PlanarXY blue_bin_xy{0.0, 0.0};
    PlanarXY red_bin_xy{0.0, 0.0};
    double pregrasp_z{0.0};
    double grasp_z{0.0};
    double lift_z{0.0};
    double carry_waypoint_z{0.0};
    double retreat_high_z{0.0};
    double place_high_z{0.0};
    double place_low_z{0.0};
    RiseHeights retreat_rise_z{0.0, 0.0, 0.0, 0.0, 0.0};
};

/** Tunable HSV/sync settings and fixed 224x224 canvas sizes for dual_cam_perception_node. */
// TYPED
struct PerceptionSpec {
    double sync_slop{0.0};
    int sync_queue_size{0};
    int qos_depth{0};
    int error_throttle_ms{0};
    HsvTriple marker_hsv_lower{0.0, 0.0, 0.0};
    HsvTriple marker_hsv_upper{0.0, 0.0, 0.0};
    HsvTriple block_hsv_lower{0.0, 0.0, 0.0};
    HsvTriple block_hsv_upper{0.0, 0.0, 0.0};
    int tile_width{0};
    int tile_height{0};
    int min_border_margin{0};
    int hsv_channels{0};
};

/**
 * Every C++-relevant tunable and fixed value of params.yaml, typed and checked.
 *
 * Units: forces N, masses kg, stiffness N/m, damping N*s/m, lengths m, angles rad, rates Hz,
 * ages and timeouts s, slip_threshold and border_margin px, areas px^2.
 * The zeros are placeholders; from_yaml_text and from_yaml_file overwrite every field or fail.
 */
// TYPED
struct SystemConfig {
    double gravity{0.0};
    double plate_mass{0.0};
    double friction_mu{0.0};
    int contact_faces{0};
    int arm_dof{0};
    int finger_dof{0};
    int spatial_xy_dim{0};
    double light_hold_margin{0.0};
    double heavy_slip_margin{0.0};
    double regrasp_hold_margin{0.0};
    double stiffness_separation{0.0};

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
    double joint_limit_margin{0.0};
    double workspace_floor_z{0.0};
    double floor_near_table_margin{0.0};
    double path_windup_guard{0.0};
    double carry_z{0.0};
    double carry_yaw{0.0};
    JointAngles pose_home{0.0, 0.0, 0.0, 0.0};
    FingerPair finger_limits{0.0, 0.0};
    double finger_stop_margin{0.0};
    double closed_stop_grip_lost_margin{0.0};
    double min_reference_width{0.0};
    double finger_still{0.0};
    double arm_still{0.0};
    int finger_still_ticks{0};
    double pre_latch_timeout{0.0};

    std::vector<Interval> train_soft;
    std::vector<Interval> train_stiff;
    std::vector<Interval> eval_soft;
    std::vector<Interval> eval_stiff;
    std::vector<Interval> train_light_mass;
    std::vector<Interval> train_heavy_mass;
    std::vector<Interval> eval_light_mass;
    std::vector<Interval> eval_heavy_mass;
    std::array<PromptRuleSpec, kPromptCount> prompts{};

    IkSpec ik{};
    ExpertSpec expert{};
    PerceptionSpec perception{};

    /**
     * Purpose:    Rejects any tunable or fixed combination the robot could not work with: wrong
     *             force order, blocks that slip or hold when they should not, soft and stiff too
     *             close, bad timing, bad geometry or compile-time DOF mismatch.
     * Input:      None, uses the fields.
     * Output:     None.
     * Complexity: O(n) time, O(1) memory, n = number of dataset intervals.
     * Hazards:    ContractViolationError on the first broken rule. Call again after mutating a
     *             field by hand in tests.
     */
    void validate() const;

    /**
     * Purpose:    Looks up the rule of one prompt without comparing strings.
     * Input:      id PromptId.
     * Output:     const PromptRuleSpec&, owned by this config.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError on an invalid id. The reference dies with the config.
     */
    [[nodiscard]] const PromptRuleSpec& prompt_rule(PromptId id) const;

    /**
     * Purpose:    Builds and checks SystemConfig from raw params.yaml text for negative-space
     *             unit tests and file loading.
     * Input:      yaml_text string_view, content of params.yaml.
     * Output:     SystemConfig, checked.
     * Complexity: O(n) time, O(n) memory, n = text length.
     * Hazards:    ContractViolationError on a missing key, duplicate key, wrong type or broken
     *             physical rule.
     */
    [[nodiscard]] static SystemConfig from_yaml_text(std::string_view yaml_text);

    /**
     * Purpose:    Loads params.yaml from disk at startup, before any motor moves.
     * Input:      path, location of params.yaml.
     * Output:     SystemConfig, checked.
     * Complexity: O(n) time, O(n) memory, n = file size.
     * Hazards:    ContractViolationError when the file is missing, unreadable or invalid.
     */
    [[nodiscard]] static SystemConfig from_yaml_file(const std::filesystem::path& path);
};

}  // namespace vh_control::core
