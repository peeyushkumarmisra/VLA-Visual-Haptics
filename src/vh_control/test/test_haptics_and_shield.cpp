/**
 * test_haptics_and_shield.cpp
 * What:  Verifies stamp-causal W0 latching, occlusion/FOV-clip filtering, all 5 force-shield
 *        rules and F5/F6/F7 trajectory projection on the real URDF and params.yaml.
 * Core:  make_valid_sample, settle_tracker_at_contact
 * Shell: all tests, they read the expanded URDF and params.yaml
 */

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/simplex_shield.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace {

using vh_control::core::ContractViolationError;
using vh_control::core::FingerPair;
using vh_control::core::HapticTracker;
using vh_control::core::IkOptions;
using vh_control::core::JointAngles;
using vh_control::core::ProbeStatus;
using vh_control::core::RawProbeSample;
using vh_control::core::ShieldRule;
using vh_control::core::SimplexShield;
using vh_control::core::SystemConfig;
using vh_control::core::UrdfKinematics;

#ifndef VH_TEST_URDF_PATH
#error "VH_TEST_URDF_PATH must be defined by CMakeLists.txt"
#endif

#ifndef VH_PARAMS_YAML_PATH
#error "VH_PARAMS_YAML_PATH must be defined by CMakeLists.txt"
#endif

constexpr double kTightTol = 1.0e-9;
constexpr double kBaselineWidthPx = 100.0;
constexpr double kPreSettleWidthPx = 104.0;
constexpr double kSoftWidthPx = 89.0;
constexpr double kSoftHeavyWidthPx = 90.0;
constexpr double kCompressedWidthPx = 88.0;
constexpr double kHighForceWidthPx = 88.2;
constexpr double kRegraspWidthPx = 84.0;
constexpr double kCarryWidthPx = 98.0;
constexpr double kOccludedWidthPx = 75.0;
constexpr double kFingersCyPx = 60.0;
constexpr double kBaseBlockCyPx = 64.0;
constexpr double kSlippedBlockCyPx = 72.0;
constexpr double kHeavySlipBlockCyPx = 73.0;
constexpr double kMinorShiftBlockCyPx = 66.0;
constexpr double kClippedBlockCyPx = 95.0;
constexpr double kExpectedDy0Px = 4.0;
constexpr double kExpectedEpsCompressed = 0.12;
constexpr double kExpectedDySlipPx = 8.0;
constexpr double kLeftMarkerAreaPx = 45.0;
constexpr double kRightMarkerAreaPx = 44.0;
constexpr double kOccludedMarkerAreaPx = 20.0;
constexpr double kBlockAreaPx = 900.0;

constexpr double kClearFingerPosM = 0.004;
constexpr double kOpenFingerPosM = 0.005;
constexpr double kClosedStopTouchM = -0.0105;
constexpr double kGripLostLeftM = -0.0108;
constexpr double kGripLostRightM = -0.0109;
constexpr double kHalfOpenFingerM = 0.0020;

constexpr double kOverMaxForceN = 9.5;
constexpr double kHalfTickScale = 0.5;
constexpr double kTwo = 2.0;
constexpr double kFour = 4.0;
constexpr double kFive = 5.0;
constexpr double kStartT1S = 1.0;
constexpr double kStartT2S = 2.0;
constexpr double kEarlySampleTS = 0.50;
constexpr double kEarlyEvalTS = 0.52;
constexpr double kStopTestStartS = 0.20;
constexpr double kStaleOffsetS = 0.22;
constexpr double kFarFutureS = 2.0;
constexpr double kDiveYawStepRad = 0.10;
constexpr double kDiveShoulderStepRad = 0.25;
constexpr double kLaggingYawOffsetRad = 0.40;
constexpr double kPolicyYawStepRad = 0.20;
constexpr std::size_t kSplinePointCount = 2;

constexpr JointAngles kTestGraspPose{0.0, 0.352, 1.237, -1.489};

/**
 * Purpose:    Builds a clean ProbeStatus::kValid sample with configurable gap and block height.
 * Input:      stamp_s double s, d_px double px, block_cy_px double px.
 * Output:     RawProbeSample.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
RawProbeSample make_valid_sample(double stamp_s, double d_px, double block_cy_px = kBaseBlockCyPx) {
    RawProbeSample s;
    s.stamp_s = stamp_s;
    s.status = ProbeStatus::kValid;
    s.d_px = d_px;
    s.fingers_cy_px = kFingersCyPx;
    s.block_cy_px = block_cy_px;
    s.left_marker_area_px = kLeftMarkerAreaPx;
    s.right_marker_area_px = kRightMarkerAreaPx;
    s.block_area_px = kBlockAreaPx;
    return s;
}

/**
 * Purpose:    Drives HapticTracker through finger_still_ticks distinct stationary stamps at
 *             contact_force so it settles deterministically.
 * Input:      tracker HapticTracker&, cfg SystemConfig, q_grasp JointAngles rad, t_start_s s.
 * Output:     double s, timestamp at which settled_since_s becomes active.
 * Complexity: O(k) time, O(1) memory, k = finger_still_ticks.
 * Hazards:    None.
 */
double settle_tracker_at_contact(HapticTracker& tracker, const SystemConfig& cfg,
                                 const JointAngles& q_grasp, double t_start_s) {
    const double dt_s = 1.0 / cfg.control_rate;
    const FingerPair clear_fingers{kClearFingerPosM, kClearFingerPosM};
    double last_t = t_start_s;
    for (int k = 0; k <= cfg.finger_still_ticks; ++k) {
        last_t = t_start_s + (dt_s * static_cast<double>(k));
        tracker.update_kinematics(last_t, q_grasp, clear_fingers, cfg.contact_force);
    }
    return last_t;
}

/**
 * Purpose:    Feeds a sequence of joint stamps that must never settle or latch W0.
 * Input:      tracker HapticTracker&, cfg SystemConfig, start_s double s, fingers FingerPair m,
 *             applied_force_n double N.
 * Output:     None.
 * Complexity: O(k) time, O(1) memory, k = finger_still_ticks.
 * Hazards:    None.
 */
void verify_never_latches_sequence(HapticTracker& tracker, const SystemConfig& cfg, double start_s,
                                   const FingerPair& fingers, double applied_force_n) {
    const double dt_s = 1.0 / cfg.control_rate;
    for (int k = 0; k <= cfg.finger_still_ticks + 1; ++k) {
        tracker.update_kinematics(start_s + (dt_s * static_cast<double>(k)), kTestGraspPose,
                                  fingers, applied_force_n);
    }
    tracker.update_observation(make_valid_sample(start_s + (kFive * dt_s), kBaselineWidthPx));
    EXPECT_FALSE(tracker.is_settled());
    EXPECT_FALSE(tracker.reference_latched());
}

/**
 * Purpose:    Proves that after squeezing above soft_probe_max_force, lagging strain frames are
 *             ignored for soft_cooldown_ticks so stiff blocks are never misclassified as soft.
 * Input:      cfg SystemConfig, kin UrdfKinematics, tracker HapticTracker&, shield SimplexShield&.
 * Output:     None.
 * Complexity: O(k) time, O(1) memory, k = soft_cooldown_ticks.
 * Hazards:    None.
 */
void verify_stiff_high_force_cooldown(const SystemConfig& cfg, HapticTracker& tracker,
                                      SimplexShield& shield) {
    const double dt_s = 1.0 / cfg.control_rate;
    tracker.reset();
    shield.reset(kTestGraspPose);
    const double settled_t = settle_tracker_at_contact(tracker, cfg, kTestGraspPose, kStartT2S);
    tracker.update_observation(make_valid_sample(settled_t + dt_s, kBaselineWidthPx));
    ASSERT_TRUE(tracker.reference_latched());

    const double t_cap = settled_t + (kTwo * dt_s);
    const auto f_cap =
        shield.step_force(kOverMaxForceN, tracker.evaluate(t_cap), false, true, t_cap);
    EXPECT_EQ(f_cap.rule, ShieldRule::kForceCap);
    EXPECT_NEAR(f_cap.safe_force_n, cfg.max_squeeze_force, kTightTol);

    const double t_drop = t_cap + dt_s;
    tracker.update_observation(make_valid_sample(t_drop, kHighForceWidthPx));
    (void)shield.step_force(cfg.probe_force, tracker.evaluate(t_drop), false, true, t_drop);
    EXPECT_FALSE(shield.soft_seen());

    for (int tick = 1; tick <= cfg.soft_cooldown_ticks; ++tick) {
        const double t = t_drop + (dt_s * static_cast<double>(tick));
        tracker.update_observation(make_valid_sample(t, kHighForceWidthPx));
        (void)shield.step_force(cfg.probe_force, tracker.evaluate(t), false, true, t);
        EXPECT_FALSE(shield.soft_seen());
    }
}

/**
 * Purpose:    Verifies duplicate kinematic stamps only advance stillness once and pre-settle frames
 *             do not latch W0, whereas the first post-settle frame latches W0 and dy0.
 * Input:      tracker and cfg.
 * Output:     None.
 * Complexity: O(N) over contact_settle_ticks.
 * Hazards:    None.
 */
void verify_post_settle_latch(HapticTracker& tracker, const SystemConfig& cfg) {
    const double dt_s = 1.0 / cfg.control_rate;
    const double settled_t = settle_tracker_at_contact(tracker, cfg, kTestGraspPose, kStartT1S);
    ASSERT_TRUE(tracker.is_settled());

    tracker.update_observation(
        make_valid_sample(settled_t - (kHalfTickScale * dt_s), kPreSettleWidthPx));
    EXPECT_FALSE(tracker.reference_latched());

    tracker.update_observation(
        make_valid_sample(settled_t + (kHalfTickScale * dt_s), kBaselineWidthPx, kBaseBlockCyPx));
    const auto& ref = tracker.reference();
    ASSERT_TRUE(ref.has_value());
    if (ref.has_value()) {
        EXPECT_NEAR(ref->w0_px, kBaselineWidthPx, kTightTol);
        EXPECT_NEAR(ref->dy0_px, kExpectedDy0Px, kTightTol);
    }
}

/**
 * Purpose:    Verifies occlusion promotion and FOV-clipping suppression after a valid W0 latch.
 * Input:      tracker, cfg and timestamp of the previous valid observation.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_occlusion_and_clipping_guards(HapticTracker& tracker, const SystemConfig& cfg,
                                          double t_valid) {
    const double dt_s = 1.0 / cfg.control_rate;
    const double t_occ = t_valid + (kTwo * dt_s);
    RawProbeSample occ = make_valid_sample(t_occ, kOccludedWidthPx, kSlippedBlockCyPx);
    occ.left_marker_area_px = kOccludedMarkerAreaPx;
    tracker.update_observation(occ);
    const auto snap_occ = tracker.evaluate(t_occ + (kHalfTickScale * dt_s));
    EXPECT_FALSE(snap_occ.fresh_valid);
    EXPECT_EQ(snap_occ.effective_status, ProbeStatus::kOccluded);
    EXPECT_NEAR(snap_occ.eps_vis, 0.0, kTightTol);

    const double t_clip = t_occ + (kTwo * dt_s);
    RawProbeSample clip = make_valid_sample(t_clip, kCompressedWidthPx, kClippedBlockCyPx);
    clip.status = ProbeStatus::kFovClipped;
    tracker.update_observation(clip);
    const auto snap_clip = tracker.evaluate(t_clip + (kHalfTickScale * dt_s));
    EXPECT_FALSE(snap_clip.fresh_valid);
    EXPECT_EQ(snap_clip.effective_status, ProbeStatus::kFovClipped);
    EXPECT_NEAR(snap_clip.dy_rel_px, 0.0, kTightTol);
}

/**
 * Purpose:    Verifies Rule-A soft-block overgrip capping after a valid W0 latch.
 * Input:      cfg, tracker and shield.
 * Output:     None.
 * Complexity: O(N) over contact_settle_ticks.
 * Hazards:    None.
 */
void verify_soft_overgrip_cap(const SystemConfig& cfg, HapticTracker& tracker,
                              SimplexShield& shield) {
    const double dt_s = 1.0 / cfg.control_rate;
    const double settled_t1 = settle_tracker_at_contact(tracker, cfg, kTestGraspPose, kStartT1S);
    tracker.update_observation(make_valid_sample(settled_t1 + dt_s, kBaselineWidthPx));
    ASSERT_TRUE(tracker.reference_latched());

    const double t_probe = settled_t1 + (kTwo * dt_s);
    const auto f_probe =
        shield.step_force(cfg.probe_force, tracker.evaluate(t_probe), false, true, t_probe);
    EXPECT_EQ(f_probe.rule, ShieldRule::kNone);
    EXPECT_NEAR(f_probe.safe_force_n, cfg.probe_force, kTightTol);

    const double t_soft = t_probe + (kTwo * dt_s);
    tracker.update_observation(make_valid_sample(t_soft, kSoftWidthPx));
    const auto f_soft = shield.step_force(cfg.heavy_carry_force, tracker.evaluate(t_soft + dt_s),
                                          true, true, t_soft + dt_s);
    EXPECT_TRUE(f_soft.soft_seen);
    EXPECT_FALSE(f_soft.slip_seen);
    EXPECT_EQ(f_soft.rule, ShieldRule::kSoftOvergrip);
    EXPECT_NEAR(f_soft.safe_force_n, cfg.soft_carry_force, kTightTol);
}

/**
 * Purpose:    Verifies slip latch persistence across carry, heavy-carry pass-through and open
 *             release clearing.
 * Input:      cfg, tracker, shield and slip detection timestamp.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_slip_hold_carry_and_release(const SystemConfig& cfg, HapticTracker& tracker,
                                        SimplexShield& shield, double t_slip) {
    const double dt_s = 1.0 / cfg.control_rate;
    const double t_hold = t_slip + (kTwo * dt_s);
    tracker.update_observation(make_valid_sample(t_hold, kRegraspWidthPx, kMinorShiftBlockCyPx));
    const auto hold_regrasp =
        shield.step_force(cfg.probe_force, tracker.evaluate(t_hold), true, true, t_hold);
    EXPECT_EQ(hold_regrasp.rule, ShieldRule::kSlipFloor);
    EXPECT_NEAR(hold_regrasp.safe_force_n, cfg.regrasp_force, kTightTol);

    const double t_carry = t_hold + dt_s;
    const auto heavy_carry =
        shield.step_force(cfg.heavy_carry_force, tracker.evaluate(t_carry), true, true, t_carry);
    EXPECT_EQ(heavy_carry.rule, ShieldRule::kNone);
    EXPECT_NEAR(heavy_carry.safe_force_n, cfg.heavy_carry_force, kTightTol);

    const double t_rel = t_carry + dt_s;
    const auto rel = shield.step_force(cfg.open_force, tracker.evaluate(t_rel), true, true, t_rel);
    EXPECT_FALSE(rel.slip_latched);
    EXPECT_NEAR(rel.safe_force_n, cfg.open_force, kTightTol);
}

/**
 * Purpose:    Verifies F5 floor projection and F7 2-point spline timing on a downward dive.
 * Input:      cfg, kin, shield, grasp joint pose, max policy step and policy period.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_floor_dive_and_spline(const SystemConfig& cfg, const UrdfKinematics& kin,
                                  SimplexShield& shield, const JointAngles& q_grasp,
                                  const JointAngles& max_step, double policy_period_s) {
    const auto arm_dive = shield.step_policy_arm({kDiveYawStepRad, kDiveShoulderStepRad, 0.0, 0.0},
                                                 max_step, q_grasp, policy_period_s);
    ASSERT_EQ(arm_dive.trajectory.size(), kSplinePointCount);
    EXPECT_TRUE(arm_dive.floor_clamped);
    EXPECT_GE(arm_dive.tip_z_m, cfg.workspace_floor_z);
    EXPECT_GE(kin.tip_z(arm_dive.trajectory[0].positions), cfg.workspace_floor_z);
    EXPECT_GE(kin.tip_z(arm_dive.trajectory[1].positions), cfg.workspace_floor_z);
    EXPECT_NEAR(arm_dive.trajectory[0].time_from_start_s, policy_period_s, kTightTol);
    EXPECT_NEAR(arm_dive.trajectory[1].time_from_start_s, kTwo * policy_period_s, kTightTol);
    EXPECT_NEAR(arm_dive.trajectory[1].velocities[0], 0.0, kTightTol);
}

/**
 * Purpose:    Verifies F6 anti-wind-up clamping against a lagging measured joint.
 * Input:      cfg, shield, max policy step and policy period.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_windup_guard(const SystemConfig& cfg, SimplexShield& shield,
                         const JointAngles& max_step, double policy_period_s) {
    shield.reset(cfg.pose_home);
    JointAngles lagging_meas = cfg.pose_home;
    lagging_meas[0] -= kLaggingYawOffsetRad;
    const auto arm_wind = shield.step_policy_arm({kPolicyYawStepRad, 0.0, 0.0, 0.0}, max_step,
                                                 lagging_meas, policy_period_s);
    EXPECT_TRUE(arm_wind.windup_clamped[0]);
    EXPECT_FALSE(arm_wind.windup_clamped[1]);
    EXPECT_NEAR(arm_wind.q_cmd_rad[0], lagging_meas[0] + cfg.windup_guard, kTightTol);
}

/**
 * Purpose:    Proves open grip, closed stops, duplicate stamps and pre-settle lagging camera
 *             frames never latch W0, while the first post-settle frame latches deterministically.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(HapticsAndShieldTest, StampCausalW0LatchRejectsMovingStopsAndPreSettleFrames) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const double dt_s = 1.0 / cfg.control_rate;
    HapticTracker tracker(cfg);

    verify_never_latches_sequence(tracker, cfg, 0.0, {kOpenFingerPosM, kOpenFingerPosM},
                                  cfg.open_force);
    verify_never_latches_sequence(tracker, cfg, kStopTestStartS,
                                  {kClosedStopTouchM, kClearFingerPosM}, cfg.contact_force);

    const FingerPair clear_fingers{kClearFingerPosM, kClearFingerPosM};
    tracker.update_kinematics(kStartT1S, kTestGraspPose, clear_fingers, cfg.contact_force);
    tracker.update_kinematics(kStartT1S + dt_s, kTestGraspPose, clear_fingers, cfg.contact_force);
    tracker.update_kinematics(kStartT1S + dt_s, kTestGraspPose, clear_fingers, cfg.contact_force);
    tracker.update_kinematics(kStartT1S + dt_s, kTestGraspPose, clear_fingers, cfg.contact_force);
    EXPECT_EQ(tracker.still_ticks(), 1);
    EXPECT_FALSE(tracker.is_settled());

    verify_post_settle_latch(tracker, cfg);
}

/**
 * Purpose:    Proves post-latch marker shrinkage promotes to kOccluded, top-border clipping stays
 *             kFovClipped without fake slip, and closed-stop squeeze triggers is_grip_lost.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(HapticsAndShieldTest, PostLatchOcclusionAndFovClippingPreventFakeStrainAndFakeSlip) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const double dt_s = 1.0 / cfg.control_rate;
    HapticTracker tracker(cfg);

    const double settled_t = settle_tracker_at_contact(tracker, cfg, kTestGraspPose, kStartT1S);
    tracker.update_observation(make_valid_sample(settled_t + dt_s, kBaselineWidthPx));
    ASSERT_TRUE(tracker.reference_latched());

    const double t_valid = settled_t + (kTwo * dt_s);
    tracker.update_observation(make_valid_sample(t_valid, kCompressedWidthPx, kSlippedBlockCyPx));
    const auto snap_ok = tracker.evaluate(t_valid + dt_s);
    EXPECT_TRUE(snap_ok.fresh_valid);
    EXPECT_EQ(snap_ok.effective_status, ProbeStatus::kValid);
    EXPECT_NEAR(snap_ok.eps_vis, kExpectedEpsCompressed, kTightTol);
    EXPECT_NEAR(snap_ok.dy_rel_px, kExpectedDySlipPx, kTightTol);

    verify_occlusion_and_clipping_guards(tracker, cfg, t_valid);

    EXPECT_TRUE(tracker.is_grip_lost({kGripLostLeftM, kGripLostRightM}, cfg.probe_force));
    EXPECT_FALSE(tracker.is_grip_lost({kGripLostLeftM, kHalfOpenFingerM}, cfg.probe_force));
    EXPECT_FALSE(tracker.is_grip_lost({kGripLostLeftM, kGripLostRightM}, cfg.open_force));
}

/**
 * Purpose:    Proves pre-latch capping, Rule-A soft-block overgrip capping, max squeeze cap and
 *             high-force cooldown ignoring lagging strain frames on a stiff block.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(HapticsAndShieldTest, SimplexForceShieldEnforcesRuleASoftOvergripAndHighForceCooldown) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    shield.reset(kTestGraspPose);

    tracker.update_observation(make_valid_sample(kEarlySampleTS, kBaselineWidthPx));
    const auto pre = shield.step_force(cfg.heavy_carry_force, tracker.evaluate(kEarlyEvalTS), false,
                                       true, kEarlyEvalTS);
    EXPECT_EQ(pre.rule, ShieldRule::kPreLatchCap);
    EXPECT_NEAR(pre.safe_force_n, cfg.contact_force, kTightTol);

    verify_soft_overgrip_cap(cfg, tracker, shield);
    verify_stiff_high_force_cooldown(cfg, tracker, shield);
}

/**
 * Purpose:    Proves gravitational slip overrides the soft-block ceiling, latches regrasp_force
 *             without chatter, permits heavy_carry_force and clears on open_force.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(HapticsAndShieldTest, CoulombSlipOverridesSoftCapLatchesRegraspAndClearsOnRelease) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const double dt_s = 1.0 / cfg.control_rate;
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    shield.reset(kTestGraspPose);

    const double settled_t = settle_tracker_at_contact(tracker, cfg, kTestGraspPose, kStartT1S);
    tracker.update_observation(make_valid_sample(settled_t + dt_s, kBaselineWidthPx));
    const double t_probe = settled_t + (kTwo * dt_s);
    (void)shield.step_force(cfg.probe_force, tracker.evaluate(t_probe), false, true, t_probe);

    const double t_soft = t_probe + (kTwo * dt_s);
    tracker.update_observation(make_valid_sample(t_soft, kSoftHeavyWidthPx, kBaseBlockCyPx));
    (void)shield.step_force(cfg.probe_force, tracker.evaluate(t_soft), false, true, t_soft);
    ASSERT_TRUE(shield.soft_seen());

    const double t_slip = t_soft + (kTwo * dt_s);
    tracker.update_observation(make_valid_sample(t_slip, kSoftHeavyWidthPx, kHeavySlipBlockCyPx));
    const auto slip1 =
        shield.step_force(cfg.probe_force, tracker.evaluate(t_slip), false, true, t_slip);
    EXPECT_TRUE(slip1.slip_seen);
    EXPECT_TRUE(slip1.slip_latched);
    EXPECT_EQ(slip1.regrasp_count, 1U);
    EXPECT_EQ(slip1.rule, ShieldRule::kSlipFloor);
    EXPECT_NEAR(slip1.safe_force_n, cfg.regrasp_force, kTightTol);

    verify_slip_hold_carry_and_release(cfg, tracker, shield, t_slip);
}

/**
 * Purpose:    Proves stale-frame hold, post-lift out-of-FOV carry allowance, always-allowed open
 *             and F5/F6/F7 2-point floor/wind-up projection on the real robot URDF.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(HapticsAndShieldTest, StaleHoldAndF5F6F7TrajectorySplineInvariants) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const double dt_s = 1.0 / cfg.control_rate;
    const double policy_period_s = 1.0 / cfg.policy_rate;
    const auto& exp = cfg.expert;

    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    const JointAngles q_grasp =
        kin.solve_task_ik(Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.grasp_z),
                          exp.grasp_pitch, cfg.pose_home, IkOptions::from_spec(cfg.ik))
            .q;
    shield.reset(q_grasp);

    const double settled_t = settle_tracker_at_contact(tracker, cfg, q_grasp, kStartT1S);
    const double t_latch = settled_t + dt_s;
    tracker.update_observation(make_valid_sample(t_latch, kBaselineWidthPx));
    (void)shield.step_force(cfg.probe_force, tracker.evaluate(t_latch + dt_s), false, true,
                            t_latch + dt_s);

    const double t_stale = t_latch + kStaleOffsetS;
    const auto stale_close =
        shield.step_force(cfg.heavy_carry_force, tracker.evaluate(t_stale), false, true, t_stale);
    EXPECT_EQ(stale_close.rule, ShieldRule::kStaleHold);
    EXPECT_NEAR(stale_close.safe_force_n, cfg.probe_force, kTightTol);

    const double t_carry_obs = t_stale + dt_s;
    RawProbeSample carry_fov = make_valid_sample(t_carry_obs, kCarryWidthPx);
    carry_fov.status = ProbeStatus::kFovClipped;
    tracker.update_observation(carry_fov);
    const auto carry_ramp =
        shield.step_force(cfg.heavy_carry_force, tracker.evaluate(t_carry_obs + dt_s), true, true,
                          t_carry_obs + dt_s);
    EXPECT_EQ(carry_ramp.rule, ShieldRule::kNone);
    EXPECT_NEAR(carry_ramp.safe_force_n, cfg.heavy_carry_force, kTightTol);

    const auto stale_open =
        shield.step_force(cfg.open_force, tracker.evaluate(kFarFutureS), false, true, kFarFutureS);
    EXPECT_NEAR(stale_open.safe_force_n, cfg.open_force, kTightTol);

    const double mstep = exp.max_policy_step;
    const JointAngles max_step{mstep, mstep, mstep, mstep};
    verify_floor_dive_and_spline(cfg, kin, shield, q_grasp, max_step, policy_period_s);
    verify_windup_guard(cfg, shield, max_step, policy_period_s);
}

/**
 * Purpose:    Proves NaN inputs and zero policy periods throw ContractViolationError immediately.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(HapticsAndShieldTest, NegativeSpaceRejectsNonFiniteInputsAndInvalidPeriods) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double mstep = cfg.expert.max_policy_step;

    EXPECT_THROW(tracker.update_kinematics(nan, cfg.pose_home, {0.0, 0.0}, cfg.contact_force),
                 ContractViolationError);
    EXPECT_THROW((void)shield.step_force(nan, tracker.evaluate(kStartT1S), false, true, kStartT1S),
                 ContractViolationError);
    EXPECT_THROW((void)shield.step_policy_arm({0.0, 0.0, 0.0, 0.0}, {mstep, mstep, mstep, mstep},
                                              cfg.pose_home, 0.0),
                 ContractViolationError);
}

}  // namespace
