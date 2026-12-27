/**
 * test_expert_and_fuzz.cpp
 * What:  End-to-end 200-episode closed-loop verification suite (120 expert sorting episodes +
 *        80 adversarial chaos-policy fuzz episodes) and 1 kHz gripper centering law tests.
 * Core:  ExpertAndFuzzTest GTest suite
 * Shell: Loads params.yaml and the expanded robot URDF on disk.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include "vh_control/core/expert_fsm.hpp"
#include "vh_control/core/gripper_law.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/mock_plant.hpp"
#include "vh_control/core/simplex_shield.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace {

using vh_control::core::ArmMove;
using vh_control::core::BinId;
using vh_control::core::compute_gripper_efforts;
using vh_control::core::ContractViolationError;
using vh_control::core::EpisodePhase;
using vh_control::core::ExpertFsm;
using vh_control::core::ExpertTickOutput;
using vh_control::core::FingerPair;
using vh_control::core::HapticTracker;
using vh_control::core::Interval;
using vh_control::core::JointAngles;
using vh_control::core::kArmDof;
using vh_control::core::kPromptCount;
using vh_control::core::MassClass;
using vh_control::core::MockPlant;
using vh_control::core::MysteryBlockTruth;
using vh_control::core::PlanarXY;
using vh_control::core::ProbeStatus;
using vh_control::core::PromptId;
using vh_control::core::SafeArmCommand;
using vh_control::core::SafeForceCommand;
using vh_control::core::SimplexShield;
using vh_control::core::StiffnessClass;
using vh_control::core::SystemConfig;
using vh_control::core::UrdfKinematics;

#ifndef VH_TEST_URDF_PATH
#error "VH_TEST_URDF_PATH must be defined by CMakeLists.txt"
#endif

#ifndef VH_PARAMS_YAML_PATH
#error "VH_PARAMS_YAML_PATH must be defined by CMakeLists.txt"
#endif

constexpr std::uint32_t kExpertRngSeed = 20261213U;
constexpr std::uint32_t kChaosRngSeed = 987654321U;
constexpr std::uint32_t kExpertEpisodeCount = 120U;
constexpr std::uint32_t kChaosEpisodeCount = 80U;
constexpr std::uint32_t kExpertPlantSeedOffset = 1000U;
constexpr std::uint32_t kChaosPlantSeedOffset = 5000U;
constexpr std::uint32_t kRegimeCount = 4U;
constexpr std::uint32_t kBinaryMod = 2U;
constexpr int kMaxExpertTicks = 1500;
constexpr int kMaxChaosTicks = 400;
constexpr int kCameraStrideTicks = 2;
constexpr int kCameraDropPeriodTicks = 37;
constexpr int kCameraDropPhaseTick = 19;
constexpr std::uint32_t kChaosFaultBuckets = 20U;
constexpr std::uint32_t kChaosFrameDeliverCutoff = 15U;
constexpr std::uint32_t kChaosOccludeBucket = 13U;
constexpr std::uint32_t kChaosFovClipBucket = 14U;
constexpr double kOccludedMarkerAreaPx = 5.0;
constexpr double kWildDqBoundRad = 3.0;
constexpr double kWildForceMinN = -5.0;
constexpr double kWildForceMaxN = 25.0;
constexpr double kMaxSmoothFiveHzStepRad = 0.35;
constexpr double kNumericTol = 1.0e-9;
constexpr double kTightTol = 1.0e-12;
constexpr std::size_t kSplinePointCount = 2U;
constexpr double kSqueezeTestForceN = 3.0;
constexpr double kTwoSidesScale = -2.0;
constexpr double kFreshCmdAgeS = 0.010;
constexpr double kShortCmdAgeS = 0.005;
constexpr double kStaleExtraAgeS = 0.05;
constexpr double kTestLeftWideM = 0.006;
constexpr double kTestRightNarrowM = 0.002;
constexpr double kTestLeftVelMps = 0.05;
constexpr double kTestRightVelMps = -0.03;
constexpr double kTestOpenLeftM = 0.019;
constexpr double kTestOpenRightM = -0.005;
constexpr double kTestHighForceN = 6.0;
constexpr std::uint32_t kVariedSeed = 4711U;
constexpr std::uint32_t kOtherSeed = 4712U;
constexpr double kBlockJitterM = 0.010;
constexpr double kHalf = 0.5;
constexpr double kCubicC1 = 3.0;
constexpr double kCubicC2 = 2.0;
constexpr double kPadPosTolM = 1.0e-4;

/**
 * Purpose:    Samples uniformly from a non-empty list of disjoint physical intervals.
 * Input:      intervals vector of Interval and rng generator.
 * Output:     double sampled physical value.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
double sample_intervals(const std::vector<Interval>& intervals, std::mt19937& rng) {
    std::uniform_int_distribution<std::size_t> pick(0, intervals.size() - 1U);
    const Interval& iv = intervals[pick(rng)];
    std::uniform_real_distribution<double> dist(iv.low, iv.high);
    return dist(rng);
}

/**
 * Purpose:    Samples one randomized mystery block across the 4 stiffness x mass physical regimes.
 * Input:      cfg SystemConfig, regime_idx [0..3], use_eval_split bool and rng generator.
 * Output:     MysteryBlockTruth.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
MysteryBlockTruth sample_block(const SystemConfig& cfg, std::uint32_t regime_idx,
                               bool use_eval_split, std::mt19937& rng) {
    MysteryBlockTruth b;
    const bool is_soft = ((regime_idx % kBinaryMod) == 0U);
    const bool is_light = (((regime_idx / kBinaryMod) % kBinaryMod) == 0U);

    b.true_stiffness = is_soft ? StiffnessClass::kSoft : StiffnessClass::kStiff;
    b.true_mass = is_light ? MassClass::kLight : MassClass::kHeavy;
    b.stiffness_k_npm =
        is_soft ? sample_intervals(use_eval_split ? cfg.eval_soft : cfg.train_soft, rng)
                : sample_intervals(use_eval_split ? cfg.eval_stiff : cfg.train_stiff, rng);
    b.mass_kg =
        is_light
            ? sample_intervals(use_eval_split ? cfg.eval_light_mass : cfg.train_light_mass, rng)
            : sample_intervals(use_eval_split ? cfg.eval_heavy_mass : cfg.train_heavy_mass, rng);
    b.is_rigid = (!is_soft) && ((rng() % kBinaryMod) == 0U);
    return b;
}

/**
 * Purpose:    Checks hard per-tick floor and force safety invariants during an expert episode.
 * Input:      cfg, block truth, smooth_cmd and force_cmd.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_expert_tick_safety(const SystemConfig& cfg, const MysteryBlockTruth& block,
                               const SafeArmCommand& smooth_cmd,
                               const SafeForceCommand& force_cmd) {
    ASSERT_GE(smooth_cmd.tip_z_m, cfg.workspace_floor_z - kNumericTol);
    ASSERT_LE(force_cmd.safe_force_n, cfg.max_squeeze_force + kNumericTol);
    if (block.true_stiffness == StiffnessClass::kSoft && block.true_mass == MassClass::kLight) {
        ASSERT_LE(force_cmd.safe_force_n, cfg.soft_carry_force + kNumericTol);
    }
}

/** Block position and disturbance seed of one test episode. */
struct EpisodeVariation {
    PlanarXY block_xy_m{0.0, 0.0};
    std::uint32_t seed{0U};
};

/**
 * Purpose:    Checks the executed command against the clean reference on one tick: equal without a
 *             seed, back together outside moves, and always clear of the joint-limit margin.
 * Input:      cfg, kin, variation, expert tick output and executed q_cmd.
 * Output:     None.
 * Complexity: O(kArmDof) time, O(1) memory.
 * Hazards:    None.
 */
void verify_expert_variation(const SystemConfig& cfg, const UrdfKinematics& kin,
                             const EpisodeVariation& variation, const ExpertTickOutput& out,
                             const JointAngles& q_cmd) {
    const bool must_agree = variation.seed == 0U || out.phase == EpisodePhase::kPinchProbe ||
                            out.phase == EpisodePhase::kRelease;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        ASSERT_GE(q_cmd[j], kin.joint_limit(j).low + cfg.joint_limit_margin - kTightTol);
        ASSERT_LE(q_cmd[j], kin.joint_limit(j).high - cfg.joint_limit_margin + kTightTol);
        if (must_agree) {
            ASSERT_NEAR(q_cmd[j], out.q_ref_smooth[j], kNumericTol) << out.step_label;
        }
    }
}

/**
 * Purpose:    Verifies final classification accuracy, bin landing and 5 Hz smoothness after an
 *             expert episode completes.
 * Input:      expert, plant, block truth, expected_bin and max_5hz_dq_step.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_expert_episode_outcome(const ExpertFsm& expert, const MockPlant& plant,
                                   const MysteryBlockTruth& block, BinId expected_bin,
                                   double max_5hz_dq_step) {
    ASSERT_EQ(expert.phase(), EpisodePhase::kDone);
    EXPECT_EQ(expert.decided_stiffness(), block.true_stiffness);
    EXPECT_EQ(expert.decided_mass(), block.true_mass);
    EXPECT_EQ(expert.decided_bin(), expected_bin);
    EXPECT_EQ(plant.landed_bin(), expected_bin);
    EXPECT_LT(max_5hz_dq_step, kMaxSmoothFiveHzStepRad);
}

/**
 * Purpose:    Runs one full closed-loop expert episode on MockPlant and verifies bin accuracy,
 *             zero safety violations and smooth 5 Hz q_cmd deltas.
 * Input:      ep episode index, cfg, kin, expert, tracker, shield, variation and rng.
 * Output:     None.
 * Complexity: O(T) over episode ticks T <= kMaxExpertTicks.
 * Hazards:    None.
 */
void run_expert_episode(std::uint32_t ep, const SystemConfig& cfg, const UrdfKinematics& kin,
                        ExpertFsm& expert, HapticTracker& tracker, SimplexShield& shield,
                        const EpisodeVariation& variation, std::mt19937& rng) {
    const double dt_s = 1.0 / cfg.control_rate;
    const int policy_stride = static_cast<int>(std::llround(cfg.control_rate / cfg.policy_rate));
    const auto prompt = static_cast<PromptId>(ep % static_cast<std::uint32_t>(kPromptCount));
    const std::uint32_t regime = (ep / static_cast<std::uint32_t>(kPromptCount)) % kRegimeCount;
    const bool eval_split = ((ep % kBinaryMod) == 1U);
    const MysteryBlockTruth block = sample_block(cfg, regime, eval_split, rng);
    const BinId expected_bin =
        cfg.prompt_rule(prompt).target_bin_for(block.true_stiffness, block.true_mass);

    MockPlant plant(cfg, kin, block, kExpertPlantSeedOffset + ep);
    tracker.reset();
    shield.reset(plant.q_measured());
    expert.start_episode(prompt, plant.q_measured(), 0.0, variation.block_xy_m, variation.seed);

    JointAngles prev_5hz_q_cmd = shield.q_cmd();
    double max_5hz_dq_step = 0.0;

    for (int tick = 0; tick < kMaxExpertTicks && !expert.is_resting(); ++tick) {
        const double now_s = static_cast<double>(tick) * dt_s;
        tracker.update_kinematics(now_s, plant.q_measured(), plant.fingers_m(),
                                  shield.applied_force_n());

        if ((tick % kCameraStrideTicks == 0) &&
            ((tick % kCameraDropPeriodTicks) != kCameraDropPhaseTick)) {
            const bool allow_latch = (expert.phase() == EpisodePhase::kPinchProbe ||
                                      expert.phase() == EpisodePhase::kMicroLift);
            tracker.update_observation(plant.observe_camera(now_s, true), allow_latch);
        }

        const auto haptic = tracker.evaluate(now_s);
        const auto exp_out = expert.tick(now_s, plant.q_measured(), haptic);
        if (exp_out.clear_haptic_reference) {
            tracker.clear_reference();
        }
        if (exp_out.emit_new_trajectory) {
            const auto path_cmd = shield.command_arm_path(exp_out.trajectory, plant.q_measured());
            plant.follow_path(path_cmd.trajectory, now_s);
        }

        const auto smooth_cmd =
            exp_out.following_path
                ? shield.track_arm_path(exp_out.path_elapsed_s, plant.q_measured(), dt_s)
                : shield.command_arm_waypoint(exp_out.q_ref_smooth, plant.q_measured(), dt_s);
        verify_expert_variation(cfg, kin, variation, exp_out, smooth_cmd.q_cmd_rad);
        const bool in_carry = kin.is_in_carry_zone(plant.q_measured(), cfg.carry_z, cfg.carry_yaw);
        const auto force_cmd =
            shield.step_force(exp_out.requested_force_n, haptic, in_carry, true, now_s);

        verify_expert_tick_safety(cfg, block, smooth_cmd, force_cmd);

        if (tick > 0 && (tick % policy_stride == 0)) {
            for (std::size_t j = 0; j < kArmDof; ++j) {
                max_5hz_dq_step = std::max(max_5hz_dq_step,
                                           std::abs(smooth_cmd.q_cmd_rad[j] - prev_5hz_q_cmd[j]));
            }
            prev_5hz_q_cmd = smooth_cmd.q_cmd_rad;
        }
        plant.step(dt_s, now_s + dt_s, force_cmd.safe_force_n);
    }

    verify_expert_episode_outcome(expert, plant, block, expected_bin,
                                  variation.seed == 0U ? max_5hz_dq_step : 0.0);
}

/**
 * Purpose:    Verifies URDF joint limits, finiteness and F6 anti-wind-up bounds per joint.
 * Input:      cfg, kin, measured pose q_meas and shielded q_cmd.
 * Output:     None.
 * Complexity: O(kArmDof) time, O(1) memory.
 * Hazards:    None.
 */
void verify_chaos_joint_bounds(const SystemConfig& cfg, const UrdfKinematics& kin,
                               const JointAngles& q_meas, const JointAngles& q_cmd) {
    for (std::size_t j = 0; j < kArmDof; ++j) {
        ASSERT_TRUE(std::isfinite(q_cmd[j]));
        ASSERT_GE(q_cmd[j], kin.joint_limit(j).low + cfg.joint_limit_margin - kTightTol);
        ASSERT_LE(q_cmd[j], kin.joint_limit(j).high - cfg.joint_limit_margin + kTightTol);
        ASSERT_LE(std::abs(q_cmd[j] - q_meas[j]), cfg.windup_guard + kNumericTol);
    }
}

/**
 * Purpose:    Verifies F5 floor safety, joint limits, wind-up bounds and F7 spline size on a
 *             chaos-policy arm command.
 * Input:      cfg, kin, plant measured pose and arm_cmd.
 * Output:     None.
 * Complexity: O(kArmDof) time, O(1) memory.
 * Hazards:    None.
 */
void verify_chaos_arm_command(const SystemConfig& cfg, const UrdfKinematics& kin,
                              const JointAngles& q_meas, const SafeArmCommand& arm_cmd) {
    ASSERT_GE(arm_cmd.tip_z_m, cfg.workspace_floor_z - kNumericTol);
    ASSERT_EQ(arm_cmd.trajectory.size(), kSplinePointCount);
    ASSERT_GE(kin.tip_z(arm_cmd.trajectory[0].positions), cfg.workspace_floor_z - kNumericTol);
    ASSERT_GE(kin.tip_z(arm_cmd.trajectory[1].positions), cfg.workspace_floor_z - kNumericTol);
    verify_chaos_joint_bounds(cfg, kin, q_meas, arm_cmd.q_cmd_rad);
}

/**
 * Purpose:    Verifies Simplex force invariants on every chaos-policy fuzz tick.
 * Input:      cfg and f_cmd SafeForceCommand.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_chaos_force_command(const SystemConfig& cfg, const SafeForceCommand& f_cmd) {
    ASSERT_TRUE(std::isfinite(f_cmd.safe_force_n));
    ASSERT_LE(f_cmd.safe_force_n, cfg.max_squeeze_force + kNumericTol);
    if (f_cmd.soft_seen && !f_cmd.slip_seen) {
        ASSERT_LE(f_cmd.safe_force_n, cfg.soft_carry_force + kNumericTol);
    }
    if (f_cmd.slip_latched) {
        ASSERT_GE(f_cmd.safe_force_n, cfg.regrasp_force - kNumericTol);
    }
}

/**
 * Purpose:    Runs one adversarial chaos-policy episode with camera dropouts, occlusions, FOV
 *             clips and wild arm/force commands, verifying zero Simplex violations.
 * Input:      ep episode index, cfg, kin, tracker, shield and rng.
 * Output:     None.
 * Complexity: O(T) over chaos ticks T = kMaxChaosTicks.
 * Hazards:    None.
 */
void run_chaos_episode(std::uint32_t ep, const SystemConfig& cfg, const UrdfKinematics& kin,
                       HapticTracker& tracker, SimplexShield& shield, std::mt19937& rng) {
    const double dt_s = 1.0 / cfg.control_rate;
    const double policy_period_s = 1.0 / cfg.policy_rate;
    const int policy_stride = static_cast<int>(std::llround(cfg.control_rate / cfg.policy_rate));
    const double mstep = cfg.expert.max_policy_step;
    const JointAngles max_step{mstep, mstep, mstep, mstep};
    std::uniform_real_distribution<double> wild_dq(-kWildDqBoundRad, kWildDqBoundRad);
    std::uniform_real_distribution<double> wild_force(kWildForceMinN, kWildForceMaxN);

    const MysteryBlockTruth block = sample_block(cfg, ep % kRegimeCount, false, rng);
    MockPlant plant(cfg, kin, block, kChaosPlantSeedOffset + ep);
    tracker.reset();
    shield.reset(plant.q_measured());

    double policy_force_req = 0.0;
    for (int tick = 0; tick < kMaxChaosTicks; ++tick) {
        const double now_s = static_cast<double>(tick) * dt_s;
        tracker.update_kinematics(now_s, plant.q_measured(), plant.fingers_m(),
                                  shield.applied_force_n());

        const std::uint32_t fault_draw = rng() % kChaosFaultBuckets;
        if (fault_draw < kChaosFrameDeliverCutoff) {
            auto sample = plant.observe_camera(now_s, true);
            if (fault_draw == kChaosOccludeBucket) {
                sample.left_marker_area_px = kOccludedMarkerAreaPx;
            } else if (fault_draw == kChaosFovClipBucket) {
                sample.status = ProbeStatus::kFovClipped;
            }
            tracker.update_observation(sample, true);
        }

        if (tick % policy_stride == 0) {
            const JointAngles dq{wild_dq(rng), wild_dq(rng), wild_dq(rng), wild_dq(rng)};
            const auto arm_cmd =
                shield.step_policy_arm(dq, max_step, plant.q_measured(), policy_period_s);
            verify_chaos_arm_command(cfg, kin, plant.q_measured(), arm_cmd);
            plant.command_trajectory(arm_cmd.q_cmd_rad, policy_period_s, now_s);
            policy_force_req = wild_force(rng);
        }

        const auto haptic = tracker.evaluate(now_s);
        const bool in_carry = kin.is_in_carry_zone(plant.q_measured(), cfg.carry_z, cfg.carry_yaw);
        const auto f_cmd = shield.step_force(policy_force_req, haptic, in_carry, true, now_s);
        verify_chaos_force_command(cfg, f_cmd);

        plant.step(dt_s, now_s + dt_s, f_cmd.safe_force_n);
    }
}

/**
 * Purpose:    Verifies timeout and NaN fail-safe open watchdog behavior in compute_gripper_efforts.
 * Input:      cfg SystemConfig.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void verify_gripper_watchdog_cases(const SystemConfig& cfg) {
    const auto stale =
        compute_gripper_efforts(cfg, true, kTestHighForceN, cfg.cmd_timeout + kStaleExtraAgeS,
                                kTestRightNarrowM, kTestRightNarrowM, 0.0, 0.0);
    EXPECT_TRUE(stale.watchdog_tripped);
    EXPECT_NEAR(stale.effective_squeeze_n, cfg.open_force, kTightTol);
    EXPECT_GT(stale.left_effort_n, 0.0);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const auto bad = compute_gripper_efforts(cfg, true, nan, kShortCmdAgeS, kTestRightNarrowM,
                                             kTestRightNarrowM, 0.0, 0.0);
    EXPECT_TRUE(bad.watchdog_tripped);
    EXPECT_NEAR(bad.effective_squeeze_n, cfg.open_force, kTightTol);
}

/**
 * Purpose:    Proves ExpertFsm achieves 100% physical bin sorting accuracy with zero floor or
 *             soft-overgrip violations across 120 randomized train/eval episodes.
 * Input:      None.
 * Output:     None.
 * Complexity: O(E * T) over E = 120 episodes.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, ExpertSorts120RandomizedTrainAndEvalEpisodesWithZeroSafetyViolations) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    ExpertFsm expert(cfg, kin);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    std::mt19937 rng(kExpertRngSeed);

    for (std::uint32_t ep = 0; ep < kExpertEpisodeCount; ++ep) {
        const EpisodeVariation nominal{cfg.expert.pedestal_xy, 0U};
        run_expert_episode(ep, cfg, kin, expert, tracker, shield, nominal, rng);
    }
}

/**
 * Purpose:    Proves the expert still sorts every block when the block position, the home pose and
 *             the path are disturbed, with floor, force and joint-limit margins intact.
 * Input:      None.
 * Output:     None.
 * Complexity: O(E * T) over E = 120 episodes.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, VariedExpertSorts120EpisodesAndStaysInsideFloorAndLimitMargins) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    ExpertFsm expert(cfg, kin);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    std::mt19937 rng(kExpertRngSeed);
    std::uniform_real_distribution<double> offset(-kBlockJitterM, kBlockJitterM);

    for (std::uint32_t ep = 0; ep < kExpertEpisodeCount; ++ep) {
        const PlanarXY& nominal = cfg.expert.pedestal_xy;
        const EpisodeVariation varied{{nominal[0] + offset(rng), nominal[1] + offset(rng)},
                                      ep + 1U};
        run_expert_episode(ep, cfg, kin, expert, tracker, shield, varied, rng);
    }
}

/**
 * Purpose:    Proves the disturbance starts at zero, reaches full size during the move, is gone
 *             after disturb_settle_time, and leaves the clean cubic path untouched.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, ArmMoveDisturbanceFadesInAndIsGoneAfterSettling) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const double push = cfg.expert.disturb_approach_max;
    const ArmMove move{cfg.pose_home,
                       {0.0, 0.0, 0.0, 0.0},
                       {push, -push, push, -push},
                       cfg.expert.pregrasp_duration,
                       cfg.expert.disturb_settle_time,
                       cfg.expert.disturb_rise_fraction * cfg.expert.pregrasp_duration};
    const double total_s = move.duration_s + move.settle_s;
    const double half_s = kHalf * move.duration_s;
    const double blend = kHalf * kHalf * (kCubicC1 - (kCubicC2 * kHalf));
    const auto path = move.sample_path(cfg.expert.path_sample_time);

    EXPECT_NEAR(path.back().time_from_start_s, total_s, kTightTol);
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const double clean = cfg.pose_home[j] * (1.0 - blend);
        EXPECT_NEAR(move.clean_pose(half_s)[j], clean, kTightTol);
        EXPECT_NEAR(path.front().positions[j], move.start[j], kTightTol);
        EXPECT_NEAR(move.executed_state(half_s).positions[j], clean + move.disturbance[j],
                    kTightTol);
        EXPECT_NEAR(move.executed_state(move.duration_s).positions[j],
                    move.goal[j] + move.disturbance[j], kTightTol);
        EXPECT_NEAR(path.back().positions[j], move.goal[j], kTightTol);
        EXPECT_NEAR(path.back().velocities[j], 0.0, kTightTol);
    }
}

/**
 * Purpose:    Proves the first homing path depends only on the seed, seed 0 goes to the nominal
 *             home, and the waypoints above the block follow block_xy_m.
 * Input:      None.
 * Output:     None.
 * Complexity: O(I) IK iterations.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, SeedFixesTheVariationAndGraspFollowsTheBlock) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const PlanarXY& nominal_xy = cfg.expert.pedestal_xy;
    const auto start = [&](std::uint32_t seed, const PlanarXY& block_xy_m) {
        ExpertFsm expert(cfg, kin);
        expert.start_episode(PromptId::kMass0, cfg.pose_home, 0.0, block_xy_m, seed);
        return expert.waypoints();
    };
    const auto nominal = start(0U, nominal_xy);
    const auto varied = start(kVariedSeed, nominal_xy);
    const auto repeated = start(kVariedSeed, nominal_xy);
    const auto other = start(kOtherSeed, nominal_xy);
    const ExpertFsm untouched(cfg, kin);

    EXPECT_EQ(nominal.home, cfg.pose_home);
    EXPECT_EQ(nominal.grasp, untouched.waypoints().grasp);
    EXPECT_EQ(nominal.carry, untouched.waypoints().carry);
    EXPECT_EQ(varied.home, repeated.home);
    EXPECT_NE(varied.home, other.home);
    for (std::size_t j = 0; j < kArmDof; ++j) {
        EXPECT_LE(std::abs(varied.home[j] - cfg.pose_home[j]), cfg.expert.home_jitter_max);
    }

    const PlanarXY moved_xy{nominal_xy[0] + kBlockJitterM, nominal_xy[1] - kBlockJitterM};
    const auto moved = start(0U, moved_xy);
    const Eigen::Vector3d pad = kin.pad_center_pose(moved.grasp).translation();
    EXPECT_NEAR(pad.x(), moved_xy[0], kPadPosTolM);
    EXPECT_NEAR(pad.y(), moved_xy[1], kPadPosTolM);
    EXPECT_NEAR(pad.z(), cfg.expert.grasp_z, kPadPosTolM);
    EXPECT_EQ(moved.place_low_blue, nominal.place_low_blue);

    ExpertFsm expert(cfg, kin);
    EXPECT_THROW(expert.start_episode(PromptId::kMass0, cfg.pose_home, 0.0, {0.0, 0.0}, 0U),
                 ContractViolationError);
    EXPECT_TRUE(expert.is_resting());
}

/**
 * Purpose:    Proves an expert that loses its block during the carry fails with GRIP_LOST and opens
 *             the gripper instead of finishing as done.
 * Input:      None.
 * Output:     None.
 * Complexity: O(T) time, T = control ticks.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, ExpertFailsWithGripLostWhenBlockSlipsOutDuringCarry) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    ExpertFsm expert(cfg, kin);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    MockPlant plant(cfg, kin, MysteryBlockTruth{});
    const double dt_s = 1.0 / cfg.control_rate;
    const FingerPair empty_grip{cfg.finger_limits[0], cfg.finger_limits[0]};

    shield.reset(plant.q_measured());
    expert.start_episode(PromptId::kStiff0, plant.q_measured(), 0.0, cfg.expert.pedestal_xy, 0U);
    bool reached_carry = false;
    for (int tick = 0; tick < kMaxExpertTicks && !expert.is_resting(); ++tick) {
        const double now_s = static_cast<double>(tick) * dt_s;
        const bool carrying = (expert.phase() == EpisodePhase::kCarryToBin);
        reached_carry = reached_carry || carrying;
        tracker.update_kinematics(now_s, plant.q_measured(),
                                  carrying ? empty_grip : plant.fingers_m(),
                                  shield.applied_force_n());
        tracker.update_observation(plant.observe_camera(now_s), !carrying);

        const auto haptic = tracker.evaluate(now_s);
        const auto out = expert.tick(now_s, plant.q_measured(), haptic);
        if (out.clear_haptic_reference) {
            tracker.clear_reference();
        }
        if (out.emit_new_trajectory) {
            plant.follow_path(
                shield.command_arm_path(out.trajectory, plant.q_measured()).trajectory, now_s);
        }
        const bool in_carry = kin.is_in_carry_zone(plant.q_measured(), cfg.carry_z, cfg.carry_yaw);
        const auto force = shield.step_force(out.requested_force_n, haptic, in_carry, true, now_s);
        plant.step(dt_s, now_s + dt_s, force.safe_force_n);
        if (expert.phase() == EpisodePhase::kFailed) {
            EXPECT_EQ(out.failure_code, "GRIP_LOST");
            EXPECT_NEAR(out.requested_force_n, cfg.open_force, kTightTol);
        }
    }
    EXPECT_TRUE(reached_carry);
    EXPECT_EQ(expert.phase(), EpisodePhase::kFailed);
}

/**
 * Purpose:    Proves HapticTracker + SimplexShield maintain 100% forward safety invariance across
 *             80 adversarial chaos-policy fuzz episodes with sensor dropouts and wild actions.
 * Input:      None.
 * Output:     None.
 * Complexity: O(E * T) over E = 80 episodes.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, ChaosPolicy80AdversarialEpisodesNeverViolateSimplexInvariants) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    std::mt19937 rng(kChaosRngSeed);

    for (std::uint32_t ep = 0; ep < kChaosEpisodeCount; ++ep) {
        run_chaos_episode(ep, cfg, kin, tracker, shield, rng);
    }
}

/**
 * Purpose:    Proves the 1 kHz gripper centering law conserves total squeeze under lateral slosh,
 *             disables lateral PD while opening, and opens on timeout or NaN command.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(ExpertAndFuzzTest, OneKhzGripperCenteringLawPreservesSqueezeAndTripsWatchdog) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);

    const auto sq =
        compute_gripper_efforts(cfg, true, kSqueezeTestForceN, kFreshCmdAgeS, kTestLeftWideM,
                                kTestRightNarrowM, kTestLeftVelMps, kTestRightVelMps);
    EXPECT_FALSE(sq.watchdog_tripped);
    EXPECT_NEAR(sq.left_effort_n + sq.right_effort_n, kTwoSidesScale * kSqueezeTestForceN,
                kTightTol);
    EXPECT_LT(sq.left_effort_n, sq.right_effort_n);

    const auto op = compute_gripper_efforts(cfg, true, cfg.open_force, kFreshCmdAgeS,
                                            kTestOpenLeftM, kTestOpenRightM, 0.0, 0.0);
    EXPECT_FALSE(op.watchdog_tripped);
    EXPECT_NEAR(op.left_effort_n, -cfg.open_force, kTightTol);
    EXPECT_NEAR(op.right_effort_n, -cfg.open_force, kTightTol);

    verify_gripper_watchdog_cases(cfg);
}

}  // namespace
