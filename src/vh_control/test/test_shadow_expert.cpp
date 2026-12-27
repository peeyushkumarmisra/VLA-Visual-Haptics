/**
 * test_shadow_expert.cpp
 * What:  Tests of the labelling expert (DAgger): same labels as the real expert on its own path,
 *        labels back to the path from outside, full episodes driven only by the labels, and no
 *        valid label once the block is lost.
 * Core:  ShadowExpertTest GTest suite
 * Shell: Loads params.yaml and the expanded robot URDF on disk.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "vh_control/core/expert_fsm.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/mock_plant.hpp"
#include "vh_control/core/simplex_shield.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace {

using vh_control::core::ArmMove;
using vh_control::core::BinId;
using vh_control::core::ContractViolationError;
using vh_control::core::EpisodePhase;
using vh_control::core::ExpertFsm;
using vh_control::core::ExpertTickOutput;
using vh_control::core::HapticSnapshot;
using vh_control::core::HapticTracker;
using vh_control::core::JointAngles;
using vh_control::core::kArmDof;
using vh_control::core::kPromptCount;
using vh_control::core::MassClass;
using vh_control::core::MockPlant;
using vh_control::core::MysteryBlockTruth;
using vh_control::core::PromptId;
using vh_control::core::ShadowInput;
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

constexpr int kMaxTicks = 3000;
constexpr int kCameraStrideTicks = 2;
constexpr int kPathSamples = 40;
constexpr std::uint32_t kRegimeCount = 4U;
constexpr std::uint32_t kPlantSeed = 77U;
constexpr double kSoftNpm = 400.0;
constexpr double kStiffNpm = 4000.0;
constexpr double kLightKg = 0.08;
constexpr double kHeavyKg = 0.45;
constexpr double kExactTol = 1.0e-6;
constexpr double kOffPathRad = 0.10;
constexpr double kHalf = 0.5;
constexpr double kOvergripN = 5.0;
constexpr double kSameLabelRad = 0.005;
constexpr double kSameForceN = 0.01;
constexpr double kMinSameShare = 0.7;
constexpr double kWorstSwitchRad = 0.15;
constexpr double kMilli = 1000.0;

/** One policy decision: joint steps in rad and requested grip force in N. */
struct PolicyAction {
    JointAngles dq{0.0, 0.0, 0.0, 0.0};
    double force_n{0.0};
};

/** Everything one shadowed episode needs, driven by a policy function every policy period. */
class ShadowRig {
  public:
    /**
     * Purpose:    Starts a shadowed episode on a mock plant that already is at home.
     * Input:      block MysteryBlockTruth and prompt PromptId.
     * Output:     Ready rig at time 0 s.
     * Complexity: O(I) IK iterations.
     * Hazards:    None.
     */
    ShadowRig(const MysteryBlockTruth& block, PromptId prompt)
        : cfg(SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH)),
          kin(UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH)),
          expert(cfg, kin),
          tracker(cfg),
          shield(cfg, kin),
          plant(cfg, kin, block, kPlantSeed) {
        tracker.reset();
        shield.reset(plant.q_measured());
        expert.start_episode(1U, prompt, plant.q_measured(), 0.0, cfg.expert.pedestal_xy, 0U);
        expert.begin_shadow(shield.q_cmd(), 0.0);
        q_from = shield.q_cmd();
        force_n = cfg.open_force;
    }

    /**
     * Purpose:    Advances everything by one control tick. On a policy tick the policy acts first,
     *             with the label of the previous tick.
     * Input:      policy callable from ExpertTickOutput and commanded pose to PolicyAction.
     * Output:     None, label holds the newest expert label.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    template <typename Policy>
    void step(const Policy& policy) {
        const double dt_s = 1.0 / cfg.control_rate;
        const double period_s = 1.0 / cfg.policy_rate;
        const int stride = static_cast<int>(std::llround(cfg.control_rate / cfg.policy_rate));
        const double limit = cfg.expert.max_policy_step;
        const double now_s = static_cast<double>(tick) * dt_s;

        tracker.update_kinematics(now_s, plant.q_measured(), plant.fingers_m(),
                                  shield.applied_force_n());
        if (tick % kCameraStrideTicks == 0) {
            tracker.update_observation(plant.observe_camera(now_s, true), true);
        }
        if (tick > 0 && tick % stride == 0) {
            q_from = shield.q_cmd();
            const PolicyAction action = policy(label, q_from);
            force_n = action.force_n;
            const auto cmd = shield.step_policy_arm(action.dq, {limit, limit, limit, limit},
                                                    plant.q_measured(), period_s);
            plant.command_trajectory(cmd.q_cmd_rad, period_s, now_s);
        }
        const auto haptic = tracker.evaluate(now_s);
        const bool in_carry = kin.is_in_carry_zone(plant.q_measured(), cfg.carry_z, cfg.carry_yaw);
        const auto force = shield.step_force(force_n, haptic, in_carry, true, now_s);

        const double part = static_cast<double>(tick % stride) / static_cast<double>(stride);
        ShadowInput input;
        for (std::size_t j = 0; j < kArmDof; ++j) {
            input.q_cmd[j] = q_from[j] + (part * (shield.q_cmd()[j] - q_from[j]));
        }
        input.q_measured = plant.q_measured();
        input.haptic = haptic;
        input.requested_force_n = force_n;
        input.applied_force_n = force.safe_force_n;
        label = expert.tick_shadow(now_s, input);
        if (label.clear_haptic_reference) {
            tracker.clear_reference();
        }
        plant.step(dt_s, now_s + dt_s, force.safe_force_n);
        ++tick;
    }

    SystemConfig cfg;
    UrdfKinematics kin;
    ExpertFsm expert;
    HapticTracker tracker;
    SimplexShield shield;
    MockPlant plant;
    ExpertTickOutput label{};
    JointAngles q_from{0.0, 0.0, 0.0, 0.0};
    double force_n{0.0};
    int tick{0};
};

/**
 * Purpose:    Builds the policy that does exactly what the label says.
 * Input:      out ExpertTickOutput and q_cmd (4,) double rad.
 * Output:     PolicyAction.
 * Complexity: O(kArmDof) time, O(1) memory.
 * Hazards:    None.
 */
PolicyAction follow_label(const ExpertTickOutput& out, const JointAngles& q_cmd) {
    PolicyAction action;
    for (std::size_t j = 0; j < kArmDof; ++j) {
        action.dq[j] = out.q_label[j] - q_cmd[j];
    }
    action.force_n = out.requested_force_n;
    return action;
}

/**
 * Purpose:    Builds one of the four block kinds.
 * Input:      regime uint32 in [0, 3].
 * Output:     MysteryBlockTruth.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
MysteryBlockTruth make_block(std::uint32_t regime) {
    MysteryBlockTruth block;
    const bool soft = (regime % 2U) == 0U;
    const bool light = regime < 2U;
    block.true_stiffness = soft ? StiffnessClass::kSoft : StiffnessClass::kStiff;
    block.true_mass = light ? MassClass::kLight : MassClass::kHeavy;
    block.stiffness_k_npm = soft ? kSoftNpm : kStiffNpm;
    block.mass_kg = light ? kLightKg : kHeavyKg;
    return block;
}

/** What the 5 Hz recorder sees in one sample of a real expert episode, plus the shadow label. */
struct RecordedSample {
    JointAngles q_cmd{0.0, 0.0, 0.0, 0.0};
    double force_n{0.0};
    ExpertTickOutput label{};
};

/**
 * Purpose:    Runs the real expert on the mock plant while a shadow expert watches it.
 * Input:      block MysteryBlockTruth.
 * Output:     vector of RecordedSample at policy rate, from the approach to the end.
 * Complexity: O(T) time and memory, T = ticks.
 * Hazards:    None.
 */
std::vector<RecordedSample> record_expert_with_shadow(const MysteryBlockTruth& block) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    ExpertFsm expert(cfg, kin);
    ExpertFsm shadow(cfg, kin);
    HapticTracker tracker(cfg);
    SimplexShield shield(cfg, kin);
    MockPlant plant(cfg, kin, block, kPlantSeed);
    const double dt_s = 1.0 / cfg.control_rate;
    const int stride = static_cast<int>(std::llround(cfg.control_rate / cfg.policy_rate));
    const auto& xy = cfg.expert.pedestal_xy;
    tracker.reset();
    shield.reset(plant.q_measured());
    expert.start_episode(1U, PromptId::kMass0, plant.q_measured(), 0.0, xy, 0U);
    shadow.start_episode(1U, PromptId::kMass0, plant.q_measured(), 0.0, xy, 0U);

    std::vector<RecordedSample> log;
    bool watching = false;
    for (int tick = 0; tick < kMaxTicks && !expert.is_resting(); ++tick) {
        const double now_s = static_cast<double>(tick) * dt_s;
        tracker.update_kinematics(now_s, plant.q_measured(), plant.fingers_m(),
                                  shield.applied_force_n());
        if (tick % kCameraStrideTicks == 0) {
            const bool touching = expert.phase() == EpisodePhase::kPinchProbe ||
                                  expert.phase() == EpisodePhase::kMicroLift;
            tracker.update_observation(plant.observe_camera(now_s, true), touching);
        }
        const auto haptic = tracker.evaluate(now_s);
        const auto out = expert.tick(now_s, plant.q_measured(), haptic);
        if (out.clear_haptic_reference) {
            tracker.clear_reference();
        }
        if (out.emit_new_trajectory) {
            plant.follow_path(
                shield.command_arm_path(out.trajectory, plant.q_measured()).trajectory, now_s);
        }
        const auto arm =
            out.following_path
                ? shield.track_arm_path(out.path_elapsed_s, plant.q_measured(), dt_s)
                : shield.command_arm_waypoint(out.q_ref_smooth, plant.q_measured(), dt_s);
        const bool in_carry = kin.is_in_carry_zone(plant.q_measured(), cfg.carry_z, cfg.carry_yaw);
        const auto force = shield.step_force(out.requested_force_n, haptic, in_carry, true, now_s);

        if (!watching && out.phase == EpisodePhase::kApproach) {
            shadow.begin_shadow(arm.q_cmd_rad, now_s);
            watching = true;
        }
        if (watching) {
            const ShadowInput input{arm.q_cmd_rad, plant.q_measured(), haptic,
                                    out.requested_force_n, force.safe_force_n};
            const auto label = shadow.tick_shadow(now_s, input);
            if (tick % stride == 0) {
                log.push_back(RecordedSample{arm.q_cmd_rad, force.safe_force_n, label});
            }
        }
        plant.step(dt_s, now_s + dt_s, force.safe_force_n);
    }
    return log;
}

/**
 * Purpose:    Proves that states on the first clean move get exactly the label of the real expert,
 *             the clean pose one policy period later, and that progress never goes back.
 * Input:      None.
 * Output:     None.
 * Complexity: O(S) time, S = samples along the path.
 * Hazards:    None.
 */
TEST(ShadowExpertTest, StatesOnTheCleanPathGetTheLabelsOfTheExpert) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    ExpertFsm expert(cfg, kin);
    expert.start_episode(1U, PromptId::kMass0, cfg.pose_home, 0.0, cfg.expert.pedestal_xy, 0U);
    expert.begin_shadow(cfg.pose_home, 0.0);
    const ArmMove move{
        cfg.pose_home, expert.waypoints().pregrasp, {}, cfg.expert.pregrasp_duration, 0.0};
    const double period_s = 1.0 / cfg.policy_rate;

    ShadowInput input;
    input.requested_force_n = cfg.open_force;
    input.applied_force_n = cfg.open_force;
    for (int k = 0; k < kPathSamples; ++k) {
        const double t = move.duration_s * static_cast<double>(k) / (kPathSamples + 1);
        input.q_cmd = move.clean_pose(t);
        input.q_measured = input.q_cmd;
        EXPECT_NEAR(move.closest_time(input.q_cmd), t, kExactTol);
        const auto out = expert.tick_shadow(t, input);
        if (out.step_label != "pregrasp") {
            break;
        }
        ASSERT_TRUE(out.label_valid);
        EXPECT_NEAR(out.requested_force_n, cfg.open_force, kExactTol);
        for (std::size_t j = 0; j < kArmDof; ++j) {
            EXPECT_NEAR(out.q_label[j], move.clean_pose(t + period_s)[j], kExactTol);
            EXPECT_NEAR(out.q_ref_smooth[j], input.q_cmd[j], kExactTol);
        }
    }

    ExpertFsm waiting(cfg, kin);
    waiting.start_episode(1U, PromptId::kMass0, cfg.pose_home, 0.0, cfg.expert.pedestal_xy, 0U);
    waiting.begin_shadow(cfg.pose_home, 0.0);
    input.q_cmd = move.clean_pose(kHalf * move.duration_s);
    const auto ahead = waiting.tick_shadow(0.0, input);
    input.q_cmd = cfg.pose_home;
    const auto back = waiting.tick_shadow(period_s, input);
    for (std::size_t j = 0; j < kArmDof; ++j) {
        EXPECT_NEAR(back.q_label[j], ahead.q_label[j], kExactTol);
    }
}

/**
 * Purpose:    Proves the shadow copies the real expert through a whole episode when it watches the
 *             arm of that expert: same pose and force labels as the recorder would store, except
 *             for single samples where the expert switches to its next step.
 * Input:      None.
 * Output:     None, records the share of equal labels as test properties.
 * Complexity: O(E * T) time, E = 4 block kinds.
 * Hazards:    At a switch the shadow trails by one sample: force changes one sample later, and
 *             the 0.22 s retreat rises differ most because they are as short as one sample.
 */
TEST(ShadowExpertTest, ShadowOfTheRealExpertRepeatsItsLabels) {
    int samples = 0;
    int same_pose = 0;
    int same_force = 0;
    double worst_rad = 0.0;
    for (std::uint32_t regime = 0; regime < kRegimeCount; ++regime) {
        const auto log = record_expert_with_shadow(make_block(regime));
        for (std::size_t k = 0; k + 1U < log.size(); ++k) {
            ASSERT_TRUE(log[k].label.label_valid) << log[k].label.step_label;
            double error_rad = 0.0;
            for (std::size_t j = 0; j < kArmDof; ++j) {
                error_rad =
                    std::max(error_rad, std::abs(log[k].label.q_label[j] - log[k + 1U].q_cmd[j]));
            }
            ++samples;
            worst_rad = std::max(worst_rad, error_rad);
            same_pose += error_rad < kSameLabelRad ? 1 : 0;
            same_force +=
                std::abs(log[k].label.requested_force_n - log[k + 1U].force_n) < kSameForceN ? 1
                                                                                             : 0;
        }
    }
    RecordProperty("samples", samples);
    RecordProperty("same_pose", same_pose);
    RecordProperty("same_force", same_force);
    RecordProperty("worst_pose_error_mrad", static_cast<int>(worst_rad * kMilli));
    EXPECT_GT(same_pose, kMinSameShare * samples);
    EXPECT_GT(same_force, kMinSameShare * samples);
    EXPECT_LT(worst_rad, kWorstSwitchRad);
}

/**
 * Purpose:    Proves that a state pushed off the path is labelled with a pose on the path, ahead
 *             of the closest point, so the step reduces the error of every pushed joint.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
TEST(ShadowExpertTest, OffPathStateIsLabelledBackToThePath) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    for (const double push : {kOffPathRad, -kOffPathRad}) {
        ExpertFsm expert(cfg, kin);
        expert.start_episode(1U, PromptId::kMass0, cfg.pose_home, 0.0, cfg.expert.pedestal_xy, 0U);
        expert.begin_shadow(cfg.pose_home, 0.0);
        const ArmMove move{
            cfg.pose_home, expert.waypoints().pregrasp, {}, cfg.expert.pregrasp_duration, 0.0};
        ShadowInput input;
        input.requested_force_n = cfg.open_force;
        input.applied_force_n = cfg.open_force;
        input.q_cmd = move.clean_pose(kHalf * move.duration_s);
        input.q_cmd[0] += push;
        input.q_measured = input.q_cmd;
        const auto out = expert.tick_shadow(0.0, input);

        ASSERT_TRUE(out.label_valid);
        EXPECT_LT((out.q_label[0] - input.q_cmd[0]) * push, 0.0);
        const double t_label = move.closest_time(out.q_label);
        EXPECT_GT(t_label, move.closest_time(input.q_cmd));
        for (std::size_t j = 0; j < kArmDof; ++j) {
            EXPECT_NEAR(out.q_label[j], move.clean_pose(t_label)[j], kExactTol);
        }
    }
}

/**
 * Purpose:    Proves the labels alone solve the task: a policy that follows them walks through all
 *             phases, judges the block right and puts it into the right bin, for every prompt and
 *             block kind.
 * Input:      None.
 * Output:     None.
 * Complexity: O(E * T) time, E = 16 episodes.
 * Hazards:    None.
 */
TEST(ShadowExpertTest, PolicyThatFollowsTheLabelsSortsEveryBlockKind) {
    const std::set<EpisodePhase> wanted{EpisodePhase::kApproach,  EpisodePhase::kPinchProbe,
                                        EpisodePhase::kMicroLift, EpisodePhase::kCarryToBin,
                                        EpisodePhase::kRelease,   EpisodePhase::kRetreat,
                                        EpisodePhase::kDone};
    for (std::uint32_t ep = 0; ep < kRegimeCount * static_cast<std::uint32_t>(kPromptCount); ++ep) {
        SCOPED_TRACE(ep);
        const MysteryBlockTruth block = make_block(ep % kRegimeCount);
        const auto prompt = static_cast<PromptId>(ep / kRegimeCount);
        ShadowRig rig(block, prompt);
        std::set<EpisodePhase> seen;
        while (rig.tick < kMaxTicks && !rig.expert.is_resting()) {
            rig.step(follow_label);
            seen.insert(rig.label.phase);
            ASSERT_TRUE(rig.label.label_valid) << rig.label.step_label << rig.label.failure_code;
        }
        EXPECT_EQ(seen, wanted) << "stopped in " << rig.label.step_label;
        EXPECT_LT(rig.tick, rig.cfg.expert.max_policy_steps * 10);
        EXPECT_EQ(rig.label.decided_stiffness, block.true_stiffness);
        EXPECT_EQ(rig.label.decided_mass, block.true_mass);
        EXPECT_EQ(rig.plant.landed_bin(), rig.cfg.prompt_rule(prompt).target_bin_for(
                                              block.true_stiffness, block.true_mass));
    }
}

/**
 * Purpose:    Proves that the expert never judges the weight while the policy squeezes harder than
 *             the probe, because a heavy block would not slip and look light.
 * Input:      None.
 * Output:     None.
 * Complexity: O(T) time, T = ticks.
 * Hazards:    None.
 */
TEST(ShadowExpertTest, TooMuchForceGivesNoWeightJudgement) {
    ShadowRig rig(make_block(3U), PromptId::kMass0);
    const auto squeeze_hard = [](const ExpertTickOutput& out, const JointAngles& q_cmd) {
        PolicyAction action = follow_label(out, q_cmd);
        if (out.phase == EpisodePhase::kMicroLift) {
            action.force_n = kOvergripN;
        }
        return action;
    };
    while (rig.tick < kMaxTicks && !rig.expert.is_resting()) {
        rig.step(squeeze_hard);
    }
    EXPECT_EQ(rig.label.phase, EpisodePhase::kMicroLift);
    EXPECT_EQ(rig.label.decided_mass, MassClass::kUnknown);
    EXPECT_NEAR(rig.label.requested_force_n, rig.cfg.probe_force, kExactTol);
}

/**
 * Purpose:    Proves labels end for good when the policy opens during the carry, or when the
 *             fingers close on nothing, and that a new episode can start after stop().
 * Input:      None.
 * Output:     None.
 * Complexity: O(T) time, T = ticks.
 * Hazards:    None.
 */
TEST(ShadowExpertTest, LostBlockMakesEveryLaterLabelInvalid) {
    for (const bool policy_opens : {true, false}) {
        SCOPED_TRACE(policy_opens);
        ShadowRig rig(make_block(0U), PromptId::kMass0);
        while (rig.tick < kMaxTicks && rig.label.step_label != "swing_to_bin") {
            rig.step(follow_label);
        }
        ASSERT_EQ(rig.label.step_label, "swing_to_bin");
        ASSERT_TRUE(rig.label.label_valid);

        ShadowInput input;
        input.q_cmd = rig.shield.q_cmd();
        input.q_measured = rig.plant.q_measured();
        input.requested_force_n = policy_opens ? rig.cfg.open_force : rig.cfg.soft_carry_force;
        input.applied_force_n = input.requested_force_n;
        input.haptic.grip_lost = !policy_opens;
        const double now_s = static_cast<double>(rig.tick) / rig.cfg.control_rate;
        const auto lost = rig.expert.tick_shadow(now_s, input);
        EXPECT_FALSE(lost.label_valid);
        EXPECT_EQ(lost.phase, EpisodePhase::kFailed);
        EXPECT_EQ(lost.failure_code, policy_opens ? "BLOCK_RELEASED" : "GRIP_LOST");

        input.haptic = HapticSnapshot{};
        input.applied_force_n = rig.cfg.soft_carry_force;
        EXPECT_FALSE(rig.expert.tick_shadow(now_s, input).label_valid);
        rig.expert.stop();
        EXPECT_NO_THROW(rig.expert.start_episode(2U, PromptId::kMass0, rig.cfg.pose_home, now_s,
                                                 rig.cfg.expert.pedestal_xy, 0U));
        EXPECT_THROW((void)rig.expert.tick_shadow(now_s, input), ContractViolationError);
    }
}

}  // namespace
