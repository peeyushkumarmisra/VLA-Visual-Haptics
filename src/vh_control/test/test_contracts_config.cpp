/**
 * test_contracts_config.cpp
 * What:  Checks that C++ enums match the ROS 2 messages, that root params.yaml loads tunable and
 *        fixed blocks cleanly, and that broken configs fail loudly in Release builds too.
 * Core:  none
 * Shell: read_params_yaml, all tests
 */

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_interfaces/msg/executor_status.hpp"
#include "vh_interfaces/msg/probe_observation.hpp"
#include "vh_interfaces/srv/start_episode.hpp"

namespace vh_control::core {
namespace {

using ExecutorStatusMsg = vh_interfaces::msg::ExecutorStatus;
using ProbeObsMsg = vh_interfaces::msg::ProbeObservation;
using StartReqMsg = vh_interfaces::srv::StartEpisode::Request;

#ifndef VH_PARAMS_YAML_PATH
#error "VH_PARAMS_YAML_PATH must be defined by CMakeLists.txt"
#endif

// NEGATIVE SPACE
static_assert(static_cast<std::uint8_t>(ProbeStatus::kValid) == ProbeObsMsg::STATUS_VALID);
static_assert(static_cast<std::uint8_t>(ProbeStatus::kNotFound) == ProbeObsMsg::STATUS_NOT_FOUND);
static_assert(static_cast<std::uint8_t>(ProbeStatus::kOccluded) == ProbeObsMsg::STATUS_OCCLUDED);
static_assert(static_cast<std::uint8_t>(ProbeStatus::kFovClipped) ==
              ProbeObsMsg::STATUS_FOV_CLIPPED);

static_assert(static_cast<std::uint8_t>(ShieldRule::kNone) == ExecutorStatusMsg::RULE_NONE);
static_assert(static_cast<std::uint8_t>(ShieldRule::kForceCap) ==
              ExecutorStatusMsg::RULE_FORCE_CAP);
static_assert(static_cast<std::uint8_t>(ShieldRule::kPreLatchCap) ==
              ExecutorStatusMsg::RULE_PRE_LATCH_CAP);
static_assert(static_cast<std::uint8_t>(ShieldRule::kStaleHold) ==
              ExecutorStatusMsg::RULE_STALE_HOLD);
static_assert(static_cast<std::uint8_t>(ShieldRule::kSlipFloor) ==
              ExecutorStatusMsg::RULE_SLIP_FLOOR);
static_assert(static_cast<std::uint8_t>(ShieldRule::kSoftOvergrip) ==
              ExecutorStatusMsg::RULE_SOFT_OVERGRIP);

static_assert(static_cast<std::uint8_t>(StiffnessClass::kSoft) ==
              ExecutorStatusMsg::STIFFNESS_SOFT);
static_assert(static_cast<std::uint8_t>(StiffnessClass::kStiff) ==
              ExecutorStatusMsg::STIFFNESS_STIFF);
static_assert(static_cast<std::uint8_t>(StiffnessClass::kUnknown) ==
              ExecutorStatusMsg::CLASS_UNKNOWN);

static_assert(static_cast<std::uint8_t>(MassClass::kLight) == ExecutorStatusMsg::MASS_LIGHT);
static_assert(static_cast<std::uint8_t>(MassClass::kHeavy) == ExecutorStatusMsg::MASS_HEAVY);
static_assert(static_cast<std::uint8_t>(MassClass::kUnknown) == ExecutorStatusMsg::CLASS_UNKNOWN);

static_assert(static_cast<std::uint8_t>(BinId::kBlue) == ExecutorStatusMsg::BIN_BLUE);
static_assert(static_cast<std::uint8_t>(BinId::kRed) == ExecutorStatusMsg::BIN_RED);
static_assert(static_cast<std::uint8_t>(BinId::kUnknown) == ExecutorStatusMsg::CLASS_UNKNOWN);

static_assert(static_cast<std::uint8_t>(ExecutionMode::kExpert) == ExecutorStatusMsg::MODE_EXPERT);
static_assert(static_cast<std::uint8_t>(ExecutionMode::kPolicy) == ExecutorStatusMsg::MODE_POLICY);

static_assert(static_cast<std::uint8_t>(EpisodePhase::kIdle) == ExecutorStatusMsg::PHASE_IDLE);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kHoming) == ExecutorStatusMsg::PHASE_HOMING);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kApproach) ==
              ExecutorStatusMsg::PHASE_APPROACH);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kPinchProbe) ==
              ExecutorStatusMsg::PHASE_PINCH_PROBE);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kMicroLift) ==
              ExecutorStatusMsg::PHASE_MICRO_LIFT);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kCarryToBin) ==
              ExecutorStatusMsg::PHASE_CARRY_TO_BIN);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kRelease) ==
              ExecutorStatusMsg::PHASE_RELEASE);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kRetreat) ==
              ExecutorStatusMsg::PHASE_RETREAT);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kDone) == ExecutorStatusMsg::PHASE_DONE);
static_assert(static_cast<std::uint8_t>(EpisodePhase::kFailed) == ExecutorStatusMsg::PHASE_FAILED);

static_assert(static_cast<std::uint8_t>(PromptId::kStiff0) == StartReqMsg::PROMPT_P_STIFF_0);
static_assert(static_cast<std::uint8_t>(PromptId::kStiff1) == StartReqMsg::PROMPT_P_STIFF_1);
static_assert(static_cast<std::uint8_t>(PromptId::kMass0) == StartReqMsg::PROMPT_P_MASS_0);
static_assert(static_cast<std::uint8_t>(PromptId::kMass1) == StartReqMsg::PROMPT_P_MASS_1);

/**
 * Purpose:    Reads raw params.yaml text from disk so negative-space tests can corrupt it.
 * Input:      None.
 * Output:     string, full content of params.yaml.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    ContractViolationError when VH_PARAMS_YAML_PATH cannot be opened.
 */
std::string read_params_yaml() {
    const std::filesystem::path path(VH_PARAMS_YAML_PATH);
    std::ifstream in(path);
    // CONTRACT
    invariant(in.is_open(), "Unable to read VH_PARAMS_YAML_PATH: " + path.string());
    std::ostringstream buf;
    buf << in.rdbuf();
    return buf.str();
}

/**
 * Purpose:    Proves root params.yaml loads tunable and fixed sections and routes every prompt.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    None.
 */
TEST(ContractsAndConfigTest, ValidMasterSpecLoadsAndRoutesAllPrompts) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    EXPECT_EQ(cfg.arm_dof, static_cast<int>(kArmDof));
    EXPECT_EQ(cfg.finger_dof, static_cast<int>(kFingerDof));
    EXPECT_GT(cfg.max_squeeze_force, cfg.probe_force);
    EXPECT_GT(cfg.centering_stiffness, 0.0);
    EXPECT_GE(cfg.border_margin, cfg.perception.min_border_margin);
    EXPECT_EQ(cfg.perception.tile_width, cfg.contact_faces * cfg.perception.tile_height);

    const auto& r_stiff0 = cfg.prompt_rule(PromptId::kStiff0);
    EXPECT_EQ(r_stiff0.target_bin_for(StiffnessClass::kSoft, MassClass::kHeavy), BinId::kBlue);
    EXPECT_EQ(r_stiff0.target_bin_for(StiffnessClass::kStiff, MassClass::kLight), BinId::kRed);

    const auto& r_mass1 = cfg.prompt_rule(PromptId::kMass1);
    EXPECT_EQ(r_mass1.target_bin_for(StiffnessClass::kSoft, MassClass::kLight), BinId::kRed);
    EXPECT_EQ(r_mass1.target_bin_for(StiffnessClass::kSoft, MassClass::kHeavy), BinId::kBlue);
}

/**
 * Purpose:    Proves deleting a tunable key stops startup and names that exact key in the error.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    Expects `max_squeeze_force:` to appear on its own line in params.yaml.
 */
TEST(ContractsAndConfigTest, MissingKeyFailsLoudlyWithZeroHiddenDefaults) {
    const std::string raw = read_params_yaml();
    const std::size_t pos = raw.find("max_squeeze_force:");
    ASSERT_NE(pos, std::string::npos);
    const std::size_t line_start = raw.rfind('\n', pos);
    const std::size_t eol = raw.find('\n', pos);
    ASSERT_NE(line_start, std::string::npos);
    ASSERT_NE(eol, std::string::npos);
    const std::string broken = raw.substr(0, line_start) + raw.substr(eol);
    try {
        (void)SystemConfig::from_yaml_text(broken);
        FAIL() << "Expected ContractViolationError for missing max_squeeze_force";
    } catch (const ContractViolationError& err) {
        EXPECT_NE(std::string(err.what()).find("max_squeeze_force"), std::string::npos);
    }
}

/**
 * Purpose:    Proves a float for an integer key and a duplicated YAML block are both rejected.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    Searches for `border_margin: 2` in params.yaml.
 */
TEST(ContractsAndConfigTest, WrongTypeAndDuplicateKeysAreRejected) {
    const std::string target = "border_margin: 2";
    const std::string replacement = "border_margin: 2.7";
    std::string float_for_int = read_params_yaml();
    const std::size_t pos = float_for_int.find(target);
    ASSERT_NE(pos, std::string::npos);
    float_for_int.replace(pos, target.size(), replacement);
    EXPECT_THROW((void)SystemConfig::from_yaml_text(float_for_int), ContractViolationError);

    const std::string dup_key = read_params_yaml() + "\nshared_contracts:\n    ros__parameters:\n";
    EXPECT_THROW((void)SystemConfig::from_yaml_text(dup_key), ContractViolationError);
}

/**
 * Purpose:    Proves tuning probe_force too high is refused when heavy blocks stop slipping.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    None.
 */
TEST(ContractsAndConfigTest, CoulombPhysicsViolationIsRejected) {
    auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const double over_probe =
        (cfg.probe_force + cfg.soft_carry_force) / static_cast<double>(cfg.contact_faces);
    cfg.probe_force = over_probe;
    cfg.soft_probe_max_force = over_probe;
    EXPECT_THROW(cfg.validate(), ContractViolationError);
}

/**
 * Purpose:    Proves broken policy completion and expert path settings are refused.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    None.
 */
TEST(ContractsAndConfigTest, InvalidPolicyCompletionAndPathSettingsAreRejected) {
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    auto past_last_rise = cfg;
    past_last_rise.expert.policy_retreat_rise_idx = past_last_rise.expert.retreat_rise_steps;
    EXPECT_THROW(past_last_rise.validate(), ContractViolationError);
    auto no_sampling = cfg;
    no_sampling.expert.path_sample_time = 0.0;
    EXPECT_THROW(no_sampling.validate(), ContractViolationError);
    auto tight_path_guard = cfg;
    tight_path_guard.path_windup_guard = 0.0;
    EXPECT_THROW(tight_path_guard.validate(), ContractViolationError);
}

/**
 * Purpose:    Proves NaN, Inf and undecided classes are stopped before any motor calculation.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    None.
 */
TEST(ContractsAndConfigTest, NonFiniteNumbersAndUndecidedClassesAreRejected) {
    EXPECT_THROW(require_finite(std::numeric_limits<double>::quiet_NaN(), "q"),
                 ContractViolationError);
    EXPECT_THROW(require_finite(std::numeric_limits<double>::infinity(), "force"),
                 ContractViolationError);
    EXPECT_THROW((void)opposite_bin(BinId::kUnknown), ContractViolationError);
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    EXPECT_THROW((void)cfg.prompt_rule(PromptId::kStiff0)
                     .target_bin_for(StiffnessClass::kUnknown, MassClass::kLight),
                 ContractViolationError);
}

}  // namespace
}  // namespace vh_control::core
