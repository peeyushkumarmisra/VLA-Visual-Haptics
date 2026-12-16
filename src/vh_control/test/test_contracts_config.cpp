/**
 * test_contracts_config.cpp
 * What:  Checks that C++ enums match the ROS 2 messages, that the real config loads, and that
 *        broken configs fail, in Release builds too.
 * Core:  none
 * Shell: read_master_toml, all tests
 */

#include <gtest/gtest.h>

#include <cmath>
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

// NEGATIVE SPACE
static_assert(static_cast<uint8_t>(ProbeStatus::kValid) == ProbeObsMsg::STATUS_VALID);
static_assert(static_cast<uint8_t>(ProbeStatus::kNotFound) == ProbeObsMsg::STATUS_NOT_FOUND);
static_assert(static_cast<uint8_t>(ProbeStatus::kOccluded) == ProbeObsMsg::STATUS_OCCLUDED);
static_assert(static_cast<uint8_t>(ProbeStatus::kFovClipped) == ProbeObsMsg::STATUS_FOV_CLIPPED);

static_assert(static_cast<uint8_t>(ShieldRule::kNone) == ExecutorStatusMsg::RULE_NONE);
static_assert(static_cast<uint8_t>(ShieldRule::kForceCap) == ExecutorStatusMsg::RULE_FORCE_CAP);
static_assert(static_cast<uint8_t>(ShieldRule::kPreLatchCap) ==
              ExecutorStatusMsg::RULE_PRE_LATCH_CAP);
static_assert(static_cast<uint8_t>(ShieldRule::kStaleHold) == ExecutorStatusMsg::RULE_STALE_HOLD);
static_assert(static_cast<uint8_t>(ShieldRule::kSlipFloor) == ExecutorStatusMsg::RULE_SLIP_FLOOR);
static_assert(static_cast<uint8_t>(ShieldRule::kSoftOvergrip) ==
              ExecutorStatusMsg::RULE_SOFT_OVERGRIP);

static_assert(static_cast<uint8_t>(StiffnessClass::kSoft) == ExecutorStatusMsg::STIFFNESS_SOFT);
static_assert(static_cast<uint8_t>(StiffnessClass::kStiff) == ExecutorStatusMsg::STIFFNESS_STIFF);
static_assert(static_cast<uint8_t>(StiffnessClass::kUnknown) == ExecutorStatusMsg::CLASS_UNKNOWN);

static_assert(static_cast<uint8_t>(MassClass::kLight) == ExecutorStatusMsg::MASS_LIGHT);
static_assert(static_cast<uint8_t>(MassClass::kHeavy) == ExecutorStatusMsg::MASS_HEAVY);
static_assert(static_cast<uint8_t>(MassClass::kUnknown) == ExecutorStatusMsg::CLASS_UNKNOWN);

static_assert(static_cast<uint8_t>(BinId::kBlue) == ExecutorStatusMsg::BIN_BLUE);
static_assert(static_cast<uint8_t>(BinId::kRed) == ExecutorStatusMsg::BIN_RED);
static_assert(static_cast<uint8_t>(BinId::kUnknown) == ExecutorStatusMsg::CLASS_UNKNOWN);

static_assert(static_cast<uint8_t>(ExecutionMode::kExpert) == ExecutorStatusMsg::MODE_EXPERT);
static_assert(static_cast<uint8_t>(ExecutionMode::kPolicy) == ExecutorStatusMsg::MODE_POLICY);

static_assert(static_cast<uint8_t>(EpisodePhase::kIdle) == ExecutorStatusMsg::PHASE_IDLE);
static_assert(static_cast<uint8_t>(EpisodePhase::kDone) == ExecutorStatusMsg::PHASE_DONE);
static_assert(static_cast<uint8_t>(EpisodePhase::kFailed) == ExecutorStatusMsg::PHASE_FAILED);

static_assert(static_cast<uint8_t>(PromptId::kStiff0) == StartReqMsg::PROMPT_P_STIFF_0);
static_assert(static_cast<uint8_t>(PromptId::kStiff1) == StartReqMsg::PROMPT_P_STIFF_1);
static_assert(static_cast<uint8_t>(PromptId::kMass0) == StartReqMsg::PROMPT_P_MASS_0);
static_assert(static_cast<uint8_t>(PromptId::kMass1) == StartReqMsg::PROMPT_P_MASS_1);

/**
 * Purpose:    Gives the tests the real config text, so they can break it on purpose.
 * Input:      None.
 * Output:     string, content of system_spec.toml.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    ContractViolationError when the file can't be opened.
 */
std::string read_master_toml() {
    const std::filesystem::path path(VH_SPEC_TOML_PATH);
    std::ifstream in(path);
    // CONTRACT
    invariant(in.is_open(), "Unable to read VH_SPEC_TOML_PATH: " + path.string());
    std::ostringstream buf;
    buf << in.rdbuf();
    return buf.str();
}

/**
 * Purpose:    Proves the real system_spec.toml loads and prompts pick the right bin.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    Fails when one of the three checked values is changed on purpose.
 */
TEST(ContractsAndConfigTest, ValidMasterSpecLoadsAndRoutesAllPrompts) {
    const auto cfg = SystemConfig::from_toml_file(VH_SPEC_TOML_PATH);
    EXPECT_DOUBLE_EQ(cfg.max_squeeze_force, 7.0);
    EXPECT_DOUBLE_EQ(cfg.centering_stiffness, 400.0);
    EXPECT_EQ(cfg.border_margin, 2);
    const auto& r_stiff0 = cfg.prompt_rule(PromptId::kStiff0);
    EXPECT_EQ(r_stiff0.target_bin_for(StiffnessClass::kSoft, MassClass::kHeavy), BinId::kBlue);
    EXPECT_EQ(r_stiff0.target_bin_for(StiffnessClass::kStiff, MassClass::kLight), BinId::kRed);
    const auto& r_mass1 = cfg.prompt_rule(PromptId::kMass1);
    EXPECT_EQ(r_mass1.target_bin_for(StiffnessClass::kSoft, MassClass::kLight), BinId::kRed);
    EXPECT_EQ(r_mass1.target_bin_for(StiffnessClass::kSoft, MassClass::kHeavy), BinId::kBlue);
}

/**
 * Purpose:    Proves a deleted key stops startup and the error names that key.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    Deletes from the first "max_squeeze_force" in system_spec.toml, so no comment above
 *             the key may contain that name.
 */
TEST(ContractsAndConfigTest, MissingKeyFailsLoudlyWithZeroHiddenDefaults) {
    const std::string raw = read_master_toml();
    const std::size_t pos = raw.find("max_squeeze_force");
    ASSERT_NE(pos, std::string::npos);
    const std::size_t eol = raw.find('\n', pos);
    const std::string broken = raw.substr(0, pos) + raw.substr(eol);
    try {
        (void)SystemConfig::from_toml_text(broken);
        FAIL() << "Expected ContractViolationError for missing forces.max_squeeze_force";
    } catch (const ContractViolationError& err) {
        EXPECT_NE(std::string(err.what()).find("forces.max_squeeze_force"), std::string::npos);
    }
}

/**
 * Purpose:    Proves 2.7 px and a repeated [physics] section are rejected.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    Searches for the exact text "border_margin = 2" in system_spec.toml.
 */
TEST(ContractsAndConfigTest, WrongTypeAndDuplicateKeysAreRejected) {
    std::string float_for_int = read_master_toml();
    const std::size_t pos = float_for_int.find("border_margin = 2");
    ASSERT_NE(pos, std::string::npos);
    float_for_int.replace(pos, 17, "border_margin = 2.7");
    EXPECT_THROW((void)SystemConfig::from_toml_text(float_for_int), ContractViolationError);
    const std::string dup_key = read_master_toml() + "\n[physics]\ngravity = 9.81\n";
    EXPECT_THROW((void)SystemConfig::from_toml_text(dup_key), ContractViolationError);
}

/**
 * Purpose:    Proves a probe force of 2.6 N is refused: 2 * 0.8 * 2.6 = 4.16 N would hold the
 *             lightest heavy block (0.40 * 9.81 = 3.92 N), so it would no longer slip.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    None.
 */
TEST(ContractsAndConfigTest, CoulombPhysicsViolationIsRejected) {
    auto cfg = SystemConfig::from_toml_file(VH_SPEC_TOML_PATH);
    cfg.probe_force = 2.6;
    cfg.soft_probe_max_force = 2.65;
    EXPECT_THROW(cfg.validate(), ContractViolationError);
}

/**
 * Purpose:    Proves NaN, Inf and undecided classes are stopped before they reach any calculation.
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
    const auto cfg = SystemConfig::from_toml_file(VH_SPEC_TOML_PATH);
    EXPECT_THROW((void)cfg.prompt_rule(PromptId::kStiff0)
                     .target_bin_for(StiffnessClass::kUnknown, MassClass::kLight),
                 ContractViolationError);
}

}  // namespace
}  // namespace vh_control::core
