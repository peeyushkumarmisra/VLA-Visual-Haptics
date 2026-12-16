/**
 * system_config.cpp
 * What:  Small strict TOML reader plus the physics checks for system_spec.toml. Rejects duplicate
 *        keys, missing keys, wrong types, NaN and Inf. Same rules as contracts.py.
 * Core:  every function except from_toml_file
 * Shell: SystemConfig::from_toml_file
 */

#include "vh_control/core/system_config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace vh_control::core {
namespace {

/** SectionMap: key to raw value text. TomlTable: section name to SectionMap. */
using SectionMap = std::unordered_map<std::string, std::string>;
using TomlTable = std::unordered_map<std::string, SectionMap>;

/**
 * Purpose:    Removes spaces around names and values.
 * Input:      sv string_view.
 * Output:     string, without outer spaces.
 * Complexity: O(n) time, O(n) memory, n = text length.
 * Hazards:    None.
 */
std::string trim(std::string_view sv) {
    std::size_t first = 0;
    while (first < sv.size() && std::isspace(static_cast<unsigned char>(sv[first]))) {
        ++first;
    }
    std::size_t last = sv.size();
    while (last > first && std::isspace(static_cast<unsigned char>(sv[last - 1]))) {
        --last;
    }
    return std::string(sv.substr(first, last - first));
}

/**
 * Purpose:    Removes a # comment but keeps a # inside quotes.
 * Input:      line string_view, one TOML line.
 *             line_no size_t, used in the error.
 * Output:     string, trimmed line without its comment.
 * Complexity: O(n) time, O(n) memory, n = line length.
 * Hazards:    ContractViolationError on an unclosed quote.
 */
std::string strip_comment(std::string_view line, std::size_t line_no) {
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
        if (line[i] == '"' && (i == 0 || line[i - 1] != '\\')) {
            in_quotes = !in_quotes;
        } else if (line[i] == '#' && !in_quotes) {
            return trim(line.substr(0, i));
        }
    }
    // NEGATIVE SPACE
    invariant(!in_quotes,
              "Unclosed double quote in system_spec.toml at line " + std::to_string(line_no));
    return trim(line);
}

/**
 * Purpose:    Tells if a list continues on the next line.
 * Input:      text string_view.
 * Output:     int, number of [ minus number of ], quotes ignored.
 * Complexity: O(n) time, O(1) memory, n = text length.
 * Hazards:    Counts only: a wrong order like ][ also gives 0.
 */
int bracket_balance(std::string_view text) {
    bool in_quotes = false;
    int depth = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '"' && (i == 0 || text[i - 1] != '\\')) {
            in_quotes = !in_quotes;
        } else if (!in_quotes) {
            if (text[i] == '[') {
                ++depth;
            } else if (text[i] == ']') {
                --depth;
            }
        }
    }
    return depth;
}

/**
 * Purpose:    Splits the file into sections and raw key-value text.
 * Input:      toml_text string_view, content of system_spec.toml.
 * Output:     TomlTable, values still as text.
 * Complexity: O(n) time, O(n) memory, n = text length.
 * Hazards:    ContractViolationError with the line number on a broken header, a key outside a
 *             section, a duplicate or an unclosed list.
 */
TomlTable parse_toml_sections(std::string_view toml_text) {
    TomlTable table;
    std::unordered_set<std::string> seen_sections;
    std::string current_section;
    std::istringstream stream{std::string(toml_text)};
    std::string raw_line;
    std::size_t line_no = 0;
    while (std::getline(stream, raw_line)) {
        ++line_no;
        std::string line = strip_comment(raw_line, line_no);
        if (line.empty()) {
            continue;
        }
        if (line.front() == '[') {
            invariant(line.back() == ']' && line.size() > 2,
                      "Malformed [section] header at line " + std::to_string(line_no));
            current_section = trim(std::string_view(line).substr(1, line.size() - 2));
            invariant(
                seen_sections.insert(current_section).second,
                "Duplicate section [" + current_section + "] at line " + std::to_string(line_no));
            table.emplace(current_section, SectionMap{});
            continue;
        }
        invariant(!current_section.empty(),
                  "Key-value pair outside any [section] at line " + std::to_string(line_no));
        const std::size_t eq_pos = line.find('=');
        invariant(eq_pos != std::string::npos,
                  "Missing '=' in key-value pair at line " + std::to_string(line_no));
        const std::string key = trim(std::string_view(line).substr(0, eq_pos));
        std::string value = trim(std::string_view(line).substr(eq_pos + 1));
        invariant(!key.empty() && !value.empty(),
                  "Empty key or value at line " + std::to_string(line_no));

        int depth = bracket_balance(value);
        while (depth > 0 && std::getline(stream, raw_line)) {
            ++line_no;
            const std::string cont = strip_comment(raw_line, line_no);
            if (!cont.empty()) {
                value += " " + cont;
                depth = bracket_balance(value);
            }
        }
        invariant(depth == 0, "Unbalanced '[' or ']' near line " + std::to_string(line_no));
        auto& sec_map = table[current_section];
        invariant(sec_map.find(key) == sec_map.end(), "Duplicate key '" + current_section + "." +
                                                          key + "' at line " +
                                                          std::to_string(line_no));
        sec_map.emplace(key, std::move(value));
    }
    return table;
}

/**
 * Purpose:    Makes every section mandatory.
 * Input:      table TomlTable.
 *             section const char*.
 * Output:     const SectionMap&, owned by table.
 * Complexity: O(1) time on average, O(1) memory.
 * Hazards:    ContractViolationError when the section is missing.
 */
const SectionMap& req_section(const TomlTable& table, const char* section) {
    const auto it = table.find(section);
    // CONTRACT
    invariant(it != table.end(),
              "Missing required section [" + std::string(section) + "] in system_spec.toml");
    return it->second;
}

/**
 * Purpose:    Makes every key mandatory, so no default can hide a missing value.
 * Input:      sec_map SectionMap, one TOML section.
 *             key const char*.
 *             section string, used in the error.
 * Output:     const string&, raw value text, owned by sec_map.
 * Complexity: O(1) time on average, O(1) memory.
 * Hazards:    ContractViolationError when the key is missing.
 */
const std::string& req_raw(const SectionMap& sec_map, const char* key, const std::string& section) {
    const auto it = sec_map.find(key);
    // CONTRACT
    invariant(it != sec_map.end(), "Missing required key '" + section + "." + std::string(key) +
                                       "' in system_spec.toml");
    return it->second;
}

/**
 * Purpose:    Turns text into a number and refuses anything doubtful.
 * Input:      token string_view.
 *             label string, used in the error.
 * Output:     double, finite.
 * Complexity: O(n) time, O(n) memory, n = token length.
 * Hazards:    ContractViolationError on empty text, true, false, a string, NaN, Inf or leftover
 *             characters. strtod follows the C locale, so a decimal-comma locale would break it.
 */
double parse_strict_double(std::string_view token, const std::string& label) {
    const std::string clean = trim(token);
    // CONTRACT
    invariant(!clean.empty(), label + " must be a finite number, got empty token");
    invariant(clean != "true" && clean != "false" && clean.front() != '"',
              label + " must be a finite number, got " + clean);
    char* end_ptr = nullptr;
    const double val = std::strtod(clean.c_str(), &end_ptr);
    invariant(end_ptr == clean.c_str() + clean.size(),
              label + " must be a finite number, got '" + clean + "'");
    return require_finite(val, label);
}

/**
 * Purpose:    Reads one required decimal number.
 * Input:      sec_map SectionMap, one TOML section.
 *             key const char*.
 *             section string, used in the error.
 * Output:     double, unit as noted in system_spec.toml.
 * Complexity: O(n) time, O(n) memory, n = value length.
 * Hazards:    ContractViolationError on a missing key or a bad number.
 */
double req_double(const SectionMap& sec_map, const char* key, const std::string& section) {
    return parse_strict_double(req_raw(sec_map, key, section), section + "." + key);
}

/**
 * Purpose:    Reads tick counts and pixel margins, which must be whole numbers.
 * Input:      sec_map SectionMap, one TOML section.
 *             key const char*.
 *             section string, used in the error.
 * Output:     int, ticks or px.
 * Complexity: O(n) time, O(n) memory, n = value length.
 * Hazards:    ContractViolationError on a missing key, a decimal like 2.7, or a value too large for
 *             int.
 */
int req_int(const SectionMap& sec_map, const char* key, const std::string& section) {
    const std::string label = section + "." + key;
    const std::string clean = trim(req_raw(sec_map, key, section));
    // CONTRACT
    invariant(!clean.empty() && clean.find('.') == std::string::npos &&
                  clean.find('e') == std::string::npos && clean.find('E') == std::string::npos,
              label + " must be an integer, got '" + clean + "'");
    char* end_ptr = nullptr;
    const long val = std::strtol(clean.c_str(), &end_ptr, 10);
    invariant(end_ptr == clean.c_str() + clean.size() && val >= std::numeric_limits<int>::min() &&
                  val <= std::numeric_limits<int>::max(),
              label + " must be an integer, got '" + clean + "'");
    return static_cast<int>(val);
}

/**
 * Purpose:    Reads one required text value.
 * Input:      sec_map SectionMap, one TOML section.
 *             key const char*.
 *             section string, used in the error.
 * Output:     string, without its quotes.
 * Complexity: O(n) time, O(n) memory, n = value length.
 * Hazards:    ContractViolationError on a missing key or missing double quotes. Escapes like \n are
 *             not translated.
 */
std::string req_string(const SectionMap& sec_map, const char* key, const std::string& section) {
    const std::string label = section + "." + key;
    const std::string raw = trim(req_raw(sec_map, key, section));
    // CONTRACT
    invariant(raw.size() >= 2 && raw.front() == '"' && raw.back() == '"',
              label + " must be a double-quoted string, got '" + raw + "'");
    return raw.substr(1, raw.size() - 2);
}

/**
 * Purpose:    Splits a list into its elements and keeps inner lists whole.
 * Input:      raw string_view, a bracketed list.
 *             label string, used in the error.
 * Output:     strings, one per element.
 * Complexity: O(n) time, O(n) memory, n = text length.
 * Hazards:    ContractViolationError without outer brackets. Empty elements are skipped, and commas
 *             inside quotes would split too.
 */
std::vector<std::string> split_top_level_array(std::string_view raw, const std::string& label) {
    const std::string clean = trim(raw);
    // CONTRACT
    invariant(clean.size() >= 2 && clean.front() == '[' && clean.back() == ']',
              label + " must be a bracketed list [...], got '" + clean + "'");
    const std::string_view inner = std::string_view(clean).substr(1, clean.size() - 2);
    std::vector<std::string> items;
    int depth = 0;
    std::size_t start = 0;

    for (std::size_t i = 0; i < inner.size(); ++i) {
        if (inner[i] == '[') {
            ++depth;
        } else if (inner[i] == ']') {
            --depth;
        } else if (inner[i] == ',' && depth == 0) {
            const std::string elem = trim(inner.substr(start, i - start));
            if (!elem.empty()) {
                items.push_back(elem);
            }
            start = i + 1;
        }
    }
    const std::string tail = trim(inner.substr(start));
    if (!tail.empty()) {
        items.push_back(tail);
    }
    return items;
}

/**
 * Purpose:    Reads a list whose length is fixed at compile time, like the home pose.
 * Input:      sec_map SectionMap, one TOML section.
 *             key const char*.
 *             section string, used in the error.
 * Output:     (N,) double, unit as noted in system_spec.toml.
 * Complexity: O(n) time, O(n) memory, n = value length.
 * Hazards:    ContractViolationError on a missing key, wrong length or a bad number.
 */
template <std::size_t N>
std::array<double, N> req_double_array(const SectionMap& sec_map, const char* key,
                                       const std::string& section) {
    const std::string label = section + "." + key;
    const auto tokens = split_top_level_array(req_raw(sec_map, key, section), label);
    // CONTRACT
    invariant(tokens.size() == N,
              label + " must contain exactly " + std::to_string(N) + " numbers");
    std::array<double, N> result{};
    for (std::size_t i = 0; i < N; ++i) {
        result[i] = parse_strict_double(tokens[i], label + "[" + std::to_string(i) + "]");
    }
    return result;
}

/**
 * Purpose:    Reads the stiffness and mass ranges that blocks may be drawn from.
 * Input:      sec_map SectionMap, one TOML section.
 *             key const char*.
 *             section string, used in the error.
 * Output:     Intervals, N/m or kg.
 * Complexity: O(n) time, O(n) memory, n = value length.
 * Hazards:    ContractViolationError on an empty list, a bad pair, or unless 0 < low < high.
 */
std::vector<Interval> req_intervals(const SectionMap& sec_map, const char* key,
                                    const std::string& section) {
    const std::string label = section + "." + key;
    const auto pairs = split_top_level_array(req_raw(sec_map, key, section), label);
    // CONTRACT
    invariant(!pairs.empty(), label + " must be a non-empty list of [low, high]");
    std::vector<Interval> out;
    out.reserve(pairs.size());
    for (const auto& pair_str : pairs) {
        const auto bounds = split_top_level_array(pair_str, label);
        invariant(bounds.size() == 2, label + " entry must have [low, high]");
        const double low = parse_strict_double(bounds[0], label + ".low");
        const double high = parse_strict_double(bounds[1], label + ".high");
        invariant(0.0 < low && low < high, label + " requires 0 < low < high");
        out.push_back(Interval{low, high});
    }
    return out;
}

/**
 * Purpose:    Finds the highest value that training or evaluation can reach.
 * Input:      a, b vectors of Interval.
 * Output:     double, largest high bound.
 * Complexity: O(n) time, O(1) memory, n = intervals in a and b.
 * Hazards:    ContractViolationError when both are empty.
 */
double max_high(const std::vector<Interval>& a, const std::vector<Interval>& b) {
    // CONTRACT
    invariant(!a.empty() || !b.empty(), "Interval sets cannot both be empty");
    double best = -std::numeric_limits<double>::infinity();
    for (const auto& iv : a) {
        best = std::max(best, iv.high);
    }
    for (const auto& iv : b) {
        best = std::max(best, iv.high);
    }
    return best;
}

/**
 * Purpose:    Finds the lowest value that training or evaluation can reach.
 * Input:      a, b vectors of Interval.
 * Output:     double, smallest low bound.
 * Complexity: O(n) time, O(1) memory, n = intervals in a and b.
 * Hazards:    ContractViolationError when both are empty.
 */
double min_low(const std::vector<Interval>& a, const std::vector<Interval>& b) {
    // CONTRACT
    invariant(!a.empty() || !b.empty(), "Interval sets cannot both be empty");
    double best = std::numeric_limits<double>::infinity();
    for (const auto& iv : a) {
        best = std::min(best, iv.low);
    }
    for (const auto& iv : b) {
        best = std::min(best, iv.low);
    }
    return best;
}

}  // namespace

BinId PromptRuleSpec::target_bin_for(StiffnessClass stiffness, MassClass mass) const {
    bool matches = false;
    if (axis == SortingAxis::kStiffness) {
        invariant(stiffness == StiffnessClass::kSoft || stiffness == StiffnessClass::kStiff,
                  "target_bin_for requires decided StiffnessClass (got kUnknown)");
        matches = (special_class_name == "SOFT") ? (stiffness == StiffnessClass::kSoft)
                                                 : (stiffness == StiffnessClass::kStiff);
    } else {
        invariant(mass == MassClass::kLight || mass == MassClass::kHeavy,
                  "target_bin_for requires decided MassClass (got kUnknown)");
        matches = (special_class_name == "LIGHT") ? (mass == MassClass::kLight)
                                                  : (mass == MassClass::kHeavy);
    }
    return matches ? special_bin : opposite_bin(special_bin);
}

const PromptRuleSpec& SystemConfig::prompt_rule(PromptId id) const {
    const auto idx = static_cast<std::size_t>(id);
    // CONTRACT
    invariant(idx < prompts.size(), "Out-of-range PromptId");
    return prompts[idx];
}

void SystemConfig::validate() const {
    // CONTRACT
    invariant(gravity > 0.0 && plate_mass > 0.0 && friction_mu > 0.0, "Physics params must be > 0");
    invariant(centering_stiffness > 0.0 && centering_damping >= 0.0 && cmd_timeout > 0.0,
              "Gripper controller gains and cmd_timeout must be valid positive values");

    invariant(open_force < 0.0, "open_force must be negative (outward effort)");
    invariant(0.0 < contact_force && contact_force < probe_force &&
                  probe_force <= soft_probe_max_force && soft_probe_max_force < soft_carry_force &&
                  soft_carry_force < regrasp_force && regrasp_force < heavy_carry_force &&
                  heavy_carry_force <= max_squeeze_force && max_squeeze_force <= max_finger_effort,
              "Force hierarchy violated! Expected: 0 < contact < probe <= soft_probe_max "
              "< soft_carry < regrasp < heavy_carry <= max_squeeze <= max_finger_effort");

    const double max_light = max_high(train_light_mass, eval_light_mass);
    const double min_heavy = min_low(train_heavy_mass, eval_heavy_mass);
    const double max_heavy = max_high(train_heavy_mass, eval_heavy_mass);
    const double probe_hold = 2.0 * friction_mu * probe_force;
    const double regrasp_hold = 2.0 * friction_mu * regrasp_force;
    invariant(max_light * gravity < 0.85 * probe_hold,
              "Light block is too close to slipping at probe_force!");
    invariant(min_heavy * gravity > 1.15 * probe_hold,
              "Heavy block will fail to slip at probe_force!");
    invariant(regrasp_hold > 1.25 * (max_heavy * gravity),
              "regrasp_force cannot reliably hold the heaviest block!");

    const double max_soft_k = max_high(train_soft, eval_soft);
    const double min_stiff_k = min_low(train_stiff, eval_stiff);
    invariant(max_soft_k * 2.0 <= min_stiff_k, "Soft k_max and stiff k_min lack 2x separation!");

    invariant(control_rate >= policy_rate && policy_rate > 0.0,
              "control_rate must be >= policy_rate > 0");
    invariant(0.0 < workspace_floor_z && workspace_floor_z < carry_z,
              "workspace_floor_z must stay strictly above tabletop (0) and below carry_z");
    invariant(finger_limits[0] < finger_limits[1] &&
                  (finger_limits[1] - finger_limits[0]) > 2.0 * finger_stop_margin,
              "Invalid finger_limits or finger_stop_margin");
    invariant(border_margin >= 1, "border_margin must be >= 1 px to catch FOV clipping");
    invariant(soft_cooldown_ticks >= 0 && finger_still_ticks >= 1 && metrics_max_age > 0.0 &&
                  max_frame_age > 0.0,
              "Invalid timing/tick thresholds in system_spec.toml");
}

SystemConfig SystemConfig::from_toml_text(std::string_view toml_text) {
    const TomlTable table = parse_toml_sections(toml_text);
    const auto& phys = req_section(table, "physics");
    const auto& frc = req_section(table, "forces");
    const auto& grip = req_section(table, "gripper_controller");
    const auto& vis = req_section(table, "haptics_and_vision");
    const auto& ctrl = req_section(table, "control_and_kinematics");
    const auto& rng = req_section(table, "dataset_ranges");
    SystemConfig cfg;
    cfg.gravity = req_double(phys, "gravity", "physics");
    cfg.plate_mass = req_double(phys, "plate_mass", "physics");
    cfg.friction_mu = req_double(phys, "friction_mu", "physics");

    cfg.open_force = req_double(frc, "open_force", "forces");
    cfg.contact_force = req_double(frc, "contact_force", "forces");
    cfg.probe_force = req_double(frc, "probe_force", "forces");
    cfg.soft_probe_max_force = req_double(frc, "soft_probe_max_force", "forces");
    cfg.soft_carry_force = req_double(frc, "soft_carry_force", "forces");
    cfg.regrasp_force = req_double(frc, "regrasp_force", "forces");
    cfg.heavy_carry_force = req_double(frc, "heavy_carry_force", "forces");
    cfg.max_squeeze_force = req_double(frc, "max_squeeze_force", "forces");

    cfg.centering_stiffness = req_double(grip, "centering_stiffness", "gripper_controller");
    cfg.centering_damping = req_double(grip, "centering_damping", "gripper_controller");
    cfg.max_finger_effort = req_double(grip, "max_finger_effort", "gripper_controller");
    cfg.cmd_timeout = req_double(grip, "cmd_timeout", "gripper_controller");
    cfg.soft_eps_threshold = req_double(vis, "soft_eps_threshold", "haptics_and_vision");
    cfg.slip_threshold = req_double(vis, "slip_threshold", "haptics_and_vision");
    cfg.min_grip_eps = req_double(vis, "min_grip_eps", "haptics_and_vision");
    cfg.soft_cooldown_ticks = req_int(vis, "soft_cooldown_ticks", "haptics_and_vision");
    cfg.metrics_max_age = req_double(vis, "metrics_max_age", "haptics_and_vision");
    cfg.max_frame_age = req_double(vis, "max_frame_age", "haptics_and_vision");
    cfg.border_margin = req_int(vis, "border_margin", "haptics_and_vision");
    cfg.min_marker_area = req_double(vis, "min_marker_area", "haptics_and_vision");
    cfg.min_block_area = req_double(vis, "min_block_area", "haptics_and_vision");
    cfg.min_marker_area_ratio = req_double(vis, "min_marker_area_ratio", "haptics_and_vision");

    cfg.control_rate = req_double(ctrl, "control_rate", "control_and_kinematics");
    cfg.policy_rate = req_double(ctrl, "policy_rate", "control_and_kinematics");
    cfg.windup_guard = req_double(ctrl, "windup_guard", "control_and_kinematics");
    cfg.workspace_floor_z = req_double(ctrl, "workspace_floor_z", "control_and_kinematics");
    cfg.carry_z = req_double(ctrl, "carry_z", "control_and_kinematics");
    cfg.carry_yaw = req_double(ctrl, "carry_yaw", "control_and_kinematics");
    cfg.pose_home = req_double_array<4>(ctrl, "pose_home", "control_and_kinematics");
    cfg.finger_limits = req_double_array<2>(ctrl, "finger_limits", "control_and_kinematics");
    cfg.finger_stop_margin = req_double(ctrl, "finger_stop_margin", "control_and_kinematics");
    cfg.finger_still = req_double(ctrl, "finger_still", "control_and_kinematics");
    cfg.arm_still = req_double(ctrl, "arm_still", "control_and_kinematics");
    cfg.finger_still_ticks = req_int(ctrl, "finger_still_ticks", "control_and_kinematics");

    cfg.train_soft = req_intervals(rng, "train_soft", "dataset_ranges");
    cfg.train_stiff = req_intervals(rng, "train_stiff", "dataset_ranges");
    cfg.eval_soft = req_intervals(rng, "eval_soft", "dataset_ranges");
    cfg.eval_stiff = req_intervals(rng, "eval_stiff", "dataset_ranges");
    cfg.train_light_mass = req_intervals(rng, "train_light_mass", "dataset_ranges");
    cfg.train_heavy_mass = req_intervals(rng, "train_heavy_mass", "dataset_ranges");
    cfg.eval_light_mass = req_intervals(rng, "eval_light_mass", "dataset_ranges");
    cfg.eval_heavy_mass = req_intervals(rng, "eval_heavy_mass", "dataset_ranges");

    const std::array<std::pair<PromptId, const char*>, 4> prompt_defs{{
        {PromptId::kStiff0, "prompts.P_STIFF_0"},
        {PromptId::kStiff1, "prompts.P_STIFF_1"},
        {PromptId::kMass0, "prompts.P_MASS_0"},
        {PromptId::kMass1, "prompts.P_MASS_1"},
    }};

    for (const auto& [pid, sec_name] : prompt_defs) {
        const std::string sec_str(sec_name);
        const auto& p_sec = req_section(table, sec_name);
        const std::string axis_str = req_string(p_sec, "axis", sec_str);
        const std::string s_cls = req_string(p_sec, "special_class", sec_str);
        const std::string s_bin = req_string(p_sec, "special_bin", sec_str);
        const std::string text = trim(req_string(p_sec, "text", sec_str));
        invariant(axis_str == "STIFFNESS" || axis_str == "MASS",
                  sec_str + ".axis invalid: " + axis_str);
        invariant(s_bin == "BLUE" || s_bin == "RED", sec_str + ".special_bin invalid: " + s_bin);
        invariant(!text.empty(), sec_str + ".text cannot be empty");
        const SortingAxis axis =
            (axis_str == "STIFFNESS") ? SortingAxis::kStiffness : SortingAxis::kMass;
        invariant((axis == SortingAxis::kStiffness && (s_cls == "SOFT" || s_cls == "STIFF")) ||
                      (axis == SortingAxis::kMass && (s_cls == "LIGHT" || s_cls == "HEAVY")),
                  sec_str + ".special_class invalid: " + s_cls);
        cfg.prompts[static_cast<std::size_t>(pid)] =
            PromptRuleSpec{pid, axis, s_cls, (s_bin == "BLUE") ? BinId::kBlue : BinId::kRed, text};
    }
    cfg.validate();
    return cfg;
}

SystemConfig SystemConfig::from_toml_file(const std::filesystem::path& path) {
    // CONTRACT
    invariant(std::filesystem::is_regular_file(path),
              "Config file does not exist: " + path.string());
    std::ifstream in(path);
    invariant(in.is_open(), "Failed to open config file: " + path.string());
    std::ostringstream buf;
    buf << in.rdbuf();
    return from_toml_text(buf.str());
}

}  // namespace vh_control::core
