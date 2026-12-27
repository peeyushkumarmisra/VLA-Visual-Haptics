/**
 * system_config.cpp
 * What:  Strict zero-dependency C++17 reader and physics validator for root params.yaml.
 *        Rejects duplicate keys, tabs, missing keys, wrong types, NaN and Inf.
 * Core:  every function except SystemConfig::from_yaml_file
 * Shell: SystemConfig::from_yaml_file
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
#include <utility>

namespace vh_control::core {
namespace {

/** FlatYamlMap maps dotted paths (`module.ros__parameters.tunable.key`) to raw value strings. */
using FlatYamlMap = std::unordered_map<std::string, std::string>;

constexpr int kDecimalBase = 10;
constexpr std::size_t kMinQuotedLength = 2;
constexpr std::size_t kIntervalBoundsPerPair = 2;

/**
 * Purpose:    Joins message parts with a single allocation so error formatting stays clean.
 * Input:      parts initializer_list of string_views.
 * Output:     string, concatenated text.
 * Complexity: O(n) time, O(n) memory, n = total length.
 * Hazards:    None.
 */
std::string join_msg(std::initializer_list<std::string_view> parts) {
    std::size_t total = 0;
    for (const std::string_view part : parts) {
        total += part.size();
    }
    std::string out;
    out.reserve(total);
    for (const std::string_view part : parts) {
        out.append(part);
    }
    return out;
}

/**
 * Purpose:    Removes spaces around keys and values.
 * Input:      sv string_view.
 * Output:     string, without outer whitespace.
 * Complexity: O(n) time, O(n) memory, n = text length.
 * Hazards:    None.
 */
std::string trim(std::string_view sv) {
    std::size_t first = 0;
    while (first < sv.size() && std::isspace(static_cast<unsigned char>(sv[first])) != 0) {
        ++first;
    }
    std::size_t last = sv.size();
    while (last > first && std::isspace(static_cast<unsigned char>(sv[last - 1])) != 0) {
        --last;
    }
    return std::string(sv.substr(first, last - first));
}

/**
 * Purpose:    Measures leading spaces and strips a `#` comment outside double quotes.
 * Input:      raw_line string_view, one line of params.yaml.
 *             line_no size_t, 1-based line number for error messages.
 * Output:     pair of (leading space count, trimmed uncommented content).
 * Complexity: O(n) time, O(n) memory, n = line length.
 * Hazards:    ContractViolationError on tab characters or unclosed double quotes.
 */
std::pair<int, std::string> strip_yaml_line(std::string_view raw_line, std::size_t line_no) {
    // CONTRACT
    invariant(
        raw_line.find('\t') == std::string_view::npos,
        join_msg({"Tab character forbidden in params.yaml at line ", std::to_string(line_no)}));
    std::size_t indent = 0;
    while (indent < raw_line.size() && raw_line[indent] == ' ') {
        ++indent;
    }
    const std::string_view rest = raw_line.substr(indent);
    bool in_quotes = false;
    bool escaped = false;
    std::size_t cut = rest.size();
    for (std::size_t idx = 0; idx < rest.size(); ++idx) {
        const char ch = rest[idx];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (ch == '\\' && in_quotes) {
            escaped = true;
            continue;
        }
        if (ch == '"') {
            in_quotes = !in_quotes;
            continue;
        }
        if (ch == '#' && !in_quotes) {
            cut = idx;
            break;
        }
    }
    // NEGATIVE SPACE
    invariant(!in_quotes,
              join_msg({"Unclosed double quote in params.yaml at line ", std::to_string(line_no)}));
    return {static_cast<int>(indent), trim(rest.substr(0, cut))};
}

/**
 * Purpose:    Flattens params.yaml into dotted keys while enforcing block indentation and
 *             rejecting duplicate keys at every nesting depth.
 * Input:      yaml_text string_view, full text of params.yaml.
 * Output:     FlatYamlMap, leaf dotted path to raw value text.
 * Complexity: O(n) time, O(n) memory, n = text length.
 * Hazards:    ContractViolationError on duplicate keys, misaligned indentation or empty blocks.
 */
FlatYamlMap parse_flat_yaml(std::string_view yaml_text) {
    FlatYamlMap leaves;
    std::unordered_set<std::string> seen_paths;
    std::vector<std::pair<int, std::string>> stack;
    stack.emplace_back(-1, std::string());
    bool awaiting_child = false;
    int pending_indent = -1;
    std::string pending_path;

    std::istringstream stream{std::string(yaml_text)};
    std::string raw_line;
    std::size_t line_no = 0;
    while (std::getline(stream, raw_line)) {
        ++line_no;
        if (!raw_line.empty() && raw_line.back() == '\r') {
            raw_line.pop_back();
        }
        const auto [indent, content] = strip_yaml_line(raw_line, line_no);
        if (content.empty()) {
            continue;
        }

        if (awaiting_child) {
            // CONTRACT
            invariant(indent > pending_indent,
                      join_msg({"Expected indented block under '", pending_path, "' at line ",
                                std::to_string(line_no)}));
            stack.emplace_back(indent, pending_path);
            awaiting_child = false;
        } else {
            while (stack.size() > 1 && indent < stack.back().first) {
                stack.pop_back();
            }
            invariant(indent == stack.back().first || stack.back().first < 0,
                      join_msg({"Misaligned indentation in params.yaml at line ",
                                std::to_string(line_no)}));
            if (stack.back().first < 0) {
                stack.back().first = indent;
            }
        }

        const std::size_t colon = content.find(':');
        invariant(
            colon != std::string::npos && colon > 0,
            join_msg({"Expected 'key: value' in params.yaml at line ", std::to_string(line_no)}));
        const std::string key = trim(std::string_view(content).substr(0, colon));
        const std::string val = trim(std::string_view(content).substr(colon + 1));
        invariant(!key.empty(), join_msg({"Empty YAML key at line ", std::to_string(line_no)}));

        const std::string& prefix = stack.back().second;
        const std::string full_path = prefix.empty() ? key : join_msg({prefix, ".", key});
        // NEGATIVE SPACE
        invariant(
            seen_paths.insert(full_path).second,
            join_msg({"Duplicate YAML key '", full_path, "' at line ", std::to_string(line_no)}));

        if (val.empty()) {
            awaiting_child = true;
            pending_indent = indent;
            pending_path = full_path;
        } else {
            leaves.emplace(full_path, val);
        }
    }
    invariant(!awaiting_child, "Empty mapping block at end of params.yaml");
    return leaves;
}

/**
 * Purpose:    Fetches one mandatory raw value by section prefix and key name.
 * Input:      leaves FlatYamlMap.
 *             section string_view, dotted prefix.
 *             key string_view, parameter name.
 * Output:     const string&, raw value text.
 * Complexity: O(1) time on average, O(n) memory for key lookup string.
 * Hazards:    ContractViolationError when the key is missing.
 */
const std::string& req_raw(const FlatYamlMap& leaves, std::string_view section,
                           std::string_view key) {
    const std::string full_key = join_msg({section, ".", key});
    const auto it = leaves.find(full_key);
    // CONTRACT
    invariant(it != leaves.end(),
              join_msg({"Missing required key '", full_key, "' in params.yaml"}));
    return it->second;
}

/**
 * Purpose:    Parses one strict finite floating-point token.
 * Input:      token string_view.
 *             label string_view, used in errors.
 * Output:     double, finite.
 * Complexity: O(n) time, O(n) memory, n = token length.
 * Hazards:    ContractViolationError on booleans, strings, NaN, Inf or trailing characters.
 */
double parse_strict_double(std::string_view token, std::string_view label) {
    const std::string clean = trim(token);
    // CONTRACT
    invariant(!clean.empty() && clean != "true" && clean != "false" && clean.front() != '"',
              join_msg({label, " must be a finite number, got '", clean, "'"}));
    char* end_ptr = nullptr;
    const double val = std::strtod(clean.c_str(), &end_ptr);
    invariant(end_ptr == clean.c_str() + clean.size(),
              join_msg({label, " must be a finite number, got '", clean, "'"}));
    return require_finite(val, label);
}

/**
 * Purpose:    Reads one required floating-point parameter from params.yaml.
 * Input:      leaves FlatYamlMap.
 *             section string_view, dotted prefix.
 *             key string_view, parameter name.
 * Output:     double, unit as documented in params.yaml.
 * Complexity: O(n) time, O(n) memory, n = value text length.
 * Hazards:    ContractViolationError on a missing key or non-numeric value.
 */
double req_double(const FlatYamlMap& leaves, std::string_view section, std::string_view key) {
    const std::string label = join_msg({section, ".", key});
    return parse_strict_double(req_raw(leaves, section, key), label);
}

/**
 * Purpose:    Reads one required integer parameter and rejects decimals such as 2.7.
 * Input:      leaves FlatYamlMap.
 *             section string_view, dotted prefix.
 *             key string_view, parameter name.
 * Output:     int.
 * Complexity: O(n) time, O(n) memory, n = value text length.
 * Hazards:    ContractViolationError on a missing key, float token or integer overflow.
 */
int req_int(const FlatYamlMap& leaves, std::string_view section, std::string_view key) {
    const std::string label = join_msg({section, ".", key});
    const std::string clean = trim(req_raw(leaves, section, key));
    // CONTRACT
    invariant(!clean.empty() && clean.find('.') == std::string::npos &&
                  clean.find('e') == std::string::npos && clean.find('E') == std::string::npos,
              join_msg({label, " must be an integer, got '", clean, "'"}));
    char* end_ptr = nullptr;
    const long val = std::strtol(clean.c_str(), &end_ptr, kDecimalBase);
    invariant(end_ptr == clean.c_str() + clean.size() && val >= std::numeric_limits<int>::min() &&
                  val <= std::numeric_limits<int>::max(),
              join_msg({label, " must be an integer, got '", clean, "'"}));
    return static_cast<int>(val);
}

/**
 * Purpose:    Reads one required double-quoted string parameter.
 * Input:      leaves FlatYamlMap.
 *             section string_view, dotted prefix.
 *             key string_view, parameter name.
 * Output:     string, without surrounding quotes.
 * Complexity: O(n) time, O(n) memory, n = value text length.
 * Hazards:    ContractViolationError on a missing key or unquoted text.
 */
std::string req_string(const FlatYamlMap& leaves, std::string_view section, std::string_view key) {
    const std::string label = join_msg({section, ".", key});
    const std::string raw = trim(req_raw(leaves, section, key));
    // CONTRACT
    invariant(raw.size() >= kMinQuotedLength && raw.front() == '"' && raw.back() == '"',
              join_msg({label, " must be a double-quoted string, got '", raw, "'"}));
    return raw.substr(1, raw.size() - kMinQuotedLength);
}

/**
 * Purpose:    Splits a 1D YAML flow list `[a, b, ...]` and rejects nested 2D lists.
 * Input:      raw string_view, bracketed list text.
 *             label string_view, used in errors.
 * Output:     vector<string>, trimmed scalar tokens.
 * Complexity: O(n) time, O(n) memory, n = text length.
 * Hazards:    ContractViolationError on missing brackets, nested brackets or empty entries.
 */
std::vector<std::string> split_flat_array(std::string_view raw, std::string_view label) {
    const std::string clean = trim(raw);
    // CONTRACT
    invariant(clean.size() >= kMinQuotedLength && clean.front() == '[' && clean.back() == ']',
              join_msg({label, " must be a bracketed list [...], got '", clean, "'"}));
    const std::string_view inner =
        std::string_view(clean).substr(1, clean.size() - kMinQuotedLength);
    invariant(!trim(inner).empty(), join_msg({label, " must not be an empty list"}));

    std::vector<std::string> items;
    std::size_t start = 0;
    while (start <= inner.size()) {
        const std::size_t comma = inner.find(',', start);
        const std::string_view slice = (comma == std::string_view::npos)
                                           ? inner.substr(start)
                                           : inner.substr(start, comma - start);
        const std::string token = trim(slice);
        invariant(!token.empty(), join_msg({label, " contains an empty list element"}));
        invariant(token.find('[') == std::string::npos && token.find(']') == std::string::npos,
                  join_msg({label, " must be a flat 1D ROS 2 array, not nested"}));
        items.push_back(token);
        if (comma == std::string_view::npos) {
            break;
        }
        start = comma + 1;
    }
    return items;
}

/**
 * Purpose:    Reads a fixed-length array parameter such as pose_home or HSV bounds.
 * Input:      leaves FlatYamlMap.
 *             section string_view, dotted prefix.
 *             key string_view, parameter name.
 * Output:     array<double, N>.
 * Complexity: O(n) time, O(n) memory, n = value text length.
 * Hazards:    ContractViolationError on a missing key, wrong element count or non-finite entry.
 */
template <std::size_t N>
std::array<double, N> req_double_array(const FlatYamlMap& leaves, std::string_view section,
                                       std::string_view key) {
    const std::string label = join_msg({section, ".", key});
    const auto tokens = split_flat_array(req_raw(leaves, section, key), label);
    // CONTRACT
    invariant(tokens.size() == N,
              join_msg({label, " must contain exactly ", std::to_string(N), " numbers"}));
    std::array<double, N> result{};
    for (std::size_t idx = 0; idx < N; ++idx) {
        const std::string elem_label = join_msg({label, "[", std::to_string(idx), "]"});
        result[idx] = parse_strict_double(tokens[idx], elem_label);
    }
    return result;
}

/**
 * Purpose:    Reads flat `[low_0, high_0, low_1, high_1, ...]` stiffness or mass intervals.
 * Input:      leaves FlatYamlMap.
 *             section string_view, dotted prefix.
 *             key string_view, parameter name.
 * Output:     vector<Interval>, validated with 0 < low < high.
 * Complexity: O(n) time, O(n) memory, n = number of bounds.
 * Hazards:    ContractViolationError on an odd number of bounds or unless 0 < low < high.
 */
std::vector<Interval> req_intervals(const FlatYamlMap& leaves, std::string_view section,
                                    std::string_view key) {
    const std::string label = join_msg({section, ".", key});
    const auto tokens = split_flat_array(req_raw(leaves, section, key), label);
    // CONTRACT
    invariant(!tokens.empty() && tokens.size() % kIntervalBoundsPerPair == 0,
              join_msg({label, " must hold an even number of [low, high, ...] bounds"}));
    std::vector<Interval> out;
    out.reserve(tokens.size() / kIntervalBoundsPerPair);
    for (std::size_t idx = 0; idx < tokens.size(); idx += kIntervalBoundsPerPair) {
        const double low = parse_strict_double(tokens[idx], join_msg({label, ".low"}));
        const double high = parse_strict_double(tokens[idx + 1], join_msg({label, ".high"}));
        invariant(0.0 < low && low < high, join_msg({label, " requires 0 < low < high"}));
        out.push_back(Interval{low, high});
    }
    return out;
}

/**
 * Purpose:    Finds the highest upper bound across training and evaluation intervals.
 * Input:      a, b vectors of Interval.
 * Output:     double, maximum high bound.
 * Complexity: O(n) time, O(1) memory, n = total intervals.
 * Hazards:    ContractViolationError when both interval sets are empty.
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
 * Purpose:    Finds the lowest lower bound across training and evaluation intervals.
 * Input:      a, b vectors of Interval.
 * Output:     double, minimum low bound.
 * Complexity: O(n) time, O(1) memory, n = total intervals.
 * Hazards:    ContractViolationError when both interval sets are empty.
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

/**
 * Purpose:    Loads IkSpec from simplex_executor_node.ros__parameters.tunable.
 * Input:      leaves FlatYamlMap.
 *             ex_tun string_view, tunable prefix of simplex_executor_node.
 * Output:     IkSpec.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on a missing key or invalid scalar.
 */
IkSpec load_ik_spec(const FlatYamlMap& leaves, std::string_view ex_tun) {
    IkSpec ik;
    ik.damping_lambda = req_double(leaves, ex_tun, "ik_damping_lambda");
    ik.max_step = req_double(leaves, ex_tun, "ik_max_step");
    ik.pos_tol = req_double(leaves, ex_tun, "ik_pos_tol");
    ik.rot_tol = req_double(leaves, ex_tun, "ik_rot_tol");
    ik.max_iters = req_int(leaves, ex_tun, "ik_max_iters");
    ik.pos_weight = req_double(leaves, ex_tun, "ik_pos_weight");
    ik.rot_weight = req_double(leaves, ex_tun, "ik_rot_weight");
    return ik;
}

/**
 * Purpose:    Loads ExpertSpec from simplex_executor_node tunable and fixed sections.
 * Input:      leaves FlatYamlMap.
 *             ex_tun, ex_fix string_views, tunable and fixed prefixes.
 * Output:     ExpertSpec.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on a missing key, wrong type or bad array length.
 */
ExpertSpec load_expert_spec(const FlatYamlMap& leaves, std::string_view ex_tun,
                            std::string_view ex_fix) {
    ExpertSpec exp;
    exp.motion_time_scale = req_double(leaves, ex_tun, "motion_time_scale");
    exp.expert_joint_tol = req_double(leaves, ex_tun, "expert_joint_tol");
    exp.min_eps_samples = req_int(leaves, ex_tun, "min_eps_samples");
    exp.home_duration = req_double(leaves, ex_tun, "home_duration");
    exp.pregrasp_duration = req_double(leaves, ex_tun, "pregrasp_duration");
    exp.grasp_duration = req_double(leaves, ex_tun, "grasp_duration");
    exp.regrasp_descend_duration = req_double(leaves, ex_tun, "regrasp_descend_duration");
    exp.micro_lift_duration = req_double(leaves, ex_tun, "micro_lift_duration");
    exp.carry_raise_duration = req_double(leaves, ex_tun, "carry_raise_duration");
    exp.swing_to_bin_duration = req_double(leaves, ex_tun, "swing_to_bin_duration");
    exp.lower_into_bin_duration = req_double(leaves, ex_tun, "lower_into_bin_duration");
    exp.rise_step_duration = req_double(leaves, ex_tun, "rise_step_duration");
    exp.retreat_duration = req_double(leaves, ex_tun, "retreat_duration");
    exp.fail_home_duration = req_double(leaves, ex_tun, "fail_home_duration");
    exp.settle_probe_wait = req_double(leaves, ex_tun, "settle_probe_wait");
    exp.open_wait = req_double(leaves, ex_tun, "open_wait");
    exp.lift_hold_wait = req_double(leaves, ex_tun, "lift_hold_wait");
    exp.carry_settle_wait = req_double(leaves, ex_tun, "carry_settle_wait");
    exp.release_wait = req_double(leaves, ex_tun, "release_wait");
    exp.latch_min_dwell = req_double(leaves, ex_tun, "latch_min_dwell");
    exp.stiffness_min_window = req_double(leaves, ex_tun, "stiffness_min_window");
    exp.arm_relax_extra_wait = req_double(leaves, ex_tun, "arm_relax_extra_wait");
    exp.arm_timeout_scale = req_double(leaves, ex_tun, "arm_timeout_scale");
    exp.arm_timeout_offset = req_double(leaves, ex_tun, "arm_timeout_offset");
    exp.grip_step_timeout = req_double(leaves, ex_tun, "grip_step_timeout");
    exp.wait_timeout_offset = req_double(leaves, ex_tun, "wait_timeout_offset");
    exp.probe_timeout_base = req_double(leaves, ex_tun, "probe_timeout_base");
    exp.max_policy_step = req_double(leaves, ex_tun, "max_policy_step");
    exp.max_policy_steps = req_int(leaves, ex_tun, "max_policy_steps");
    exp.policy_action_timeout = req_double(leaves, ex_tun, "policy_action_timeout");
    exp.policy_home_time = req_double(leaves, ex_tun, "policy_home_time");
    exp.policy_done_tol = req_double(leaves, ex_tun, "policy_done_tol");
    exp.policy_route_yaw_fraction = req_double(leaves, ex_tun, "policy_route_yaw_fraction");
    exp.policy_center_yaw_scale = req_double(leaves, ex_tun, "policy_center_yaw_scale");
    exp.policy_retreat_rise_idx = req_int(leaves, ex_tun, "policy_retreat_rise_idx");
    exp.home_jitter_max = req_double(leaves, ex_tun, "home_jitter_max");
    exp.disturb_approach_max = req_double(leaves, ex_tun, "disturb_approach_max");
    exp.disturb_grasp_max = req_double(leaves, ex_tun, "disturb_grasp_max");
    exp.disturb_carry_max = req_double(leaves, ex_tun, "disturb_carry_max");
    exp.disturb_settle_time = req_double(leaves, ex_tun, "disturb_settle_time");
    exp.disturb_rise_fraction = req_double(leaves, ex_tun, "disturb_rise_fraction");
    exp.path_sample_time = req_double(leaves, ex_tun, "path_sample_time");

    exp.max_regrasps = req_int(leaves, ex_fix, "max_regrasps");
    exp.max_fsm_transitions_per_tick = req_int(leaves, ex_fix, "max_fsm_transitions_per_tick");
    exp.retreat_rise_steps = req_int(leaves, ex_fix, "retreat_rise_steps");
    exp.grasp_pitch = req_double(leaves, ex_fix, "grasp_pitch");
    exp.pedestal_xy = req_double_array<kSpatialXyDim>(leaves, ex_fix, "pedestal_xy");
    exp.blue_bin_xy = req_double_array<kSpatialXyDim>(leaves, ex_fix, "blue_bin_xy");
    exp.red_bin_xy = req_double_array<kSpatialXyDim>(leaves, ex_fix, "red_bin_xy");
    exp.pregrasp_z = req_double(leaves, ex_fix, "pregrasp_z");
    exp.grasp_z = req_double(leaves, ex_fix, "grasp_z");
    exp.lift_z = req_double(leaves, ex_fix, "lift_z");
    exp.carry_waypoint_z = req_double(leaves, ex_fix, "carry_waypoint_z");
    exp.retreat_high_z = req_double(leaves, ex_fix, "retreat_high_z");
    exp.place_high_z = req_double(leaves, ex_fix, "place_high_z");
    exp.place_low_z = req_double(leaves, ex_fix, "place_low_z");
    exp.retreat_rise_z = req_double_array<kRetreatRiseSteps>(leaves, ex_fix, "retreat_rise_z");
    return exp;
}

/**
 * Purpose:    Loads PerceptionSpec from dual_cam_perception_node tunable and fixed sections.
 * Input:      leaves FlatYamlMap.
 *             pe_tun, pe_fix string_views, tunable and fixed prefixes.
 * Output:     PerceptionSpec.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on a missing key or wrong HSV vector length.
 */
PerceptionSpec load_perception_spec(const FlatYamlMap& leaves, std::string_view pe_tun,
                                    std::string_view pe_fix) {
    PerceptionSpec perc;
    perc.sync_slop = req_double(leaves, pe_tun, "sync_slop");
    perc.sync_queue_size = req_int(leaves, pe_tun, "sync_queue_size");
    perc.qos_depth = req_int(leaves, pe_tun, "qos_depth");
    perc.error_throttle_ms = req_int(leaves, pe_tun, "error_throttle_ms");
    perc.marker_hsv_lower = req_double_array<kHsvChannels>(leaves, pe_tun, "marker_hsv_lower");
    perc.marker_hsv_upper = req_double_array<kHsvChannels>(leaves, pe_tun, "marker_hsv_upper");
    perc.block_hsv_lower = req_double_array<kHsvChannels>(leaves, pe_tun, "block_hsv_lower");
    perc.block_hsv_upper = req_double_array<kHsvChannels>(leaves, pe_tun, "block_hsv_upper");
    perc.tile_width = req_int(leaves, pe_fix, "tile_width");
    perc.tile_height = req_int(leaves, pe_fix, "tile_height");
    perc.min_border_margin = req_int(leaves, pe_fix, "min_border_margin");
    perc.hsv_channels = req_int(leaves, pe_fix, "hsv_channels");
    return perc;
}

}  // namespace

BinId PromptRuleSpec::target_bin_for(StiffnessClass stiffness, MassClass mass) const {
    bool matches = false;
    if (axis == SortingAxis::kStiffness) {
        // CONTRACT
        invariant(stiffness == StiffnessClass::kSoft || stiffness == StiffnessClass::kStiff,
                  "target_bin_for requires decided StiffnessClass (got kUnknown)");
        matches = (special_class_name == "SOFT") ? (stiffness == StiffnessClass::kSoft)
                                                 : (stiffness == StiffnessClass::kStiff);
    } else {
        // CONTRACT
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
    invariant(arm_dof == static_cast<int>(kArmDof) && finger_dof == static_cast<int>(kFingerDof) &&
                  spatial_xy_dim == static_cast<int>(kSpatialXyDim) &&
                  expert.retreat_rise_steps == static_cast<int>(kRetreatRiseSteps) &&
                  perception.hsv_channels == static_cast<int>(kHsvChannels),
              "Compile-time array sizes do not match fixed dimensions in params.yaml");
    invariant(gravity > 0.0 && plate_mass > 0.0 && friction_mu > 0.0 && contact_faces > 0,
              "Fixed physics parameters must be strictly positive");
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
    const auto faces = static_cast<double>(contact_faces);
    const double probe_hold = faces * friction_mu * probe_force;
    const double regrasp_hold = faces * friction_mu * regrasp_force;
    invariant(max_light * gravity < light_hold_margin * probe_hold,
              "Light block is too close to slipping at probe_force!");
    invariant(min_heavy * gravity > heavy_slip_margin * probe_hold,
              "Heavy block will fail to slip at probe_force!");
    invariant(regrasp_hold > regrasp_hold_margin * (max_heavy * gravity),
              "regrasp_force cannot reliably hold the heaviest block!");

    const double max_soft_k = max_high(train_soft, eval_soft);
    const double min_stiff_k = min_low(train_stiff, eval_stiff);
    invariant(max_soft_k * stiffness_separation <= min_stiff_k,
              "Soft k_max and stiff k_min lack required stiffness_separation!");

    invariant(control_rate >= policy_rate && policy_rate > 0.0,
              "control_rate must be >= policy_rate > 0");
    invariant(
        0.0 < workspace_floor_z && workspace_floor_z < carry_z && floor_near_table_margin > 0.0,
        "workspace_floor_z must stay strictly above tabletop (0) and below carry_z");
    invariant(finger_limits[0] < finger_limits[1] &&
                  (finger_limits[1] - finger_limits[0]) > faces * finger_stop_margin,
              "Invalid finger_limits or finger_stop_margin");
    invariant(border_margin >= perception.min_border_margin && perception.min_border_margin > 0,
              "border_margin must be >= perception.min_border_margin");
    invariant(soft_cooldown_ticks >= 0 && finger_still_ticks > 0 && metrics_max_age > 0.0 &&
                  max_frame_age > 0.0 && pre_latch_timeout > 0.0,
              "Invalid timing or tick thresholds in params.yaml");
    invariant(ik.damping_lambda > 0.0 && ik.max_step > 0.0 && ik.pos_tol > 0.0 &&
                  ik.rot_tol > 0.0 && ik.max_iters > 0 && ik.pos_weight > 0.0 &&
                  ik.rot_weight > 0.0,
              "Invalid IkSpec settings in params.yaml");
    invariant(expert.motion_time_scale > 0.0 && expert.expert_joint_tol > 0.0 &&
                  expert.min_eps_samples > 0 && expert.max_regrasps >= 0 &&
                  expert.max_fsm_transitions_per_tick > 0 && expert.policy_action_timeout > 0.0,
              "Invalid ExpertSpec settings in params.yaml");
    invariant(windup_guard > 0.0 && path_windup_guard >= windup_guard &&
                  joint_limit_margin >= 0.0 && expert.max_policy_step > 0.0,
              "windup_guard and max_policy_step must be > 0, path_windup_guard >= windup_guard "
              "and joint_limit_margin >= 0");
    invariant(expert.policy_route_yaw_fraction > 0.0 && expert.policy_route_yaw_fraction <= 1.0 &&
                  expert.policy_center_yaw_scale > 0.0 && expert.policy_retreat_rise_idx >= 0 &&
                  expert.policy_retreat_rise_idx < expert.retreat_rise_steps,
              "policy_route_yaw_fraction must be in (0, 1], policy_center_yaw_scale > 0 and "
              "policy_retreat_rise_idx an entry of retreat_rise_z");
    invariant(expert.home_jitter_max >= 0.0 && expert.disturb_approach_max >= 0.0 &&
                  expert.disturb_grasp_max >= 0.0 && expert.disturb_carry_max >= 0.0 &&
                  expert.disturb_settle_time > 0.0,
              "Jitter and disturbance sizes must be >= 0 and disturb_settle_time must be > 0");
    invariant(expert.disturb_rise_fraction > 0.0 && expert.disturb_rise_fraction <= 1.0 &&
                  expert.path_sample_time > 0.0,
              "disturb_rise_fraction must be in (0, 1] and path_sample_time must be > 0");
    invariant(perception.tile_width > 0 && perception.tile_height > 0 &&
                  perception.tile_width == contact_faces * perception.tile_height,
              "Stacked camera tiles must form a square VLA canvas");
}

SystemConfig SystemConfig::from_yaml_text(std::string_view yaml_text) {
    const FlatYamlMap leaves = parse_flat_yaml(yaml_text);

    constexpr std::string_view sh_t = "shared_contracts.ros__parameters.tunable";
    constexpr std::string_view sh_f = "shared_contracts.ros__parameters.fixed";
    constexpr std::string_view gr_t = "gripper_centering_controller.ros__parameters.tunable";
    constexpr std::string_view gr_f = "gripper_centering_controller.ros__parameters.fixed";
    constexpr std::string_view ex_t = "simplex_executor_node.ros__parameters.tunable";
    constexpr std::string_view ex_f = "simplex_executor_node.ros__parameters.fixed";
    constexpr std::string_view pe_t = "dual_cam_perception_node.ros__parameters.tunable";
    constexpr std::string_view pe_f = "dual_cam_perception_node.ros__parameters.fixed";

    SystemConfig cfg;
    cfg.gravity = req_double(leaves, sh_f, "gravity");
    cfg.plate_mass = req_double(leaves, sh_f, "plate_mass");
    cfg.friction_mu = req_double(leaves, sh_f, "friction_mu");
    cfg.contact_faces = req_int(leaves, sh_f, "contact_faces");
    cfg.arm_dof = req_int(leaves, sh_f, "arm_dof");
    cfg.finger_dof = req_int(leaves, sh_f, "finger_dof");
    cfg.spatial_xy_dim = req_int(leaves, sh_f, "spatial_xy_dim");
    cfg.light_hold_margin = req_double(leaves, sh_f, "light_hold_margin");
    cfg.heavy_slip_margin = req_double(leaves, sh_f, "heavy_slip_margin");
    cfg.regrasp_hold_margin = req_double(leaves, sh_f, "regrasp_hold_margin");
    cfg.stiffness_separation = req_double(leaves, sh_f, "stiffness_separation");

    cfg.open_force = req_double(leaves, sh_t, "open_force");
    cfg.contact_force = req_double(leaves, sh_t, "contact_force");
    cfg.probe_force = req_double(leaves, sh_t, "probe_force");
    cfg.soft_probe_max_force = req_double(leaves, sh_t, "soft_probe_max_force");
    cfg.soft_carry_force = req_double(leaves, sh_t, "soft_carry_force");
    cfg.regrasp_force = req_double(leaves, sh_t, "regrasp_force");
    cfg.heavy_carry_force = req_double(leaves, sh_t, "heavy_carry_force");
    cfg.max_squeeze_force = req_double(leaves, sh_t, "max_squeeze_force");

    cfg.centering_stiffness = req_double(leaves, gr_t, "centering_stiffness");
    cfg.centering_damping = req_double(leaves, gr_t, "centering_damping");
    cfg.max_finger_effort = req_double(leaves, gr_f, "max_finger_effort");
    cfg.cmd_timeout = req_double(leaves, gr_t, "cmd_timeout");

    cfg.soft_eps_threshold = req_double(leaves, ex_t, "soft_eps_threshold");
    cfg.slip_threshold = req_double(leaves, ex_t, "slip_threshold");
    cfg.min_grip_eps = req_double(leaves, ex_t, "min_grip_eps");
    cfg.soft_cooldown_ticks = req_int(leaves, ex_t, "soft_cooldown_ticks");
    cfg.metrics_max_age = req_double(leaves, ex_t, "metrics_max_age");
    cfg.max_frame_age = req_double(leaves, ex_t, "max_frame_age");
    cfg.border_margin = req_int(leaves, pe_t, "border_margin");
    cfg.min_marker_area = req_double(leaves, pe_t, "min_marker_area");
    cfg.min_block_area = req_double(leaves, pe_t, "min_block_area");
    cfg.min_marker_area_ratio = req_double(leaves, pe_t, "min_marker_area_ratio");

    cfg.control_rate = req_double(leaves, ex_t, "control_rate");
    cfg.policy_rate = req_double(leaves, ex_t, "policy_rate");
    cfg.windup_guard = req_double(leaves, ex_t, "windup_guard");
    cfg.joint_limit_margin = req_double(leaves, ex_t, "joint_limit_margin");
    cfg.workspace_floor_z = req_double(leaves, ex_f, "workspace_floor_z");
    cfg.floor_near_table_margin = req_double(leaves, ex_f, "floor_near_table_margin");
    cfg.path_windup_guard = req_double(leaves, ex_f, "path_windup_guard");
    cfg.carry_z = req_double(leaves, ex_f, "carry_z");
    cfg.carry_yaw = req_double(leaves, ex_f, "carry_yaw");
    cfg.pose_home = req_double_array<kArmDof>(leaves, ex_f, "pose_home");
    cfg.finger_limits = req_double_array<kFingerDof>(leaves, sh_f, "finger_limits");
    cfg.finger_stop_margin = req_double(leaves, ex_f, "finger_stop_margin");
    cfg.closed_stop_grip_lost_margin = req_double(leaves, ex_f, "closed_stop_grip_lost_margin");
    cfg.min_reference_width = req_double(leaves, ex_f, "min_reference_width");
    cfg.finger_still = req_double(leaves, ex_t, "finger_still");
    cfg.arm_still = req_double(leaves, ex_t, "arm_still");
    cfg.finger_still_ticks = req_int(leaves, ex_t, "finger_still_ticks");
    cfg.pre_latch_timeout = req_double(leaves, ex_t, "pre_latch_timeout");

    cfg.train_soft = req_intervals(leaves, sh_f, "train_soft");
    cfg.train_stiff = req_intervals(leaves, sh_f, "train_stiff");
    cfg.eval_soft = req_intervals(leaves, sh_f, "eval_soft");
    cfg.eval_stiff = req_intervals(leaves, sh_f, "eval_stiff");
    cfg.train_light_mass = req_intervals(leaves, sh_f, "train_light_mass");
    cfg.train_heavy_mass = req_intervals(leaves, sh_f, "train_heavy_mass");
    cfg.eval_light_mass = req_intervals(leaves, sh_f, "eval_light_mass");
    cfg.eval_heavy_mass = req_intervals(leaves, sh_f, "eval_heavy_mass");

    cfg.ik = load_ik_spec(leaves, ex_t);
    cfg.expert = load_expert_spec(leaves, ex_t, ex_f);
    cfg.perception = load_perception_spec(leaves, pe_t, pe_f);

    const std::array<std::pair<PromptId, std::string_view>, kPromptCount> prompt_defs{{
        {PromptId::kStiff0, "shared_contracts.ros__parameters.fixed.prompts.P_STIFF_0"},
        {PromptId::kStiff1, "shared_contracts.ros__parameters.fixed.prompts.P_STIFF_1"},
        {PromptId::kMass0, "shared_contracts.ros__parameters.fixed.prompts.P_MASS_0"},
        {PromptId::kMass1, "shared_contracts.ros__parameters.fixed.prompts.P_MASS_1"},
    }};

    for (const auto& [pid, p_sec] : prompt_defs) {
        const std::string axis_str = req_string(leaves, p_sec, "axis");
        const std::string s_cls = req_string(leaves, p_sec, "special_class");
        const std::string s_bin = req_string(leaves, p_sec, "special_bin");
        invariant(axis_str == "STIFFNESS" || axis_str == "MASS",
                  join_msg({p_sec, ".axis invalid: ", axis_str}));
        invariant(s_bin == "BLUE" || s_bin == "RED",
                  join_msg({p_sec, ".special_bin invalid: ", s_bin}));
        invariant(!trim(req_string(leaves, p_sec, "text")).empty(),
                  join_msg({p_sec, ".text cannot be empty"}));
        const SortingAxis axis =
            (axis_str == "STIFFNESS") ? SortingAxis::kStiffness : SortingAxis::kMass;
        invariant((axis == SortingAxis::kStiffness && (s_cls == "SOFT" || s_cls == "STIFF")) ||
                      (axis == SortingAxis::kMass && (s_cls == "LIGHT" || s_cls == "HEAVY")),
                  join_msg({p_sec, ".special_class invalid: ", s_cls}));
        cfg.prompts[static_cast<std::size_t>(pid)] =
            PromptRuleSpec{axis, s_cls, (s_bin == "BLUE") ? BinId::kBlue : BinId::kRed};
    }

    cfg.validate();
    return cfg;
}

SystemConfig SystemConfig::from_yaml_file(const std::filesystem::path& path) {
    // CONTRACT
    invariant(std::filesystem::is_regular_file(path),
              join_msg({"Config file does not exist: ", path.string()}));
    std::ifstream in(path);
    invariant(in.is_open(), join_msg({"Failed to open config file: ", path.string()}));
    std::ostringstream buf;
    buf << in.rdbuf();
    return from_yaml_text(buf.str());
}

}  // namespace vh_control::core
