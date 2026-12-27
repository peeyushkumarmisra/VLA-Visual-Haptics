/**
 * urdf_kinematics.hpp
 * What:  Arm kinematics read from the real URDF: forward and inverse kinematics, the Jacobian and
 *        the 50 Hz shield that keeps the arm above the table. No link length is written in C++.
 * Core:  every function except from_urdf_file
 * Shell: UrdfKinematics::from_urdf_file
 */

#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/system_config.hpp"

namespace vh_control::core {

inline constexpr std::string_view kDefaultPadCenterLink = "gripper_pad_center_link";
inline constexpr std::string_view kDefaultTipLink = "gripper_tip_link";
inline constexpr int kSpatialTwistDim = 6;
inline constexpr int kArmDofIndex = static_cast<int>(kArmDof);

/** URDF joint types this class supports. */
// TYPED
enum class JointKind : std::uint8_t { kFixed = 0, kRevolute = 1, kContinuous = 2, kPrismatic = 3 };

/**
 * Settings of the damped-least-squares inverse-kinematics solver, populated from params.yaml.
 *
 * weights:        importance of [x, y, z, rx, ry, rz] errors, root frame.
 * damping_lambda: base damping, keeps steps small near singularities.
 * max_step_rad:   largest joint change per iteration, rad or m.
 * pos_tol_m:      position counts as reached below this, m.
 * rot_tol_rad:    orientation counts as reached below this, rad.
 * max_iters:      iteration cap, so the run time is bounded.
 */
// TYPED
struct IkOptions {
    Eigen::Matrix<double, kSpatialTwistDim, 1> weights{
        Eigen::Matrix<double, kSpatialTwistDim, 1>::Zero()};
    double damping_lambda{0.0};
    double max_step_rad{0.0};
    double pos_tol_m{0.0};
    double rot_tol_rad{0.0};
    int max_iters{0};

    /**
     * Purpose:    Builds solver options from the tunable IkSpec loaded out of params.yaml.
     * Input:      spec IkSpec, validated solver parameters.
     * Output:     IkOptions, ready for solve_pose_ik and solve_task_ik.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError if any parameter in spec is non-positive or non-finite.
     */
    [[nodiscard]] static IkOptions from_spec(const IkSpec& spec);
};

/** Inverse kinematics result for any number of joints. Check converged before using q. */
// TYPED
struct IkResultN {
    Eigen::VectorXd q;
    bool converged{false};
    int iterations{0};
    double pos_error_m{0.0};
    double rot_error_rad{0.0};
};

/** Inverse kinematics result for the 4-joint arm. Check converged before using q. */
// TYPED
struct IkResult {
    JointAngles q{0.0, 0.0, 0.0, 0.0};
    bool converged{false};
    int iterations{0};
    double pos_error_m{0.0};
    double rot_error_rad{0.0};
};

/** What the workspace shield returns: the safe pose, the tip height and which limits acted. */
// TYPED
struct ProjectedArmCommand {
    JointAngles q_safe{0.0, 0.0, 0.0, 0.0};
    double tip_z_m{0.0};
    bool windup_clamped{false};
    bool joint_limit_clamped{false};
    bool floor_clamped{false};
};

/** Kinematic model compiled once from a URDF, then only read. */
class UrdfKinematics {
  public:
    /**
     * Purpose:    Names the 4 arm joints of vh_description, in command order.
     * Input:      None.
     * Output:     4 strings, joint1 to joint4.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] static std::vector<std::string> default_arm_joints();

    /**
     * Purpose:    Turns URDF text into a flat tree that is fast to walk at 50 Hz.
     * Input:      urdf_xml string_view, expanded URDF, no xacro.
     *             active_joints strings, joints to control, in command order.
     *             pad_center_link string_view, frame between the two pads.
     *             tip_link string_view, frame at the front edge of the pads.
     * Output:     UrdfKinematics, ready to use.
     * Complexity: O(n * d) time, O(n * d) memory, n = links, d = depth of the tree.
     * Hazards:    ContractViolationError on broken XML, a missing frame, joint or limit, a
     *             duplicate joint name or an unsupported joint type. Allocates, so call only at
     *             startup.
     */
    [[nodiscard]] static UrdfKinematics from_urdf_xml(
        std::string_view urdf_xml,
        const std::vector<std::string>& active_joints = default_arm_joints(),
        std::string_view pad_center_link = kDefaultPadCenterLink,
        std::string_view tip_link = kDefaultTipLink);

    /**
     * Purpose:    Loads the model from an expanded .urdf file on disk.
     * Input:      urdf_path, location of the .urdf file.
     *             active_joints strings, joints to control, in command order.
     *             pad_center_link string_view, frame between the two pads.
     *             tip_link string_view, frame at the front edge of the pads.
     * Output:     UrdfKinematics, ready to use.
     * Complexity: O(n * d) time, O(n * d) memory, n = links, d = depth of the tree.
     * Hazards:    ContractViolationError when the file cannot be opened, plus everything
     *             from_urdf_xml throws.
     */
    [[nodiscard]] static UrdfKinematics from_urdf_file(
        const std::filesystem::path& urdf_path,
        const std::vector<std::string>& active_joints = default_arm_joints(),
        std::string_view pad_center_link = kDefaultPadCenterLink,
        std::string_view tip_link = kDefaultTipLink);

    /**
     * Purpose:    Tells callers how many joints a pose must have.
     * Input:      None.
     * Output:     size_t, number of controlled joints.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] std::size_t num_dof() const noexcept { return joint_limits_.size(); }

    /**
     * Purpose:    Names the frame that all poses are measured in.
     * Input:      None.
     * Output:     const string&, owned by this object.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The reference dies with the object.
     */
    [[nodiscard]] const std::string& root_link_name() const noexcept { return root_link_name_; }

    /**
     * Purpose:    Gives the grasp point frame without a name lookup.
     * Input:      None.
     * Output:     int, frame id.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] int pad_center_frame_id() const noexcept { return pad_center_frame_id_; }

    /**
     * Purpose:    Gives the fingertip frame without a name lookup.
     * Input:      None.
     * Output:     int, frame id.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] int tip_frame_id() const noexcept { return tip_frame_id_; }

    /**
     * Purpose:    Asks if a link exists, without throwing.
     * Input:      link_name string_view.
     * Output:     bool, true when the link exists.
     * Complexity: O(1) time on average, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] bool has_frame(std::string_view link_name) const;

    /**
     * Purpose:    Turns a link name into an id once, so loops can skip the lookup.
     * Input:      link_name string_view.
     * Output:     int, frame id.
     * Complexity: O(1) time on average, O(1) memory.
     * Hazards:    ContractViolationError when the link does not exist.
     */
    [[nodiscard]] int find_frame(std::string_view link_name) const;

    /**
     * Purpose:    Gives the URDF limits of one joint.
     * Input:      dof_index size_t, 0 to num_dof() - 1.
     * Output:     const Interval&, rad or m.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError when dof_index is out of bounds.
     */
    [[nodiscard]] const Interval& joint_limit(std::size_t dof_index) const;

    /**
     * Purpose:    Gives the URDF limits of all joints.
     * Input:      None.
     * Output:     const vector&, rad or m, one entry per joint.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The reference dies with the object.
     */
    [[nodiscard]] const std::vector<Interval>& joint_limits() const noexcept {
        return joint_limits_;
    }

    /**
     * Purpose:    Computes where a frame is, for any number of joints.
     * Input:      q (n,) double, rad or m.
     *             frame_id int.
     * Output:     Isometry3d, frame pose in the root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, wrong DOF or invalid frame_id.
     */
    [[nodiscard]] Eigen::Isometry3d forward_kinematics_n(const Eigen::VectorXd& q,
                                                         int frame_id) const;

    /**
     * Purpose:    Maps joint speeds to frame speed, for any number of joints.
     * Input:      q (n,) double, rad or m.
     *             frame_id int.
     * Output:     (6, n) double, rows [vx, vy, vz, wx, wy, wz] in the root frame.
     * Complexity: O(d + n) time, O(n) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, wrong DOF or invalid frame_id. Allocates.
     */
    [[nodiscard]] Eigen::MatrixXd geometric_jacobian_n(const Eigen::VectorXd& q,
                                                       int frame_id) const;

    /**
     * Purpose:    Finds joint values that reach a full pose, with damped least squares.
     * Input:      target_pose Isometry3d, root frame, m.
     *             frame_id int.
     *             q_seed (n,) double, start guess, rad or m.
     *             opts IkOptions, loaded from params.yaml.
     * Output:     IkResultN, best joint values found, always inside URDF limits.
     * Complexity: O(k * (d + n^3)) time, O(n^2) memory, k = iterations, d = chain depth.
     * Hazards:    ContractViolationError on bad input or options. Unreachable targets leave
     *             converged false. Allocates on every iteration.
     */
    [[nodiscard]] IkResultN solve_pose_ik_n(const Eigen::Isometry3d& target_pose, int frame_id,
                                            const Eigen::VectorXd& q_seed,
                                            const IkOptions& opts) const;

    /**
     * Purpose:    Computes where a frame is, for the 4-joint arm.
     * Input:      q (4,) double rad.
     *             frame_id int.
     * Output:     Isometry3d, frame pose in the root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, wrong DOF or invalid frame_id.
     */
    [[nodiscard]] Eigen::Isometry3d forward_kinematics(const JointAngles& q, int frame_id) const;

    /**
     * Purpose:    Computes the grasp point between the pads.
     * Input:      q (4,) double rad.
     * Output:     Isometry3d, root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    [[nodiscard]] Eigen::Isometry3d pad_center_pose(const JointAngles& q) const;

    /**
     * Purpose:    Computes the front edge of the gripper.
     * Input:      q (4,) double rad.
     * Output:     Isometry3d, root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    [[nodiscard]] Eigen::Isometry3d tip_pose(const JointAngles& q) const;

    /**
     * Purpose:    Gives the fingertip height that the floor check uses.
     * Input:      q (4,) double rad.
     * Output:     double m, height above z = 0 of the root frame.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    [[nodiscard]] double tip_z(const JointAngles& q) const;

    /**
     * Purpose:    Maps joint speeds to frame speed, for the 4-joint arm.
     * Input:      q (4,) double rad.
     *             frame_id int.
     * Output:     (6, 4) double, rows [vx, vy, vz, wx, wy, wz] in the root frame.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, non-4-DOF chain or invalid frame_id.
     */
    [[nodiscard]] Eigen::Matrix<double, kSpatialTwistDim, kArmDofIndex> geometric_jacobian(
        const JointAngles& q, int frame_id) const;

    /**
     * Purpose:    Same solver as solve_pose_ik_n, for the 4-joint arm.
     * Input:      target_pose Isometry3d, root frame, m.
     *             frame_id int.
     *             q_seed (4,) double rad, start guess.
     *             opts IkOptions, loaded from params.yaml.
     * Output:     IkResult, best joint values found, always inside URDF limits.
     * Complexity: O(k * d) time, O(1) memory, k = iterations, d = chain depth.
     * Hazards:    ContractViolationError on bad input or non-4-DOF chain. Check converged.
     *             Allocates through solve_pose_ik_n, so keep out of hard real-time loops.
     */
    [[nodiscard]] IkResult solve_pose_ik(const Eigen::Isometry3d& target_pose, int frame_id,
                                         const JointAngles& q_seed, const IkOptions& opts) const;

    /**
     * Purpose:    Reaches a grasp point with a given tool pitch; yaw follows from target x, y.
     * Input:      target_pad_pos_m (3,) double m, root frame.
     *             target_pitch_rad double rad, positive = nose down.
     *             q_seed (4,) double rad, start guess.
     *             opts IkOptions, loaded from params.yaml.
     * Output:     IkResult, best joint values found, always inside URDF limits.
     * Complexity: O(k * d) time, O(1) memory, k = iterations, d = chain depth.
     * Hazards:    ContractViolationError on bad input or non-4-DOF chain. Check converged.
     *             Straight above the base axis, yaw is taken from q_seed.
     */
    [[nodiscard]] IkResult solve_task_ik(const Eigen::Vector3d& target_pad_pos_m,
                                         double target_pitch_rad, const JointAngles& q_seed,
                                         const IkOptions& opts) const;

    /**
     * Purpose:    Tells if the block counts as being carried: lifted, or turned toward a bin.
     * Input:      q (4,) double rad.
     *             carry_z_m double m, tip height limit.
     *             carry_yaw_rad double rad, base yaw limit.
     * Output:     bool, true when either limit is passed.
     * Complexity: O(d) time, O(1) memory, d = chain depth.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    [[nodiscard]] bool is_in_carry_zone(const JointAngles& q, double carry_z_m,
                                        double carry_yaw_rad) const;

    /**
     * Purpose:    50 Hz workspace barrier: clamps wind-up, joint limits with margin and dives.
     * Input:      q_desired (4,) double rad, untrusted command.
     *             q_cmd_prev (4,) double rad, last safe command.
     *             q_measured (4,) double rad.
     *             windup_guard_rad double rad, largest allowed lead over q_measured.
     *             workspace_floor_z_m double m, lowest allowed tip height.
     *             floor_near_table_margin_m double m, margin above floor where yaw also freezes.
     *             joint_limit_margin_rad double rad, distance kept from every URDF joint limit.
     * Output:     ProjectedArmCommand, safe pose in rad and which limits acted.
     * Complexity: O(d) time, O(1) memory, d = chain depth.
     * Hazards:    ContractViolationError on NaN, Inf, non-positive guard/floor margin, a limit
     *             margin that leaves no joint range or non-4-DOF chain. Below workspace_floor_z_m,
     * only upward recovery commands pass.
     */
    [[nodiscard]] ProjectedArmCommand project_arm_command(
        const JointAngles& q_desired, const JointAngles& q_cmd_prev, const JointAngles& q_measured,
        double windup_guard_rad, double workspace_floor_z_m, double floor_near_table_margin_m,
        double joint_limit_margin_rad) const;

    /**
     * Purpose:    Turns a rotation into axis times angle, the orientation error for the solver.
     * Input:      rotation (3, 3) double, a valid rotation matrix.
     * Output:     (3,) double rad.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    At exactly 180 degrees the axis can point either way.
     */
    [[nodiscard]] static Eigen::Vector3d so3_log(const Eigen::Matrix3d& rotation);

  private:
    /** One link of the flattened tree, with the joint that connects it to its parent. */
    struct CompiledNode {
        std::string link_name;
        std::string joint_name;
        int parent_index{-1};
        JointKind kind{JointKind::kFixed};
        int active_dof_index{-1};
        Eigen::Isometry3d origin_transform{Eigen::Isometry3d::Identity()};
        Eigen::Vector3d axis_local{1.0, 0.0, 0.0};
        std::vector<int> chain_from_root;
    };

    /**
     * Purpose:    Shared forward kinematics behind all public versions.
     * Input:      q_ptr double*, q_len values, rad or m.
     *             q_len size_t, must equal num_dof().
     *             frame_id int.
     * Output:     Isometry3d, frame pose in the root frame, m.
     * Complexity: O(d) time, O(1) memory, d = chain depth.
     * Hazards:    ContractViolationError on NaN, Inf, wrong DOF or invalid frame_id.
     */
    [[nodiscard]] Eigen::Isometry3d eval_fk_raw(const double* q_ptr, std::size_t q_len,
                                                int frame_id) const;

    /**
     * Purpose:    Shared Jacobian behind all public versions.
     * Input:      q_ptr double*, q_len values, rad or m.
     *             q_len size_t, must equal num_dof().
     *             frame_id int.
     * Output:     col_major_6xn double*, filled with 6 * q_len values, column by column.
     * Complexity: O(d + n) time, O(1) memory up to 16 joints on the chain, d = chain depth.
     * Hazards:    ContractViolationError on NaN, Inf, wrong DOF or invalid frame_id. Allocates
     *             only when a kinematic chain exceeds 16 active joints.
     */
    void eval_jacobian_raw(const double* q_ptr, std::size_t q_len, int frame_id,
                           double* col_major_6xn) const;

    /**
     * Purpose:    Stops an invalid frame id before it is used as an index.
     * Input:      frame_id int.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError when frame_id is out of range.
     */
    void check_frame_id(int frame_id) const;

    /**
     * Purpose:    First half of the shield: stay near q_measured, then clear of joint limits.
     * Input:      q_in (4,) double rad.
     *             q_measured (4,) double rad.
     *             windup_guard_rad double rad.
     *             limit_margin_rad double rad, distance kept from every joint limit.
     * Output:     (4,) double rad; windup_clamped and limit_clamped set to true when active.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The flags are never reset to false here. Both pointers may be nullptr.
     */
    [[nodiscard]] JointAngles clamp_windup_and_limits(const JointAngles& q_in,
                                                      const JointAngles& q_measured,
                                                      double windup_guard_rad,
                                                      double limit_margin_rad, bool* windup_clamped,
                                                      bool* limit_clamped) const;

    std::string root_link_name_;
    std::vector<CompiledNode> nodes_;
    std::unordered_map<std::string, int> link_to_id_;
    std::vector<Interval> joint_limits_;
    int pad_center_frame_id_{-1};
    int tip_frame_id_{-1};
    Eigen::Vector3d first_joint_origin_world_{0.0, 0.0, 0.0};
    Eigen::Vector3d first_joint_axis_world_{0.0, 0.0, 1.0};
};

}  // namespace vh_control::core
