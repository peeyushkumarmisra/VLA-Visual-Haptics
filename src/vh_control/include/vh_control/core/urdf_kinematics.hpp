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

namespace vh_control::core {

inline constexpr std::string_view kDefaultPadCenterLink = "gripper_pad_center_link";
inline constexpr std::string_view kDefaultTipLink = "gripper_tip_link";

/** URDF joint types this class supports. */
// TYPED
enum class JointKind : std::uint8_t { kFixed = 0, kRevolute = 1, kContinuous = 2, kPrismatic = 3 };

/**
 * Settings of the inverse kinematics solver.
 *
 * weights:        importance of [x, y, z, rx, ry, rz] errors, root frame.
 * damping_lambda: base damping, keeps steps small near singularities.
 * max_step_rad:   largest joint change per iteration, rad or m.
 * pos_tol_m:      position counts as reached below this, m.
 * rot_tol_rad:    orientation counts as reached below this, rad.
 * max_iters:      iteration cap, so the run time is bounded.
 */
struct IkOptions {
    Eigen::Matrix<double, 6, 1> weights;
    double damping_lambda{0.03};
    double max_step_rad{0.30};
    double pos_tol_m{1.0e-5};
    double rot_tol_rad{1.0e-4};
    int max_iters{80};

    /**
     * Purpose:    Sets default weights: position counts twice as much as rotation.
     * Input:      None.
     * Output:     IkOptions object.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    IkOptions() { weights << 1.0, 1.0, 1.0, 0.5, 0.5, 0.5; }
};

/** Inverse kinematics result for any number of joints. Check converged before using q. */
struct IkResultN {
    Eigen::VectorXd q;
    bool converged{false};
    int iterations{0};
    double pos_error_m{0.0};
    double rot_error_rad{0.0};
};

/** Inverse kinematics result for the 4-joint arm. Check converged before using q. */
struct IkResult {
    JointAngles q{0.0, 0.0, 0.0, 0.0};
    bool converged{false};
    int iterations{0};
    double pos_error_m{0.0};
    double rot_error_rad{0.0};
};

/** What the workspace shield returns: the safe pose, the tip height and which limits acted. */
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
    static std::vector<std::string> default_arm_joints();

    /**
     * Purpose:    Turns URDF text into a flat tree that is fast to walk at 50 Hz.
     * Input:      urdf_xml string_view, expanded URDF, no xacro.
     *             active_joints strings, joints to control, in command order.
     *             pad_center_link string_view, frame between the two pads.
     *             tip_link string_view, frame at the front edge of the pads.
     * Output:     UrdfKinematics, ready to use.
     * Complexity: O(n * d) time, O(n * d) memory, n = links, d = depth of the tree.
     * Hazards:    ContractViolationError on broken XML, a missing frame, joint or limit, a
     *             duplicate joint name or an unsupported joint type. Allocates, so call it only at
     *             startup.
     */
    static UrdfKinematics from_urdf_xml(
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
     * Hazards:    ContractViolationError when the file can't be opened, plus everything
     *             from_urdf_xml throws.
     */
    static UrdfKinematics from_urdf_file(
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
    std::size_t num_dof() const noexcept { return joint_limits_.size(); }

    /**
     * Purpose:    Names the frame that all poses are measured in.
     * Input:      None.
     * Output:     const string&, owned by this object.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The reference dies with the object.
     */
    const std::string& root_link_name() const noexcept { return root_link_name_; }

    /**
     * Purpose:    Gives the grasp point frame without a name lookup.
     * Input:      None.
     * Output:     int, frame id.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    int pad_center_frame_id() const noexcept { return pad_center_frame_id_; }

    /**
     * Purpose:    Gives the fingertip frame without a name lookup.
     * Input:      None.
     * Output:     int, frame id.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    int tip_frame_id() const noexcept { return tip_frame_id_; }

    /**
     * Purpose:    Asks if a link exists, without throwing.
     * Input:      link_name string_view.
     * Output:     bool, true when the link exists.
     * Complexity: O(1) time on average, O(1) memory.
     * Hazards:    None.
     */
    bool has_frame(std::string_view link_name) const;

    /**
     * Purpose:    Turns a link name into an id once, so loops can skip the lookup.
     * Input:      link_name string_view.
     * Output:     int, frame id.
     * Complexity: O(1) time on average, O(1) memory.
     * Hazards:    ContractViolationError when the link doesn't exist.
     */
    int find_frame(std::string_view link_name) const;

    /**
     * Purpose:    Gives the URDF limits of one joint.
     * Input:      dof_index size_t, 0 to num_dof() - 1.
     * Output:     const Interval&, rad or m.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    ContractViolationError when dof_index is too large.
     */
    const Interval& joint_limit(std::size_t dof_index) const;

    /**
     * Purpose:    Gives the URDF limits of all joints.
     * Input:      None.
     * Output:     const vector&, rad or m, one entry per joint.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The reference dies with the object.
     */
    const std::vector<Interval>& joint_limits() const noexcept { return joint_limits_; }

    /**
     * Purpose:    Computes where a frame is, for any number of joints.
     * Input:      q (n,) double, rad or m.
     *             frame_id int.
     * Output:     Isometry3d, frame pose in the root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, a wrong number of joints or an invalid
     *             frame_id.
     */
    Eigen::Isometry3d forward_kinematics_n(const Eigen::VectorXd& q, int frame_id) const;

    /**
     * Purpose:    Maps joint speeds to frame speed, for any number of joints.
     * Input:      q (n,) double, rad or m.
     *             frame_id int.
     * Output:     (6, n) double, rows [vx, vy, vz, wx, wy, wz] in the root frame.
     * Complexity: O(d + n) time, O(n) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, a wrong number of joints or an invalid
     *             frame_id. Allocates on every call.
     */
    Eigen::MatrixXd geometric_jacobian_n(const Eigen::VectorXd& q, int frame_id) const;

    /**
     * Purpose:    Finds joint values that reach a full pose, with damped least squares.
     * Input:      target_pose Isometry3d, root frame, m.
     *             frame_id int.
     *             q_seed (n,) double, start guess, rad or m.
     *             opts IkOptions.
     * Output:     IkResultN, best joint values found, always inside the limits.
     * Complexity: O(k * (d + n^3)) time, O(n^2) memory, k = iterations, d = links from root to
     *             frame.
     * Hazards:    ContractViolationError on bad input or options. An unreachable target does not
     *             throw: converged stays false. Allocates on every iteration.
     */
    IkResultN solve_pose_ik_n(const Eigen::Isometry3d& target_pose, int frame_id,
                              const Eigen::VectorXd& q_seed,
                              const IkOptions& opts = IkOptions()) const;

    /**
     * Purpose:    Computes where a frame is, for the 4-joint arm.
     * Input:      q (4,) double rad.
     *             frame_id int.
     * Output:     Isometry3d, frame pose in the root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, a wrong number of joints or an invalid
     *             frame_id.
     */
    Eigen::Isometry3d forward_kinematics(const JointAngles& q, int frame_id) const;

    /**
     * Purpose:    Computes the grasp point between the pads.
     * Input:      q (4,) double rad.
     * Output:     Isometry3d, root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    Eigen::Isometry3d pad_center_pose(const JointAngles& q) const;

    /**
     * Purpose:    Computes the front edge of the gripper.
     * Input:      q (4,) double rad.
     * Output:     Isometry3d, root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    Eigen::Isometry3d tip_pose(const JointAngles& q) const;

    /**
     * Purpose:    Gives the fingertip height that the floor check uses.
     * Input:      q (4,) double rad.
     * Output:     double m, height above z = 0 of the root frame.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    double tip_z(const JointAngles& q) const;

    /**
     * Purpose:    Maps joint speeds to frame speed, for the 4-joint arm.
     * Input:      q (4,) double rad.
     *             frame_id int.
     * Output:     (6, 4) double, rows [vx, vy, vz, wx, wy, wz] in the root frame.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, a wrong number of joints or an invalid
     *             frame_id.
     */
    Eigen::Matrix<double, 6, 4> geometric_jacobian(const JointAngles& q, int frame_id) const;

    /**
     * Purpose:    Same solver as solve_pose_ik_n, for the 4-joint arm.
     * Input:      target_pose Isometry3d, root frame, m.
     *             frame_id int.
     *             q_seed (4,) double rad, start guess.
     *             opts IkOptions.
     * Output:     IkResult, best joint values found, always inside the limits.
     * Complexity: O(k * d) time, O(1) memory, k = iterations, d = links from root to frame.
     * Hazards:    ContractViolationError on bad input or a chain that isn't 4-DOF. Check converged.
     *             Allocates through solve_pose_ik_n, so keep it out of hard real-time loops.
     */
    IkResult solve_pose_ik(const Eigen::Isometry3d& target_pose, int frame_id,
                           const JointAngles& q_seed, const IkOptions& opts = IkOptions()) const;

    /**
     * Purpose:    Reaches a grasp point with a given tool pitch. Yaw follows from the target
     *             position.
     * Input:      target_pad_pos_m (3,) double m, root frame.
     *             target_pitch_rad double rad, positive = nose down.
     *             q_seed (4,) double rad, start guess.
     *             opts IkOptions.
     * Output:     IkResult, best joint values found, always inside the limits.
     * Complexity: O(k * d) time, O(1) memory, k = iterations, d = links from root to frame.
     * Hazards:    ContractViolationError on bad input or a chain that isn't 4-DOF. Check converged.
     *             Straight above the base axis, yaw is taken from q_seed.
     */
    IkResult solve_task_ik(const Eigen::Vector3d& target_pad_pos_m, double target_pitch_rad,
                           const JointAngles& q_seed, const IkOptions& opts = IkOptions()) const;

    /**
     * Purpose:    Tells if the block counts as being carried: lifted, or turned toward a bin.
     * Input:      q (4,) double rad.
     *             carry_z_m double m, tip height limit.
     *             carry_yaw_rad double rad, base yaw limit.
     * Output:     bool, true when either limit is passed.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN or Inf.
     */
    bool is_in_carry_zone(const JointAngles& q, double carry_z_m, double carry_yaw_rad) const;

    /**
     * Purpose:    Safety shield, meant to run at 50 Hz on every arm command. Keeps the command
     *             close to the measured pose, inside the joint limits and above the floor.
     * Input:      q_desired (4,) double rad, untrusted command.
     *             q_cmd_prev (4,) double rad, last safe command.
     *             q_measured (4,) double rad.
     *             windup_guard_rad double rad, largest allowed lead over q_measured.
     *             workspace_floor_z_m double m, lowest allowed tip height.
     * Output:     ProjectedArmCommand, safe pose in rad and which limits acted.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, windup_guard_rad <= 0 or a chain that isn't
     *             4-DOF. A dive below the floor freezes joints 2 to 4; within 15 mm of the floor it
     *             freezes base yaw too. If the tip is already below the floor, only upward moves
     *             pass.
     */
    ProjectedArmCommand project_arm_command(const JointAngles& q_desired,
                                            const JointAngles& q_cmd_prev,
                                            const JointAngles& q_measured, double windup_guard_rad,
                                            double workspace_floor_z_m) const;

    /**
     * Purpose:    Turns a rotation into axis times angle, the orientation error for the solver.
     * Input:      rotation (3, 3) double, a valid rotation matrix.
     * Output:     (3,) double rad.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    At exactly 180 degrees the axis can point either way.
     */
    static Eigen::Vector3d so3_log(const Eigen::Matrix3d& rotation);

  private:
    /** One link of the flattened tree, with the joint that connects it to its parent. */
    struct CompiledNode {
        std::string link_name{};
        std::string joint_name{};
        int parent_index{-1};
        JointKind kind{JointKind::kFixed};
        int active_dof_index{-1};
        Eigen::Isometry3d origin_transform{Eigen::Isometry3d::Identity()};
        Eigen::Vector3d axis_local{1.0, 0.0, 0.0};
        std::vector<int> chain_from_root{};
    };

    /**
     * Purpose:    Shared forward kinematics behind all public versions.
     * Input:      q_ptr double*, q_len values, rad or m.
     *             q_len size_t, must equal num_dof().
     *             frame_id int.
     * Output:     Isometry3d, frame pose in the root frame, m.
     * Complexity: O(d) time, O(1) memory, d = links from root to frame.
     * Hazards:    ContractViolationError on NaN, Inf, a wrong number of joints or an invalid
     *             frame_id. q_ptr must point to q_len values.
     */
    Eigen::Isometry3d eval_fk_raw(const double* q_ptr, std::size_t q_len, int frame_id) const;

    /**
     * Purpose:    Shared Jacobian behind all public versions.
     * Input:      q_ptr double*, q_len values, rad or m.
     *             q_len size_t, must equal num_dof().
     *             frame_id int.
     * Output:     col_major_6xn double*, filled with 6 * q_len values, column by column.
     * Complexity: O(d + n) time, O(1) memory up to 16 joints on the chain, d = links from root to
     *             frame.
     * Hazards:    ContractViolationError on NaN, Inf, a wrong number of joints or an invalid
     *             frame_id. col_major_6xn must have room for 6 * q_len values. Past 16 joints it
     *             allocates.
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
     * Purpose:    First half of the shield: stay near the measured pose, then inside joint limits.
     * Input:      q_in (4,) double rad.
     *             q_measured (4,) double rad.
     *             windup_guard_rad double rad.
     * Output:     (4,) double rad. windup_clamped and limit_clamped are set to true when they
     *             acted.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    The flags are never reset to false here. Both may be nullptr.
     */
    JointAngles clamp_windup_and_limits(const JointAngles& q_in, const JointAngles& q_measured,
                                        double windup_guard_rad, bool* windup_clamped,
                                        bool* limit_clamped) const;

    std::string root_link_name_{};
    std::vector<CompiledNode> nodes_{};
    std::unordered_map<std::string, int> link_to_id_{};
    std::vector<Interval> joint_limits_{};
    int pad_center_frame_id_{-1};
    int tip_frame_id_{-1};
    Eigen::Vector3d first_joint_origin_world_{0.0, 0.0, 0.0};
    Eigen::Vector3d first_joint_axis_world_{0.0, 0.0, 1.0};
};

}  // namespace vh_control::core
