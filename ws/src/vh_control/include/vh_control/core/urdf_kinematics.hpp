// =================================================================================================
// FILE: ws/src/vh_control/include/vh_control/core/urdf_kinematics.hpp
// BIG PICTURE:
//   General URDF-driven SE(3) kinematics, 6xN spatial geometric Jacobian, Damped-Least-Squares
//   (Levenberg-Marquardt) inverse kinematics and 50 Hz Control-Barrier Workspace Shield.
//
//   Why this is how industrial robotics stacks (MoveIt / Pinocchio / KDL) are architected:
//     1. ZERO hardcoded link lengths, pad offsets or joint limits in C++! Every transform, axis
//        and `<limit lower="..." upper="..."/>` comes from compiling the real robot URDF once at
//        startup into a flat, cache-friendly topological array.
//     2. Public header depends ONLY on C++17 + Eigen3 (`urdfdom` XML DOM stays private in `.cpp`),
//        and the 4-DOF 50 Hz fast path executes on the stack with ZERO heap allocations.
//     3. `project_arm_command()` enforces forward invariance of the safe workspace set
//        `{ q : tip_z(q) >= workspace_floor_z }` plus encoder wind-up and URDF mechanical stops,
//        while permitting monotone upward escape if the arm ever boots below the floor.
// =================================================================================================

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "vh_control/core/contracts.hpp"

namespace vh_control::core
{

inline constexpr std::string_view kDefaultPadCenterLink = "gripper_pad_center_link";
inline constexpr std::string_view kDefaultTipLink       = "gripper_tip_link";

enum class JointKind : std::uint8_t
{
    kFixed        = 0,
    kRevolute     = 1,
    kContinuous   = 2,
    kPrismatic    = 3
};

struct IkOptions
{
    // 6D task-space weights [wx, wy, wz, w_rx, w_ry, w_rz] in root/world coordinates.
    Eigen::Matrix<double, 6, 1> weights;
    double damping_lambda{0.03};   // Base Levenberg-Marquardt damping near singularities
    double max_step_rad{0.30};     // Per-iteration infinity-norm step trust region [rad or m]
    double pos_tol_m{1.0e-5};      // 10 micrometer Cartesian convergence tolerance [m]
    double rot_tol_rad{1.0e-4};    // 0.1 milliradian SO(3) orientation convergence tolerance [rad]
    int max_iters{80};             // Deterministic real-time iteration cap
    IkOptions()
    {
        weights << 1.0, 1.0, 1.0, 0.5, 0.5, 0.5;
    }
};

struct IkResultN
{
    Eigen::VectorXd q;
    bool converged{false};
    int iterations{0};
    double pos_error_m{0.0};
    double rot_error_rad{0.0};
};

struct IkResult
{
    JointAngles q{0.0, 0.0, 0.0, 0.0};
    bool converged{false};
    int iterations{0};
    double pos_error_m{0.0};
    double rot_error_rad{0.0};
};

struct ProjectedArmCommand
{
    // Output of our 50 Hz Control-Barrier Workspace Shield (`project_arm_command`).
    JointAngles q_safe{0.0, 0.0, 0.0, 0.0};
    double tip_z_m{0.0};
    bool windup_clamped{false};
    bool joint_limit_clamped{false};
    bool floor_clamped{false};
};

class UrdfKinematics
{
public:
    // Default 4-DOF actuated arm chain in `vh_description`.
    static std::vector<std::string> default_arm_joints();
    // Parse and compile a URDF XML string into an immutable, zero-allocation topological tree.
    static UrdfKinematics from_urdf_xml(
        std::string_view urdf_xml,
        const std::vector<std::string>& active_joints       = default_arm_joints(),
        std::string_view pad_center_link                    = kDefaultPadCenterLink,
        std::string_view tip_link                           = kDefaultTipLink);
    // Load and compile an expanded `.urdf` file from disk.
    static UrdfKinematics from_urdf_file(
        const std::filesystem::path& urdf_path,
        const std::vector<std::string>& active_joints       = default_arm_joints(),
        std::string_view pad_center_link                    = kDefaultPadCenterLink,
        std::string_view tip_link                           = kDefaultTipLink);
    // 1. COMPILED URDF INTROSPECTION (ZERO HARDCODED CONSTANTS) =====================================
    std::size_t num_dof() const noexcept 
        {   return joint_limits_.size();    }
    const std::string& root_link_name() const noexcept 
        {   return root_link_name_;         }
    int pad_center_frame_id() const noexcept 
        {   return pad_center_frame_id_;    }
    int tip_frame_id() const noexcept 
        {   return tip_frame_id_;           }

    bool has_frame(std::string_view link_name) const;
    int find_frame(std::string_view link_name) const;
    const Interval& joint_limit(std::size_t dof_index) const;
    const std::vector<Interval>& joint_limits() const noexcept 
        {   return joint_limits_;           }
    // 2. GENERAL N-DOF SE(3) FORWARD KINEMATICS, 6xN JACOBIAN & 6D DLS POSE IK =====================
    Eigen::Isometry3d forward_kinematics_n(const Eigen::VectorXd& q, int frame_id) const;
    Eigen::MatrixXd geometric_jacobian_n(const Eigen::VectorXd& q, int frame_id) const;
    IkResultN solve_pose_ik_n(
        const Eigen::Isometry3d& target_pose,
        int frame_id,
        const Eigen::VectorXd& q_seed,
        const IkOptions& opts = IkOptions()
    ) const;
    // 3. ZERO-ALLOCATION 4-DOF REAL-TIME FAST PATH (`JointAngles`) ==================================
    Eigen::Isometry3d forward_kinematics(const JointAngles& q, int frame_id) const;
    Eigen::Isometry3d pad_center_pose(const JointAngles& q) const;
    Eigen::Isometry3d tip_pose(const JointAngles& q) const;
    double tip_z(const JointAngles& q) const;
    Eigen::Matrix<double, 6, 4> geometric_jacobian(const JointAngles& q, int frame_id) const;
    IkResult solve_pose_ik(
        const Eigen::Isometry3d& target_pose,
        int frame_id,
        const JointAngles& q_seed,
        const IkOptions& opts = IkOptions()
    ) const;
    // Solve 3D pad-center Cartesian target `(x, y, z)` + world tool pitch `pitch_rad` (positive =
    // nose down) by aligning yaw with the true URDF base-joint origin and running 6D SE(3) DLS IK.
    IkResult solve_task_ik(
        const Eigen::Vector3d& target_pad_pos_m,
        double target_pitch_rad,
        const JointAngles& q_seed,
        const IkOptions& opts = IkOptions()
    ) const;
    // True once the gripper tip is lifted into the carry envelope or rotated toward a sorting bin.
    bool is_in_carry_zone(
        const JointAngles& q, 
        double carry_z_m, 
        double carry_yaw_rad
    ) const;
    // == 4. 50 Hz CONTROL-BARRIER WORKSPACE SHIELD ==================================================
    // Projects an untrusted arm command onto:
    //   (A) Encoder wind-up box `[q_measured - windup_guard_rad, q_measured + windup_guard_rad]`
    //   (B) URDF mechanical joint limits `[lower, upper]`
    //   (C) SE(3) floor barrier `tip_z(q_safe) >= workspace_floor_z_m` (with upward escape if below)
    ProjectedArmCommand project_arm_command(
        const JointAngles& q_desired,
        const JointAngles& q_cmd_prev,
        const JointAngles& q_measured,
        double windup_guard_rad,
        double workspace_floor_z_m
    ) const;
    // Exact SO(3) logarithmic map `log(R) in R^3` (angle * unit_axis, smooth down to 1e-16 rad).
    static Eigen::Vector3d so3_log(const Eigen::Matrix3d& rotation);

private:
    struct CompiledNode
    {
        std::string link_name{};
        std::string joint_name{};
        int parent_index{-1};
        JointKind kind{JointKind::kFixed};
        int active_dof_index{-1};
        Eigen::Isometry3d origin_transform{Eigen::Isometry3d::Identity()};
        Eigen::Vector3d axis_local{1.0, 0.0, 0.0};
        std::vector<int> chain_from_root{};
    };

    Eigen::Isometry3d eval_fk_raw(
        const double* q_ptr, 
        std::size_t q_len, 
        int frame_id
    ) const;
    void eval_jacobian_raw(
        const double* q_ptr, 
        std::size_t q_len, 
        int frame_id, 
        double* col_major_6xn
    ) const;
    void check_frame_id(int frame_id) const;
    JointAngles clamp_windup_and_limits(
        const JointAngles& q_in,
        const JointAngles& q_measured,
        double windup_guard_rad,
        bool* windup_clamped,
        bool* limit_clamped
    ) const;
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