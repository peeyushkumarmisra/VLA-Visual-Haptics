/**
 * test_urdf_kinematics.cpp
 * What:  Checks kinematics, Jacobian, inverse kinematics and the workspace shield on the real
 *        robot URDF and root params.yaml.
 * Core:  none
 * Shell: all tests, they read the expanded URDF and params.yaml
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace {

using vh_control::core::ContractViolationError;
using vh_control::core::IkOptions;
using vh_control::core::IkResult;
using vh_control::core::JointAngles;
using vh_control::core::kArmDof;
using vh_control::core::kArmDofIndex;
using vh_control::core::kSpatialTwistDim;
using vh_control::core::SystemConfig;
using vh_control::core::UrdfKinematics;

#ifndef VH_TEST_URDF_PATH
#error "VH_TEST_URDF_PATH must be defined by CMakeLists.txt"
#endif

#ifndef VH_PARAMS_YAML_PATH
#error "VH_PARAMS_YAML_PATH must be defined by CMakeLists.txt"
#endif

constexpr double kPiApprox = 3.14159265;
constexpr double kJoint2LowExpected = -1.5;
constexpr double kJoint3HighExpected = 1.4;
constexpr double kJoint4HighExpected = 1.97;
constexpr double kZeroPadXExpectedM = 0.2842;
constexpr double kZeroTipXExpectedM = 0.3067;
constexpr double kZeroTipZExpectedM = 0.1875;
constexpr double kHomeMinZExpectedM = 0.20;
constexpr double kTightTol = 1.0e-9;
constexpr double kPiTol = 1.0e-5;
constexpr double kZeroTol = 1.0e-12;
constexpr double kFdStep = 1.0e-7;
constexpr double kFdTol = 1.0e-7;
constexpr double kTwo = 2.0;

constexpr std::size_t kJoint2Idx = 1;
constexpr std::size_t kJoint3Idx = 2;
constexpr std::size_t kJoint4Idx = 3;
constexpr int kFingerChainDof = 5;
constexpr int kFingerColIdx = 4;
constexpr int kRowVx = 0;
constexpr int kRowVy = 1;
constexpr int kRowVz = 2;
constexpr int kRowWx = 3;
constexpr int kRowWy = 4;
constexpr int kRowWz = 5;

constexpr int kExpectedMaxArenaIters = 25;
constexpr double kFarTargetXM = 2.0;
constexpr double kFarTargetZM = 0.5;
constexpr double kHighDiveYawRad = 0.25;
constexpr double kHighDiveShoulderDeltaRad = 0.45;
constexpr double kLowDiveYawRad = 0.20;
constexpr double kLowDiveShoulderDeltaRad = 0.20;
constexpr double kHugeYawCmdRad = 5.0;
constexpr double kNearStopMarginRad = 0.14;
constexpr double kPastStopExtraRad = 0.40;
constexpr double kBelowFloorJ2Rad = 0.45;
constexpr double kBelowFloorJ3Rad = 1.24;
constexpr double kBelowFloorJ4Rad = -1.49;
constexpr double kEscapeJ2Rad = 0.30;
constexpr double kDeeperJ2Rad = 0.50;
constexpr double kNegativeWindupRad = -0.1;

constexpr std::array<JointAngles, 3> kJacobianTestPoses = {{
    {0.0, -0.388, 1.139, -0.652},
    {0.85, 0.21, 0.74, -1.12},
    {-1.25, -0.62, 0.48, 0.33},
}};
constexpr std::array<double, kFingerChainDof> kFingerTestPose = {0.4, -0.2, 0.8, -0.5, 0.008};

/**
 * Purpose:    Proves frames, limits and forward kinematics match the URDF. With all joints at 0 the
 *             arm points along +X: pad x = 0.2842 m, tip x = 0.3067 m, z = 0.1875 m. Also checks
 *             that pose_home is in the carry zone and cam_side looks along -X.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = file size.
 * Hazards:    Expected numbers match the open_manipulator_x_arm.urdf.xacro geometry.
 */
TEST(UrdfKinematicsTest, RealRobotUrdfLoadsFramesLimitsAndForwardKinematics) {
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    EXPECT_EQ(kin.num_dof(), kArmDof);
    EXPECT_EQ(kin.root_link_name(), "world");
    EXPECT_TRUE(kin.has_frame("gripper_pad_center_link"));
    EXPECT_TRUE(kin.has_frame("gripper_tip_link"));
    EXPECT_TRUE(kin.has_frame("cam_side_optical_frame"));
    EXPECT_TRUE(kin.has_frame("cam_top_optical_frame"));

    EXPECT_NEAR(kin.joint_limit(0).low, -kPiApprox, kPiTol);
    EXPECT_NEAR(kin.joint_limit(kJoint2Idx).low, kJoint2LowExpected, kTightTol);
    EXPECT_NEAR(kin.joint_limit(kJoint3Idx).high, kJoint3HighExpected, kTightTol);
    EXPECT_NEAR(kin.joint_limit(kJoint4Idx).high, kJoint4HighExpected, kTightTol);

    const JointAngles q_zero{0.0, 0.0, 0.0, 0.0};
    const Eigen::Isometry3d pad0 = kin.pad_center_pose(q_zero);
    const Eigen::Isometry3d tip0 = kin.tip_pose(q_zero);
    EXPECT_NEAR(pad0.translation().x(), kZeroPadXExpectedM, kTightTol);
    EXPECT_NEAR(pad0.translation().y(), 0.0, kTightTol);
    EXPECT_NEAR(pad0.translation().z(), kZeroTipZExpectedM, kTightTol);
    EXPECT_NEAR(tip0.translation().x(), kZeroTipXExpectedM, kTightTol);
    EXPECT_NEAR(kin.tip_z(q_zero), kZeroTipZExpectedM, kTightTol);

    EXPECT_GT(kin.tip_z(cfg.pose_home), kHomeMinZExpectedM);
    EXPECT_TRUE(kin.is_in_carry_zone(cfg.pose_home, cfg.carry_z, cfg.carry_yaw));

    const int cam_side_id = kin.find_frame("cam_side_optical_frame");
    const Eigen::Isometry3d tf_cam_side = kin.forward_kinematics(q_zero, cam_side_id);
    const Eigen::Vector3d cam_side_fwd = tf_cam_side.linear() * Eigen::Vector3d(0.0, 0.0, 1.0);
    EXPECT_NEAR(cam_side_fwd.x(), -1.0, kTightTol);
    EXPECT_NEAR(cam_side_fwd.y(), 0.0, kTightTol);
    EXPECT_NEAR(cam_side_fwd.z(), 0.0, kTightTol);
}

/**
 * Purpose:    Compares one column of an analytical Jacobian against central finite differences.
 * Input:      kin UrdfKinematics, j_analytic (6, 4), q JointAngles rad, frame_id int, col size_t.
 * Output:     None.
 * Complexity: O(d) time, O(1) memory, d = chain depth.
 * Hazards:    None.
 */
void verify_jacobian_column(const UrdfKinematics& kin,
                            const Eigen::Matrix<double, kSpatialTwistDim, kArmDofIndex>& j_analytic,
                            const JointAngles& q, int frame_id, std::size_t col) {
    JointAngles q_plus = q;
    JointAngles q_minus = q;
    q_plus[col] += kFdStep;
    q_minus[col] -= kFdStep;
    const Eigen::Isometry3d tf_p = kin.forward_kinematics(q_plus, frame_id);
    const Eigen::Isometry3d tf_m = kin.forward_kinematics(q_minus, frame_id);
    const Eigen::Vector3d v_fd = (tf_p.translation() - tf_m.translation()) / (kTwo * kFdStep);
    const Eigen::Vector3d w_fd =
        UrdfKinematics::so3_log(tf_p.linear() * tf_m.linear().transpose()) / (kTwo * kFdStep);
    const auto icol = static_cast<int>(col);
    EXPECT_NEAR(j_analytic(kRowVx, icol), v_fd.x(), kFdTol);
    EXPECT_NEAR(j_analytic(kRowVy, icol), v_fd.y(), kFdTol);
    EXPECT_NEAR(j_analytic(kRowVz, icol), v_fd.z(), kFdTol);
    EXPECT_NEAR(j_analytic(kRowWx, icol), w_fd.x(), kFdTol);
    EXPECT_NEAR(j_analytic(kRowWy, icol), w_fd.y(), kFdTol);
    EXPECT_NEAR(j_analytic(kRowWz, icol), w_fd.z(), kFdTol);
}

/**
 * Purpose:    Compares all 4 columns of the analytical Jacobian for one pose and frame against
 *             central finite differences.
 * Input:      kin UrdfKinematics, q JointAngles rad, frame_id int.
 * Output:     None.
 * Complexity: O(d) time, O(1) memory, d = chain depth.
 * Hazards:    None.
 */
void verify_jacobian_pose_frame(const UrdfKinematics& kin, const JointAngles& q, int frame_id) {
    const Eigen::Matrix<double, kSpatialTwistDim, kArmDofIndex> j_analytic =
        kin.geometric_jacobian(q, frame_id);
    for (std::size_t col = 0; col < kArmDof; ++col) {
        verify_jacobian_column(kin, j_analytic, q, frame_id, col);
    }
}

/**
 * Purpose:    Asserts that every joint value in q is finite and inside the URDF limits.
 * Input:      kin UrdfKinematics, q JointAngles rad.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
void expect_within_urdf_limits(const UrdfKinematics& kin, const JointAngles& q) {
    for (std::size_t j = 0; j < kArmDof; ++j) {
        EXPECT_TRUE(std::isfinite(q[j]));
        EXPECT_GE(q[j], kin.joint_limit(j).low - kZeroTol);
        EXPECT_LE(q[j], kin.joint_limit(j).high + kZeroTol);
    }
}

/**
 * Purpose:    Solves one arena waypoint and verifies convergence, accuracy, floor clearance and
 *             joint limits.
 * Input:      kin UrdfKinematics, cfg SystemConfig, ik_opts IkOptions, target_pos (3,) m,
 *             seed JointAngles rad.
 * Output:     JointAngles rad, converged solution to seed the next waypoint.
 * Complexity: O(k * d) time, O(1) memory, k = iterations, d = chain depth.
 * Hazards:    None.
 */
JointAngles verify_arena_waypoint(const UrdfKinematics& kin, const SystemConfig& cfg,
                                  const IkOptions& ik_opts, const Eigen::Vector3d& target_pos,
                                  const JointAngles& seed) {
    const IkResult res = kin.solve_task_ik(target_pos, cfg.expert.grasp_pitch, seed, ik_opts);
    EXPECT_TRUE(res.converged);
    EXPECT_LT(res.iterations, kExpectedMaxArenaIters);
    EXPECT_LT(res.pos_error_m, cfg.ik.pos_tol);
    EXPECT_LT(res.rot_error_rad, cfg.ik.rot_tol);

    const Eigen::Isometry3d solved_pad = kin.pad_center_pose(res.q);
    EXPECT_NEAR(solved_pad.translation().x(), target_pos.x(), cfg.ik.pos_tol);
    EXPECT_NEAR(solved_pad.translation().y(), target_pos.y(), cfg.ik.pos_tol);
    EXPECT_NEAR(solved_pad.translation().z(), target_pos.z(), cfg.ik.pos_tol);
    EXPECT_GE(kin.tip_z(res.q), cfg.workspace_floor_z);
    expect_within_urdf_limits(kin, res.q);
    return res.q;
}

/**
 * Purpose:    Proves the Jacobian matches central finite differences in 3 poses plus a prismatic
 *             finger joint.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory, fixed number of poses.
 * Hazards:    A much smaller finite-difference step lets rounding errors dominate.
 */
TEST(UrdfKinematicsTest, AnalyticalGeometricJacobianMatchesCentralFiniteDifferences) {
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    for (const JointAngles& q : kJacobianTestPoses) {
        verify_jacobian_pose_frame(kin, q, kin.pad_center_frame_id());
        verify_jacobian_pose_frame(kin, q, kin.tip_frame_id());
    }

    const auto finger_kin = UrdfKinematics::from_urdf_file(
        VH_TEST_URDF_PATH, {"joint1", "joint2", "joint3", "joint4", "gripper_left_joint"},
        "gripper_left_link", "gripper_tip_link");
    Eigen::VectorXd q5(kFingerChainDof);
    for (int idx = 0; idx < kFingerChainDof; ++idx) {
        q5(idx) = kFingerTestPose[static_cast<std::size_t>(idx)];
    }
    const int left_id = finger_kin.find_frame("gripper_left_link");
    const Eigen::MatrixXd j5 = finger_kin.geometric_jacobian_n(q5, left_id);
    Eigen::VectorXd q5_p = q5;
    Eigen::VectorXd q5_m = q5;
    q5_p(kFingerColIdx) += kFdStep;
    q5_m(kFingerColIdx) -= kFdStep;
    const Eigen::Vector3d prism_fd =
        (finger_kin.forward_kinematics_n(q5_p, left_id).translation() -
         finger_kin.forward_kinematics_n(q5_m, left_id).translation()) /
        (kTwo * kFdStep);
    EXPECT_NEAR(j5(kRowVx, kFingerColIdx), prism_fd.x(), kFdTol);
    EXPECT_NEAR(j5(kRowVy, kFingerColIdx), prism_fd.y(), kFdTol);
    EXPECT_NEAR(j5(kRowVz, kFingerColIdx), prism_fd.z(), kFdTol);
    EXPECT_NEAR(j5(kRowWx, kFingerColIdx), 0.0, kZeroTol);
    EXPECT_NEAR(j5(kRowWy, kFingerColIdx), 0.0, kZeroTol);
    EXPECT_NEAR(j5(kRowWz, kFingerColIdx), 0.0, kZeroTol);
}

/**
 * Purpose:    Proves the solver reaches every params.yaml arena waypoint within ik tolerances and
 *             stays inside URDF limits for an unreachable target.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory, fixed number of waypoints.
 * Hazards:    Each solution seeds the next waypoint, matching ExpertFsm::solve_arena_waypoints.
 */
TEST(UrdfKinematicsTest, DlsJacobianIkSolvesAllArenaWaypointsAndRejectsUnreachableCleanly) {
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const IkOptions ik_opts = IkOptions::from_spec(cfg.ik);
    const auto& exp = cfg.expert;

    const std::array<Eigen::Vector3d, 9> arena_positions = {{
        Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.pregrasp_z),
        Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.grasp_z),
        Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.lift_z),
        Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.carry_waypoint_z),
        Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.retreat_high_z),
        Eigen::Vector3d(exp.blue_bin_xy[0], exp.blue_bin_xy[1], exp.place_high_z),
        Eigen::Vector3d(exp.blue_bin_xy[0], exp.blue_bin_xy[1], exp.place_low_z),
        Eigen::Vector3d(exp.red_bin_xy[0], exp.red_bin_xy[1], exp.place_high_z),
        Eigen::Vector3d(exp.red_bin_xy[0], exp.red_bin_xy[1], exp.place_low_z),
    }};

    JointAngles seed = cfg.pose_home;
    for (const Eigen::Vector3d& target_pos : arena_positions) {
        seed = verify_arena_waypoint(kin, cfg, ik_opts, target_pos, seed);
    }

    const IkResult far_res = kin.solve_task_ik(Eigen::Vector3d(kFarTargetXM, 0.0, kFarTargetZM),
                                               0.0, cfg.pose_home, ik_opts);
    EXPECT_FALSE(far_res.converged);
    expect_within_urdf_limits(kin, far_res.q);
}

/**
 * Purpose:    Proves the shield on 4 cases: high dive freezes pitch while allowing yaw, near-table
 *             dive freezes all joints, wind-up and joint limits clamp cleanly, and below-floor
 *             poses permit only upward escape.
 * Input:      None.
 * Output:     None.
 * Complexity: O(1) time, O(1) memory, fixed number of poses.
 * Hazards:    Uses arena waypoints and floor margins loaded directly from params.yaml.
 */
TEST(UrdfKinematicsTest, ControlBarrierWorkspaceShieldBlocksDivesAndAllowsEscape) {
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    const IkOptions ik_opts = IkOptions::from_spec(cfg.ik);
    const auto& exp = cfg.expert;

    const JointAngles q_pregrasp =
        kin.solve_task_ik(Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.pregrasp_z),
                          exp.grasp_pitch, cfg.pose_home, ik_opts)
            .q;
    ASSERT_GT(kin.tip_z(q_pregrasp), cfg.workspace_floor_z + cfg.floor_near_table_margin);
    const JointAngles q_dive_with_yaw{kHighDiveYawRad, q_pregrasp[1] + kHighDiveShoulderDeltaRad,
                                      q_pregrasp[kJoint3Idx], q_pregrasp[kJoint4Idx]};
    ASSERT_LT(kin.tip_z(q_dive_with_yaw), cfg.workspace_floor_z);
    const auto proj_high = kin.project_arm_command(
        q_dive_with_yaw, q_pregrasp, q_pregrasp, cfg.windup_guard, cfg.workspace_floor_z,
        cfg.floor_near_table_margin, cfg.joint_limit_margin);
    EXPECT_TRUE(proj_high.floor_clamped);
    EXPECT_GE(proj_high.tip_z_m, cfg.workspace_floor_z);
    EXPECT_NEAR(proj_high.q_safe[0], kHighDiveYawRad, kTightTol);
    EXPECT_NEAR(proj_high.q_safe[1], q_pregrasp[1], kTightTol);

    const JointAngles q_grasp =
        kin.solve_task_ik(Eigen::Vector3d(exp.pedestal_xy[0], exp.pedestal_xy[1], exp.grasp_z),
                          exp.grasp_pitch, q_pregrasp, ik_opts)
            .q;
    ASSERT_LT(kin.tip_z(q_grasp), cfg.workspace_floor_z + cfg.floor_near_table_margin);
    const JointAngles q_low_dive{kLowDiveYawRad, q_grasp[1] + kLowDiveShoulderDeltaRad,
                                 q_grasp[kJoint3Idx], q_grasp[kJoint4Idx]};
    ASSERT_LT(kin.tip_z(q_low_dive), cfg.workspace_floor_z);
    const auto proj_low = kin.project_arm_command(
        q_low_dive, q_grasp, q_grasp, cfg.windup_guard, cfg.workspace_floor_z,
        cfg.floor_near_table_margin, cfg.joint_limit_margin);
    EXPECT_TRUE(proj_low.floor_clamped);
    EXPECT_NEAR(proj_low.q_safe[0], q_grasp[0], kTightTol);
    EXPECT_GE(proj_low.tip_z_m, cfg.workspace_floor_z);

    JointAngles q_huge = cfg.pose_home;
    q_huge[0] = kHugeYawCmdRad;
    const auto proj_wind = kin.project_arm_command(
        q_huge, cfg.pose_home, cfg.pose_home, cfg.windup_guard, cfg.workspace_floor_z,
        cfg.floor_near_table_margin, cfg.joint_limit_margin);
    EXPECT_TRUE(proj_wind.windup_clamped);
    EXPECT_NEAR(proj_wind.q_safe[0], cfg.pose_home[0] + cfg.windup_guard, kTightTol);

    JointAngles q_near_stop = cfg.pose_home;
    q_near_stop[0] = kin.joint_limit(0).high - kNearStopMarginRad;
    JointAngles q_past_stop = q_near_stop;
    q_past_stop[0] += kPastStopExtraRad;
    const auto proj_lim = kin.project_arm_command(
        q_past_stop, q_near_stop, q_near_stop, cfg.windup_guard, cfg.workspace_floor_z,
        cfg.floor_near_table_margin, cfg.joint_limit_margin);
    EXPECT_TRUE(proj_lim.joint_limit_clamped);
    EXPECT_NEAR(proj_lim.q_safe[0], kin.joint_limit(0).high - cfg.joint_limit_margin, kTightTol);

    const JointAngles q_below{0.0, kBelowFloorJ2Rad, kBelowFloorJ3Rad, kBelowFloorJ4Rad};
    ASSERT_LT(kin.tip_z(q_below), cfg.workspace_floor_z);
    const JointAngles q_escape{0.0, kEscapeJ2Rad, kBelowFloorJ3Rad, kBelowFloorJ4Rad};
    ASSERT_GT(kin.tip_z(q_escape), kin.tip_z(q_below));
    const auto proj_esc =
        kin.project_arm_command(q_escape, q_below, q_below, cfg.windup_guard, cfg.workspace_floor_z,
                                cfg.floor_near_table_margin, cfg.joint_limit_margin);
    EXPECT_FALSE(proj_esc.floor_clamped);
    EXPECT_GT(proj_esc.tip_z_m, kin.tip_z(q_below));

    const JointAngles q_deeper{0.0, kDeeperJ2Rad, kBelowFloorJ3Rad, kBelowFloorJ4Rad};
    const auto proj_deeper =
        kin.project_arm_command(q_deeper, q_below, q_below, cfg.windup_guard, cfg.workspace_floor_z,
                                cfg.floor_near_table_margin, cfg.joint_limit_margin);
    EXPECT_TRUE(proj_deeper.floor_clamped);
    EXPECT_NEAR(proj_deeper.tip_z_m, kin.tip_z(q_below), kTightTol);
}

/**
 * Purpose:    Proves empty or malformed XML, unknown frames, NaN and negative wind-up guard are
 *             rejected immediately.
 * Input:      None.
 * Output:     None.
 * Complexity: O(n) time, O(n) memory, n = URDF size.
 * Hazards:    The "robot element" message printed by urdfdom is expected here.
 */
TEST(UrdfKinematicsTest, NegativeSpaceRejectsMalformedUrdfMissingFramesAndNonFiniteInputs) {
    EXPECT_THROW((void)UrdfKinematics::from_urdf_xml(""), ContractViolationError);
    EXPECT_THROW((void)UrdfKinematics::from_urdf_xml("<not_a_robot/>"), ContractViolationError);
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg = SystemConfig::from_yaml_file(VH_PARAMS_YAML_PATH);
    EXPECT_THROW((void)kin.find_frame("non_existent_tcp_link"), ContractViolationError);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)kin.tip_z({nan, 0.0, 0.0, 0.0}), ContractViolationError);
    EXPECT_THROW((void)kin.project_arm_command({0.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0, 0.0},
                                               {0.0, 0.0, 0.0, 0.0}, kNegativeWindupRad,
                                               cfg.workspace_floor_z, cfg.floor_near_table_margin,
                                               cfg.joint_limit_margin),
                 ContractViolationError);
}

}  // namespace
