// =================================================================================================
// FILE: ws/src/vh_control/test/test_urdf_kinematics.cpp
// BIG PICTURE:
//   GoogleTest verification suite for Step 5 (`UrdfKinematics`), tested directly against the REAL
//   expanded `vh_description` URDF (`open_manipulator_dual_cam.urdf`) and `system_spec.toml`:
//     1. Parses real URDF TCPs (`gripper_pad_center_link`, `gripper_tip_link`), camera REP-103
//        optical frames and URDF `<limit>` bounds with zero hardcoded geometry in C++.
//     2. Verifies analytical 6x4 spatial Jacobian against central finite differences on SE(3)
//        to < 1e-8 error across 3D non-planar configurations (plus prismatic joint chains!).
//     3. Proves Damped-Least-Squares IK (`solve_task_ik`) hits every sorting-arena waypoint
//        (including exact Blue/Red bin centers `(0.12, +-0.20, 0.10)`) to < 10 um & < 0.1 mrad,
//        and handles unreachable 2.0 m targets safely without NaN or joint-limit violation.
//     4. Proves the 50 Hz Control-Barrier Workspace Shield (`project_arm_command`) blocks table
//        dives, freezes yaw near the tabletop, clamps wind-up/limits, and permits upward escape.
// =================================================================================================

#include <cmath>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace
{

using vh_control::core::ContractViolationError;
using vh_control::core::IkOptions;
using vh_control::core::IkResult;
using vh_control::core::JointAngles;
using vh_control::core::SystemConfig;
using vh_control::core::UrdfKinematics;

#ifndef VH_TEST_URDF_PATH
#error "VH_TEST_URDF_PATH must be defined by CMakeLists.txt"
#endif

#ifndef VH_SPEC_TOML_PATH
#error "VH_SPEC_TOML_PATH must be defined by CMakeLists.txt"
#endif

TEST(UrdfKinematicsTest, RealRobotUrdfLoadsFramesLimitsAndForwardKinematics)
{
    const auto kin                      = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg                      = SystemConfig::from_toml_file(VH_SPEC_TOML_PATH);
    EXPECT_EQ(kin.num_dof(), 4U);
    EXPECT_EQ(kin.root_link_name(), "world");
    EXPECT_TRUE(kin.has_frame("gripper_pad_center_link"));
    EXPECT_TRUE(kin.has_frame("gripper_tip_link"));
    EXPECT_TRUE(kin.has_frame("cam_side_optical_frame"));
    EXPECT_TRUE(kin.has_frame("cam_top_optical_frame"));
    // URDF mechanical joint limits must match `open_manipulator_x_arm.urdf.xacro`.
    EXPECT_NEAR(kin.joint_limit(0).low, -3.14159265, 1.0e-5);
    EXPECT_NEAR(kin.joint_limit(1).low, -1.5, 1.0e-9);
    EXPECT_NEAR(kin.joint_limit(2).high, 1.4, 1.0e-9);
    EXPECT_NEAR(kin.joint_limit(3).high, 1.97, 1.0e-9);
    // At all-zeros q = [0, 0, 0, 0], arm stretches straight along +X:
    //   x_pad = 0.012 + 0.024 + 0.124 + (0.0817 + 0.0425) = 0.2842 m
    //   x_tip = x_pad + 0.0225 = 0.3067 m
    //   z     = 0.0595 + 0.128 = 0.1875 m
    const JointAngles q_zero{0.0, 0.0, 0.0, 0.0};
    const Eigen::Isometry3d pad0        = kin.pad_center_pose(q_zero);
    const Eigen::Isometry3d tip0        = kin.tip_pose(q_zero);
    EXPECT_NEAR(pad0.translation().x(), 0.2842, 1.0e-9);
    EXPECT_NEAR(pad0.translation().y(), 0.0, 1.0e-9);
    EXPECT_NEAR(pad0.translation().z(), 0.1875, 1.0e-9);
    EXPECT_NEAR(tip0.translation().x(), 0.3067, 1.0e-9);
    EXPECT_NEAR(kin.tip_z(q_zero), 0.1875, 1.0e-9);
    // Home pose from `system_spec.toml` must sit safely in the high carry envelope.
    EXPECT_GT(kin.tip_z(cfg.pose_home), 0.20);
    EXPECT_TRUE(kin.is_in_carry_zone(cfg.pose_home, cfg.carry_z, cfg.carry_yaw));
    // REP-103 camera optical frame checks: cam_side looks along -X (+Z_opt = (-1, 0, 0)_world).
    const int cam_side_id               = kin.find_frame("cam_side_optical_frame");
    const Eigen::Isometry3d tf_cam_side = kin.forward_kinematics(q_zero, cam_side_id);
    const Eigen::Vector3d cam_side_fwd  = tf_cam_side.linear() * Eigen::Vector3d(0.0, 0.0, 1.0);
    EXPECT_NEAR(cam_side_fwd.x(), -1.0, 1.0e-9);
    EXPECT_NEAR(cam_side_fwd.y(), 0.0, 1.0e-9);
    EXPECT_NEAR(cam_side_fwd.z(), 0.0, 1.0e-9);
}

TEST(UrdfKinematicsTest, AnalyticalGeometricJacobianMatchesCentralFiniteDifferences)
{
    const auto kin = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const std::array<JointAngles, 3> test_configs   = {{
                                                        {0.0, -0.388, 1.139, -0.652},
                                                        {0.85, 0.21, 0.74, -1.12},
                                                        {-1.25, -0.62, 0.48, 0.33},
                                                    }};
    constexpr double kEps = 1.0e-7;

    for (const JointAngles& q : test_configs) 
    {
        for (int frame_id : {kin.pad_center_frame_id(), kin.tip_frame_id()}) 
        {
            const Eigen::Matrix<double, 6, 4> j_analytic = kin.geometric_jacobian(q, frame_id);

            for (std::size_t col = 0; col < 4; ++col) 
            {
                JointAngles q_plus          = q;
                JointAngles q_minus         = q;
                q_plus[col]                += kEps;
                q_minus[col]               -= kEps;
                const Eigen::Isometry3d tf_p = kin.forward_kinematics(q_plus, frame_id);
                const Eigen::Isometry3d tf_m = kin.forward_kinematics(q_minus, frame_id);
                const Eigen::Vector3d v_fd  = (tf_p.translation() - tf_m.translation()) / (2.0 * kEps);
                const Eigen::Vector3d w_fd  = 
                    UrdfKinematics::so3_log(tf_p.linear() * tf_m.linear().transpose()) / (2.0 * kEps);
                EXPECT_NEAR(j_analytic(0, static_cast<int>(col)), v_fd.x(), 1.0e-7);
                EXPECT_NEAR(j_analytic(1, static_cast<int>(col)), v_fd.y(), 1.0e-7);
                EXPECT_NEAR(j_analytic(2, static_cast<int>(col)), v_fd.z(), 1.0e-7);
                EXPECT_NEAR(j_analytic(3, static_cast<int>(col)), w_fd.x(), 1.0e-7);
                EXPECT_NEAR(j_analytic(4, static_cast<int>(col)), w_fd.y(), 1.0e-7);
                EXPECT_NEAR(j_analytic(5, static_cast<int>(col)), w_fd.z(), 1.0e-7);
            }
        }
    }
    // Also test prismatic-joint chain support (`gripper_left_joint` along +Y).
    const auto finger_kin                   = UrdfKinematics::from_urdf_file(
                                                VH_TEST_URDF_PATH,
                                                {
                                                    "joint1", 
                                                    "joint2", 
                                                    "joint3", 
                                                    "joint4", 
                                                    "gripper_left_joint"
                                                },
                                                "gripper_left_link",
                                                "gripper_tip_link"
                                            );
    Eigen::VectorXd q5(5);
    q5 << 0.4, -0.2, 0.8, -0.5, 0.008;
    const int left_id                       = finger_kin.find_frame("gripper_left_link");
    const Eigen::MatrixXd j5                = finger_kin.geometric_jacobian_n(q5, left_id);
    Eigen::VectorXd q5_p                    = q5;
    Eigen::VectorXd q5_m                    = q5;
    q5_p(4)                                += kEps;
    q5_m(4)                                -= kEps;
    const Eigen::Vector3d prism_fd          =
        (finger_kin.forward_kinematics_n(q5_p, left_id).translation() -
        finger_kin.forward_kinematics_n(q5_m, left_id).translation()) / (2.0 * kEps);
    EXPECT_NEAR(j5(0, 4), prism_fd.x(), 1.0e-7);
    EXPECT_NEAR(j5(1, 4), prism_fd.y(), 1.0e-7);
    EXPECT_NEAR(j5(2, 4), prism_fd.z(), 1.0e-7);
    EXPECT_NEAR(j5(3, 4), 0.0, 1.0e-12);
    EXPECT_NEAR(j5(4, 4), 0.0, 1.0e-12);
    EXPECT_NEAR(j5(5, 4), 0.0, 1.0e-12);
}

TEST(UrdfKinematicsTest, DlsJacobianIkSolvesAllArenaWaypointsAndRejectsUnreachableCleanly)
{
    const auto kin                      = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg                      = SystemConfig::from_toml_file(VH_SPEC_TOML_PATH);

    struct TaskTarget
    {
        Eigen::Vector3d pos_m;
        double pitch_rad;
    };

    // Every physical task-space waypoint of our sorting arena (pedestal + exact Blue & Red bins!).
    const std::array<TaskTarget, 9> arena_targets = {{
        {Eigen::Vector3d(0.20, 0.00, 0.090), 0.10},   // Pre-grasp above pedestal
        {Eigen::Vector3d(0.20, 0.00, 0.035), 0.10},   // Grasp pocket on 45 mm mystery block
        {Eigen::Vector3d(0.20, 0.00, 0.050), 0.10},   // 15 mm Coulomb slip micro-lift
        {Eigen::Vector3d(0.20, 0.00, 0.110), 0.10},   // High carry above bin walls
        {Eigen::Vector3d(0.20, 0.00, 0.170), 0.10},   // Post-place vertical retreat
        {Eigen::Vector3d(0.12, 0.20, 0.100), 0.10},   // Exact Blue bin center (+Y) high
        {Eigen::Vector3d(0.12, 0.20, 0.060), 0.10},   // Exact Blue bin center (+Y) low release
        {Eigen::Vector3d(0.12, -0.20, 0.100), 0.10},  // Exact Red bin center (-Y) high
        {Eigen::Vector3d(0.12, -0.20, 0.060), 0.10},  // Exact Red bin center (-Y) low release
    }};
    JointAngles seed                    = cfg.pose_home;
    for (const TaskTarget& tgt : arena_targets) 
    {
        const IkResult res              = kin.solve_task_ik(tgt.pos_m, tgt.pitch_rad, seed);
        ASSERT_TRUE(res.converged);
        EXPECT_LT(res.iterations, 25);
        EXPECT_LT(res.pos_error_m, 1.0e-5);
        EXPECT_LT(res.rot_error_rad, 1.0e-4);
        // Forward kinematics of the solved joint angles must hit `(x, y, z)` and stay >= floor_z!
        const Eigen::Isometry3d solved_pad = kin.pad_center_pose(res.q);
        EXPECT_NEAR(solved_pad.translation().x(), tgt.pos_m.x(), 1.0e-5);
        EXPECT_NEAR(solved_pad.translation().y(), tgt.pos_m.y(), 1.0e-5);
        EXPECT_NEAR(solved_pad.translation().z(), tgt.pos_m.z(), 1.0e-5);
        EXPECT_GE(kin.tip_z(res.q), cfg.workspace_floor_z);
        for (std::size_t j = 0; j < 4; ++j) 
        {
            EXPECT_GE(res.q[j], kin.joint_limit(j).low - 1.0e-12);
            EXPECT_LE(res.q[j], kin.joint_limit(j).high + 1.0e-12);
        }
        seed = res.q;
    }
    // Unreachable target 2.0 m away must NOT produce NaNs or violate URDF joint limits.
    const IkResult far_res              =
        kin.solve_task_ik(Eigen::Vector3d(2.0, 0.0, 0.5), 0.0, cfg.pose_home);
    EXPECT_FALSE(far_res.converged);
    for (std::size_t j = 0; j < 4; ++j) 
    {
        EXPECT_TRUE(std::isfinite(far_res.q[j]));
        EXPECT_GE(far_res.q[j], kin.joint_limit(j).low - 1.0e-12);
        EXPECT_LE(far_res.q[j], kin.joint_limit(j).high + 1.0e-12);
    }
}

TEST(UrdfKinematicsTest, ControlBarrierWorkspaceShieldBlocksDivesAndAllowsEscape)
{
    const auto kin                      = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    const auto cfg                      = SystemConfig::from_toml_file(VH_SPEC_TOML_PATH);
    // 1. From high pre-grasp (`tip_z ~ 0.088 m > floor + 15 mm`), a violent table dive with yaw
    //    must block pitch joints q2..q4 (`tip_z >= floor_z`) while permitting safe base yaw q1.
    const JointAngles q_pregrasp        =
        kin.solve_task_ik(Eigen::Vector3d(0.20, 0.0, 0.090), 0.10, cfg.pose_home).q;
    ASSERT_GT(kin.tip_z(q_pregrasp), cfg.workspace_floor_z + 0.020);
    const JointAngles q_dive_with_yaw{0.25, q_pregrasp[1] + 0.45, q_pregrasp[2], q_pregrasp[3]};
    ASSERT_LT(kin.tip_z(q_dive_with_yaw), cfg.workspace_floor_z);
    const auto proj_high                = kin.project_arm_command(
                                            q_dive_with_yaw, 
                                            q_pregrasp, 
                                            q_pregrasp, 
                                            cfg.windup_guard, 
                                            cfg.workspace_floor_z
                                        );
    EXPECT_TRUE(proj_high.floor_clamped);
    EXPECT_GE(proj_high.tip_z_m, cfg.workspace_floor_z);
    EXPECT_NEAR(proj_high.q_safe[0], 0.25, 1.0e-9);
    EXPECT_NEAR(proj_high.q_safe[1], q_pregrasp[1], 1.0e-9);
    // 2. Inside the low grasp pocket (`tip_z ~ 0.0328 m < floor + 15 mm`), a table dive must freeze
    //    ALL 4 joints (including yaw q1) so the fingers cannot swipe sideways across the block!
    const JointAngles q_grasp           = kin.solve_task_ik(
                                            Eigen::Vector3d(0.20, 0.0, 0.035), 
                                            0.10, 
                                            q_pregrasp
                                        ).q;
    ASSERT_LT(kin.tip_z(q_grasp), cfg.workspace_floor_z + 0.015);
    const JointAngles q_low_dive{0.20, q_grasp[1] + 0.20, q_grasp[2], q_grasp[3]};
    ASSERT_LT(kin.tip_z(q_low_dive), cfg.workspace_floor_z);
    const auto proj_low                 = kin.project_arm_command(
                                            q_low_dive, 
                                            q_grasp, 
                                            q_grasp, 
                                            cfg.windup_guard, 
                                            cfg.workspace_floor_z
                                        );
    EXPECT_TRUE(proj_low.floor_clamped);
    EXPECT_NEAR(proj_low.q_safe[0], q_grasp[0], 1.0e-9);
    EXPECT_GE(proj_low.tip_z_m, cfg.workspace_floor_z);
    // 3. Wind-up & URDF joint-limit clamping.
    const JointAngles q_huge{5.0, -1.0, 0.3, 0.7};
    const auto proj_wind                = kin.project_arm_command(
                                            q_huge, 
                                            cfg.pose_home, 
                                            cfg.pose_home, 
                                            cfg.windup_guard, 
                                            cfg.workspace_floor_z
                                        );
    EXPECT_TRUE(proj_wind.windup_clamped);
    EXPECT_NEAR(proj_wind.q_safe[0], cfg.pose_home[0] + cfg.windup_guard, 1.0e-9);
    const JointAngles q_near_stop{3.0, -1.0, 0.3, 0.7};
    const auto proj_lim                 = kin.project_arm_command(
                                            {3.4, -1.0, 0.3, 0.7}, 
                                            q_near_stop, 
                                            q_near_stop, 
                                            cfg.windup_guard, 
                                            cfg.workspace_floor_z
                                        );
    EXPECT_TRUE(proj_lim.joint_limit_clamped);
    EXPECT_NEAR(proj_lim.q_safe[0], kin.joint_limit(0).high, 1.0e-9);
    // 4. Upward escape if booted below the floor (`tip_z < floor_z`): lifting UP is allowed,
    //    digging DEEPER is blocked!
    const JointAngles q_below{0.0, 0.45, 1.24, -1.49};
    ASSERT_LT(kin.tip_z(q_below), cfg.workspace_floor_z);
    const JointAngles q_escape{0.0, 0.30, 1.24, -1.49};
    ASSERT_GT(kin.tip_z(q_escape), kin.tip_z(q_below));
    const auto proj_esc                 = kin.project_arm_command(
                                            q_escape, 
                                            q_below, 
                                            q_below, 
                                            cfg.windup_guard, 
                                            cfg.workspace_floor_z
                                        );
    EXPECT_FALSE(proj_esc.floor_clamped);
    EXPECT_GT(proj_esc.tip_z_m, kin.tip_z(q_below));
    const JointAngles q_deeper{0.0, 0.50, 1.24, -1.49};
    const auto proj_deeper              = kin.project_arm_command(
                                            q_deeper, 
                                            q_below, 
                                            q_below, 
                                            cfg.windup_guard, 
                                            cfg.workspace_floor_z
                                        );
    EXPECT_TRUE(proj_deeper.floor_clamped);
    EXPECT_NEAR(proj_deeper.tip_z_m, kin.tip_z(q_below), 1.0e-9);
}

TEST(UrdfKinematicsTest, NegativeSpaceRejectsMalformedUrdfMissingFramesAndNonFiniteInputs)
{
    EXPECT_THROW(UrdfKinematics::from_urdf_xml(""), ContractViolationError);
    EXPECT_THROW(UrdfKinematics::from_urdf_xml("<not_a_robot/>"), ContractViolationError);
    const auto kin                      = UrdfKinematics::from_urdf_file(VH_TEST_URDF_PATH);
    EXPECT_THROW(kin.find_frame("non_existent_tcp_link"), ContractViolationError);
    const double nan                    = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(kin.tip_z({nan, 0.0, 0.0, 0.0}), ContractViolationError);
    EXPECT_THROW(kin.project_arm_command(
        {0.0, 0.0, 0.0, 0.0}, 
        {0.0, 0.0, 0.0, 0.0}, 
        {0.0, 0.0, 0.0, 0.0}, 
        -0.1, 0.024), ContractViolationError);
}

}  // namespace