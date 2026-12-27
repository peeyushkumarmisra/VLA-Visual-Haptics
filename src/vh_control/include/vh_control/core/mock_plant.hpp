/**
 * mock_plant.hpp
 * What:  Deterministic lightweight C++17 arm, compliant block, Coulomb slip and cam_side mock plant
 *        enabling 200 closed-loop verification episodes inside unit tests without Gazebo.
 * Core:  MockPlant
 * Shell: None (in-memory test plant).
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "vh_control/core/contracts.hpp"
#include "vh_control/core/haptic_tracker.hpp"
#include "vh_control/core/simplex_shield.hpp"
#include "vh_control/core/system_config.hpp"
#include "vh_control/core/urdf_kinematics.hpp"

namespace vh_control::core {

/** Synthetic physics and camera-projection constants used exclusively by MockPlant. */
namespace mock_plant_constants {

constexpr double kMinTrajDurationS = 0.02;
constexpr double kServoLagS = 0.04;
constexpr double kPedestalCaptureRadiusM = 0.030;
constexpr double kPedestalCaptureMaxZM = 0.058;
constexpr double kFingerSlewSpeedMps = 0.12;
constexpr double kBinDropRadiusM = 0.055;
constexpr double kBlockContactFingerPosM = 0.0025;
constexpr double kFingerContactApproachMps = 0.08;
constexpr double kFingerContactSnapTolM = 1.0e-4;
constexpr double kRigidSurrogateStiffnessNpm = 50000.0;
constexpr double kFingerClosedClearanceM = 0.0015;
constexpr double kFingerComplianceAlpha = 0.65;
constexpr double kLiftClearanceAboveGraspM = 0.002;
constexpr double kCameraMaxLateralYM = 0.050;
constexpr double kCameraFovMaxZM = 0.068;
constexpr double kCameraNoiseStdPx = 0.12;
constexpr double kCameraPxPerMeter = 3200.0;
constexpr double kBaseFingerGapM = 0.040;
constexpr double kMinDetectedGapPx = 5.0;
constexpr double kNominalFingerCyPx = 90.0;
constexpr double kNominalBlockCyPx = 92.0;
constexpr double kCyNoiseScale = 0.5;
constexpr double kNominalMarkerAreaPx = 46.0;
constexpr double kNominalBlockAreaPx = 920.0;
constexpr double kDefaultInitialFingerM = 0.018;
constexpr double kDefaultBlockStiffnessNpm = 400.0;
constexpr double kDefaultBlockMassKg = 0.10;
constexpr std::uint32_t kDefaultRngSeed = 42U;

}  // namespace mock_plant_constants

/** Ground-truth physical properties of one randomized mystery block inside MockPlant. */
// TYPED
struct MysteryBlockTruth {
    double stiffness_k_npm{mock_plant_constants::kDefaultBlockStiffnessNpm};
    double mass_kg{mock_plant_constants::kDefaultBlockMassKg};
    bool is_rigid{false};
    StiffnessClass true_stiffness{StiffnessClass::kSoft};
    MassClass true_mass{MassClass::kLight};
};

/**
 * Deterministic in-memory plant simulating 4-DOF servo lag, compliant face-plate compression,
 * two-finger Coulomb friction slip, cam_side projection and Blue/Red bin drops.
 */
class MockPlant {
  public:
    /**
     * Purpose:    Constructs a mock plant parked at cfg.pose_home with open gripper fingers.
     * Input:      config SystemConfig owning arena coordinates, gravity and friction_mu.
     *             kinematics UrdfKinematics reference outliving this plant.
     *             block MysteryBlockTruth specifying true stiffness and mass.
     *             rng_seed uint32 deterministic RNG seed for synthetic pixel noise.
     * Output:     Initialized MockPlant.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    MockPlant(SystemConfig config, const UrdfKinematics& kinematics, const MysteryBlockTruth& block,
              std::uint32_t rng_seed = mock_plant_constants::kDefaultRngSeed)
        : cfg_(std::move(config)),
          kin_(&kinematics),
          block_(block),
          rng_(rng_seed),
          q_meas_(cfg_.pose_home),
          traj_{TrajectoryWaypoint{cfg_.pose_home, {0.0, 0.0, 0.0, 0.0}, 0.0}} {}

    /**
     * Purpose:    Starts a new cubic arm trajectory from the current measured joint pose.
     * Input:      goal JointAngles, duration_s double and now_s double.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void command_trajectory(const JointAngles& goal, double duration_s, double now_s) {
        const double end_s = std::max(mock_plant_constants::kMinTrajDurationS, duration_s);
        follow_path({TrajectoryWaypoint{goal, {0.0, 0.0, 0.0, 0.0}, end_s}}, now_s);
    }

    /**
     * Purpose:    Starts a multi-point trajectory from the current measured joint pose.
     * Input:      points vector of TrajectoryWaypoint with times > 0 and now_s double.
     * Output:     None.
     * Complexity: O(P) time and memory, P = points.
     * Hazards:    None.
     */
    void follow_path(const std::vector<TrajectoryWaypoint>& points, double now_s) {
        traj_.assign(1U, TrajectoryWaypoint{q_meas_, {0.0, 0.0, 0.0, 0.0}, 0.0});
        traj_.insert(traj_.end(), points.begin(), points.end());
        traj_start_s_ = now_s;
    }

    /**
     * Purpose:    Advances arm servo lag, gripper compliance and Coulomb slip by one dt_s tick.
     * Input:      dt_s step duration in s, now_s timestamp in s, safe_force_n applied force in N.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void step(double dt_s, double now_s, double safe_force_n) {
        step_arm_servo(dt_s, now_s);
        const Eigen::Vector3d pad_pos = kin_->pad_center_pose(q_meas_).translation();
        step_gripper_and_slip(dt_s, pad_pos, safe_force_n);
    }

    /**
     * Purpose:    Projects the current finger gap and block height into a synthetic cam_side frame.
     * Input:      stamp_s observation timestamp in s, inject_noise bool to add Gaussian
     *             pixel jitter.
     * Output:     RawProbeSample compatible with HapticTracker::update_observation.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] RawProbeSample observe_camera(double stamp_s, bool inject_noise = true) {
        namespace mp = mock_plant_constants;
        RawProbeSample obs;
        obs.stamp_s = stamp_s;
        const Eigen::Vector3d pad_pos = kin_->pad_center_pose(q_meas_).translation();

        if (std::abs(pad_pos.y()) > mp::kCameraMaxLateralYM || block_dropped_in_bin_) {
            obs.status = ProbeStatus::kNotFound;
            return obs;
        }
        if (pad_pos.z() > mp::kCameraFovMaxZM) {
            obs.status = ProbeStatus::kFovClipped;
            return obs;
        }

        std::normal_distribution<double> px_noise(0.0, inject_noise ? mp::kCameraNoiseStdPx : 0.0);
        const double gap_m = mp::kBaseFingerGapM + (fingers_m_[0] + fingers_m_[1]);
        const double grasp_z = cfg_.expert.grasp_z;
        obs.status = ProbeStatus::kValid;
        obs.d_px =
            std::max(mp::kMinDetectedGapPx, (gap_m * mp::kCameraPxPerMeter) + px_noise(rng_));
        obs.fingers_cy_px = mp::kNominalFingerCyPx -
                            ((pad_pos.z() - grasp_z) * mp::kCameraPxPerMeter) +
                            (mp::kCyNoiseScale * px_noise(rng_));
        const double block_z = holding_block_ ? (pad_pos.z() - slip_offset_m_) : grasp_z;
        obs.block_cy_px = mp::kNominalBlockCyPx - ((block_z - grasp_z) * mp::kCameraPxPerMeter) +
                          (mp::kCyNoiseScale * px_noise(rng_));
        obs.left_marker_area_px = mp::kNominalMarkerAreaPx;
        obs.right_marker_area_px = mp::kNominalMarkerAreaPx;
        obs.block_area_px = mp::kNominalBlockAreaPx;
        return obs;
    }

    /**
     * Purpose:    Returns the current simulated 4-DOF joint angles in rad.
     * Input:      None.
     * Output:     const JointAngles&.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] const JointAngles& q_measured() const noexcept { return q_meas_; }

    /**
     * Purpose:    Returns the current simulated left/right prismatic finger positions in m.
     * Input:      None.
     * Output:     const FingerPair&.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] const FingerPair& fingers_m() const noexcept { return fingers_m_; }

    /**
     * Purpose:    Returns the bin where the mystery block landed after release.
     * Input:      None.
     * Output:     BinId (kUnknown until dropped inside a bin).
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    [[nodiscard]] BinId landed_bin() const noexcept { return landed_bin_; }

  private:
    /**
     * Purpose:    Moves the joints toward the trajectory with a first-order lag.
     * Input:      dt_s and now_s double s.
     * Output:     None.
     * Complexity: O(log P) time, O(1) memory, P = trajectory points.
     * Hazards:    None.
     */
    void step_arm_servo(double dt_s, double now_s) {
        namespace mp = mock_plant_constants;
        const JointAngles q_ref = sample_trajectory(traj_, now_s - traj_start_s_);
        const double alpha = std::clamp(dt_s / (mp::kServoLagS + dt_s), 0.0, 1.0);
        for (std::size_t j = 0; j < kArmDof; ++j) {
            q_meas_[j] += alpha * (q_ref[j] - q_meas_[j]);
        }
    }

    /**
     * Purpose:    Opens the fingers and drops a held block, into a bin when above one.
     * Input:      dt_s double s, pad_pos (3,) double m.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void handle_open_release(double dt_s, const Eigen::Vector3d& pad_pos) {
        namespace mp = mock_plant_constants;
        fingers_m_[0] =
            std::min(cfg_.finger_limits[1], fingers_m_[0] + (mp::kFingerSlewSpeedMps * dt_s));
        fingers_m_[1] =
            std::min(cfg_.finger_limits[1], fingers_m_[1] + (mp::kFingerSlewSpeedMps * dt_s));
        if (!holding_block_) {
            return;
        }
        holding_block_ = false;
        const auto& blue_xy = cfg_.expert.blue_bin_xy;
        const auto& red_xy = cfg_.expert.red_bin_xy;
        if (std::hypot(pad_pos.x() - blue_xy[0], pad_pos.y() - blue_xy[1]) < mp::kBinDropRadiusM) {
            landed_bin_ = BinId::kBlue;
            block_dropped_in_bin_ = true;
        } else if (std::hypot(pad_pos.x() - red_xy[0], pad_pos.y() - red_xy[1]) <
                   mp::kBinDropRadiusM) {
            landed_bin_ = BinId::kRed;
            block_dropped_in_bin_ = true;
        } else {
            slip_offset_m_ = 0.0;
        }
    }

    /**
     * Purpose:    Compresses the held block and lets it slip when its weight beats the friction.
     * Input:      dt_s double s, pad_pos (3,) double m, safe_force_n double N.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void update_held_block_physics(double dt_s, const Eigen::Vector3d& pad_pos,
                                   double safe_force_n) {
        namespace mp = mock_plant_constants;
        const double k_eff =
            block_.is_rigid ? mp::kRigidSurrogateStiffnessNpm : block_.stiffness_k_npm;
        const double comp_m = safe_force_n / k_eff;
        const double target_f = std::max(cfg_.finger_limits[0] + mp::kFingerClosedClearanceM,
                                         mp::kBlockContactFingerPosM - comp_m);
        fingers_m_[0] += mp::kFingerComplianceAlpha * (target_f - fingers_m_[0]);
        fingers_m_[1] += mp::kFingerComplianceAlpha * (target_f - fingers_m_[1]);

        const double grasp_z = cfg_.expert.grasp_z;
        if (pad_pos.z() > (grasp_z + mp::kLiftClearanceAboveGraspM)) {
            const double max_friction_n =
                static_cast<double>(cfg_.contact_faces) * cfg_.friction_mu * safe_force_n;
            const double weight_n = block_.mass_kg * cfg_.gravity;
            if (weight_n > max_friction_n) {
                const double net_acc = (weight_n - max_friction_n) / block_.mass_kg;
                slip_vel_mps_ += net_acc * dt_s;
                const double max_drop = std::max(0.0, pad_pos.z() - grasp_z);
                slip_offset_m_ = std::min(max_drop, slip_offset_m_ + (slip_vel_mps_ * dt_s));
            } else {
                slip_vel_mps_ = 0.0;
            }
        } else {
            slip_vel_mps_ = 0.0;
            slip_offset_m_ = 0.0;
        }
    }

    /**
     * Purpose:    Opens, closes or holds the fingers, depending on force and block distance.
     * Input:      dt_s double s, pad_pos (3,) double m, safe_force_n double N.
     * Output:     None.
     * Complexity: O(1) time, O(1) memory.
     * Hazards:    None.
     */
    void step_gripper_and_slip(double dt_s, const Eigen::Vector3d& pad_pos, double safe_force_n) {
        namespace mp = mock_plant_constants;
        const auto& ped_xy = cfg_.expert.pedestal_xy;
        const double dist_to_pedestal =
            std::hypot(pad_pos.x() - ped_xy[0], pad_pos.y() - ped_xy[1]);
        const bool near_block_on_pedestal = (!block_dropped_in_bin_) &&
                                            (dist_to_pedestal < mp::kPedestalCaptureRadiusM) &&
                                            (pad_pos.z() < mp::kPedestalCaptureMaxZM);

        if (safe_force_n <= 0.0) {
            handle_open_release(dt_s, pad_pos);
            return;
        }
        if (holding_block_ || near_block_on_pedestal) {
            if (!holding_block_) {
                const double max_delta = mp::kFingerContactApproachMps * dt_s;
                fingers_m_[0] +=
                    std::clamp(mp::kBlockContactFingerPosM - fingers_m_[0], -max_delta, max_delta);
                fingers_m_[1] +=
                    std::clamp(mp::kBlockContactFingerPosM - fingers_m_[1], -max_delta, max_delta);
                if (std::abs(fingers_m_[0] - mp::kBlockContactFingerPosM) <
                    mp::kFingerContactSnapTolM) {
                    holding_block_ = true;
                    slip_offset_m_ = 0.0;
                }
            }
            if (holding_block_) {
                update_held_block_physics(dt_s, pad_pos, safe_force_n);
            }
            return;
        }
        fingers_m_[0] =
            std::max(cfg_.finger_limits[0], fingers_m_[0] - (mp::kFingerSlewSpeedMps * dt_s));
        fingers_m_[1] =
            std::max(cfg_.finger_limits[0], fingers_m_[1] - (mp::kFingerSlewSpeedMps * dt_s));
    }

    SystemConfig cfg_;
    const UrdfKinematics* kin_{nullptr};
    MysteryBlockTruth block_{};
    std::mt19937 rng_;

    JointAngles q_meas_{0.0, 0.0, 0.0, 0.0};
    FingerPair fingers_m_{mock_plant_constants::kDefaultInitialFingerM,
                          mock_plant_constants::kDefaultInitialFingerM};
    std::vector<TrajectoryWaypoint> traj_;
    double traj_start_s_{0.0};

    bool holding_block_{false};
    bool block_dropped_in_bin_{false};
    double slip_offset_m_{0.0};
    double slip_vel_mps_{0.0};
    BinId landed_bin_{BinId::kUnknown};
};

}  // namespace vh_control::core
