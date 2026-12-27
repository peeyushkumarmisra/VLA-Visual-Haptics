/**
 * urdf_kinematics.cpp
 * What:  Compiles the URDF into a flat tree, then runs forward kinematics, the Jacobian, inverse
 *        kinematics and the workspace shield on it.
 * Core:  every function except from_urdf_file
 * Shell: UrdfKinematics::from_urdf_file
 */

#include "vh_control/core/urdf_kinematics.hpp"

#include <urdf_model/model.h>
#include <urdf_parser/urdf_parser.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <queue>
#include <sstream>

namespace vh_control::core {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwo = 2.0;
constexpr double kSmallNormEps = 1.0e-9;
constexpr double kSmallAngleEps = 1.0e-12;
constexpr double kClampDetectEps = 1.0e-12;
constexpr double kAxisAlignTol = 1.0e-6;
constexpr double kDampingRegularizer = 1.0e-10;
constexpr double kLineSearchImproveEps = 1.0e-15;
constexpr std::size_t kStackChainCapacity = 16;
constexpr std::size_t kTwistDimSize = static_cast<std::size_t>(kSpatialTwistDim);
constexpr std::size_t kJacobian4DofElems = kTwistDimSize * kArmDof;
constexpr std::array<double, 4> kLineSearchAlphas = {1.0, 0.5, 0.25, 0.125};

constexpr int kRowLinX = 0;
constexpr int kRowLinY = 1;
constexpr int kRowLinZ = 2;
constexpr int kRowAngX = 3;
constexpr int kRowAngY = 4;
constexpr int kRowAngZ = 5;

/**
 * Purpose:    Joins error text fragments in one allocation so invariant messages stay clean.
 * Input:      parts initializer_list of string_views.
 * Output:     string, concatenated message.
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
 * Purpose:    Measures how far a pose is from its target, the error the solver reduces.
 * Input:      target, current Isometry3d, root frame, m.
 * Output:     (6,) double, position error in m, then rotation error in rad.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    None.
 */
Eigen::Matrix<double, kSpatialTwistDim, 1> pose_error_world(const Eigen::Isometry3d& target,
                                                            const Eigen::Isometry3d& current) {
    const Eigen::Vector3d pos_err = target.translation() - current.translation();
    const Eigen::Vector3d rot_err =
        UrdfKinematics::so3_log(target.linear() * current.linear().transpose());
    Eigen::Matrix<double, kSpatialTwistDim, 1> err;
    err(kRowLinX) = pos_err.x();
    err(kRowLinY) = pos_err.y();
    err(kRowLinZ) = pos_err.z();
    err(kRowAngX) = rot_err.x();
    err(kRowAngY) = rot_err.y();
    err(kRowAngZ) = rot_err.z();
    return err;
}

/**
 * Purpose:    Converts a URDF origin into an Eigen transform.
 * Input:      pose urdf::Pose, m and quaternion.
 * Output:     Isometry3d, m.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on NaN, Inf or a near-zero quaternion.
 */
Eigen::Isometry3d urdf_pose_to_isometry(const urdf::Pose& pose) {
    Eigen::Isometry3d tf = Eigen::Isometry3d::Identity();
    tf.translation() = Eigen::Vector3d(require_finite(pose.position.x, "urdf.origin.x"),
                                       require_finite(pose.position.y, "urdf.origin.y"),
                                       require_finite(pose.position.z, "urdf.origin.z"));
    const Eigen::Quaterniond quat(require_finite(pose.rotation.w, "urdf.origin.qw"),
                                  require_finite(pose.rotation.x, "urdf.origin.qx"),
                                  require_finite(pose.rotation.y, "urdf.origin.qy"),
                                  require_finite(pose.rotation.z, "urdf.origin.qz"));
    // NEGATIVE SPACE
    invariant(quat.norm() > kSmallNormEps, "URDF joint origin quaternion has near-zero norm");
    tf.linear() = quat.normalized().toRotationMatrix();
    return tf;
}

/**
 * Purpose:    Classifies a URDF joint and normalizes its motion axis when non-fixed.
 * Input:      pj urdf::Joint, joint read from urdfdom.
 * Output:     pair of (JointKind, normalized local axis).
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on unsupported joint types or zero-length axes.
 */
std::pair<JointKind, Eigen::Vector3d> parse_joint_kind_and_axis(const urdf::Joint& pj) {
    if (pj.type == urdf::Joint::FIXED) {
        return {JointKind::kFixed, Eigen::Vector3d(1.0, 0.0, 0.0)};
    }
    JointKind kind = JointKind::kFixed;
    if (pj.type == urdf::Joint::REVOLUTE) {
        kind = JointKind::kRevolute;
    } else if (pj.type == urdf::Joint::CONTINUOUS) {
        kind = JointKind::kContinuous;
    } else if (pj.type == urdf::Joint::PRISMATIC) {
        kind = JointKind::kPrismatic;
    } else {
        // NEGATIVE SPACE
        invariant(false, join_msg({"Unsupported URDF joint type on joint: ", pj.name}));
    }
    const Eigen::Vector3d raw_axis(require_finite(pj.axis.x, join_msg({pj.name, ".axis.x"})),
                                   require_finite(pj.axis.y, join_msg({pj.name, ".axis.y"})),
                                   require_finite(pj.axis.z, join_msg({pj.name, ".axis.z"})));
    invariant(raw_axis.norm() > kSmallNormEps,
              join_msg({"Zero-length URDF joint axis on ", pj.name}));
    return {kind, raw_axis.normalized()};
}

/**
 * Purpose:    Extracts and checks the motion range [low, high] of an active URDF joint.
 * Input:      pj urdf::Joint, active joint from urdfdom.
 *             kind JointKind, classified joint kind.
 * Output:     Interval, rad or m.
 * Complexity: O(1) time, O(1) memory.
 * Hazards:    ContractViolationError on fixed active joints, missing <limit> or low >= high.
 */
Interval parse_active_joint_limit(const urdf::Joint& pj, JointKind kind) {
    // CONTRACT
    invariant(kind != JointKind::kFixed,
              join_msg({"Active joint cannot be type='fixed' in URDF: ", pj.name}));
    if (kind == JointKind::kContinuous) {
        return Interval{-kPi, kPi};
    }
    invariant(pj.limits != nullptr, join_msg({"Missing URDF <limit> on active joint: ", pj.name}));
    const double low = require_finite(pj.limits->lower, join_msg({pj.name, ".low"}));
    const double high = require_finite(pj.limits->upper, join_msg({pj.name, ".high"}));
    invariant(low < high, join_msg({"URDF joint lower >= upper on active joint: ", pj.name}));
    return Interval{low, high};
}

/**
 * Purpose:    Computes a damped-least-squares joint increment capped to opts.max_step_rad.
 * Input:      jac (6, n) geometric Jacobian, err (6,) world pose error, opts IkOptions.
 * Output:     pair of (weighted squared error cost, joint delta vector dq).
 * Complexity: O(n^3) time, O(n^2) memory, n = number of joints.
 * Hazards:    ContractViolationError on negative or non-finite weights.
 */
std::pair<double, Eigen::VectorXd> compute_dls_step(
    const Eigen::MatrixXd& jac, const Eigen::Matrix<double, kSpatialTwistDim, 1>& err,
    const IkOptions& opts) {
    Eigen::MatrixXd j_w = jac;
    Eigen::Matrix<double, kSpatialTwistDim, 1> e_w;
    for (int r = 0; r < kSpatialTwistDim; ++r) {
        const double w = require_finite(opts.weights(r), "opts.weights");
        // CONTRACT
        invariant(w >= 0.0, "IkOptions.weights must be non-negative");
        e_w(r) = w * err(r);
        for (Eigen::Index c = 0; c < j_w.cols(); ++c) {
            j_w(r, c) *= w;
        }
    }
    const double cost_curr = e_w.squaredNorm();
    const double mu = (opts.damping_lambda * opts.damping_lambda) * std::min(1.0, cost_curr) +
                      kDampingRegularizer;
    Eigen::MatrixXd hess = j_w.transpose() * j_w;
    for (Eigen::Index d = 0; d < hess.rows(); ++d) {
        hess(d, d) += mu;
    }
    Eigen::VectorXd dq = hess.ldlt().solve(j_w.transpose() * e_w);
    double max_abs = 0.0;
    for (Eigen::Index d = 0; d < dq.size(); ++d) {
        max_abs = std::max(max_abs, std::abs(dq(d)));
    }
    if (max_abs > opts.max_step_rad) {
        dq = dq * (opts.max_step_rad / max_abs);
    }
    return {cost_curr, dq};
}

/**
 * Purpose:    Performs backtracking line search on a DLS step while respecting URDF joint limits.
 * Input:      kin UrdfKinematics, target_pose Isometry3d, frame_id int, q_curr (n,), dq (n,),
 *             cost_curr double, opts IkOptions.
 * Output:     bool, true if q_curr was updated to a strictly lower weighted error cost.
 * Complexity: O(d + n) time, O(n) memory, d = chain depth.
 * Hazards:    None.
 */
bool backtrack_ik_step(const UrdfKinematics& kin, const Eigen::Isometry3d& target_pose,
                       int frame_id, Eigen::VectorXd* q_curr, const Eigen::VectorXd& dq,
                       double cost_curr, const IkOptions& opts) {
    const std::size_t n = kin.num_dof();
    const auto& limits = kin.joint_limits();
    for (const double alpha : kLineSearchAlphas) {
        Eigen::VectorXd q_try(static_cast<Eigen::Index>(n));
        for (std::size_t j = 0; j < n; ++j) {
            const auto ij = static_cast<Eigen::Index>(j);
            q_try(ij) = std::clamp((*q_curr)(ij) + (alpha * dq(ij)), limits[j].low, limits[j].high);
        }
        const Eigen::Matrix<double, kSpatialTwistDim, 1> err_try =
            pose_error_world(target_pose, kin.forward_kinematics_n(q_try, frame_id));
        double cost_try = 0.0;
        for (int r = 0; r < kSpatialTwistDim; ++r) {
            const double we = opts.weights(r) * err_try(r);
            cost_try += we * we;
        }
        if (cost_try < cost_curr - kLineSearchImproveEps) {
            *q_curr = q_try;
            return true;
        }
    }
    return false;
}

}  // namespace

IkOptions IkOptions::from_spec(const IkSpec& spec) {
    // CONTRACT
    const double pos_w = require_finite(spec.pos_weight, "ik.pos_weight");
    const double rot_w = require_finite(spec.rot_weight, "ik.rot_weight");
    invariant(pos_w > 0.0 && rot_w > 0.0, "IkSpec weights must be strictly positive");

    IkOptions opts;
    opts.weights << pos_w, pos_w, pos_w, rot_w, rot_w, rot_w;
    opts.damping_lambda = require_finite(spec.damping_lambda, "ik.damping_lambda");
    opts.max_step_rad = require_finite(spec.max_step, "ik.max_step");
    opts.pos_tol_m = require_finite(spec.pos_tol, "ik.pos_tol");
    opts.rot_tol_rad = require_finite(spec.rot_tol, "ik.rot_tol");
    opts.max_iters = spec.max_iters;
    invariant(opts.damping_lambda > 0.0 && opts.max_step_rad > 0.0 && opts.pos_tol_m > 0.0 &&
                  opts.rot_tol_rad > 0.0 && opts.max_iters > 0,
              "IkSpec parameters must all be strictly positive");
    return opts;
}

std::vector<std::string> UrdfKinematics::default_arm_joints() {
    return {"joint1", "joint2", "joint3", "joint4"};
}

Eigen::Vector3d UrdfKinematics::so3_log(const Eigen::Matrix3d& rotation) {
    Eigen::Quaterniond q(rotation);
    q.normalize();
    double w = q.w();
    Eigen::Vector3d v = q.vec();
    if (w < 0.0) {
        w = -w;
        v = -v;
    }
    const double sin_half = v.norm();
    if (sin_half < kSmallAngleEps) {
        return (kTwo / w) * v;
    }
    const double angle = kTwo * std::atan2(sin_half, w);
    return (angle / sin_half) * v;
}

UrdfKinematics UrdfKinematics::from_urdf_file(const std::filesystem::path& urdf_path,
                                              const std::vector<std::string>& active_joints,
                                              std::string_view pad_center_link,
                                              std::string_view tip_link) {
    // CONTRACT
    invariant(std::filesystem::exists(urdf_path),
              join_msg({"URDF file does not exist: ", urdf_path.string()}));
    std::ifstream in(urdf_path);
    invariant(in.good(), join_msg({"Failed to open URDF file: ", urdf_path.string()}));
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return from_urdf_xml(buffer.str(), active_joints, pad_center_link, tip_link);
}

UrdfKinematics UrdfKinematics::from_urdf_xml(std::string_view urdf_xml,
                                             const std::vector<std::string>& active_joints,
                                             std::string_view pad_center_link,
                                             std::string_view tip_link) {
    // CONTRACT
    invariant(!urdf_xml.empty(), "URDF XML string must not be empty");
    invariant(!active_joints.empty(), "active_joints must contain at least one joint");
    const urdf::ModelInterfaceSharedPtr model = urdf::parseURDF(std::string(urdf_xml));
    invariant(model != nullptr, "urdf::parseURDF rejected malformed URDF XML");
    const urdf::LinkConstSharedPtr root = model->getRoot();
    invariant(root != nullptr, "URDF model has no root link");

    std::unordered_map<std::string, int> joint_to_dof;
    for (std::size_t idx = 0; idx < active_joints.size(); ++idx) {
        const auto [it, inserted] = joint_to_dof.emplace(active_joints[idx], static_cast<int>(idx));
        (void)it;
        invariant(inserted,
                  join_msg({"Duplicate joint name in active_joints: ", active_joints[idx]}));
    }

    UrdfKinematics kin;
    kin.root_link_name_ = root->name;
    kin.joint_limits_.assign(active_joints.size(), Interval{0.0, 0.0});
    std::vector<int> dof_to_node(active_joints.size(), -1);

    std::queue<std::pair<urdf::LinkConstSharedPtr, int>> bfs;
    bfs.emplace(root, -1);
    while (!bfs.empty()) {
        const auto [link, parent_idx] = bfs.front();
        bfs.pop();
        const int my_idx = static_cast<int>(kin.nodes_.size());
        CompiledNode node;
        node.link_name = link->name;
        node.parent_index = parent_idx;
        if (parent_idx >= 0) {
            node.chain_from_root = kin.nodes_[static_cast<std::size_t>(parent_idx)].chain_from_root;
        }
        node.chain_from_root.push_back(my_idx);
        if (link->parent_joint != nullptr) {
            const urdf::Joint& pj = *(link->parent_joint);
            node.joint_name = pj.name;
            node.origin_transform = urdf_pose_to_isometry(pj.parent_to_joint_origin_transform);
            const auto [kind, axis_local] = parse_joint_kind_and_axis(pj);
            node.kind = kind;
            node.axis_local = axis_local;
            const auto dof_it = joint_to_dof.find(pj.name);
            if (dof_it != joint_to_dof.end()) {
                const int dof_idx = dof_it->second;
                node.active_dof_index = dof_idx;
                dof_to_node[static_cast<std::size_t>(dof_idx)] = my_idx;
                kin.joint_limits_[static_cast<std::size_t>(dof_idx)] =
                    parse_active_joint_limit(pj, node.kind);
            }
        }
        kin.link_to_id_[node.link_name] = my_idx;
        kin.nodes_.push_back(std::move(node));
        for (const auto& child : link->child_links) {
            bfs.emplace(child, my_idx);
        }
    }
    for (std::size_t idx = 0; idx < active_joints.size(); ++idx) {
        invariant(
            dof_to_node[idx] >= 0,
            join_msg({"Requested active joint not found in URDF tree: ", active_joints[idx]}));
    }
    kin.pad_center_frame_id_ = kin.find_frame(pad_center_link);
    kin.tip_frame_id_ = kin.find_frame(tip_link);

    const int j0_node_idx = dof_to_node[0];
    Eigen::Isometry3d tf_j0 = Eigen::Isometry3d::Identity();
    for (const int anc_idx : kin.nodes_[static_cast<std::size_t>(j0_node_idx)].chain_from_root) {
        tf_j0 = tf_j0 * kin.nodes_[static_cast<std::size_t>(anc_idx)].origin_transform;
    }
    kin.first_joint_origin_world_ = tf_j0.translation();
    kin.first_joint_axis_world_ =
        tf_j0.linear() * kin.nodes_[static_cast<std::size_t>(j0_node_idx)].axis_local;

    return kin;
}

bool UrdfKinematics::has_frame(std::string_view link_name) const {
    return link_to_id_.find(std::string(link_name)) != link_to_id_.end();
}

int UrdfKinematics::find_frame(std::string_view link_name) const {
    const auto it = link_to_id_.find(std::string(link_name));
    // CONTRACT
    invariant(it != link_to_id_.end(),
              join_msg({"Required frame missing from URDF tree: ", link_name}));
    return it->second;
}

const Interval& UrdfKinematics::joint_limit(std::size_t dof_index) const {
    // CONTRACT
    invariant(dof_index < joint_limits_.size(), "DOF index out of bounds in joint_limit()");
    return joint_limits_[dof_index];
}

void UrdfKinematics::check_frame_id(int frame_id) const {
    // CONTRACT
    invariant(frame_id >= 0 && static_cast<std::size_t>(frame_id) < nodes_.size(),
              "Invalid URDF frame_id passed to UrdfKinematics");
}

Eigen::Isometry3d UrdfKinematics::eval_fk_raw(const double* q_ptr, std::size_t q_len,
                                              int frame_id) const {
    // CONTRACT
    invariant(q_len == joint_limits_.size(), "Joint vector dimension mismatch in FK");
    check_frame_id(frame_id);
    for (std::size_t idx = 0; idx < q_len; ++idx) {
        require_finite(q_ptr[idx], join_msg({"q[", std::to_string(idx), "]"}));
    }
    Eigen::Isometry3d tf_world = Eigen::Isometry3d::Identity();
    const auto& chain = nodes_[static_cast<std::size_t>(frame_id)].chain_from_root;
    for (const int node_idx : chain) {
        const CompiledNode& node = nodes_[static_cast<std::size_t>(node_idx)];
        tf_world = tf_world * node.origin_transform;
        if (node.active_dof_index >= 0) {
            const double q_val = q_ptr[static_cast<std::size_t>(node.active_dof_index)];
            if (node.kind == JointKind::kRevolute || node.kind == JointKind::kContinuous) {
                tf_world.linear() *= Eigen::AngleAxisd(q_val, node.axis_local).toRotationMatrix();
            } else if (node.kind == JointKind::kPrismatic) {
                tf_world.translation() += tf_world.linear() * (node.axis_local * q_val);
            }
        }
    }
    return tf_world;
}

void UrdfKinematics::eval_jacobian_raw(const double* q_ptr, std::size_t q_len, int frame_id,
                                       double* col_major_6xn) const {
    // CONTRACT
    invariant(q_len == joint_limits_.size(), "Joint vector dimension mismatch in Jacobian");
    check_frame_id(frame_id);
    for (std::size_t idx = 0; idx < q_len; ++idx) {
        require_finite(q_ptr[idx], join_msg({"q[", std::to_string(idx), "]"}));
    }
    std::fill(col_major_6xn, col_major_6xn + (kTwistDimSize * q_len), 0.0);

    struct ActiveJointPose {
        int dof{-1};
        JointKind kind{JointKind::kFixed};
        Eigen::Vector3d origin_world{0.0, 0.0, 0.0};
        Eigen::Vector3d axis_world{0.0, 0.0, 1.0};
    };

    std::array<ActiveJointPose, kStackChainCapacity> stack_joints{};
    std::vector<ActiveJointPose> heap_joints;
    std::size_t active_on_chain = 0;
    Eigen::Isometry3d tf_world = Eigen::Isometry3d::Identity();
    const auto& chain = nodes_[static_cast<std::size_t>(frame_id)].chain_from_root;
    for (const int node_idx : chain) {
        const CompiledNode& node = nodes_[static_cast<std::size_t>(node_idx)];
        tf_world = tf_world * node.origin_transform;
        if (node.active_dof_index >= 0) {
            ActiveJointPose jp;
            jp.dof = node.active_dof_index;
            jp.kind = node.kind;
            jp.origin_world = tf_world.translation();
            jp.axis_world = tf_world.linear() * node.axis_local;

            if (active_on_chain < stack_joints.size()) {
                stack_joints[active_on_chain] = jp;
            } else {
                heap_joints.push_back(jp);
            }
            ++active_on_chain;
            const double q_val = q_ptr[static_cast<std::size_t>(node.active_dof_index)];
            if (node.kind == JointKind::kRevolute || node.kind == JointKind::kContinuous) {
                tf_world.linear() *= Eigen::AngleAxisd(q_val, node.axis_local).toRotationMatrix();
            } else if (node.kind == JointKind::kPrismatic) {
                tf_world.translation() += tf_world.linear() * (node.axis_local * q_val);
            }
        }
    }
    const Eigen::Vector3d p_ee = tf_world.translation();
    for (std::size_t k = 0; k < active_on_chain; ++k) {
        const ActiveJointPose& jp =
            (k < stack_joints.size()) ? stack_joints[k] : heap_joints[k - stack_joints.size()];
        double* col = col_major_6xn + (kTwistDimSize * static_cast<std::size_t>(jp.dof));
        if (jp.kind == JointKind::kRevolute || jp.kind == JointKind::kContinuous) {
            const Eigen::Vector3d j_lin = jp.axis_world.cross(p_ee - jp.origin_world);
            col[kRowLinX] = j_lin.x();
            col[kRowLinY] = j_lin.y();
            col[kRowLinZ] = j_lin.z();
            col[kRowAngX] = jp.axis_world.x();
            col[kRowAngY] = jp.axis_world.y();
            col[kRowAngZ] = jp.axis_world.z();
        } else if (jp.kind == JointKind::kPrismatic) {
            col[kRowLinX] = jp.axis_world.x();
            col[kRowLinY] = jp.axis_world.y();
            col[kRowLinZ] = jp.axis_world.z();
        }
    }
}

Eigen::Isometry3d UrdfKinematics::forward_kinematics_n(const Eigen::VectorXd& q,
                                                       int frame_id) const {
    return eval_fk_raw(q.data(), static_cast<std::size_t>(q.size()), frame_id);
}

Eigen::MatrixXd UrdfKinematics::geometric_jacobian_n(const Eigen::VectorXd& q, int frame_id) const {
    const std::size_t n = num_dof();
    std::vector<double> col_major(kTwistDimSize * n, 0.0);
    eval_jacobian_raw(q.data(), static_cast<std::size_t>(q.size()), frame_id, col_major.data());
    Eigen::MatrixXd jac(kSpatialTwistDim, static_cast<Eigen::Index>(n));
    for (std::size_t c = 0; c < n; ++c) {
        for (std::size_t r = 0; r < kTwistDimSize; ++r) {
            jac(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                col_major[(kTwistDimSize * c) + r];
        }
    }
    return jac;
}

Eigen::Isometry3d UrdfKinematics::forward_kinematics(const JointAngles& q, int frame_id) const {
    return eval_fk_raw(q.data(), q.size(), frame_id);
}

Eigen::Isometry3d UrdfKinematics::pad_center_pose(const JointAngles& q) const {
    return eval_fk_raw(q.data(), q.size(), pad_center_frame_id_);
}

Eigen::Isometry3d UrdfKinematics::tip_pose(const JointAngles& q) const {
    return eval_fk_raw(q.data(), q.size(), tip_frame_id_);
}

double UrdfKinematics::tip_z(const JointAngles& q) const { return tip_pose(q).translation().z(); }

Eigen::Matrix<double, kSpatialTwistDim, kArmDofIndex> UrdfKinematics::geometric_jacobian(
    const JointAngles& q, int frame_id) const {
    // CONTRACT
    invariant(num_dof() == kArmDof, "4-DOF geometric_jacobian() requires a 4-DOF active chain");
    std::array<double, kJacobian4DofElems> col_major{};
    eval_jacobian_raw(q.data(), q.size(), frame_id, col_major.data());
    Eigen::Matrix<double, kSpatialTwistDim, kArmDofIndex> jac;
    for (std::size_t c = 0; c < kArmDof; ++c) {
        for (std::size_t r = 0; r < kTwistDimSize; ++r) {
            jac(static_cast<int>(r), static_cast<int>(c)) = col_major[(kTwistDimSize * c) + r];
        }
    }
    return jac;
}

IkResultN UrdfKinematics::solve_pose_ik_n(const Eigen::Isometry3d& target_pose, int frame_id,
                                          const Eigen::VectorXd& q_seed,
                                          const IkOptions& opts) const {
    const std::size_t n = num_dof();
    // CONTRACT
    invariant(static_cast<std::size_t>(q_seed.size()) == n,
              "q_seed dimension mismatch in solve_pose_ik_n");
    check_frame_id(frame_id);
    require_finite(target_pose.translation().x(), "target_pose.x");
    require_finite(target_pose.translation().y(), "target_pose.y");
    require_finite(target_pose.translation().z(), "target_pose.z");
    invariant(opts.damping_lambda > 0.0, "IkOptions.damping_lambda must be > 0");
    invariant(opts.max_step_rad > 0.0, "IkOptions.max_step_rad must be > 0");
    invariant(opts.pos_tol_m > 0.0 && opts.rot_tol_rad > 0.0, "IK tolerances must be > 0");
    invariant(opts.max_iters > 0, "IkOptions.max_iters must be > 0");

    Eigen::VectorXd q_curr(static_cast<Eigen::Index>(n));
    for (std::size_t j = 0; j < n; ++j) {
        const auto ij = static_cast<Eigen::Index>(j);
        const double v = require_finite(q_seed(ij), join_msg({"q_seed[", std::to_string(j), "]"}));
        q_curr(ij) = std::clamp(v, joint_limits_[j].low, joint_limits_[j].high);
    }
    IkResultN res;
    for (int iter = 0; iter <= opts.max_iters; ++iter) {
        const Eigen::Isometry3d cur_pose = forward_kinematics_n(q_curr, frame_id);
        const Eigen::Matrix<double, kSpatialTwistDim, 1> err =
            pose_error_world(target_pose, cur_pose);
        const double pos_err = Eigen::Vector3d(err(kRowLinX), err(kRowLinY), err(kRowLinZ)).norm();
        const double rot_err = Eigen::Vector3d(err(kRowAngX), err(kRowAngY), err(kRowAngZ)).norm();
        res.q = q_curr;
        res.iterations = iter;
        res.pos_error_m = pos_err;
        res.rot_error_rad = rot_err;
        if (pos_err <= opts.pos_tol_m && rot_err <= opts.rot_tol_rad) {
            res.converged = true;
            return res;
        }
        if (iter == opts.max_iters) {
            break;
        }
        const auto [cost_curr, dq] =
            compute_dls_step(geometric_jacobian_n(q_curr, frame_id), err, opts);
        if (!backtrack_ik_step(*this, target_pose, frame_id, &q_curr, dq, cost_curr, opts)) {
            break;
        }
    }
    return res;
}

IkResult UrdfKinematics::solve_pose_ik(const Eigen::Isometry3d& target_pose, int frame_id,
                                       const JointAngles& q_seed, const IkOptions& opts) const {
    // CONTRACT
    invariant(num_dof() == kArmDof, "4-DOF solve_pose_ik() requires a 4-DOF active chain");
    require_joint_angles(q_seed, "q_seed");
    Eigen::VectorXd seed_n(kArmDofIndex);
    for (int idx = 0; idx < kArmDofIndex; ++idx) {
        seed_n(idx) = q_seed[static_cast<std::size_t>(idx)];
    }
    const IkResultN res_n = solve_pose_ik_n(target_pose, frame_id, seed_n, opts);
    IkResult res;
    for (int idx = 0; idx < kArmDofIndex; ++idx) {
        res.q[static_cast<std::size_t>(idx)] = res_n.q(idx);
    }
    res.converged = res_n.converged;
    res.iterations = res_n.iterations;
    res.pos_error_m = res_n.pos_error_m;
    res.rot_error_rad = res_n.rot_error_rad;
    return res;
}

IkResult UrdfKinematics::solve_task_ik(const Eigen::Vector3d& target_pad_pos_m,
                                       double target_pitch_rad, const JointAngles& q_seed,
                                       const IkOptions& opts) const {
    // CONTRACT
    invariant(num_dof() == kArmDof, "4-DOF solve_task_ik() requires a 4-DOF active chain");
    require_finite(target_pad_pos_m.x(), "target_pad_pos_m.x");
    require_finite(target_pad_pos_m.y(), "target_pad_pos_m.y");
    require_finite(target_pad_pos_m.z(), "target_pad_pos_m.z");
    require_finite(target_pitch_rad, "target_pitch_rad");
    require_joint_angles(q_seed, "q_seed");

    const double dx = target_pad_pos_m.x() - first_joint_origin_world_.x();
    const double dy = target_pad_pos_m.y() - first_joint_origin_world_.y();
    const double radial_m = std::hypot(dx, dy);
    const double yaw_rad = (radial_m > kSmallNormEps) ? std::atan2(dy, dx) : q_seed[0];

    Eigen::Isometry3d target_pose = Eigen::Isometry3d::Identity();
    target_pose.translation() = target_pad_pos_m;
    target_pose.linear() =
        Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d(0.0, 0.0, 1.0)).toRotationMatrix() *
        Eigen::AngleAxisd(target_pitch_rad, Eigen::Vector3d(0.0, 1.0, 0.0)).toRotationMatrix();

    JointAngles q_init = q_seed;
    if ((first_joint_axis_world_ - Eigen::Vector3d(0.0, 0.0, 1.0)).norm() < kAxisAlignTol) {
        q_init[0] = std::clamp(yaw_rad, joint_limits_[0].low, joint_limits_[0].high);
    }
    return solve_pose_ik(target_pose, pad_center_frame_id_, q_init, opts);
}

bool UrdfKinematics::is_in_carry_zone(const JointAngles& q, double carry_z_m,
                                      double carry_yaw_rad) const {
    // CONTRACT
    require_joint_angles(q, "q");
    require_finite(carry_z_m, "carry_z_m");
    require_finite(carry_yaw_rad, "carry_yaw_rad");
    return (tip_z(q) > carry_z_m) || (std::abs(q[0]) > carry_yaw_rad);
}

JointAngles UrdfKinematics::clamp_windup_and_limits(const JointAngles& q_in,
                                                    const JointAngles& q_measured,
                                                    double windup_guard_rad,
                                                    double limit_margin_rad, bool* windup_clamped,
                                                    bool* limit_clamped) const {
    JointAngles out{};
    for (std::size_t j = 0; j < kArmDof; ++j) {
        const double w_low = q_measured[j] - windup_guard_rad;
        const double w_high = q_measured[j] + windup_guard_rad;
        const double after_windup = std::clamp(q_in[j], w_low, w_high);
        if (windup_clamped != nullptr && std::abs(after_windup - q_in[j]) > kClampDetectEps) {
            *windup_clamped = true;
        }
        const double after_lim = std::clamp(after_windup, joint_limits_[j].low + limit_margin_rad,
                                            joint_limits_[j].high - limit_margin_rad);
        if (limit_clamped != nullptr && std::abs(after_lim - after_windup) > kClampDetectEps) {
            *limit_clamped = true;
        }
        out[j] = after_lim;
    }
    return out;
}

ProjectedArmCommand UrdfKinematics::project_arm_command(
    const JointAngles& q_desired, const JointAngles& q_cmd_prev, const JointAngles& q_measured,
    double windup_guard_rad, double workspace_floor_z_m, double floor_near_table_margin_m,
    double joint_limit_margin_rad) const {
    // CONTRACT
    invariant(num_dof() == kArmDof, "4-DOF project_arm_command() requires a 4-DOF active chain");
    require_joint_angles(q_desired, "q_desired");
    require_joint_angles(q_cmd_prev, "q_cmd_prev");
    require_joint_angles(q_measured, "q_measured");
    require_finite(windup_guard_rad, "windup_guard_rad");
    require_finite(workspace_floor_z_m, "workspace_floor_z_m");
    require_finite(floor_near_table_margin_m, "floor_near_table_margin_m");
    invariant(windup_guard_rad > 0.0, "windup_guard_rad must be > 0");
    require_finite(joint_limit_margin_rad, "joint_limit_margin_rad");
    invariant(floor_near_table_margin_m > 0.0, "floor_near_table_margin_m must be > 0");
    for (const Interval& lim : joint_limits_) {
        invariant(joint_limit_margin_rad >= 0.0 &&
                      lim.low + joint_limit_margin_rad < lim.high - joint_limit_margin_rad,
                  "joint_limit_margin_rad must be >= 0 and leave a usable joint range");
    }

    ProjectedArmCommand res;
    const JointAngles q_cand =
        clamp_windup_and_limits(q_desired, q_measured, windup_guard_rad, joint_limit_margin_rad,
                                &res.windup_clamped, &res.joint_limit_clamped);
    const double cand_tip_z = tip_z(q_cand);
    if (cand_tip_z >= workspace_floor_z_m) {
        res.q_safe = q_cand;
        res.tip_z_m = cand_tip_z;
        return res;
    }

    const JointAngles q_prev_safe = clamp_windup_and_limits(
        q_cmd_prev, q_measured, windup_guard_rad, joint_limit_margin_rad, nullptr, nullptr);
    const double prev_tip_z = tip_z(q_prev_safe);

    if (prev_tip_z < workspace_floor_z_m && cand_tip_z > prev_tip_z) {
        res.q_safe = q_cand;
        res.tip_z_m = cand_tip_z;
        return res;
    }
    res.floor_clamped = true;
    const double meas_tip_z = tip_z(q_measured);
    if (prev_tip_z >= workspace_floor_z_m &&
        meas_tip_z >= workspace_floor_z_m + floor_near_table_margin_m) {
        JointAngles yaw_only = q_prev_safe;
        yaw_only[0] = q_cand[0];
        const double yaw_tip_z = tip_z(yaw_only);
        if (yaw_tip_z >= workspace_floor_z_m) {
            res.q_safe = yaw_only;
            res.tip_z_m = yaw_tip_z;
            return res;
        }
    }

    res.q_safe = q_prev_safe;
    res.tip_z_m = prev_tip_z;
    return res;
}

}  // namespace vh_control::core
