// =================================================================================================
// FILE: ws/src/vh_control/src/core/urdf_kinematics.cpp
// BIG PICTURE:
//   Compiles a real robot URDF (`urdf::parseURDF`) into a flat, cache-friendly SE(3) kinematic tree
//   and implements zero-allocation 4-DOF forward kinematics, general 6xN spatial Jacobians,
//   adaptive Levenberg-Marquardt inverse kinematics, and our 50 Hz Control-Barrier Workspace
//   Shield (`project_arm_command`).
// =================================================================================================

#include "vh_control/core/urdf_kinematics.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

#include <urdf_model/model.h>
#include <urdf_parser/urdf_parser.h>

namespace vh_control::core
{

namespace
{

constexpr double kPi                    = 3.14159265358979323846;
constexpr double kFloorNearTableMarginM = 0.015;

Eigen::Matrix<double, 6, 1> pose_error_world(const Eigen::Isometry3d& target, const Eigen::Isometry3d& current)
{
    // 6D twist residual in root/world frame: [p_des - p_cur; log(R_des * R_cur^T)].
    const Eigen::Vector3d pos_err = target.translation() - current.translation();
    const Eigen::Vector3d rot_err = UrdfKinematics::so3_log(target.linear() * current.linear().transpose());
    Eigen::Matrix<double, 6, 1> err;
    err(0) = pos_err.x();
    err(1) = pos_err.y();
    err(2) = pos_err.z();
    err(3) = rot_err.x();
    err(4) = rot_err.y();
    err(5) = rot_err.z();
    return err;
}

Eigen::Isometry3d urdf_pose_to_isometry(const urdf::Pose& pose)
{
    Eigen::Isometry3d tf    = Eigen::Isometry3d::Identity();
    tf.translation()        = Eigen::Vector3d(
                                require_finite(pose.position.x, "urdf.origin.x"),
                                require_finite(pose.position.y, "urdf.origin.y"),
                                require_finite(pose.position.z, "urdf.origin.z")
                            );
    const Eigen::Quaterniond quat(
        require_finite(pose.rotation.w, "urdf.origin.qw"),
        require_finite(pose.rotation.x, "urdf.origin.qx"),
        require_finite(pose.rotation.y, "urdf.origin.qy"),
        require_finite(pose.rotation.z, "urdf.origin.qz")
    );
    invariant(
        quat.norm() > 1.0e-9, 
        "URDF joint origin quaternion has near-zero norm"
    );
    tf.linear()             = quat.normalized().toRotationMatrix();
    return tf;
}

}  // namespace

std::vector<std::string> UrdfKinematics::default_arm_joints()
{
    return {"joint1", "joint2", "joint3", "joint4"};
}

Eigen::Vector3d UrdfKinematics::so3_log(const Eigen::Matrix3d& rotation)
{
    // atan2-based quaternion logarithm on SO(3): smooth C^inf down to 1e-16 rad and up to pi rad.
    Eigen::Quaterniond q(rotation);
    q.normalize();
    double w                = q.w();
    Eigen::Vector3d v       = q.vec();
    if (w < 0.0) 
    {
        w = -w;
        v = -v;
    }
    const double sin_half   = v.norm();
    if (sin_half < 1.0e-12) 
    {
        return (2.0 / w) * v;
    }
    const double angle      = 2.0 * std::atan2(sin_half, w);
    return (angle / sin_half) * v;
}

UrdfKinematics UrdfKinematics::from_urdf_file(
    const std::filesystem::path& urdf_path,
    const std::vector<std::string>& active_joints,
    std::string_view pad_center_link,
    std::string_view tip_link
)
{
    invariant(
        std::filesystem::exists(urdf_path),
        "URDF file does not exist: " + urdf_path.string()
    );
    std::ifstream in(urdf_path);
    invariant(
        in.good(), 
        "Failed to open URDF file: " + urdf_path.string()
    );
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return from_urdf_xml(buffer.str(), active_joints, pad_center_link, tip_link);
}

UrdfKinematics UrdfKinematics::from_urdf_xml(
  std::string_view urdf_xml,
  const std::vector<std::string>& active_joints,
  std::string_view pad_center_link,
  std::string_view tip_link
)
{
    invariant(
        !urdf_xml.empty(), 
        "URDF XML string must not be empty"
    );
    invariant(
        !active_joints.empty(), 
        "active_joints must contain at least one joint"
    );
    const urdf::ModelInterfaceSharedPtr model   = urdf::parseURDF(std::string(urdf_xml));
    invariant(
        model != nullptr, 
        "urdf::parseURDF rejected malformed URDF XML"
    );
    const urdf::LinkConstSharedPtr root         = model->getRoot();
    invariant(
        root != nullptr, 
        "URDF model has no root link"
    );
    std::unordered_map<std::string, int> joint_to_dof;
    for (std::size_t idx = 0; idx < active_joints.size(); ++idx) 
    {
        const auto [it, inserted] = joint_to_dof.emplace(active_joints[idx], static_cast<int>(idx));
        (void)it;
        invariant(
            inserted, 
            "Duplicate joint name in active_joints: " + active_joints[idx]
        );
    }
    UrdfKinematics kin;
    kin.root_link_name_                     = root->name;
    kin.joint_limits_.assign(active_joints.size(), Interval{0.0, 0.0});
    std::vector<int> dof_to_node(active_joints.size(), -1);
    // BFS from root ensures topological ordering (`parent_index < node_index`).
    std::queue<std::pair<urdf::LinkConstSharedPtr, int>> bfs;
    bfs.push({root, -1});
    while (!bfs.empty()) 
    {
        const auto [link, parent_idx]   = bfs.front();
        bfs.pop();
        const int my_idx                = static_cast<int>(kin.nodes_.size());
        CompiledNode node;
        node.link_name                  = link->name;
        node.parent_index               = parent_idx;
        if (parent_idx >= 0) 
        {
            node.chain_from_root        = kin.nodes_[static_cast<std::size_t>(parent_idx)].chain_from_root;
        }
        node.chain_from_root.push_back(my_idx);
        if (link->parent_joint != nullptr) 
        {
            const urdf::Joint& pj       = *(link->parent_joint);
            node.joint_name             = pj.name;
            node.origin_transform       = urdf_pose_to_isometry(pj.parent_to_joint_origin_transform);
            if (pj.type == urdf::Joint::FIXED) 
            {
                node.kind = JointKind::kFixed;
            } 
            else if (
            pj.type == urdf::Joint::REVOLUTE || 
            pj.type == urdf::Joint::CONTINUOUS ||
            pj.type == urdf::Joint::PRISMATIC
            )
            {
                if (pj.type == urdf::Joint::REVOLUTE) 
                {
                    node.kind           = JointKind::kRevolute;
                } 
                else if (pj.type == urdf::Joint::CONTINUOUS) 
                {
                    node.kind           = JointKind::kContinuous;
                } 
                else 
                {
                node.kind               = JointKind::kPrismatic;
                }
                const Eigen::Vector3d raw_axis(
                    require_finite(pj.axis.x, pj.name + ".axis.x"),
                    require_finite(pj.axis.y, pj.name + ".axis.y"),
                    require_finite(pj.axis.z, pj.name + ".axis.z")
                );
                invariant(
                    raw_axis.norm() > 1.0e-9, 
                    "Zero-length URDF joint axis on " + pj.name
                );
                node.axis_local         = raw_axis.normalized();
            } 
            else 
            {
                invariant(
                    false, 
                    "Unsupported URDF joint type on joint: " + pj.name
                );
            }
            const auto dof_it               = joint_to_dof.find(pj.name);
            if (dof_it != joint_to_dof.end()) 
            {
                invariant(
                    node.kind != JointKind::kFixed,
                    "Active joint cannot be type='fixed' in URDF: " + pj.name
                );
                const int dof_idx           = dof_it->second;
                node.active_dof_index       = dof_idx;
                dof_to_node[static_cast<std::size_t>(dof_idx)] = my_idx;
                if (node.kind == JointKind::kContinuous) 
                {
                    kin.joint_limits_[static_cast<std::size_t>(dof_idx)] = Interval{-kPi, kPi};
                } 
                else 
                {
                    invariant(
                        pj.limits != nullptr, 
                        "Missing URDF <limit> on active joint: " + pj.name
                    );
                    const double low        = require_finite(pj.limits->lower, pj.name + ".lower");
                    const double high       = require_finite(pj.limits->upper, pj.name + ".upper");
                    invariant(
                        low < high, 
                        "URDF joint lower >= upper on active joint: " + pj.name
                    );
                    kin.joint_limits_[static_cast<std::size_t>(dof_idx)] = Interval{low, high};
                }
            }
        }
        kin.link_to_id_[node.link_name]     = my_idx;
        kin.nodes_.push_back(std::move(node));
        for (const auto& child : link->child_links) 
        {
            bfs.push({child, my_idx});
        }
    }
    for (std::size_t idx = 0; idx < active_joints.size(); ++idx) 
    {
        invariant(
            dof_to_node[idx] >= 0,
            "Requested active joint not found in URDF tree: " + active_joints[idx]
        );
    }
    kin.pad_center_frame_id_                = kin.find_frame(pad_center_link);
    kin.tip_frame_id_                       = kin.find_frame(tip_link);
    // Precompute active joint 0's neutral world origin and axis directly from the URDF chain.
    const int j0_node_idx                   = dof_to_node[0];
    Eigen::Isometry3d tf_j0                 = Eigen::Isometry3d::Identity();
    for (int anc_idx : kin.nodes_[static_cast<std::size_t>(j0_node_idx)].chain_from_root) 
    {
        tf_j0 = tf_j0 * kin.nodes_[static_cast<std::size_t>(anc_idx)].origin_transform;
    }
    kin.first_joint_origin_world_           = tf_j0.translation();
    kin.first_joint_axis_world_             =
        tf_j0.linear() * kin.nodes_[static_cast<std::size_t>(j0_node_idx)].axis_local;

    return kin;
}

bool UrdfKinematics::has_frame(std::string_view link_name) const
{
    return link_to_id_.find(std::string(link_name)) != link_to_id_.end();
}

int UrdfKinematics::find_frame(std::string_view link_name) const
{
    const auto it = link_to_id_.find(std::string(link_name));
    invariant(
        it != link_to_id_.end(),
        "Required frame missing from URDF tree: " + std::string(link_name)
    );
    return it->second;
}

const Interval& UrdfKinematics::joint_limit(std::size_t dof_index) const
{
    invariant(
        dof_index < joint_limits_.size(), 
        "DOF index out of bounds in joint_limit()"
    );
    return joint_limits_[dof_index];
}

void UrdfKinematics::check_frame_id(int frame_id) const
{
    invariant(
        frame_id >= 0 && static_cast<std::size_t>(frame_id) < nodes_.size(),
        "Invalid URDF frame_id passed to UrdfKinematics"
    );
}

Eigen::Isometry3d UrdfKinematics::eval_fk_raw(
    const double* q_ptr,
    std::size_t q_len,
    int frame_id
) const
{
    invariant(
        q_len == joint_limits_.size(), 
        "Joint vector dimension mismatch in FK"
    );
    check_frame_id(frame_id);
    for (std::size_t idx = 0; idx < q_len; ++idx) 
    {
        require_finite(q_ptr[idx], "q[" + std::to_string(idx) + "]");
    }
    Eigen::Isometry3d tf_world      = Eigen::Isometry3d::Identity();
    const auto& chain               = nodes_[static_cast<std::size_t>(frame_id)].chain_from_root;
    for (int node_idx : chain) 
    {
        const CompiledNode& node    = nodes_[static_cast<std::size_t>(node_idx)];
        tf_world                    = tf_world * node.origin_transform;
        if (node.active_dof_index >= 0) 
        {
            const double q_val      = q_ptr[static_cast<std::size_t>(node.active_dof_index)];
            if (node.kind == JointKind::kRevolute || node.kind == JointKind::kContinuous) 
            {
                tf_world.linear()  *= Eigen::AngleAxisd(q_val, node.axis_local).toRotationMatrix();
            } 
            else if (node.kind == JointKind::kPrismatic) 
            {
                tf_world.translation() += tf_world.linear() * (node.axis_local * q_val);
            }
        }
    }
    return tf_world;
}

void UrdfKinematics::eval_jacobian_raw(
    const double* q_ptr,
    std::size_t q_len,
    int frame_id,
    double* col_major_6xn
) const
{
    invariant(
        q_len == joint_limits_.size(), 
        "Joint vector dimension mismatch in Jacobian"
    );
    check_frame_id(frame_id);
    for (std::size_t idx = 0; idx < q_len; ++idx) 
    {
        require_finite(q_ptr[idx], "q[" + std::to_string(idx) + "]");
    }
    std::fill(col_major_6xn, col_major_6xn + (6 * q_len), 0.0);
    struct ActiveJointPose
    {
        int dof{-1};
        JointKind kind{JointKind::kFixed};
        Eigen::Vector3d origin_world{0.0, 0.0, 0.0};
        Eigen::Vector3d axis_world{0.0, 0.0, 1.0};
    };
    // Fixed small stack buffer avoids heap allocation on <= 16-DOF serial chains.
    std::array<ActiveJointPose, 16> stack_joints{};
    std::vector<ActiveJointPose> heap_joints{};
    std::size_t active_on_chain         = 0;
    Eigen::Isometry3d tf_world          = Eigen::Isometry3d::Identity();
    const auto& chain                   = nodes_[static_cast<std::size_t>(frame_id)].chain_from_root;
    for (int node_idx : chain) 
    {
        const CompiledNode& node        = nodes_[static_cast<std::size_t>(node_idx)];
        tf_world                        = tf_world * node.origin_transform;
        if (node.active_dof_index >= 0) 
        {
            ActiveJointPose jp;
            jp.dof                      = node.active_dof_index;
            jp.kind                     = node.kind;
            jp.origin_world             = tf_world.translation();
            jp.axis_world               = tf_world.linear() * node.axis_local;

            if (active_on_chain < stack_joints.size()) 
            {
                stack_joints[active_on_chain] = jp;
            } 
            else 
            {
                heap_joints.push_back(jp);
            }
            ++active_on_chain;
            const double q_val          = q_ptr[static_cast<std::size_t>(node.active_dof_index)];
            if (node.kind == JointKind::kRevolute || node.kind == JointKind::kContinuous) 
            {
                tf_world.linear()      *= Eigen::AngleAxisd(q_val, node.axis_local).toRotationMatrix();
            } 
            else if (node.kind == JointKind::kPrismatic) 
            {
                tf_world.translation() += tf_world.linear() * (node.axis_local * q_val);
            }
        }
    }
    const Eigen::Vector3d p_ee          = tf_world.translation();
    for (std::size_t k = 0; k < active_on_chain; ++k) 
    {
        const ActiveJointPose& jp       = (k < stack_joints.size()) ? 
                                            stack_joints[k] : heap_joints[k - stack_joints.size()];
        double* col                     = col_major_6xn + (6 * static_cast<std::size_t>(jp.dof));
        if (jp.kind == JointKind::kRevolute || jp.kind == JointKind::kContinuous) 
        {
            const Eigen::Vector3d j_lin = jp.axis_world.cross(p_ee - jp.origin_world);
            col[0] = j_lin.x();
            col[1] = j_lin.y();
            col[2] = j_lin.z();
            col[3] = jp.axis_world.x();
            col[4] = jp.axis_world.y();
            col[5] = jp.axis_world.z();
        } 
        else if (jp.kind == JointKind::kPrismatic) 
        {
            col[0] = jp.axis_world.x();
            col[1] = jp.axis_world.y();
            col[2] = jp.axis_world.z();
        }
    }
}

Eigen::Isometry3d UrdfKinematics::forward_kinematics_n(const Eigen::VectorXd& q, int frame_id) const
{
    return eval_fk_raw(q.data(), static_cast<std::size_t>(q.size()), frame_id);
}

Eigen::MatrixXd UrdfKinematics::geometric_jacobian_n(const Eigen::VectorXd& q, int frame_id) const
{
    const std::size_t n         = num_dof();
    std::vector<double> col_major(6 * n, 0.0);
    eval_jacobian_raw(
        q.data(), 
        static_cast<std::size_t>(q.size()), 
        frame_id, 
        col_major.data()
    );
    Eigen::MatrixXd jac(6, static_cast<Eigen::Index>(n));
    for (std::size_t c = 0; c < n; ++c) 
    {
        for (std::size_t r = 0; r < 6; ++r) 
        {
            jac(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = col_major[6 * c + r];
        }
    }
    return jac;
}

Eigen::Isometry3d UrdfKinematics::forward_kinematics(const JointAngles& q, int frame_id) const
{
    return eval_fk_raw(q.data(), q.size(), frame_id);
}

Eigen::Isometry3d UrdfKinematics::pad_center_pose(const JointAngles& q) const
{
    return eval_fk_raw(q.data(), q.size(), pad_center_frame_id_);
}

Eigen::Isometry3d UrdfKinematics::tip_pose(const JointAngles& q) const
{
    return eval_fk_raw(q.data(), q.size(), tip_frame_id_);
}

double UrdfKinematics::tip_z(const JointAngles& q) const
{
    return tip_pose(q).translation().z();
}

Eigen::Matrix<double, 6, 4> UrdfKinematics::geometric_jacobian(const JointAngles& q, int frame_id) const
{
    invariant(
        num_dof() == 4, 
        "4-DOF geometric_jacobian() requires a 4-DOF active chain"
    );
    std::array<double, 24> col_major{};
    eval_jacobian_raw(
        q.data(), 
        q.size(), 
        frame_id, 
        col_major.data()
    );
    Eigen::Matrix<double, 6, 4> jac;
    for (int c = 0; c < 4; ++c) 
    {
        for (int r = 0; r < 6; ++r) 
        {
            jac(r, c) = col_major[static_cast<std::size_t>(6 * c + r)];
        }
    }
    return jac;
}

IkResultN UrdfKinematics::solve_pose_ik_n(
    const Eigen::Isometry3d& target_pose,
    int frame_id,
    const Eigen::VectorXd& q_seed,
    const IkOptions& opts
) const
{
    const std::size_t n = num_dof();
    invariant(
        static_cast<std::size_t>(q_seed.size()) == n,
        "q_seed dimension mismatch in solve_pose_ik_n"
    );
    check_frame_id(frame_id);
    require_finite(target_pose.translation().x(), "target_pose.x");
    require_finite(target_pose.translation().y(), "target_pose.y");
    require_finite(target_pose.translation().z(), "target_pose.z");
    invariant(
        opts.damping_lambda > 0.0, 
        "IkOptions.damping_lambda must be > 0"
    );
    invariant(
        opts.max_step_rad > 0.0, 
        "IkOptions.max_step_rad must be > 0"
    );
    invariant(
        opts.pos_tol_m > 0.0 && 
        opts.rot_tol_rad > 0.0, 
        "IK tolerances must be > 0"
    );
    invariant(
        opts.max_iters > 0, 
        "IkOptions.max_iters must be > 0"
    );
    Eigen::VectorXd q_curr(static_cast<Eigen::Index>(n));
    for (std::size_t j = 0; j < n; ++j) 
    {
        const Eigen::Index ij       = static_cast<Eigen::Index>(j);
        const double v              = require_finite(q_seed(ij), "q_seed[" + std::to_string(j) + "]");
        q_curr(ij)                  = std::clamp(v, joint_limits_[j].low, joint_limits_[j].high);
    }
    IkResultN res;
    for (int iter = 0; iter <= opts.max_iters; ++iter) 
    {
        const Eigen::Isometry3d cur_pose = forward_kinematics_n(q_curr, frame_id);
        const Eigen::Matrix<double, 6, 1> err = pose_error_world(target_pose, cur_pose);
        const double pos_err        = Eigen::Vector3d(err(0), err(1), err(2)).norm();
        const double rot_err        = Eigen::Vector3d(err(3), err(4), err(5)).norm();
        res.q                       = q_curr;
        res.iterations              = iter;
        res.pos_error_m             = pos_err;
        res.rot_error_rad           = rot_err;
        if (pos_err <= opts.pos_tol_m && rot_err <= opts.rot_tol_rad) 
        {
            res.converged = true;
            return res;
        }
        if (iter == opts.max_iters) 
        {
            break;
        }
        const Eigen::MatrixXd jac   = geometric_jacobian_n(q_curr, frame_id);
        Eigen::MatrixXd j_w         = jac;
        Eigen::Matrix<double, 6, 1> e_w;
        for (int r = 0; r < 6; ++r) 
        {
            const double w          = require_finite(opts.weights(r), "opts.weights");
            invariant(
                w >= 0.0, 
                "IkOptions.weights must be non-negative"
            );
            e_w(r)                  = w * err(r);
            for (Eigen::Index c = 0; c < j_w.cols(); ++c) 
            {
                j_w(r, c)          *= w;
            }
        }
        // Adaptive Levenberg-Marquardt damping: strong near singularities, quadratic near solution.
        const double cost_curr      = e_w.squaredNorm();
        const double mu             =
            (opts.damping_lambda * opts.damping_lambda) * std::min(1.0, cost_curr) + 1.0e-10;
        Eigen::MatrixXd hess        = j_w.transpose() * j_w;
        for (Eigen::Index d = 0; d < hess.rows(); ++d) 
        {
            hess(d, d)             += mu;
        }
        const Eigen::VectorXd grad  = j_w.transpose() * e_w;
        Eigen::VectorXd dq          = hess.ldlt().solve(grad);
        double max_abs              = 0.0;
        for (Eigen::Index d = 0; d < dq.size(); ++d) 
        {
            max_abs                 = std::max(max_abs, std::abs(dq(d)));
        }
        if (max_abs > opts.max_step_rad) 
        {
            dq                      = dq * (opts.max_step_rad / max_abs);
        }
        bool improved               = false;
        for (double alpha : {1.0, 0.5, 0.25, 0.125}) 
        {
            Eigen::VectorXd q_try(static_cast<Eigen::Index>(n));
            for (std::size_t j = 0; j < n; ++j) 
            {
                const Eigen::Index ij = static_cast<Eigen::Index>(j);
                q_try(ij)           = std::clamp(
                                        q_curr(ij) + alpha * dq(ij), 
                                        joint_limits_[j].low, 
                                        joint_limits_[j].high
                                    );
            }
            const Eigen::Matrix<double, 6, 1> err_try =
                pose_error_world(target_pose, forward_kinematics_n(q_try, frame_id));
            double cost_try         = 0.0;
            for (int r = 0; r < 6; ++r) 
            {
                const double we = opts.weights(r) * err_try(r);
                cost_try += we * we;
            }
            if (cost_try < cost_curr - 1.0e-15) 
            {
                q_curr = q_try;
                improved = true;
                break;
            }
        }
        if (!improved) 
        {
            break;
        }
    }
    return res;
}

IkResult UrdfKinematics::solve_pose_ik(
    const Eigen::Isometry3d& target_pose,
    int frame_id,
    const JointAngles& q_seed,
    const IkOptions& opts
) const
{
    invariant(
        num_dof() == 4, 
        "4-DOF solve_pose_ik() requires a 4-DOF active chain"
    );
    require_joint_angles(q_seed, "q_seed");
    Eigen::VectorXd seed_n(4);
    for (int i = 0; i < 4; ++i) 
    {
        seed_n(i)               = q_seed[static_cast<std::size_t>(i)];
    }
    const IkResultN res_n       = solve_pose_ik_n(target_pose, frame_id, seed_n, opts);
    IkResult res;
    for (int i = 0; i < 4; ++i) 
    {
        res.q[static_cast<std::size_t>(i)] = res_n.q(i);
    }
    res.converged               = res_n.converged;
    res.iterations              = res_n.iterations;
    res.pos_error_m             = res_n.pos_error_m;
    res.rot_error_rad           = res_n.rot_error_rad;
    return res;
}

IkResult UrdfKinematics::solve_task_ik(
    const Eigen::Vector3d& target_pad_pos_m,
    double target_pitch_rad,
    const JointAngles& q_seed,
    const IkOptions& opts
) const
{
    invariant(
        num_dof() == 4, 
        "4-DOF solve_task_ik() requires a 4-DOF active chain"
    );
    require_finite(target_pad_pos_m.x(), "target_pad_pos_m.x");
    require_finite(target_pad_pos_m.y(), "target_pad_pos_m.y");
    require_finite(target_pad_pos_m.z(), "target_pad_pos_m.z");
    require_finite(target_pitch_rad, "target_pitch_rad");
    require_joint_angles(q_seed, "q_seed");
    // Compute true arm-plane yaw directly from URDF base-joint origin (no hardcoded 0.012 offset!).
    const double dx                 = target_pad_pos_m.x() - first_joint_origin_world_.x();
    const double dy                 = target_pad_pos_m.y() - first_joint_origin_world_.y();
    const double radial_m           = std::hypot(dx, dy);
    const double yaw_rad            = (radial_m > 1.0e-9) ? std::atan2(dy, dx) : q_seed[0];

    Eigen::Isometry3d target_pose   = Eigen::Isometry3d::Identity();
    target_pose.translation()       = target_pad_pos_m;
    target_pose.linear()            =
        Eigen::AngleAxisd(yaw_rad, Eigen::Vector3d(0.0, 0.0, 1.0)).toRotationMatrix() *
        Eigen::AngleAxisd(target_pitch_rad, Eigen::Vector3d(0.0, 1.0, 0.0)).toRotationMatrix();

    JointAngles q_init = q_seed;
    if ((first_joint_axis_world_ - Eigen::Vector3d(0.0, 0.0, 1.0)).norm() < 1.0e-6) 
    {
        q_init[0]                   = std::clamp(yaw_rad, joint_limits_[0].low, joint_limits_[0].high);
    }
    return solve_pose_ik(target_pose, pad_center_frame_id_, q_init, opts);
}

bool UrdfKinematics::is_in_carry_zone(
    const JointAngles& q,
    double carry_z_m,
    double carry_yaw_rad
) const
{
    require_joint_angles(q, "q");
    require_finite(carry_z_m, "carry_z_m");
    require_finite(carry_yaw_rad, "carry_yaw_rad");
    return (tip_z(q) > carry_z_m) || (std::abs(q[0]) > carry_yaw_rad);
}

JointAngles UrdfKinematics::clamp_windup_and_limits(
    const JointAngles& q_in,
    const JointAngles& q_measured,
    double windup_guard_rad,
    bool* windup_clamped,
    bool* limit_clamped
) const
{
    JointAngles out{};
    for (std::size_t j = 0; j < 4; ++j) 
    {
        const double w_low          = q_measured[j] - windup_guard_rad;
        const double w_high         = q_measured[j] + windup_guard_rad;
        const double after_windup   = std::clamp(q_in[j], w_low, w_high);
        if (windup_clamped != nullptr && std::abs(after_windup - q_in[j]) > 1.0e-12) 
        {
            *windup_clamped         = true;
        }
        const double after_lim      = std::clamp(
                                        after_windup, joint_limits_[j].low, 
                                        joint_limits_[j].high
                                    );
        if (limit_clamped != nullptr && std::abs(after_lim - after_windup) > 1.0e-12) 
        {
            *limit_clamped = true;
        }
        out[j]                      = after_lim;
    }
    return out;
}

ProjectedArmCommand UrdfKinematics::project_arm_command(
    const JointAngles& q_desired,
    const JointAngles& q_cmd_prev,
    const JointAngles& q_measured,
    double windup_guard_rad,
    double workspace_floor_z_m
) const
{
    invariant(
        num_dof() == 4, 
        "4-DOF project_arm_command() requires a 4-DOF active chain"
    );
    require_joint_angles(q_desired, "q_desired");
    require_joint_angles(q_cmd_prev, "q_cmd_prev");
    require_joint_angles(q_measured, "q_measured");
    require_finite(windup_guard_rad, "windup_guard_rad");
    require_finite(workspace_floor_z_m, "workspace_floor_z_m");
    invariant(
        windup_guard_rad > 0.0, "windup_guard_rad must be > 0"
    );
    ProjectedArmCommand res;
    const JointAngles q_cand        = clamp_windup_and_limits(
                                        q_desired, 
                                        q_measured, 
                                        windup_guard_rad, 
                                        &res.windup_clamped, 
                                        &res.joint_limit_clamped
                                    );
    const double cand_tip_z         = tip_z(q_cand);
    if (cand_tip_z >= workspace_floor_z_m) 
    {
        res.q_safe                  = q_cand;
        res.tip_z_m                 = cand_tip_z;
        return res;
    }
    // Proposed command violates the SE(3) floor barrier (`tip_z < workspace_floor_z_m`).
    const JointAngles q_prev_safe   = clamp_windup_and_limits(
                                        q_cmd_prev, 
                                        q_measured, 
                                        windup_guard_rad, 
                                        nullptr, nullptr
                                    );
    const double prev_tip_z         = tip_z(q_prev_safe);
    // Escape rule: if already below the floor, permit strictly upward lift (`cand_tip_z > prev`).
    if (prev_tip_z < workspace_floor_z_m && cand_tip_z > prev_tip_z) 
    {
        res.q_safe                  = q_cand;
        res.tip_z_m                 = cand_tip_z;
        return res;
    }
    res.floor_clamped               = true;
    const double meas_tip_z         = tip_z(q_measured);
    if (prev_tip_z >= workspace_floor_z_m &&
        meas_tip_z >= workspace_floor_z_m + kFloorNearTableMarginM
    )
    {
        // Safe above the near-table margin: freeze pitch joints q2..q4, allow base yaw q1.
        JointAngles yaw_only        = q_prev_safe;
        yaw_only[0]                 = q_cand[0];
        const double yaw_tip_z      = tip_z(yaw_only);
        if (yaw_tip_z >= workspace_floor_z_m) 
        {
            res.q_safe              = yaw_only;
            res.tip_z_m             = yaw_tip_z;
            return res;
        }
    }
    // Within 15 mm of the table (or non-vertical base axis): freeze all 4 joints cleanly.
    res.q_safe                      = q_prev_safe;
    res.tip_z_m                     = prev_tip_z;
    return res;
}

}  // namespace vh_control::core