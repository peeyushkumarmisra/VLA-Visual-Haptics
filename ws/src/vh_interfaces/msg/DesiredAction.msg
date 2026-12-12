# ==================================================================================================
# FILE: ws/src/vh_interfaces/msg/DesiredAction.msg
# BIG PICTURE:
#   Untrusted 5 Hz policy command sent from the Python ONNX VLA client to the 50 Hz C++17
#   `SimplexExecutorNode` on `/vla/desired_action`.
#
#   Negative-Space & Simplex Design:
#     1. The neural network NEVER talks directly to `/arm_controller` or `/gripper/force_cmd`.
#        Every `DesiredAction` must pass through the C++17 Simplex kinematic floor, wind-up clamp,
#        joint-limit projection and Rule-A haptic force shield.
#     2. `episode_id` prevents cross-episode ghost actions: the C++17 executor silently drops any
#        action packet whose `episode_id` does not match the currently active episode.
# ==================================================================================================
std_msgs/Header header
# Must match the active episode in SimplexExecutorNode (stale packets from prior episodes dropped):
uint32 episode_id
# Incremental 5 Hz joint setpoint step [dq1, dq2, dq3, dq4] in [rad], integrated into q_cmd:
float64[4] delta_q_rad
# Desired squeeze force [N] (< 0 opens fingers against stops; > 0 squeezes the mystery block):
float64 grip_force_n