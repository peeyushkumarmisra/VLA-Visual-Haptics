# DesiredAction.msg: 5 Hz command from the policy. The safety shield checks it before the arm moves.

# --- Header ---
std_msgs/Header header
uint32 episode_id # must match the running episode, old ones are dropped

# --- Command ---
float64[4] delta_q_rad # rad, step added to the last joint command
float64 grip_force_n # N, negative opens, positive squeezes
