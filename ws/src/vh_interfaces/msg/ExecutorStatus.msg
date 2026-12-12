# ==================================================================================================
# FILE: ws/src/vh_interfaces/msg/ExecutorStatus.msg
# BIG PICTURE:
#   50 Hz real-time telemetry broadcast by C++17 `SimplexExecutorNode` on `/control/status`.
#
#   What v1 failures does this single message eliminate?
#     1. Train/Eval Action Skew (`F5`, `F6`): publishes BOTH `q_cmd_rad` (the exact integrated and
#        safety-projected arm command) and `q_measured_rad`. Our 5 Hz dataset recorder derives
#        expert labels from `q_cmd_rad(t+1) - q_cmd_rad(t)`, matching policy integration 1-for-1!
#     2. Stringly-Typed Bugs: phases, shield interventions, probe statuses and physical decisions
#        are transmitted as strict `uint8` constants matching C++17 and Python enums 1-for-1.
#     3. Live Watchdog & Auditability: exposes URDF SE(3) `tip_z_m`, clamp flags and shield rules
#        on every tick for `arena_supervisor.py` and closed-loop safety evaluation.
# ==================================================================================================

# Execution source driving the Simplex shield:
uint8 MODE_EXPERT           = 0
uint8 MODE_POLICY           = 1
# Lifecycle / Expert FSM phases:
uint8 PHASE_IDLE            = 0
uint8 PHASE_HOMING          = 1
uint8 PHASE_APPROACH        = 2
uint8 PHASE_PINCH_PROBE     = 3
uint8 PHASE_MICRO_LIFT      = 4
uint8 PHASE_CARRY_TO_BIN    = 5
uint8 PHASE_RELEASE         = 6
uint8 PHASE_RETREAT         = 7
uint8 PHASE_DONE            = 8
uint8 PHASE_FAILED          = 9
# Simplex force-shield rule active on this tick (matches ShieldRule enum 1-for-1):
uint8 RULE_NONE             = 0
uint8 RULE_FORCE_CAP        = 1
uint8 RULE_PRE_LATCH_CAP    = 2
uint8 RULE_STALE_HOLD       = 3
uint8 RULE_SLIP_FLOOR       = 4
uint8 RULE_SOFT_OVERGRIP    = 5
# Inferred physical classes and target bin (matches StiffnessClass, MassClass, BinId 1-for-1):
uint8 CLASS_UNKNOWN         = 255
uint8 STIFFNESS_SOFT        = 0
uint8 STIFFNESS_STIFF       = 1
uint8 MASS_LIGHT            = 0
uint8 MASS_HEAVY            = 1
uint8 BIN_BLUE              = 0
uint8 BIN_RED               = 1
# 1. EPISODE & LIFECYCLE HEADER =================================================================
std_msgs/Header header
uint32 episode_id
uint8 mode
uint8 prompt_id
uint8 phase
bool shield_enabled
string step_label
string failure_code
# 2. COMMANDED VS. MEASURED KINEMATICS & BARRIER FLAGS ==========================================
float64[4] q_cmd_rad
float64[4] q_measured_rad
float64[2] finger_pos_m
float64 tip_z_m
float64 pad_z_m
bool floor_clamped
bool joint_limit_clamped
bool[4] windup_clamped
bool grip_lost
# 3. FORCE COMMAND & SIMPLEX SHIELD TELEMETRY ===================================================
float64 requested_force_n
float64 safe_force_n
uint8 shield_rule
# 4. HAPTIC BELIEF TRACKER & VISUAL PROBE DECISIONS =============================================
uint8 probe_status
bool reference_latched
float64 d_px
float64 w0_px
float64 eps_vis
float64 dy_rel_px
bool soft_seen
bool slip_seen
uint8 regrasp_count
uint8 decided_stiffness
uint8 decided_mass
uint8 decided_bin