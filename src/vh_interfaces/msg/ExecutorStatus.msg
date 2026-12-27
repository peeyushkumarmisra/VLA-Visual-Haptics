# ExecutorStatus.msg: 50 Hz state of the arm, the shield and the touch decisions.

# --- Constants: who drives the arm ---
uint8 MODE_EXPERT           = 0
uint8 MODE_POLICY           = 1
uint8 MODE_DAGGER           = 2 # policy drives, expert labels

# --- Constants: episode phase ---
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

# --- Constants: shield rule, same as ShieldRule ---
uint8 RULE_NONE             = 0
uint8 RULE_FORCE_CAP        = 1
uint8 RULE_PRE_LATCH_CAP    = 2
uint8 RULE_STALE_HOLD       = 3
uint8 RULE_SLIP_FLOOR       = 4
uint8 RULE_SOFT_OVERGRIP    = 5

# --- Constants: block class and bin ---
uint8 CLASS_UNKNOWN         = 255
uint8 STIFFNESS_SOFT        = 0
uint8 STIFFNESS_STIFF       = 1
uint8 MASS_LIGHT            = 0
uint8 MASS_HEAVY            = 1
uint8 BIN_BLUE              = 0
uint8 BIN_RED               = 1

# --- Episode ---
std_msgs/Header header
uint32 episode_id
uint8 mode
uint8 prompt_id
uint8 phase
bool shield_enabled
string step_label
string failure_code

# --- Arm ---
float64[4] q_ref_rad # clean expert pose, training labels steer toward it; policy: = q_cmd_rad;
                     # DAgger: closest point on the clean path
float64[4] q_cmd_rad # safe command that is executed, disturbed in varied recordings;
                     # DAgger: commanded pose at this moment, between two policy steps
float64[4] q_measured_rad
float64[4] joint_torque_nm # measured on joints 1 to 4
float64[3] pad_xyz_m # point between the finger pads, from the measured joints
float64[2] finger_pos_m
float64[2] finger_force_n # measured on each finger, left then right, positive squeezes
float64 tip_z_m
float64 pad_z_m
bool floor_clamped
bool joint_limit_clamped
bool[4] windup_clamped
bool grip_lost

# --- Force ---
float64 requested_force_n
float64 safe_force_n # after the shield
uint8 shield_rule

# --- Expert label, only in MODE_DAGGER ---
bool label_valid # false: do not train on this state
uint8 shadow_phase # phase the expert would be in, phase itself stays PHASE_APPROACH
float64[4] q_label_rad # pose the expert wants one policy period ahead
float64 force_label_n # grip force the expert wants

# --- Touch and vision ---
uint8 probe_status # same as ProbeStatus
bool reference_latched
float64 d_px # finger gap
float64 w0_px # finger gap at first contact
float64 eps_vis # squeeze, (w0 - d) / w0
float64 dy_rel_px # block slip against the fingers
bool soft_seen
bool slip_seen
uint8 regrasp_count
uint8 decided_stiffness
uint8 decided_mass
uint8 decided_bin
