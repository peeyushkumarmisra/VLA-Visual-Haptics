# ProbeObservation.msg: what one cam_side frame shows. Raw pixels only, no memory between frames.

# --- Constants: status, same as ProbeStatus ---
uint8 STATUS_VALID      = 0
uint8 STATUS_NOT_FOUND  = 1
uint8 STATUS_OCCLUDED   = 2
uint8 STATUS_FOV_CLIPPED = 3

# --- Header ---
std_msgs/Header header # camera time
uint8 status

# --- Positions: px, rows count downward ---
float64 d_px # gap between the two green markers
float64 fingers_cy_px # mean row of both markers
float64 block_cy_px

# --- Areas: px^2, a shrinking marker means it is covered ---
float64 left_marker_area_px
float64 right_marker_area_px
float64 block_area_px
