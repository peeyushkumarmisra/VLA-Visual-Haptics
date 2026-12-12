# ==================================================================================================
# FILE: ws/src/vh_interfaces/msg/ProbeObservation.msg
# BIG PICTURE:
#   Stateless per-frame optical measurement emitted at 30 Hz by C++17 `vh_perception` from the
#   224x112 `cam_side` tile (image rows grow downward).
#
#   Why stateless?
#     In v1, perception held mutable latch state via an async `/probe/latch_reference` Trigger RPC,
#     causing race conditions where `W0` latched mid-motion. In v2, `vh_perception` is 100%
#     stateless: it reports raw pixel centroids, blob areas and explicit FOV border clipping
#     (`STATUS_FOV_CLIPPED`), and C++17 `HapticTracker` inside `vh_control` latches `W0`
#     deterministically on the exact settled frame timestamp.
# ==================================================================================================
# Mutually exclusive frame measurement status (matches ProbeStatus enum 1-for-1):
uint8 STATUS_VALID      = 0
uint8 STATUS_NOT_FOUND  = 1
uint8 STATUS_OCCLUDED   = 2
uint8 STATUS_FOV_CLIPPED = 3
# Exact camera timestamp of the synchronized dual-camera canvas:
std_msgs/Header header
# Outcome of HSV segmentation and border-margin inspection for this frame:
uint8 status
# Horizontal distance [px] between left and right green fingertip marker centroids:
float64 d_px
# Mean vertical row [px] of the two fingertip marker centroids (rows increase downward):
float64 fingers_cy_px
# Vertical row [px] of the purple mystery-block centroid (rows increase downward):
float64 block_cy_px
# Segmented blob areas [px^2] used by HapticTracker to detect post-latch finger occlusion:
float64 left_marker_area_px
float64 right_marker_area_px
float64 block_area_px