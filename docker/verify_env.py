#!/usr/bin/env python3
# ================================================================================================
# FILE: docker/verify_env.py
# BIG PICTURE:
#   Boot-time Negative-Space Audit for our container workstation.
#   Instead of discovering 6 steps later that `cv_bridge` has a NumPy ABI mismatch, that ROBOTIS 
#   meshes are missing, or that CUDA isn't visible inside Docker, this script tests every cross-layer 
#   contract in 2 seconds and fails loudly if anything is missing.
# ================================================================================================

from __future__ import annotations

import sys
from pathlib import Path

# Print PASS/FAIL for one environment contract and abort immediately on failure. ----------------
def check(condition: bool, label: str, detail: str = "") -> None:
    if condition:
        status = "PASS"
    else:   
        status = "FAIL"
    if detail:
        suffix = f" ({detail})"
    else:
        suffix = ""
    print(f"[{status}] {label}{suffix}")
    if not condition:
        sys.exit(1)

def main() -> None:
    print("Visual-Haptics VLA : Step 0 Container Audit")
    # 1. Python 3.12 + stdlib TOML parser (used by our Single-Source-of-Truth config) ------------
    check(sys.version_info >= (3, 11), "Python >= 3.11", sys.version.split()[0])
    import tomllib  # noqa: F401
    check(True, "stdlib tomllib available")

    # 2. NumPy < 2.0 + ROS 2 C++ cv_bridge ABI compatibility (camera pipeline prerequisite) ------
    import numpy
    major = int(numpy.__version__.split(".")[0])
    check(major < 2, "NumPy pinned < 2.0 for ROS 2 ABI safety", f"numpy=={numpy.__version__}")
    import cv2
    import cv_bridge  # noqa: F401
    check(True, "OpenCV + ROS 2 cv_bridge import cleanly", f"opencv=={cv2.__version__}")

    # 3. ROS 2 Jazzy + Gazebo Harmonic Python transport + ROBOTIS OpenManipulator-X underlay -----
    import rclpy  # noqa: F401
    from gz.transport13 import Node as GzNode  # noqa: F401
    from ament_index_python.packages import get_package_share_directory
    om_share = Path(get_package_share_directory("open_manipulator_description"))
    check(om_share.is_dir(), "ROS 2 + gz.transport13 + ROBOTIS underlay present", str(om_share))

    # 4. PyTorch CUDA + 4 GB VRAM visibility (needed for RT-1 Lite training) ---------------------
    import torch
    check(torch.cuda.is_available(), "PyTorch sees NVIDIA CUDA GPU", f"torch=={torch.__version__}")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    check(vram_gb >= 3.5, "GPU VRAM budget check", f"{gpu_name}, {vram_gb:.2f} GB")

    # 5. ONNX Runtime execution providers (needed for 5 Hz closed-loop policy inference) ---------
    import onnxruntime as ort
    providers = ort.get_available_providers()
    check("CPUExecutionProvider" in providers, "ONNX Runtime ready", ", ".join(providers))

    # 6. Bind-mount check: verify Windows host folders are mounted at /workspace ----------------- 
    check(Path("/workspace/ws/src").is_dir(), "Live bind-mount /workspace/ws/src active")
    check(Path("/workspace/data").is_dir(), "Live bind-mount /workspace/data active")
    print("=== ALL STEP 0 ENVIRONMENT INVARIANTS PASSED ===")

if __name__ == "__main__":
    main()