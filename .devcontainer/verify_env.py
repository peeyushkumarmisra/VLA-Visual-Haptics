#!/usr/bin/env python3
"""
verify_env.py
What:  Checks the container in seconds: Python, ROS 2, Gazebo, CUDA, ONNX and mounted folders.
Core:  none
Shell: check, main
"""

from __future__ import annotations

import sys
from pathlib import Path


def check(condition: bool, label: str, detail: str = "") -> None:
    """
    Purpose:    Prints PASS or FAIL for one check and stops at the first failure.
    Input:      condition bool, must be True.
                label str, what is being checked.
                detail str, optional version or path to print.
    Output:     None.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Ends the program with exit code 1 when condition is False.
    """
    if condition:
        status = "PASS"
    else:
        status = "FAIL"
    if detail:
        suffix = f" ({detail})"
    else:
        suffix = ""
    print(f"[{status}] {label}{suffix}")
    # NEGATIVE SPACE
    if not condition:
        sys.exit(1)


def main() -> None:
    """
    Purpose:    Finds a broken container now instead of several steps later.
    Input:      None.
    Output:     None.
    Complexity: O(1) time, O(1) memory.
    Hazards:    Stops at the first failed check. ImportError when a package is missing.
                NumPy must stay below 2: cv_bridge is built against NumPy 1.x and crashes
                on import otherwise.
    """
    print("Visual-Haptics VLA : Step 0 Container Audit")

    check(sys.version_info >= (3, 11), "Python >= 3.11", sys.version.split()[0])
    import tomllib  # noqa: F401

    check(True, "stdlib tomllib available")

    import numpy

    major = int(numpy.__version__.split(".")[0])
    check(major < 2, "NumPy pinned < 2.0 for ROS 2 ABI safety", f"numpy=={numpy.__version__}")
    import cv2
    import cv_bridge  # noqa: F401

    check(True, "OpenCV + ROS 2 cv_bridge import cleanly", f"opencv=={cv2.__version__}")

    import rclpy  # noqa: F401
    from ament_index_python.packages import get_package_share_directory
    from gz.transport13 import Node as GzNode  # noqa: F401

    om_share = Path(get_package_share_directory("open_manipulator_description"))
    check(om_share.is_dir(), "ROS 2 + gz.transport13 + ROBOTIS underlay present", str(om_share))

    import torch

    check(torch.cuda.is_available(), "PyTorch sees NVIDIA CUDA GPU", f"torch=={torch.__version__}")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    check(vram_gb >= 3.5, "GPU VRAM budget check", f"{gpu_name}, {vram_gb:.2f} GB")

    import onnxruntime as ort

    providers = ort.get_available_providers()
    check("CPUExecutionProvider" in providers, "ONNX Runtime ready", ", ".join(providers))

    check(Path("/workspace/ws/src").is_dir(), "Live bind-mount /workspace/ws/src active")
    check(Path("/workspace/data").is_dir(), "Live bind-mount /workspace/data active")
    print("=== ALL STEP 0 ENVIRONMENT INVARIANTS PASSED ===")


if __name__ == "__main__":
    main()
