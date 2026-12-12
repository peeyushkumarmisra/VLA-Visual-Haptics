# ================================================================================================
# FILE: docker/Dockerfile
# BIG PICTURE:- Builds our self-contained Linux robotics + ML workstation:
#     - Ubuntu 24.04 + ROS 2 Jazzy + Gazebo Harmonic (1 kHz DART physics + OGRE2 cameras)
#     - ROBOTIS OpenManipulator-X 4-DOF arm meshes/kinematics pinned to immutable commits
#     - PyTorch 2.5.1 (CUDA 12.1) + ONNX Runtime GPU sized for a 4 GB NVIDIA GPU
#   Once built, we almost NEVER rebuild this image—your own v2 code lives outside
#   the image on Windows and enters via a live bind-mount.
# ================================================================================================

FROM osrf/ros:jazzy-desktop

# Prevent apt from pausing to ask interactive questions during build
ENV DEBIAN_FRONTEND=noninteractive 
# Flush Python print/log immediately to preserve container logs so they are never lost on a crash
ENV PYTHONUNBUFFRED=1

# 1. ROS 2 JAZZY + GAZEBO HARMONIC + ROS2_CONTROL PACKAGES =======================================
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-ros-gz \
    ros-jazzy-gz-ros2-control \
    ros-jazzy-ros2-controllers \
    ros-jazzy-gripper-controllers \
    ros-jazzy-cv-bridge \
    ros-jazzy-message-filters \
    ros-jazzy-dynamixel-sdk \
    mesa-utils \
    python3-venv \
    python3-colcon-common-extensions \
    python3-pytest \
    git \
    build-essential \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# 2. ISOLATED PYTHON VENV WITH ROS VISIBILITY ======================================================
RUN python3 -m venv --system-site-packages /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# 3. PINNED ML STACK (4 GB GPU + NUMPY ABI NEGATIVE-SPACE GUARD) ===================================
# CRITICAL INVARIANT: "numpy<2" MUST stay pinned! ROS 2 Jazzy's apt `cv_bridge` C++ extension was 
#   compiled against NumPy 1.x headers; NumPy 2.x crashes camera nodes on import.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cu121 && \
    pip install onnx onnxruntime-gpu sentence-transformers "numpy<2"

# 4. PINNED ROBOTIS OPENMANIPULATOR-X UNDERLAY =====================================================
# We pin exact Git commit hashes instead of `main` or `jazzy` branches. Because Negative Space 
#   against upstream drift—if ROBOTIS changes a link length or controller config tomorrow, our 
#   robot's URDF kinematics will NOT silently shift.
ARG OM_REF=17efe42bd1df178fa44d49c43250fc4304343dbb
ARG DXL_HW_REF=561376033c018b4248917cb65aaacf511193980f
ARG RB_IF_REF=c79afb6aa8d0900401ec38ecdb60b1a104929997
WORKDIR /opt/robotis_ws
RUN mkdir -p src && cd src && \
    git clone https://github.com/ROBOTIS-GIT/open_manipulator.git && \
    git -C open_manipulator checkout ${OM_REF} && \
    git clone https://github.com/ROBOTIS-GIT/dynamixel_hardware_interface.git && \
    git -C dynamixel_hardware_interface checkout ${DXL_HW_REF} && \
    git clone https://github.com/ROBOTIS-GIT/robotis_interfaces.git && \
    git -C robotis_interfaces checkout ${RB_IF_REF}
# Retry rosdep update up to 3 times against transient GitHub raw timeouts, then compile in Release mode
RUN . /opt/ros/jazzy/setup.sh && \
    apt-get update && \
    for i in 1 2 3; do rosdep update --rosdistro jazzy && break || sleep 10; done && \
    rosdep install --from-paths src --ignore-src -r -y && \
    colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release && \
    rm -rf /var/lib/apt/lists/*

# 5. NON-ROOT WORKSPACE USER (UID/GID 1000 = WSL2 USER)=============================================
# Running as UID 1000 ensures episodes/logs written inside the container are owned by
# your normal user on disk—never locked as `root` when you inspect them from Windows.
ARG USERNAME=vla
ARG USER_UID=1000
ARG USER_GID=1000
RUN userdel -r ubuntu 2>/dev/null || true && \
    groupadd --gid ${USER_GID} ${USERNAME} && \
    useradd --uid ${USER_UID} --gid ${USER_GID} -m -s /bin/bash ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} && \
    chmod 0440 /etc/sudoers.d/${USERNAME} && \
    mkdir -p /workspace/ws/src /workspace/ws/build \
             /workspace/ws/install /workspace/ws/log /workspace/data && \
    chown -R ${USER_UID}:${USER_GID} /workspace

# 6. CRLF-PROOF ENTRYPOINT & INTERACTIVE SHELL SOURCING ============================================
# Generated inline with `printf` so a Windows host checkout can NEVER inject \r into/entrypoint.sh. 
#   Notice `set +u` around ROS setup scripts: ROS's setup.bash reads unset variables like COLCON_TRACE
#   that would crash strict `set -u` scripts!
RUN printf '%s\n' \
    '#!/bin/bash' \
    'set -e' \
    'set +u' \
    'source /opt/ros/jazzy/setup.bash' \
    'source /opt/robotis_ws/install/setup.bash' \
    '[ -f /workspace/ws/install/setup.bash ] && source /workspace/ws/install/setup.bash' \
    'exec "$@"' > /entrypoint.sh && chmod +x /entrypoint.sh
USER ${USERNAME}
# Make every interactive `docker compose exec sim bash` shell ready immediately, and add `cb` 
#   shortcut to build our v2 workspace cleanly from any folder.
RUN printf '%s\n' \
    'set +u' \
    'source /opt/ros/jazzy/setup.bash' \
    'source /opt/robotis_ws/install/setup.bash' \
    '[ -f /workspace/ws/install/setup.bash ] && source /workspace/ws/install/setup.bash' \
    "alias cb='cd /workspace/ws && colcon build --symlink-install && source install/setup.bash'" \
    >> ~/.bashrc
WORKDIR /workspace/ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
