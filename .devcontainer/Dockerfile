# Dockerfile: builds this project's Ubuntu 24.04 + ROS 2 Jazzy dev environment.
# Container and image names aren't set here: see devcontainer.json, or compose.yaml for
# projects with several containers.

# --- Baseline ---
# :ST: ROS 2 Jazzy (ros-base) on Ubuntu 24.04 Noble; the tag pins both
FROM ros:jazzy-ros-base-noble

# :ST: apt never stops to ask questions during the build
ARG DEBIAN_FRONTEND=noninteractive

# :ST: Ubuntu 24.04 images ship user "ubuntu" (UID 1000), same as your WSL user
ARG DEV_USER=ubuntu

# :ST: C++ build and lint tools, ROS dev tools, Git LFS, sim health-check tools (glxinfo, file)
RUN apt-get update && apt-get install -y --no-install-recommends \
        sudo git git-lfs curl file less \
        build-essential cmake gdb \
        clang-format clang-tidy \
        python3-pip \
        ros-dev-tools \
        mesa-utils \
    && rm -rf /var/lib/apt/lists/*

# :ST: passwordless sudo, so rosdep and apt work as the normal user
RUN echo "${DEV_USER} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${DEV_USER} \
    && chmod 0440 /etc/sudoers.d/${DEV_USER}

# :ST: pip installs into /opt/pyuser, beside Ubuntu's own Python packages, never over them
ENV PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_USER=1 \
    PYTHONUSERBASE=/opt/pyuser \
    PATH=/opt/pyuser/bin:${PATH}

# :ST: copy only the pin list, so code edits never force a full rebuild
COPY requirements.txt /tmp/requirements.txt

# :SP: install the pinned Python packages; the dev user can add more later. Finished downloads are
# kept for the next build, and the newer pip continues a broken download instead of starting over
RUN --mount=type=cache,target=/root/.cache/pip \
    pip3 install pip==26.3.1 \
    && pip3 install --timeout 60 --resume-retries 50 -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && chown -R ${DEV_USER}:${DEV_USER} /opt/pyuser

# :ST: every new terminal has ROS 2 ready
RUN echo "source /opt/ros/jazzy/setup.bash" >> /home/${DEV_USER}/.bashrc \
    && chown ${DEV_USER}:${DEV_USER} /home/${DEV_USER}/.bashrc

# --- Project additions ---

# :SP: Python prints appear at once, so nothing is lost when a run crashes
ENV PYTHONUNBUFFERED=1

# :SP: Gazebo Harmonic, ros2_control, cameras, the gripper motor driver, RViz and rqt_graph
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ros-gz \
        ros-jazzy-gz-ros2-control \
        ros-jazzy-ros2-controllers \
        ros-jazzy-gripper-controllers \
        ros-jazzy-cv-bridge \
        ros-jazzy-message-filters \
        ros-jazzy-dynamixel-sdk \
        ros-jazzy-rviz2 \
        ros-jazzy-rqt-graph \
    && rm -rf /var/lib/apt/lists/*

# :SP: ROBOTIS packages pinned to exact commits, so the arm model can't change under us
ARG OM_REF=17efe42bd1df178fa44d49c43250fc4304343dbb
ARG DXL_HW_REF=561376033c018b4248917cb65aaacf511193980f
ARG RB_IF_REF=c79afb6aa8d0900401ec38ecdb60b1a104929997
RUN mkdir -p /opt/robotis_ws/src && cd /opt/robotis_ws/src \
    && git clone https://github.com/ROBOTIS-GIT/open_manipulator.git \
    && git -C open_manipulator checkout ${OM_REF} \
    && git clone https://github.com/ROBOTIS-GIT/dynamixel_hardware_interface.git \
    && git -C dynamixel_hardware_interface checkout ${DXL_HW_REF} \
    && git clone https://github.com/ROBOTIS-GIT/robotis_interfaces.git \
    && git -C robotis_interfaces checkout ${RB_IF_REF}

# :SP: build them once into /opt/robotis_ws; rosdep update is retried, GitHub sometimes times out
RUN cd /opt/robotis_ws && . /opt/ros/jazzy/setup.sh && apt-get update \
    && for i in 1 2 3; do rosdep update --rosdistro jazzy && break || sleep 10; done \
    && rosdep install --from-paths src --ignore-src -r -y \
    && colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release \
    && rm -rf /var/lib/apt/lists/*

# :SP: folders for the build volumes, owned by the dev user
RUN mkdir -p /workspace/ws/build /workspace/ws/install /workspace/ws/log /workspace/data \
    && chown -R ${DEV_USER}:${DEV_USER} /workspace

# :SP: every new terminal also has the arm packages and our build ready; "cb" builds everything
RUN printf '%s\n' \
        'source /opt/robotis_ws/install/setup.bash' \
        '[ -f /workspace/ws/install/setup.bash ] && source /workspace/ws/install/setup.bash' \
        "alias cb='cd /workspace/ws && colcon build --symlink-install && source install/setup.bash'" \
        >> /home/${DEV_USER}/.bashrc
