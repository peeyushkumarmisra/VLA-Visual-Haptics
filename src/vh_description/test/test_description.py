"""
test_description.py
What:  Expands the real xacro files and checks frames, limits, damping, masses and inertias
       against params.yaml.
Core:  _req_elem, _req_text, _assert_valid_inertia
Shell: _find_urdf_dir, _find_params_yaml, _run_xacro, TestVhDescription
"""

import math
import shutil
import subprocess
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from vh_vla.core.contracts import SystemConfig


def _find_urdf_dir() -> Path:
    """
    Purpose:    Finds the urdf folder, from source or from the installed package.
    Input:      None.
    Output:     Path, the urdf/ folder.
    Complexity: O(1) time, O(1) memory.
    Hazards:    PackageNotFoundError when vh_description is neither in source nor installed.
    """
    src_urdf = Path(__file__).resolve().parents[1] / "urdf"
    if src_urdf.is_dir():
        return src_urdf
    return Path(get_package_share_directory("vh_description")) / "urdf"


def _find_params_yaml(urdf_dir: Path) -> Path:
    """
    Purpose:    Locates root params.yaml from the workspace or installed vh_vla share folder.
    Input:      urdf_dir Path, resolved urdf directory of vh_description.
    Output:     Path, existing params.yaml file.
    Complexity: O(d) time, O(1) memory, d = directory depth.
    Hazards:    AssertionError when params.yaml cannot be found in source or install share.
    """
    for parent in urdf_dir.parents:
        candidate = parent / "params.yaml"
        if candidate.is_file():
            return candidate
    installed_params = Path(get_package_share_directory("vh_vla")) / "config" / "params.yaml"
    # CONTRACT
    if not installed_params.is_file():
        raise AssertionError(f"Missing params.yaml above {urdf_dir} and at {installed_params}")
    return installed_params


def _req_elem(parent: ET.Element, path: str) -> ET.Element:
    """
    Purpose:    Fetches a required XML child, so a missing one fails with a clear message.
    Input:      parent Element.
                path str, ElementTree path.
    Output:     Element, the first match.
    Complexity: O(n) time, O(1) memory, n = elements under parent.
    Hazards:    AssertionError when the child is missing.
    """
    child = parent.find(path)
    # CONTRACT
    if child is None:
        raise AssertionError(f"Missing required XML child '{path}' under <{parent.tag}>")
    return child


def _req_text(parent: ET.Element, path: str) -> str:
    """
    Purpose:    Fetches the text of a required XML child.
    Input:      parent Element.
                path str, ElementTree path.
    Output:     str, text as written in the file.
    Complexity: O(n) time, O(1) memory, n = elements under parent.
    Hazards:    AssertionError when the child or its text is missing.
    """
    text = _req_elem(parent, path).text
    # CONTRACT
    if text is None:
        raise AssertionError(f"Empty text inside XML child '{path}'")
    return text


def _run_xacro(xacro_file: Path, **kwargs: str) -> str:
    """
    Purpose:    Expands a xacro file with the real ROS 2 tool, the same way a launch file does.
    Input:      xacro_file Path.
                kwargs str, xacro arguments passed as name:=value.
    Output:     str, the expanded XML.
    Complexity: O(n) time, O(n) memory, n = size of the expanded XML.
    Hazards:    RuntimeError when xacro is not on PATH. AssertionError when xacro fails or
                leaves a macro unexpanded.
    """
    xacro_bin = shutil.which("xacro")
    # CONTRACT
    if xacro_bin is None:
        raise RuntimeError("ROS 2 'xacro' executable not found on PATH — source ROS setup.bash!")
    cmd = [xacro_bin, str(xacro_file)] + [f"{k}:={v}" for k, v in kwargs.items()]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"xacro failed on {xacro_file.name}:\n{proc.stderr}")
    xml_text = proc.stdout
    # NEGATIVE SPACE
    if "${" in xml_text or "$(arg" in xml_text or "xacro:" in xml_text:
        raise AssertionError(f"Unexpanded xacro token remained in {xacro_file.name}")
    return xml_text


def _assert_valid_inertia(ixx: float, iyy: float, izz: float, label: str) -> None:
    """
    Purpose:    Rejects inertias no real 3D body can have, which make the physics engine blow up.
    Input:      ixx, iyy, izz float kg*m^2, principal moments.
                label str, used in the error.
    Output:     None.
    Complexity: O(1) time, O(1) memory.
    Hazards:    AssertionError on a moment <= 0 or a broken 3D triangle inequality.
    """
    # CONTRACT
    if not (ixx > 0.0 and iyy > 0.0 and izz > 0.0):
        raise AssertionError(f"{label}: non-positive principal inertia ({ixx}, {iyy}, {izz})")
    if not (ixx + iyy > izz and ixx + izz > iyy and iyy + izz > ixx):
        raise AssertionError(f"{label}: violates 3D triangle inequality ({ixx}, {iyy}, {izz})")


class TestVhDescription(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        """
        Purpose:    Locates both xacro files and loads typed params.yaml once for all tests.
        Input:      None.
        Output:     None, sets urdf_dir, robot_xacro, block_xacro and cfg.
        Complexity: O(n) time, O(n) memory, n = size of params.yaml.
        Hazards:    PackageNotFoundError or AssertionError when urdf/ or params.yaml is missing.
        """
        cls.urdf_dir = _find_urdf_dir()
        cls.robot_xacro = cls.urdf_dir / "open_manipulator_dual_cam.urdf.xacro"
        cls.block_xacro = cls.urdf_dir / "mystery_block.sdf.xacro"
        cls.cfg = SystemConfig.from_yaml(_find_params_yaml(cls.urdf_dir))

    def test_robot_urdf_expands_and_preserves_kinematic_and_inertial_invariants(self) -> None:
        """
        Purpose:    Proves the robot model is usable: every required frame connects to world, both
                    fingers have equal damping, finger limits match params.yaml, and every link
                    with inertia is physically valid.
        Input:      None.
        Output:     None.
        Complexity: O(n * d) time, O(n) memory, n = links, d = depth of the tree.
        Hazards:    Requires ROS 2 `xacro` and `open_manipulator_description` inside the container.
        """
        xml_text = _run_xacro(self.robot_xacro)
        root = ET.fromstring(xml_text)
        self.assertEqual(root.tag, "robot")
        links = {elem.attrib["name"]: elem for elem in root.findall("link")}
        joints = {elem.attrib["name"]: elem for elem in root.findall("joint")}

        parent_of: dict[str, str] = {}
        for j_elem in joints.values():
            parent_link = _req_elem(j_elem, "parent").attrib["link"]
            child_link = _req_elem(j_elem, "child").attrib["link"]
            parent_of[child_link] = parent_link
        required_frames = (
            "gripper_pad_center_link",
            "gripper_tip_link",
            "cam_side_optical_frame",
            "cam_top_optical_frame",
        )
        for frame in required_frames:
            self.assertIn(frame, links, f"Missing required URDF frame '{frame}'")
            cursor = frame
            visited: set[str] = set()
            while cursor != "world":
                self.assertNotIn(cursor, visited, f"Cycle detected in URDF at {cursor}")
                visited.add(cursor)
                self.assertIn(cursor, parent_of, f"Frame '{frame}' disconnected at '{cursor}'")
                cursor = parent_of[cursor]

        d_left = float(_req_elem(joints["gripper_left_joint"], "dynamics").attrib["damping"])
        d_right = float(_req_elem(joints["gripper_right_joint"], "dynamics").attrib["damping"])
        self.assertLessEqual(abs(d_left - d_right), self.cfg.ik.pos_tol)

        exp_low, exp_high = self.cfg.finger_limits
        for f_name in ("gripper_left_joint", "gripper_right_joint"):
            lim = _req_elem(joints[f_name], "limit")
            self.assertLessEqual(abs(float(lim.attrib["lower"]) - exp_low), self.cfg.ik.pos_tol)
            self.assertLessEqual(abs(float(lim.attrib["upper"]) - exp_high), self.cfg.ik.pos_tol)

        inertial_count = 0
        for name, l_elem in links.items():
            inert = l_elem.find("inertial")
            if inert is None:
                continue
            inertial_count += 1
            mass = float(_req_elem(inert, "mass").attrib["value"])
            self.assertGreater(mass, 0.0, f"Link '{name}' has non-positive mass {mass}")
            imat = _req_elem(inert, "inertia")
            _assert_valid_inertia(
                float(imat.attrib["ixx"]),
                float(imat.attrib["iyy"]),
                float(imat.attrib["izz"]),
                f"URDF.{name}",
            )
        min_inertial_links = self.cfg.arm_dof + self.cfg.finger_dof + self.cfg.contact_faces
        self.assertGreaterEqual(inertial_count, min_inertial_links)

    def test_robot_urdf_injects_gz_ros2_control_when_controllers_yaml_given(self) -> None:
        """
        Purpose:    Proves the Gazebo control plugin is added when controllers_yaml is passed.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = size of the expanded XML.
        Hazards:    The YAML path is only checked as text; the file does not have to exist.
        """
        xml_text = _run_xacro(self.robot_xacro, controllers_yaml="/tmp/controllers.yaml")
        self.assertIn("GazeboSimROS2ControlPlugin", xml_text)
        self.assertIn("<parameters>/tmp/controllers.yaml</parameters>", xml_text)

    def test_mystery_block_sdf_expands_for_compliant_and_rigid_regimes(self) -> None:
        """
        Purpose:    Proves both extremes from params.yaml: the lightest soft block gets sliding
                    plates and springs, while the heaviest rigid block gets fixed plates. Every
                    contact carries contact_slip, or DART can tip a held block mid-swing.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = size of the expanded XML.
        Hazards:    Requires ROS 2 `xacro` on PATH inside the container.
        """
        min_light_mass = self.cfg.train_light_mass[0][0]
        min_soft_k = self.cfg.train_soft[0][0]
        crit_damping = (
            float(self.cfg.contact_faces)
            * self.cfg.supervisor.block_damping_ratio
            * math.sqrt(min_soft_k * self.cfg.plate_mass)
        )
        max_heavy_mass = self.cfg.train_heavy_mass[-1][1]

        soft_xml = _run_xacro(
            self.block_xacro,
            name="block_soft",
            mass=str(min_light_mass),
            k=str(min_soft_k),
            c=str(crit_damping),
            mu=str(self.cfg.friction_mu),
            slip=str(self.cfg.contact_slip),
            plate_mass=str(self.cfg.plate_mass),
            rigid="false",
        )
        soft_root = ET.fromstring(soft_xml)
        joints_soft = {j.attrib["name"]: j.attrib["type"] for j in soft_root.findall(".//joint")}
        self.assertEqual(joints_soft["plate_pos_y_joint"], "prismatic")
        self.assertEqual(joints_soft["plate_neg_y_joint"], "prismatic")
        expected_soft_plugins = 1 + self.cfg.contact_faces
        self.assertEqual(len(soft_root.findall(".//plugin")), expected_soft_plugins)

        rigid_xml = _run_xacro(
            self.block_xacro,
            name="block_rigid",
            mass=str(max_heavy_mass),
            mu=str(self.cfg.friction_mu),
            slip=str(self.cfg.contact_slip),
            plate_mass=str(self.cfg.plate_mass),
            rigid="true",
        )
        rigid_root = ET.fromstring(rigid_xml)
        joints_rigid = {j.attrib["name"]: j.attrib["type"] for j in rigid_root.findall(".//joint")}
        self.assertEqual(joints_rigid["plate_pos_y_joint"], "fixed")
        self.assertEqual(joints_rigid["plate_neg_y_joint"], "fixed")
        self.assertEqual(len(rigid_root.findall(".//plugin")), 1)

        for label, model_root in (("soft", soft_root), ("rigid", rigid_root)):
            for link in model_root.findall(".//link"):
                lname = link.attrib["name"]
                mass = float(_req_text(link, "inertial/mass"))
                self.assertGreater(mass, 0.0, f"{label}.{lname} mass <= 0")
                ixx = float(_req_text(link, "inertial/inertia/ixx"))
                iyy = float(_req_text(link, "inertial/inertia/iyy"))
                izz = float(_req_text(link, "inertial/inertia/izz"))
                _assert_valid_inertia(ixx, iyy, izz, f"SDF.{label}.{lname}")
                for col in link.findall("collision"):
                    for tag in ("slip1", "slip2"):
                        slip = float(_req_text(col, f"surface/friction/ode/{tag}"))
                        self.assertEqual(slip, self.cfg.contact_slip, f"{label}.{lname}.{tag}")


if __name__ == "__main__":
    unittest.main()
