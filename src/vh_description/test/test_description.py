"""
test_description.py
What:  Expands the real xacro files and checks frames, limits, damping, masses and inertias.
Core:  _req_elem, _req_text, _assert_valid_inertia
Shell: _find_urdf_dir, _run_xacro, TestVhDescription
"""

import shutil
import subprocess
import tomllib
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from ament_index_python.packages import get_package_share_directory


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
    Hazards:    RuntimeError when xacro isn't on PATH. AssertionError when xacro fails or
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
    Purpose:    Rejects inertias no real body can have, which make the physics engine blow up.
    Input:      ixx, iyy, izz float kg*m^2, principal moments.
                label str, used in the error.
    Output:     None.
    Complexity: O(1) time, O(1) memory.
    Hazards:    AssertionError on a moment <= 0 or a broken triangle inequality.
    """
    # CONTRACT
    if not (ixx > 0.0 and iyy > 0.0 and izz > 0.0):
        raise AssertionError(f"{label}: non-positive principal inertia ({ixx}, {iyy}, {izz})")
    eps = 1e-12
    if not (ixx + iyy > izz - eps and ixx + izz > iyy - eps and iyy + izz > ixx - eps):
        raise AssertionError(f"{label}: violates 3D triangle inequality ({ixx}, {iyy}, {izz})")


class TestVhDescription(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        """
        Purpose:    Locates both xacro files once for all tests.
        Input:      None.
        Output:     None, sets urdf_dir, robot_xacro and block_xacro.
        Complexity: O(1) time, O(1) memory.
        Hazards:    PackageNotFoundError when the urdf folder can't be found.
        """
        cls.urdf_dir = _find_urdf_dir()
        cls.robot_xacro = cls.urdf_dir / "open_manipulator_dual_cam.urdf.xacro"
        cls.block_xacro = cls.urdf_dir / "mystery_block.sdf.xacro"

    def test_robot_urdf_expands_and_preserves_kinematic_and_inertial_invariants(self) -> None:
        """
        Purpose:    Proves the robot model is usable: every required frame connects to world, both
                    fingers have equal damping, finger limits match system_spec.toml, and every
                    link with inertia is physically valid.
        Input:      None.
        Output:     None.
        Complexity: O(n * d) time, O(n) memory, n = links, d = depth of the tree.
        Hazards:    The limit check is skipped when system_spec.toml is missing.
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
        self.assertAlmostEqual(d_left, d_right, places=9)

        spec_toml = self.urdf_dir.parents[1] / "vh_vla" / "config" / "system_spec.toml"
        if spec_toml.is_file():
            spec = tomllib.loads(spec_toml.read_text(encoding="utf-8"))
            exp_low, exp_high = spec["control_and_kinematics"]["finger_limits"]
            for f_name in ("gripper_left_joint", "gripper_right_joint"):
                lim = _req_elem(joints[f_name], "limit")
                self.assertAlmostEqual(float(lim.attrib["lower"]), exp_low, places=6)
                self.assertAlmostEqual(float(lim.attrib["upper"]), exp_high, places=6)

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
        self.assertGreaterEqual(inertial_count, 7)

    def test_robot_urdf_injects_gz_ros2_control_when_controllers_yaml_given(self) -> None:
        """
        Purpose:    Proves the Gazebo control plugin is added when controllers_yaml is passed.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = size of the expanded XML.
        Hazards:    The YAML path is only checked as text; the file doesn't have to exist.
        """
        xml_text = _run_xacro(self.robot_xacro, controllers_yaml="/tmp/controllers.yaml")
        self.assertIn("GazeboSimROS2ControlPlugin", xml_text)
        self.assertIn("<parameters>/tmp/controllers.yaml</parameters>", xml_text)

    def test_mystery_block_sdf_expands_for_compliant_and_rigid_regimes(self) -> None:
        """
        Purpose:    Proves both extremes of the block: the lightest soft one (0.06 kg, 300 N/m)
                    gets sliding plates, the heaviest rigid one (0.55 kg) gets welded plates.
        Input:      None.
        Output:     None.
        Complexity: O(n) time, O(n) memory, n = size of the expanded XML.
        Hazards:    Masses and stiffness are copied from system_spec.toml; update both together.
        """
        soft_xml = _run_xacro(
            self.block_xacro, name="block_soft", mass="0.06", k="300.0", c="2.45", rigid="false"
        )
        soft_root = ET.fromstring(soft_xml)
        joints_soft = {j.attrib["name"]: j.attrib["type"] for j in soft_root.findall(".//joint")}
        self.assertEqual(joints_soft["plate_pos_y_joint"], "prismatic")
        self.assertEqual(joints_soft["plate_neg_y_joint"], "prismatic")
        self.assertEqual(len(soft_root.findall(".//plugin")), 3)

        rigid_xml = _run_xacro(self.block_xacro, name="block_rigid", mass="0.55", rigid="true")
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


if __name__ == "__main__":
    unittest.main()
