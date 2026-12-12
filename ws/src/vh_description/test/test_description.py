# ==================================================================================================
# FILE: ws/src/vh_description/test/test_description.py
# BIG PICTURE:
#   Automated `colcon test` audit for our mechanical Single Source of Truth (`vh_description`).
#   In real robotics engineering, malformed URDF/SDF files fail silently until Gazebo explodes or a
#   controller divides by zero inertia. This test invokes the real `xacro` binary and proves:
#     1. Zero unexpanded `$` or `xacro:` macros survive into rendered URDF or SDF.
#     2. Full kinematic chain connectivity from `world` to both semantic TCP frames
#        (`gripper_pad_center_link`, `gripper_tip_link`) and both REP-103 camera optical frames.
#     3. Equalized finger damping + finger limits identical to `vh_vla/config/system_spec.toml`.
#     4. Positive mass and 3D rigid-body inertia triangle inequalities (`Ixx + Iyy > Izz`, etc.)
#        on every inertial link of both the robot and the mystery block (compliant & rigid modes).
# ==================================================================================================

import shutil
import tomllib
import unittest
import subprocess
import xml.etree.ElementTree as ET

from pathlib import Path
from ament_index_python.packages import get_package_share_directory


def _find_urdf_dir() -> Path:
    """
    Locate local source urdf/ or installed share urdf/ under `colcon test`.
    Both `vh_description` and `vh_vla` must be installed in the same overlay for this to work.
    """
    src_urdf = Path(__file__).resolve().parents[1] / "urdf"
    if src_urdf.is_dir():
        return src_urdf
    return Path(get_package_share_directory("vh_description")) / "urdf"

def _req_elem(parent: ET.Element, path: str) -> ET.Element:
    """
    Fetch a required XML child element or fail with a clear diagnostic.
    """
    child = parent.find(path)
    if child is None:
        raise AssertionError(f"Missing required XML child '{path}' under <{parent.tag}>")
    return child

def _req_text(parent: ET.Element, path: str) -> str:
    """
    Fetch required text content of an XML child element.
    """
    text = _req_elem(parent, path).text
    if text is None:
        raise AssertionError(f"Empty text inside XML child '{path}'")
    return text

def _run_xacro(xacro_file: Path, **kwargs: str) -> str:
    """
    Expand a `.xacro` file via the real ROS 2 `xacro` CLI and return raw XML.
    Raises AssertionError if the subprocess fails or if unexpanded xacro tokens remain.
    """
    xacro_bin   = shutil.which("xacro")
    if xacro_bin is None:
        raise RuntimeError("ROS 2 'xacro' executable not found on PATH — source ROS setup.bash!")
    cmd         = [xacro_bin, str(xacro_file)] + [f"{k}:={v}" for k, v in kwargs.items()]
    proc        = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise AssertionError(f"xacro failed on {xacro_file.name}:\n{proc.stderr}")
    xml_text    = proc.stdout
    if "${" in xml_text or "$(arg" in xml_text or "xacro:" in xml_text:
        raise AssertionError(f"Unexpanded xacro token remained in {xacro_file.name}")
    return xml_text

def _assert_valid_inertia(ixx: float, iyy: float, izz: float, label: str) -> None:
    """
    Every real 3D rigid body must satisfy positive principal moments & triangle inequalities.
    """
    if not (ixx > 0.0 and iyy > 0.0 and izz > 0.0):
        raise AssertionError(f"{label}: non-positive principal inertia ({ixx}, {iyy}, {izz})")
    eps = 1e-12
    if not (ixx + iyy > izz - eps and ixx + izz > iyy - eps and iyy + izz > ixx - eps):
        raise AssertionError(f"{label}: violates 3D triangle inequality ({ixx}, {iyy}, {izz})")


class TestVhDescription(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.urdf_dir    = _find_urdf_dir()
        cls.robot_xacro = cls.urdf_dir / "open_manipulator_dual_cam.urdf.xacro"
        cls.block_xacro = cls.urdf_dir / "mystery_block.sdf.xacro"

    def test_robot_urdf_expands_and_preserves_kinematic_and_inertial_invariants(self) -> None:
        """
        Expand full dual-camera robot URDF and verify TCPs, damping, limits and inertias.
        """
        xml_text        = _run_xacro(self.robot_xacro)
        root            = ET.fromstring(xml_text)
        self.assertEqual(root.tag, "robot")
        links           = {elem.attrib["name"]: elem for elem in root.findall("link")}
        joints          = {elem.attrib["name"]: elem for elem in root.findall("joint")}
        # 1. Semantic TCP frames & REP-103 camera optical frames must exist and connect to `world`.
        parent_of: dict[str, str] = {}
        for j_elem in joints.values():
            parent_link = _req_elem(j_elem, "parent").attrib["link"]
            child_link  = _req_elem(j_elem, "child").attrib["link"]
            parent_of[child_link] = parent_link
        required_frames = (
            "gripper_pad_center_link",
            "gripper_tip_link",
            "cam_side_optical_frame",
            "cam_top_optical_frame",
        )
        for frame in required_frames:
            self.assertIn(frame, links, f"Missing required URDF frame '{frame}'")
            cursor      = frame
            visited: set[str] = set()
            while cursor != "world":
                self.assertNotIn(cursor, visited, f"Cycle detected in URDF at {cursor}")
                visited.add(cursor)
                self.assertIn(cursor, parent_of, f"Frame '{frame}' disconnected at '{cursor}'")
                cursor  = parent_of[cursor]
        # 2. Equalized finger damping (eliminates G2 asymmetric closing & implicit force bias).
        d_left          = float(_req_elem(joints["gripper_left_joint"], "dynamics").attrib["damping"])
        d_right         = float(_req_elem(joints["gripper_right_joint"], "dynamics").attrib["damping"])
        self.assertAlmostEqual(d_left, d_right, places=9)
        # 3. Cross-check URDF finger limits against `vh_vla/config/system_spec.toml` if present.
        spec_toml       = self.urdf_dir.parents[1] / "vh_vla" / "config" / "system_spec.toml"
        if spec_toml.is_file():
            spec        = tomllib.loads(spec_toml.read_text(encoding="utf-8"))
            exp_low, exp_high = spec["control_and_kinematics"]["finger_limits"]
            for f_name in ("gripper_left_joint", "gripper_right_joint"):
                lim     = _req_elem(joints[f_name], "limit")
                self.assertAlmostEqual(float(lim.attrib["lower"]), exp_low, places=6)
                self.assertAlmostEqual(float(lim.attrib["upper"]), exp_high, places=6)
        # 4. Every link with `<inertial>` must have positive mass & valid 3D inertia tensor.
        inertial_count  = 0
        for name, l_elem in links.items():
            inert       = l_elem.find("inertial")
            if inert is None:
                continue
            inertial_count += 1
            mass        = float(_req_elem(inert, "mass").attrib["value"])
            self.assertGreater(mass, 0.0, f"Link '{name}' has non-positive mass {mass}")
            imat        = _req_elem(inert, "inertia")
            _assert_valid_inertia(
                float(imat.attrib["ixx"]),
                float(imat.attrib["iyy"]),
                float(imat.attrib["izz"]),
                f"URDF.{name}",
            )
        self.assertGreaterEqual(inertial_count, 7)

    def test_robot_urdf_injects_gz_ros2_control_when_controllers_yaml_given(self) -> None:
        """
        Passing controllers_yaml must attach the GazeboSimROS2ControlPlugin cleanly.
        """
        xml_text    = _run_xacro(self.robot_xacro, controllers_yaml="/tmp/controllers.yaml")
        self.assertIn("GazeboSimROS2ControlPlugin", xml_text)
        self.assertIn("<parameters>/tmp/controllers.yaml</parameters>", xml_text)

    def test_mystery_block_sdf_expands_for_compliant_and_rigid_regimes(self) -> None:
        """
        Both lightest-soft and heaviest-rigid mystery blocks must produce valid SDF 1.9.
        """
        # Lightest soft block in system_spec.toml: mass = 0.06 kg, k = 300 N/m.
        soft_xml    = _run_xacro(
            self.block_xacro, 
            name="block_soft", 
            mass="0.06", 
            k="300.0", 
            c="2.45", 
            rigid="false"
        )
        soft_root   = ET.fromstring(soft_xml)
        joints_soft = {j.attrib["name"]: j.attrib["type"] for j in soft_root.findall(".//joint")}
        self.assertEqual(joints_soft["plate_pos_y_joint"], "prismatic")
        self.assertEqual(joints_soft["plate_neg_y_joint"], "prismatic")
        self.assertEqual(len(soft_root.findall(".//plugin")), 3)
        # Heaviest stiff block in system_spec.toml: mass = 0.55 kg, rigid = true.
        rigid_xml   = _run_xacro(
            self.block_xacro, 
            name="block_rigid", 
            mass="0.55", 
            rigid="true"
        )
        rigid_root  = ET.fromstring(rigid_xml)
        joints_rigid = {j.attrib["name"]: j.attrib["type"] for j in rigid_root.findall(".//joint")}
        self.assertEqual(joints_rigid["plate_pos_y_joint"], "fixed")
        self.assertEqual(joints_rigid["plate_neg_y_joint"], "fixed")
        self.assertEqual(len(rigid_root.findall(".//plugin")), 1)

        # Check positive mass & inertia triangle inequality on all 3 block links in both regimes.
        for label, model_root in (("soft", soft_root), ("rigid", rigid_root)):
            for link in model_root.findall(".//link"):
                lname   = link.attrib["name"]
                mass    = float(_req_text(link, "inertial/mass"))
                self.assertGreater(mass, 0.0, f"{label}.{lname} mass <= 0")
                ixx     = float(_req_text(link, "inertial/inertia/ixx"))
                iyy     = float(_req_text(link, "inertial/inertia/iyy"))
                izz     = float(_req_text(link, "inertial/inertia/izz"))
                _assert_valid_inertia(ixx, iyy, izz, f"SDF.{label}.{lname}")

if __name__ == "__main__":
    unittest.main()