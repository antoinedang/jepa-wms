from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from evals.simu_env_planning.envs.robocasa import (
    GRIPPER_MAX_WIDTH,
    GRIPPER_MIN_WIDTH,
    _fix_robotiq_85_linkage,
    width_to_joint,
)
from robosuite.models.grippers.robotiq_85_gripper import Robotiq85Gripper


def test_gripper_command_maps_to_stroke_fraction():
    gripper = Robotiq85Gripper()
    opened = gripper.format_action(np.array([-0.2]))
    closed = gripper.format_action(np.array([0.2]))
    assert np.allclose(opened, [-0.16, -0.16])
    assert np.allclose(closed, [0.16, 0.16])


def test_width_target_uses_fraction_of_max_width():
    current_width = 0.04
    open_width = current_width - (-0.2) * GRIPPER_MAX_WIDTH
    close_width = current_width - (0.2) * GRIPPER_MAX_WIDTH
    assert np.isclose(open_width - current_width, 0.2 * GRIPPER_MAX_WIDTH)
    assert np.isclose(current_width - close_width, 0.2 * GRIPPER_MAX_WIDTH)
    assert width_to_joint(GRIPPER_MAX_WIDTH) == 0.0
    assert width_to_joint(GRIPPER_MIN_WIDTH) == 0.8
    assert np.isclose(width_to_joint(0.06891), 0.20)
    assert np.isclose(width_to_joint(0.04806), 0.40)


def test_fix_robotiq_85_linkage_patches_saved_xml_idempotently():
    xml_path = Path(__file__).resolve().parents[1] / "evals/simu_env_planning/envs/robocasa/PnPCounterTop_model.xml"
    raw = xml_path.read_text()
    patched = _fix_robotiq_85_linkage(raw)
    patched_twice = _fix_robotiq_85_linkage(patched)
    root = ET.fromstring(patched_twice)

    tendons = [el.attrib.get("name", "") for el in root.findall("./tendon/fixed")]
    assert "gripper0_right_finger1_12_cpl" not in tendons
    assert "gripper0_right_finger2_12_cpl" not in tendons

    eq_joints = {
        (el.attrib["joint1"], el.attrib["joint2"], el.attrib["polycoef"])
        for el in root.findall("./equality/joint")
    }
    assert ("gripper0_right_left_inner_knuckle_joint", "gripper0_right_finger_joint", "0 1 0 0 0") in eq_joints
    assert ("gripper0_right_left_inner_finger_joint", "gripper0_right_finger_joint", "0 -1 0 0 0") in eq_joints
    assert ("gripper0_right_right_inner_knuckle_joint", "gripper0_right_right_outer_knuckle_joint", "0 1 0 0 0") in eq_joints
    assert ("gripper0_right_right_inner_finger_joint", "gripper0_right_right_outer_knuckle_joint", "0 -1 0 0 0") in eq_joints
    assert len(root.findall("./equality/joint")) == 4

    excludes = {
        frozenset((el.attrib["body1"], el.attrib["body2"]))
        for el in root.findall("./contact/exclude")
    }
    assert frozenset(("gripper0_right_left_inner_knuckle", "gripper0_right_left_inner_finger")) in excludes
    assert frozenset(("gripper0_right_right_inner_knuckle", "gripper0_right_right_inner_finger")) in excludes
