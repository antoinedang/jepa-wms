from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from evals.simu_env_planning.envs.robocasa import (
    GRIPPER_MAX_PRELOAD,
    GRIPPER_MAX_WIDTH,
    GRIPPER_MIN_WIDTH,
    ROBOTIQ_EQ_SOLIMP,
    ROBOTIQ_EQ_SOLREF,
    _fix_robotiq_85_linkage,
    compute_gripper_target_width,
    width_to_joint,
)
from robosuite.models.grippers.robotiq_85_gripper import Robotiq85Gripper
from robosuite.utils.mjcf_utils import xml_path_completion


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
        (el.attrib["joint1"], el.attrib["joint2"], el.attrib["polycoef"], el.attrib.get("solref"), el.attrib.get("solimp"))
        for el in root.findall("./equality/joint")
    }
    assert (
        "gripper0_right_left_inner_knuckle_joint",
        "gripper0_right_finger_joint",
        "0 1 0 0 0",
        ROBOTIQ_EQ_SOLREF,
        ROBOTIQ_EQ_SOLIMP,
    ) in eq_joints
    assert (
        "gripper0_right_left_inner_finger_joint",
        "gripper0_right_finger_joint",
        "0 -1 0 0 0",
        ROBOTIQ_EQ_SOLREF,
        ROBOTIQ_EQ_SOLIMP,
    ) in eq_joints
    assert (
        "gripper0_right_right_inner_knuckle_joint",
        "gripper0_right_right_outer_knuckle_joint",
        "0 1 0 0 0",
        ROBOTIQ_EQ_SOLREF,
        ROBOTIQ_EQ_SOLIMP,
    ) in eq_joints
    assert (
        "gripper0_right_right_inner_finger_joint",
        "gripper0_right_right_outer_knuckle_joint",
        "0 -1 0 0 0",
        ROBOTIQ_EQ_SOLREF,
        ROBOTIQ_EQ_SOLIMP,
    ) in eq_joints
    assert len(root.findall("./equality/joint")) == 4

    excludes = {
        frozenset((el.attrib["body1"], el.attrib["body2"]))
        for el in root.findall("./contact/exclude")
    }
    assert frozenset(("gripper0_right_left_inner_knuckle", "gripper0_right_left_inner_finger")) in excludes
    assert frozenset(("gripper0_right_right_inner_knuckle", "gripper0_right_right_inner_finger")) in excludes


def test_compute_gripper_target_width_preserves_bounded_error():
    actual = 0.057
    # Holding (0.0) preserves control error (actual - prev_target) up to GRIPPER_MAX_PRELOAD.
    held = compute_gripper_target_width(actual, 0.0, prev_target_width=0.054)
    assert np.isclose(held, 0.054)
    clamped = compute_gripper_target_width(actual, 0.0, prev_target_width=0.010)
    assert np.isclose(clamped, actual - GRIPPER_MAX_PRELOAD)
    # Small negative noise (-0.004) moves smoothly from preserved target without dropping.
    tiny_open = compute_gripper_target_width(actual, -0.004, prev_target_width=0.054)
    assert np.isclose(tiny_open, 0.054 + 0.004 * GRIPPER_MAX_WIDTH)
    # Larger open (-0.10) overcomes capped preload immediately even after a saturated close.
    opened = compute_gripper_target_width(actual, -0.10, prev_target_width=0.010)
    assert opened > actual
    # In free space (prev_target == actual), preserved error is 0 -> pure relative width delta.
    free_close = compute_gripper_target_width(0.06, 0.2, prev_target_width=0.06)
    assert np.isclose(free_close, 0.06 - 0.2 * GRIPPER_MAX_WIDTH)


def test_robotiq_85_holds_box_on_small_close_and_hold_then_releases_on_open():
    xml_path = Path(xml_path_completion("grippers/robotiq_gripper_85.xml")).resolve()
    g_dir = xml_path.parent
    root = ET.fromstring(xml_path.read_text())
    ET.SubElement(root, "compiler", {"angle": "radian"})
    asset = root.find("asset")
    for mesh in list(asset.findall("mesh")):
        mesh_path = (g_dir / mesh.attrib["file"]).resolve()
        if not mesh_path.exists():
            asset.remove(mesh)
        else:
            mesh.attrib["file"] = str(mesh_path)
    for body in root.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.attrib.get("group") == "1":
                body.remove(geom)

    adapter = root.find("./worldbody/body")
    adapter.attrib["quat"] = "0 1 0 0"
    adapter.attrib["pos"] = "0 0 0.5"
    wb = root.find("worldbody")
    box_body = ET.SubElement(wb, "body", {"name": "box", "pos": "0 0 0.3697"})
    ET.SubElement(box_body, "freejoint", {"name": "box_joint"})
    ET.SubElement(
        box_body,
        "geom",
        {
            "name": "box_geom",
            "type": "box",
            "size": "0.02805 0.02805 0.05075",
            "density": "100",
            "friction": "0.95 0.3 0.1",
            "solimp": "0.998 0.998 0.001",
            "solref": "0.001 1",
        },
    )

    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    lp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_fingerpad_collision")
    rp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_fingerpad_collision")
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "box")

    # Establish initial grasp under gravity.
    model.opt.gravity[:] = [0, 0, 0]
    data.ctrl[:] = 0.8
    for _ in range(200):
        mujoco.mj_step(model, data)
    model.opt.gravity[:] = [0, 0, -9.81]
    for _ in range(100):
        mujoco.mj_step(model, data)
    z_ref = float(data.xpos[bid][2])

    prev_tw = None
    for cmd in (+0.042, +0.040, 0.0, 0.0, -0.004, +0.020, 0.0, 0.0):
        w = float(np.linalg.norm(data.geom_xpos[lp] - data.geom_xpos[rp]))
        prev_tw = compute_gripper_target_width(w, cmd, prev_target_width=prev_tw)
        data.ctrl[:] = width_to_joint(prev_tw)
        for _ in range(125):
            mujoco.mj_step(model, data)
        assert data.ncon > 0, f"Dropped box during hold sequence at cmd={cmd}"
        assert abs(float(data.xpos[bid][2]) - z_ref) < 0.005, f"Box slipped at cmd={cmd}"

    # An explicit open command (-0.10) should immediately overcome preload and release the box.
    w = float(np.linalg.norm(data.geom_xpos[lp] - data.geom_xpos[rp]))
    prev_tw = compute_gripper_target_width(w, -0.10, prev_target_width=prev_tw)
    data.ctrl[:] = width_to_joint(prev_tw)
    for _ in range(125):
        mujoco.mj_step(model, data)
    assert data.ncon == 0
    assert float(data.xpos[bid][2]) < z_ref - 0.10
