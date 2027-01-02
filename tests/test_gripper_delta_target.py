from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

from evals.simu_env_planning.envs.robocasa import (
    GRIPPER_MAX_PRELOAD,
    GRIPPER_MAX_WIDTH,
    GRIPPER_MIN_WIDTH,
    GRIPPER_WIDTH_SPAN,
    compute_gripper_target_width,
    fingerpad_min_width,
    width_to_ctrl,
)
from robosuite.models.grippers.robotiq_85_gripper import Robotiq85Gripper
from robosuite.utils.mjcf_utils import xml_path_completion


def test_gripper_command_maps_to_stroke_fraction():
    gripper = Robotiq85Gripper()
    opened = gripper.format_action(np.array([-0.2]))
    closed = gripper.format_action(np.array([0.2]))
    assert np.allclose(opened, [-0.16, -0.16])
    assert np.allclose(closed, [0.16, 0.16])


def test_width_to_ctrl_uses_stock_robotiq_calibration():
    assert width_to_ctrl(GRIPPER_MAX_WIDTH) == 0.0
    assert width_to_ctrl(GRIPPER_MIN_WIDTH) == 0.8
    assert np.isclose(width_to_ctrl(0.08376), 0.20)
    assert np.isclose(width_to_ctrl(0.06665), 0.40)
    assert np.isclose(width_to_ctrl(0.04162), 0.60)


def test_stock_robotiq_xml_keeps_upstream_tendons_without_equality_overrides():
    xml_path = Path(xml_path_completion("grippers/robotiq_gripper_85.xml")).resolve()
    root = ET.fromstring(xml_path.read_text())
    tendons = {el.attrib.get("name", "") for el in root.findall("./tendon/fixed")}
    assert {"finger1_12_cpl", "finger2_12_cpl"}.issubset(tendons)
    assert root.findall("./equality/joint") == []


def test_compute_gripper_target_width_preserves_bounded_error():
    actual = 0.057
    # Holding (0.0) preserves control error (actual - prev_target) up to GRIPPER_MAX_PRELOAD.
    held = compute_gripper_target_width(actual, 0.0, prev_target_width=0.054)
    assert np.isclose(held, 0.054)
    clamped = compute_gripper_target_width(actual, 0.0, prev_target_width=0.010)
    assert np.isclose(clamped, actual - GRIPPER_MAX_PRELOAD)
    # Small negative noise (-0.004) moves smoothly from preserved target without dropping.
    tiny_open = compute_gripper_target_width(actual, -0.004, prev_target_width=0.054)
    assert np.isclose(tiny_open, 0.054 + 0.004 * GRIPPER_WIDTH_SPAN)
    # Larger open (-0.10) overcomes capped preload immediately even after a saturated close.
    opened = compute_gripper_target_width(actual, -0.10, prev_target_width=0.010)
    assert opened > actual
    # In free space (prev_target == actual), preserved error is 0 -> pure relative width delta.
    free_close = compute_gripper_target_width(0.06, 0.2, prev_target_width=0.06)
    assert np.isclose(free_close, 0.06 - 0.2 * GRIPPER_WIDTH_SPAN)


def _box_contact_count(data, box_geom_id):
    return sum(
        1 for ci in range(data.ncon) if data.contact[ci].geom1 == box_geom_id or data.contact[ci].geom2 == box_geom_id
    )


@pytest.mark.parametrize("box_width_m", [0.030, 0.056, 0.076])
def test_stock_robotiq_85_holds_box_on_small_close_and_hold_then_releases_on_open(box_width_m):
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
    half = box_width_m / 2.0
    ET.SubElement(
        box_body,
        "geom",
        {
            "name": "box_geom",
            "type": "box",
            "size": f"{half:.5f} {half:.5f} 0.05075",
            "density": "200",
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
    bgid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "box_geom")

    # Establish initial grasp under gravity.
    model.opt.gravity[:] = [0, 0, 0]
    data.ctrl[:] = 0.8
    for _ in range(300):
        mujoco.mj_step(model, data)
    model.opt.gravity[:] = [0, 0, -9.81]
    for _ in range(150):
        mujoco.mj_step(model, data)
    z_ref = float(data.xpos[bid][2])

    prev_tw = None
    for cmd in (+0.042, +0.040, 0.0, 0.0, -0.004, +0.020, 0.0, 0.0):
        w = fingerpad_min_width(model, data, lp, rp)
        prev_tw = compute_gripper_target_width(w, cmd, prev_target_width=prev_tw)
        data.ctrl[:] = width_to_ctrl(prev_tw)
        for _ in range(125):
            mujoco.mj_step(model, data)
        assert _box_contact_count(data, bgid) > 0, f"Dropped {box_width_m*1000:.0f}mm box during hold at cmd={cmd}"
        assert float(data.xpos[bid][2]) > z_ref - 0.005, f"Box slipped down at cmd={cmd}"

    # An explicit open command (-0.10) should overcome preload and release the box cleanly.
    w = fingerpad_min_width(model, data, lp, rp)
    prev_tw = compute_gripper_target_width(w, -0.10, prev_target_width=prev_tw)
    data.ctrl[:] = width_to_ctrl(prev_tw)
    for _ in range(125):
        mujoco.mj_step(model, data)
    assert _box_contact_count(data, bgid) == 0
    assert float(data.xpos[bid][2]) < z_ref - 0.10
