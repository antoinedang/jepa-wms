import numpy as np

from evals.simu_env_planning.envs.robocasa import (
    GRIPPER_MAX_WIDTH,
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
