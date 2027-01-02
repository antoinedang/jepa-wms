# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
# The below code is inspired from TD-MPC2 https://github.com/nicklashansen/tdmpc2 and https://github.com/ARISE-Initiative/robosuite
# both licensed under the MIT License

import logging
import os
import re
import sys
import time

import gym
import numpy as np
import robosuite
from robocasa.utils.dataset_registry import MULTI_STAGE_TASK_DATASETS, SINGLE_STAGE_TASK_DATASETS
from robocasa.utils.env_utils import create_env
from robocasa.utils.asset_path_utils import (
    normalize_robocasa_asset_path,
    rewrite_mjcf_asset_paths as path_change,
)
from scipy.spatial.transform import Rotation as R

from evals.simu_env_planning.envs.wrappers.time_limit import TimeLimit


os.environ["MUJOCO_GL"] = "egl"
os.environ["PYOPENGL_PLATFORM"] = "egl"

RCASA_CONTROLLER_INPUT_LIMS = np.array([1.0, -1])
RCASA_CONTROLLER_OUTPUT_LIMS = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5, 1.0])
# Minimum inner-face fingerpad gap of the stock Robotiq 2F-85 model across the actuator
# ctrl range [0, 0.8] (calibrated in RoboCasa free space, average of closing/opening sweeps).
GRIPPER_CTRL_SAMPLES = np.array(
    [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
)
GRIPPER_WIDTH_SAMPLES = np.array(
    [
        0.09945,
        0.09641,
        0.09244,
        0.08815,
        0.08376,
        0.07930,
        0.07485,
        0.07076,
        0.06665,
        0.06224,
        0.05611,
        0.04887,
        0.04162,
        0.03436,
        0.02735,
        0.02018,
        0.01338,
    ]
)
GRIPPER_MAX_WIDTH = float(GRIPPER_WIDTH_SAMPLES[0])
GRIPPER_MIN_WIDTH = float(GRIPPER_WIDTH_SAMPLES[-1])
GRIPPER_WIDTH_SPAN = GRIPPER_MAX_WIDTH - GRIPPER_MIN_WIDTH
# Preserve up to 5 mm of closing control error so steady-state holding (command ~ 0)
# does not ratchet an in-contact grasp open across 30-76 mm objects, while still
# releasing cleanly on modest open commands (-0.10).
GRIPPER_MAX_PRELOAD = 0.005


def fingerpad_min_width(model, data, left_geom_id, right_geom_id):
    """Minimum distance between the opposing inner faces of the left and right fingerpads.

    Measuring the closest inner-face gap across the pad length (top, mid, bottom) stays
    locked at the grasped object's width even when the stock tendon-coupled fingers splay
    under closing load (whereas pad-center distance widens as closing force increases).
    """
    l_pos = np.asarray(data.geom_xpos[left_geom_id], dtype=float)
    r_pos = np.asarray(data.geom_xpos[right_geom_id], dtype=float)
    l_rot = np.asarray(data.geom_xmat[left_geom_id], dtype=float).reshape(3, 3)
    r_rot = np.asarray(data.geom_xmat[right_geom_id], dtype=float).reshape(3, 3)
    l_size = np.asarray(model.geom_size[left_geom_id], dtype=float)
    r_size = np.asarray(model.geom_size[right_geom_id], dtype=float)

    mid_vec = r_pos - l_pos
    l_face = 1.0 if float(np.dot(l_rot[:, 1], mid_vec)) > 0.0 else -1.0
    r_face = 1.0 if float(np.dot(r_rot[:, 1], -mid_vec)) > 0.0 else -1.0

    return min(
        float(
            np.linalg.norm(
                (l_pos + l_rot @ np.array([0.0, l_face * l_size[1], z_sign * l_size[2]]))
                - (r_pos + r_rot @ np.array([0.0, r_face * r_size[1], z_sign * r_size[2]]))
            )
        )
        for z_sign in (-1.0, 0.0, 1.0)
    )


def width_to_ctrl(width):
    """Map a target minimum fingerpad width to the stock Robotiq 2F-85 actuator ctrl."""
    width = float(np.clip(width, GRIPPER_MIN_WIDTH, GRIPPER_MAX_WIDTH))
    return float(np.interp(width, GRIPPER_WIDTH_SAMPLES[::-1], GRIPPER_CTRL_SAMPLES[::-1]))


def compute_gripper_target_width(actual_width, command, prev_target_width=None, max_preload=GRIPPER_MAX_PRELOAD):
    """Compute the next fingerpad width target from a closedness delta command.

    Preserves the in-contact closing control error `(actual_width - prev_target_width)`
    up to `max_preload` so steady-state holding (command ~ 0) does not ratchet open,
    while capping windup so an open command still releases promptly.
    """
    command = float(np.clip(command, -1.0, 1.0))
    actual_width = float(actual_width)
    if prev_target_width is None:
        preserved_error = 0.0
    else:
        preserved_error = float(np.clip(actual_width - float(prev_target_width), 0.0, float(max_preload)))
    return float(
        np.clip(
            actual_width - preserved_error - command * GRIPPER_WIDTH_SPAN,
            GRIPPER_MIN_WIDTH,
            GRIPPER_MAX_WIDTH,
        )
    )
# RoboCasa v0.1 demos number all ten kitchen layouts; the fork's LayoutType drops the small ones and renumbers.
V01_LAYOUT_NAMES = [
    "one_wall_small",
    "one_wall_large",
    "L_shaped_small",
    "L_shaped_large",
    "galley",
    "U_shaped_small",
    "U_shaped_large",
    "G_shaped_small",
    "G_shaped_large",
    "wraparound",
]

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger(__name__)


class RoboCasaWrapper(gym.Wrapper):
    """
    Wrapper for RoboCasa environments.
    """

    def __init__(self, env, cfg=None, env_name="PnPCounterToSink", camera_name="robot0_agentview_left"):
        super().__init__(env)
        self.env = env
        self.cfg = cfg
        self.rescale_act_droid_to_rcasa = cfg.task_specification.env.get("rescale_act_droid_to_rcasa", False)
        logger.info(f"RoboCasaWrapper: {self.rescale_act_droid_to_rcasa=}")
        self.custom_task = cfg.task_specification.env.get("custom_task", False)
        self.layout_id_scheme = cfg.task_specification.env.get("layout_id_scheme", None)
        self.subtask = cfg.task_specification.env.get("subtask", None)
        self.goal_obj_pos = None
        self.env_name = env_name
        self.live_view = cfg.task_specification.env.get("render_onscreen", False)
        self._live_view_initialized = False
        self.camera_name = camera_name  # default camera name working with the underlying robosuite env
        self.custom_camera_name = self.camera_name
        self.camera_width = self.env.camera_widths[0]
        self.camera_height = self.env.camera_heights[0]
        self.full_action_dim = self.env.action_dim  # 12: 7 for arm, 5 for base navigation
        self.manip_only = cfg.task_specification.env.get("manip_only", True)
        self.action_dim = 7 if self.manip_only else self.full_action_dim
        self.action_space = gym.spaces.Box(
            low=np.full(self.action_dim, -1.0), high=np.full(self.action_dim, 1.0), dtype=np.float32
        )
        self.reach_threshold = cfg.task_specification.env.get("reach_threshold", 0.2)
        planner = getattr(cfg, "planner", None)
        repeat_actskip = bool(getattr(planner, "repeat_actskip", False))
        frameskip = getattr(cfg, "frameskip", None)
        if not frameskip:
            custom_data = getattr(getattr(getattr(cfg, "model_kwargs", None), "data", None), "custom", None)
            frameskip = getattr(custom_data, "frameskip", 1)
        self._gripper_hold_steps = int(frameskip or 1) if repeat_actskip else 1
        self._gripper_target = None
        self._gripper_target_width = None
        self._gripper_hold_left = 0
        self.place_threshold = cfg.task_specification.env.get("place_threshold", 0.15)
        logger.info(f"Set {self.reach_threshold=} and {self.place_threshold=}")
        if self.custom_task:
            self.custom_camera_name = "robot0_droid_agentview_left"  # "robot0_leftview"
            self.custom_camera_pos = ([0.4, 0.4, 0.6],)
            self.custom_camera_quat = [0.0, -0.0, 0.6, 1.0]
            self.custom_camera_fovy = 85

    @property
    def spec(self):
        """Return None to avoid bug when wrapping in TimeLimit."""
        return None

    def eef_quat_to_xyz(self, eef_quat):
        # shape (4,)
        # If your quaternion is [w, x, y, z], convert to [x, y, z, w] for scipy
        eef_quat_xyzw = np.array([eef_quat[1], eef_quat[2], eef_quat[3], eef_quat[0]])
        # Convert to Euler angles (xyz order, radians)
        eef_euler = R.from_quat(eef_quat_xyzw).as_euler("xyz", degrees=False)
        return eef_euler  # shape (3,)

    def _finger_qpos(self):
        robot = self.env.robots[0]
        indexes = robot._ref_gripper_joint_pos_indexes["right"]
        return np.asarray(self.env.sim.data.qpos[indexes], dtype=float)

    def _fingerpad_width(self):
        model = self.env.sim.model
        names = model.geom_names
        left_id = model.geom_name2id(next(name for name in names if name.endswith("left_fingerpad_collision")))
        right_id = model.geom_name2id(next(name for name in names if name.endswith("right_fingerpad_collision")))
        return fingerpad_min_width(model, self.env.sim.data, left_id, right_id)

    def _track_gripper_target(self, action):
        """Turn a closedness delta into a width target, then hold that target.

        A command of -0.2 opens the gripper by 20% of its usable width span.
        The same planned command is repeated for several controller steps, so
        the target is set once and the later steps only correct the remaining error.
        """
        tracked = np.array(action, dtype=float, copy=True)
        stroke = 0.8
        qpos = self._finger_qpos()
        if self._gripper_target is None or self._gripper_hold_left <= 0:
            target_width = compute_gripper_target_width(
                self._fingerpad_width(),
                tracked[6],
                prev_target_width=self._gripper_target_width,
            )
            self._gripper_target_width = target_width
            target_ctrl = width_to_ctrl(target_width)
            self._gripper_target = np.array([target_ctrl, target_ctrl])
            self._gripper_hold_left = self._gripper_hold_steps
        tracked[6] = float(np.clip(np.mean(self._gripper_target - qpos) / stroke, -1.0, 1.0))
        self._gripper_hold_left -= 1
        return tracked

    def gripper_2d_to_1d(self, gripper_qpos):
        """
        Convert 2D gripper position to 1D representation.

        Args:
            gripper_qpos: Array of shape (2,) for gripper position.

        Returns:
            Array of shape (1,) for gripper state.
        """
        return gripper_qpos[0:1] - gripper_qpos[1:2]

    def get_obs_proprio_succ_from_info(self, info):
        """
        Extract proprioceptive state and success info from environment info dict.

        The observation part is not used here; visual data reaches the PixelWrapper
        via the render() function.

        Args:
            info: Environment info dictionary containing robot state.

        Returns:
            Tuple of (obs, info) where info contains proprio and success keys.
        """
        obs = np.random.randn(1)  # Dummy observation, not used
        eef_angle = self.eef_quat_to_xyz(info["robot0_eef_quat"])
        gripper_closure = self.gripper_2d_to_1d(info["robot0_gripper_qpos"])
        info["proprio"] = np.concatenate(
            [
                info["robot0_eef_pos"],  # Cartesian position (3,)
                eef_angle,  # Euler angles (3,)
                gripper_closure,  # Gripper state (1,)
            ]
        )
        # Need to call _check_success() to define env.obj_up_once
        # and other variables used in subtask_success()
        info["success"] = self.env._check_success()
        if self.subtask is not None:
            info = self.subtask_success(info)
        return obs, info

    def subtask_success(self, info):
        """
        Evaluate success for specific subtasks (reach, pick, place, or combinations).

        Args:
            info: Environment info dictionary.

        Returns:
            Updated info dictionary with success and metric fields.
        """
        obj = self.env.objects["obj"]
        obj_pos = np.array(self.sim.data.body_xpos[self.obj_body_id[obj.name]])
        hand_pos = np.array(
            self.sim.data.body_xpos[self.sim.model.body_name2id(self.robots[0].gripper["right"].root_body)]
        )
        hand_obj_dist = np.linalg.norm(hand_pos - obj_pos)
        reach = hand_obj_dist < self.reach_threshold
        obj_goal_dist = np.linalg.norm(self.goal_obj_pos - obj_pos) if self.goal_obj_pos is not None else -1.0
        place = obj_goal_dist < self.place_threshold

        if self.subtask == "reach-pick-place":
            success = place
        elif self.subtask == "reach-pick":
            success = reach and self.env.obj_up_once
        elif self.subtask == "pick-place":
            success = self.env.obj_up_once and place
        elif self.subtask == "reach":
            success = reach
        elif self.subtask == "pick":
            success = self.env.obj_up_once
        elif self.subtask == "place":
            success = place
        else:
            raise ValueError(f"Unknown subtask: {self.subtask}")

        info["success"] = success
        info["obj_pos"] = obj_pos
        info["hand_pos"] = hand_pos
        info["obj_goal_dist"] = obj_goal_dist
        info["hand_obj_dist"] = hand_obj_dist
        info["obj_initial_height"] = self.env.obj_initial_height if hasattr(self.env, "obj_initial_height") else -1
        info["obj_lift"] = obj_pos[2] - info["obj_initial_height"]
        info["near_object"] = hand_obj_dist
        info["obj_up_once"] = self.env.obj_up_once if hasattr(self.env, "obj_up_once") else -1
        return info

    def reset(self, **kwargs):
        """
        Reset the environment and return the initial observation.
        """
        info = self.env.reset()
        self._gripper_target = None
        self._gripper_target_width = None
        self._gripper_hold_left = 0
        return self.get_obs_proprio_succ_from_info(info)

    def step(self, action):
        """
        Perform a step in the environment.
        action: np array of shape (action_dim,)
        """
        if self.manip_only:
            # If we're only controlling the arm, pad the action with zeros for the base nav
            full_action = np.zeros(self.full_action_dim)
            full_action[:7] = action
        else:
            full_action = action

        scaled_action = full_action.copy()
        if self.rescale_act_droid_to_rcasa:
            scaled_action[:7] = full_action[:7] * RCASA_CONTROLLER_INPUT_LIMS[0] / RCASA_CONTROLLER_OUTPUT_LIMS
        scaled_action = self._track_gripper_target(scaled_action)

        info, reward, done, _ = self.env.step(scaled_action)
        obs, info = self.get_obs_proprio_succ_from_info(info)
        if info["success"]:
            logger.info("RoboCasaWrapper: Task success detected in step()")
        return obs, reward, None, done, info

    def render(self, *args, **kwargs):
        """
        Render the environment using the specified camera.
        Returns: H W 3
        Making a deepcopy is essential to avoid race conditions or corrupted images
        when the underlying simulator updates the visual buffer asynchronously
        """
        result = self.render_camera(self.camera_height, self.camera_width)
        if self.live_view:
            import cv2

            if not self._live_view_initialized:
                logger.info("Displaying first EGL camera frame in OpenCV window")
            cv2.imshow("RoboCasa VJEPA", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)
            if not self._live_view_initialized:
                logger.info("First OpenCV camera frame displayed")
            self._live_view_initialized = True
        return result

    def render_camera(self, height, width):
        """Render the eval camera at an arbitrary resolution (H W 3 uint8)."""
        if self.custom_camera_name in self.env.sim.model._camera_name2id.keys():
            camera_to_use = self.custom_camera_name
        else:
            camera_to_use = self.camera_name
        result = self.env.sim.render(height=int(height), width=int(width), camera_name=camera_to_use).copy()
        if camera_to_use != "robot0_rightview":
            return result[::-1]  # flip vertically
        return result[:, ::-1]  # flip horizontally

    def replay_frames(self, states, height, width, num_frames=None):
        """Render recorded simulator states, then restore the current state.

        Requires the episode scene to be loaded first (see prepare()).
        """
        states = np.asarray(states)
        indexes = np.arange(len(states))
        if num_frames is not None and len(states) > num_frames:
            indexes = np.linspace(0, len(states) - 1, num=int(num_frames)).round().astype(int)
        current = self.env.sim.get_state().flatten()
        frames = []
        for index in indexes:
            self.env.sim.set_state_from_flattened(states[index])
            self.env.sim.forward()
            frames.append(self.render_camera(height, width))
        self.env.sim.set_state_from_flattened(current)
        self.env.sim.forward()
        return frames

    def seed(self, seed=None):
        """Set the random seed for the environment."""
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = seed
        self.np_random = np.random.default_rng(seed)

    def update_env(self, env_info):
        """Update environment configuration (placeholder for interface compatibility)."""
        pass

    def prepare(self, seed, init_state, env_info=None):
        """
        Reset environment with controlled initial state.

        Inspired by robocasa/robocasa/utils/robomimic/robomimic_env_wrapper.py.

        Args:
            seed: Random seed for reproducibility.
            init_state: Initial simulator state.
            env_info: Optional dict containing model_xml and ep_meta.

        Returns:
            Tuple of (obs, info).
        """
        prep_start_time = time.time()
        self.seed(seed)
        model_xml = env_info.get("model_xml", None)
        ep_meta = env_info.get("ep_meta", None)
        # # Uncomment to save out the model XML for debugging
        # xml_path = f"evals/simu_env_planning/envs/robocasa/{self.env_name}_model.xml"
        # with open(xml_path, "w") as f:
        #     f.write(model_xml)
        #     logger.info(f"Saved model XML to {xml_path}")
        if self.custom_task:
            # Modify the XML to add the custom camera
            import xml.etree.ElementTree as ET

            tree = ET.ElementTree(ET.fromstring(model_xml))
            camera_container = tree.find(".//body[@name='base0_support']")

            camera_elem = ET.SubElement(camera_container, "camera")
            camera_elem.set("name", self.custom_camera_name)
            camera_elem.set("pos", " ".join(map(str, self.custom_camera_pos)))
            camera_elem.set("quat", " ".join(map(str, self.custom_camera_quat)))
            camera_elem.set("fovy", str(self.custom_camera_fovy))
            camera_elem.set("mode", "fixed")

            model_xml = ET.tostring(tree.getroot(), encoding="unicode")

        if model_xml is not None:
            if ep_meta is not None:
                ep_meta["object_cfgs"] = update_mjcf_paths(ep_meta["object_cfgs"])
                if self.layout_id_scheme == "v0.1":
                    ep_meta["layout_id"] = V01_LAYOUT_NAMES[int(ep_meta["layout_id"])]
                if hasattr(self.env, "set_attrs_from_ep_meta"):
                    self.env.set_attrs_from_ep_meta(ep_meta)
                elif hasattr(self.env, "set_ep_meta"):
                    self.env.set_ep_meta(ep_meta)

            obs, info = self.reset()

            logger.info("Resetting from provided model XML")
            xml = _prepare_xml(self.env, model_xml)
            xml = path_change(xml)
            self.env.reset_from_xml_string(xml)
            self.env.sim.reset()
            logger.info("Finished resetting from provided model XML")
        else:
            obs, info = self.reset()

        try:
            self.env.sim.set_state_from_flattened(init_state)
            self.env.sim.forward()

            if hasattr(self.env, "update_sites"):
                self.env.update_sites()
            if hasattr(self.env, "update_state"):
                self.env.update_state()

            if hasattr(self.env, "_get_observation"):
                obs = self.env._get_observation()
            elif hasattr(self.env, "_get_observations"):
                obs = self.env._get_observations(force_update=True)
        except Exception as e:
            logger.warning(f"Failed to set simulator state: {e}")

        if self.cfg.task_specification.env.get("render_onscreen", False):
            logger.info("Opening live RoboCasa camera window with camera %s", self.camera_name)
            self.render()

        self._gripper_target = None
        self._gripper_target_width = None
        self._gripper_hold_left = 0
        logger.info(f"robocasa env.prepare() took {time.time() - prep_start_time:.2f} seconds")
        return obs, info

    @property
    def unwrapped(self):
        return self.env


def make_env(cfg):
    """
    Create a RoboCasa environment and wrap it with RoboCasaWrapper.

    Args:
        cfg: Configuration object containing task and environment settings.

    Returns:
        Wrapped RoboCasa environment with TimeLimit.
    """
    env_name = cfg.task_specification.task.split("-", 1)[-1]
    all_tasks = list(SINGLE_STAGE_TASK_DATASETS.keys()) + list(MULTI_STAGE_TASK_DATASETS.keys()) + ["PnPCounterTop"]

    if not cfg.task_specification.task.startswith("robocasa-") or env_name not in all_tasks:
        raise ValueError("Unknown task:", cfg.task_specification.task)
    camera_name = cfg.task_specification.env.get("camera_name", "robot0_leftview")
    # Dummy env that is later modified in RobocasaWrapper.prepare()
    # logger.info(f"Creating dummy RoboCasa PnPSinkToCounter..")
    env = create_env(
        env_name=env_name,  # e.g. "PnPSinkToCounter",
        robots=cfg.task_specification.env.get("robots", "PandaOmron"),
        gripper_types=cfg.task_specification.env.get("gripper_types", "default"),
        camera_names=[camera_name],
        camera_widths=cfg.task_specification.img_size,
        camera_heights=cfg.task_specification.img_size,
        seed=cfg.meta.seed,
        render_onscreen=False,
    )
    env = RoboCasaWrapper(
        env, cfg, env_name, camera_name=camera_name
    )
    logger.info("Wrapped RoboCasa environment with RoboCasaWrapper")
    env = TimeLimit(env, max_episode_steps=cfg.task_specification.max_episode_steps)
    env.max_episode_steps = env._max_episode_steps
    return env


def update_mjcf_paths(object_cfgs):
    """
    Update mjcf_path in object_cfgs by replacing source paths with local paths.

    Args:
        object_cfgs: List of object configuration dicts containing 'info' with 'mjcf_path'.

    Returns:
        list: Updated object_cfgs with modified mjcf_path.
    """
    for i, object_cfg in enumerate(object_cfgs):
        path = object_cfg["info"]["mjcf_path"]
        object_cfgs[i]["info"]["mjcf_path"] = normalize_robocasa_asset_path(path)
    return object_cfgs


def _prepare_xml(env, model_xml):
    robosuite_version_id = int(robosuite.__version__.split(".")[1])
    if robosuite_version_id <= 3:
        from robosuite.utils.mjcf_utils import postprocess_model_xml

        return postprocess_model_xml(model_xml)
    if re.search(r'name="gripper\d+_(?!right_|left_)', model_xml):
        # Recorded with robosuite 1.4 (e.g. RoboCasa v0.1 human demos); not idempotent, so only run on 1.4 XML.
        from robocasa.utils.postprocess_xml_utils import convert_xml

        model_xml = convert_xml(model_xml)
    return env.edit_model_xml(model_xml)
