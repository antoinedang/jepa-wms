"""Tests for generated-video look-ahead goals and mocked path-following updates."""

import numpy as np
import torch

from evals.video_generation.goal_schedule import (
    GeneratedGoalSchedule,
    goal_index_for_progress,
    initial_goal_index,
    maybe_advance_progress,
    resolve_generated_goal_config,
    select_generated_goal_frame,
)
from evals.video_generation_path_planning.eval import _load_config


def test_look_ahead_minus_one_is_last_frame():
    frames = [np.full((4, 4, 3), i, dtype=np.uint8) for i in range(10)]
    frame, index = select_generated_goal_frame(frames, look_ahead=-1)
    assert index == 9
    assert frame is frames[9]


def test_look_ahead_twenty_clamps_and_offsets_from_progress():
    assert initial_goal_index(14, look_ahead=20) == 13
    assert initial_goal_index(49, look_ahead=20) == 20
    assert goal_index_for_progress(0, look_ahead=20, num_frames=49) == 20
    assert goal_index_for_progress(20, look_ahead=20, num_frames=49) == 40
    assert goal_index_for_progress(40, look_ahead=20, num_frames=49) == 48


def test_advance_when_close_moves_progress_along_clip():
    progress, goal, advanced = maybe_advance_progress(
        progress_idx=0,
        look_ahead=20,
        num_frames=49,
        distance=0.1,
        close_threshold=0.5,
        advance_when_close=True,
    )
    assert advanced
    assert progress == 20
    assert goal == 40


def test_no_advance_when_far_or_disabled():
    progress, goal, advanced = maybe_advance_progress(
        progress_idx=0,
        look_ahead=20,
        num_frames=49,
        distance=0.9,
        close_threshold=0.5,
        advance_when_close=True,
    )
    assert not advanced
    assert progress == 0
    assert goal == 20

    progress, goal, advanced = maybe_advance_progress(
        progress_idx=0,
        look_ahead=-1,
        num_frames=49,
        distance=0.0,
        close_threshold=0.5,
        advance_when_close=True,
    )
    assert not advanced
    assert goal == 48


def test_schedule_object_records_advance_events():
    schedule = GeneratedGoalSchedule(49, {"look_ahead": 20, "advance_when_close": True, "close_threshold": 0.5})
    assert schedule.goal_idx == 20
    assert schedule.maybe_advance(0.1)
    assert schedule.progress_idx == 20
    assert schedule.goal_idx == 40
    assert len(schedule.advance_events) == 1
    assert not schedule.maybe_advance(0.8)


def test_resolve_generated_goal_defaults():
    config = resolve_generated_goal_config(None)
    assert config == {
        "look_ahead": -1,
        "advance_when_close": False,
        "close_threshold": 0.5,
        "log_frame_distances": False,
        "track_trajectory": False,
        "video_fps": 16,
        "control_hz": 20,
        "gripper_deadzone": 0.0,
        "gripper_probe": False,
    }


def test_wrapper_yaml_exposes_generated_goal_and_composable_paths():
    wrapper = _load_config("configs/evals/video_generation_path_planning/robocasa_pnp_lookahead20.yaml")
    assert wrapper.generated_goal.look_ahead == 20
    assert wrapper.generated_goal.advance_when_close is True
    assert int(wrapper.meta.eval_episodes) == 8
    assert "generation_config" in wrapper
    assert "planning_config" in wrapper
    planning = _load_config(wrapper.planning_config)
    assert planning.planner.decode_each_iteration is False
    assert int(planning.planner.iterations) == 15
    assert int(planning.planner.num_samples) == 300


def test_lookahead_ablation_wrappers_use_paper_cem_and_eight_episodes():
    for name, look_ahead in (
        ("robocasa_pnp_lookahead5.yaml", 5),
        ("robocasa_pnp_lookahead10.yaml", 10),
        ("robocasa_pnp_lookahead20.yaml", 20),
    ):
        wrapper = _load_config(f"configs/evals/video_generation_path_planning/{name}")
        assert int(wrapper.generated_goal.look_ahead) == look_ahead
        assert int(wrapper.meta.eval_episodes) == 8
        assert wrapper.planning_config.endswith("robocasa_pnp_planning_runpod.yaml")


def test_mocked_path_following_updates_goal_in_order():
    """Simulate replan cycles: close distances advance the look-ahead goal."""
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(50)]
    schedule = GeneratedGoalSchedule(
        len(frames),
        {"look_ahead": 20, "advance_when_close": True, "close_threshold": 0.5},
    )
    set_goal_calls = []

    class FakeAgent:
        def __init__(self):
            self.goal_state_enc = torch.zeros(1, 4)
            self.device = torch.device("cpu")

        def set_goal(self, goal_state):
            set_goal_calls.append(int(goal_state.mean().item()) if torch.is_tensor(goal_state) else goal_state)

        def encode_distance(self, current_value, goal_value):
            return abs(current_value - goal_value)

    agent = FakeAgent()
    # Initial goal index 20
    set_goal_calls.append(schedule.goal_idx)
    distances = [0.1, 0.1, 0.9]  # advance, advance, hold
    robot_progress_values = [20, 40, 40]

    for distance, robot_value in zip(distances, robot_progress_values):
        # Pretend robot is near the current goal when distance is low.
        _ = agent.encode_distance(robot_value, schedule.goal_idx)
        if schedule.maybe_advance(distance):
            set_goal_calls.append(schedule.goal_idx)

    assert set_goal_calls == [20, 40, 49]
    assert schedule.progress_idx == 40
    assert schedule.goal_idx == 49


def test_smoke_and_paper_wrappers_are_distinct_planning_budgets():
    smoke = _load_config("configs/evals/video_generation_path_planning/robocasa_pnp.yaml")
    paper = _load_config("configs/evals/video_generation_path_planning/robocasa_pnp_paper.yaml")
    assert smoke.planning_config != paper.planning_config
    assert int(smoke.meta.eval_episodes) == 1
    assert int(paper.meta.eval_episodes) == 8
