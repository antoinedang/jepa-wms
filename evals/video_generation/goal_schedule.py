"""Look-ahead goal indices along a generated video."""

from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Sequence, Tuple


DEFAULT_GENERATED_GOAL = {
    "look_ahead": -1,
    "advance_when_close": False,
    "close_threshold": 0.5,
    # Record the planner cost from every executed observation to every generated frame (calibration).
    "log_frame_distances": False,
    # Match each predicted CEM state to the video frame at that future time.
    "track_trajectory": False,
    "video_fps": 16,
    "control_hz": 20,
    # Hold the previous gripper command when the planned command is smaller than this.
    "gripper_deadzone": 0.0,
    # Decode the chosen plan, and the same plan with the gripper sign flipped. Does not change actions.
    "gripper_probe": False,
}


def frame_at_step(step, video_fps, control_hz, num_frames):
    """Video frame that should be showing at this control step, in lockstep with the clip."""
    if num_frames < 1:
        raise ValueError("Video generation returned no frames")
    return min(int(round(step * float(video_fps) / float(control_hz))), num_frames - 1)


def resolve_generated_goal_config(raw: Mapping[str, Any] | None) -> dict:
    """Normalize wrapper YAML ``generated_goal`` settings."""
    config = dict(DEFAULT_GENERATED_GOAL)
    if raw:
        config.update({key: raw[key] for key in DEFAULT_GENERATED_GOAL if key in raw})
    look_ahead = int(config["look_ahead"])
    if look_ahead < -1:
        raise ValueError(f"generated_goal.look_ahead must be -1 or >= 0, got {look_ahead}")
    config["look_ahead"] = look_ahead
    config["advance_when_close"] = bool(config["advance_when_close"])
    config["close_threshold"] = float(config["close_threshold"])
    config["log_frame_distances"] = bool(config["log_frame_distances"])
    config["track_trajectory"] = bool(config["track_trajectory"])
    config["video_fps"] = float(config["video_fps"])
    config["control_hz"] = float(config["control_hz"])
    config["gripper_deadzone"] = float(config["gripper_deadzone"])
    if config["video_fps"] <= 0 or config["control_hz"] <= 0:
        raise ValueError("generated_goal.video_fps and control_hz must be positive")
    if config["gripper_deadzone"] < 0:
        raise ValueError("generated_goal.gripper_deadzone must be non-negative")
    config["gripper_probe"] = bool(config["gripper_probe"])
    if config["close_threshold"] < 0:
        raise ValueError("generated_goal.close_threshold must be non-negative")
    return config


def initial_goal_index(num_frames: int, look_ahead: int) -> int:
    """Choose the first planner goal index into ``generated_frames``."""
    if num_frames < 1:
        raise ValueError("Video generation returned no frames")
    if look_ahead < 0:
        return num_frames - 1
    return min(look_ahead, num_frames - 1)


def goal_index_for_progress(progress_idx: int, look_ahead: int, num_frames: int) -> int:
    """Map progress along the generated video to the active goal index."""
    if num_frames < 1:
        raise ValueError("Video generation returned no frames")
    progress_idx = max(0, min(int(progress_idx), num_frames - 1))
    if look_ahead < 0:
        return num_frames - 1
    return min(progress_idx + look_ahead, num_frames - 1)


def maybe_advance_progress(
    *,
    progress_idx: int,
    look_ahead: int,
    num_frames: int,
    distance: float,
    close_threshold: float,
    advance_when_close: bool,
) -> Tuple[int, int, bool]:
    """
    Optionally advance progress when the current observation is close to the goal frame.

    Returns ``(new_progress_idx, new_goal_idx, advanced)``.
    """
    goal_idx = goal_index_for_progress(progress_idx, look_ahead, num_frames)
    if look_ahead < 0 or not advance_when_close:
        return progress_idx, goal_idx, False
    if float(distance) >= float(close_threshold):
        return progress_idx, goal_idx, False

    new_progress = goal_idx
    new_goal = goal_index_for_progress(new_progress, look_ahead, num_frames)
    advanced = new_progress != progress_idx or new_goal != goal_idx
    return new_progress, new_goal, advanced


def select_generated_goal_frame(generated_frames: Sequence[Any], look_ahead: int = -1):
    """Pick the initial goal RGB frame from a generated clip."""
    index = initial_goal_index(len(generated_frames), look_ahead)
    return generated_frames[index], index


class GeneratedGoalSchedule:
    """Mutable look-ahead cursor over generated frames."""

    def __init__(self, num_frames: int, config: Mapping[str, Any] | None):
        self.num_frames = int(num_frames)
        self.config = resolve_generated_goal_config(config)
        self.progress_idx = 0
        self.goal_idx = initial_goal_index(self.num_frames, self.config["look_ahead"])
        self.advance_events: list[MutableMapping[str, Any]] = []

    @property
    def look_ahead(self) -> int:
        return self.config["look_ahead"]

    def maybe_advance(self, distance: float) -> bool:
        new_progress, new_goal, advanced = maybe_advance_progress(
            progress_idx=self.progress_idx,
            look_ahead=self.config["look_ahead"],
            num_frames=self.num_frames,
            distance=distance,
            close_threshold=self.config["close_threshold"],
            advance_when_close=self.config["advance_when_close"],
        )
        if advanced:
            self.advance_events.append(
                {
                    "from_progress": self.progress_idx,
                    "from_goal": self.goal_idx,
                    "to_progress": new_progress,
                    "to_goal": new_goal,
                    "distance": float(distance),
                }
            )
            self.progress_idx = new_progress
            self.goal_idx = new_goal
        else:
            self.goal_idx = new_goal
        return advanced
