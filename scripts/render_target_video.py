"""Write robot_with_target.mp4 as a 2x2 grid: expert demo, generated video, current target frame, robot.

    python scripts/render_target_video.py <video_generation_eval dir or one run dir>

Uses generated_goal_schedule.goal_trace when the run recorded it. Older look-ahead runs did not, so
their target is left blank rather than guessed. Last-frame runs target one frame for the whole episode.
"""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw


def _frames(path):
    with imageio.get_reader(path) as reader:
        return [np.asarray(frame)[..., :3] for frame in reader]


def _goal_at(schedule, step, default):
    goal = default
    for entry in sorted(schedule.get("goal_trace") or [], key=lambda e: e["step"]):
        if entry["step"] <= step:
            goal = entry["goal_idx"]
    return goal


def _gripper_label(episode_dir, meta, step):
    """Command sent on this step and the measured finger opening afterwards. Sign only: + closes, - opens."""
    actions_path = episode_dir / "path_actions.npy"
    if step < 1 or not actions_path.exists():
        return ""
    import numpy as np

    command = float(np.load(actions_path)[step - 1, 6])
    trace = meta.get("step_trace") or []
    opening = ""
    if step - 1 < len(trace):
        proprio = np.asarray(trace[step - 1]["proprio"]).reshape(-1)
        opening = f"  fingers {float(proprio[-1]):+.3f}"
    direction = "close" if command > 0 else "open"
    return f"gripper cmd {command:+.2f} ({direction}){opening}"


def render_episode(episode_dir):
    meta_path = episode_dir / "path_following.json"
    robot_path = episode_dir / "robot_path_following.mp4"
    if not meta_path.exists() or not robot_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    schedule = meta.get("generated_goal_schedule") or {}
    look_ahead = int((meta.get("generated_goal") or {}).get("look_ahead", -1))
    robot = _frames(robot_path)
    generated = _frames(episode_dir / "generated_raw.mp4") if (episode_dir / "generated_raw.mp4").exists() else []
    expert = _frames(episode_dir / "expert.mp4") if (episode_dir / "expert.mp4").exists() else []
    known = bool(schedule.get("goal_trace")) or look_ahead < 0
    height, width = robot[0].shape[:2]

    def panel(frames, step, n_steps):
        if not frames:
            return np.zeros((height, width, 3), dtype=np.uint8)
        index = 0 if n_steps < 2 else round(step * (len(frames) - 1) / (n_steps - 1))
        return np.asarray(Image.fromarray(frames[index]).resize((width, height)))

    out = []
    for step, frame in enumerate(robot):
        if known and generated:
            goal = _goal_at(schedule, step, meta.get("initial_goal_frame_index", len(generated) - 1))
            target = np.asarray(Image.fromarray(generated[min(goal, len(generated) - 1)]).resize((width, height)))
            label = f"target frame {goal}"
        else:
            target = np.zeros((height, width, 3), dtype=np.uint8)
            label = "target not recorded"
        top = np.concatenate([panel(expert, step, len(robot)), panel(generated, step, len(robot))], axis=1)
        bottom = np.concatenate([target, frame], axis=1)
        image = Image.fromarray(np.concatenate([top, bottom], axis=0))
        draw = ImageDraw.Draw(image)
        label_kw = {"fill": (0, 0, 0), "stroke_width": 2, "stroke_fill": (255, 255, 255)}
        draw.text((6, 6), "expert", **label_kw)
        draw.text((width + 6, 6), "generated", **label_kw)
        draw.text((6, height + 6), label, **label_kw)
        draw.text((width + 6, height + 6), f"robot step {step}", **label_kw)
        grip = _gripper_label(episode_dir, meta, step)
        if grip:
            draw.text((width + 6, height + height - 16), grip, **label_kw)
        out.append(np.asarray(image))
    dest = episode_dir / "robot_with_target.mp4"
    imageio.mimwrite(dest, out, fps=8, macro_block_size=1)
    return dest


def main():
    root = Path(sys.argv[1])
    episodes = sorted(root.glob("episode_*")) or sorted(root.glob("*/run_*/episode_*"))
    written = 0
    for episode_dir in episodes:
        if render_episode(episode_dir):
            written += 1
    print(f"wrote {written} videos")


if __name__ == "__main__":
    main()
