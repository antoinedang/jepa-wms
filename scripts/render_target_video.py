"""Write robot_with_target.mp4: expert demo, generated video, and the robot, side by side.

    python scripts/render_target_video.py <video_generation_eval dir or one run dir>

Uses generated_goal_schedule.goal_trace when the run recorded it. Older look-ahead runs did not, so
their target is left blank rather than guessed. Last-frame runs target one frame for the whole episode.
"""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _frames(path):
    with imageio.get_reader(path) as reader:
        return [np.asarray(frame)[..., :3] for frame in reader]


def _goal_at(schedule, step, default):
    goal = default
    for entry in sorted(schedule.get("goal_trace") or [], key=lambda e: e["step"]):
        if entry["step"] <= step:
            goal = entry["goal_idx"]
    return goal


def _font(size):
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/mnt/c/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    ):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _gripper_label(episode_dir, meta, step):
    """Planned gripper command for this controller step. + closes, - opens."""
    actions_path = episode_dir / "path_actions.npy"
    if step < 1 or not actions_path.exists():
        return ""
    command = float(np.load(actions_path)[step - 1, 6])
    direction = "close" if command > 0 else "open" if command < 0 else "hold"
    return f"cmd {command:+.2f} {direction}"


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
        image = Image.fromarray(
            np.concatenate([panel(expert, step, len(robot)), panel(generated, step, len(robot)), frame], axis=1)
        )
        draw = ImageDraw.Draw(image)
        font = _font(16)
        grip_font = _font(16)
        label_kw = {"fill": (0, 0, 0), "stroke_width": 2, "stroke_fill": (255, 255, 255), "font": font}
        draw.text((6, 6), "expert", **label_kw)
        draw.text((width + 6, 6), "generated", **label_kw)
        draw.text((2 * width + 6, 6), f"robot step {step}", **label_kw)
        grip = _gripper_label(episode_dir, meta, step)
        if grip:
            draw.rectangle((2 * width + 4, 28, 2 * width + 168, 50), fill=(255, 255, 255))
            draw.text((2 * width + 8, 30), grip, fill=(0, 0, 0), font=grip_font)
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
