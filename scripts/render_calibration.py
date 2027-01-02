"""Render close_threshold calibration videos from a run with `generated_goal.log_frame_distances`.

Each episode becomes one video: the robot's view, the generated frame it is planning toward, and a
live plot of the planner cost to that waypoint (plus a few other generated frames for scale), with
the generated frame the robot currently looks most like underneath.

    python scripts/render_calibration.py <run_dir> [--fps 5]
"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_video(path):
    with imageio.get_reader(path) as reader:
        return [np.asarray(frame) for frame in reader]


def _figure_to_array(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _active_goals(schedule, num_steps, default_goal):
    goals = np.full(num_steps, default_goal, dtype=int)
    for entry in sorted(schedule.get("goal_trace") or [], key=lambda e: e["step"]):
        goals[entry["step"] :] = entry["goal_idx"]
    return goals


def render_episode(episode_dir, fps, reference_frames=(0, 20, 30, -1)):
    meta = json.loads((episode_dir / "path_following.json").read_text())
    distances = np.asarray(meta["frame_distances"], dtype=float)
    robot = _read_video(episode_dir / "robot_path_following.mp4")
    generated = _read_video(episode_dir / "generated_raw.mp4")
    steps, num_frames = distances.shape
    if len(robot) != steps:
        raise ValueError(f"{episode_dir}: {len(robot)} robot frames vs {steps} distance rows")
    goals = _active_goals(meta.get("generated_goal_schedule") or {}, steps, meta["initial_goal_frame_index"])
    to_goal = distances[np.arange(steps), goals]
    nearest = distances.argmin(axis=1)
    references = sorted({f % num_frames for f in reference_frames} - set(goals.tolist()))
    ymax = float(np.max(distances[:, [*references, *set(goals.tolist())]])) * 1.05

    out_frames = []
    for t in range(steps):
        fig = plt.figure(figsize=(15, 5.2), dpi=90)
        grid = fig.add_gridspec(2, 3, height_ratios=[3, 1], width_ratios=[1, 1, 1.5])
        ax_robot = fig.add_subplot(grid[:, 0])
        ax_goal = fig.add_subplot(grid[:, 1])
        ax_cost = fig.add_subplot(grid[0, 2])
        ax_near = fig.add_subplot(grid[1, 2], sharex=ax_cost)

        ax_robot.imshow(robot[t])
        ax_robot.set_title(f"robot, step {t}/{steps - 1}")
        ax_goal.imshow(generated[min(goals[t], len(generated) - 1)])
        ax_goal.set_title(f"waypoint: generated frame {goals[t]}/{num_frames - 1}")
        for ax in (ax_robot, ax_goal):
            ax.axis("off")

        x = np.arange(t + 1)
        for f in references:
            ax_cost.plot(x, distances[: t + 1, f], lw=1, alpha=0.6, label=f"to frame {f}")
        ax_cost.plot(x, to_goal[: t + 1], lw=2.5, color="black", label="to active waypoint")
        ax_cost.scatter([t], [to_goal[t]], color="black", zorder=5)
        ax_cost.set_xlim(0, steps - 1)
        ax_cost.set_ylim(0, ymax)
        ax_cost.set_ylabel("planner cost (L2)")
        ax_cost.set_title(f"cost to waypoint = {to_goal[t]:.4f}   (min so far {to_goal[: t + 1].min():.4f})")
        ax_cost.grid(alpha=0.3)
        ax_cost.legend(fontsize=8, loc="upper right")

        ax_near.plot(x, nearest[: t + 1], color="tab:purple", lw=1.5)
        ax_near.axhline(goals[t], color="black", ls="--", lw=1)
        ax_near.set_ylim(-1, num_frames)
        ax_near.set_xlabel("environment step")
        ax_near.set_ylabel("closest gen. frame")
        ax_near.grid(alpha=0.3)

        fig.tight_layout()
        out_frames.append(_figure_to_array(fig))
        plt.close(fig)

    out = episode_dir / "calibration.mp4"
    imageio.mimwrite(out, out_frames, fps=fps, macro_block_size=1)
    return out, {"to_goal": to_goal, "nearest": nearest, "success": meta.get("success"), "goal": int(goals[0])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--fps", type=int, default=5)
    args = parser.parse_args()

    summaries = {}
    for episode_dir in sorted(args.run_dir.glob("episode_*")):
        if not (episode_dir / "path_following.json").exists():
            continue
        out, summary = render_episode(episode_dir, args.fps)
        summaries[episode_dir.name] = summary
        print(f"{out}  min cost to waypoint {summary['to_goal'].min():.4f}  success={summary['success']}")

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=110)
    for name, summary in summaries.items():
        ax.plot(summary["to_goal"], label=f"{name} (waypoint {summary['goal']})")
    ax.set_xlabel("environment step")
    ax.set_ylabel("planner cost to waypoint")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.run_dir / "calibration_summary.png")
    print(args.run_dir / "calibration_summary.png")


if __name__ == "__main__":
    main()
