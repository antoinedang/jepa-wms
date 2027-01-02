#!/usr/bin/env python
"""Localhost viewer for generated-goal / expert-goal path-planning runs.

    python scripts/view_results.py --root <video_generation_eval dir> [--port 8767]

Finds every run with a path_metrics.csv, labels it by goal source and prompt variant, and shows a
success summary plus a per-episode grid (expert | generated | robot video, goal frame, metrics).
"""

import argparse
import csv
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import yaml

EPISODE_FILES = {
    "with_target": "robot_with_target.mp4",
    "calibration": "calibration.mp4",
    "three_way": "side_by_side_with_path_following.mp4",
    "robot": "robot_path_following.mp4",
    "generated": "generated.mp4",
    "expert": "expert.mp4",
    "goal": "generated_goal.png",
    "start": "conditioning.png",
}


def _yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


def _url(path):
    stamp = int(path.stat().st_mtime) if path.exists() else 0
    return f"/file?path={quote(str(path))}&t={stamp}"


def experiment_of(calibration, look_ahead, episodes, goal_source, variant, track_trajectory=False, goal_probe=False):
    """Group a run into the experiment it belongs to, for the viewer's tabs."""
    if calibration:
        return "calibration", "Threshold calibration"
    if goal_probe:
        return "gripper_probe", "Gripper probe"
    if track_trajectory:
        return "lockstep", "Lockstep tracking"
    if look_ahead >= 0:
        return "lookahead", "Look-ahead ablation"
    if episodes < 8 and goal_source != "expert":
        return "smoke", "Earlier smokes"
    return "paper_place", "Paper place (last frame)"


def _probe(probe_dir):
    if not probe_dir.is_dir():
        return []
    steps = []
    for step_dir in sorted(probe_dir.glob("step_*")):
        meta = json.loads((step_dir / "gripper.json").read_text(encoding="utf-8")) if (step_dir / "gripper.json").exists() else {}
        steps.append({
            "step": meta.get("step", step_dir.name),
            "chosen_gripper": meta.get("chosen_gripper"),
            "flipped_gripper": meta.get("flipped_gripper"),
            "chosen": [_url(step_dir / f"chosen_{i}.png") for i in range(3) if (step_dir / f"chosen_{i}.png").exists()],
            "flipped": [_url(step_dir / f"flipped_{i}.png") for i in range(3) if (step_dir / f"flipped_{i}.png").exists()],
        })
    return steps


def scan(root):
    runs = []
    for metrics_path in sorted(Path(root).glob("*/run_*/path_metrics.csv")):
        run_dir = metrics_path.parent
        wrapper = _yaml(run_dir / "wrapper_config.yaml")
        generation = _yaml(run_dir / "generation_config.yaml")
        goal_source = wrapper.get("goal_source", "generated")
        variant = (generation.get("meta") or {}).get("prompt_variant") or "default"
        model = run_dir.parent.name
        label = "expert goal" if goal_source == "expert" else f"{model} · {variant}"
        goal = wrapper.get("generated_goal") or {}
        calibration = bool(goal.get("log_frame_distances"))
        look_ahead = int(goal.get("look_ahead", -1))
        if look_ahead >= 0:
            label += f" · look-ahead {look_ahead}"
        if calibration:
            label += " · calibration"
        if goal.get("track_trajectory"):
            label += " · lockstep"
        with metrics_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        episodes = []
        for row in rows:
            ep_dir = run_dir / f"episode_{int(row['episode']):04d}"
            meta = json.loads((ep_dir / "metadata.json").read_text(encoding="utf-8")) if (ep_dir / "metadata.json").exists() else {}
            episodes.append({
                "episode": int(row["episode"]),
                "trajectory": int(row["trajectory_index"]),
                "success": float(row["success"]) > 0.5,
                "end_distance": float(row["end_distance"]),
                "state_distance": float(row["state_distance"]),
                "seconds": float(row["path_following_seconds"]),
                "object": meta.get("object_category"),
                "prompt": meta.get("prompt") if goal_source != "expert" else None,
                "files": {k: _url(ep_dir / v) for k, v in EPISODE_FILES.items() if (ep_dir / v).exists()},
                "probe": _probe(ep_dir / "gripper_probe"),
            })
        runs.append({
            "id": f"{model}/{run_dir.name}",
            "label": label,
            "goal_source": goal_source,
            "calibration": calibration,
            "look_ahead": look_ahead,
            "experiment": None,  # filled after episodes are counted
            "variant": variant,
            "model": model,
            "run": run_dir.name,
            "task": (generation.get("task_specification") or {}).get("task"),
            "episodes": episodes,
            "successes": sum(e["success"] for e in episodes),
        })
        key, title = experiment_of(
            calibration,
            look_ahead,
            len(episodes),
            goal_source,
            variant,
            bool(goal.get("track_trajectory")),
            bool(goal.get("gripper_probe")),
        )
        runs[-1]["experiment"] = key
        runs[-1]["experiment_title"] = title
        runs[-1]["latest"] = False
    if runs:
        newest = max(runs, key=lambda run: run["run"])
        newest["latest"] = True
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="video_generation_eval dir")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    page = Path(__file__).with_name("view_results.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, content_type, status=200):
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _file(self, raw_path):
            path = Path(raw_path).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                self.send_error(404)
                return
            size = path.stat().st_size
            start, end = 0, size - 1
            match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if match and (match.group(1) or match.group(2)):
                if match.group(1):
                    start = int(match.group(1))
                    end = int(match.group(2)) if match.group(2) else end
                else:
                    start = size - int(match.group(2))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or "application/octet-stream")
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            with path.open("rb") as f:
                f.seek(start)
                self.wfile.write(f.read(end - start + 1))

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif url.path == "/api/runs":
                self._send(json.dumps(scan(root)), "application/json")
            elif url.path == "/file":
                self._file(parse_qs(url.query)["path"][0])
            else:
                self.send_error(404)

    print(f"open http://{args.host}:{args.port}/  ({len(scan(root))} planning runs under {root})")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
