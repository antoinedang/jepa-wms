#!/usr/bin/env python
"""Localhost page to read every counter-to-X prompt variant, rendered per task, and pick an ablation.

    python scripts/pick_prompts.py [--root <video_generation_eval dir>] [--port 8766]

Example scenes (target object + distractors) are taken from the latest screened run of each task under
--root, so the text is exactly what a model would get for that demo. The selection (variants, models,
episodes) is saved to <root>/prompt_selection.json and the page shows the matching driver command.
"""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import yaml

os.environ.setdefault("JEPAWM_LOGS", "/tmp")  # only resolves unused log paths in the merged configs
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_prompt_variants import CONFIGS, render  # noqa: E402

TASKS = {
    "cab": "robocasa-PnPCounterToCab",
    "sink": "robocasa-PnPCounterToSink",
    "microwave": "robocasa-PnPCounterToMicrowave",
    "stove": "robocasa-PnPCounterToStove",
}
FALLBACK_SCENES = {
    "cab": ("cupcake", "teapot, beer"),
    "sink": ("bottled_drink", "apple"),
    "microwave": ("corn", "apple"),
    "stove": ("corn", "apple"),
}
# Measured generation seconds per video on an L40S (counter-to-X screen); None = not measured.
MODELS = [
    ("wan22_i2v_a14b", 324),
    ("hunyuan15_i2v_480p", 532),
    ("wan22_ti2v_5b", 73),
    ("ltx_video_098", 75),
    ("cogvideox15_5b_i2v", 247),
    ("cogvideox_5b_i2v", 472),
    ("skyreels_v2_i2v_14b_540p", 512),
    ("cosmos_predict2_14b_480p", 518),
    ("cosmos_predict25_14b_480p", 540),
]
GPU_DOLLARS_PER_HOUR = 1.09
UNIT_OVERHEAD_SECONDS = 90  # process start, scene build, demo replay
MODEL_DOWNLOAD_SECONDS = 600


def example_scenes(root):
    best = {}
    run_tasks = {}
    for meta_path in Path(root).glob("*/run_*/episode_*/metadata.json") if root else []:
        run_dir = meta_path.parent.parent
        if run_dir not in run_tasks:
            config_path = run_dir / "config.yaml"
            run_tasks[run_dir] = (
                yaml.safe_load(config_path.read_text(encoding="utf-8"))["task_specification"]["task"]
                if config_path.exists() else None
            )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        task = run_tasks[run_dir]
        if "object_category" not in meta or (task in best and best[task][0] >= run_dir.name):
            continue
        best[task] = (run_dir.name, meta["object_category"], ", ".join(meta.get("distractor_categories") or []))
    return {short: best[task][1:] if task in best else FALLBACK_SCENES[short] for short, task in TASKS.items()}


def description(overlay):
    lines = []
    for line in overlay.read_text(encoding="utf-8").splitlines():
        if not line.startswith("#"):
            break
        lines.append(line.lstrip("# ").rstrip())
    return " ".join(lines)


def build_payload(root):
    scenes = example_scenes(root)
    variants = []
    for overlay in sorted((CONFIGS / "prompts").glob("*.yaml")):
        prompts = {}
        for short in TASKS:
            obj, distractors = scenes[short]
            name, prompts[short] = render(CONFIGS / f"{short}.yaml", overlay, obj, distractors)
        variants.append({"name": name, "description": description(overlay), "prompts": prompts})
    return {
        "variants": variants,
        "tasks": list(TASKS),
        "scenes": {k: {"object": v[0], "distractors": v[1]} for k, v in scenes.items()},
        "models": [{"name": n, "seconds": s} for n, s in MODELS],
        "cost": {"dollars_per_hour": GPU_DOLLARS_PER_HOUR, "unit_overhead": UNIT_OVERHEAD_SECONDS,
                 "model_download": MODEL_DOWNLOAD_SECONDS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", help="video_generation_eval dir (for example scenes + where the selection is saved)")
    parser.add_argument("--out", help="selection JSON (default: <root>/prompt_selection.json)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    out = Path(args.out or (Path(args.root) / "prompt_selection.json" if args.root else "prompt_selection.json"))
    payload = build_payload(args.root)
    page = Path(__file__).with_name("pick_prompts.html").read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, body, content_type):
            data = body.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/api/data"):
                selection = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
                return self._send(json.dumps({**payload, "selection": selection}), "application/json")
            self._send(page, "text/html; charset=utf-8")

        def do_POST(self):
            selection = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            out.write_text(json.dumps(selection, indent=1, ensure_ascii=False), encoding="utf-8")
            self._send(json.dumps({"saved": str(out)}), "application/json")

    print(f"{len(payload['variants'])} prompt variants; selection -> {out}")
    print(f"open http://{args.host}:{args.port}/")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
