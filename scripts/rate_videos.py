"""Localhost UI for blind human rating of generated videos.

Groups every model's video for the same demonstration (task, trajectory) next to the
expert replay, hides model names behind shuffled letters, and stores ratings in a JSON file.

    python scripts/rate_videos.py --root $JEPAWM_LOGS/video_generation_eval [--port 8765]

Then open http://localhost:8765. Uses the latest run per (model, task) that has episodes.
"""

import argparse
import hashlib
import json
import math
import mimetypes
import random
import re
import threading
from collections import defaultdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import yaml

FLAGS = ["robot static", "robot morphs", "scene moves", "wrong object", "object teleports", "off camera"]


def _run_task_and_variant(run_dir):
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return config["task_specification"]["task"], (config.get("meta") or {}).get("prompt_variant")


def scan(roots, variants_only=False):
    """Return {(task, trajectory): {"items": [...], "expert": path, ...}} for the latest run per (model, task)."""
    latest = {}
    for root in roots:
        for run_dir in sorted(Path(root).glob("*/run_*")):
            episodes = [p for p in sorted(run_dir.glob("episode_*")) if (p / "metadata.json").exists()]
            if not episodes or not (run_dir / "config.yaml").exists():
                continue
            # Runs without object_category predate mesh-based object naming: their prompts use the
            # teleop dataset's "liquor" label for every demo, so they are not worth rating.
            if "object_category" not in json.loads((episodes[0] / "metadata.json").read_text(encoding="utf-8")):
                continue
            task, variant = _run_task_and_variant(run_dir)
            if variants_only and not variant:
                continue
            model = f"{run_dir.parent.name} · {variant}" if variant else run_dir.parent.name
            key = (model, task)
            if key not in latest or run_dir.name > latest[key][0].name:
                latest[key] = (run_dir, episodes)

    groups = {}
    for (model, task), (run_dir, episodes) in sorted(latest.items()):
        for episode_dir in episodes:
            meta = json.loads((episode_dir / "metadata.json").read_text(encoding="utf-8"))
            group_key = f"{task}|{meta['trajectory_index']}"
            group = groups.setdefault(
                group_key,
                {
                    "task": task,
                    "trajectory": meta["trajectory_index"],
                    "expert": str(episode_dir / "expert.mp4"),
                    "conditioning": str(episode_dir / "conditioning.png"),
                    "object": meta.get("object_category"),
                    "instruction": meta.get("dataset_instruction"),
                    "items": {},
                },
            )
            # A trajectory sampled twice in one run is one video to rate.
            group["items"].setdefault(
                model,
                {
                    "id": f"{group_key}|{model}|{run_dir.name}",
                    "model": model,
                    "run": run_dir.name,
                    "prompt": meta.get("prompt", ""),
                    "aligned": str(episode_dir / "generated.mp4"),
                    "raw": str(episode_dir / "generated_raw.mp4"),
                },
            )
    out = []
    for group_key, group in sorted(groups.items(), key=lambda kv: (kv[1]["task"], kv[1]["trajectory"])):
        items = list(group["items"].values())
        random.Random(hashlib.sha256(group_key.encode()).hexdigest()).shuffle(items)
        for index, item in enumerate(items):
            item["label"] = chr(ord("A") + index)
        out.append({**group, "key": group_key, "items": items})
    return out


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.ratings = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}

    def put(self, item_id, rating):
        with self.lock:
            rating["rated_at"] = datetime.now(timezone.utc).isoformat()
            self.ratings[item_id] = rating
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.ratings, indent=1, sort_keys=True), encoding="utf-8")
            tmp.replace(self.path)


def summarize(groups, ratings):
    rows = defaultdict(lambda: {"scores": [], "done": [], "flags": defaultdict(int), "total": 0})
    for group in groups:
        for item in group["items"]:
            for key in ((item["model"], group["task"]), (item["model"], "ALL")):
                row = rows[key]
                row["total"] += 1
                rating = ratings.get(item["id"])
                if not rating or rating.get("score") is None:
                    continue
                row["scores"].append(rating["score"])
                if rating.get("task_done") is not None:
                    row["done"].append(1.0 if rating["task_done"] else 0.0)
                for flag in rating.get("flags", []):
                    row["flags"][flag] += 1
    table = []
    for (model, task), row in sorted(rows.items(), key=lambda kv: (kv[0][1] != "ALL", kv[0][1], kv[0][0])):
        scores = row["scores"]
        n = len(scores)
        mean = sum(scores) / n if n else None
        se = (math.sqrt(sum((s - mean) ** 2 for s in scores) / (n - 1)) / math.sqrt(n)) if n > 1 else None
        table.append(
            {
                "model": model,
                "task": task,
                "rated": n,
                "total": row["total"],
                "mean": mean,
                "se": se,
                "task_done": (sum(row["done"]) / len(row["done"])) if row["done"] else None,
                "flags": dict(row["flags"]),
            }
        )
    return table


def make_handler(groups, store, roots):
    allowed = [Path(r).resolve() for r in roots]
    page = (Path(__file__).with_name("rate_videos.html")).read_text(encoding="utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, raw_path):
            path = Path(raw_path).resolve()
            if not any(path.is_relative_to(root) for root in allowed) or not path.is_file():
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
                body = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif url.path == "/api/groups":
                self._json({"groups": groups, "ratings": store.ratings, "flags": FLAGS})
            elif url.path == "/api/summary":
                self._json(summarize(groups, store.ratings))
            elif url.path == "/file":
                self._file(parse_qs(url.query)["path"][0])
            else:
                self.send_error(404)

        def do_POST(self):
            if urlparse(self.path).path != "/api/rate":
                self.send_error(404)
                return
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            store.put(payload["id"], payload["rating"])
            self._json({"ok": True})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", action="append", required=True, help="video_generation_eval dir (repeatable)")
    parser.add_argument("--ratings", help="ratings JSON (default: <first root>/ratings.json)")
    parser.add_argument("--task", help="only show tasks containing this substring")
    parser.add_argument("--variants-only", action="store_true", help="only runs from prompt-variant ablations")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    groups = scan(args.root, args.variants_only)
    if args.task:
        groups = [g for g in groups if args.task in g["task"]]
    store = Store(args.ratings or Path(args.root[0]) / "ratings.json")
    n_items = sum(len(g["items"]) for g in groups)
    print(f"{len(groups)} demonstrations, {n_items} generated videos; ratings -> {store.path}")
    print(f"Open http://localhost:{args.port}")
    ThreadingHTTPServer((args.host, args.port), make_handler(groups, store, args.root)).serve_forever()


if __name__ == "__main__":
    main()
