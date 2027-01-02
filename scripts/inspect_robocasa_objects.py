"""Audit RoboCasa demo HDF5s: does each demo's language/object label match the meshes in its scene?

Usage: python scripts/inspect_robocasa_objects.py FILE.hdf5 [FILE2.hdf5 ...] [--limit N]
"""

import argparse
import collections
import json

import h5py

from evals.video_generation.scene_description import describe_episode_objects


def audit(path, limit):
    with h5py.File(path, "r") as f:
        data = f["data"]
        env_args = json.loads(data.attrs.get("env_args", "{}"))
        demos = sorted(data.keys(), key=lambda k: int(k.split("_")[1]))
        first = data[demos[0]]
        print(f"== {path}")
        print(
            f"env={env_args.get('env_name')} robots={env_args.get('env_kwargs', {}).get('robots')} "
            f"demos={len(demos)} keys={sorted(first.keys())}"
        )
        mismatches = collections.Counter()
        for key in demos[:limit]:
            demo = data[key]
            ep_meta = json.loads(demo.attrs["ep_meta"]) if "ep_meta" in demo.attrs else {}
            objects = describe_episode_objects(ep_meta)
            target = objects.get("obj")
            labeled = next(
                (cfg.get("info", {}).get("cat") for cfg in ep_meta.get("object_cfgs", []) if cfg.get("name") == "obj"),
                None,
            )
            flag = "" if target and target.label_matches_mesh else "  <-- LABEL/MESH MISMATCH"
            if flag:
                mismatches[(labeled, target.category if target else None)] += 1
            print(
                f"{key}: lang={ep_meta.get('lang')!r} target={target.category if target else None} "
                f"(label={labeled}) distractors={[o.category for n, o in objects.items() if n != 'obj']}"
                f" len={demo['actions'].shape[0]}{flag}"
            )
        print("mismatches (label, mesh):", dict(mismatches) or "none")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()
    for path in args.paths:
        audit(path, args.limit)


if __name__ == "__main__":
    main()
