#!/usr/bin/env python
"""Print the prompt every counter-to-X prompt variant produces for one example scene (no GPU, no simulator).

    python scripts/render_prompt_variants.py [--task cab] [--object cupcake] [--distractors "teapot, beer"]
"""

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from evals.video_generation.prompts import build_task_prompt  # noqa: E402
from src.utils.yaml_utils import load_omegaconf_with_base  # noqa: E402

CONFIGS = REPO / "configs/video_generation/counter_to_x"


def render(task_file, overlay, obj, distractors):
    config = OmegaConf.merge(load_omegaconf_with_base(task_file), load_omegaconf_with_base(overlay))
    params = OmegaConf.to_container(config, resolve=False)
    prompt_config = dict(params["video_generation"]["prompt"])
    aliases = prompt_config.get("object_aliases", {}) or {}
    names = [d.strip() for d in distractors.split(",") if d.strip()]
    prompt_config["object_description"] = aliases.get(obj, obj.replace("_", " "))
    prompt_config["distractor_description"] = (
        prompt_config.get("list_separator", ", ").join(aliases.get(d, d.replace("_", " ")) for d in names)
        if names
        else prompt_config.get("no_distractors", "no other objects")
    )
    prompt = build_task_prompt(prompt_config, params["task_specification"]["task"], "reach-pick-place")
    assert prompt_config["object_description"] in prompt, f"{overlay.name} does not name the object"
    return params["meta"].get("prompt_variant", overlay.stem), prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="cab", choices=["cab", "sink", "microwave", "stove"])
    parser.add_argument("--object", default="cupcake")
    parser.add_argument("--distractors", default="teapot, beer")
    args = parser.parse_args()
    for overlay in sorted((CONFIGS / "prompts").glob("*.yaml")):
        name, prompt = render(CONFIGS / f"{args.task}.yaml", overlay, args.object, args.distractors)
        print(f"=== {name} ({len(prompt.split())} words)\n{prompt}\n")


if __name__ == "__main__":
    main()
