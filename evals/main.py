# Copyright (c) Facebook, Inc. and its affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
import multiprocessing as mp
import os
import pprint

import yaml

from evals.scaffold import main as eval_main
from src.utils.distributed import init_distributed

parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, help="name of config file to load", default="configs.yaml")
parser.add_argument(
    "--devices",
    type=str,
    nargs="+",
    default=[
        "cuda:0",
        "cuda:1",
        "cuda:2",
        "cuda:3",
        "cuda:4",
        "cuda:5",
        "cuda:6",
        "cuda:7",
    ],
    help="which devices to use on local machine",
)
parser.add_argument(
    "--debug",
    action="store_true",
    help="If specified, will not spin up new processes. "
    "The main code runs the main process, which makes it easier to \
    debug with checkpointing.",
)
parser.add_argument(
    "--folder",
    type=str,
    help="location to save logs",
    default="",
)
parser.add_argument("--checkpoint", type=str, help="location of pretrained ckpt")
parser.add_argument("--model_name", type=str, help="Model name")
parser.add_argument("--batch_size", type=int)
parser.add_argument("--use_fsdp", action="store_true")
parser.add_argument("--eval-episodes", type=int, help="Override the number of evaluation episodes")
parser.add_argument("--render-onscreen", action="store_true", help="Open a live simulator viewer")
parser.add_argument("--camera-name", type=str, default="robot0_leftview", help="Camera used by the live viewer")
parser.add_argument("--quick-preview", action="store_true", help="Use a tiny planner budget for live visualization")
parser.add_argument(
    "--video-model-profile",
    type=str,
    help="Override video_generation.model.profile for video-generation evals",
)
parser.add_argument(
    "--video-subtask",
    choices=["reach", "pick", "place", "reach-pick", "pick-place", "reach-pick-place"],
    help="Override task_specification.env.subtask for video-generation evals",
)


def process_main(args, rank, fname, world_size, devices):
    import logging
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(devices[rank].split(":")[-1])

    logging.basicConfig()
    logger = logging.getLogger()
    if rank == 0:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.ERROR)

    logger.info(f"called-params {fname}")

    # Load config
    params = None
    with open(fname, "r") as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
        if args.eval_episodes is not None:
            params.setdefault("meta", {})["eval_episodes"] = args.eval_episodes
        if args.render_onscreen:
            env_cfg = params.setdefault("task_specification", {}).setdefault("env", {})
            env_cfg["render_onscreen"] = True
            env_cfg["camera_name"] = args.camera_name
        if args.quick_preview:
            params.setdefault("meta", {})["quick_debug"] = True
            params.setdefault("logging", {})["optional_plots"] = False
            params.setdefault("planner", {})["decode_each_iteration"] = False
        if args.checkpoint:
            params["model_kwargs"]["checkpoint"] = args.checkpoint
        if args.model_name:
            params["model_kwargs"]["pretrain_kwargs"]["encoder"]["model_name"] = args.model_name
        if args.batch_size:
            params["experiment"]["optimization"]["batch_size"] = args.batch_size
        if args.folder:
            params["folder"] = args.folder
        if args.video_model_profile:
            video_generation = params.get("video_generation")
            if video_generation is None:
                if params.get("eval_name") == "video_generation_path_planning":
                    params["video_model_profile"] = args.video_model_profile
                else:
                    raise ValueError("--video-model-profile requires a video_generation section in the config")
            else:
                model_cfg = video_generation.setdefault("model", {})
                profiles = model_cfg.get("profiles", {})
                if args.video_model_profile not in profiles:
                    raise ValueError(
                        f"Unknown video model profile {args.video_model_profile!r}; "
                        f"available profiles: {', '.join(profiles)}"
                    )
                model_cfg["profile"] = args.video_model_profile
                tag = params.get("tag", "")
                tag_parent, separator, tag_suffix = tag.rpartition("/")
                if tag_suffix in profiles:
                    params["tag"] = f"{tag_parent}{separator}{args.video_model_profile}"
                else:
                    params["tag"] = f"{tag.rstrip('/')}/{args.video_model_profile}" if tag else args.video_model_profile
        if args.video_subtask:
            if params.get("eval_name") == "video_generation_path_planning":
                params["video_subtask"] = args.video_subtask
            else:
                env_cfg = params.setdefault("task_specification", {}).setdefault("env", {})
                env_cfg["subtask"] = args.video_subtask
        params["use_fsdp"] = args.use_fsdp
        logger.info("loaded params...")

    if rank == 0:
        pprint.PrettyPrinter(indent=4).pprint(params)

    # Init distributed (access to comm between GPUS on same machine)
    world_size, rank = init_distributed(rank_and_world_size=(rank, world_size))
    logger.info(f"Running... (rank: {rank}/{world_size})")

    # Launch the eval with loaded config
    eval_main(params["eval_name"], args_eval=params)


if __name__ == "__main__":
    args = parser.parse_args()
    if args.debug:
        # FSDP debugging (use torchrun)
        if args.use_fsdp:
            process_main(
                args=args,
                rank=int(os.environ["RANK"]),
                fname=args.fname,
                world_size=int(os.environ["WORLD_SIZE"]),
                devices=args.devices,
            )
        # Single-GPU debugging
        else:
            process_main(args=args, rank=0, fname=args.fname, world_size=1, devices=["cuda:0"])
    else:
        num_gpus = len(args.devices)
        mp.set_start_method("spawn")
        for rank in range(num_gpus):
            mp.Process(
                target=process_main,
                args=(args, rank, args.fname, num_gpus, args.devices),
            ).start()
