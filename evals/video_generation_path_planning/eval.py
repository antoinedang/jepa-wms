"""Compare RoboCasa demonstrations, generated video, and generated-goal planning."""

import csv
import importlib
import logging
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from evals.simu_env_planning.envs.init import make_env
from evals.simu_env_planning.planning.common.parser import parse_cfg
from evals.simu_env_planning.planning.gc_agent import GC_Agent
from evals.simu_env_planning.planning.plan_evaluator import PlanEvaluator
from evals.utils import make_datasets
from evals.video_generation.cache import maybe_wrap_with_cache
from evals.video_generation.generator import create_generator, resolve_model_config
from evals.video_generation_compare.comparison import (
    attach_run_log,
    compare_episode,
    create_unique_run_dir,
    model_output_name,
    run_episodes,
    to_rgb_image,
    _sample_robocasa_trajectory,
)
from evals.video_generation_compare.eval import _initialize_lpips, _save_results
from evals.video_generation_compare.metrics import create_vjepa2_embedding_metric
from evals.video_generation.goal_schedule import resolve_generated_goal_config
from src.utils.yaml_utils import expand_env_vars, load_omegaconf_with_base

log = logging.getLogger(__name__)


def _load_config(config_path):
    return load_omegaconf_with_base(config_path)


def _validate_configs(generation_cfg, planning_cfg):
    generation_task = generation_cfg.task_specification
    planning_task = planning_cfg.task_specification
    if not generation_task.task.startswith("robocasa-"):
        raise ValueError("Video-generation path planning currently supports RoboCasa tasks only")
    if generation_task.task != planning_task.task:
        raise ValueError("generation_config and planning_config must specify the same RoboCasa task")
    if generation_task.env.subtask != planning_task.env.subtask:
        raise ValueError("generation_config and planning_config must specify the same RoboCasa subtask")
    if generation_task.get("obs", "rgb") != "rgb" or planning_task.get("obs", "rgb") != "rgb":
        raise ValueError("Video-generation path planning requires RGB observations in both configs")
    if generation_task.get("obs_concat_channels", False) or planning_task.get("obs_concat_channels", False):
        raise ValueError("Video-generation path planning currently requires obs_concat_channels: false")
    generation_camera = generation_task.env.get("camera_name", "robot0_leftview")
    planning_camera = planning_task.env.get("camera_name", "robot0_leftview")
    if generation_camera != planning_camera:
        raise ValueError("generation_config and planning_config must use the same RoboCasa camera")


def _json_value(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _step_trace(infos):
    trace_keys = (
        "success",
        "hand_obj_dist",
        "obj_goal_dist",
        "obj_lift",
        "obj_up_once",
        "obj_pos",
        "hand_pos",
        "proprio",
    )
    return [
        {"step": step, **{key: _json_value(info[key]) for key in trace_keys if key in info}}
        for step, info in enumerate(infos, start=1)
    ]


def _initialize_planner(planning_cfg, output_dir):
    planning_data = OmegaConf.to_container(planning_cfg.model_kwargs.data, resolve=True)
    data_aug = OmegaConf.to_container(planning_cfg.model_kwargs.get("data_aug", {}), resolve=True)
    planning_cfg.frameskip = int(planning_data["custom"]["frameskip"])
    planning_cfg.task_specification.goal_source = "imagine"
    planning_cfg.task_specification.multitask = False
    planning_cfg.meta.seed = int(planning_cfg.meta.get("seed", 0))
    planning_cfg.work_dir = output_dir / "path_planning"
    planning_cfg.work_dir.mkdir(parents=True, exist_ok=True)
    planning_cfg.rank = 0
    planning_cfg.world_size = 1
    planning_cfg.device = "cuda:0" if torch.cuda.is_available() else "cpu"
    planning_cfg.local_seed = int(planning_cfg.meta.seed)
    planning_cfg = parse_cfg(planning_cfg)

    dataset, preprocessor = make_datasets(planning_data, data_aug, world_size=1, rank=0)
    module_name = planning_cfg.model_kwargs.module_name
    if importlib.util.find_spec(module_name) is None:
        raise ModuleNotFoundError(f"World-model module {module_name!r} was not found")
    model = importlib.import_module(module_name).init_module(
        folder=planning_cfg.get("checkpoint_folder", planning_cfg.folder),
        checkpoint=planning_cfg.model_kwargs.get("checkpoint"),
        model_kwargs=planning_cfg.model_kwargs.get("pretrain_kwargs", {}),
        wrapper_kwargs=planning_cfg.model_kwargs.get("wrapper_kwargs", {}),
        cfgs_data=planning_data,
        device=planning_cfg.device,
        action_dim=dataset.action_dim,
        proprio_dim=dataset.proprio_dim,
        preprocessor=preprocessor,
    )
    planning_cfg.num_active_gpus = 1
    planning_cfg.active_ranks = [0]
    env = make_env(planning_cfg)
    agent = GC_Agent(planning_cfg, model, dset=dataset, preprocessor=preprocessor)
    return planning_cfg, env, agent, PlanEvaluator(planning_cfg, agent)


def _save_path_metrics(output_dir, results):
    with (output_dir / "path_metrics.csv").open("w", newline="") as metrics_file:
        fieldnames = (
            "episode",
            "trajectory_index",
            "success",
            "reward",
            "success_distance",
            "end_distance",
            "state_distance",
            "path_following_seconds",
            "planning_calls",
            "steps",
        )
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(
            {
                key: result[key]
                for key in fieldnames
            }
            for result in results
        )


def main(args_eval, resume_preempt=False):
    wrapper_cfg = OmegaConf.create(expand_env_vars(args_eval))
    if "generation_config" not in wrapper_cfg or "planning_config" not in wrapper_cfg:
        raise ValueError("Path-planning eval requires generation_config and planning_config file paths")
    generation_cfg = _load_config(wrapper_cfg.generation_config)
    for overlay in wrapper_cfg.get("generation_overlays", None) or []:
        generation_cfg = OmegaConf.merge(generation_cfg, _load_config(overlay))
    planning_cfg = _load_config(wrapper_cfg.planning_config)
    goal_source = str(wrapper_cfg.get("goal_source", "generated"))
    profile_name = wrapper_cfg.get("video_model_profile")
    if profile_name is not None:
        profiles = generation_cfg.video_generation.model.get("profiles", {})
        if profile_name not in profiles:
            raise ValueError(
                f"Unknown video model profile {profile_name!r}; available profiles: {', '.join(profiles)}"
            )
        generation_cfg.video_generation.model.profile = profile_name
    subtask = wrapper_cfg.get("video_subtask")
    if subtask is not None:
        generation_cfg.task_specification.env.subtask = subtask
        planning_cfg.task_specification.env.subtask = subtask
    _validate_configs(generation_cfg, planning_cfg)
    if not torch.cuda.is_available():
        raise RuntimeError("Generated-goal RoboCasa path planning requires CUDA for the current GC_Agent")
    wrapper_meta = wrapper_cfg.get("meta", {})
    generation_cfg.meta.seed = int(wrapper_meta.get("seed", generation_cfg.meta.get("seed", 0)))
    generation_cfg.meta.eval_episodes = int(
        wrapper_meta.get("eval_episodes", generation_cfg.meta.get("eval_episodes", 1))
    )
    start_episode = int(wrapper_meta.get("eval_start_episode", 0))
    if start_episode < 0:
        raise ValueError(f"meta.eval_start_episode must be >= 0, got {start_episode}")
    generation_cfg.task_specification.goal_source = "dset"
    generation_cfg.task_specification.multitask = False
    # Decode-each-iteration is visualization-only and expensive; keep off for paper / look-ahead evals.
    if "planner" not in planning_cfg:
        planning_cfg.planner = OmegaConf.create({})
    planning_cfg.planner.decode_each_iteration = False

    output_folder = wrapper_cfg.get("folder", generation_cfg.get("folder"))
    generation_model = OmegaConf.to_container(generation_cfg.video_generation.model, resolve=True)
    run_name = "expert_goal" if goal_source == "expert" else model_output_name(generation_model)
    output_dir = create_unique_run_dir(Path(output_folder) / run_name)
    attach_run_log(output_dir)
    for name, config in (
        ("wrapper_config", wrapper_cfg),
        ("generation_config", generation_cfg),
        ("planning_config", planning_cfg),
    ):
        with (output_dir / f"{name}.yaml").open("w") as config_file:
            OmegaConf.save(config, config_file)

    generation_data = OmegaConf.to_container(generation_cfg.model_kwargs.data, resolve=True)
    generation_aug = OmegaConf.to_container(generation_cfg.model_kwargs.get("data_aug", {}), resolve=True)
    generation_dataset, generation_preprocessor = make_datasets(
        generation_data,
        generation_aug,
        world_size=1,
        rank=0,
        filter_first_episodes=int(generation_cfg.comparison.get("filter_first_episodes", 100)),
    )
    model_config = resolve_model_config(OmegaConf.to_container(generation_cfg.video_generation.model, resolve=True))
    prompt_config = OmegaConf.to_container(generation_cfg.video_generation.prompt, resolve=True)
    generator = maybe_wrap_with_cache(
        create_generator(model_config),
        model_config,
        OmegaConf.to_container(generation_cfg.video_generation.get("cache", {}), resolve=True),
    )
    metric_device = model_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    lpips_metric = _initialize_lpips(generation_cfg.comparison.metrics.get("lpips", False), metric_device)
    vjepa2_metric = create_vjepa2_embedding_metric(
        OmegaConf.to_container(generation_cfg.comparison.metrics.vjepa2_embedding, resolve=True)
    )
    generation_cfg.run_output_dir = str(output_dir)
    planning_cfg, planning_env, agent, evaluator = _initialize_planner(planning_cfg, output_dir)
    try:
        generation_env = make_env(generation_cfg)
    except Exception:
        close = getattr(planning_env, "close", None)
        if close is not None:
            close()
        raise
    path_results = []
    current = {"episode": 0}
    rng = np.random.default_rng(int(generation_cfg.meta.get("seed", 0)))

    generated_goal_config = resolve_generated_goal_config(
        OmegaConf.to_container(wrapper_cfg.get("generated_goal", {}), resolve=True)
    )

    def follow_path(
        *,
        initial_state,
        episode_info,
        generated_goal_frame,
        episode_seed,
        trajectory_index,
        generated_frames=None,
        generated_goal_config=None,
    ):
        if isinstance(initial_state, torch.Tensor):
            initial_state = initial_state.detach().cpu().numpy()
        frames = generated_frames if generated_frames is not None else [generated_goal_frame]
        goal_cfg = resolve_generated_goal_config(generated_goal_config)
        evaluator.probe_dir = (
            Path(output_dir) / f"episode_{current['episode']:04d}" / "gripper_probe"
            if goal_cfg.get("gripper_probe")
            else None
        )
        path_start = time.perf_counter()
        rollout = evaluator.eval(
            planning_cfg,
            agent,
            planning_env,
            ep=current["episode"],
            episode_override={
                "initial_state": initial_state,
                "env_info": episode_info,
                "generated_goal_frame": generated_goal_frame,
                "generated_goal_frames": frames,
                "generated_goal": goal_cfg,
                "seed": episode_seed,
            },
            return_episode_data=True,
        )
        path_seconds = time.perf_counter() - path_start
        metric_values = rollout["metrics"]
        actions = [
            action.detach().cpu().numpy() if isinstance(action, torch.Tensor) else np.asarray(action)
            for action in rollout["actions"]
        ]
        actions = np.concatenate(actions, axis=0) if actions else np.empty((0, planning_env.action_dim), dtype=np.float32)
        robot_frames = []
        for observation in rollout["observations"]:
            visual = observation["visual"]
            frame = visual[-3:] if planning_cfg.task_specification.obs_concat_channels else visual[-1]
            robot_frames.append(to_rgb_image(frame))
        metrics = {
            "success": float(metric_values[1]),
            "reward": float(metric_values[2]),
            "success_distance": float(metric_values[3]),
            "end_distance": float(metric_values[4]),
            "state_distance": float(metric_values[8]),
            "path_following_seconds": float(path_seconds),
            "planning_calls": len(rollout["actions"]),
            "steps": len(rollout["infos"]),
            "trajectory_index": int(trajectory_index),
        }
        trace = _step_trace(rollout["infos"])
        schedule_meta = rollout.get("generated_goal_schedule")
        path_result = {
            "episode": current["episode"],
            "trajectory_index": int(trajectory_index),
            **metrics,
        }
        path_results.append(path_result)
        return {
            "frames": robot_frames,
            "actions": actions,
            "metrics": metrics,
            "trace": trace,
            "generated_goal_schedule": schedule_meta,
            "frame_distances": rollout.get("frame_distances"),
        }

    num_episodes = int(generation_cfg.meta.eval_episodes)
    sample_slice = bool(generation_cfg.task_specification.env.get("sample_subtask_slice", True))
    env_subtask = generation_cfg.task_specification.env.get("subtask")
    for _ in range(start_episode):
        _sample_robocasa_trajectory(
            generation_dataset,
            rng,
            env_subtask if sample_slice else None,
            int(generation_cfg.comparison.get("sample_attempts", 100)),
        )

    def run_episode(episode):
        current["episode"] = episode
        episode_result = compare_episode(
            cfg=generation_cfg,
            episode=episode,
            dataset=generation_dataset,
            preprocessor=generation_preprocessor,
            env=generation_env,
            generator=generator,
            model_config=model_config,
            prompt_config=prompt_config,
            rng=rng,
            output_dir=output_dir,
            lpips_metric=lpips_metric,
            vjepa2_metric=vjepa2_metric,
            metric_device=metric_device,
            path_follow_callback=follow_path,
            generated_goal_config=generated_goal_config,
            goal_source=goal_source,
        )
        log.info(
            "Episode %d/%d trajectory=%d path_success=%s path_end_distance=%.4f cache_hit=%s",
            episode + 1,
            start_episode + num_episodes,
            episode_result["trajectory_index"],
            bool(episode_result["path_following_success"]),
            episode_result["path_following_end_distance"],
            episode_result["generation_cache_hit"],
        )
        return episode_result

    def save_progress(results):
        _save_results(output_dir, results)
        done = {result["episode"] for result in results}
        _save_path_metrics(output_dir, [row for row in path_results if row["episode"] in done])

    try:
        results, failures = run_episodes(
            num_episodes=num_episodes,
            run_episode=run_episode,
            output_dir=output_dir,
            save_progress=save_progress,
            continue_on_error=bool(generation_cfg.comparison.get("continue_on_error", True)),
            max_consecutive_failures=int(generation_cfg.comparison.get("max_consecutive_failures", 3)),
            start_episode=start_episode,
        )
    finally:
        for env in (generation_env, planning_env):
            close = getattr(env, "close", None)
            if close is not None:
                close()

    log.info(
        "Saved video-generation path-planning comparison to %s (%d ok, %d failed)",
        output_dir,
        len(results),
        len(failures),
    )
    if not results:
        raise RuntimeError(f"All {num_episodes} episodes failed; see {output_dir}/failures.json")
    return results
