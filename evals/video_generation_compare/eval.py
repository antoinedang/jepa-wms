"""Eval-plugin entry point and run orchestration for video comparison."""

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from evals.simu_env_planning.envs.init import make_env
from evals.utils import make_datasets
from evals.video_generation.cache import maybe_wrap_with_cache
from evals.video_generation.generator import create_generator, resolve_model_config
from evals.video_generation_compare.comparison import (
    attach_run_log,
    compare_episode,
    create_unique_run_dir,
    model_output_name,
    run_episodes,
)
from evals.video_generation_compare.metrics import create_vjepa2_embedding_metric
from src.utils.yaml_utils import expand_env_vars

log = logging.getLogger(__name__)


def _initialize_lpips(enabled, device):
    if not enabled:
        return None
    import lpips

    return lpips.LPIPS(net="vgg").eval().to(device)


def _save_results(output_dir, results):
    if not results:
        return
    fieldnames = list(dict.fromkeys(key for result in results for key in result))
    with (output_dir / "metrics.csv").open("w", newline="") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "episodes": len(results),
        "mean_pixel_mse": float(np.mean([result["mean_pixel_mse"] for result in results])),
        "mean_psnr_db": float(np.mean([result["mean_psnr_db"] for result in results])),
        "mean_generation_seconds": float(np.mean([result["generation_seconds"] for result in results])),
    }
    if "mean_lpips" in results[0]:
        summary["mean_lpips"] = float(np.mean([result["mean_lpips"] for result in results]))
    metric_key = "vjepa2_video_embedding_cosine_distance"
    if metric_key in results[0]:
        summary[metric_key] = float(np.mean([result[metric_key] for result in results]))
    dtw_key = "vjepa2_dtw_cosine_distance"
    if dtw_key in results[0]:
        summary[dtw_key] = float(np.mean([result[dtw_key] for result in results]))
        # Prompt-ablation ranking key (lower is better).
        summary["prompt_ablation_score"] = summary[dtw_key]
    path_success_key = "path_following_success"
    if path_success_key in results[0]:
        summary["path_following_success_rate"] = float(np.mean([result[path_success_key] for result in results]))
        summary["mean_path_following_reward"] = float(
            np.mean([result["path_following_reward"] for result in results])
        )
        summary["mean_path_following_success_distance"] = float(
            np.mean([result["path_following_success_distance"] for result in results])
        )
        summary["mean_path_following_end_distance"] = float(
            np.mean([result["path_following_end_distance"] for result in results])
        )
        summary["mean_path_following_seconds"] = float(
            np.mean([result["path_following_seconds"] for result in results])
        )
        summary["mean_path_following_planning_calls"] = float(
            np.mean([result["path_following_planning_calls"] for result in results])
        )
        summary["mean_path_following_steps"] = float(
            np.mean([result["path_following_steps"] for result in results])
        )
    with (output_dir / "summary.json").open("w") as summary_file:
        json.dump(summary, summary_file, indent=2)


def main(args_eval, resume_preempt=False):
    args_eval = expand_env_vars(args_eval)
    cfg = OmegaConf.create(args_eval)
    model_name = model_output_name(OmegaConf.to_container(cfg.video_generation.model, resolve=True))
    output_dir = create_unique_run_dir(Path(cfg.folder) / model_name)
    cfg.run_output_dir = str(output_dir)
    attach_run_log(output_dir)
    with (output_dir / "config.yaml").open("w") as config_file:
        OmegaConf.save(cfg, config_file)

    data_cfg = OmegaConf.to_container(cfg.model_kwargs.data, resolve=True)
    data_aug_cfg = OmegaConf.to_container(cfg.model_kwargs.get("data_aug", {}), resolve=True)
    cfg.frameskip = int(data_cfg["custom"]["frameskip"])
    dataset, preprocessor = make_datasets(
        data_cfg,
        data_aug_cfg,
        world_size=1,
        rank=0,
        filter_first_episodes=int(cfg.comparison.get("filter_first_episodes", 100)),
    )

    cfg.task_specification.goal_source = "dset"
    cfg.task_specification.multitask = False
    cfg.meta.seed = int(cfg.meta.get("seed", 0))
    model_config = resolve_model_config(OmegaConf.to_container(cfg.video_generation.model, resolve=True))
    prompt_config = OmegaConf.to_container(cfg.video_generation.prompt, resolve=True)
    generator = maybe_wrap_with_cache(
        create_generator(model_config),
        model_config,
        OmegaConf.to_container(cfg.video_generation.get("cache", {}), resolve=True),
    )
    metric_device = model_config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    lpips_metric = _initialize_lpips(cfg.comparison.metrics.get("lpips", False), metric_device)
    vjepa2_metric = create_vjepa2_embedding_metric(
        OmegaConf.to_container(cfg.comparison.metrics.vjepa2_embedding, resolve=True)
    )
    env = make_env(cfg)
    rng = np.random.default_rng(cfg.meta.seed)
    num_episodes = int(cfg.meta.eval_episodes)
    used_trajectories = set() if cfg.comparison.get("unique_trajectories", False) else None

    def run_episode(episode):
        episode_result = compare_episode(
            cfg=cfg,
            episode=episode,
            dataset=dataset,
            preprocessor=preprocessor,
            env=env,
            generator=generator,
            model_config=model_config,
            prompt_config=prompt_config,
            rng=rng,
            output_dir=output_dir,
            lpips_metric=lpips_metric,
            vjepa2_metric=vjepa2_metric,
            metric_device=metric_device,
            used_trajectories=used_trajectories,
        )
        log.info(
            "Episode %d/%d trajectory=%d object=%s PSNR=%.2f dB generation=%.1fs cache_hit=%s",
            episode + 1,
            num_episodes,
            episode_result["trajectory_index"],
            episode_result["object_category"],
            episode_result["mean_psnr_db"],
            episode_result["generation_seconds"],
            episode_result["generation_cache_hit"],
        )
        return episode_result

    try:
        results, failures = run_episodes(
            num_episodes=num_episodes,
            run_episode=run_episode,
            output_dir=output_dir,
            save_progress=lambda results: _save_results(output_dir, results),
            continue_on_error=bool(cfg.comparison.get("continue_on_error", True)),
            max_consecutive_failures=int(cfg.comparison.get("max_consecutive_failures", 3)),
        )
    finally:
        close = getattr(env, "close", None)
        if close is not None:
            close()

    log.info(
        "Saved video-generation comparison to %s (%d ok, %d failed)",
        output_dir,
        len(results),
        len(failures),
    )
    if not results:
        raise RuntimeError(f"All {num_episodes} episodes failed; see {output_dir}/failures.json")
    return results