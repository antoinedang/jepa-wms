"""Episode sampling, video alignment, and artifacts for comparison evals."""

import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from evals.video_generation.prompts import build_task_prompt


def create_unique_run_dir(base_dir):
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    run_dir = base_dir / f"run_{timestamp}"
    collision = 0
    while True:
        try:
            run_dir.mkdir()
        except FileExistsError:
            collision += 1
            run_dir = base_dir / f"run_{timestamp}_{collision}"
        else:
            return run_dir


class _TeeStream:
    """Mirror writes to the original stream and a run log file (line-buffered)."""

    def __init__(self, primary, log_file):
        self._primary = primary
        self._log_file = log_file

    def write(self, data):
        self._primary.write(data)
        self._log_file.write(data)
        self.flush()
        return len(data)

    def flush(self):
        self._primary.flush()
        self._log_file.flush()

    def isatty(self):
        return bool(getattr(self._primary, "isatty", lambda: False)())

    def fileno(self):
        return self._primary.fileno()

    @property
    def encoding(self):
        return getattr(self._primary, "encoding", "utf-8")


def attach_run_log(run_dir, filename="run.log"):
    """Tee stdout/stderr into the run directory so logs survive an SSH drop.

    `evals.main` configures logging to the console streams, so teeing those
    captures both `logging` output and plain `print` without duplicating lines.
    """
    run_dir = Path(run_dir)
    log_path = run_dir / filename
    if isinstance(sys.stdout, _TeeStream) and isinstance(sys.stderr, _TeeStream):
        # Already attached in this process (e.g. nested call); keep the existing tee.
        logging.getLogger(__name__).info("Run log already attached (%s)", log_path)
        return log_path

    # line_buffering=True so a dead SSH session still leaves recent lines on disk
    log_file = log_path.open("a", encoding="utf-8", buffering=1)
    log_file.write(f"=== run log attached {datetime.now(timezone.utc).isoformat()} ===\n")
    log_file.flush()

    if not isinstance(sys.stdout, _TeeStream):
        sys.stdout = _TeeStream(sys.stdout, log_file)
    if not isinstance(sys.stderr, _TeeStream):
        sys.stderr = _TeeStream(sys.stderr, log_file)

    logging.getLogger(__name__).info("Writing run log to %s", log_path)
    return log_path


def run_episodes(
    *,
    num_episodes,
    run_episode,
    output_dir,
    save_progress,
    continue_on_error=True,
    max_consecutive_failures=3,
):
    """Run episodes, persisting progress after each one.

    A failing episode is recorded in `failures.json` (traceback under its
    episode dir) and skipped, so one bad episode does not discard the rest.
    Repeated consecutive failures usually mean a broken model/runtime (OOM,
    missing weights), so the run stops early instead of burning GPU time.
    """
    import traceback

    output_dir = Path(output_dir)
    logger = logging.getLogger(__name__)
    results, failures = [], []
    consecutive = 0
    for episode in range(int(num_episodes)):
        try:
            result = run_episode(episode)
        except Exception as error:
            if not continue_on_error:
                raise
            consecutive += 1
            trace = traceback.format_exc()
            episode_dir = output_dir / f"episode_{episode:04d}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            (episode_dir / "error.txt").write_text(trace)
            failures.append({"episode": episode, "error": f"{type(error).__name__}: {error}"})
            logger.error("Episode %d/%d FAILED (%s); continuing", episode + 1, num_episodes, error)
            logger.error("%s", trace)
            _empty_cuda_cache()
        else:
            consecutive = 0
            results.append(result)
        save_progress(results)
        with (output_dir / "failures.json").open("w") as handle:
            json.dump(failures, handle, indent=2)
        if consecutive >= int(max_consecutive_failures):
            raise RuntimeError(
                f"Aborting after {consecutive} consecutive episode failures; "
                f"{len(results)} successful episodes saved in {output_dir}"
            )
    return results, failures


def _empty_cuda_cache():
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def model_output_name(model_config):
    """Return a filesystem-safe name for a configured video model."""
    model_name = model_config.get("profile") or model_config.get("model_id")
    if not model_name:
        raise ValueError("Video-generation model config must define profile or model_id")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_name).strip("/"))


def to_rgb_image(frame):
    if isinstance(frame, torch.Tensor):
        frame = frame.detach().cpu().numpy()
    frame = np.asarray(frame)
    if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
        frame = np.moveaxis(frame, 0, -1)
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(frame[..., :3]).convert("RGB"))


def _reference_frames(observations, preprocessor):
    visual = observations["visual"]
    if not isinstance(visual, torch.Tensor):
        visual = torch.as_tensor(visual)
    visual = preprocessor.inverse_transform(visual).clamp(0.0, 1.0)
    visual = (visual * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    return [to_rgb_image(frame) for frame in visual]


def _resample_frames(frames, count, size):
    indexes = np.linspace(0, len(frames) - 1, num=count).round().astype(int)
    return [
        np.asarray(Image.fromarray(frames[index]).resize(size, Image.Resampling.BICUBIC).convert("RGB"))
        for index in indexes
    ]


def _save_video(frames, path, fps):
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)


def _frame_metrics(reference, generated):
    reference = reference.astype(np.float32) / 255.0
    generated = generated.astype(np.float32) / 255.0
    mse = float(np.mean(np.square(reference - generated)))
    psnr = 100.0 if mse == 0 else float(-10.0 * np.log10(mse))
    return mse, psnr


def select_generated_goal_frame(generated_frames, look_ahead=-1):
    """Choose the generated image that the path planner should target first."""
    from evals.video_generation.goal_schedule import select_generated_goal_frame as _select

    frame, _index = _select(generated_frames, look_ahead=look_ahead)
    return frame


def _sample_robocasa_trajectory(dataset, rng, subtask, max_attempts, used=None):
    failures = []
    for _ in range(max_attempts):
        trajectory_index = int(rng.integers(len(dataset)))
        if used is not None:
            if len(used) >= len(dataset):
                raise RuntimeError(f"All {len(dataset)} demonstrations were already used in this run")
            if trajectory_index in used:
                continue
            used.add(trajectory_index)
        try:
            observations, _, states, _, episode_info = dataset.__getitem__(trajectory_index, subtask=subtask)
        except (ValueError, KeyError, IndexError) as error:
            failures.append(str(error))
            continue
        if states is None or len(states) == 0:
            raise ValueError(f"RoboCasa trajectory {trajectory_index} has no simulator states")
        if len(observations["visual"]) == 0:
            raise ValueError(f"RoboCasa trajectory {trajectory_index} has no visual frames")
        return trajectory_index, observations, states, episode_info
    details = failures[-1] if failures else "no trajectories were available"
    raise RuntimeError(f"Could not sample subtask '{subtask}' after {max_attempts} attempts: {details}")


def episode_scene_fields(episode_info, prompt_config):
    """Prompt fields describing the objects actually rendered in this episode.

    Names come from the loaded meshes, never from `ep_meta` labels (see scene_description).
    Raises instead of falling back to a generic name so a mislabeled scene cannot slip through.
    """
    from evals.video_generation.scene_description import describe_episode_objects

    ep_meta = episode_info.get("ep_meta", {}) if isinstance(episode_info, dict) else {}
    objects = describe_episode_objects(ep_meta)
    target = objects.get("obj")
    if target is None:
        raise ValueError("Episode metadata has no target object 'obj'; cannot name it in the prompt")
    aliases = prompt_config.get("object_aliases", {}) or {}
    distractors = [aliases.get(o.category, o.phrase) for name, o in objects.items() if name != "obj"]
    if not target.label_matches_mesh:
        logging.getLogger(__name__).warning(
            "Dataset labels the target object %r but the scene loads a %r mesh (%s); using the mesh name",
            target.label,
            target.category,
            target.mjcf_path,
        )
    return {
        "object_description": aliases.get(target.category, target.phrase),
        "object_category": target.category,
        "object_label_in_dataset": target.label,
        "distractor_description": (
            prompt_config.get("list_separator", ", ").join(distractors)
            if distractors
            else prompt_config.get("no_distractors", "no other objects")
        ),
        "distractor_categories": [o.category for name, o in objects.items() if name != "obj"],
    }


def _robocasa_wrapper(env):
    current = env
    while current is not None and not hasattr(type(current), "replay_frames"):
        current = getattr(current, "env", None)
    if current is None:
        raise TypeError("Replay rendering needs the RoboCasa environment wrapper")
    return current


def compare_episode(
    *,
    cfg,
    episode,
    dataset,
    preprocessor,
    env,
    generator,
    model_config,
    prompt_config,
    rng,
    output_dir,
    lpips_metric=None,
    vjepa2_metric=None,
    metric_device="cpu",
    path_follow_callback=None,
    generated_goal_config=None,
    used_trajectories=None,
    goal_source="generated",
):
    """goal_source="expert" skips the video model and plans toward the demo's own frames, giving an
    expert-goal baseline on exactly the episodes the generated-goal arms sample."""
    if goal_source not in ("generated", "expert"):
        raise ValueError(f"Unknown goal_source {goal_source!r}; expected 'generated' or 'expert'")
    env_subtask = cfg.task_specification.env.get("subtask")
    sample_slice = bool(cfg.task_specification.env.get("sample_subtask_slice", True))
    trajectory_index, observations, states, episode_info = _sample_robocasa_trajectory(
        dataset,
        rng,
        env_subtask if sample_slice else None,
        int(cfg.comparison.get("sample_attempts", 100)),
        used=used_trajectories,
    )
    episode_seed = int(cfg.meta.seed + episode)
    initial_state = states[0]
    if isinstance(initial_state, torch.Tensor):
        initial_state = initial_state.detach().cpu().numpy()
    sim_obs, _ = env.prepare(episode_seed, initial_state, env_info=episode_info)
    if not isinstance(sim_obs, torch.Tensor) or sim_obs.ndim != 4:
        raise ValueError("Simulator prepare() must return a uint8 [T,C,H,W] pixel observation")
    simulator_image = to_rgb_image(sim_obs[-1])

    # Optional higher-resolution render of the same camera for the video model; the planner,
    # metrics and aligned videos stay at the simulator's img_size.
    conditioning_size = cfg.comparison.get("conditioning_size")
    conditioning_image = simulator_image
    if conditioning_size:
        conditioning_image = _robocasa_wrapper(env).render_camera(int(conditioning_size), int(conditioning_size))

    reference_source = str(cfg.comparison.get("reference_source", "dataset"))
    if reference_source == "replay":
        state_array = states.detach().cpu().numpy() if isinstance(states, torch.Tensor) else np.asarray(states)
        height, width = simulator_image.shape[:2]
        reference = _robocasa_wrapper(env).replay_frames(
            state_array, height, width, num_frames=cfg.comparison.get("reference_frames", 64)
        )
    elif reference_source == "dataset":
        reference = _reference_frames(observations, preprocessor)
    else:
        raise ValueError(f"Unknown comparison.reference_source: {reference_source}")
    reference[0] = simulator_image

    prompt_config = dict(prompt_config)
    scene_fields = episode_scene_fields(episode_info, prompt_config)
    prompt_config.update({k: v for k, v in scene_fields.items() if isinstance(v, str)})
    prompt_subtask = env_subtask or prompt_config.get("subtask", "reach-pick-place")
    prompt = build_task_prompt(prompt_config, cfg.task_specification.task, prompt_subtask)
    if scene_fields["object_description"] not in prompt:
        raise ValueError(f"Prompt does not name the target object {scene_fields['object_description']!r}: {prompt}")
    if goal_source == "expert":
        generated, generation_seconds, cache_hit = list(reference), 0.0, False
    else:
        generation_start = perf_counter()
        generated = generator.generate(Image.fromarray(conditioning_image), prompt, seed=episode_seed)
        generation_seconds = perf_counter() - generation_start
        cache_hit = bool(getattr(generator, "last_cache_hit", False))
        if getattr(generator, "last_generation_seconds", None) is not None:
            generation_seconds = float(generator.last_generation_seconds)
    generated_native = [to_rgb_image(frame) for frame in generated]

    num_frames = min(len(reference), len(generated_native))
    if num_frames < 2:
        raise ValueError("Expert and generated trajectories must each contain at least two frames")
    output_size = tuple(int(value) for value in cfg.comparison.output_size)
    aligned_reference = _resample_frames(reference, num_frames, output_size)
    aligned_generated = _resample_frames(generated_native, num_frames, output_size)

    episode_dir = Path(output_dir) / f"episode_{episode:04d}"
    episode_dir.mkdir(parents=True, exist_ok=True)
    fps = int(cfg.comparison.fps)
    Image.fromarray(conditioning_image).save(episode_dir / "conditioning.png")
    _save_video(generated_native, episode_dir / "generated_raw.mp4", fps)
    _save_video(aligned_reference, episode_dir / "expert.mp4", fps)
    _save_video(aligned_generated, episode_dir / "generated.mp4", fps)
    paired_frames = [
        np.concatenate((reference_frame, generated_frame), axis=1)
        for reference_frame, generated_frame in zip(aligned_reference, aligned_generated)
    ]
    _save_video(paired_frames, episode_dir / "side_by_side.mp4", fps)

    frame_mse_psnr = [_frame_metrics(ref, gen) for ref, gen in zip(aligned_reference, aligned_generated)]
    episode_result = {
        "episode": episode,
        "trajectory_index": trajectory_index,
        "seed": episode_seed,
        "prompt": prompt,
        "object_category": scene_fields["object_category"],
        "object_label_in_dataset": scene_fields["object_label_in_dataset"],
        "distractor_categories": scene_fields["distractor_categories"],
        "dataset_instruction": (episode_info.get("ep_meta") or {}).get("lang"),
        "prompt_conditioned": model_config["family"] != "svd_i2v",
        "model_id": model_config["model_id"],
        "model_family": model_config["family"],
        "generation_seconds": generation_seconds,
        "generation_cache_hit": cache_hit,
        "generation_cache_path": None if goal_source == "expert" else getattr(generator, "last_cache_path", None),
        "goal_source": goal_source,
        "conditioning_shape": list(conditioning_image.shape),
        "conditioning_dtype": str(conditioning_image.dtype),
        "generated_raw_frames": len(generated_native),
        "generated_raw_frame_shape": list(generated_native[0].shape),
        "generated_raw_dtype": str(generated_native[0].dtype),
        "generated_raw_min": int(min(frame.min() for frame in generated_native)),
        "generated_raw_max": int(max(frame.max() for frame in generated_native)),
        "aligned_frames": num_frames,
        "mean_pixel_mse": float(np.mean([item[0] for item in frame_mse_psnr])),
        "mean_psnr_db": float(np.mean([item[1] for item in frame_mse_psnr])),
        "endpoint_psnr_db": frame_mse_psnr[-1][1],
    }
    if path_follow_callback is not None:
        from evals.video_generation.goal_schedule import (
            resolve_generated_goal_config,
            select_generated_goal_frame as select_goal_with_index,
        )

        goal_cfg = resolve_generated_goal_config(generated_goal_config)
        generated_goal_frame, initial_goal_index = select_goal_with_index(
            generated_native,
            look_ahead=goal_cfg["look_ahead"],
        )
        Image.fromarray(generated_goal_frame).save(episode_dir / "generated_goal.png")
        path_result = path_follow_callback(
            initial_state=states[0],
            episode_info=episode_info,
            generated_goal_frame=generated_goal_frame,
            generated_frames=generated_native,
            generated_goal_config=goal_cfg,
            episode_seed=episode_seed,
            trajectory_index=trajectory_index,
        )
        path_frames = [to_rgb_image(frame) for frame in path_result["frames"]]
        if not path_frames:
            raise ValueError("Path-following evaluation returned no rendered frames")
        aligned_path = _resample_frames(path_frames, num_frames, output_size)
        _save_video(path_frames, episode_dir / "robot_path_following.mp4", fps)
        three_way_frames = [
            np.concatenate((reference_frame, generated_frame, path_frame), axis=1)
            for reference_frame, generated_frame, path_frame in zip(
                aligned_reference,
                aligned_generated,
                aligned_path,
            )
        ]
        _save_video(three_way_frames, episode_dir / "side_by_side_with_path_following.mp4", fps)
        # 2x2: expert, generated, current target frame, robot.
        goal_trace = (path_result.get("generated_goal_schedule") or {}).get("goal_trace") or []
        grid_frames = []
        for step, path_frame in enumerate(path_frames):
            goal = initial_goal_index
            for entry in goal_trace:
                if entry["step"] <= step:
                    goal = entry["goal_idx"]
            size = (path_frame.shape[1], path_frame.shape[0])
            frac = 0 if len(path_frames) < 2 else step / (len(path_frames) - 1)
            expert_panel = np.asarray(
                Image.fromarray(reference[round(frac * (len(reference) - 1))]).resize(size)
            )
            generated_panel = np.asarray(
                Image.fromarray(to_rgb_image(generated_native[round(frac * (len(generated_native) - 1))])).resize(size)
            )
            target = np.asarray(
                Image.fromarray(to_rgb_image(generated_native[min(goal, len(generated_native) - 1)])).resize(size)
            )
            top = np.concatenate((expert_panel, generated_panel), axis=1)
            bottom = np.concatenate((target, path_frame), axis=1)
            grid_frames.append(np.concatenate((top, bottom), axis=0))
        _save_video(grid_frames, episode_dir / "robot_with_target.mp4", fps)

        actions = np.asarray(path_result["actions"], dtype=np.float32)
        np.save(episode_dir / "path_actions.npy", actions)
        schedule_meta = path_result.get("generated_goal_schedule") or {}
        path_metadata = {
            **path_result["metrics"],
            "rendered_frames": len(path_frames),
            "action_shape": list(actions.shape),
            "goal_frame_index": int(schedule_meta.get("final_goal_idx", initial_goal_index)),
            "initial_goal_frame_index": int(initial_goal_index),
            "goal_frame_strategy": "look_ahead",
            "generated_goal": goal_cfg,
            "generated_goal_schedule": schedule_meta,
            "step_trace": path_result["trace"],
        }
        if path_result.get("frame_distances") is not None:
            path_metadata["frame_distances"] = path_result["frame_distances"]
        with (episode_dir / "path_following.json").open("w") as path_file:
            json.dump(path_metadata, path_file, indent=2)
        episode_result.update(
            {
                "path_following_success": path_metadata["success"],
                "path_following_reward": path_metadata["reward"],
                "path_following_success_distance": path_metadata["success_distance"],
                "path_following_end_distance": path_metadata["end_distance"],
                "path_following_seconds": path_metadata["path_following_seconds"],
                "path_following_planning_calls": path_metadata["planning_calls"],
                "path_following_steps": path_metadata["steps"],
            }
        )

    if lpips_metric is not None:
        distances = []
        with torch.inference_mode():
            for ref, gen in zip(aligned_reference, aligned_generated):
                ref_tensor = torch.from_numpy(ref).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0
                gen_tensor = torch.from_numpy(gen).permute(2, 0, 1).float().unsqueeze(0) / 127.5 - 1.0
                distances.append(float(lpips_metric(ref_tensor.to(metric_device), gen_tensor.to(metric_device)).item()))
        episode_result["mean_lpips"] = float(np.mean(distances))
    if vjepa2_metric is not None:
        # Clip-level distance on duration-matched frames (legacy / coarse screen).
        episode_result["vjepa2_video_embedding_cosine_distance"] = vjepa2_metric.distance(
            aligned_reference, aligned_generated
        )
        # Primary prompt-ablation metric: per-frame V-JEPA embeddings + DTW, so
        # speed / phase offsets do not dominate. Uses native-length streams.
        alignment = str(getattr(vjepa2_metric, "config", {}).get("alignment", "dtw")).lower()
        if alignment in {"dtw", "both", "true", "1"}:
            episode_result["vjepa2_dtw_cosine_distance"] = vjepa2_metric.dtw_distance(
                reference, generated_native
            )

    with (episode_dir / "metadata.json").open("w") as metadata_file:
        json.dump(episode_result, metadata_file, indent=2)
    return episode_result