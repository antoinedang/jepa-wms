import numpy as np
import torch

from evals.video_generation.generator import _to_pil_frames
from evals.video_generation.prompts import build_task_prompt
from evals.video_generation_compare.comparison import (
    _frame_metrics,
    _resample_frames,
    create_unique_run_dir,
    model_output_name,
)
from evals.video_generation_compare.metrics import VJEPA2VideoEmbeddingMetric


def test_prompt_renders_task_and_subtask_descriptions():
    prompt = build_task_prompt(
        {
            "prompt_template": "{robot_description}: {task_description}; {subtask_description}",
            "robot_description": "robot arm",
            "object_description": "red mug",
            "task_descriptions": {"robocasa-PnPCounterTop": "move the {object_description}"},
            "subtask_descriptions": {"place": "set the {object_description} on the target"},
        },
        "robocasa-PnPCounterTop",
        "place",
    )

    assert prompt == "robot arm: move the red mug; set the red mug on the target"


def test_video_output_conversion_accepts_batched_rgb_arrays():
    video = np.zeros((1, 3, 8, 10, 3), dtype=np.uint8)

    frames = _to_pil_frames(video)

    assert len(frames) == 3
    assert all(frame.size == (10, 8) for frame in frames)


def test_frame_alignment_resamples_to_requested_count_and_size():
    frames = [np.full((8, 10, 3), value, dtype=np.uint8) for value in (0, 100, 200)]

    aligned = _resample_frames(frames, count=5, size=(6, 4))

    assert len(aligned) == 5
    assert all(frame.shape == (4, 6, 3) for frame in aligned)


def test_identical_frames_have_finite_psnr():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)

    mse, psnr = _frame_metrics(frame, frame)

    assert mse == 0.0
    assert np.isfinite(psnr)


def test_each_eval_gets_a_new_run_directory(tmp_path):
    base_dir = tmp_path / "experiment"

    first_run = create_unique_run_dir(base_dir)
    second_run = create_unique_run_dir(base_dir)

    assert first_run != second_run
    assert first_run.is_dir()
    assert second_run.is_dir()


def test_model_output_directory_uses_profile_or_safe_model_id():
    assert model_output_name({"profile": "wan22_ti2v_5b"}) == "wan22_ti2v_5b"
    assert model_output_name({"model_id": "org/model-name"}) == "org_model-name"


def test_vjepa2_video_metric_distinguishes_different_clip_embeddings():
    class MeanColorEncoder(torch.nn.Module):
        def forward(self, video):
            return video.mean(dim=(2, 3, 4)).unsqueeze(1)

    metric = VJEPA2VideoEmbeddingMetric(
        MeanColorEncoder(),
        {"num_frames": 2, "image_size": 4, "mean": [0.0] * 3, "std": [1.0] * 3},
        device="cpu",
    )
    expert = [np.full((4, 4, 3), [255, 0, 0], dtype=np.uint8) for _ in range(2)]
    generated = [np.full((4, 4, 3), [0, 0, 255], dtype=np.uint8) for _ in range(2)]

    assert metric.distance(expert, expert) < 1e-6
    assert metric.distance(expert, generated) > 0.9
