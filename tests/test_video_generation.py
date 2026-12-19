import numpy as np
import torch

from evals.video_generation.generator import _to_pil_frames
from evals.video_generation.prompts import build_task_prompt
from evals.video_generation_compare.comparison import (
    _frame_metrics,
    _resample_frames,
    attach_run_log,
    create_unique_run_dir,
    model_output_name,
)
from evals.video_generation_compare.metrics import (
    VJEPA2VideoEmbeddingMetric,
    dtw_normalized_cosine_distance,
)
from src.utils.yaml_utils import load_omegaconf_with_base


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


def test_prompt_overlay_yaml_merges_base_config():
    cfg = load_omegaconf_with_base("configs/video_generation/prompts/robocasa_pnp_outcome.yaml")
    assert cfg.eval_name == "video_generation_compare"
    assert "final object pose" in cfg.video_generation.prompt.prompt_template
    assert "wan22_ti2v_5b" in cfg.video_generation.model.profiles
    prompt = build_task_prompt(
        cfg.video_generation.prompt,
        "robocasa-PnPCounterTop",
        "place",
    )
    assert "resting stably" in prompt


def test_negative_heavy_overrides_profile_sampling_knobs():
    """Prompt ablations must be able to replace profile negative_prompt / guidance."""
    from omegaconf import OmegaConf

    from evals.video_generation.generator import resolve_model_config

    base = load_omegaconf_with_base("configs/video_generation/robocasa_pnp.yaml")
    overlay = load_omegaconf_with_base(
        "configs/video_generation/prompts/robocasa_pnp_negative_heavy.yaml"
    )
    base_resolved = resolve_model_config(
        OmegaConf.to_container(base.video_generation.model, resolve=True)
    )
    overlay_resolved = resolve_model_config(
        OmegaConf.to_container(overlay.video_generation.model, resolve=True)
    )
    assert float(overlay_resolved["guidance_scale"]) == 6.0
    assert "floating unsupported objects" in overlay_resolved["negative_prompt"]
    assert "duplicated grippers" in overlay_resolved["negative_prompt"]
    # Positive template stays clean (no stuffed "Avoid these failure modes").
    assert "Avoid these failure modes" not in overlay.video_generation.prompt.prompt_template
    # Overlay negative must differ from the stock profile string.
    assert overlay_resolved["negative_prompt"] != base_resolved["negative_prompt"]
    # Profile identity still selected.
    assert overlay.video_generation.model.profile == "wan22_ti2v_5b"
    assert overlay_resolved["model_id"] == base_resolved["model_id"]


def test_sota_model_profiles_and_prompt_overlays_exist():
    cfg = load_omegaconf_with_base("configs/video_generation/robocasa_pnp.yaml")
    profiles = set(cfg.video_generation.model.profiles.keys())
    for name in (
        "wan22_ti2v_5b",
        "wan22_ti2v_5b_quality",
        "wan22_ti2v_5b_fast",
        "wan22_i2v_a14b",
        "cosmos_predict2_2b_480p",
        "cosmos_predict2_14b_480p",
        "hunyuan_i2v_720p",
        "ltx_video_098",
        "ltx_video_098_fast",
        "cogvideox_5b_i2v",
        "cogvideox15_5b_i2v",
        "skyreels_v2_i2v_14b_540p",
        "hunyuan15_i2v_480p",
        "svd",
        "kling_goapi_26",
        "wan26_kie",
        "seedance_byteplus",
    ):
        assert name in profiles
    assert cfg.video_generation.model.profiles.kling_goapi_26.backend == "api"
    assert cfg.video_generation.model.profiles.wan26_kie.family == "wan26_kie"
    assert cfg.video_generation.model.profiles.seedance_byteplus.family == "seedance_byteplus"
    for overlay in (
        "physics",
        "camera_lock",
        "spatial",
        "negative_heavy",
        "outcome",
        "contact",
        "terse",
        "default",
    ):
        prompt_cfg = load_omegaconf_with_base(
            f"configs/video_generation/prompts/robocasa_pnp_{overlay}.yaml"
        )
        assert prompt_cfg.eval_name == "video_generation_compare"
        compare_cfg = load_omegaconf_with_base(
            f"configs/video_generation/prompts/robocasa_pnp_compare_{overlay}.yaml"
        )
        assert int(compare_cfg.meta.eval_episodes) == 8


def test_create_generator_selects_api_backend():
    from evals.video_generation.api_generator import ApiImageToVideoGenerator
    from evals.video_generation.generator import create_generator

    generator = create_generator(
        {
            "backend": "api",
            "family": "seedance_byteplus",
            "api_key_env": "ARK_API_KEY",
            "model_id": "seedance-1-0-pro-250528",
        }
    )
    assert isinstance(generator, ApiImageToVideoGenerator)


def test_seedance_generate_uses_mocked_http(monkeypatch):
    from PIL import Image

    from evals.video_generation import api_generator as api_mod
    from evals.video_generation.api_generator import ApiImageToVideoGenerator

    monkeypatch.setenv("ARK_API_KEY", "test-ark-key")
    calls = {"create": 0, "poll": 0}

    def fake_http_json(method, url, headers=None, body=None, timeout=120.0):
        if method.upper() == "POST":
            calls["create"] += 1
            assert "contents/generations/tasks" in url
            assert body["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
            return {"id": "task-1"}
        calls["poll"] += 1
        return {"status": "succeeded", "content": {"video_url": "https://example.com/out.mp4"}}

    monkeypatch.setattr(api_mod, "_http_json", fake_http_json)
    monkeypatch.setattr(api_mod, "_download_bytes", lambda url: b"fake-mp4")
    monkeypatch.setattr(
        api_mod,
        "_frames_from_mp4_bytes",
        lambda blob: [Image.new("RGB", (8, 8), color=(1, 2, 3))],
    )

    frames = ApiImageToVideoGenerator(
        {"family": "seedance_byteplus", "api_key_env": "ARK_API_KEY", "duration_s": 5}
    ).generate(Image.new("RGB", (16, 16), color=(10, 20, 30)), "place the cup", seed=7)

    assert len(frames) == 1
    assert calls["create"] == 1
    assert calls["poll"] >= 1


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


def test_attach_run_log_tees_stdout(tmp_path):
    import sys

    run_dir = create_unique_run_dir(tmp_path / "logged")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    try:
        log_path = attach_run_log(run_dir)
        print("hello-from-eval")
        sys.stdout.flush()
        assert log_path.is_file()
        text = log_path.read_text(encoding="utf-8")
        assert "hello-from-eval" in text
        assert "run log attached" in text
    finally:
        sys.stdout, sys.stderr = original_stdout, original_stderr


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


def test_dtw_is_zero_for_identical_sequences_and_tolerant_of_speed_change():
    # Constant-color frame embeddings → identical sequences align with zero cost.
    expert = np.stack([np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([1.0, 1.0])])
    assert dtw_normalized_cosine_distance(expert, expert) < 1e-6

    # Same visual states held longer in generated (speed change) should still align cheaply.
    generated = np.stack(
        [
            np.array([1.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([0.0, 1.0]),
            np.array([1.0, 1.0]),
            np.array([1.0, 1.0]),
        ]
    )
    assert dtw_normalized_cosine_distance(expert, generated) < 1e-5

    unrelated = np.stack([np.array([-1.0, 0.0]), np.array([0.0, -1.0]), np.array([-1.0, -1.0])])
    assert dtw_normalized_cosine_distance(expert, unrelated) > 0.5


def test_vjepa2_dtw_distance_handles_repeated_frames_as_speed_change():
    class MeanColorEncoder(torch.nn.Module):
        def forward(self, video):
            # video: (B, C, T, H, W)
            return video.mean(dim=(2, 3, 4)).unsqueeze(1)

    metric = VJEPA2VideoEmbeddingMetric(
        MeanColorEncoder(),
        {
            "num_frames": 4,
            "generated_num_frames": 8,
            "image_size": 4,
            "mean": [0.0] * 3,
            "std": [1.0] * 3,
            "frame_embed_batch_size": 4,
        },
        device="cpu",
    )
    expert = [
        np.full((4, 4, 3), [255, 0, 0], dtype=np.uint8),
        np.full((4, 4, 3), [0, 255, 0], dtype=np.uint8),
        np.full((4, 4, 3), [0, 0, 255], dtype=np.uint8),
        np.full((4, 4, 3), [255, 255, 0], dtype=np.uint8),
    ]
    # Same color progression, each frame held twice (2x slower).
    generated = [frame for frame in expert for _ in range(2)]
    assert metric.dtw_distance(expert, expert) < 1e-5
    assert metric.dtw_distance(expert, generated) < 1e-5
