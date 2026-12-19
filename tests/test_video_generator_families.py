import sys
import types

import numpy as np
import pytest
from PIL import Image

from evals.video_generation.generator import DiffusersImageToVideoGenerator, create_generator, resolve_model_config
from src.utils.yaml_utils import load_omegaconf_with_base


def _profiles():
    cfg = load_omegaconf_with_base("configs/video_generation/robocasa_pnp.yaml")
    return cfg.video_generation.model


@pytest.mark.parametrize("profile", sorted(_profiles().profiles.keys()))
def test_every_local_profile_builds_a_generator(profile):
    from omegaconf import OmegaConf

    model = OmegaConf.to_container(_profiles(), resolve=False)
    model["profile"] = profile
    config = resolve_model_config(model)
    if config.get("backend", "diffusers") != "diffusers":
        pytest.skip("API backend")
    generator = create_generator(model)
    assert isinstance(generator, DiffusersImageToVideoGenerator)


class _RecordingPipeline:
    def __init__(self):
        self.kwargs = None
        self.scheduler = types.SimpleNamespace(config={"name": "default"})
        self.vae = types.SimpleNamespace(enable_tiling=lambda: None)

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def to(self, device):
        return self

    def enable_model_cpu_offload(self):
        pass

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return types.SimpleNamespace(frames=np.zeros((1, 3, 8, 8, 3), dtype=np.float32))


class _UniPC:
    @classmethod
    def from_config(cls, config, flow_shift):
        scheduler = cls()
        scheduler.flow_shift = flow_shift
        return scheduler


@pytest.fixture
def fake_diffusers(monkeypatch):
    module = types.ModuleType("diffusers")
    module.HunyuanVideo15ImageToVideoPipeline = _RecordingPipeline
    module.SkyReelsV2ImageToVideoPipeline = _RecordingPipeline
    module.UniPCMultistepScheduler = _UniPC
    monkeypatch.setitem(sys.modules, "diffusers", module)
    return module


def _image():
    return Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))


def test_hunyuan15_passes_only_supported_call_arguments(fake_diffusers):
    generator = DiffusersImageToVideoGenerator(
        {"family": "hunyuan15_i2v", "model_id": "x", "device": "cpu", "num_frames": 9, "negative_prompt": "blur"}
    )
    frames = generator.generate(_image(), "pick the cup", seed=0)
    kwargs = generator.pipeline.kwargs
    assert set(kwargs) == {"image", "prompt", "negative_prompt", "num_frames", "num_inference_steps", "generator"}
    assert len(frames) == 3


def test_flow_shift_swaps_in_unipc_scheduler(fake_diffusers):
    generator = DiffusersImageToVideoGenerator(
        {"family": "skyreels_i2v", "model_id": "x", "device": "cpu", "flow_shift": 5.0, "width": 16, "height": 16}
    )
    generator.generate(_image(), "pick the cup", seed=0)
    assert isinstance(generator.pipeline.scheduler, _UniPC)
    assert generator.pipeline.scheduler.flow_shift == 5.0
    assert generator.pipeline.kwargs["guidance_scale"] == 5.0
