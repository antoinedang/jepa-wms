import sys
import types

import numpy as np
import pytest
from PIL import Image

from evals.video_generation.generator import DiffusersImageToVideoGenerator
from evals.video_generation.prompts import build_task_prompt
from evals.video_generation.scene_description import describe_episode_objects, mesh_category
from evals.video_generation_compare.comparison import _sample_robocasa_trajectory, episode_scene_fields
from src.utils.yaml_utils import load_omegaconf_with_base

ASSETS = "/x/robocasa/models/assets/objects"


def _cfg(name, cat, folder, instance):
    return {"name": name, "info": {"cat": cat, "mjcf_path": f"{ASSETS}/{folder}/{instance}/model.xml"}}


# Exactly what the JEPA-WMs teleop HDF5 stores: every demo says "liquor", the mesh says otherwise.
TELEOP_META = {"lang": "pick the liquor from the counter", "object_cfgs": [_cfg("obj", "liquor", "aigen_objs/ketchup", "ketchup_1")]}
SINK_META = {
    "lang": "pick the apple from the counter and place it in the sink",
    "object_cfgs": [
        _cfg("obj", "apple", "objaverse/apple", "apple_3"),
        _cfg("distr_counter", "mango", "objaverse/mango", "mango_1"),
        _cfg("distr_sink", "bottled_water", "aigen_objs/bottled_water", "bottled_water_9"),
    ],
}


def test_target_name_comes_from_mesh_not_dataset_label():
    target = describe_episode_objects(TELEOP_META)["obj"]
    assert target.category == "ketchup"
    assert target.label == "liquor"
    assert not target.label_matches_mesh


def test_mesh_folder_maps_to_robocasa_category():
    pytest.importorskip("robocasa")
    # robocasa stores the "liquor" category under objaverse/alcohol.
    assert mesh_category(f"{ASSETS}/objaverse/alcohol/alcohol_13/model.xml") == "liquor"


def test_scene_fields_name_target_and_distractors():
    fields = episode_scene_fields({"ep_meta": SINK_META}, {})
    assert fields["object_description"] == "apple"
    assert fields["distractor_description"] == "mango, bottled water"
    assert episode_scene_fields({"ep_meta": TELEOP_META}, {})["object_description"] == "ketchup"


def test_scene_fields_apply_aliases_and_refuse_missing_target():
    fields = episode_scene_fields({"ep_meta": TELEOP_META}, {"object_aliases": {"ketchup": "red ketchup bottle"}})
    assert fields["object_description"] == "red ketchup bottle"
    with pytest.raises(ValueError):
        episode_scene_fields({"ep_meta": {"object_cfgs": []}}, {})


@pytest.mark.parametrize("task", ["cab", "sink", "microwave", "stove"])
def test_counter_to_x_prompts_name_object_target_and_distractors(task):
    from omegaconf import OmegaConf

    cfg = load_omegaconf_with_base(f"configs/video_generation/counter_to_x/{task}.yaml")
    prompt_config = OmegaConf.to_container(cfg.video_generation.prompt, resolve=True)
    prompt_config.update({k: v for k, v in episode_scene_fields({"ep_meta": SINK_META}, prompt_config).items() if isinstance(v, str)})
    prompt = build_task_prompt(prompt_config, cfg.task_specification.task, prompt_config["subtask"])
    fixture = {"cab": "cabinet", "sink": "sink", "microwave": "microwave", "stove": "pan"}[task]
    assert "apple" in prompt and "mango, bottled water" in prompt and fixture in prompt
    assert "liquor" not in prompt and "{" not in prompt
    assert cfg.model_kwargs.data.custom.filter_tasks == [cfg.task_specification.task.split("-", 1)[1]]
    assert cfg.comparison.reference_source == "replay"


class _Dataset:
    def __len__(self):
        return 3

    def __getitem__(self, index, subtask=None):
        return {"visual": [0]}, None, [0], None, {"index": index}


def test_unique_sampling_never_repeats_a_demonstration():
    rng, used = np.random.default_rng(0), set()
    picks = [_sample_robocasa_trajectory(_Dataset(), rng, None, 100, used=used)[0] for _ in range(3)]
    assert sorted(picks) == [0, 1, 2]
    with pytest.raises(RuntimeError):
        _sample_robocasa_trajectory(_Dataset(), rng, None, 100, used=used)


class _Pipeline:
    loaded = None

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        cls.loaded = (args, kwargs)
        return cls()

    def to(self, device):
        return self

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return types.SimpleNamespace(frames=np.zeros((1, 2, 8, 8, 3), dtype=np.float32))


def test_cosmos25_loads_revision_and_uses_shared_call_path(monkeypatch):
    module = types.ModuleType("diffusers")
    module.Cosmos2_5_PredictBasePipeline = _Pipeline
    monkeypatch.setitem(sys.modules, "diffusers", module)
    generator = DiffusersImageToVideoGenerator(
        {"family": "cosmos25", "model_id": "nvidia/x", "revision": "diffusers/base/post-trained", "device": "cpu"}
    )
    generator.generate(Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)), "pick the apple", seed=0)
    assert _Pipeline.loaded[1]["revision"] == "diffusers/base/post-trained"
    assert "image" in generator.pipeline.kwargs and generator.pipeline.kwargs["num_frames"] == 49
