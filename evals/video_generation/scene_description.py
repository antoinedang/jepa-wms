"""Name RoboCasa episode objects from the meshes actually loaded in the scene.

`ep_meta["object_cfgs"][i]["info"]["cat"]` is not trustworthy: the JEPA-WMs teleop
dataset labels every demo "liquor" while the scene contains ketchup, jam, cans, etc.
The mesh path (`.../objaverse/<folder>/<folder>_N/model.xml`) is what gets rendered,
so it is the source of truth for prompts.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath

_MESH_ROOTS = ("objaverse", "aigen_objs")


@dataclass(frozen=True)
class ObjectDescription:
    name: str
    category: str
    label: str | None
    mjcf_path: str

    @property
    def label_matches_mesh(self):
        return self.label is not None and self.label == self.category

    @property
    def phrase(self):
        return self.category.replace("_", " ")


@lru_cache(maxsize=1)
def _folder_to_category():
    """Map mesh folder names to RoboCasa categories (e.g. `alcohol` -> `liquor`)."""
    try:
        from robocasa.models.objects.kitchen_objects import OBJ_CATEGORIES
    except Exception:
        return {}
    mapping = {}
    for category, spec in OBJ_CATEGORIES.items():
        for source, root in (("objaverse", "objaverse"), ("aigen", "aigen_objs")):
            folders = (spec.get(source) or {}).get("model_folders") or [f"{root}/{category}"]
            for folder in folders:
                mapping.setdefault(PurePosixPath(folder).name, category)
    return mapping


def mesh_category(mjcf_path):
    parts = PurePosixPath(str(mjcf_path).replace("\\", "/")).parts
    for root in _MESH_ROOTS:
        if root in parts:
            index = parts.index(root)
            if index + 1 < len(parts):
                folder = parts[index + 1]
                return _folder_to_category().get(folder, folder)
    return None


def describe_episode_objects(ep_meta):
    """Return {object_cfg name: ObjectDescription} for every object placed in the episode."""
    objects = {}
    for cfg in (ep_meta or {}).get("object_cfgs", []):
        info = cfg.get("info", {}) or {}
        path = info.get("mjcf_path", "")
        category = mesh_category(path) or info.get("cat")
        if not category:
            continue
        objects[cfg.get("name")] = ObjectDescription(
            name=cfg.get("name"), category=category, label=info.get("cat"), mjcf_path=path
        )
    return objects


def object_phrase(ep_meta, name="obj", aliases=None):
    """Human-readable phrase for one episode object, or None if it is not in the scene."""
    description = describe_episode_objects(ep_meta).get(name)
    if description is None:
        return None
    return (aliases or {}).get(description.category, description.phrase)


def distractor_phrases(ep_meta, target="obj", aliases=None):
    aliases = aliases or {}
    return [
        aliases.get(description.category, description.phrase)
        for name, description in describe_episode_objects(ep_meta).items()
        if name != target
    ]
