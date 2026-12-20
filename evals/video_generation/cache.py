"""Content-addressed on-disk cache for generated videos.

A cache entry is keyed by everything that determines the model output: the
sampling-relevant model config, the rendered prompt, the seed, and the exact
conditioning image bytes. Re-running a (model, prompt) pair on the same episode
then reuses the stored frames instead of regenerating them.
"""

import hashlib
import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

# Keys that change where/how fast a model runs, or how an API is reached, but not what it generates.
_NON_OUTPUT_KEYS = {
    "profile",
    "profiles",
    "device",
    "cpu_offload",
    "cpu_offload_mode",
    "low_cpu_mem_usage",
    "allow_patterns",
    "decode_chunk_size",
    "vae_slicing",
    "vae_tiling",
    "poll_interval_s",
    "poll_timeout_s",
    "api_key_env",
    "api_base",
    "upload_base",
    "image_upload",
    "kie_upload_key_env",
    "conditioning_image_url",
}


def _output_config(model_config):
    # backend defaults to diffusers in create_generator; normalize so an explicit or implicit
    # default hashes the same (existing cache entries were keyed with it explicit).
    config = {"backend": "diffusers", **model_config}
    return {key: value for key, value in sorted(config.items()) if key not in _NON_OUTPUT_KEYS}


def video_cache_key(model_config, prompt, seed, image):
    image = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image, dtype=np.uint8)
    payload = {
        "model": _output_config(model_config),
        "prompt": prompt,
        "seed": int(seed),
        "image_shape": list(image.shape),
        "image_sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:32], payload


class CachedVideoGenerator:
    """Wrap a generator so `generate` reads/writes a frame cache on disk."""

    def __init__(self, generator, model_config, cache_dir):
        self.generator = generator
        self.model_config = dict(model_config)
        name = self.model_config.get("profile") or self.model_config.get("model_id") or "model"
        self.cache_dir = Path(cache_dir) / re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip("/"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.last_cache_hit = False
        self.last_generation_seconds = None
        self.last_cache_path = None

    def _paths(self, key):
        return self.cache_dir / f"{key}.npz", self.cache_dir / f"{key}.json"

    def generate(self, image, prompt, seed):
        key, payload = video_cache_key(self.model_config, prompt, seed, image)
        frames_path, meta_path = self._paths(key)
        self.last_cache_path = str(frames_path)
        if frames_path.exists() and meta_path.exists():
            try:
                with np.load(frames_path) as data:
                    frames = data["frames"]
                meta = json.loads(meta_path.read_text())
                self.last_cache_hit = True
                self.last_generation_seconds = float(meta.get("generation_seconds", 0.0))
                log.info("Video cache hit %s (%d frames)", frames_path, len(frames))
                return [Image.fromarray(frame) for frame in frames]
            except Exception as error:  # corrupt/partial entry: regenerate and overwrite
                log.warning("Ignoring unreadable video cache entry %s: %s", frames_path, error)

        self.last_cache_hit = False
        start = perf_counter()
        generated = self.generator.generate(image, prompt, seed=seed)
        self.last_generation_seconds = perf_counter() - start
        frames = np.stack([np.asarray(Image.fromarray(np.asarray(f)).convert("RGB")) for f in generated])
        self._write(frames_path, meta_path, frames, payload)
        return generated

    def _write(self, frames_path, meta_path, frames, payload):
        # Write to a temp file then rename so a crash never leaves a truncated entry under the real name.
        with tempfile.NamedTemporaryFile(dir=self.cache_dir, suffix=".npz.tmp", delete=False) as handle:
            np.savez_compressed(handle, frames=frames)
            tmp_frames = handle.name
        os.replace(tmp_frames, frames_path)
        meta = {
            **payload,
            "model_id": self.model_config.get("model_id"),
            "profile": self.model_config.get("profile"),
            "num_frames": int(frames.shape[0]),
            "frame_shape": list(frames.shape[1:]),
            "generation_seconds": self.last_generation_seconds,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        tmp_meta = meta_path.with_suffix(".json.tmp")
        tmp_meta.write_text(json.dumps(meta, indent=2, default=str))
        os.replace(tmp_meta, meta_path)
        log.info("Cached generated video %s", frames_path)


def maybe_wrap_with_cache(generator, model_config, cache_config):
    """Return a caching wrapper when `video_generation.cache.enabled` is set."""
    cache_config = dict(cache_config or {})
    if not cache_config.get("enabled", False):
        return generator
    cache_dir = cache_config.get("dir")
    if not cache_dir:
        raise ValueError("video_generation.cache.enabled requires video_generation.cache.dir")
    log.info("Video generation cache enabled at %s", cache_dir)
    return CachedVideoGenerator(generator, model_config, cache_dir)
