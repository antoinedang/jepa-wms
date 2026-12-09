"""HTTP API image-to-video backends (Kling / Wan 2.6 / Seedance).

These are optional compare-screen ceilings. Local Diffusers profiles remain the
default Runpod path. Set the matching API key env var before selecting a profile.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from evals.video_generation.generator import _to_pil_frames

_SUPPORTED_API_FAMILIES = {"kling_goapi", "wan26_kie", "seedance_byteplus"}


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Video API backend requires environment variable {name}. "
            "Add it to the parent-repo .env (gitignored) before selecting this profile."
        )
    return value


def _pil_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def _pil_data_uri(image: Image.Image) -> str:
    encoded = base64.b64encode(_pil_png_bytes(image)).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _http_json(
    method: str,
    url: str,
    *,
    headers: dict | None = None,
    body: dict | None = None,
    timeout: float = 120.0,
) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method=method.upper())
    request.add_header("Accept", "application/json")
    if body is not None:
        request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code} from {url}: {detail}") from error
    if not payload:
        return {}
    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected JSON object from {url}, got {type(parsed)!r}")
    return parsed


def _download_bytes(url: str, timeout: float = 300.0) -> bytes:
    request = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _frames_from_mp4_bytes(video_bytes: bytes):
    try:
        import imageio.v3 as iio
    except ImportError as error:
        raise ImportError(
            "API video backends require imageio (and imageio-ffmpeg) to decode MP4 results."
        ) from error
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as handle:
        handle.write(video_bytes)
        path = handle.name
    try:
        frames = iio.imread(path, plugin="pyav")
    finally:
        Path(path).unlink(missing_ok=True)
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        frames = frames[None, ...]
    return _to_pil_frames(frames)


def _kie_upload_image(image: Image.Image, api_key: str, upload_base: str) -> str:
    """Upload PNG via Kie base64 file API; returns a temporary HTTPS URL."""
    url = f"{upload_base.rstrip('/')}/api/file-base64-upload"
    body = {
        "base64Data": _pil_data_uri(image),
        "uploadPath": "jepa-imagine/conditioning",
        "fileName": f"cond_{int(time.time())}.png",
    }
    payload = _http_json(
        "POST",
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        body=body,
        timeout=120.0,
    )
    data = payload.get("data") or {}
    download_url = data.get("downloadUrl") or data.get("fileUrl") or data.get("url")
    if not download_url:
        raise RuntimeError(f"Kie upload did not return a download URL: {payload}")
    return str(download_url)


class ApiImageToVideoGenerator:
    """Async task-based I2V clients for Kling (GoAPI), Wan 2.6 (Kie), Seedance (BytePlus)."""

    def __init__(self, config):
        self.config = dict(config)
        self.family = self.config["family"]
        if self.family not in _SUPPORTED_API_FAMILIES:
            raise ValueError(f"Unsupported API video model family: {self.family}")
        self.poll_interval_s = float(self.config.get("poll_interval_s", 5.0))
        self.poll_timeout_s = float(self.config.get("poll_timeout_s", 900.0))

    def generate(self, image, prompt, seed):
        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        prompt = str(prompt)
        seed = int(seed)
        if self.family == "kling_goapi":
            video_url = self._generate_kling(image, prompt, seed)
        elif self.family == "wan26_kie":
            video_url = self._generate_wan_kie(image, prompt, seed)
        else:
            video_url = self._generate_seedance(image, prompt, seed)
        return _frames_from_mp4_bytes(_download_bytes(video_url))

    def _generate_kling(self, image: Image.Image, prompt: str, seed: int) -> str:
        api_key = _require_env(self.config.get("api_key_env", "GOAPI_API_KEY"))
        base = self.config.get("api_base", "https://api.goapi.ai").rstrip("/")
        image_url = self._resolve_public_image_url(image, prefer_kie=True)
        duration = int(self.config.get("duration_s", 5))
        if duration not in (5, 10):
            duration = 5
        body = {
            "model": "kling",
            "task_type": "video_generation",
            "input": {
                "prompt": prompt,
                "negative_prompt": self.config.get("negative_prompt", ""),
                "image_url": image_url,
                "version": str(self.config.get("kling_version", "2.6")),
                "mode": str(self.config.get("kling_mode", "std")),
                "duration": duration,
                "aspect_ratio": str(self.config.get("aspect_ratio", "1:1")),
            },
            "config": {"service_mode": "public"},
        }
        # GoAPI may ignore seed; pass when configured for forward compatibility.
        if self.config.get("pass_seed", True):
            body["input"]["seed"] = seed
        created = _http_json(
            "POST",
            f"{base}/api/v1/task",
            headers={"x-api-key": api_key},
            body=body,
        )
        task_id = (created.get("data") or {}).get("task_id") or created.get("task_id")
        if not task_id:
            raise RuntimeError(f"Kling/GoAPI create task missing task_id: {created}")
        return self._poll_kling(base, api_key, task_id)

    def _poll_kling(self, base: str, api_key: str, task_id: str) -> str:
        deadline = time.time() + self.poll_timeout_s
        while time.time() < deadline:
            payload = _http_json(
                "GET",
                f"{base}/api/v1/task/{urllib.parse.quote(str(task_id))}",
                headers={"x-api-key": api_key},
            )
            data = payload.get("data") or payload
            status = str(data.get("status", "")).lower()
            output = data.get("output") or {}
            video = output.get("video") or data.get("video_url") or ""
            if status in {"completed", "success", "succeeded"} and video:
                return str(video)
            if status in {"failed", "error", "cancelled"}:
                raise RuntimeError(f"Kling/GoAPI task {task_id} failed: {payload}")
            time.sleep(self.poll_interval_s)
        raise TimeoutError(f"Kling/GoAPI task {task_id} timed out after {self.poll_timeout_s}s")

    def _generate_wan_kie(self, image: Image.Image, prompt: str, seed: int) -> str:
        api_key = _require_env(self.config.get("api_key_env", "KIE_API_KEY"))
        base = self.config.get("api_base", "https://api.kie.ai").rstrip("/")
        upload_base = self.config.get("upload_base", "https://kieai.redpandaai.co")
        image_url = _kie_upload_image(image, api_key, upload_base)
        duration = str(self.config.get("duration_s", 5))
        if duration not in {"5", "10", "15"}:
            duration = "5"
        body = {
            "model": self.config.get("kie_model", "wan/2-6-image-to-video"),
            "input": {
                "prompt": prompt,
                "image_urls": [image_url],
                "duration": duration,
                "resolution": self.config.get("resolution", "720p"),
            },
        }
        if self.config.get("pass_seed", False):
            body["input"]["seed"] = seed
        created = _http_json(
            "POST",
            f"{base}/api/v1/jobs/createTask",
            headers={"Authorization": f"Bearer {api_key}"},
            body=body,
        )
        data = created.get("data") or created
        task_id = data.get("taskId") or data.get("task_id") or created.get("taskId")
        if not task_id:
            raise RuntimeError(f"Kie Wan create task missing taskId: {created}")
        return self._poll_kie(base, api_key, task_id)

    def _poll_kie(self, base: str, api_key: str, task_id: str) -> str:
        deadline = time.time() + self.poll_timeout_s
        query = urllib.parse.urlencode({"taskId": task_id})
        while time.time() < deadline:
            payload = _http_json(
                "GET",
                f"{base}/api/v1/jobs/recordInfo?{query}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            data = payload.get("data") or payload
            state = str(data.get("state") or data.get("status") or "").lower()
            result_json = data.get("resultJson") or data.get("result") or {}
            if isinstance(result_json, str):
                try:
                    result_json = json.loads(result_json)
                except json.JSONDecodeError:
                    result_json = {}
            urls = (
                result_json.get("resultUrls")
                or result_json.get("result_urls")
                or data.get("resultUrls")
                or []
            )
            if isinstance(urls, str):
                urls = [urls]
            if state in {"success", "succeeded", "completed"} and urls:
                return str(urls[0])
            if state in {"fail", "failed", "error"}:
                raise RuntimeError(f"Kie Wan task {task_id} failed: {payload}")
            time.sleep(self.poll_interval_s)
        raise TimeoutError(f"Kie Wan task {task_id} timed out after {self.poll_timeout_s}s")

    def _generate_seedance(self, image: Image.Image, prompt: str, seed: int) -> str:
        api_key = _require_env(self.config.get("api_key_env", "ARK_API_KEY"))
        base = self.config.get(
            "api_base",
            "https://ark.ap-southeast.bytepluses.com/api/v3",
        ).rstrip("/")
        model = self.config.get("model_id", "seedance-1-0-pro-250528")
        duration = int(self.config.get("duration_s", 5))
        body = {
            "model": model,
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": _pil_data_uri(image)},
                },
            ],
            "duration": duration,
            "watermark": bool(self.config.get("watermark", False)),
            "ratio": self.config.get("aspect_ratio", "adaptive"),
        }
        if self.config.get("generate_audio") is not None:
            body["generate_audio"] = bool(self.config["generate_audio"])
        if self.config.get("pass_seed", True):
            body["seed"] = seed
        created = _http_json(
            "POST",
            f"{base}/contents/generations/tasks",
            headers={"Authorization": f"Bearer {api_key}"},
            body=body,
        )
        task_id = created.get("id") or (created.get("data") or {}).get("id")
        if not task_id:
            raise RuntimeError(f"Seedance create task missing id: {created}")
        return self._poll_seedance(base, api_key, task_id)

    def _poll_seedance(self, base: str, api_key: str, task_id: str) -> str:
        deadline = time.time() + self.poll_timeout_s
        while time.time() < deadline:
            payload = _http_json(
                "GET",
                f"{base}/contents/generations/tasks/{urllib.parse.quote(str(task_id))}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            status = str(payload.get("status", "")).lower()
            content = payload.get("content") or {}
            video_url = content.get("video_url") or payload.get("video_url")
            if status in {"succeeded", "success", "completed"} and video_url:
                return str(video_url)
            if status in {"failed", "cancelled", "canceled", "error"}:
                raise RuntimeError(f"Seedance task {task_id} failed: {payload}")
            time.sleep(self.poll_interval_s)
        raise TimeoutError(f"Seedance task {task_id} timed out after {self.poll_timeout_s}s")

    def _resolve_public_image_url(self, image: Image.Image, prefer_kie: bool) -> str:
        explicit = self.config.get("conditioning_image_url")
        if explicit:
            return str(explicit)
        upload = str(self.config.get("image_upload", "auto")).lower()
        if upload == "data_uri":
            return _pil_data_uri(image)
        if upload in {"auto", "kie"} or prefer_kie:
            kie_key = os.environ.get(self.config.get("kie_upload_key_env", "KIE_API_KEY"), "").strip()
            if kie_key:
                upload_base = self.config.get("upload_base", "https://kieai.redpandaai.co")
                return _kie_upload_image(image, kie_key, upload_base)
            if upload == "kie":
                raise RuntimeError("image_upload=kie requires KIE_API_KEY")
        # Last resort: data URI (works for Seedance; Kling may reject).
        return _pil_data_uri(image)
