"""Local image-and-text-to-video backends used by evaluation scripts."""

from pathlib import Path
import tempfile

import numpy as np
import torch
from PIL import Image


def _to_pil_frames(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if value.ndim == 5:
            value = value[0]
        frames = list(value) if value.ndim == 4 else [value]
    else:
        frames = value
        if frames and isinstance(frames[0], (list, tuple)):
            frames = frames[0]

    pil_frames = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            pil_frames.append(frame.convert("RGB"))
            continue
        if isinstance(frame, torch.Tensor):
            frame = frame.detach().cpu().numpy()
        frame = np.asarray(frame)
        if frame.ndim == 3 and frame.shape[0] in (1, 3, 4) and frame.shape[-1] not in (1, 3, 4):
            frame = np.moveaxis(frame, 0, -1)
        if np.issubdtype(frame.dtype, np.floating):
            if frame.min() < 0:
                frame = (frame + 1.0) / 2.0
            frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
        else:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        if frame.ndim == 3 and frame.shape[-1] == 1:
            frame = np.repeat(frame, 3, axis=-1)
        pil_frames.append(Image.fromarray(frame[..., :3]).convert("RGB"))

    if not pil_frames:
        raise ValueError("The video model returned no frames")
    return pil_frames


_SUPPORTED_FAMILIES = {
    "wan_i2v",
    "ltx_i2v",
    "svd_i2v",
    "cogvideox_i2v",
    "cosmos_v2w",
    "cosmos25",
    "hunyuan_i2v",
    "hunyuan15_i2v",
    "skyreels_i2v",
}


class DiffusersImageToVideoGenerator:
    """Lazy Diffusers adapter for common image-conditioned video models."""

    def __init__(self, config):
        self.config = dict(config)
        self.family = self.config["family"]
        if self.family not in _SUPPORTED_FAMILIES:
            raise ValueError(f"Unsupported Diffusers video model family: {self.family}")
        self.model_id = self.config["model_id"]
        self.device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype_name = self.config.get("dtype", "bfloat16")
        if not hasattr(torch, dtype_name):
            raise ValueError(f"Unknown torch dtype: {dtype_name}")
        self.dtype = getattr(torch, dtype_name)
        self.pipeline = None

    def _load(self):
        if self.pipeline is not None:
            return
        try:
            import diffusers
        except ImportError as error:
            raise ImportError(
                "Video generation requires the optional Diffusers dependencies. "
                "Install them in the active environment before selecting this backend."
            ) from error

        load_kwargs = {"torch_dtype": self.dtype, "low_cpu_mem_usage": True}
        if self.config.get("variant"):
            load_kwargs["variant"] = self.config["variant"]
        if self.config.get("revision"):
            load_kwargs["revision"] = self.config["revision"]
        if self.config.get("allow_patterns"):
            # Some repos also ship large non-Diffusers checkpoints at the root (Cosmos Predict2
            # 14B: six extra 26.6 GB .pt files); fetch only the listed files, then load locally.
            from huggingface_hub import snapshot_download

            self.model_id = snapshot_download(
                self.model_id,
                revision=load_kwargs.pop("revision", None),
                allow_patterns=list(self.config["allow_patterns"]),
            )

        if self.family == "wan_i2v":
            pipeline_class = getattr(diffusers, "WanImageToVideoPipeline", None)
            if pipeline_class is None:
                raise ImportError("This Diffusers version does not provide WanImageToVideoPipeline")
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
        elif self.family == "svd_i2v":
            pipeline_class = getattr(diffusers, "StableVideoDiffusionPipeline", None)
            if pipeline_class is None:
                raise ImportError("This Diffusers version does not provide StableVideoDiffusionPipeline")
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
        elif self.family == "cogvideox_i2v":
            pipeline_class = getattr(diffusers, "CogVideoXImageToVideoPipeline", None)
            if pipeline_class is None:
                raise ImportError("This Diffusers version does not provide CogVideoXImageToVideoPipeline")
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
            if self.config.get("vae_slicing", True):
                self.pipeline.vae.enable_slicing()
            if self.config.get("vae_tiling", True):
                self.pipeline.vae.enable_tiling()
        elif self.family == "ltx_i2v":
            pipeline_class = getattr(diffusers, "LTXConditionPipeline", None)
            if pipeline_class is None:
                raise ImportError("This Diffusers version does not provide LTXConditionPipeline")
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
        elif self.family == "cosmos_v2w":
            pipeline_class = getattr(diffusers, "Cosmos2VideoToWorldPipeline", None)
            if pipeline_class is None:
                raise ImportError(
                    "This Diffusers version does not provide Cosmos2VideoToWorldPipeline; "
                    "install a recent Diffusers build (main / >= supporting Cosmos Predict2)."
                )
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
        elif self.family == "cosmos25":
            pipeline_class = getattr(diffusers, "Cosmos2_5_PredictBasePipeline", None)
            if pipeline_class is None:
                raise ImportError("This Diffusers version does not provide Cosmos2_5_PredictBasePipeline")
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
        elif self.family == "hunyuan_i2v":
            pipeline_class = getattr(diffusers, "HunyuanVideoImageToVideoPipeline", None)
            transformer_class = getattr(diffusers, "HunyuanVideoTransformer3DModel", None)
            if pipeline_class is None or transformer_class is None:
                raise ImportError(
                    "This Diffusers version does not provide HunyuanVideoImageToVideoPipeline"
                )
            transformer_dtype_name = self.config.get("transformer_dtype", "bfloat16")
            transformer_dtype = getattr(torch, transformer_dtype_name)
            transformer = transformer_class.from_pretrained(
                self.model_id,
                subfolder="transformer",
                torch_dtype=transformer_dtype,
                low_cpu_mem_usage=True,
            )
            pipe_dtype_name = self.config.get("pipeline_dtype", "float16")
            pipe_dtype = getattr(torch, pipe_dtype_name)
            self.pipeline = pipeline_class.from_pretrained(
                self.model_id,
                transformer=transformer,
                torch_dtype=pipe_dtype,
                low_cpu_mem_usage=True,
            )
            if self.config.get("vae_tiling", True) and hasattr(self.pipeline, "vae"):
                self.pipeline.vae.enable_tiling()
        elif self.family in {"hunyuan15_i2v", "skyreels_i2v"}:
            class_name = {
                "hunyuan15_i2v": "HunyuanVideo15ImageToVideoPipeline",
                "skyreels_i2v": "SkyReelsV2ImageToVideoPipeline",
            }[self.family]
            pipeline_class = getattr(diffusers, class_name, None)
            if pipeline_class is None:
                raise ImportError(f"This Diffusers version does not provide {class_name}")
            self.pipeline = pipeline_class.from_pretrained(self.model_id, **load_kwargs)
            if self.config.get("vae_tiling", False) and hasattr(self.pipeline.vae, "enable_tiling"):
                self.pipeline.vae.enable_tiling()
        else:
            raise ValueError(f"Unsupported Diffusers video model family: {self.family}")

        if self.config.get("flow_shift") is not None:
            # SkyReels/Wan cards swap in UniPC with a task-specific shift (e.g. 5.0 for I2V).
            self.pipeline.scheduler = diffusers.UniPCMultistepScheduler.from_config(
                self.pipeline.scheduler.config, flow_shift=float(self.config["flow_shift"])
            )

        if self.config.get("cpu_offload", False):
            # cosmos_guardrail's CosmosSafetyChecker.to() returns None, which accelerate's offload hook
            # dereferences; keep the (small) checker out of offload and move it to the GPU directly.
            if getattr(self.pipeline, "safety_checker", None) is not None:
                excluded = list(getattr(self.pipeline, "_exclude_from_cpu_offload", []))
                if "safety_checker" not in excluded:
                    self.pipeline._exclude_from_cpu_offload = excluded + ["safety_checker"]
            offload_mode = self.config.get("cpu_offload_mode", "model")
            if offload_mode == "sequential":
                self.pipeline.enable_sequential_cpu_offload()
            elif offload_mode == "model":
                self.pipeline.enable_model_cpu_offload()
            else:
                raise ValueError(f"Unknown CPU offload mode: {offload_mode}")
        else:
            self.pipeline.to(self.device)

    def generate(self, image, prompt, seed):
        self._load()
        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        width = int(self.config.get("width", image.width))
        height = int(self.config.get("height", image.height))
        num_frames = int(self.config.get("num_frames", 49))
        num_inference_steps = int(self.config.get("num_inference_steps", 30))
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        call_kwargs = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": float(self.config.get("guidance_scale", 5.0)),
            "generator": generator,
        }
        negative_prompt = self.config.get("negative_prompt")
        if negative_prompt:
            call_kwargs["negative_prompt"] = negative_prompt

        if self.family == "svd_i2v":
            output = self.pipeline(
                image=image,
                height=height,
                width=width,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
                min_guidance_scale=float(self.config.get("min_guidance_scale", 1.0)),
                max_guidance_scale=float(self.config.get("max_guidance_scale", 3.0)),
                motion_bucket_id=int(self.config.get("motion_bucket_id", 127)),
                noise_aug_strength=float(self.config.get("noise_aug_strength", 0.02)),
                decode_chunk_size=int(self.config.get("decode_chunk_size", 2)),
                generator=generator,
            )
        elif self.family == "hunyuan15_i2v":
            # Resolution comes from the image (resized to the transformer's target bucket) and
            # guidance from the pipeline's guider config, so neither is a call argument.
            hunyuan_kwargs = {
                "prompt": prompt,
                "num_frames": num_frames,
                "num_inference_steps": num_inference_steps,
                "generator": generator,
            }
            if negative_prompt:
                hunyuan_kwargs["negative_prompt"] = negative_prompt
            output = self.pipeline(image=image, **hunyuan_kwargs)
        elif self.family in {"wan_i2v", "cogvideox_i2v", "cosmos_v2w", "cosmos25", "hunyuan_i2v", "skyreels_i2v"}:
            # Hunyuan community 33ch variant may want true_cfg_scale; pass through if set.
            if self.config.get("true_cfg_scale") is not None:
                call_kwargs["true_cfg_scale"] = float(self.config["true_cfg_scale"])
            output = self.pipeline(image=image, **call_kwargs)
        else:
            from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
            from diffusers.utils import export_to_video, load_video

            with tempfile.TemporaryDirectory() as temp_dir:
                input_video_path = Path(temp_dir) / "condition.mp4"
                export_to_video([image], str(input_video_path), fps=int(self.config.get("input_fps", 1)))
                condition_video = load_video(str(input_video_path))
            output = self.pipeline(
                conditions=[LTXVideoCondition(video=condition_video, frame_index=0)],
                **call_kwargs,
            )

        frames = getattr(output, "frames", None)
        if frames is None:
            frames = getattr(output, "videos", None)
        if frames is None:
            raise TypeError("The selected video pipeline returned neither frames nor videos")
        return _to_pil_frames(frames)


def resolve_model_config(config):
    config = dict(config)
    profiles = config.pop("profiles", {})
    profile_name = config.pop("profile", None)
    if profile_name is not None:
        if profile_name not in profiles:
            raise ValueError(f"Unknown video model profile: {profile_name}")
        config = {**profiles[profile_name], **config}
    return config


class StaticVideoGenerator:
    """No-motion baseline: repeats the conditioning frame. Scores the eval's floor and smoke-tests
    the pipeline (scene restore, replay, prompts, metrics) without a video model."""

    def __init__(self, config):
        self.config = dict(config)

    def generate(self, image, prompt, seed):
        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        return [image.copy() for _ in range(int(self.config.get("num_frames", 49)))]


def create_generator(config):
    config = resolve_model_config(config)
    backend = config.get("backend", "diffusers")
    if backend == "static":
        return StaticVideoGenerator(config)
    if backend == "diffusers":
        return DiffusersImageToVideoGenerator(config)
    if backend == "api":
        from evals.video_generation.api_generator import ApiImageToVideoGenerator

        return ApiImageToVideoGenerator(config)
    raise ValueError(f"Unknown video generation backend: {backend}")
