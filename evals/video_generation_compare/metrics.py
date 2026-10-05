"""V-JEPA 2 video embedding metrics for expert/generated comparisons."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class VJEPA2VideoEmbeddingMetric:
    def __init__(self, encoder, config, device):
        self.encoder = encoder.eval()
        self.config = dict(config)
        self.device = torch.device(device)
        self.encoder.to(self.device)
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.mean = torch.tensor(self.config.get("mean", [0.485, 0.456, 0.406]), device=self.device)[None, :, None, None]
        self.std = torch.tensor(self.config.get("std", [0.229, 0.224, 0.225]), device=self.device)[None, :, None, None]

    @torch.inference_mode()
    def embed_video(self, frames):
        frame_count = int(self.config.get("num_frames", 16))
        if frame_count % 2:
            raise ValueError("V-JEPA 2 tubelet-size-2 encoding requires an even metric frame count")
        indexes = np.linspace(0, len(frames) - 1, num=frame_count).round().astype(int)
        selected_frames = np.stack([frames[index] for index in indexes])
        video = torch.from_numpy(selected_frames).to(self.device)
        video = video.permute(0, 3, 1, 2).float().div_(255.0)
        image_size = int(self.config.get("image_size", 256))
        video = F.interpolate(video, size=(image_size, image_size), mode="bilinear", align_corners=False)
        video = (video - self.mean) / self.std
        video = video.permute(1, 0, 2, 3).unsqueeze(0)

        tokens = self.encoder(video)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim < 2:
            raise TypeError("V-JEPA 2 encoder must return a tensor of patch embeddings")
        tokens = tokens.reshape(tokens.shape[0], -1, tokens.shape[-1]).float()
        return F.normalize(tokens.mean(dim=1), dim=-1)

    @torch.inference_mode()
    def distance(self, expert_frames, generated_frames):
        expert_embedding = self.embed_video(expert_frames)
        generated_embedding = self.embed_video(generated_frames)
        similarity = F.cosine_similarity(expert_embedding, generated_embedding, dim=-1)
        return float((1.0 - similarity).mean().item())


def create_vjepa2_embedding_metric(config):
    """Load a pretrained V-JEPA backbone through Torch Hub and build the metric."""
    if not config.get("enabled", False):
        return None

    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    hub_repo = config.get("hub_repo", "facebookresearch/vjepa2")
    hub_model = config.get("hub_model", "vjepa2_vit_giant")
    loaded = torch.hub.load(hub_repo, hub_model, pretrained=False)
    encoder = loaded[0] if isinstance(loaded, (tuple, list)) else loaded
    if config.get("pretrained", True):
        local_checkpoint = config.get("local_checkpoint")
        if local_checkpoint and Path(local_checkpoint).is_file():
            checkpoint = torch.load(local_checkpoint, map_location="cpu", weights_only=True)
        else:
            checkpoint = torch.hub.load_state_dict_from_url(config["checkpoint_url"], map_location="cpu")
        encoder_state = checkpoint[config.get("checkpoint_key", "target_encoder")]
        encoder_state = {
            key.replace("module.", "").replace("backbone.", ""): value for key, value in encoder_state.items()
        }
        encoder.load_state_dict(encoder_state, strict=hub_model.startswith("vjepa2_1_"))
        del checkpoint
    return VJEPA2VideoEmbeddingMetric(encoder, config, device)