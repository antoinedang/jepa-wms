"""V-JEPA 2 video embedding metrics for expert/generated comparisons."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _sample_frame_indexes(length, count):
    if length < 1:
        raise ValueError("Cannot sample frames from an empty video")
    count = max(1, int(count))
    if length == 1:
        return np.zeros(count, dtype=int)
    return np.linspace(0, length - 1, num=count).round().astype(int)


def dtw_normalized_cosine_distance(expert_embeddings, generated_embeddings):
    """Classical DTW over cosine distances; returns mean cost along the optimal path.

    Handles speed / timing offsets while preserving temporal order (standard video
    alignment used in OTAM / Learning-by-Aligning-Videos style evaluations).
    """
    if expert_embeddings.ndim != 2 or generated_embeddings.ndim != 2:
        raise ValueError("DTW expects 2D embedding sequences of shape (T, D)")
    if expert_embeddings.shape[0] < 1 or generated_embeddings.shape[0] < 1:
        raise ValueError("DTW requires non-empty sequences")
    if expert_embeddings.shape[1] != generated_embeddings.shape[1]:
        raise ValueError("Expert and generated embeddings must share the same dimension")

    expert = F.normalize(torch.as_tensor(expert_embeddings, dtype=torch.float32), dim=-1)
    generated = F.normalize(torch.as_tensor(generated_embeddings, dtype=torch.float32), dim=-1)
    cost = (1.0 - (expert @ generated.T)).cpu().numpy().astype(np.float64)

    n, m = cost.shape
    dp = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    # Backtrack for path length so the score is a mean frame-pair distance.
    i, j = n, m
    path_len = 0
    while i > 0 and j > 0:
        path_len += 1
        candidates = (
            (dp[i - 1, j - 1], i - 1, j - 1),
            (dp[i - 1, j], i - 1, j),
            (dp[i, j - 1], i, j - 1),
        )
        _, i, j = min(candidates, key=lambda item: item[0])
    if path_len < 1:
        raise RuntimeError("DTW backtracking failed to recover an alignment path")
    return float(dp[n, m] / path_len)


class VJEPA2VideoEmbeddingMetric:
    def __init__(self, encoder, config, device):
        self.encoder = encoder.eval()
        self.config = dict(config)
        self.device = torch.device(device)
        self.encoder.to(self.device)
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)
        self.mean = torch.tensor(self.config.get("mean", [0.485, 0.456, 0.406]), device=self.device)[
            None, :, None, None
        ]
        self.std = torch.tensor(self.config.get("std", [0.229, 0.224, 0.225]), device=self.device)[
            None, :, None, None
        ]

    def _preprocess_frames(self, frames):
        video = torch.from_numpy(np.stack(frames)).to(self.device)
        video = video.permute(0, 3, 1, 2).float().div_(255.0)
        image_size = int(self.config.get("image_size", 256))
        video = F.interpolate(video, size=(image_size, image_size), mode="bilinear", align_corners=False)
        return (video - self.mean) / self.std

    @torch.inference_mode()
    def embed_video(self, frames):
        """Clip-level embedding: uniform sample → one spatiotemporal encode → mean pool."""
        frame_count = int(self.config.get("num_frames", 16))
        if frame_count % 2:
            raise ValueError("V-JEPA 2 tubelet-size-2 encoding requires an even metric frame count")
        indexes = _sample_frame_indexes(len(frames), frame_count)
        selected_frames = [frames[index] for index in indexes]
        video = self._preprocess_frames(selected_frames)
        video = video.permute(1, 0, 2, 3).unsqueeze(0)

        tokens = self.encoder(video)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim < 2:
            raise TypeError("V-JEPA 2 encoder must return a tensor of patch embeddings")
        tokens = tokens.reshape(tokens.shape[0], -1, tokens.shape[-1]).float()
        return F.normalize(tokens.mean(dim=1), dim=-1)

    @torch.inference_mode()
    def embed_frame_sequence(self, frames, num_frames=None):
        """Per-frame embeddings via duplicated 2-frame tubelets (speed-invariant DTW input)."""
        count = int(num_frames if num_frames is not None else self.config.get("num_frames", 16))
        indexes = _sample_frame_indexes(len(frames), count)
        selected = [frames[index] for index in indexes]
        # Tubelet size 2: duplicate each still so a single visual state is encoded.
        paired = []
        for frame in selected:
            paired.extend([frame, frame])
        video = self._preprocess_frames(paired)
        # Shape to (count, C, 2, H, W) then encode each tubelet independently.
        video = video.view(count, 2, video.shape[1], video.shape[2], video.shape[3])
        video = video.permute(0, 2, 1, 3, 4)

        batch_size = int(self.config.get("frame_embed_batch_size", 8))
        embeddings = []
        for start in range(0, count, batch_size):
            batch = video[start : start + batch_size]
            tokens = self.encoder(batch)
            if not isinstance(tokens, torch.Tensor) or tokens.ndim < 2:
                raise TypeError("V-JEPA 2 encoder must return a tensor of patch embeddings")
            tokens = tokens.reshape(tokens.shape[0], -1, tokens.shape[-1]).float()
            embeddings.append(F.normalize(tokens.mean(dim=1), dim=-1))
        return torch.cat(embeddings, dim=0)

    @torch.inference_mode()
    def distance(self, expert_frames, generated_frames):
        expert_embedding = self.embed_video(expert_frames)
        generated_embedding = self.embed_video(generated_frames)
        similarity = F.cosine_similarity(expert_embedding, generated_embedding, dim=-1)
        return float((1.0 - similarity).mean().item())

    @torch.inference_mode()
    def dtw_distance(self, expert_frames, generated_frames):
        expert_count = int(self.config.get("num_frames", 16))
        generated_count = int(self.config.get("generated_num_frames", max(expert_count, expert_count * 2)))
        expert_embeddings = self.embed_frame_sequence(expert_frames, num_frames=expert_count)
        generated_embeddings = self.embed_frame_sequence(generated_frames, num_frames=generated_count)
        return dtw_normalized_cosine_distance(expert_embeddings, generated_embeddings)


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
