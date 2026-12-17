# Video Generation Evaluation

The first evaluation compares a locally generated image-and-text-conditioned video with a RoboCasa demonstration. It restores the sampled demonstration's simulator state and gives the generator only the simulator-rendered image and task prompt. Demonstration images are used as evaluation references, not as generation inputs.

## Setup and Run

Run commands from the `jepa-wms` directory. Set the same RoboCasa dataset and `JEPAWM_LOGS` environment variables used by the existing planning evaluations.

Install the optional model dependencies in the active JEPA-WM environment:

```bash
pip install -e '.[video-generation]'
```

### 1. One-Episode Smoke Run

For an image-conditioned visual sanity check on a constrained laptop, use Stable Video Diffusion XT with sequential CPU offload and chunked decoding:

```bash
python -m evals.main \
	--fname configs/video_generation/robocasa_pnp.yaml \
	--debug \
	--eval-episodes 1 \
	--video-model-profile svd \
	--folder "$JEPAWM_LOGS/video_generation_eval"
```

### 2. Fixed-Seed Model Comparison

Run all three configured profiles over the same eight sampled episodes. The config seed and dataset sampling settings stay fixed; each profile writes under its own model directory.

```bash
for profile in wan22_ti2v_5b wan22_ti2v_5b_quality ltx_video_098 cogvideox_5b_i2v cosmos_predict2_2b_480p; do
	python -m evals.main \
		--fname configs/video_generation/robocasa_pnp.yaml \
		--debug \
		--eval-episodes 8 \
		--video-model-profile "$profile" \
		--folder "$JEPAWM_LOGS/video_generation_eval"
done
```

Configured profiles (Diffusers adapters): Wan2.2 TI2V-5B (+ quality/fast), Wan2.2 I2V-A14B, Cosmos Predict2 2B/14B Video2World, HunyuanVideo I2V, LTX-Video 0.9.8 (+ fast), CogVideoX-5B-I2V, SVD XT. They share the generation settings schema; each profile can override those settings. Model weights are downloaded by Diffusers on first use. Cosmos/Hunyuan need a recent Diffusers build.

Optional **API ceilings** (compare-only later; not the default Runpod path): `kling_goapi_26` (`GOAPI_API_KEY`), `wan26_kie` (`KIE_API_KEY`), `seedance_byteplus` (`ARK_API_KEY`). Roughly $0.20–$1.50/clip. Example:

```bash
python -m evals.main \
  --fname configs/video_generation/robocasa_pnp.yaml \
  --debug --eval-episodes 8 --video-model-profile kling_goapi_26
```


The `svd` profile is image-conditioned only and ignores the task prompt; it is useful for checking whether the starting image produces coherent motion, but it does not test instruction following.

CogVideoX needs the SentencePiece tokenizer dependency included in the `video-generation` extra. After updating that extra, reinstall it in the active `jepa-wms` environment with `pip install -e '.[video-generation]'`.

### 1b. Larger Prompt-Conditioned Try

To compare against SVD with a model that uses both the starting image and task text, try CogVideoX-5B-I2V:

```bash
python -m evals.main \
	--fname configs/video_generation/robocasa_pnp.yaml \
	--debug \
	--eval-episodes 1 \
	--video-model-profile cogvideox_5b_i2v \
	--folder "$JEPAWM_LOGS/video_generation_eval"
```

This is a substantial size jump from SVD XT, not a small step. The profile enables sequential CPU offload and VAE slicing/tiling, but generation may be slow and still exceed a constrained WSL memory limit. Keep `svd` as the quick visual sanity check.

### 3. Compare Task Stages

This holds the model fixed and compares reach, pick, and place. The expert clip is sampled from the requested subtask, and the same stage is inserted into the generated-video prompt.

```bash
for subtask in reach pick place; do
	python -m evals.main \
		--fname configs/video_generation/robocasa_pnp.yaml \
		--debug \
		--eval-episodes 8 \
		--video-model-profile wan22_ti2v_5b \
		--video-subtask "$subtask" \
		--folder "$JEPAWM_LOGS/video_generation_eval"
done
```

### 4. Prompt Ablation

Use the overlays under `configs/video_generation/prompts/`. They `base_config`-merge on top of `robocasa_pnp.yaml`. Keep seed, episode count, and subtask fixed across a sweep.

Override any of:
- `video_generation.prompt.*` — positive template / task / subtask descriptions
- `video_generation.model.negative_prompt`, `guidance_scale`, `num_inference_steps`, `width`, `height`, `num_frames`, … — sampling knobs

`resolve_model_config` applies `{**selected_profile, **top_level_model_keys}`, so overlay `model:` keys win over the active `--video-model-profile`. Example: `prompts/robocasa_pnp_negative_heavy.yaml` raises CFG and replaces the profile negative string; it does **not** stuff “avoid …” into the positive template.

Profile hyperparams are sourced from HF model cards / Diffusers pipeline defaults unless marked budget (cheaper geometry or steps for 8-ep screens). See comments on each profile in `robocasa_pnp.yaml`.

The launcher also accepts `--video-model-profile` and `--video-subtask` overrides. The selected profile names the model output directory.

The profile list is an initial set of general video-generation candidates, not a ranking or a claim that any one is best for robot manipulation. Compare identical sampled simulator starts and seeds across profiles. The YAML controls prompt construction and optional LPIPS calculation.

The default comparison uses the smaller V-JEPA 2.1 ViT-Base-384 backbone and its distilled checkpoint. It instantiates the model with `torch.hub.load('facebookresearch/vjepa2', 'vjepa2_1_vit_base_384', pretrained=False)`, then loads `local_checkpoint` if that matching-version file exists, or the public `checkpoint_url` through PyTorch's cache-aware downloader. This avoids the current upstream Hub factory's `localhost:8300` checkpoint URL while retaining local cache reuse and download-on-miss behavior. Uniformly sampled aligned frames are encoded as a video, their spatiotemporal patch embeddings are mean-pooled, and `vjepa2_video_embedding_cosine_distance = 1 - cosine_similarity` is reported. Lower values indicate closer clip embeddings.

V-JEPA 2.1 is not a byte-for-byte drop-in checkpoint replacement: it uses a separate checkpoint and 384-pixel input. To use V-JEPA 2.1 ViT-Giant-384, change `hub_model` to `vjepa2_1_vit_giant_384`, `checkpoint_url` to `https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitg_384.pt`, and `checkpoint_key` to `target_encoder`. To use V-JEPA 2.0 ViT-Giant instead, change `hub_model` to `vjepa2_vit_giant`, `checkpoint_url` to `https://dl.fbaipublicfiles.com/vjepa2/vitg.pt`, `checkpoint_key` to `target_encoder`, and `image_size` to `256`. Disable the metric with `enabled: false` to skip loading an embedding encoder. Scores from different V-JEPA versions should be treated as separate metrics, not directly compared as if calibrated to the same scale.

## Code Layout

The folders follow the existing eval-plugin pattern rather than grouping everything under one script:

- `evals/main.py` loads YAML and applies command-line overrides; `eval_name` selects the plugin through `evals/scaffold.py`.
- `evals/video_generation/` contains reusable generation components. Prompt construction and model adapters live here so a future planner eval can use the same config and model code.
- `evals/video_generation_compare/eval.py` is the plugin entry point. It initializes the data, environment, and model once, then aggregates episode results.
- `evals/video_generation_compare/comparison.py` handles one paired episode: sample a demonstration, restore the simulator start, generate, align, score, and write media.
- `evals/video_generation_path_planning/eval.py` composes the comparison with a separately configured world-model planner that follows the generated endpoint.
- `configs/video_generation/robocasa_pnp.yaml` is the experiment definition; model settings belong in profile entries, while comparison/data settings stay outside those entries.

This split keeps generation and task-planning settings independent while allowing the path-planning eval to reuse the same generator and comparison workflow.

## Outputs

Each invocation creates a fresh UTC-timestamped run directory at `<folder>/<model-or-gen_model>/run_<timestamp>/`; existing runs are never reused. The standard comparison uses the selected video model, and generation-to-path-planning uses the selected generator model, both directly under `logs/video_generation_eval/<model-or-gen_model>/run_<timestamp>/`. The model directory name is the selected profile (or model ID when no profile is configured). The resolved config is written there before dataset/model initialization, so even an interrupted run records its settings and `run_output_dir`. Each episode directory contains `conditioning.png` (the exact RGB image sent to the model), `generated_raw.mp4` (model frames before resizing or temporal alignment), the expert reference, aligned generated video, side-by-side video, and JSON metadata with frame shapes and RGB ranges. Inspect the conditioning image first. If it looks correct but `generated_raw.mp4` is already corrupted, suspect the model/prompt or model decoding. If the raw video looks reasonable but the aligned output does not, inspect the resize/alignment path. The run directory contains per-episode `metrics.csv`, an aggregate `summary.json`, and the resolved evaluation config. Metrics include mean pixel error, PSNR, and V-JEPA 2 video-embedding cosine distance; LPIPS remains separately optional.

The V-JEPA 2 distance is a learned representation comparison, not a calibrated success score; it does not establish that generated frames are executable robot states or measure simulator task success. The generated-goal RoboCasa eval separately reports simulator success for the path-following rollout.

**Prompt ablation primary metric:** `vjepa2_dtw_cosine_distance` (also `prompt_ablation_score` in `summary.json`). Expert and generated videos are sampled independently (default 16 / 32 frames), each frame is embedded with V-JEPA via a duplicated 2-frame tubelet, then classical DTW aligns the sequences under cosine distance so speed/phase offsets are absorbed. Lower is better. The legacy whole-clip `vjepa2_video_embedding_cosine_distance` remains for reference.
# Generated-goal RoboCasa path planning

Composable experiment YAMLs (swap independently):

| Layer | Role | Examples |
|---|---|---|
| Wrapper | Eval glue + `generated_goal` look-ahead | Smoke: `robocasa_pnp.yaml`; paper/final-frame: `robocasa_pnp_paper.yaml` / `robocasa_pnp_runpod.yaml`; look-ahead: `robocasa_pnp_lookahead{5,10,20}.yaml` (8 eps, paper CEM, decode off) |
| Generation | Models, sampling, metrics | `configs/video_generation/robocasa_pnp.yaml` |
| Prompt variant | Override `video_generation.prompt` and/or sampling keys under `video_generation.model` via `base_config` | `prompts/robocasa_pnp_{default,terse,outcome,contact,physics,camera_lock,spatial,negative_heavy}.yaml` |
| Planning | CEM / episode budget | Smoke: `robocasa_pnp_planning_smoke.yaml`; paper: `robocasa_pnp_planning_runpod.yaml` (15×300, `decode_each_iteration: false`) |

The wrapper runs comparison, then asks the world-model planner to follow generated-video goals. Task/subtask/camera must match between generation and planning configs; both need RGB with `obs_concat_channels: false`.

```bash
# Smoke (tiny CEM, look_ahead=-1 = last frame)
python -m evals.main \
    --fname configs/evals/video_generation_path_planning/robocasa_pnp.yaml \
    --debug

# Look-ahead 20 generated frames; paper CEM; 8 episodes; decode off
python -m evals.main \
    --fname configs/evals/video_generation_path_planning/robocasa_pnp_lookahead20.yaml \
    --debug --video-model-profile wan22_ti2v_5b
```

`generated_goal` on the wrapper:

- `look_ahead: -1` — always the last generated frame (legacy behavior; no advancement)
- `look_ahead: N` — goal is `progress_idx + N` in generated-frame index space (clamped)
- `advance_when_close: true` — when the active planner objective cost (same as CEM: L2 / L1 / cosine) of the current obs vs the goal frame is below `close_threshold`, advance progress and retarget

### Ablation knobs

| Knob | Meaning | Rule for fair baselines |
|---|---|---|
| **guidance / steps** | Text CFG strength + denoising iterations | Use named profiles (`*_quality` / `*_fast`); freeze before look-ahead |
| **resolution / frames** | Output size and clip length (indexes look-ahead) | Freeze with the chosen model profile |
| **CEM budget** | Paper place = 15 iters × 300 samples | **Keep fixed** vs expert / generated / look-ahead |
| **subtask** | `place` (default) vs full `reach-pick-place` | Separate experiment; default ablations stay on `place` |

### Prompt ablations (do this before look-ahead sweeps)

Robot task eval is **simulator success** (`env._check_success` / subtask gates: reach, lift, place within `place_threshold`). It is **not** expert-trajectory similarity. Use that as the decision metric after the DTW screen.

Practical loop (8 episodes; decode off on planning):

1. **Model screen (compare-only):** sweep `--video-model-profile` on `robocasa_pnp.yaml`.
2. **Prompt screen (compare-only):** `prompts/robocasa_pnp_compare_*.yaml` / Runpod `prompt-compare-*`. Rank by `vjepa2_dtw_cosine_distance`.
3. **Planning confirm:** `robocasa_pnp_prompt_*.yaml`, then `lookahead{5,10,20}` → `path_following_success_rate`.

Bundled prompt overlays (override only `video_generation.prompt`):

| File | Intent |
|---|---|
| `prompts/robocasa_pnp_default.yaml` | Stage + consistency baseline |
| `prompts/robocasa_pnp_terse.yaml` | Short caption |
| `prompts/robocasa_pnp_outcome.yaml` | Final pose / place success language |
| `prompts/robocasa_pnp_contact.yaml` | Grasp contact / no-drag physics |
| `prompts/robocasa_pnp_physics.yaml` | Explicit rigid-body / support constraints |
| `prompts/robocasa_pnp_camera_lock.yaml` | Fixed camera + identity lock |
| `prompts/robocasa_pnp_spatial.yaml` | Metric clearance / final support language |
| `prompts/robocasa_pnp_negative_heavy.yaml` | Failure-mode language in the positive prompt |

```bash
# Compare-only screen (prompt overlay merges via base_config)
python -m evals.main --fname configs/video_generation/prompts/robocasa_pnp_compare_physics.yaml \
  --debug --video-model-profile wan22_ti2v_5b

# Decision: generated-goal planning with that prompt frozen to final frame
python -m evals.main --fname configs/evals/video_generation_path_planning/robocasa_pnp_prompt_physics.yaml \
  --debug --video-model-profile wan22_ti2v_5b
```

Keep seed, profile, episodes (8), and subtask fixed across a prompt sweep.

Each episode retains the generation comparison files and adds:

- `robot_path_following.mp4`: rendered robot rollout while replanning toward
  the active generated goal image.
- `side_by_side_with_path_following.mp4`: expert, generated video, and robot
  rollout in three synchronized panels. The original two-panel
  `side_by_side.mp4` is unchanged.
- `path_actions.npy`, `path_following.json` (includes goal schedule / advance events), and the planner's usual visualization/diagnostic outputs.

The run also writes `path_metrics.csv` and adds path success, reward, endpoint
distance, and planning time to `metrics.csv` and `summary.json`.

## RunPod

Paper-budget wrapper (portable checkpoint via `${JEPAWM_CKPT}`):

`configs/evals/video_generation_path_planning/robocasa_pnp_runpod.yaml`

Parent-repo helpers (Network Volume + cached conda env): `docs/runpod.md`,
`scripts/runpod_bootstrap.sh`, `scripts/runpod_run_eval.sh`.
