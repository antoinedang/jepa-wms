# Counter-to-X prompt variants

Each file is an `--overlay` for any `counter_to_x/<task>.yaml` (it only touches `video_generation.prompt`
and sets `meta.prompt_variant`, which the rating UI uses to tell variants apart):

```bash
python -m evals.main --fname configs/video_generation/counter_to_x/cab.yaml \
  --overlay configs/video_generation/counter_to_x/prompts/timeline.yaml \
  --debug --video-model-profile wan22_i2v_a14b --eval-episodes 1
```

Template fields: `{object_description}` (target, from the mesh), `{distractor_description}`,
`{robot_description}`, `{task_description}` (per-task text below), plus any string key under `prompt`.
Every prompt must contain the target object name (checked at generation time).

Preview the rendered text for one scene without a GPU: `python scripts/render_prompt_variants.py`.
