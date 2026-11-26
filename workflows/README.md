# ComfyUI workflows (API format)

These run headless on the free Kaggle GPU. Any string written as `{{name}}` is filled in
by the factory before the workflow is sent to ComfyUI. If the whole value is one
placeholder (for example `"{{width}}"`), it is replaced with a number.

| File | Used for | Placeholders |
|---|---|---|
| `image_sdxl_api.json` | Keyframes before the Leo LoRA exists | checkpoint, positive, negative, width, height, seed, steps, cfg, prefix |
| `image_sdxl_lora_api.json` | Keyframes with the Leo LoRA (used automatically when `gpu.lora_dataset` is set and the file is found) | the above + lora, lora_strength |
| `video_wan22_ti2v_api.json` | Image → video clip with Wan 2.2 TI2V 5B | unet, text_encoder, vae, positive, negative, image, width, height, frames, seed, steps, cfg, prefix |

Values come from `gpu.image_values` / `gpu.video_values` in `config.yaml`.

## Swapping in your own workflow
1. Build it in ComfyUI (anywhere, even a Kaggle notebook with a tunnel).
2. Menu → **Export (API)**.
3. Replace the prompt text, seed, input image name etc. with the placeholders above.
4. Make sure the final node is a **SaveImage** (video workflows save every frame; the
   Kaggle job turns the frames into an MP4).
5. Point to it in `factory/kaggle_gpu.py` (`WORKFLOWS`).

The Wan 2.2 workflow needs a recent ComfyUI (the job always clones the latest).
If ComfyUI renames a node, the error shows up in `result.json` of the Kaggle output and
that episode falls back to zoom/pan motion. Nothing breaks.
