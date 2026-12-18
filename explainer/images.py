"""Make every picture a picture-explainer script asks for, on a Kaggle GPU (SDXL, free).

    python images.py <script.json> <out_dir>

Writes <out_dir>/<segment id>_<n>_L.jpg (1344x768) for the long video, and _P.jpg (768x1344) for segments
used in Shorts. Pictures that already exist are skipped, so a re-run only makes what is missing.
"""
import json
import sys
import time
import zlib
from pathlib import Path

STYLE = (", highly detailed cinematic 3D illustration, dramatic lighting, vibrant colors, sharp focus, "
         "depth of field, 8k")
NEG = ("text, letters, words, numbers, watermark, logo, signature, caption, blurry, lowres, deformed, ugly, "
       "extra limbs, bad anatomy, cartoonish, flat")
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


def jobs(script):
    in_shorts = {i for sh in script.get("shorts", []) for i in sh.get("segments", [])}
    out = []
    for seg in script["segments"]:
        for n, prompt in enumerate(seg.get("images") or []):
            out.append((f"{seg['id']}_{n}_L.jpg", prompt, 1344, 768))
            if seg["id"] in in_shorts:
                out.append((f"{seg['id']}_{n}_P.jpg", prompt, 768, 1344))
    return out


def main(script_path, out_dir):
    import torch
    from diffusers import StableDiffusionXLPipeline
    script = json.loads(Path(script_path).read_text(encoding="utf-8"))
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs(script) if not (out / j[0]).exists()]
    print(f"{len(todo)} pictures to make", flush=True)
    if not todo:
        return
    pipe = StableDiffusionXLPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16",
                                                     use_safetensors=True).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    t0 = time.time()
    for k, (name, prompt, w, h) in enumerate(todo):
        g = torch.Generator("cuda").manual_seed(zlib.crc32(name.rsplit("_", 1)[0].encode()) % 2**31)
        img = pipe(prompt=prompt + STYLE, negative_prompt=NEG, width=w, height=h, num_inference_steps=30,
                   guidance_scale=6.5, generator=g).images[0]
        img.save(out / name, quality=92)
        print(f"  {k + 1}/{len(todo)} {name} ({(time.time() - t0) / 60:.1f} min)", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
