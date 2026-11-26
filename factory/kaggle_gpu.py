"""Sends an episode's render job to a free Kaggle GPU notebook and collects the results.

Each episode gets its own private Kaggle notebook (leo-gpu-ep001, ...), so outputs never
overwrite each other. Auth: KAGGLE_USERNAME plus either KAGGLE_API_TOKEN (new-style token
from Kaggle → Settings → API Tokens) or KAGGLE_KEY (old kaggle.json key).
"""
import base64
import json
import tempfile
from pathlib import Path

from . import prompts
from .config import has_secret, secret
from .util import ROOT, log, run


def ready() -> bool:
    return has_secret("KAGGLE_USERNAME") and (has_secret("KAGGLE_API_TOKEN") or has_secret("KAGGLE_KEY"))

TEMPLATE = Path(__file__).with_name("gpu_job_template.py")
WORKFLOWS = {
    "image": ROOT / "workflows" / "image_sdxl_api.json",
    "image_lora": ROOT / "workflows" / "image_sdxl_lora_api.json",
    "video": ROOT / "workflows" / "video_wan22_ti2v_api.json",
}


def kernel_slug(ep_id) -> str:
    return f"leo-gpu-ep{int(ep_id):03d}"


def build_job(ep_id, script: dict, cfg: dict) -> dict:
    g = cfg["gpu"]
    animated = [s["id"] for s in script["shots"] if s["animate"]][: g["animate_max_shots"]]
    shots = [{
        "id": s["id"],
        "prompt": prompts.image_prompt(s, cfg),
        "negative": prompts.negative_prompt(cfg),
        "video_prompt": prompts.video_prompt(s),
        "animate": s["id"] in animated,
        "seed": prompts.seed(ep_id, s["id"]),
    } for s in script["shots"]]
    models = list(g["models"]["image"]) + (list(g["models"]["video"]) if animated else [])
    return {
        "episode": f"EP{int(ep_id):03d}",
        "models": models,
        "lora_file": g["lora_file"] if g.get("lora_dataset") else "",
        "settings": {k: g[k] for k in ("image_values", "video_values", "video_negative",
                                       "image_timeout_sec", "video_timeout_sec")},
        "workflows": {name: json.loads(p.read_text(encoding="utf-8")) for name, p in WORKFLOWS.items()},
        "shots": shots,
    }


def render_script(job: dict) -> str:
    b64 = base64.b64encode(json.dumps(job).encode("utf-8")).decode("ascii")
    return TEMPLATE.read_text(encoding="utf-8").replace("__JOB_B64__", b64)


def submit(ep_id, script: dict, cfg: dict) -> str:
    user = secret("KAGGLE_USERNAME")
    if not ready():
        raise RuntimeError("Missing Kaggle secret: add KAGGLE_API_TOKEN (or KAGGLE_KEY).")
    slug = kernel_slug(ep_id)
    job = build_job(ep_id, script, cfg)
    meta = {
        "id": f"{user}/{slug}", "title": slug, "code_file": "gpu_job.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [cfg["gpu"]["lora_dataset"]] if cfg["gpu"].get("lora_dataset") else [],
        "competition_sources": [], "kernel_sources": [],
    }
    with tempfile.TemporaryDirectory() as d:
        Path(d, "gpu_job.py").write_text(render_script(job), encoding="utf-8")
        Path(d, "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        r = run(["kaggle", "kernels", "push", "-p", d], capture=True, check=False)
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "successfully" not in out.lower():
        raise RuntimeError(f"Kaggle push failed: {out[-800:]}")
    log.info("Kaggle GPU job started: %s", meta["id"])
    return meta["id"]


def status(ref: str) -> str:
    """Returns running | complete | error | unknown."""
    r = run(["kaggle", "kernels", "status", ref], capture=True, check=False)
    text = (r.stdout + r.stderr).lower()
    if "complete" in text:
        return "complete"
    if "error" in text or "cancel" in text:
        return "error"
    if "running" in text or "queued" in text:
        return "running"
    log.warning("Unexpected Kaggle status for %s: %s", ref, text.strip()[:300])
    return "unknown"


def download(ref: str, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "kernels", "output", ref, "-p", str(dest)], capture=True)
    log.info("Downloaded Kaggle output for %s → %s", ref, dest)
