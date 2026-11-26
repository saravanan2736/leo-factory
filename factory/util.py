import json
import logging
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("factory")


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")


def run(cmd, cwd=None, check=True, capture=False, env=None):
    log.debug("$ %s", " ".join(map(str, cmd)))
    return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check, text=True,
                          capture_output=capture, env=env, encoding="utf-8", errors="replace")


def ffmpeg(*args, cwd=None):
    try:
        run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], cwd=cwd, capture=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg failed: {e.stderr.strip()[-1500:]}") from None


def media_duration(path) -> float:
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", path], capture=True)
    return float(r.stdout.strip() or 0)


def ep_code(ep_id) -> str:
    return f"EP{int(ep_id):03d}"


def folder_name(ep_id, title) -> str:
    safe = re.sub(r"[^\w\s\-.!']", "", title).strip()[:60]
    return f"{ep_code(ep_id)} - {safe}"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def github_output(key, value):
    """Pass a value to later steps/jobs of a GitHub Actions workflow."""
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")
