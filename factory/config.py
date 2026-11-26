import os

import yaml

from .util import ROOT


def load_config(path=None) -> dict:
    with open(path or ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def secret(name, required=True):
    """Read an API key from the environment (GitHub Secrets are exposed as env vars)."""
    val = os.environ.get(name, "").strip()
    if required and not val:
        raise RuntimeError(f"Missing secret {name}. Add it in GitHub → Settings → Secrets → Actions.")
    return val


def has_secret(*names) -> bool:
    return all(os.environ.get(n, "").strip() for n in names)
