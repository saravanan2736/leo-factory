"""Google Drive storage (via rclone) plus a local stand-in for testing.

Drive layout (under storage.remote, e.g. gdrive:LeoFactory):
  0_assets/music     background music the factory may use
  1_review/          new episodes waiting for you
  2_approved/        move a folder here → it gets published
  3_rejected/        move a folder here (+ optional note.txt) → episode is re-made
  4_published/       archive
"""
import re
import shutil
from pathlib import Path

from .util import ROOT, run

FOLDERS = ["0_assets/music", "1_review", "2_approved", "3_rejected", "4_published"]


class RcloneDrive:
    def __init__(self, remote: str):
        self.remote = remote.rstrip("/")

    def _p(self, rel=""):
        return f"{self.remote}/{rel}" if rel else self.remote

    def ensure_folders(self):
        for f in FOLDERS:
            run(["rclone", "mkdir", self._p(f)])

    def upload_dir(self, local: Path, rel: str):
        run(["rclone", "copy", str(local), self._p(rel)])

    def download_dir(self, rel: str, local: Path):
        local.mkdir(parents=True, exist_ok=True)
        run(["rclone", "copy", self._p(rel), str(local)])

    def list_dirs(self, rel: str) -> list[str]:
        r = run(["rclone", "lsf", "--dirs-only", self._p(rel)], capture=True, check=False)
        return [l.rstrip("/") for l in r.stdout.splitlines() if l.strip()]

    def move_dir(self, src: str, dst: str):
        run(["rclone", "moveto", self._p(src), self._p(dst)])

    def read_text(self, rel: str) -> str:
        r = run(["rclone", "cat", self._p(rel)], capture=True, check=False)
        return r.stdout if r.returncode == 0 else ""

    def public_url(self, rel: str) -> str:
        """Temporarily share a file ("anyone with the link") and return a direct-download URL."""
        r = run(["rclone", "link", self._p(rel)], capture=True)
        m = re.search(r"(?:id=|/d/)([\w-]{20,})", r.stdout)
        if not m:
            raise RuntimeError(f"Could not parse Drive link: {r.stdout.strip()}")
        return f"https://drive.google.com/uc?export=download&id={m.group(1)}"

    def unshare(self, rel: str):
        run(["rclone", "link", "--unlink", self._p(rel)], check=False, capture=True)


class LocalDrive:
    """Same interface on the local disk (work/drive) for --mock test runs."""

    def __init__(self, root: Path):
        self.root = root

    def ensure_folders(self):
        for f in FOLDERS:
            (self.root / f).mkdir(parents=True, exist_ok=True)

    def upload_dir(self, local: Path, rel: str):
        shutil.copytree(local, self.root / rel, dirs_exist_ok=True)

    def download_dir(self, rel: str, local: Path):
        if (self.root / rel).exists():
            shutil.copytree(self.root / rel, local, dirs_exist_ok=True)

    def list_dirs(self, rel: str) -> list[str]:
        p = self.root / rel
        return sorted(d.name for d in p.iterdir() if d.is_dir()) if p.exists() else []

    def move_dir(self, src: str, dst: str):
        (self.root / dst).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.root / src), str(self.root / dst))

    def read_text(self, rel: str) -> str:
        p = self.root / rel
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def public_url(self, rel: str) -> str:
        return (self.root / rel).resolve().as_uri()

    def unshare(self, rel: str):
        pass


def get_drive(cfg: dict, mock=False):
    if mock or cfg["storage"]["mode"] == "local":
        return LocalDrive(ROOT / "work" / "drive")
    return RcloneDrive(cfg["storage"]["remote"])
