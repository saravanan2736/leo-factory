"""Instagram Reels for Scarf and Bolts (Instagram API with Instagram Login, no Facebook Page needed).

Instagram does not take a file upload: it downloads the video from a public link. So each Short is put on a
temporary GitHub release of this (public) repo, Instagram fetches it, the Reel is published, and the release is
deleted again.

Token: the IG_TOKEN secret (60-day long-lived token from the Meta App Dashboard). It is refreshed every week and
the fresh copy is kept in Drive (0_work/_keys/ig_token.json, private) so it never expires as long as this runs.
"""
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

API = "https://graph.instagram.com/v27.0"
KEY_FILE = "0_work/_keys/ig_token.json"


def _now():
    return datetime.now(timezone.utc)


class IG:
    def __init__(self, drive_read, drive_up):
        self.drive_read, self.drive_up = drive_read, drive_up
        saved = {}
        try:
            saved = json.loads(drive_read(KEY_FILE) or "{}")
        except json.JSONDecodeError:
            pass
        self.token = saved.get("token") or os.environ.get("IG_TOKEN", "").strip()
        if not self.token:
            raise RuntimeError("no Instagram token (set the IG_TOKEN secret)")
        last = saved.get("refreshed_at")
        if not last or _now() - datetime.fromisoformat(last) > timedelta(days=7):
            self._refresh()

    def _refresh(self):
        r = requests.get("https://graph.instagram.com/refresh_access_token",
                         params={"grant_type": "ig_refresh_token", "access_token": self.token}, timeout=60)
        if r.status_code == 200 and r.json().get("access_token"):
            self.token = r.json()["access_token"]
            print("instagram: token refreshed")
        else:   # a brand-new token (< 24 h old) can't be refreshed yet; it's still valid, try again next week
            print(f"instagram: token not refreshed now (HTTP {r.status_code}: {r.text[:150]})")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ig_token.json"
            p.write_text(json.dumps({"token": self.token, "refreshed_at": _now().isoformat()}))
            self.drive_up(str(p), str(Path(KEY_FILE).parent).replace("\\", "/"))

    def call(self, method, path, **params):
        r = requests.request(method, f"{API}/{path}", params={**params, "access_token": self.token}, timeout=120)
        if r.status_code != 200:
            raise RuntimeError(f"Instagram {path}: HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def me(self):
        return self.call("GET", "me", fields="user_id,username,account_type")

    def post_reel(self, video_url, caption):
        uid = self.me()["user_id"]
        c = self.call("POST", f"{uid}/media", media_type="REELS", video_url=video_url, caption=caption,
                      share_to_feed="true")["id"]
        for _ in range(40):                       # Instagram downloads and processes the video
            time.sleep(15)
            s = self.call("GET", c, fields="status_code,status")
            if s.get("status_code") == "FINISHED":
                break
            if s.get("status_code") in ("ERROR", "EXPIRED"):
                raise RuntimeError(f"Instagram could not process the video: {s}")
        else:
            raise RuntimeError("Instagram is still processing the video after 10 minutes")
        return self.call("POST", f"{uid}/media_publish", creation_id=c)["id"]


def caption_for(short):
    """Instagram caption from a Short's YouTube metadata."""
    title = re.sub(r"\s*#shorts\b", "", short.get("title", ""), flags=re.I).strip()
    tags = re.findall(r"#\w+", short.get("description", ""))
    tags = [t for t in dict.fromkeys(tags + ["#ScarfAndBolts", "#Tamil", "#TamilReels"]) if t.lower() not in ("#shorts", "#ytshorts")]
    return (f"{title}\n\nFull video on our YouTube channel: Scarf and Bolts\n"
            f"Follow for more 'how it works' videos in Tamil!\n\n" + " ".join(tags[:20]))


def public_link(path, tag):
    """Put the file on a temporary GitHub release of this public repo; returns (url, cleanup)."""
    repo = os.environ["GITHUB_REPOSITORY"]
    subprocess.run(["gh", "release", "create", tag, str(path), "--repo", repo, "--title", tag,
                    "--notes", "Temporary copy for Instagram; deleted automatically.", "--prerelease"],
                   check=True, capture_output=True, text=True)
    url = f"https://github.com/{repo}/releases/download/{tag}/{Path(path).name}"

    def cleanup():
        subprocess.run(["gh", "release", "delete", tag, "--repo", repo, "--yes", "--cleanup-tag"],
                       capture_output=True, text=True)
    return url, cleanup
