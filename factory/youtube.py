"""YouTube upload with the free YouTube Data API v3 (resumable upload, no Google libraries)."""
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from .config import secret
from .util import log

TOKEN_URL = "https://oauth2.googleapis.com/token"
UPLOAD_URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"


def access_token() -> str:
    r = requests.post(TOKEN_URL, data={
        "client_id": secret("YT_CLIENT_ID"), "client_secret": secret("YT_CLIENT_SECRET"),
        "refresh_token": secret("YT_REFRESH_TOKEN"), "grant_type": "refresh_token"}, timeout=30)
    if r.status_code != 200:
        raise RuntimeError(f"YouTube token refresh failed ({r.status_code}): {r.text[:300]}. "
                           "If this says invalid_grant, the OAuth app is probably in 'Testing' mode; "
                           "see README → YouTube.")
    return r.json()["access_token"]


def next_slot(hour_utc: int) -> str:
    now = datetime.now(timezone.utc)
    slot = now.replace(hour=hour_utc, minute=0, second=0, microsecond=0)
    if slot <= now + timedelta(minutes=30):
        slot += timedelta(days=1)
    return slot.strftime("%Y-%m-%dT%H:%M:%SZ")


def upload(video: Path, meta: dict, cfg: dict) -> str:
    yc = cfg["youtube"]
    status = {"privacyStatus": "private" if yc["privacy"] == "scheduled" else yc["privacy"],
              "selfDeclaredMadeForKids": bool(yc["made_for_kids"]),
              "containsSyntheticMedia": True}
    if yc["privacy"] == "scheduled":
        status["publishAt"] = next_slot(yc["schedule_hour_utc"])
    body = {"snippet": {"title": meta["title"][:100], "description": meta["description"][:4900],
                        "tags": meta.get("tags", [])[:15], "categoryId": yc["category_id"]},
            "status": status}
    token = access_token()
    size = os.path.getsize(video)
    init = requests.post(UPLOAD_URL, data=json.dumps(body), timeout=60, headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)})
    if init.status_code != 200:
        raise RuntimeError(f"YouTube upload init failed ({init.status_code}): {init.text[:500]}")
    with open(video, "rb") as f:
        r = requests.put(init.headers["Location"], data=f, timeout=1800, headers={
            "Authorization": f"Bearer {token}", "Content-Type": "video/mp4"})
    if r.status_code not in (200, 201):
        raise RuntimeError(f"YouTube upload failed ({r.status_code}): {r.text[:500]}")
    vid = r.json()["id"]
    log.info("YouTube: uploaded https://youtu.be/%s (%s)", vid, status["privacyStatus"])
    return vid
