"""Instagram Reels via the free Instagram Graph API (Creator/Business account + Facebook Page).

Instagram must fetch the video from a public URL, so the file is shared from Drive
("anyone with the link") only for the few minutes this takes, then unshared.
"""
import time

import requests

from .config import secret
from .util import log

GRAPH = "https://graph.facebook.com/v21.0"


def publish_reel(video_url: str, caption: str) -> str:
    ig, token = secret("IG_USER_ID"), secret("IG_ACCESS_TOKEN")
    r = requests.post(f"{GRAPH}/{ig}/media", timeout=60, data={
        "media_type": "REELS", "video_url": video_url, "caption": caption[:2200],
        "share_to_feed": "true", "access_token": token})
    if r.status_code != 200:
        raise RuntimeError(f"Instagram container failed: {r.text[:500]}")
    cid = r.json()["id"]
    for _ in range(60):  # wait up to 10 min for Instagram to process the video
        s = requests.get(f"{GRAPH}/{cid}", params={"fields": "status_code,status", "access_token": token},
                         timeout=30).json()
        if s.get("status_code") == "FINISHED":
            break
        if s.get("status_code") == "ERROR":
            raise RuntimeError(f"Instagram processing error: {s.get('status')}")
        time.sleep(10)
    else:
        raise TimeoutError("Instagram took more than 10 minutes to process the video")
    r = requests.post(f"{GRAPH}/{ig}/media_publish", data={"creation_id": cid, "access_token": token}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Instagram publish failed: {r.text[:500]}")
    mid = r.json()["id"]
    log.info("Instagram: published reel %s", mid)
    return mid
