"""episodes.csv is the factory's to-do list and status board (edit it on GitHub any time).

Statuses: todo → gpu_running → needs_assembly → ready_for_review → published
          rejected episodes go back to todo with your note; failures become error.
"""
import csv
import os
from datetime import datetime, timezone

from .util import ROOT

CSV_PATH = ROOT / "data" / "episodes.csv"
FIELDS = ["id", "season", "title", "logline", "status", "notes",
          "gpu_ref", "started", "youtube_id", "instagram_id", "updated"]


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load() -> list[dict]:
    with open(CSV_PATH, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in FIELDS:
            r[k] = (r.get(k) or "").strip()
    return rows


def save(rows):
    tmp = CSV_PATH.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, CSV_PATH)


def get(rows, ep_id) -> dict:
    for r in rows:
        if int(r["id"]) == int(ep_id):
            return r
    raise KeyError(f"episode {ep_id} not in episodes.csv")


def update(ep_id, **fields) -> dict:
    rows = load()
    r = get(rows, ep_id)
    r.update({k: str(v) for k, v in fields.items()})
    r["updated"] = now_iso()
    save(rows)
    return r


def by_status(rows, *statuses):
    return [r for r in rows if r["status"] in statuses]


def next_todo(rows):
    todo = by_status(rows, "todo")
    return min(todo, key=lambda r: int(r["id"])) if todo else None
