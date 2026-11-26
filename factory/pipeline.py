"""The factory's steps. GitHub Actions calls `tick` every 2 hours and `assemble` when needed."""
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

from . import assemble, episodes, kaggle_gpu, scriptwriter, thumbnail, visuals, voice
from .config import has_secret
from .drive import get_drive
from .util import ROOT, ep_code, folder_name, github_output, log, read_json, write_json

SCRIPTS = ROOT / "data" / "scripts"
WORK = ROOT / "work"


def script_path(ep_id) -> Path:
    return SCRIPTS / f"{ep_code(ep_id)}.json"


def _minutes_since(iso: str) -> float:
    if not iso:
        return 0
    t = datetime.strptime(iso, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - t).total_seconds() / 60


# ------------------------------------------------------------------ tick
def tick(cfg: dict, mock=False):
    drive = get_drive(cfg, mock)
    drive.ensure_folders()
    publish(cfg, mock, drive)

    # 1) check the running GPU job
    for r in episodes.by_status(episodes.load(), "gpu_running"):
        st = "complete" if mock else kaggle_gpu.status(r["gpu_ref"])
        waited = _minutes_since(r["started"])
        if st == "complete":
            episodes.update(r["id"], status="needs_assembly")
        elif st == "error" or waited > cfg["gpu"]["max_wait_minutes"]:
            reason = "GPU job failed" if st == "error" else f"GPU job timed out after {waited:.0f} min"
            log.warning("%s: %s, will use backup images", ep_code(r["id"]), reason)
            episodes.update(r["id"], status="needs_assembly", notes=reason)
        else:
            log.info("%s: GPU job still %s (%.0f min)", ep_code(r["id"]), st, waited)

    # 2) start the next episode if there is room
    rows = episodes.load()
    busy = episodes.by_status(rows, "gpu_running")
    waiting = episodes.by_status(rows, "needs_assembly", "ready_for_review")
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    started_today = [r for r in rows if r["started"].startswith(today)]
    ep = episodes.next_todo(rows)
    if busy:
        log.info("GPU busy, not starting a new episode")
    elif len(waiting) >= cfg["production"]["max_in_review"]:
        log.info("%d episodes already waiting for review, pausing production", len(waiting))
    elif len(started_today) >= cfg["production"]["daily_limit"] and not mock:
        log.info("Daily limit reached (%d)", len(started_today))
    elif not ep:
        log.info("No 'todo' episodes left. Add more to data/episodes.csv!")
    else:
        start_episode(ep, cfg, mock)

    todo = [r["id"] for r in episodes.by_status(episodes.load(), "needs_assembly")]
    github_output("assemble", ",".join(todo))
    log.info("Episodes to assemble: %s", ", ".join(todo) or "none")
    return todo


def start_episode(ep: dict, cfg: dict, mock=False):
    code = ep_code(ep["id"])
    try:
        script = scriptwriter.write_script(ep, cfg, mock)
        write_json(script_path(ep["id"]), script)
        started = episodes.now_iso()
        if cfg["gpu"]["provider"] == "kaggle" and not mock and kaggle_gpu.ready():
            ref = kaggle_gpu.submit(ep["id"], script, cfg)
            episodes.update(ep["id"], status="gpu_running", gpu_ref=ref, started=started)
        else:
            if cfg["gpu"]["provider"] == "kaggle" and not mock:
                log.warning("No Kaggle keys, using backup images for %s", code)
            episodes.update(ep["id"], status="needs_assembly", gpu_ref="", started=started)
        log.info("%s '%s' started", code, ep["title"])
    except scriptwriter.TransientError as e:
        log.warning("%s not started yet (%s). It stays 'todo' and is retried next run.", code, str(e)[:200])
    except Exception as e:
        log.error("%s failed to start: %s", code, e)
        episodes.update(ep["id"], status="error", notes=f"start: {str(e)[:300]}")


# ------------------------------------------------------------------ assemble
def assemble_episode(ep_id, cfg: dict, mock=False) -> Path:
    rows = episodes.load()
    ep = episodes.get(rows, ep_id)
    code = ep_code(ep_id)
    script = read_json(script_path(ep_id))
    ep_dir = WORK / code
    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    ep_dir.mkdir(parents=True)
    drive = get_drive(cfg, mock)
    log.info("== Assembling %s '%s'", code, script["title"])

    if ep["gpu_ref"] and not mock:
        try:
            kaggle_gpu.download(ep["gpu_ref"], ep_dir / "gpu")
        except Exception as e:
            log.warning("Could not download Kaggle output (%s), using backups", e)
    if not mock:
        try:  # pull background music from Drive (0_assets/music)
            drive.download_dir("0_assets/music", ROOT / "assets" / "music")
        except Exception as e:
            log.warning("Music sync skipped: %s", e)

    media = visuals.prepare(script, ep_dir, cfg, mock)
    voices = voice.synthesize(script, ep_dir, cfg, mock)
    final = assemble.build(script, media, voices, ep_dir, cfg)

    pub = ep_dir / "publish"
    pub.mkdir()
    shutil.copy(final, pub / "final.mp4")
    hook_img = media[script["shots"][0]["id"]]["image"]
    thumbnail.make_thumbnails(hook_img, script["title"], pub, cfg)
    write_json(pub / "script.json", script)
    write_json(pub / "metadata.json", build_metadata(ep, script, media, cfg))
    (pub / "HOW_TO_APPROVE.txt").write_text(
        "Watch final.mp4.\n"
        "  Good?  Move this whole folder to 2_approved  -> it will be posted automatically.\n"
        "  Bad?   Move it to 3_rejected. Optionally add note.txt saying what to change;\n"
        "         the episode will be re-made with your note.\n", encoding="utf-8")
    if cfg["storage"].get("upload_raw"):
        shutil.copytree(ep_dir / "shots", pub / "raw_shots")

    name = folder_name(ep_id, script["title"])
    drive.upload_dir(pub, f"1_review/{name}")
    episodes.update(ep_id, status="ready_for_review")
    log.info("%s ready for review → Drive 1_review/%s", code, name)
    return pub


def build_metadata(ep, script, media, cfg) -> dict:
    series = cfg["series_name"]
    series_tag = "#" + series.replace(" ", "")
    tags_list = [series_tag] + [t for t in script["hashtags"]
                                if t.lower() not in (series_tag.lower(), "#shorts")] + ["#shorts"]
    tags = [t.lstrip("#") for t in tags_list]
    hashtags = " ".join(tags_list)
    return {
        "episode": int(ep["id"]), "season": int(ep["season"]),
        "title": f"{script['title']} | {series} Ep {ep['id']}"[:100],
        "description": f"{script['description']}\n\nEpisode {ep['id']} of {series}.\n"
                       f"Made with AI tools, written and directed by humans.\n\n{hashtags}",
        "instagram_caption": f"{script['title']} 🤖 Ep {ep['id']}\n\n{script['description']}\n\n{hashtags}",
        "tags": tags + ["animation", "robot", "ai animation", "shorts"],
        "image_sources": sorted({m["source"] for m in media.values()}),
        "writer": script.get("writer", ""),
    }


def assemble_many(ids: str, cfg: dict, mock=False):
    failed = []
    for ep_id in [i for i in ids.split(",") if i.strip()]:
        try:
            assemble_episode(int(ep_id), cfg, mock)
        except Exception as e:
            log.error("EP%03d assembly failed: %s", int(ep_id), e)
            traceback.print_exc()
            episodes.update(ep_id, status="error", notes=f"assemble: {str(e)[:300]}")
            failed.append(ep_id)
    return failed


# ------------------------------------------------------------------ publish / reject
def publish(cfg: dict, mock=False, drive=None):
    drive = drive or get_drive(cfg, mock)
    from . import instagram, youtube

    for name in drive.list_dirs("2_approved"):
        if not name.startswith("EP"):
            continue
        ep_id = int(name[2:5])
        row = episodes.get(episodes.load(), ep_id)
        tmp = WORK / "publishing" / name
        shutil.rmtree(tmp, ignore_errors=True)
        drive.download_dir(f"2_approved/{name}", tmp)
        meta = read_json(tmp / "metadata.json")
        video = tmp / "final.mp4"
        try:
            if cfg["youtube"]["enabled"] and not row["youtube_id"]:
                vid = "mock-youtube" if mock else youtube.upload(video, meta, cfg)
                episodes.update(ep_id, youtube_id=vid)
            if cfg["instagram"]["enabled"] and not row["instagram_id"]:
                if mock:
                    mid = "mock-instagram"
                else:
                    rel = f"2_approved/{name}/final.mp4"
                    try:
                        mid = instagram.publish_reel(drive.public_url(rel), meta["instagram_caption"])
                    finally:
                        drive.unshare(rel)
                episodes.update(ep_id, instagram_id=mid)
        except Exception as e:  # stays in 2_approved and is retried next tick
            log.error("Publishing %s failed (will retry): %s", name, e)
            episodes.update(ep_id, notes=f"publish: {str(e)[:300]}")
            continue
        drive.move_dir(f"2_approved/{name}", f"4_published/{name}")
        episodes.update(ep_id, status="published", notes="")
        log.info("Published %s", name)

    for name in drive.list_dirs("3_rejected"):
        if not name.startswith("EP"):
            continue
        ep_id = int(name[2:5])
        note = drive.read_text(f"3_rejected/{name}/note.txt").strip()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
        drive.move_dir(f"3_rejected/{name}", f"3_rejected/_archive/{name} ({stamp})")
        script_path(ep_id).unlink(missing_ok=True)
        episodes.update(ep_id, status="todo", gpu_ref="", started="",
                        notes=note or "Previous version was rejected; make a fresher, funnier take.")
        log.info("Rejected %s → back to todo (%s)", name, note or "no note")


# ------------------------------------------------------------------ helpers
def make(ep_id: int, cfg: dict, mock=False):
    """Local/manual: script + assemble one episode right now (no Kaggle wait)."""
    ep = episodes.get(episodes.load(), ep_id)
    if not script_path(ep_id).exists():
        write_json(script_path(ep_id), scriptwriter.write_script(ep, cfg, mock))
    episodes.update(ep_id, started=ep["started"] or episodes.now_iso())
    get_drive(cfg, mock).ensure_folders()
    return assemble_episode(ep_id, cfg, mock)


def status():
    rows = episodes.load()
    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("Status: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for r in rows:
        if r["status"] not in ("todo",):
            print(f"  {ep_code(r['id'])} {r['status']:<17} {r['title'][:40]:<40} {r['notes'][:60]}")


def check(cfg: dict):
    import shutil as sh
    tools = {t: bool(sh.which(t)) for t in ("ffmpeg", "ffprobe", "rclone", "kaggle")}
    secrets = ["GEMINI_API_KEY", "GROQ_API_KEY", "KAGGLE_USERNAME", "KAGGLE_API_TOKEN", "KAGGLE_KEY", "CF_ACCOUNT_ID",
               "CF_API_TOKEN", "YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN",
               "IG_USER_ID", "IG_ACCESS_TOKEN"]
    print("Tools:   " + "  ".join(f"{k}:{'ok' if v else 'MISSING'}" for k, v in tools.items()))
    print("Secrets: " + "  ".join(f"{s}:{'ok' if has_secret(s) else '-'}" for s in secrets))
    try:
        import kokoro  # noqa: F401
        print("Kokoro:  installed")
    except ImportError:
        print("Kokoro:  not installed (fine locally; the cloud job installs it)")
