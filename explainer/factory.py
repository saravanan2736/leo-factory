"""Scarf and Bolts explainer factory: topic → script (you approve) → voice + videos (you approve) → YouTube.

Runs on GitHub Actions; the laptop can be off. You steer it from Google Drive (folder ScarfAndBolts):

  1_review/      new things waiting for you: "EX002 Script - ..." or "EX002 Video - ..."
  2_approved/    move a folder here = yes  (script → videos get made; videos → uploaded to YouTube)
  3_rejected/    move a folder here = no   (put your reason in a note.txt inside; scripts get rewritten)
  4_published/   archive

    python explainer/factory.py tick            # every few hours: check Drive, write the next script
    python explainer/factory.py build EX002     # voice + long video + Shorts → Drive 1_review
    python explainer/factory.py status
"""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

STATE = HERE / "episodes.json"
EPISODES = HERE / "episodes"
WORK = ROOT / "work" / "explainer"
CONFIG = {
    "remote": "gdrive:ScarfAndBolts",
    "voice": "Puck",
    "days_between_scripts": 2,      # a new script at most every 2 days
    "max_open": 2,                  # episodes in progress at once (script or video waiting for you)
    "youtube": {"enabled": True, "privacy": "private", "schedule_hour_utc": 12,
                "category_id": "27", "made_for_kids": False},   # 27 = Education
}
README_SCRIPT = """NEW SCRIPT: {title}

Read SCRIPT.md (the narration, scene by scene).
  Good?  Move this whole folder to 2_approved  → the voice, long video and Shorts get made (about 2 hours).
  Not good?  Move it to 3_rejected and put a note.txt inside saying what to change → it gets rewritten.
"""
README_VIDEO = """NEW VIDEOS: {title}

long.mp4 = the full video, short_*.mp4 = the Shorts.  check.json = word check of the narration.
  Good?  Move this whole folder to 2_approved  → uploaded to YouTube ({privacy}).
  Not good?  Move it to 3_rejected with a note.txt (what's wrong) → it waits for a fix.
"""


def now():
    return datetime.now(timezone.utc)


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------ state
def load():
    return json.loads(STATE.read_text(encoding="utf-8"))


def save(st):
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def get(st, code):
    return next(e for e in st["episodes"] if e["code"] == code)


def folder(e, kind):
    safe = "".join(ch for ch in e["topic"] if ch.isalnum() or ch in " -,'")[:60].strip()
    return f"{e['code']} {kind} - {safe}"


# ------------------------------------------------------------------ Drive (rclone)
def rclone(*args, capture=False, check=True):
    r = subprocess.run(["rclone", *map(str, args)], text=True, capture_output=capture, check=False,
                       encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        raise RuntimeError(f"rclone {args[0]} failed: {(r.stderr or '')[-500:]}")
    return r


def dpath(rel):
    return f"{CONFIG['remote']}/{rel}"


def drive_dirs(rel):
    r = rclone("lsf", "--dirs-only", dpath(rel), capture=True, check=False)
    return [x.rstrip("/") for x in r.stdout.splitlines() if x.strip()]


def drive_read(rel):
    r = rclone("cat", dpath(rel), capture=True, check=False)
    return r.stdout if r.returncode == 0 else ""


def drive_up(local, rel):
    rclone("copy", local, dpath(rel))


def drive_down(rel, local):
    Path(local).mkdir(parents=True, exist_ok=True)
    rclone("copy", dpath(rel), local)


def drive_move(src, dst):
    rclone("moveto", dpath(src), dpath(dst))


def find(e, kind):
    """Which Drive stage folder holds this episode's Script/Video folder right now."""
    name = folder(e, kind)
    for stage in ("1_review", "2_approved", "3_rejected"):
        if name in drive_dirs(stage):
            return stage, name
    return None, name


# ------------------------------------------------------------------ steps
def write_script(e, note=""):
    import writer
    log(f"{e['code']}: writing script for '{e['topic']}'")
    s = writer.write(e["topic"], e.get("angle", ""), note)
    d = EPISODES / e["code"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "script.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "SCRIPT.md").write_text(writer.to_markdown(s), encoding="utf-8")
    up = WORK / "up" / e["code"]
    shutil.rmtree(up, ignore_errors=True); up.mkdir(parents=True)
    shutil.copy(d / "SCRIPT.md", up); shutil.copy(d / "script.json", up)
    (up / "README.txt").write_text(README_SCRIPT.format(title=s["title"]), encoding="utf-8")
    drive_up(up, f"1_review/{folder(e, 'Script')}")
    e.update(status="script_review", title=s["title"], notes="", script_at=now().isoformat())
    log(f"{e['code']}: script ready for review → Drive 1_review/{folder(e, 'Script')}")


def build(code):
    """Voice + long video + Shorts, uploaded to Drive for review."""
    import tts_gemini
    st = load(); e = get(st, code)
    d = EPISODES / code
    script = json.loads((d / "script.json").read_text(encoding="utf-8"))
    w = WORK / code
    w.mkdir(parents=True, exist_ok=True)
    voice = w / "voice"
    # voice: reuse a finished narration from Drive if an earlier build made one
    drive_down(f"0_work/{code}/voice", voice)
    if not (voice / "timing.json").exists():
        report = tts_gemini.main(str(d / "script.json"), CONFIG["voice"], str(voice))
        drive_up(voice, f"0_work/{code}/voice")
    else:
        report = json.loads((voice / "check.json").read_text(encoding="utf-8"))
        log(f"{code}: reusing the narration from Drive")
    out = w / "out"
    shutil.rmtree(out, ignore_errors=True); out.mkdir()
    py = sys.executable
    subprocess.run([py, str(HERE / "engine_long.py"), str(d / "script.json"), str(voice), str(out / "long.mp4")],
                   check=True, cwd=HERE)
    for i, sh in enumerate(script.get("shorts", []), 1):
        subprocess.run([py, str(HERE / "engine_long.py"), str(d / "script.json"), str(voice),
                        str(out / f"short_{i}.mp4"), "--short", ",".join(sh["segments"])], check=True, cwd=HERE)
    for f in out.glob("*.timeline.json"):
        f.unlink()
    meta = {"long": {"title": script["title"], "description": script.get("description", ""),
                     "tags": script.get("tags", [])},
            "shorts": [{"file": f"short_{i}.mp4", "title": f"{sh['name']} #shorts",
                        "description": f"{sh['name']} | Full video: {script['title']}\n\n" +
                                       " ".join(t for t in script.get("description", "").split() if t.startswith("#")),
                        "tags": script.get("tags", [])}
                       for i, sh in enumerate(script.get("shorts", []), 1)]}
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy(d / "SCRIPT.md", out)
    (out / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "README.txt").write_text(README_VIDEO.format(title=script["title"], privacy=CONFIG["youtube"]["privacy"]),
                                    encoding="utf-8")
    drive_up(out, f"1_review/{folder(e, 'Video')}")
    st = load(); e = get(st, code)
    e.update(status="video_review", notes="", built_at=now().isoformat())
    save(st)
    log(f"{code}: videos ready for review → Drive 1_review/{folder(e, 'Video')}")


def publish(e):
    from factory import youtube
    stage, name = find(e, "Video")
    tmp = WORK / "publish" / e["code"]
    shutil.rmtree(tmp, ignore_errors=True)
    drive_down(f"{stage}/{name}", tmp)
    meta = json.loads((tmp / "metadata.json").read_text(encoding="utf-8"))
    done = e.setdefault("youtube", {})
    cfg = {"youtube": CONFIG["youtube"]}
    if "long" not in done:
        done["long"] = youtube.upload(tmp / "long.mp4", meta["long"], cfg)
    for sh in meta["shorts"]:
        if sh["file"] not in done:
            done[sh["file"]] = youtube.upload(tmp / sh["file"], sh, cfg)
    drive_move(f"{stage}/{name}", f"4_published/{name}")
    e.update(status="published", notes="", published_at=now().isoformat())
    log(f"{e['code']}: published {done}")


def tick():
    """Look at Drive, move every episode one step, write the next script when it's time.
    Prints build=EX.. for the workflow's build job."""
    st = load()
    to_build = []
    for e in st["episodes"]:
        try:
            if e["status"] == "script_review":
                stage, name = find(e, "Script")
                if stage == "2_approved":
                    drive_move(f"2_approved/{name}", f"4_published/{name}")
                    e.update(status="building", notes="")
                    to_build.append(e["code"])
                elif stage == "3_rejected":
                    note = drive_read(f"3_rejected/{name}/note.txt").strip()
                    drive_move(f"3_rejected/{name}", f"3_rejected/_old/{name} {now():%Y%m%d-%H%M}")
                    write_script(e, note or "Make it clearer and more interesting.")
            elif e["status"] == "building" and e.get("retry_build"):
                to_build.append(e["code"]); e.pop("retry_build")
            elif e["status"] == "video_review":
                stage, name = find(e, "Video")
                if stage == "2_approved":
                    publish(e)
                elif stage == "3_rejected":
                    note = drive_read(f"3_rejected/{name}/note.txt").strip()
                    e.update(status="video_rejected", notes=note or "rejected without a note")
                    log(f"{e['code']}: videos rejected: {e['notes']}")
        except Exception as ex:  # keep going with the others; retried next tick
            e["notes"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            log(f"{e['code']}: error: {ex}")
    open_ = [e for e in st["episodes"] if e["status"] in ("script_review", "building", "video_review")]
    last = max((e.get("script_at", "") for e in st["episodes"]), default="")
    due = not last or now() - datetime.fromisoformat(last) >= timedelta(days=CONFIG["days_between_scripts"])
    nxt = next((e for e in st["episodes"] if e["status"] == "todo"), None)
    if nxt and due and len(open_) < CONFIG["max_open"]:
        try:
            write_script(nxt)
        except Exception as ex:
            nxt["notes"] = f"script: {str(ex)[:300]}"
            log(f"{nxt['code']}: script failed: {ex}")
    save(st)
    to_build += [c for c in os.environ.get("EXTRA_BUILD", "").split(",") if c and c not in to_build]  # test runs
    line = f"build={','.join(to_build)}"
    log(line)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(line + "\n")


def status():
    for e in load()["episodes"]:
        log(f"{e['code']}  {e['status']:<15} {e['topic'][:45]:<45} {e.get('notes', '')[:60]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "tick":
        tick()
    elif cmd == "build":
        for code in sys.argv[2].split(","):
            try:
                build(code)
            except Exception as ex:
                st = load(); get(st, code)["notes"] = f"build: {str(ex)[:300]}"; save(st)
                raise
    else:
        status()
