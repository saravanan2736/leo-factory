"""Scarf and Bolts explainer factory: topic → script → voice + videos (you approve) → YouTube.

Runs on GitHub Actions; the laptop can be off. You only check the finished videos, in Google Drive
(folder ScarfAndBolts):

  1_review/      new videos waiting for you: "EX002 Video - ..."
  2_approved/    move the folder here = yes → uploaded to YouTube
  3_rejected/    move it here = no, with a note.txt saying why → script rewritten with your note, videos re-made
  4_published/   archive

    python explainer/factory.py tick            # every few hours: check Drive, write the next script
    python explainer/factory.py build EX002     # voice + 3 Shorts → Drive 1_review
    python explainer/factory.py status
"""
import json
import re
import os
import shutil
import subprocess
import sys
import time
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
    "long_video": False,            # Shorts only: the long videos got no views (True = also a 5-minute video)
    "hours_between_scripts": 6,     # a new episode every 6 hours (YouTube allows ~6 uploads/day; extra approved videos upload the next day)
    "realistic": True,              # realistic 3D look (library dataset on Kaggle); False = the older drawn look
    "render_on": "kaggle",          # kaggle = free Kaggle notebook; github = render inside the build job
    "max_open": 6,                  # episodes in progress at once (script or video waiting for you)
    "youtube": {"enabled": True, "privacy": "public", "schedule_hour_utc": 12,
                "category_id": "27", "made_for_kids": False},   # 27 = Education
    "instagram": {"enabled": True, "hours_between_reels": 4},   # approved Shorts go out as Reels, one at a time
}
README_VIDEO = """NEW VIDEOS: {title}

short_*.mp4 = the Shorts.  check.json = word check of the narration.
  Good?  Move this whole folder to 2_approved  → uploaded to YouTube ({privacy}).
  Not good?  Move it to 3_rejected with a note.txt (what's wrong) → script rewritten, videos re-made.
"""


def now():
    return datetime.now(timezone.utc)


def quota_reset():
    """Gemini's free daily limits reset at midnight Pacific time (07:00 or 08:00 UTC); 08:20 UTC is safely after."""
    t = now().replace(hour=8, minute=20, second=0, microsecond=0)
    return t if t > now() else t + timedelta(days=1)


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


def drive_down(rel, local, check=True):
    Path(local).mkdir(parents=True, exist_ok=True)
    rclone("copy", dpath(rel), local, check=check)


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
    """engine episodes use the hand-drawn engine scenes; "pics" episodes (any topic) use AI pictures."""
    if not CONFIG["long_video"]:
        import shorts_writer as writer
    elif e.get("format") == "pics":
        import pics_writer as writer
    elif e.get("format") == "pc":
        import pc_writer as writer
    elif e.get("format") == "world":   # any subject, code-drawn
        import world_writer as writer
    else:
        import writer
    log(f"{e['code']}: writing {e.get('format', 'engine')} script for '{e['topic']}'")
    args = (e["topic"], e.get("angle", ""), note)
    s = writer.write(*args) if CONFIG["long_video"] else writer.write(e.get("format", "engine"), *args)
    d = EPISODES / e["code"]
    d.mkdir(parents=True, exist_ok=True)
    (d / "script.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "SCRIPT.md").write_text(writer.to_markdown(s), encoding="utf-8")
    e.update(status="building", title=s["title"], notes="", script_at=now().isoformat())
    log(f"{e['code']}: script written ({len(s['segments'])} scenes) → building the videos")


def _voice(code):
    """Narration for an episode: reuse the one in Drive if an earlier build made it, else make it with Gemini."""
    import tts_gemini
    d = EPISODES / code
    voice = WORK / code / "voice"
    voice.mkdir(parents=True, exist_ok=True)
    drive_down(f"0_work/{code}/voice", voice, check=False)   # not there on a first build
    if not (voice / "timing.json").exists():
        tts_gemini.main(str(d / "script.json"), CONFIG["voice"], str(voice))
        drive_up(voice, f"0_work/{code}/voice")
    else:
        log(f"{code}: reusing the narration from Drive")
    return voice


def _render_here(code, voice, out):
    """Fallback when Kaggle can't take the job: render on this machine (slow on GitHub, uses its minutes)."""
    d = EPISODES / code
    script = json.loads((d / "script.json").read_text(encoding="utf-8"))
    py = sys.executable
    rend = str(HERE / {"pc": "pc.py", "world": "world.py"}.get(script.get("format"), "engine_long.py"))
    if not script.get("shorts_only"):
        subprocess.run([py, rend, str(d / "script.json"), str(voice), str(out / "long.mp4")], check=True, cwd=HERE)
    for i, sh in enumerate(script.get("shorts", []), 1):
        subprocess.run([py, rend, str(d / "script.json"), str(voice),
                        str(out / f"short_{i}.mp4"), "--short", ",".join(sh["segments"])], check=True, cwd=HERE)
    shutil.copy(voice / "check.json", out / "check.json")


def build(code):
    """Voice here, then the render goes to a free Kaggle notebook (collected later by tick).
    If Kaggle can't take it, render here and finish straight away."""
    voice = _voice(code)
    st = load(); e = get(st, code)
    if CONFIG["render_on"] == "kaggle":
        try:
            import kaggle_render
            ref = kaggle_render.start(code, EPISODES / code / "script.json", voice, CONFIG["realistic"])
            e.update(status="rendering", notes="", kaggle=ref, render_started=now().isoformat())
            save(st)
            log(f"{code}: rendering on Kaggle ({ref}); this job waits for it")
            return
        except Exception as ex:
            log(f"{code}: Kaggle failed ({ex}); rendering on GitHub instead")
    out = WORK / code / "out"
    shutil.rmtree(out, ignore_errors=True); out.mkdir(parents=True)
    _render_here(code, voice, out)
    finish(e, out)
    save(st)


def wait_and_collect(codes, minutes):
    """Stay in the build job until Kaggle finishes, then put the videos in Drive straight away.
    GitHub's scheduled checks are sometimes skipped for hours, so don't rely on them for this.
    Anything still rendering when time runs out is left for the next check."""
    import time, kaggle_render
    end = time.time() + minutes * 60
    while True:
        st = load()
        waiting = [get(st, c) for c in codes if get(st, c)["status"] == "rendering"]
        if not waiting or time.time() > end:
            break
        time.sleep(120)
        for e in waiting:
            try:
                state = kaggle_render.status(e["kaggle"])
                age = now() - datetime.fromisoformat(e["render_started"])
                log(f"{e['code']}: Kaggle {state} ({age.total_seconds() / 60:.0f} min)")
                if state == "complete":
                    collect(e)
                elif state == "error":
                    e["notes"] = "Kaggle render error; the next check retries"
                    codes = [c for c in codes if c != e["code"]]
            except Exception as ex:  # leave it to the next check
                e["notes"] = f"{type(ex).__name__}: {str(ex)[:300]}"
                log(f"{e['code']}: error while waiting: {ex}")
                codes = [c for c in codes if c != e["code"]]
        save(st)
    for e in waiting:
        log(f"{e['code']}: still rendering; the next check collects it")


def collect(e):
    """A Kaggle render finished: fetch the videos and put them up for review."""
    import kaggle_render
    out = kaggle_render.download(e["kaggle"], WORK / e["code"] / "out")
    done = json.loads((out / "done.json").read_text()) if (out / "done.json").exists() else {}
    script = json.loads((EPISODES / e["code"] / "script.json").read_text(encoding="utf-8"))
    want = [] if script.get("shorts_only") else ["long.mp4"]
    want += [f"short_{i}.mp4" for i in range(1, len(script.get("shorts", [])) + 1)]
    missing = [f for f in want if not (out / f).exists()]
    if missing:
        raise RuntimeError(f"Kaggle render is missing {missing}: {done}")
    log(f"{e['code']}: Kaggle render took {done.get('minutes')} min: {done.get('results')}")
    e.pop("look", None)
    if CONFIG["realistic"] and done.get("older_look"):
        e["look"] = "older look: " + ", ".join(done["older_look"])
        log(f"{e['code']}: WARNING, made in the older look: {done['older_look']}")
    finish(e, out)


CHANNEL_TAGS = {   # added to every video's own hashtags (YouTube ignores ALL hashtags if there are more than 15)
    "common": ["#ScarfAndBolts", "#Tamil", "#HowItWorks", "#TamilExplainer", "#LearnInTamil"],
    "pc": ["#TamilTech", "#Computer", "#TechTamil", "#PCHardware"],
    "world": ["#ScienceTamil", "#TamilFacts", "#Science", "#GeneralKnowledge"],
    "engine": ["#BikeEngine", "#TamilAutomobile", "#Bike", "#Mechanic"],
}
CHANNEL_KEYWORDS = {
    "common": ["scarf and bolts", "tamil explainer", "how it works tamil", "தமிழ்", "தமிழ் விளக்கம்"],
    "pc": ["computer tamil", "tech tamil", "computer basics tamil", "pc hardware tamil"],
    "world": ["science tamil", "tamil facts", "general knowledge tamil", "how things work tamil"],
    "engine": ["bike engine tamil", "bike mechanic tamil", "two wheeler tamil", "engine explained tamil"],
}


def hashtags(script, short=False):
    """The video's own hashtags first (the first 3 show above the title), then the channel's; max 15."""
    fmt = script.get("format") if script.get("format") in ("pc", "world") else "engine"
    own = [t for t in script.get("description", "").split() if t.startswith("#")]
    extra = ["#shorts", "#ytshorts"] if short else []
    out = []
    for t in own[:6] + extra + CHANNEL_TAGS[fmt] + CHANNEL_TAGS["common"] + own[6:]:
        if t.lower() not in (x.lower() for x in out):
            out.append(t)
    return out[:15]


def description(script, short=None):
    strip = lambda s: re.sub(r"(\s*#\w+)+\s*$", "", s or "").strip()   # noqa: E731
    text = strip(script.get("description"))
    if short and script.get("shorts_only"):
        text = f"{short['name']}\n{strip(short.get('description')) or text}"
    elif short:
        text = f"{short['name']} | Full video on the channel: {script['title']}"
    return text + "\n\n" + " ".join(hashtags(script, bool(short)))


def keywords(script):
    """YouTube tags: the script's own, then the channel's, within YouTube's 500-character limit."""
    fmt = script.get("format") if script.get("format") in ("pc", "world") else "engine"
    out, size = [], 0
    for t in script.get("tags", []) + CHANNEL_KEYWORDS[fmt] + CHANNEL_KEYWORDS["common"]:
        if t.lower() in (x.lower() for x in out) or size + len(t) + 3 > 480:
            continue
        out.append(t); size += len(t) + 3
    return out


def finish(e, out):
    """Add metadata + script to the rendered videos and upload the folder to Drive 1_review."""
    code = e["code"]
    d = EPISODES / code
    script = json.loads((d / "script.json").read_text(encoding="utf-8"))
    for f in list(out.iterdir()):
        if f.suffix in (".log",) or f.name in ("done.json",) or f.name.endswith(".timeline.json"):
            f.unlink()
    meta = {"shorts": [{"file": f"short_{i}.mp4", "title": f"{sh['name']} #shorts",
                        "description": description(script, sh), "tags": keywords(script)}
                       for i, sh in enumerate(script.get("shorts", []), 1) if (out / f"short_{i}.mp4").exists()]}
    if (out / "long.mp4").exists():
        meta["long"] = {"title": script["title"], "description": description(script), "tags": keywords(script)}
    (out / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copy(d / "SCRIPT.md", out)
    (out / "README.txt").write_text(README_VIDEO.format(title=script["title"], privacy=CONFIG["youtube"]["privacy"]),
                                    encoding="utf-8")
    if folder(e, "Video") in drive_dirs("1_review"):   # an older build of this episode: replace it completely
        rclone("purge", dpath(f"1_review/{folder(e, 'Video')}"), check=False)
    drive_up(out, f"1_review/{folder(e, 'Video')}")
    e.update(status="video_review", notes="", tries=0, built_at=now().isoformat())
    log(f"{code}: videos ready for review → Drive 1_review/{folder(e, 'Video')}")


def _youtube():
    """The v1 uploader lives in the package ROOT/factory, whose name clashes with this file: load it by path."""
    import importlib, importlib.util
    if "leo_factory" not in sys.modules:
        spec = importlib.util.spec_from_file_location("leo_factory", ROOT / "factory" / "__init__.py",
                                                      submodule_search_locations=[str(ROOT / "factory")])
        mod = importlib.util.module_from_spec(spec); sys.modules["leo_factory"] = mod; spec.loader.exec_module(mod)
    return importlib.import_module("leo_factory.youtube")


def publish(e):
    youtube = _youtube()
    stage, name = find(e, "Video")
    tmp = WORK / "publish" / e["code"]
    shutil.rmtree(tmp, ignore_errors=True)
    drive_down(f"{stage}/{name}", tmp)
    meta = json.loads((tmp / "metadata.json").read_text(encoding="utf-8"))
    done = e.setdefault("youtube", {})
    cfg = {"youtube": CONFIG["youtube"]}
    if CONFIG["long_video"] and "long" in meta and "long" not in done:
        done["long"] = youtube.upload(tmp / "long.mp4", meta["long"], cfg)
    for sh in meta["shorts"]:
        if sh["file"] not in done:
            done[sh["file"]] = youtube.upload(tmp / sh["file"], sh, cfg)
    drive_move(f"{stage}/{name}", f"4_published/{name}")
    e.update(status="published", notes="", published_at=now().isoformat())
    e.setdefault("instagram", {"todo": [sh["file"] for sh in meta["shorts"]], "done": {}})
    log(f"{e['code']}: published {done}")


def post_reel(st, code=None):
    """Post the next approved Short as an Instagram Reel (oldest episode first), at most one every few hours."""
    import instagram
    cfg = CONFIG["instagram"]
    if not code:
        if not (cfg["enabled"] and os.environ.get("IG_TOKEN")):
            return
        last = st.get("instagram_last")
        if last and now() - datetime.fromisoformat(last) < timedelta(hours=cfg["hours_between_reels"], minutes=-20):
            return
    e = next((x for x in st["episodes"] if (not code or x["code"] == code) and x.get("instagram", {}).get("todo")), None)
    if not e:
        log("instagram: nothing waiting")
        return
    ig, f = e["instagram"], e["instagram"]["todo"][0]
    name = folder(e, "Video")
    tmp = WORK / "instagram" / e["code"]
    shutil.rmtree(tmp, ignore_errors=True)
    rclone("copy", dpath(f"4_published/{name}"), tmp, "--include", f, "--include", "metadata.json")
    meta = json.loads((tmp / "metadata.json").read_text(encoding="utf-8"))
    short = next(s for s in meta["shorts"] if s["file"] == f)
    client = instagram.IG(drive_read, drive_up)
    url, cleanup = instagram.public_link(tmp / f, f"ig-{e['code'].lower()}-{f.split('.')[0].replace('_', '')}")
    try:
        mid = client.post_reel(url, instagram.caption_for(short))
        ig["done"][f] = mid
        ig["todo"].pop(0)
        ig.pop("error", None)
        log(f"{e['code']}: {f} posted to Instagram ({mid})")
    except Exception as ex:
        ig["fails"] = ig.get("fails", 0) + 1
        ig["error"] = str(ex)[:300]
        if ig["fails"] >= 3:                       # don't get stuck on one video
            ig.setdefault("failed", []).append(ig["todo"].pop(0))
            ig["fails"] = 0
        raise
    finally:
        cleanup()
        st["instagram_last"] = now().isoformat()


def check_drive():
    """Stop loudly when Drive can't be reached (a dead key would otherwise look like "nothing to do")."""
    r = rclone("lsf", "--dirs-only", CONFIG["remote"], capture=True, check=False)
    dirs = [x for x in r.stdout.splitlines() if x.strip()]
    if r.returncode or "1_review/" not in dirs:
        raise RuntimeError(f"Google Drive can't be reached: {(r.stderr or '')[-400:]}")
    log(f"Drive OK ({len(dirs)} folders), {'SHARED rclone key' if 'shared Google Drive client_id' in (r.stderr or '') else 'own key'}")


def tick():
    """Look at Drive, move every episode one step, write the next script when it's time.
    Prints build=EX.. for the workflow's build job."""
    check_drive()
    st = load()
    to_build = []
    for e in st["episodes"]:
        try:
            if e["status"] == "building" and e.get("notes", "").startswith("build:") and e.get("tries", 0) < 2:
                if e.get("retry_after") and now() < datetime.fromisoformat(e["retry_after"]):
                    continue                                 # waiting for Gemini's daily quota to reset
                e.pop("retry_after", None)
                e["tries"] = e.get("tries", 0) + 1          # a failed build is tried again (twice at most)
                to_build.append(e["code"])
            elif e["status"] == "rendering":
                import kaggle_render
                state = kaggle_render.status(e["kaggle"])
                age = now() - datetime.fromisoformat(e["render_started"])
                log(f"{e['code']}: Kaggle render {state} ({age.total_seconds() / 60:.0f} min)")
                if state == "complete":
                    collect(e)
                elif state == "error" or age > timedelta(hours=10):
                    e["tries"] = e.get("tries", 0) + 1
                    if e["tries"] <= 2:                      # start the render again (voice is reused)
                        e.update(status="building", notes="build: Kaggle render failed, retrying")
                        to_build.append(e["code"])
                    else:
                        e.update(status="building", notes="build: Kaggle render failed 2 times")
            elif e["status"] == "video_review":
                stage, name = find(e, "Video")
                if stage == "2_approved":
                    publish(e)
                elif stage == "3_rejected":  # rewrite the script with the note, make new voice + videos
                    note = drive_read(f"3_rejected/{name}/note.txt").strip() or "Make it clearer and more interesting."
                    drive_move(f"3_rejected/{name}", f"3_rejected/_old/{name} {now():%Y%m%d-%H%M}")
                    rclone("purge", dpath(f"0_work/{e['code']}"), check=False)
                    log(f"{e['code']}: videos rejected ({note}) → rewriting")
                    write_script(e, note)
                    to_build.append(e["code"])
        except Exception as ex:  # keep going with the others; retried next tick
            e["notes"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            log(f"{e['code']}: error: {ex}")
    try:
        post_reel(st)
    except Exception as ex:
        log(f"instagram: error: {ex}")
    open_ = [e for e in st["episodes"] if e["status"] in ("building", "rendering", "video_review")]
    last = max((e.get("script_at", "") for e in st["episodes"]), default="")
    due = not last or now() - datetime.fromisoformat(last) >= timedelta(hours=CONFIG["hours_between_scripts"],
                                                                       minutes=-30)  # hourly checks; small slack so GitHub start delays do not skip a day
    nxt = next((e for e in st["episodes"] if e["status"] == "todo"), None)
    quota_wait = any(e.get("retry_after") or (e["code"] in to_build and "quota" in e.get("notes", ""))
                     for e in open_ if e["status"] == "building")
    if nxt and due and len(open_) < CONFIG["max_open"] and not quota_wait:   # one voice at a time when quota is short
        try:
            write_script(nxt)
            to_build.append(nxt["code"])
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


def set_visibility(privacy, codes):
    """Change the YouTube visibility of already-uploaded episodes, then report what YouTube actually shows."""
    import requests
    assert privacy in ("public", "unlisted", "private"), privacy
    yt = _youtube()
    token = yt.access_token()
    h = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    st = load()
    for code in codes:
        e = get(st, code)
        for name, vid in (e.get("youtube") or {}).items():
            r = requests.put("https://www.googleapis.com/youtube/v3/videos?part=status", headers=h, timeout=60,
                             json={"id": vid, "status": {"privacyStatus": privacy, "selfDeclaredMadeForKids": False,
                                                         "containsSyntheticMedia": True}})
            msg = "" if r.status_code == 200 else f" (update HTTP {r.status_code}: {r.text[:200]})"
            g = requests.get("https://www.googleapis.com/youtube/v3/videos", headers=h, timeout=60,
                             params={"part": "status", "id": vid}).json()
            items = g.get("items") or [{}]
            now_ = items[0].get("status", {})
            log(f"{code} {name} https://youtu.be/{vid}: now {now_.get('privacyStatus')}"
                f" (upload status {now_.get('uploadStatus')}, rejection {now_.get('rejectionReason')}){msg}")


def kaggle_test(code):
    """Render an existing episode on Kaggle end to end and drop the result in Drive 0_work/<code>/kaggle_test."""
    import time, kaggle_render
    voice = _voice(code)
    ref = kaggle_render.start(code, EPISODES / code / "script.json", voice)
    t0 = time.time()
    while True:
        time.sleep(60)
        state = kaggle_render.status(ref)
        log(f"{code}: Kaggle {state} ({(time.time() - t0) / 60:.0f} min)")
        if state in ("complete", "error"):
            break
    out = kaggle_render.download(ref, WORK / code / "kaggle_test")
    for f in sorted(out.iterdir()):
        log(f"   {f.name}: {f.stat().st_size / 1e6:.1f} MB")
    if (out / "long.mp4.log").exists():
        log("long.mp4.log tail:", (out / "long.mp4.log").read_text(errors="replace")[-800:])
    drive_up(out, f"0_work/{code}/kaggle_test")
    if state != "complete":
        raise RuntimeError("Kaggle render failed")


def pics_test(topic, angle=""):
    """Whole picture-episode pipeline on one topic → Drive 0_work/pics_test (the episode list is not touched)."""
    import time, kaggle_render, pics_writer, tts_gemini
    code = "PT" + now().strftime("%m%d%H%M")
    d = WORK / code / "script"; d.mkdir(parents=True, exist_ok=True)
    s = pics_writer.write(topic, angle)
    (d / "script.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (d / "SCRIPT.md").write_text(pics_writer.to_markdown(s), encoding="utf-8")
    drive_up(d, f"0_work/pics_test/{code}")
    log(f"{code}: script written: {s['title']} ({len(s['segments'])} scenes)")
    voice = WORK / code / "voice"; voice.mkdir(parents=True, exist_ok=True)
    tts_gemini.main(str(d / "script.json"), CONFIG["voice"], str(voice))
    drive_up(voice, f"0_work/pics_test/{code}/voice")
    ref = kaggle_render.start(code, d / "script.json", voice)
    t0 = time.time()
    while True:
        time.sleep(90)
        state = kaggle_render.status(ref)
        log(f"{code}: Kaggle {state} ({(time.time() - t0) / 60:.0f} min)")
        if state in ("complete", "error"):
            break
    out = kaggle_render.download(ref, WORK / code / "out")
    for f in sorted(out.iterdir()):
        log(f"   {f.name}: {f.stat().st_size / 1e6:.1f} MB")
        if f.suffix == ".log":
            log(f.read_text(errors="replace")[-600:])
    drive_up(out, f"0_work/pics_test/{code}")


def status():
    for e in load()["episodes"]:
        log(f"{e['code']}  {e['status']:<15} {e['topic'][:45]:<45} {e.get('notes', '')[:60]}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "tick":
        tick()
    elif cmd == "build":
        started = os.environ.get("JOB_STARTED")  # epoch seconds; the job is killed at 330 min
        left = lambda: max(0, 300 - ((time.time() - float(started)) / 60 if started else 0))   # noqa: E731
        codes = [c.strip() for c in sys.argv[2].split(",") if c.strip()]
        for n, code in enumerate(codes):
            if n and n % 3 == 0:                 # three at a time: Kaggle runs only a few notebooks at once
                wait_and_collect(codes[n - 3:n], minutes=left())
            try:
                build(code)
            except Exception as ex:
                st = load(); e = get(st, code)
                e["notes"] = f"build: {str(ex)[:300]}"
                if "quota" in str(ex).lower():   # Gemini's free daily limit: try again after it resets
                    e["retry_after"] = quota_reset().isoformat()
                    e["tries"] = max(0, e.get("tries", 0) - 1)   # not the episode's fault
                    log(f"{code}: Gemini voice quota used up; trying again after {e['retry_after']}")
                save(st)
                raise
        wait_and_collect(codes, minutes=left())
    elif cmd == "library":     # realistic 3D clips: Drive 0_library → private Kaggle dataset used by every render
        import kaggle_render
        lib = WORK / "library"
        drive_down("0_library", lib)
        kaggle_render.upload_library(lib)
    elif cmd == "pics_test":
        pics_test(*sys.argv[2:4])
    elif cmd == "kaggle_test":
        kaggle_test(sys.argv[2])
    elif cmd == "ig_test":   # check the Instagram token; with an episode code, post its next Reel right now
        import instagram
        print(instagram.IG(drive_read, drive_up).me())
        if len(sys.argv) > 2 and sys.argv[2] != "me":
            st = load()
            try:
                post_reel(st, sys.argv[2])
            finally:
                save(st)
    elif cmd == "visibility":
        set_visibility(sys.argv[2], sys.argv[3].split(","))
    else:
        status()
