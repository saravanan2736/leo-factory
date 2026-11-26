"""Edits shots + voice + music + captions into the final vertical video with FFmpeg."""
from pathlib import Path

from .util import ROOT, ffmpeg, log, media_duration

MUSIC_EXT = (".mp3", ".m4a", ".wav", ".ogg")


def _segment(i, shot, media, voice, dur, out: Path, cfg):
    v = cfg["video"]
    W, H, fps = v["width"], v["height"], v["fps"]
    frames = max(1, round(dur * fps))
    if media["clip"]:
        vin = ["-i", str(media["clip"])]
        vf = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase:flags=lanczos,crop={W}:{H},"
              f"fps={fps},tpad=stop_mode=clone:stop_duration={dur},trim=duration={dur},"
              f"setpts=PTS-STARTPTS,format=yuv420p[v]")
    else:  # "motion comic": slow zoom / pan over the still
        vin = ["-i", str(media["image"])]
        BW, BH = W * 3 // 2 // 2 * 2, H * 3 // 2 // 2 * 2
        motion = ("in", "out", "pan")[i % 3]
        if motion == "in":
            z, x, y = f"1+0.15*on/{frames}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        elif motion == "out":
            z, x, y = f"1.15-0.15*on/{frames}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        else:
            z, x, y = "1.12", f"(iw-iw/zoom)*on/{frames}", "ih/2-(ih/zoom/2)"
        vf = (f"[0:v]scale={BW}:{BH}:force_original_aspect_ratio=increase,crop={BW}:{BH},"
              f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={W}x{H}:fps={fps},"
              f"trim=duration={dur},setpts=PTS-STARTPTS,format=yuv420p[v]")
    if voice:
        ain = ["-i", str(voice)]
        af = (f"[1:a]aresample=44100,aformat=channel_layouts=stereo,adelay=250|250,"
              f"apad,atrim=duration={dur}[a]")
    else:
        ain = ["-f", "lavfi", "-t", f"{dur}", "-i", "anullsrc=r=44100:cl=stereo"]
        af = f"[1:a]atrim=duration={dur}[a]"
    ffmpeg(*vin, *ain, "-filter_complex", f"{vf};{af}", "-map", "[v]", "-map", "[a]",
           "-t", f"{dur}", "-r", str(fps), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-ar", "44100", str(out))


def _ass_time(t: float) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _write_ass(script, durations, path: Path, cfg):
    v, c = cfg["video"], cfg["captions"]
    lines = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {v['width']}", f"PlayResY: {v['height']}", "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Cap,{c['font']},{c['size']},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,"
        f"-1,0,0,0,100,100,0,0,1,6,2,2,80,80,{c['margin_bottom']},1", "",
        "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    t = 0.0
    for shot, dur in zip(script["shots"], durations):
        text = shot["caption"].replace("{", "(").replace("}", ")").replace("\n", " ")
        if text:
            lines.append(f"Dialogue: 0,{_ass_time(t + 0.15)},{_ass_time(t + dur - 0.1)},Cap,,0,0,0,,"
                         f"{{\\fad(150,150)}}{text}")
        t += dur
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pick_music(mood: str):
    folder = ROOT / "assets" / "music"
    tracks = sorted(p for p in folder.glob("*") if p.suffix.lower() in MUSIC_EXT)
    if not tracks:
        return None
    matching = [p for p in tracks if mood.lower() in p.stem.lower()]
    pool = matching or tracks
    return pool[sum(map(ord, mood)) % len(pool)]


def build(script: dict, media: dict, voices: dict, ep_dir: Path, cfg: dict) -> Path:
    seg_dir = ep_dir / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    durations = []
    for i, shot in enumerate(script["shots"]):
        voice = voices.get(shot["id"])
        dur = float(shot["duration"])
        if voice:
            dur = max(dur, media_duration(voice) + 0.6)
        dur = round(dur, 2)
        durations.append(dur)
        _segment(i, shot, media[shot["id"]], voice, dur, seg_dir / f"seg{shot['id']:02d}.mp4", cfg)
    total = sum(durations)
    log.info("Edited %d segments, %.1f s total", len(durations), total)

    (ep_dir / "concat.txt").write_text(
        "".join(f"file 'segments/seg{s['id']:02d}.mp4'\n" for s in script["shots"]), encoding="utf-8")
    ffmpeg("-f", "concat", "-safe", "0", "-i", "concat.txt", "-c", "copy", "joined.mp4", cwd=ep_dir)
    _write_ass(script, durations, ep_dir / "captions.ass", cfg)

    music = pick_music(script.get("mood", "funny"))
    args = ["-i", "joined.mp4"]
    fc = "[0:v]ass=captions.ass[v]"
    if music:
        args += ["-stream_loop", "-1", "-i", str(music.resolve())]
        vol = cfg["audio"]["music_volume"]
        fc += (f";[1:a]volume={vol},afade=t=in:d=1,afade=t=out:st={max(total - 2, 0):.2f}:d=2[m];"
               f"[0:a][m]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[a]")
        amap = "[a]"
    else:
        amap = "0:a"
    ffmpeg(*args, "-filter_complex", fc, "-map", "[v]", "-map", amap, "-t", f"{total:.2f}",
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "final.mp4", cwd=ep_dir)
    log.info("Final video: %s (music: %s)", ep_dir / "final.mp4", music.name if music else "none")
    return ep_dir / "final.mp4"
