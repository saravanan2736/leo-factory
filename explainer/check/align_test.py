import json, sys
sys.path.insert(0, ".")
import tts_gemini as g
script = json.load(open("test_4stroke/script.json", encoding="utf-8"))
truth = [0.0, 6.24, 11.90, 20.30, 28.37, 39.41, 48.36, 56.23]
m = g._models("text")[0]
starts = g.align("check/edge_full.wav", [s["text"] for s in script["segments"]], m)
cuts = g.split_points(starts, g.silences("check/edge_full.wav"))
for t, s, c in zip(truth[1:], starts[1:], cuts):
    print(f"ALIGN true {t:6.2f}  gemini {s:6.2f}  snapped {c:6.2f}  diff {c - t:+.2f}")
