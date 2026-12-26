"""Runs ON THE RIG (copied there by ma/vo.py into rdstage\\manim\\, next to nothing of Crust's). Same call as Crust's
rdstage\\crust\\tts_any.py - the ElevenLabs key never leaves the rig (reaction-desk aivo.el_key()) - but the model is an argument
(tts_any.py always sends eleven_v4) and the neighbouring parts' text goes along (previous_text / next_text) so a Short read in
several parts keeps one flow.

    python tts_ma.py <voice_id> <model_id> <speed> <stability> <abs text file> <abs out prefix> [<abs prev text file>|-] [<abs next text file>|-]
Writes <out>.mp3 (mp3_44100_192) + <out>.align.json (character stamps) and prints one line."""
import base64, json, os, sys, urllib.request

RD = r"C:\Users\Grant\Documents\Sourcing Pipeline\reaction-desk"
sys.path.insert(0, RD)
os.chdir(RD)
import aivo

voice, model, speed, stab, src, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5], sys.argv[6]
prev = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != "-" else None
nxt = sys.argv[8] if len(sys.argv) > 8 and sys.argv[8] != "-" else None
rd = lambda p: open(p, encoding="utf-8").read().strip()
text = rd(src)
body = {"text": text, "model_id": model,
        "voice_settings": {"stability": stab, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True, "speed": speed}}
if prev:
    body["previous_text"] = rd(prev)[-600:]
if nxt:
    body["next_text"] = rd(nxt)[:600]
req = urllib.request.Request("https://api.elevenlabs.io/v1/text-to-speech/%s/with-timestamps?output_format=mp3_44100_192" % voice,
                             data=json.dumps(body).encode(), headers={"xi-api-key": aivo.el_key(), "Content-Type": "application/json"})
d = json.loads(urllib.request.urlopen(req, timeout=300).read())
open(out + ".mp3", "wb").write(aivo.strip_mark(base64.b64decode(d["audio_base64"]), model))
json.dump(d.get("alignment") or d.get("normalized_alignment"), open(out + ".align.json", "w"))
print(os.path.basename(out), model, "chars", len(text), "secs", (d.get("alignment") or {}).get("character_end_times_seconds", [0])[-1])
