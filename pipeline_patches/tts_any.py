"""tts_any.py - the ONE TTS call of every Crust / One Piece Short (rig: C:/Users/Grant/rdstage/crust/tts_any.py; this file = the source copy).

    python tts_any.py <voice_id> <speed> <stability> <text file> <out stem>   -> <out stem>.mp3 + <out stem>.align.json

Model: always eleven_v4. (Nov 24, VOICE-QA) every call carries the One Piece pronunciation dictionary (dict.json, pronounce.py + lexicon.json
beside this file; source onepiece/voices/): names / attacks / Japanese words are said the dub's way; stretched names ("Luffyyyy") go out in
IPA. The stamps written are on the ORIGINAL text (same characters as the script). TTS_LEVEL=1 / 2 = stronger (pronounce.prep), TTS_PLAIN=1 = off.
(Nov 24) CUT-OFF GATE: about 1 take in 10 comes back ending while the voice still sounds (the last sound chopped by ElevenLabs): such a take is
asked again (TTS_RETRY, default 3 more; a soft ending is also sent a trailing "..."), the cleanest one is kept, "END CUT" is printed if none is clean.
A missing pronounce.py / dictionary never stops a voice: it falls back to the plain text and says so. Old file: tts_any_pre_voiceqa1124.py"""
import base64, json, os, sys, time, urllib.error, urllib.request

RD = r"C:\Users\Grant\Documents\Sourcing Pipeline\reaction-desk"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, RD)
_cwd = os.getcwd(); os.chdir(RD)
import aivo  # noqa: E402  (holds the ElevenLabs key)
os.chdir(_cwd)
sys.path.insert(0, HERE)
PR = None
if os.environ.get("TTS_PLAIN") != "1":
    try:
        import pronounce as PR
    except Exception as e:
        print("pronounce OFF: %r" % e)

vid, speed, stab, src, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
text = open(src, encoding="utf-8").read().strip()
sent = PR.prep(text, int(os.environ.get("TTS_LEVEL") or 0)) if PR else text
loc = PR.locators() if PR else []
stab = float(os.environ.get("TTS_STAB") or stab)


def ask(t, locs):
    body = {"text": t, "model_id": "eleven_v4", "voice_settings": {"stability": stab, "similarity_boost": 0.75, "speed": speed}}
    if locs: body["pronunciation_dictionary_locators"] = locs
    url = "https://api.elevenlabs.io/v1/text-to-speech/%s/with-timestamps?output_format=mp3_44100_192" % vid
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"xi-api-key": aivo.el_key(), "Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=180).read()), None
        except urllib.error.HTTPError as e:
            last = "HTTP %s: %s" % (e.code, e.read()[:300])
            if e.code < 500 and e.code != 429: break
        except Exception as e:  # network blip
            last = repr(e)
        time.sleep(4 * (attempt + 1))
    return None, last


def tail(b64):
    """(dB of the last 15 ms against the take's loud level, seconds of quiet at the end): a clean take ends under -45 dB"""
    import array, math, subprocess
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], input=base64.b64decode(b64), capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    x = array.array("h"); x.frombytes(r.stdout[:len(r.stdout) // 2 * 2])
    if len(x) < 1600: return -99.0, 0.0
    h = 80
    e = [10 * math.log10(sum(v * v for v in x[i:i + h]) / h / 1073741824.0 + 1e-10) for i in range(0, len(x) - h + 1, h)]
    loud = sorted(e)[int(len(e) * 0.97)]
    end = max(e[-3:]) - loud
    k = 0
    for v in reversed(e):
        if v > loud - 38: break
        k += 1
    return end, k * h / 16000.0


def take(t, locs):
    """ask + the cut-off gate"""
    best, last = None, None
    for k in range(1 + int(os.environ.get("TTS_RETRY") or 3)):
        tt = t + " ..." if k >= 1 and t.rstrip()[-1:] not in "]" and not t.rstrip().endswith("...") else t
        d, last = ask(tt, locs)
        if not d or "audio_base64" not in d: break
        try: end, quiet = tail(d["audio_base64"])
        except Exception as e: print("tail check off: %r" % e); return d, None
        if best is None or end < best[0]: best = (end, quiet, d, tt)
        if end < -45 or (quiet >= 0.04 and end < -38): break
        print("END CUT take %d: last sound at %.0f dB, %.2f s quiet - asking again" % (k + 1, end, quiet))
    if best is None: return None, last
    if best[0] >= -38: print("END CUT: no clean take (%.0f dB) - fix the line's ending" % best[0])
    return best[2], None


d, last = take(sent, loc)
if not d and loc and "401" not in (last or ""):   # a dictionary / IPA problem must not stop the voice
    print("tts_any: retry without the pronunciation dictionary (%s)" % last)
    sent = text
    d, last = take(text, [])
if not d or "audio_base64" not in d:
    sys.stderr.write("tts_any FAILED %s: %s\n" % (os.path.basename(src), last)); sys.exit(1)
open(out + ".mp3", "wb").write(aivo.strip_mark(base64.b64decode(d["audio_base64"]), "eleven_v4"))
al = d.get("alignment") or d.get("normalized_alignment")
if al and len(al["characters"]) > len(sent) and "".join(al["characters"][:len(sent)]) == sent:
    al = {k: v[:len(sent)] for k, v in al.items()}
if PR and sent != text: al = PR.realign(al, sent, text)
json.dump(al, open(out + ".align.json", "w"))
print("%s chars %d secs %.2f%s" % (os.path.basename(out), len(sent), (al or {}).get("character_end_times_seconds", [0])[-1], "" if sent == text else " | sent: " + sent.encode("ascii", "replace").decode()))
