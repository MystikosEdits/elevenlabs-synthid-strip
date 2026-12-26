#!/usr/bin/env python3
"""Weekly SynthID watcher (runs on the rig via Task Scheduler).

Makes one fresh canary for the stock Adam voice (Eleven v4) and one for the
Mystikos clone (Eleven Multilingual v2), runs each through the deployed
aivo.strip_mark(), then checks:

  1. ElevenLabs official watermark endpoint on the RAW canary -> should be detected (sanity)
  2. ElevenLabs official watermark endpoint on the STRIPPED canary -> MUST be false
  3. ElevenLabs AI Speech Classifier on the STRIPPED canary -> should be ~0.02

Failure -> Helm bell (bad) + ntfy alert. Success -> Helm bell (good).
Everything is appended to history.jsonl.
"""
import datetime
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
RD = r"C:\Users\Grant\Documents\Sourcing Pipeline\reaction-desk"
STATE = os.path.join(HERE, "state.jsonl")
LAST = os.path.join(HERE, "last")
KEYS = os.path.join(HERE, "keys.json")
HELM = "http://100.68.122.23:8050/api/p/notify"
NTFY = "https://ntfy.sh/mystikos-desk-9wiy4cawpup6"
CLASSIFIER_MAX = 0.10          # target is the 0.02 floor; alert above this
CANARIES = [
    {"name": "adam_v4", "model": "eleven_v4", "voice": "pNInz6obpgDQGcFmaJgB",
     "fallback": "canaries/adam_v4_raw.mp3",
     "text": "The old lighthouse stood at the edge of the harbor for more than a hundred years. Every evening, its keeper climbed the iron stairs and trimmed the lamp.",
     "vs": {"stability": 0.5, "similarity_boost": 0.75, "speed": 1.1}},
    {"name": "mystikos_clone_v2", "model": "eleven_multilingual_v2", "voice": "LkTNr6cHi4rYcZLd4z6O",
     "fallback": "canaries/mystikos_clone_v2_raw.mp3",
     "text": "Bro, I tried this new routine for thirty days and I swear my brain was buffering the entire time. Everyone in the comments said it was easy.",
     "vs": {"stability": 0.574, "similarity_boost": 0.627, "style": 0.046, "speed": 1.013}},
]
NO_WINDOW = getattr(__import__("subprocess"), "CREATE_NO_WINDOW", 0)


def _post_multipart(url, data, filename, mime, key=None):
    b = "----b" + uuid.uuid4().hex
    body = (("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
             "Content-Type: %s\r\n\r\n" % (b, filename, mime)).encode() + data
            + ("\r\n--%s--\r\n" % b).encode())
    h = {"Content-Type": "multipart/form-data; boundary=" + b}
    if key:
        h["xi-api-key"] = key
    req = urllib.request.Request(url, data=body, headers=h)
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def tts(key, voice, model, text, vs):
    url = "https://api.elevenlabs.io/v1/text-to-speech/%s?output_format=mp3_44100_192" % voice
    body = {"text": text, "model_id": model, "voice_settings": vs}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"xi-api-key": key, "Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=180).read()


def watermark(key, data, name):
    return _post_multipart("https://api.elevenlabs.io/v1/content-provenance/watermark",
                           data, name, "audio/mpeg", key)


def classifier(key, data, name):
    for i in range(3):
        try:
            return _post_multipart("https://api.elevenlabs.io/v1/moderation/ai-speech-classification",
                                   data, name, "audio/mpeg", key)
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < 2:
                time.sleep(20 * (i + 1)); continue
            raise


def notify(title, body, bad=False):
    try:
        payload = {"kind": "synthid", "title": title[:200], "body": body[:600],
                   "level": "bad" if bad else "good", "key": "synthid_weekly",
                   "once_h": 144, "src": socket.gethostname()}
        req = urllib.request.Request(HELM, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=4)
    except Exception:
        pass
    if bad:
        try:
            req = urllib.request.Request(NTFY, data=body[:500].encode("utf-8"),
                                         headers={"Title": "SynthID watch FAILED",
                                                  "Priority": "high"})
            urllib.request.urlopen(req, timeout=15)
        except Exception:
            pass


def run(skip_watermark=False, force_fallback=False, no_notify=False):
    os.makedirs(LAST, exist_ok=True)
    k = json.load(open(KEYS, encoding="utf-8"))
    wm_key = k["ELEVENLABS_API_KEY"]
    sys.path.insert(0, RD)
    _cwd = os.getcwd()
    os.chdir(RD)
    import aivo  # noqa: E402
    os.chdir(_cwd)
    gen_key = aivo.el_key()

    row = {"at": datetime.datetime.now().isoformat(timespec="seconds"), "ok": True, "checks": {}, "errors": []}
    alerts = []
    for c in CANARIES:
        nm = c["name"]
        try:
            src = "fresh"
            try:
                if force_fallback:
                    raise RuntimeError("forced fallback")
                raw = tts(gen_key, c["voice"], c["model"], c["text"], c["vs"])
                if len(raw) < 1000:
                    raise RuntimeError("empty tts")
            except Exception:
                fp = os.path.join(HERE, c["fallback"])
                raw = open(fp, "rb").read()
                src = "fallback"
            open(os.path.join(LAST, nm + "_raw.mp3"), "wb").write(raw)
            stripped = aivo.strip_mark(raw, c["model"])
            open(os.path.join(LAST, nm + "_stripped.mp3"), "wb").write(stripped)
            chk = {"source": src, "raw_bytes": len(raw), "stripped_bytes": len(stripped)}
            if not skip_watermark:
                wr = watermark(wm_key, raw, nm + "_raw.mp3")
                ws = watermark(wm_key, stripped, nm + "_stripped.mp3")
                chk["raw_watermark"] = wr.get("is_detected")
                chk["stripped_watermark"] = ws.get("is_detected")
                if not wr.get("is_detected"):
                    alerts.append("%s: RAW canary not detected (baseline check failed)" % nm)
                if ws.get("is_detected"):
                    alerts.append("%s: stripped audio STILL watermarked" % nm)
            try:
                p = classifier(gen_key, stripped, nm + "_stripped.mp3").get("probability")
                chk["classifier"] = p
                if p is None or p > CLASSIFIER_MAX:
                    alerts.append("%s: classifier %.3f above %.2f" % (nm, p or -1, CLASSIFIER_MAX))
            except Exception as e:  # noqa: BLE001
                chk["classifier_error"] = str(e)[:200]
                alerts.append("%s: classifier error %s" % (nm, str(e)[:100]))
            row["checks"][nm] = chk
        except Exception as e:  # noqa: BLE001
            row["errors"].append("%s: %s" % (nm, str(e)[:200]))
            alerts.append("%s: error %s" % (nm, str(e)[:100]))
    row["alerts"] = alerts
    row["ok"] = not alerts
    with open(STATE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = "; ".join("%s wm=%s clf=%s" % (nm, v.get("stripped_watermark"), v.get("classifier"))
                        for nm, v in row["checks"].items()) or "no checks"
    if not no_notify:
        if row["ok"]:
            notify("SynthID weekly check OK", summary)
        else:
            notify("SynthID weekly check FAILED", summary + " | " + " ; ".join(alerts), bad=True)
    print(json.dumps(row, ensure_ascii=False))
    return row


if __name__ == "__main__":
    run(skip_watermark="--skip-watermark" in sys.argv,
        force_fallback="--fallback" in sys.argv,
        no_notify="--no-notify" in sys.argv)
