"""AI voiceovers - for a channel whose reactions are spoken by ElevenLabs.

Grant, 2026-09-26: Asteria drops its voice actor ("the VA i started with just
never did anything"). On an AI-voiced brand the Record tab becomes
Voiceovers: for each ranked clip Claude offers reaction lines written in
Grant's voice (voice/sample.md, 400 lines drawn from every one he has said,
plus voice/rules.md and the brand's voice/<brand>.md), he picks one or types
his own, ElevenLabs' Eleven v3 renders it three times, and the render he
chooses becomes that clip's take - through app._finalise_take, the same door
a recorded or uploaded take goes through, so Shipping, the 60fps pass and the
editors' timelines do not know the difference.

This module is everything that is not the desk: the two providers, the
contact sheets Claude looks at, and the per-clip store. app.py owns the
routes, the board and the takes.

THREE RENDERS, NOT ONE. ElevenLabs says of v3: "very short prompts are more
likely to cause inconsistent outputs" (< 250 characters), and a reaction line
is 40-150. The same text comes back different every time - that is the
reason to render several and pick by ear, not something to fight with
settings (Grant chose three, 2026-09-26).

Keys: data/elevenlabs.key (starts sk_ - the 64-hex string on the key page is
its ID and is refused) and data/anthropic.key (shared with vojudge.py). Every
paid call is appended to data/aivo.jsonl with what it cost.
"""

import base64
import difflib
import io
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

import fastio                     # read caches for per-request files (patch_fastio_1027)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
VOICE_DIR = os.path.join(HERE, "voice")
EL_KEY_FILE = os.path.join(DATA, "elevenlabs.key")
LOG = os.path.join(DATA, "aivo.jsonl")

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# ---- SynthID watermark strip (Dec 25 2026) ----------------------------------
# ElevenLabs embeds an inaudible SynthID watermark in every TTS render. A small
# rubberband pitch shift makes their Audio Detector stop recognising it while
# keeping the voice's length and timing identical (same sample count).
# Thresholds measured Dec 25 2026: eleven_v4 needs +10 cents (8c still detected);
# eleven_multilingual_v2 (Mystikos clone) needs 12 cents (11c still detected on an 11s clip).
# Then EnCodec drops the AI Speech Classifier to ~2% (measured 0.0200 on both voices).
# Dec 28 2026: EnCodec 48 kHz model @ 24 kbps (full band, 0.0200 both voices) replaces 24 kHz / 6 kbps.
# Dec 31 2026: HYBRID strip - EnCodec only below 1 kHz, original pitched band above.
# Full-band EnCodec lost fine detail and top end (bands >9 kHz -1.0 to -2.1 dB);
# even the 3 kHz hybrid left 1-3 kHz distorted (EnCodec error -11/-7 dB there).
# The classifier cue lives below ~1 kHz: EnCodec there (0.0200 floor) and the
# original everywhere above (1-24 kHz exact). Rubberband now outputs 48 kHz PCM
# straight into EnCodec (no intermediate mp3). The 1105+1152-sample zero pad at
# 44.1 kHz matches the old intermediate mp3 encoder delay; without it EnCodec
# tokenises a different framing and the clone classifier jumps to 0.45.
SYNTHID_PITCH = {"eleven_v4": 1.005793, "eleven_v4_turbo": 1.005793, "eleven_v3": 1.005793,
                 "eleven_multilingual_v2": 1.006956}
SYNTHID_PITCH_DEFAULT = 1.006956
ENCODEC48_HYBRID_SPLIT = 1000.0   # Hz crossover: below = EnCodec, above = original
ENCODEC48_HYBRID_WIDTH = 0.30     # cosine crossfade band, fraction of the split
ENCODEC48_PAD_LEAD = 1203         # 1105 samples @ 44.1 kHz -> 48 kHz
ENCODEC48_PAD_TAIL = 1254         # 1152 samples @ 44.1 kHz -> 48 kHz
_ENCODEC = None
_ENCODEC_LOCK = threading.Lock()


def _mp3_192(x):
    """48 kHz mono f32 PCM -> mp3 192k bytes (or None)."""
    try:
        enc = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "pipe:0",
             "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"],
            input=x.astype("<f4").tobytes(), capture_output=True, timeout=120,
            creationflags=NO_WINDOW)
        if enc.returncode == 0 and len(enc.stdout) > 1000:
            return enc.stdout
    except Exception:
        pass
    return None


def _pitch_pcm(audio, p):
    """mp3 bytes -> pitched 48 kHz mono f32 PCM (rubberband, same timing, padded
    with the old mp3 lead/tail silence); None on error."""
    try:
        import numpy as np
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-af", "rubberband=pitch=%.6f" % p,
             "-ar", "48000", "-ac", "1", "-f", "f32le", "pipe:1"],
            input=audio, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if r.returncode == 0 and len(r.stdout) >= 9600:
            x = np.frombuffer(r.stdout, dtype=np.float32).copy()
            return np.concatenate([np.zeros(ENCODEC48_PAD_LEAD, dtype=np.float32), x,
                                   np.zeros(ENCODEC48_PAD_TAIL, dtype=np.float32)])
    except Exception:
        pass
    return None


def _encodec48(x):
    """Padded 48 kHz mono f32 PCM -> hybrid strip -> mp3 192k bytes (None on error).
    EnCodec 48 kHz model @ 24 kbps only below ENCODEC48_HYBRID_SPLIT; the original
    pitched band is restored above it. Drops ElevenLabs' AI Speech Classifier to
    its ~2% floor and makes the SynthID watermark unreadable, while staying close
    to the original sound."""
    global _ENCODEC
    try:
        import numpy as np
        import torch
        from encodec import EncodecModel
        with _ENCODEC_LOCK:
            if _ENCODEC is None:
                m = EncodecModel.encodec_model_48khz()
                m.set_target_bandwidth(24.0)
                m.eval()
                _ENCODEC = m
            with torch.no_grad():
                xt = torch.from_numpy(x)[None, None, :].repeat(1, 2, 1)
                y = _ENCODEC.decode(_ENCODEC.encode(xt))[0]
            y = y.mean(dim=0).numpy()
        if len(y) < len(x):
            y = np.pad(y, (0, len(x) - len(y)))
        elif len(y) > len(x):
            y = y[:len(x)]
        # Hybrid (Dec 31 2026): EnCodec below the crossover, original above it.
        n = len(x)
        freqs = np.fft.rfftfreq(n, 1.0 / 48000.0)
        lo = ENCODEC48_HYBRID_SPLIT * (1.0 - ENCODEC48_HYBRID_WIDTH / 2.0)
        hi = ENCODEC48_HYBRID_SPLIT * (1.0 + ENCODEC48_HYBRID_WIDTH / 2.0)
        w = np.clip((freqs - lo) / (hi - lo), 0.0, 1.0)
        w = (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32)
        y = np.fft.irfft(np.fft.rfft(y) * (1.0 - w) + np.fft.rfft(x) * w, n=n).astype(np.float32)
        return _mp3_192(y)
    except Exception:
        return None


def strip_mark(audio, model=None):
    """mp3 bytes -> mp3 bytes with the SynthID watermark made unrecognisable.
    Pitch shift (+10c v4 / +12c clone, same length/timing) + hybrid 48 kHz strip
    (EnCodec below 3 kHz, original above; full band kept).
    Falls back to the original bytes if ffmpeg / torch fails."""
    p = SYNTHID_PITCH.get((model or "").split("/")[0], SYNTHID_PITCH_DEFAULT)
    try:
        x = _pitch_pcm(audio, p)
        if x is not None:
            enc = _encodec48(x)
            if enc is not None:
                return enc
            mp3 = _mp3_192(x)
            if mp3 is not None:
                return mp3
    except Exception:
        pass
    out = audio
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-af", "rubberband=pitch=%.6f" % p,
             "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"],
            input=audio, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if r.returncode == 0 and len(r.stdout) > 1000:
            out = r.stdout
    except Exception:
        pass
    return out


# ---- Claude ---------------------------------------------------------------
# Sonnet 5.5 at medium effort, learning from a 400-line sample, since
# 2026-10-01. Opus 5 on the whole 181k-token corpus was $1.90 a video, $1.82
# of it the corpus; Grant asked for it cheap, like the ranking channels.
MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
# claude-sonnet-5-5 per token: input, output, cache write (5 min), cache read.
USD_IN, USD_OUT, USD_CW, USD_CR = 2e-6, 10e-6, 2.5e-6, 0.2e-6
OPTIONS = 5                  # lines offered per clip - Grant's own habit is 5

# SPEED (Grant 2026-10-25: "make them 2x faster"). Measured on the rig, a
# 6-clip video took 3.5-5 min: Argon 30-40 s (two waves of 5), the Opus writer
# 100-175 s (claude -p opened each frame sheet with a tool call - 10 turns for
# 7 clips), then the fact check and the star pick one after the other
# (15-30 s + 44-60 s). Now: every clip to Argon at once with the stills made
# alongside, the writer in one turn with the stills inline
# (sub_claude.answer_inline: the same 7-clip request 173 s -> 76 s), split
# into calls of WRITE_CHUNK clips side by side, and check + star together.
WRITER = "opus"              # the subscription model that writes the lines
# ...and the one for the short calls (star, check, notes from stills). Measured
# 2026-10-25 on the star backtest, 46 clips in 2-clip calls: Opus put their pick
# first 70% of the time at a median 10 s a call, Sonnet 59% at 28 s.
QUICK = "opus"
FIT_WPS = 6.0                # words per second of clip above which an option is dropped...
FIT_KEEP = 4                 # ...as long as the clip keeps this many (picks fell to 0.124 from 0.145 there)
ARGON_LINES = 3              # Argon's own lines per clip (his pick rate on them: 18% vs Claude's 14%)
SHOW_MAX = OPTIONS + 2       # lines shown per clip after ranking - the least likely ones go
SAME = 0.5                   # content-word overlap at which an Argon line repeats one already offered
_FILLER = set("a an the and or but so to of in on at for with from by is are was were be been it its this that "
              "these those he she they him her his them their i me my you your we us our just like really "
              "there here what who how why when then than as up down out off over all one".split())


def _bag(line):
    return set(w for w in _words(line) if w not in _FILLER)
HABIT = ("i love that", "okay that is the most", "nah i would have", "dude if i")

# ---- ElevenLabs -------------------------------------------------------------
EL_API = "https://api.elevenlabs.io"
# eleven_v4 since 2026-10-05: Grant picked Asteria's voice (Hope) from v4
# renders, and v4 keeps the v3 tags while adding a few of its own.
EL_MODEL = "eleven_v4"
# GRANTV2_1228 (Grant Dec 27: "we agreed only the v2 one because it actually sounds like me. never use
# the bad one again", Dec 28: "just use the v2 version only i said"): his own voice is ALWAYS the
# professional clone on multilingual v2 (v4 tags stripped; never the old clone). Dec 28: it gets strip_mark like every voice.
GRANT_VOICE, GRANT_MODEL, GRANT_OLD_VOICE = "LkTNr6cHi4rYcZLd4z6O", "eleven_multilingual_v2", "m48UYOU87jFVb8uxFbwQ"
# 128 kbps mp3 is the best format the Free and Starter plans may ask for
# (192 needs Creator, PCM needs Pro); it becomes a 48k WAV take on Use.
EL_FORMAT = "mp3_44100_192"   # Dec 31 2026: 192 kbps source (Creator+; tts_any/tts_ma already use it)
RENDERS = 3
# v3's stability is three presets, not a slider: Creative 0.0, Natural 0.5,
# Robust 1.0. Natural is "closest to the original voice" and still follows
# the audio tags; Robust "is less responsive to directional prompts".
STABILITY = {"creative": 0.0, "natural": 0.5, "robust": 1.0}
DEFAULT_STABILITY = "natural"
USD_PER_CHAR = 0.10 / 1000   # published API rate; plan credits are used first

# Brands voiced by AI unless their voiceover.json says otherwise.
AI_BRANDS = ("asteria",)

# The audio tags v3's prompting guide lists for a voice (not the sound
# effects, not the experimental ones). Anything else in brackets is removed
# before a render - v3 would otherwise SPEAK an unknown tag.
TAGS = ("laughs", "laughs harder", "starts laughing", "wheezing", "sighs",
        "exhales", "sarcastic", "curious", "excited", "whispers",
        "mischievously", "snorts", "crying",
        # v4 also follows these (Asteria audition, 2026-10-05)
        "shouting", "gasps", "shocked", "laughing")

_LOCK = threading.Lock()
_CACHE = {}


class ProviderError(Exception):
    """A provider said no. `.status` is the HTTP status (0 = no answer)."""

    def __init__(self, msg, status=0, code=""):
        super().__init__(msg)
        self.status = status
        self.code = code


def _log(row):
    row.setdefault("at", round(time.time()))
    try:
        os.makedirs(DATA, exist_ok=True)
        with io.open(LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        pass


# ============================================================================
# brand settings - data/<brand>/voiceover.json (brand-wide, not per workspace:
# the voice is the channel's, test mode or not)
# ============================================================================
def _settings_path(brand):
    return os.path.join(DATA, re.sub(r"[^a-z0-9_-]", "", (brand or "").lower()),
                        "voiceover.json")


def settings(brand):
    out = {"ai": (brand or "") in AI_BRANDS, "voice_id": "", "voice_name": "",
           "stability": DEFAULT_STABILITY,
           # Grant 2026-10-17: Voiceovers BESIDE Record (a switch next to the
           # tab) on a channel he also records himself, and the ElevenLabs
           # model the channel's voice needs ("" = EL_MODEL; his professional
           # clone only runs on eleven_multilingual_v2).
           "vo_tab": False, "model": "",
           # Grant 2026-10-18: keep . ? ! between sentences so the voice
           # pauses there (Mystikos); False = the one-breath flow of 2026-10-01.
           "sentence_breaks": False,
           # Grant 2026-10-19: Say it makes ONE take in the learned voice,
           # uses it and goes to the next clip (Mystikos); False = x3 to pick.
           "say_once": False,
           # Grant 2026-10-20: Gemini 4 Argon watches each clip with sound
           # before the lines are written (argon_watch.py, paid, ~$0.004 a clip).
           "watch": True,
           # Grant 2026-10-20: show Claude his own lines on the past clips most
           # like this one by meaning (vosim.py, local model, free).
           "similar": True,
           # Grant 2026-10-20: Argon writes 2 lines mixed blind among Claude's
           # (his picks keep score), and a subscription-only pass drops lines
           # whose facts are wrong for the clip.
           "argon_lines": True, "check": True,
           # Grant 2026-10-25 ("make them 2x faster"): clips per writer call,
           # the calls run side by side (0 = the whole video in one call), and
           # the model that predicts his pick ("opus" / "sonnet").
           "write_chunk": 2, "star_model": "opus",
           # ...and when Argon cannot watch a clip, Claude writes its notes
           # from 16 stills and the transcript instead of going in blind.
           "fallback_watch": True,
           # ...and their lines that held or lost viewers on the published
           # Shorts go to the writer (vo_retention.py).
           "retention": True,
           # Grant 2026-10-26: 2 of the last clip's options carry the
           # subscribe ask (CTA_LAST).
           "cta_last": True,
           # EDITQ1209 (Grant Dec 9: "longer commentary - better commentary"): LINES_V2 - longer lines from
           # clip 2 on + the kinds that held viewers; star told the same. OFF until his yes.
           "editq_lines": False,
           # MOOD1221 (Grant Dec 21: the AI "talks in the EXACT same way every time"): lines come in different shapes
           # (vo_variety.py) and no shape leads too many clips of a video.
           "shapes": False,
           # the voice settings his picks have converged on (learn_voice)
           "tune": {},
           # VOPICK1221 + VOCHECK1221 (Grant Dec 21): {"tries": 3} = Auto makes ONE take a clip (key words in CAPS + unspoken
           # laughing context), Astra checks it, a take that fails gets another try (vo_pick.py); {} = one plain take as before.
           "best": {}}
    try:
        with io.open(_settings_path(brand), encoding="utf-8") as fh:
            got = json.load(fh)
        if isinstance(got, dict):
            out.update({k: v for k, v in got.items() if k in out})
    except (OSError, ValueError):
        pass
    if out["stability"] not in STABILITY:
        out["stability"] = DEFAULT_STABILITY
    return out


def save_settings(brand, **kw):
    with _LOCK:
        cur = settings(brand)
        cur.update({k: v for k, v in kw.items() if k in cur and v is not None})
        p = _settings_path(brand)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = p + ".tmp"
        with io.open(tmp, "w", encoding="utf-8") as fh:
            json.dump(cur, fh, indent=2)
        os.replace(tmp, p)
        return cur


def enabled(brand):
    s = settings(brand)
    return bool(s["ai"] or s["vo_tab"])


# ============================================================================
# ElevenLabs
# ============================================================================
def el_key():
    k = (os.environ.get("ELEVENLABS_API_KEY") or "").strip()
    if not k:
        try:
            with io.open(EL_KEY_FILE, encoding="utf-8") as fh:
                k = fh.read().strip()
        except OSError:
            k = ""
    return k


def _el(path, body=None, timeout=60, raw=False):
    """One ElevenLabs call. -> parsed JSON, or (bytes, headers) when raw."""
    k = el_key()
    if not k:
        raise ProviderError("no ElevenLabs key - paste one in the voice settings", 0, "no_key")
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(EL_API + path, data=data, headers={
        "xi-api-key": k, "Content-Type": "application/json",
        "Accept": "audio/mpeg" if raw else "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = r.read()
            if raw:
                return payload, dict(r.headers)
            return json.loads(payload.decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", "replace")
        msg, code = txt[:300], ""
        try:
            det = json.loads(txt).get("detail")
            if isinstance(det, dict):
                msg = det.get("message") or msg
                code = det.get("code") or det.get("status") or ""
            elif isinstance(det, str):
                msg = det
        except ValueError:
            pass
        raise ProviderError(msg, e.code, code)
    except (urllib.error.URLError, OSError) as e:
        raise ProviderError("ElevenLabs did not answer: %s" % e, 0, "network")


def account():
    """-> {"tier", "used", "limit", "resets"} or {"error"}. Cached 60 s."""
    hit = _CACHE.get("acct")
    if hit and time.time() - hit[0] < 60:
        return hit[1]
    try:
        s = _el("/v1/user/subscription", timeout=20)
        out = {"tier": s.get("tier") or "", "used": s.get("character_count") or 0,
               "limit": s.get("character_limit") or 0,
               "resets": s.get("next_character_count_reset_unix") or 0}
    except ProviderError as e:
        out = {"error": str(e), "code": e.code}
    _CACHE["acct"] = (time.time(), out)
    return out


def account_ahead():
    """CLICKS1229: when neither the voice list nor the account is remembered, account() starts now beside voices() (0.3 s less waiting).
    -> a function that gives account()'s answer"""
    now = time.time()
    if all(not h or now - h[0] >= s for h, s in ((_CACHE.get("voices"), 600), (_CACHE.get("acct"), 60))):
        try:
            from concurrent import futures                     # noqa: PLC0415
            ex = futures.ThreadPoolExecutor(1, thread_name_prefix="aivo-acct")
            got = ex.submit(account)
            ex.shutdown(wait=False)
            return got.result
        except RuntimeError:                                   # no thread to be had
            pass
    return account


def voices():
    """-> [{"id", "name", "category", "gender", "accent", "age", "desc",
    "preview", "library"}], cached 10 min.

    `library` marks a voice added from the Voice Library: on the FREE plan
    the API refuses those outright - measured 2026-09-26, HTTP 402
    paid_plan_required "Free users cannot use library voices via the API" -
    while premade, cloned and designed voices work."""
    hit = _CACHE.get("voices")
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    got = _el("/v2/voices?page_size=100", timeout=30)
    out = []
    for v in got.get("voices") or []:
        lab = v.get("labels") or {}
        cat = v.get("category") or ""
        out.append({"id": v.get("voice_id"), "name": (v.get("name") or "").strip(),
                    "category": cat, "gender": lab.get("gender") or "",
                    "accent": lab.get("accent") or "", "age": lab.get("age") or "",
                    "desc": lab.get("descriptive") or lab.get("description") or "",
                    "preview": v.get("preview_url") or "",
                    "library": cat not in ("premade", "cloned", "generated")})
    _CACHE["voices"] = (time.time(), out)
    return out


def clean_tags(text):
    """Keep only the voice tags v3 knows; drop any other [bracket]."""
    def keep(m):
        t = m.group(1).strip().lower()
        return "[%s]" % t if t in TAGS else ""
    out = re.sub(r"\[([^\]]{1,40})\]", keep, text or "")
    return re.sub(r"\s{2,}", " ", out).strip()


# Grant, 2026-10-01: "every line ... read in one continuous sentence with
# minimal pauses, like mystikos videos". v3 stops where the text tells it to:
# at a tag ([snorts] is a beat of silence and a noise), an ellipsis, a dash,
# a full stop. flow() removes those and nothing else - the words and their
# CAPITALS stay, and so does the punctuation that ends the line.
_ABBR = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|vs)\.", re.I)


def flow(text, breaks=False):
    """One breath. -> the line with no [tags], ellipses or dashes, and every
    full stop, ? or ! inside it turned into a comma."""
    t = re.sub(r"\[[^\]]{0,40}\]", " ", text or "")
    t = _ABBR.sub(r"\1", t)
    t = re.sub(r"\s*(?:…|\.{2,})\s*", " ", t)
    t = re.sub(r"\s+-+\s+|\s*[–—]+\s*", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if breaks:
        # sentence_breaks channels (Grant, 2026-10-18): a . ? ! between
        # sentences stays so the voice pauses there; ; and : still go.
        t = re.sub(r"[;:]+\s+(?=\S)", ", ", t)
        t = re.sub(r"([.!?])[.!?;:]*\s+(?=\S)", r"\1 ", t)
    else:
        t = re.sub(r"[.!?;:]+\s+(?=\S)", ", ", t)
    t = re.sub(r"\s+,", ",", t)
    return re.sub(r",{2,}", ",", t).strip(" ,")


# ---- the pauses v3 leaves anyway ------------------------------------------
# Clean text still came back with 0.1-0.3 s gaps inside the line (measured
# 2026-10-01 on Robust and Natural alike), so they are cut out of the audio,
# the way the ranking channels' voice is (ranking/voice.py tighten).
GAP = 0.04          # the most silence left inside a line
MIN_CUT = 0.09      # a quieter stretch shorter than this is part of a word (a stop)
QUIET_DB = 40.0     # "quiet" = this far under the render's peak
LEAD, TAIL = 0.02, 0.05   # kept before the first sound / after the last, faded
FRAME = 0.005       # seconds per loudness reading
RATE = 44100


def tighten(mp3):
    """mp3 bytes -> (mp3 bytes with every pause inside cut to GAP, seconds cut).
    Raises on a file ffmpeg cannot read; the caller keeps the raw render."""
    import numpy as np                                          # noqa: PLC0415
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(RATE),
                        "-f", "s16le", "pipe:1"], input=mp3, capture_output=True, timeout=60,
                       creationflags=NO_WINDOW)
    pcm = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32)
    if r.returncode != 0 or len(pcm) < RATE // 10:
        raise RuntimeError("could not read the render: %s" % r.stderr.decode("utf-8", "replace")[:160])
    hop = int(FRAME * RATE)
    nfr = len(pcm) // hop
    rms = np.sqrt((pcm[:nfr * hop].reshape(nfr, hop) ** 2).mean(axis=1) + 1e-9)
    db = 20 * np.log10(rms / 32768.0)
    loud = db > max(db.max() - QUIET_DB, -60.0)
    if not loud.any():
        return mp3, 0.0
    first, last = int(np.argmax(loud)), nfr - 1 - int(np.argmax(loud[::-1]))
    keep, start, k = [], max(0.0, first * FRAME - LEAD), first
    while k <= last:
        if loud[k]:
            k += 1
            continue
        q = k
        while q <= last and not loud[q]:
            q += 1
        if (q - k) * FRAME >= MIN_CUT:          # a pause: keep GAP of it, half each side
            keep.append((start, k * FRAME + GAP / 2))
            start = q * FRAME - GAP / 2
        k = q
    keep.append((start, min(len(pcm) / RATE, (last + 1) * FRAME + TAIL)))
    parts, fade = [], int(0.004 * RATE)
    for s, e in keep:
        seg = pcm[int(s * RATE):int(e * RATE)].copy()
        if len(seg) > 2 * fade:
            ramp = np.linspace(0, 1, fade)
            seg[:fade] *= ramp
            seg[-fade:] *= ramp[::-1]
        parts.append(seg)
    tail = int(TAIL * RATE)
    if len(parts[-1]) > tail:                   # the last sound dies away instead of stopping
        parts[-1][-tail:] *= np.linspace(1, 0, tail)
    out = np.concatenate(parts).clip(-32768, 32767).astype(np.int16)
    e = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(RATE), "-ac", "1",
                        "-i", "pipe:0", "-c:a", "libmp3lame", "-q:a", "2", "-f", "mp3", "pipe:1"],
                       input=out.tobytes(), capture_output=True, timeout=60, creationflags=NO_WINDOW)
    if e.returncode != 0 or len(e.stdout) < 1000:
        raise RuntimeError("could not write the tightened render")
    return e.stdout, round(len(pcm) / RATE - len(out) / RATE, 2)


def render(text, voice_id, stability=DEFAULT_STABILITY, seed=None, model=None, vs=None, prev=None, nxt=None):
    """One v3 render. -> (mp3 bytes, info). Retries the concurrency limit.

    A plan allows only so many requests at once (the free plan fewer than
    three), and the answer to one too many is a 429 that means "wait", not
    "no" - so it waits, briefly, and tries again."""
    text = clean_tags(text)
    if not text:
        raise ProviderError("nothing to say", 400, "empty")
    if not voice_id:
        raise ProviderError("no voice chosen for this channel", 400, "no_voice")
    seed = int(seed if seed is not None else random.randint(0, 2 ** 31 - 1))
    model = model or EL_MODEL
    if voice_id == GRANT_OLD_VOICE:
        raise ProviderError("this is Grant's old clone, use his professional clone (v2)", 400, "wrong_voice")
    if voice_id == GRANT_VOICE:
        model = GRANT_MODEL
    if not model.startswith(("eleven_v3", "eleven_v4")):
        text = re.sub(r"\s{2,}", " ", re.sub(r"\[[^\]]*\]", " ", text)).strip()   # tags are v3/v4 only
    body = {"text": text, "model_id": model, "seed": seed,
            "voice_settings": dict(vs) if vs else {"stability": STABILITY.get(stability, 0.5)}}
    if not model.startswith(("eleven_v3", "eleven_v4")):    # VOPICK1221: unspoken text before / after steers the read (v2)
        if prev:
            body["previous_text"] = prev
        if nxt:
            body["next_text"] = nxt
    last = None
    for attempt in range(5):
        try:
            audio, hdr = _el("/v1/text-to-speech/%s?output_format=%s" % (voice_id, EL_FORMAT),
                             body, timeout=90, raw=True)
            if len(audio) < 1000:
                raise ProviderError("ElevenLabs sent back no audio", 502, "empty_audio")
            audio = strip_mark(audio, model)   # Dec 28: every ElevenLabs voice, Grant's clone too
            h = {k.lower(): v for k, v in hdr.items()}
            chars = int(h.get("character-cost") or h.get("x-character-count") or len(text))
            return audio, {"seed": seed, "chars": chars,
                           "request_id": h.get("request-id") or h.get("x-request-id") or ""}
        except ProviderError as e:
            last = e
            if e.status == 429 or e.status >= 500:
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    raise last


# ============================================================================
# what Claude sees: a contact sheet per clip, and what can be heard in it
# ============================================================================
def contact_sheet(video, start, end, width=256, grid=3, holes=None):
    """grid x grid frames spread evenly over [start, end] as one JPEG.

    Grant reads clips this way himself when he writes (dense sampling for the
    overview). One image per clip instead of nine keeps a 6-clip short near
    8k image tokens."""
    dur = max(0.4, float(end) - float(start))
    n = grid * grid
    if holes:              # a joined clip on Cutting: never show the cut-out part
        import split_clips                                     # noqa: PLC0415
        pieces = split_clips.keep_pieces(start, end, holes)
        kept = max(0.4, sum(b - a for a, b in pieces))
        g, kv, _ka = split_clips.keep_graph(pieces, audio=False)
        g.append("[%s]fps=%.5f:start_time=%.3f,scale=%d:-2,tile=%dx%d[o]"
                 % (kv, n / kept, kept / n / 2, width, grid, grid))
        cmd = ["ffmpeg", "-v", "error", "-ss", "%.3f" % float(start), "-t", "%.3f" % dur,
               "-i", video, "-filter_complex", ";".join(g), "-map", "[o]",
               "-frames:v", "1", "-q:v", "5", "-f", "image2", "-c:v", "mjpeg", "pipe:1"]
        r = subprocess.run(cmd, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if r.returncode == 0 and len(r.stdout) >= 1000:
            return r.stdout
    # Sample the middle of each of n equal slices, so the first frame is not
    # the card or the cut and the last is not the next clip. start_time is on
    # the clock AFTER the seek, which -ss before -i resets to zero.
    fps = n / dur
    cmd = ["ffmpeg", "-v", "error", "-ss", "%.3f" % float(start), "-t", "%.3f" % dur,
           "-i", video, "-vf",
           "fps=%.5f:start_time=%.3f,scale=%d:-2,tile=%dx%d" % (fps, dur / n / 2, width, grid, grid),
           "-frames:v", "1", "-q:v", "5", "-f", "image2", "-c:v", "mjpeg", "pipe:1"]
    r = subprocess.run(cmd, capture_output=True, timeout=120, creationflags=NO_WINDOW)
    if r.returncode != 0 or len(r.stdout) < 1000:
        # A very short clip can end before the grid fills; one frame is still
        # better than none.
        cmd = ["ffmpeg", "-v", "error", "-ss", "%.3f" % (float(start) + dur / 2), "-i", video,
               "-frames:v", "1", "-vf", "scale=%d:-2" % (width * 2), "-q:v", "4",
               "-f", "image2", "-c:v", "mjpeg", "pipe:1"]
        r = subprocess.run(cmd, capture_output=True, timeout=60, creationflags=NO_WINDOW)
        if r.returncode != 0 or len(r.stdout) < 1000:
            raise RuntimeError("could not read frames: %s" % r.stderr.decode("utf-8", "replace")[:200])
    return r.stdout


def heard(video, start, end, holes=None):
    """What is said or sung inside the clip, by the tiny whisper model the
    retake judge already loads (CPU, ~1 s). '' when nothing or unavailable -
    it is a hint for Claude, never required."""
    try:
        import numpy as np                                     # noqa: PLC0415
        import vojudge                                         # noqa: PLC0415
        sel = ["-vn"]
        if holes:          # a joined clip: not what is said in the cut-out part
            import split_clips                                 # noqa: PLC0415
            g, _kv, ka = split_clips.keep_graph(split_clips.keep_pieces(start, end, holes),
                                                video=False)
            sel = ["-filter_complex", ";".join(g), "-map", "[%s]" % ka]
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", "%.3f" % float(start),
             "-t", "%.3f" % max(0.3, float(end) - float(start)), "-i", video]
            + sel + ["-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
            capture_output=True, timeout=60, creationflags=NO_WINDOW)
        a = np.frombuffer(out.stdout, dtype=np.float32)
        if len(a) < 8000:
            return ""
        segs, _ = vojudge._whisper().transcribe(a, language="en", vad_filter=True,
                                                condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip()[:400]
    except Exception:                                          # noqa: BLE001
        return ""


# ============================================================================
# Claude: the lines
# ============================================================================
def _read(name):
    try:
        with io.open(os.path.join(VOICE_DIR, name), encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return ""


def corpus_stats(brand=""):
    """What the lines learn from: the sample's lines, from the corpus's
    shorts, plus what this channel has logged (learn())."""
    t, s = _read("corpus.md"), _read("sample.md")
    rows = learned(brand) if brand else []
    return {"bytes": len(s.encode("utf-8")),
            "lines": len(re.findall(r"^- ", s, re.M)),
            "shorts": len(re.findall(r"^### ", t, re.M)),
            "learned": len(rows),
            "edits": sum(1 for r in rows if r["kind"] != "kept")}


TASK = """## Your job

You are writing the reaction lines for one short on this channel. You get one
image per ranked clip - a 3x3 contact sheet, left to right, top to bottom, of
frames spread evenly across that clip - and, when there is any, what can be
heard inside the clip (an automatic transcript: it may be wrong, or be song
lyrics). The video's title says what the short is about.

## The premise comes first

The title is what the viewer clicked for, and every clip is one entry in it.
Before any line, write `premise`: one or two sentences on what this video
promises and what kind of reaction plays off it. Then every line reacts
THROUGH that premise - the premise decides what a line is about, Grant's taste
decides how it is said:
- RELATABLE, childhood, "POV", "things everyone does", "when you..." videos
  are skits or moments acting out something everybody has lived. Land the
  recognition - that it is true, that you did it too, that everyone knows that
  person, how accurate or painfully real it is ("this was literally me", "why
  is this so accurate", "every kid had that one friend who") - never just
  narrate the skit.
- FUNNIEST, fails, craziest, scare videos: what goes wrong and who it happens to.
- BEST, satisfying, talent, impressive videos: the skill or the feeling, or how
  far it is beyond anything you could do.
- A NAMED THING (physics, illusions, 3-D printed items, superpowers, famous
  voices): what makes this clip an example of it.
When a title mixes them, the first one named wins.

## Use everything in the clip

Argon's notes say WHO is in the clip and list what is WORTH A LINE. Spread the
options across those angles - the person (by name when the notes are sure who
it is: a streamer, celebrity or athlete is often the whole joke), how they look
or what they are wearing, a background detail, a sound, a bystander, the
setting - not every option on the payoff. Name a person only when the notes
are sure who it is; never guess a name.

## References are the joke

When the clip or its edit references a movie, show, game, meme, song or famous
person - a cut-in character (Moto Moto from Madagascar), a song playing ("I
like 'em big, I like 'em chunky"), a caption everybody knows - that
reference is usually the joke the creator built the clip around. Give at least
two options that play off it BY NAME, and it is usually the line to bet on.
When Grant wrote a line like that himself in the past it was because none was
offered - offer them. This outranks any taste note against meme, resemblance
or reference lines.

## Soundboard sounds are not the clip

Lots of clips have stock meme sounds the uploader dropped on top: the vine
boom, "bruh", the "oh no no no" laugh, "emotional damage", the fart reverb,
the metal pipe, the Windows error or shutdown, the sad violin, the Curb Your
Enthusiasm theme, "to be continued", the airhorn, the SpongeBob narrator ("a
few moments later"), "FBI open up", the Taco Bell bong, the anime "wow", the
record scratch, crickets, a cartoon boing or bonk. Viewers have heard them a
thousand times and they are not what happens in the clip, so never build a
line on one, quote one, or treat one as the clip's reference - even when the
notes or the transcript mention it (Argon marks them "(soundboard)"). React to
what the people and things in the clip do and say. A song that is really
playing in the clip, and anything the people in it say, still count. This
outranks the references rule above.

## Vary how the lines open

Grant does not want the same first words over and over. Within a clip, no two
options start with the same two words. Across the whole video use any opening
at most twice, and "I love that", "Okay that is the most", "Nah I would have"
and "Dude if I" at most ONCE each per video - they are four tools among many,
not templates. His taste notes still decide which words he never wants
(those win); this rule outranks any opening or frame they list.

## His own reaction beats narrating the clip

Measured on 657 of their picks (2026-10-25): lines in HIS first person - "I...",
"Nah...", "Imagine...", "Me when...", "My mom would...", "Yeah I would be..." -
are picked about 1.3x as often as the average line, and lines that narrate the
person or thing on screen ("This guy...", "That dude...", "He...", "She...")
only 0.8x. So in every clip at least two of the options are his own reaction
in the first person, and at most two open on the person or thing on screen.

## Ask, and talk, the way he does

About a quarter of the lines they write themselves are questions - "How did
bro...", "Why would you...", "What was the plan here", "Is nobody gonna talk
about..." - and the offers almost never were one (27 in 3,784). In every clip
at least one option is a question, said in one breath and ending in "?".
He swears casually for rhythm and his edits add exactly that: shit, ass, hell,
damn, frick, "crazy", "lowkey", "I'm not gonna lie", "that shit" for a prop's
name. In every clip at least one option talks like that - never a slur, never
past the edge of the corpus. These two rules outrank any taste note against
questions, profanity or a word range.

## Length

Vary it. At least two of the {n} options for a clip are short - 12 words or
fewer; his own lines run about 14 words, the offered ones had all drifted to
15-19. Each clip says how long it plays: a line has to be sayable in about that
time at his pace, about four words a second, so a 4-second clip takes 16 words
at most.

For EACH clip write {n} different reaction lines, each one a real option Grant
could pick - different angles, different tools, not five rewordings of one
joke. Write them the way the corpus sounds, in the voice described for this
channel. Anything you say about the clip must really be in it; if a sheet is
unclear, stick to what you can see for sure rather than inventing details. Never build a line on a
detail the notes call "unclear", and a GRANT'S CORRECTION beats everything else. The ranking list and
the captions burned into the frames ("Bro plays too much", "Diabolical") are the
ORIGINAL creator's - never reuse them as your line, and never mention the list,
a rank or a number.

Every line is ONE continuous sentence, said in one breath the way Grant says
his on Mystikos: no full stop in the middle, no second sentence tacked on the
end ("...face first anyway. Rough." is two - make it one), no ellipsis, no
dash, and only the commas a fast talker actually leaves. A run-on held
together by "and", "like" or "bro" beats two short sentences.

For each line also give `v3`: the SAME words for ElevenLabs v3 as described
above - in practice the line itself, with no CAPITALS added. Never change, add
or drop a word in `v3`.

Pick `best`: the 1-based index of the line you would bet on for that clip."""


# Grant, 2026-10-18 (Mystikos): two sentences said as one run-on "doesn't
# sound natural". On a channel with sentence_breaks the one-breath paragraph
# of TASK is swapped for this one.
_BREAKS = """Every line is said the way Grant says his on Mystikos, fast and in one
breath, and most lines are ONE continuous sentence. When a line really has two
sentences, end each one with a full stop or a question mark ("How did bro even
fall? Did I miss something?") so the voice takes a breath there - never run
two sentences together with no punctuation between them. No ellipsis, no dash,
and only the commas a fast talker actually leaves."""


# MOOD1221: replaces _BREAKS when voiceover.json "shapes" is on
SHAPES = """## The shape of the line (measured Dec 21)

The voice gives every one-sentence line the same tune: it starts high and slides down to the end. 93 of 100 offered
lines were one long sentence, so whole videos sounded like the same line said over and over. How a line is BUILT is what
changes the tune. The word counts above stay - they are the whole line, all its parts together.
Each clip lists the shapes to write, one option each: follow them, they are different on every clip on purpose. For example:
- reaction, then the line: "What the dog doing? Bro is running full science experiments out the trunk now."
- the line, then a closer: "How many flips did this guy just do? Genuinely impressive."
- question, then his answer: "Since when does an airbag come with a connecting flight? Bro is landing on a whole Apache."
- set-up, then the question: "He put on a full suit and tie for this. Who is the soda for?"
- three quick ones: "That's my mom. Every light in the house on. Over one chore."
Fit the joke to the shape; never bend the facts for it.
The short part must be about THIS clip or a real reaction to it. "Nah.", "Bro.", "Wait.", "Hold on." as a one-word start is
allowed on one option per clip at most - it is a crutch, not a shape. A second part never restates the first.
Said fast, the way Grant talks. End every part with . ? or ! so the voice takes a breath and starts a new tune. No ellipsis,
no dash, and only the commas a fast talker actually leaves. This outranks any note about one breath or one sentence, and the
older lines you are shown (nearly all one sentence) are for his humour, not their shape."""


# ---- EDITQ1209b: the quality bar (Grant, Dec 9: "longer lines are better just make sure they are always really damn good")
JUDGE_KEEP = 3            # a clip never keeps fewer options than this
JUDGE_RECENT = 80         # newest used lines the judge checks repeats against
JUDGE_WORDS = ((10, 17), (13, 23), (10, 19))   # EDITQ2: words a judge-written line may have (clip 1, middle, last)
JUDGE_TASK = """Grant's Mystikos reaction Shorts: after each clip his voice says ONE reaction line over his drawn
character. He approved longer lines (16-22 words from clip 2) on one condition: "make sure they are always really
damn good". You are that bar. Give every line a verdict:
- strong: he would be proud to post it - a specific, funny angle a viewer would not have thought of: a reframe
  that renames what we saw ("that's not a well, that's a portal to the Upside Down"), a question that calls out
  the absurd part, a bit of his own life that really lands, a sharp named reference - and every word earns its
  place.
- ok: fine, but forgettable.
- weak: FILLER (padded to a length, a second half that adds nothing or restates the first), DESCRIBES (retells
  what the clip showed with no angle), GENERIC (could be said about any clip; a plain "bro looks like X" and
  nothing more), REPEAT (the same joke, frame, reference or punchline word as a line on ANOTHER clip of this
  video - judge the video as a whole), FORCED (a reference or own-life story that does not fit this clip),
  CONFUSING (needs a second listen), or WRONG (states something the notes say does not happen).
Be strict - most lines in a normal video are ok, only a few are strong.
For every clip with NO strong line, write `better`: ONE new line that is strong - only facts from WHAT HAPPENS
(never invent), his voice (casual, often first person or a question, light swearing fine, no slurs), one
sentence said in one breath (a question mark is fine), no dash, no ellipsis, not a repeat of any other clip's
angle; clip 1: 12-16 words, the last clip: 12-18 words, every other clip: 16-22 words. Otherwise `better` = "".
Never mention the ranking, a rank or a number from the list."""
JUDGE_SHAPES = """
SHAPE: the voice gives every one-sentence line the same tune, so a video needs lines built in different ways (a short reaction
then the line, punch first then why, the line then a short closer, two questions, a set-up that ends on a question). Two or
three short parts are not FILLER by themselves - judge whether each part earns its place. When you write `better`, build it in
the shape given for that clip."""       # MOOD1221
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"clip": {"type": "integer"},
                       "lines": {"type": "array", "items": {
                           "type": "object",
                           "properties": {"line": {"type": "integer"},
                                          "verdict": {"type": "string", "enum": ["strong", "ok", "weak"]},
                                          "why": {"type": "string"}},
                           "required": ["line", "verdict", "why"], "additionalProperties": False}},
                       "better": {"type": "string"}},
        "required": ["clip", "lines", "better"], "additionalProperties": False}}},
    "required": ["clips"], "additionalProperties": False,
}


def _editq_judge(brand, title, premise, out, order):
    """Every option strong / ok / weak for the whole video at once; weak ones go (JUDGE_KEEP stay), the most
    likely strong one leads, a clip with no strong line gets the judge's own line first. Mutates out.
    -> {"dropped", "added", "strong", "weak": [...]} for the log."""
    keys = [n for n in order if (out.get(n) or {}).get("options")]
    if BRAIN != "subscription" or not keys:
        return {}
    last = len(keys)
    blocks = []
    shp = settings(brand).get("shapes")                        # MOOD1221
    if shp:
        import vo_variety                                      # noqa: PLC0415
    for k, n in enumerate(keys, 1):
        c = out[n]
        pos = "the first clip" if k == 1 else ("the LAST clip" if k == last else "a middle clip")
        if shp:
            pos += "; shape for `better`: " + vo_variety.SHAPES[vo_variety.ask_for(k)[0]]
        blocks.append("Clip %d (%s).\nWHAT HAPPENS: %s\nLines:\n%s" % (
            k, pos, " ".join((c.get("note") or "no notes").split())[:900],
            "\n".join("%d. (%d words) %s" % (i, len(o["line"].split()), o["line"])
                      for i, o in enumerate(c["options"], 1))))
    try:                       # the channel's newest used lines: the same joke again on the next video is a REPEAT too
        recent = [r.get("final") for r in learned(brand)[:JUDGE_RECENT] if r.get("final")]
    except Exception:                                          # noqa: BLE001
        recent = []
    task = JUDGE_TASK
    if settings(brand).get("shapes"):                      # MOOD1221
        task = task.replace("""one
sentence said in one breath (a question mark is fine), no dash""", """one to
three short parts, each ending on . ? or !, no dash""") + JUDGE_SHAPES
    msg = (task + "\n\nVideo: %s\n" % (title or "(none)") +
           ("Premise: %s\n" % premise if premise else "") +
           (("\nLINES ALREADY USED ON THIS CHANNEL'S LAST VIDEOS (viewers saw them - a line that reuses one of these "
             "jokes, frames or punchlines is REPEAT):\n" + "\n".join("- " + x for x in recent) + "\n") if recent else "") +
           "\n" + "\n\n".join(blocks))
    got, _u = _ask({"messages": [{"role": "user", "content": msg}],
                    "output_config": {"format": {"type": "json_schema", "schema": JUDGE_SCHEMA}}},
                   QUICK, api_ok=False, max_tokens=8000, effort="medium")
    brk = settings(brand).get("sentence_breaks")
    res = {"dropped": 0, "added": 0, "strong": 0, "ok": 0, "weak": []}
    tops = set()
    for cj in got.get("clips") or []:
        k = int(cj.get("clip") or 0)
        if not 1 <= k <= last:
            continue
        n = keys[k - 1]
        c = out[n]
        opts = c["options"]
        verdict = {}
        for x in cj.get("lines") or []:
            i = int(x.get("line") or 0)
            if 1 <= i <= len(opts):
                verdict[i] = (x.get("verdict") or "ok", (x.get("why") or "")[:100])
        keep = [o for i, o in enumerate(opts, 1) if verdict.get(i, ("ok",))[0] != "weak"]
        for i, o in enumerate(opts, 1):
            if len(keep) >= JUDGE_KEEP:
                break
            if o not in keep:
                keep.insert(len(keep), o)
        res["dropped"] += len(opts) - len(keep)
        res["weak"] += [{"clip": k, "line": o["line"][:90], "why": verdict[i][1]}
                        for i, o in enumerate(opts, 1) if verdict.get(i, ("ok",))[0] == "weak"]
        strong = [o for i, o in enumerate(opts, 1) if verdict.get(i, ("ok",))[0] == "strong" and o in keep]
        res["strong"] += len(strong)
        res["ok"] += sum(1 for v in verdict.values() if v[0] == "ok")
        for o in opts:
            i = opts.index(o) + 1
            o["judge"] = verdict.get(i, ("ok", ""))[0]
        better = " ".join((cj.get("better") or "").split()).strip()
        lo, hi = JUDGE_WORDS[0] if k == 1 else (JUDGE_WORDS[2] if k == last else JUDGE_WORDS[1])
        if better and not lo <= len(better.split()) <= hi:      # EDITQ2: its own line must keep the lengths too
            res["off_length"] = res.get("off_length", 0) + 1
            better = ""
        if not strong and better and better.lower() not in [o["line"].lower() for o in keep]:
            keep.insert(0, {"line": better, "v3": settle_v3(better, None, brk), "src": "judge", "judge": "strong"})
            res["added"] += 1
        elif strong:
            lead = next((o for o in strong if " ".join(_words(o["line"])[:2]) not in tops), strong[0])
            keep.remove(lead)
            keep.insert(0, lead)
        c["options"] = keep
        c["best"] = 1
        tops.add(" ".join(_words(keep[0]["line"])[:2]))
    _log({"kind": "judge", "brand": brand, "title": (title or "")[:80], "clips": last, "dropped": res["dropped"],
          "added": res["added"], "strong": res["strong"], "ok": res["ok"], "off_length": res.get("off_length", 0),
          "weak": res["weak"][:20]})
    return res


# EDITQ1209: replaces "## Length" in TASK when voiceover.json editq_lines is on
LINES_V2 = """## Length (EDITQ1209: measured on 1,531 published reactions, Dec 2026)

In the desk edit every line plays AFTER its clip, over the character - not over
the clip - so the clip's length does not limit the line. On the published
Shorts, viewers held better through longer reactions: from the second clip
on, a 17-19 word line lost viewers about 10% more slowly per second than a
14-16 word one, and a second of reaction cost about a third as many viewers
as a second of clip. The first switch from clip to reaction loses the most
viewers (about 14 in 100), so the first clip stays punchy.
- Clip 1: 12-16 words.
- Every other clip: most options 16-22 words (about 4-5.5 seconds said), at
  most one under 13 words. A fuller reaction, not a padded one: the reaction
  and then a second beat that tops it - a specific detail, a bit of his own
  life, a second angle on the same moment. Never filler, never retelling what
  the clip showed.
- The last clip: 12-18 words of reaction (plus the subscribe ask when it is
  asked for).

## What held viewers (same data)

From the second clip on, three kinds of line held viewers better than the
average line, measured inside the same video:
- a question that calls out the absurd part ("Who puts on a full suit and tie
  just to get blasted in the face with soda?") - about 12% slower loss;
- a reframe that renames what we are looking at ("Nah, that's not a well,
  that's a straight-up portal to the Upside Down", "Bro didn't unlock his car,
  he pulled the sword out of the stone") - about 16%;
- a bit of his own life ("My mom did that exact hiss through her teeth right
  before she whooped my ass in Walmart", "My sister did the exact same thing to
  me over one birthday candle") - about 9%.
Plain look-alike comparisons ("bro looks like X") held a little worse than
average. So from clip 2 on, every clip gets at least one question, one
reframe and one line from his own life among its options.

## The bar (Grant, Dec 9: "make sure they are always really damn good")

Longer only works when every word earns it. Never write a line that:
- pads - a second half that restates the first, "honestly", "like for real",
  "no cap" tacked on to reach a length;
- only describes what the clip showed ("he slipped and fell into the pool");
- could be said about any clip ("this is crazy", "bro is not okay", a plain
  "bro looks like X" and nothing more);
- repeats the joke, frame, reference or punchline word of a line on another
  clip of this video (two "my mom whooped me" stories, two "that's not X,
  that's Y" lines leading);
- forces a reference or a story from his life that does not really fit.
Every line has one specific hook a viewer would not have thought of."""


def _editq_star(brand):
    """EDITQ1209: the star predictor is told what held viewers (only with voiceover.json editq_lines on)."""
    if not settings(brand).get("editq_lines"):
        return ""
    return ("What holds viewers on the published Shorts (measured Dec 2026): fuller reactions of about 16-22 words, "
            "questions that call out the absurd part, reframes (\"that's not a well, that's a portal to the Upside "
            "Down\") and bits of his own life. When two lines are close for them, rank the one like that higher.\n\n")


def _task(brand):
    """TASK for this channel: with _BREAKS in place of the one-breath rule
    when its voiceover.json says sentence_breaks, and without `v3` when the
    channel's voice ignores the markup (v3_on)."""
    t = TASK
    if settings(brand).get("editq_lines"):                 # EDITQ1209
        i = t.find("## Length")
        j = t.find("\n\nFor EACH clip write")
        t = t[:i] + LINES_V2 + t[j:] if 0 <= i < j else t
    if settings(brand).get("sentence_breaks"):
        i = t.find("Every line is ONE continuous sentence")
        j = t.find("\n\nFor each line also give")
        t = t[:i] + (SHAPES if settings(brand).get("shapes") else _BREAKS) + t[j:] if 0 <= i < j else t
    if not v3_on(brand):
        i = t.find("\n\nFor each line also give `v3`")
        j = t.find("\n\nPick `best`")
        t = t[:i] + t[j:] if 0 <= i < j else t
    return t


def v3_on(brand):
    """Does this channel's voice read v3 markup? Mystikos's clone runs on
    eleven_multilingual_v2, which strips [tags] (render) - so its `v3` was a
    word-for-word copy of the line (35 of 35 measured 2026-10-25): a quarter
    of the writer's output spent on nothing."""
    return (settings(brand).get("model") or EL_MODEL).startswith(("eleven_v3", "eleven_v4"))


def _schema(v3):
    if v3:
        return SCHEMA
    s = json.loads(json.dumps(SCHEMA))
    opt = s["properties"]["clips"]["items"]["properties"]["options"]["items"]
    opt["properties"].pop("v3")
    opt["required"] = ["line"]
    return s


SCHEMA = {
    "type": "object",
    "properties": {
        # first, so the lines are written after it (Grant 2026-10-21)
        "premise": {"type": "string"},
        "clips": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "clip": {"type": "integer"},
                    "options": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"line": {"type": "string"},
                                           "v3": {"type": "string"}},
                            "required": ["line", "v3"],
                            "additionalProperties": False,
                        },
                    },
                    "best": {"type": "integer"},
                },
                "required": ["clip", "options", "best"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["premise", "clips"],
    "additionalProperties": False,
}


# Grant 2026-10-17: the lines on his Claude SUBSCRIPTION (claude -p on this
# machine) instead of the API - same request, same schema; sub_claude falls
# back to the API by itself on a login/limit/timeout problem. app.py sets
# this from config "vo_brain".
BRAIN = "subscription"


def _anthropic():
    real = _anthropic_api
    if BRAIN == "subscription":
        try:
            rig = os.path.join(os.path.dirname(HERE), "ranking", "rig")
            if rig not in sys.path:
                sys.path.insert(0, rig)
            import sub_claude                                  # noqa: PLC0415
            return sub_claude.SubClient(real, "")
        except Exception as exc:                               # noqa: BLE001
            print("aivo: subscription unavailable (%s) - using the API" % str(exc)[:120])
    return real()


def _anthropic_api():
    with _LOCK:
        c = _CACHE.get("anthropic")
        import vojudge                                         # noqa: PLC0415
        k = vojudge.key()
        if not k:
            raise ProviderError("no Anthropic key (data/anthropic.key)", 0, "no_key")
        if c is None or getattr(c, "_rd_key", None) != k:
            import anthropic                                   # noqa: PLC0415
            # Several minutes: a 6-clip short with thinking on is ~1 min,
            # and a slow API day must not look like a failure.
            c = anthropic.Anthropic(api_key=k, timeout=600.0, max_retries=2)
            c._rd_key = k
            _CACHE["anthropic"] = c
        return c


def _system(brand):
    """The voice sample, the rules, the brand and the task, as one block
    cached for five minutes - "More lines" right after reads it back.

    Not the corpus: 181,548 tokens, $1.82 of every video's $1.90.
    voice/build_sample.py draws the sample from it."""
    persona = _read("%s.md" % re.sub(r"[^a-z0-9_-]", "", (brand or "").lower()))
    sample = _read("sample.md")
    if not sample:
        raise ProviderError("voice/sample.md is missing - run py voice/build_sample.py", 0, "no_corpus")
    text = "\n\n".join(x for x in (sample, _read("rules.md"), persona, taste_text(brand), learned_text(brand),
                                   retention_text(brand),
                                   _read("v3.md") if v3_on(brand) else "", _task(brand).format(n=OPTIONS)) if x)
    return [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]


def retention_text(brand):
    """Which of their lines held viewers on the published Shorts and which
    lost them (vo_retention.py, refreshed daily by app.py); '' when off,
    too little data, or anything fails."""
    if not settings(brand).get("retention", True):
        return ""
    try:
        import vo_retention                                    # noqa: PLC0415
        return vo_retention.text(brand)
    except Exception as exc:                                   # noqa: BLE001
        _log({"kind": "retention", "brand": brand, "error": str(exc)[:200]})
        return ""


def _usd(u):
    return round((u.get("in", 0) * USD_IN + u.get("out", 0) * USD_OUT
                  + u.get("cw", 0) * USD_CW + u.get("cr", 0) * USD_CR), 4)


def _words(s):
    s = re.sub(r"\[[^\]]*\]", " ", s or "").lower().replace("’", "'")
    return re.findall(r"[a-z0-9']+", s)


_TOK = __import__("re").compile(r"[A-Za-z0-9'\u2019]+")


def keep_caps(line, v3):
    """v3 with the line's ALL-CAPS words put back. -> str.

    Grant, 2026-10-18: the list showed "eating a WHOLE hardwood floor" and
    the box said "whole". Only when both say the same words; a word the
    line writes in capitals (two letters or more) is written that way in
    v3 too. Anything else in v3 is left as it is."""
    v3 = v3 or ""
    a = list(_TOK.finditer(line or ""))
    b = list(_TOK.finditer(v3))
    norm = lambda m: m.group(0).lower().replace("\u2019", "'")
    if len(a) != len(b) or [norm(m) for m in a] != [norm(m) for m in b]:
        return v3
    out, at = [], 0
    for ma, mb in zip(a, b):
        w = ma.group(0)
        caps = sum(ch.isalpha() for ch in w) >= 2 and w.isupper()
        out.append(v3[at:mb.start()])
        out.append(w if caps else mb.group(0))
        at = mb.end()
    out.append(v3[at:])
    return "".join(out)


def keep_breaks(line, v3):
    """v3 with the line's sentence breaks put back. -> str.

    Grant, 2026-10-18: lines stored before then had their . ? ! turned into
    commas in v3, so the box would say one run-on while the line has two
    sentences. Only when both say the same words: wherever the line has a
    . ? ! between two words and v3 does not, the line's gap is used and the
    next word takes the line's capital."""
    v3 = v3 or ""
    a = list(_TOK.finditer(line or ""))
    b = list(_TOK.finditer(v3))
    norm = lambda m: m.group(0).lower().replace("\u2019", "'")
    if not b or len(a) != len(b) or [norm(m) for m in a] != [norm(m) for m in b]:
        return v3
    stop = __import__("re").compile(r"[.!?]")
    out = [v3[:b[0].start()]]
    for k in range(len(b)):
        w = b[k].group(0)
        if k:
            ga = (line or "")[a[k - 1].end():a[k].start()]
            gb = v3[b[k - 1].end():b[k].start()]
            if stop.search(ga) and not stop.search(gb):
                out.append(ga)
                if a[k].group(0)[:1].isupper():
                    w = w[:1].upper() + w[1:]
            else:
                out.append(gb)
        out.append(w)
    out.append(v3[b[-1].end():])
    return "".join(out)


def spoken(line, v3, breaks=False):
    """What the box says for one option. -> str.

    v3 flowed, with the line's CAPS (keep_caps) and, on a sentence_breaks
    channel, the line's . ? ! between sentences (keep_breaks)."""
    line = flow(line or "", breaks)
    v = keep_caps(line, flow(v3 or line, breaks))
    return keep_breaks(line, v) if breaks else v


def settle_v3(line, v3, breaks=False):
    """The v3 markup, only if it says exactly the line's words. -> str.

    The whole contract of `v3` is "same words, better delivery"; a model
    that slipped a word in would have Grant approve one sentence and hear
    another. Fails safe to the plain line."""
    v = spoken(line, v3, breaks) if v3 else ""
    return v if v and _words(v) == _words(line) else flow(line, breaks)


def _sub():
    rig = os.path.join(os.path.dirname(HERE), "ranking", "rig")
    if rig not in sys.path:
        sys.path.insert(0, rig)
    import sub_claude                                          # noqa: PLC0415
    return sub_claude


def _ask(kw, model, api_ok=True, max_tokens=16000, effort=EFFORT):
    """One Claude answer, parsed. On the subscription it is ONE turn with the
    images inline (sub_claude.answer_inline); if that fails, the old way -
    claude -p opening files, then (api_ok only) the paid API, as before.
    kw: {"system"?, "messages", "output_config": {"format": ...}}.
    -> (dict, usage dict)."""
    zero = {"in": 0, "out": 0, "cw": 0, "cr": 0, "stop": "end_turn"}
    if BRAIN == "subscription":
        sc = _sub()
        try:
            text, secs = sc.answer_inline(kw, model)
            return json.loads(text), dict(zero, model="subscription-inline/" + model, secs=secs)
        except Exception as exc:                               # noqa: BLE001
            _log({"kind": "inline", "model": model, "error": str(exc)[:200]})
            if not api_ok:
                text, secs, _f, _i = sc._answer(kw, model)
                return json.loads(text), dict(zero, model="subscription/" + model, secs=secs)
    elif not api_ok:
        raise ProviderError("this call only runs on the subscription", 0, "no_sub")
    extra = {"system": kw["system"]} if kw.get("system") else {}
    r = _anthropic().beta.messages.create(
        model=MODEL, max_tokens=max_tokens,
        # A declined request is re-run on Anthropic's recommended fallback
        # model instead of coming back empty - opt-in, same as vojudge.
        betas=["server-side-fallback-2026-07-01"],
        extra_body={"fallbacks": "default"},
        messages=kw["messages"],
        output_config={"effort": effort, "format": kw["output_config"]["format"]}, **extra)
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens,
         "cw": getattr(r.usage, "cache_creation_input_tokens", 0) or 0,
         "cr": getattr(r.usage, "cache_read_input_tokens", 0) or 0,
         "stop": r.stop_reason, "model": getattr(r, "model", MODEL)}
    u["usd"] = _usd(u)
    if r.stop_reason != "end_turn":
        raise ProviderError("Claude stopped early (%s)" % r.stop_reason, 0, str(r.stop_reason))
    return json.loads(next((b.text for b in r.content if b.type == "text"), "{}")), u


def _prep(video, segs):
    """{n: (contact sheet, what is heard)} for every clip - made while Argon
    watches. One after another: the whisper model is not shared across threads."""
    out = {}
    for sg in segs:
        hs = sg.get("holes")
        out[sg["n"]] = (contact_sheet(video, sg["start"], sg["end"], holes=hs),
                        heard(video, sg["start"], sg["end"], holes=hs))
    return out


def _seg_secs(sg):
    return float(sg["end"]) - float(sg["start"]) - sum(b - a for a, b in sg.get("holes") or [])


def _keep_best(c, fn):
    """Change c["options"] with fn(options) -> options, the star staying on
    the same line when it survives."""
    opts = c["options"]
    star = opts[c["best"] - 1]["line"] if opts and 1 <= c.get("best", 1) <= len(opts) else ""
    c["options"] = fn(opts)
    c["best"] = next((i for i, o in enumerate(c["options"], 1) if o["line"] == star), 1)


def _vary_openers(out, order):
    """Writers working side by side cannot see each other's openings, so the
    video-wide rule of TASK is enforced here: any two-word opening at most
    twice in the video, each HABIT frame once. Extras go, in playing order,
    while their clip keeps FIT_KEEP lines. -> lines dropped."""
    seen, gone = {}, 0
    for n in order:
        c = out.get(n)
        if not c:
            continue

        def thin(opts):
            nonlocal gone
            keep = []
            for k, o in enumerate(opts):
                w = _words(o["line"])
                two, whole = " ".join(w[:2]), " ".join(w)
                habit = next((h for h in HABIT if whole.startswith(h)), "")
                over = seen.get(two, 0) >= 2 or (habit and seen.get(habit, 0) >= 1)
                if over and len(keep) + (len(opts) - k - 1) >= FIT_KEEP:
                    gone += 1
                    continue
                keep.append(o)
                seen[two] = seen.get(two, 0) + 1
                if habit:
                    seen[habit] = seen.get(habit, 0) + 1
            return keep
        _keep_best(c, thin)
    return gone


def _fit(out, segs):
    """Drop the options too long to say over their clip (more than FIT_WPS
    words a second - he picked those 15% less), longest first, keeping
    FIT_KEEP. -> lines dropped."""
    gone = 0
    for sg in segs:
        c = out.get(sg["n"])
        secs = max(_seg_secs(sg), 0.5)
        if not c:
            continue

        def trim(opts):
            nonlocal gone
            opts = list(opts)
            while len(opts) > FIT_KEEP:
                # the subscribe ask on the last clip (CTA_LAST) goes last
                pool = [o for o in opts if "subscrib" not in o["line"].lower()] or opts
                worst = max(pool, key=lambda o: len(_words(o["line"])))
                if len(_words(worst["line"])) / secs <= FIT_WPS:
                    break
                opts.remove(worst)
                gone += 1
            return opts
        _keep_best(c, trim)
    return gone


FRAME_NOTE_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"clip": {"type": "integer"}, "note": {"type": "string"}},
        "required": ["clip", "note"], "additionalProperties": False}}},
    "required": ["clips"], "additionalProperties": False,
}
FRAME_NOTE_TASK = """Grant makes reaction Shorts: a compilation titled "%s", one funny spoken line per clip. A video
model normally watches each clip with sound and writes notes for the line writer; it could not watch the clips
below. For each, you get 16 stills (a 4x4 sheet, left to right, top to bottom, spread evenly through the clip)
and an automatic transcript of what is heard (may be wrong, or song lyrics). Write the notes it would have
written, plain text, about 150-250 words per clip, in these parts:
WHAT HAPPENS: in order, who/what is on screen, the actions, faces and reactions, how it ends.
WHO: everyone who matters; name a streamer, celebrity, athlete or character only when the stills make it
certain (a name or handle on screen, an unmistakable face); otherwise how they look and the role they play.
HEARD: from the transcript only; mark stock soundboard meme sounds the uploader added (vine boom, "bruh",
"emotional damage", the "oh no" laugh and the like) as "(soundboard)".
PAYOFF: the most surprising, funny or absurd moment and why it is funny.
WORTH A LINE: 3 to 5 different things a comedian could react to, best first - never a soundboard sound.
REFERENCES: any movie, show, game, meme or song the clip or its edit references, or "none".
Describe only what the stills clearly show. Whenever they cannot tell (whether something made contact, who did
what, whether someone got hurt, how it ended between two stills), write "unclear" for it. Do not write jokes."""


def frame_notes(video, title, segs, prep, brand):
    """Argon's notes, written by Claude from 16 stills + the transcript, for
    the clips Argon could not watch (Grant 2026-10-25). The last 6 days: with
    a note 79% of lines were used as offered and 8% written from scratch,
    without one 55% and 34%. -> {n: note}, marked as stills-only."""
    if not segs:
        return {}
    t0 = time.time()
    content = [{"type": "text", "text": FRAME_NOTE_TASK % (title or "(no title)")}]
    for i, sg in enumerate(segs, 1):
        said = (prep.get(sg["n"]) or (b"", ""))[1]
        content.append({"type": "text", "text": "Clip %d (%.1f s).%s" % (
            i, _seg_secs(sg), (" Transcript: \"%s\"" % said) if said else " Transcript: nothing heard.")})
        sheet = contact_sheet(video, sg["start"], sg["end"], width=300, grid=4, holes=sg.get("holes"))
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                    "data": base64.b64encode(sheet).decode("ascii")}})
    got, _u = _ask({"messages": [{"role": "user", "content": content}],
                    "output_config": {"format": {"type": "json_schema", "schema": FRAME_NOTE_SCHEMA}}},
                   QUICK, api_ok=False)
    out = {}
    for c in got.get("clips") or []:
        k = int(c.get("clip") or 0)
        if 1 <= k <= len(segs) and (c.get("note") or "").strip():
            out[segs[k - 1]["n"]] = ("(Argon could not watch this clip - these notes are from 16 stills and the "
                                     "transcript, so trust them less than watched notes)\n" + c["note"].strip())
    _log({"kind": "frame_notes", "brand": brand, "clips": len(segs), "noted": len(out),
          "secs": round(time.time() - t0, 1)})
    return out


# THE SUBSCRIBE ASK ON THE LAST CLIP (Grant 2026-10-26: "a lot of my videos
# have a cta style last commentary"). The corpus ends that way again and again
# - "Subscribe before he lands, if you're fast" - and offering it makes the
# last clip, the one they write from scratch most, easier. voiceover.json
# cta_last: false turns it off for a channel.
CTA_LAST = ("\nTHE SUBSCRIBE ASK: their videos usually end on a reaction that carries the subscribe ask, so at "
            "least 2 of this clip's options do too - the reaction first, then the ask, tied to this clip the way "
            "they say it: \"Subscribe before he lands, if you're fast\", \"Subscribe before the ice breaks if "
            "you're fast\", \"Subscribe before it goes in if you're fast\", \"Subscribe if you would ever risk "
            "your aura like these guys\". A \"before ...\" names something that happens LATER in this clip than "
            "the line is said (the notes give the seconds). Keep each one sayable over the clip - a short reaction "
            "plus the ask. These two may be two sentences.")


def write_lines(video, title, segs, brand, avoid=None, fixes=None):
    """Claude writes OPTIONS lines per clip.

    segs: [{"n", "start", "end"}] in playing order. avoid: {n: [lines]}
    already offered, for "more lines" on one clip.
    -> ({n: {"options": [{"line", "v3"}], "best": i}}, usage dict)."""
    from concurrent import futures                             # noqa: PLC0415
    cfg = settings(brand)
    t0 = time.time()
    tm = {}
    # Argon watches and the stills are made at the same time
    with futures.ThreadPoolExecutor(2) as ex:
        fw = ex.submit(watch_clips, video, title, segs, brand)
        fp = ex.submit(_prep, video, segs)
        watched, prep = fw.result(), fp.result()
    tm["watch"] = round(time.time() - t0, 1)
    notes = {n: w["note"] for n, w in watched.items()}
    blind = [sg for sg in segs if not notes.get(sg["n"]) and sg["n"] not in (fixes or {})]
    if blind and cfg.get("watch", True) and cfg.get("fallback_watch", True):
        t1 = time.time()

        def one(sg):                   # one clip a call, side by side: 8 clips in one took 52-86 s
            try:
                return frame_notes(video, title, [sg], prep, brand)
            except Exception as exc:                           # noqa: BLE001
                _log({"kind": "frame_notes", "brand": brand, "error": str(exc)[:200]})
                return {}
        with futures.ThreadPoolExecutor(min(8, len(blind))) as ex:
            for got in ex.map(one, blind):
                notes.update(got)
        tm["frame_notes"] = round(time.time() - t1, 1)
    # Grant's corrections (the Fix box) go FIRST, ahead of what Argon saw: the
    # writer, the fact check and the star predictor all read the note.
    for n, fx in (fixes or {}).items():
        notes[n] = ("GRANT'S CORRECTION - he watched this clip himself; wherever Argon's notes or the stills "
                    "disagree, this is what really happens: " + fx +
                    ("\n\nArgon's notes:\n" + notes[n] if notes.get(n) else ""))
    texts = {}
    for i, sg in enumerate(segs, 1):
        sheet, said = prep[sg["n"]]
        txt = "Clip %d (%.1f s)." % (i, _seg_secs(sg))
        if said:
            txt += " Heard inside the clip: \"%s\"" % said
        note = notes.get(sg["n"]) or ""
        if note:
            txt += ("\nWATCHED WITH SOUND (Gemini 4 Argon watched the actual clip - trust this over the stills "
                    "for what happens, when, and what is heard):\n" + note)
        past = similar_lines(brand, note, said, title)
        if past:
            txt += "\n" + past
        if cfg.get("shapes"):                                  # MOOD1221: every clip gets its own set of line shapes
            import vo_variety                                  # noqa: PLC0415
            txt += vo_variety.ask_text(i + (3 if avoid else 0), OPTIONS)
        old = (avoid or {}).get(sg["n"]) or []
        if old:
            txt += "\nAlready offered for this clip - write NEW ones, not these:\n" + \
                   "\n".join("- " + x for x in old)
        if i == len(segs) > 2 and not avoid:
            # THE LAST CLIP (2026-10-25): they wrote their own line on it more
            # than on any other - 21 written to 51 used, against 12 to 89 on clip 1.
            txt += ("\nTHIS IS THE LAST CLIP - the one the viewer leaves on, usually the top entry. They write "
                    "their own line here more than on any other clip because the offers fall short, so write %d "
                    "options for it instead of %d, make every one count, and lean a little shorter - a closer "
                    "lands harder." % (OPTIONS + 2, OPTIONS))
            if cfg.get("cta_last", True):
                txt += CTA_LAST
        texts[i] = [{"type": "text", "text": txt}, {"type": "image", "source": {
            "type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(sheet).decode("ascii")}}]

    # THE WRITERS, side by side: WRITE_CHUNK clips each. Every writer sees the
    # whole video (the other clips' notes, without their stills) and is given
    # its own share of the four habit frames; _vary_openers does the rest.
    head = ("Video title: %s\nThat title is the premise: every clip is one entry in what it ranks - know "
            "what that is before you react.\n%d clips, in the order they play." % (title or "(none)", len(segs)))
    chunk = int(cfg.get("write_chunk") or 0)
    idx = list(range(1, len(segs) + 1))
    groups = [idx] if chunk <= 0 or len(idx) <= chunk else [idx[k:k + chunk] for k in range(0, len(idx), chunk)]

    def request(gi, mine):
        content = [{"type": "text", "text": head}]
        if len(groups) > 1:
            frames = [h for j, h in enumerate(HABIT) if j % len(groups) == gi]
            content[0]["text"] += (
                "\n\nSeveral writers work on this video at the same time. YOU write the lines for clip%s %s ONLY - "
                "your answer holds exactly %s, by %s number%s. The other clips are summed up first so you know the "
                "whole video; they are not yours. To keep openings varied across the video, of the four habit "
                "frames you may use only %s; never open with the others." % (
                    "s" if len(mine) > 1 else "", " and ".join(str(x) for x in mine),
                    "those clips" if len(mine) > 1 else "that clip", "their" if len(mine) > 1 else "its",
                    "s" if len(mine) > 1 else "", " / ".join('"%s"' % f for f in frames) or "none of them"))
            others = ["Clip %d (%.1f s): %s" % (i, _seg_secs(segs[i - 1]),
                                               " ".join((notes.get(segs[i - 1]["n"]) or "no notes").split())[:400])
                      for i in idx if i not in mine]
            content.append({"type": "text", "text": "THE OTHER CLIPS (context only):\n" + "\n".join(others)})
        for i in mine:
            content += texts[i]
        return _ask({"system": _system(brand), "messages": [{"role": "user", "content": content}],
                     "output_config": {"format": {"type": "json_schema", "schema": _schema(v3)}}}, WRITER)

    v3 = v3_on(brand)
    t1 = time.time()
    with futures.ThreadPoolExecutor(len(groups)) as ex:
        answers = list(ex.map(lambda g: request(*g), enumerate(groups)))
    tm["write"] = round(time.time() - t1, 1)
    u = {"in": 0, "out": 0, "cw": 0, "cr": 0, "usd": 0.0, "stop": "end_turn",
         "model": answers[0][1].get("model"), "calls": len(groups)}
    for _p, uu in answers:
        for k in ("in", "out", "cw", "cr", "usd"):
            u[k] += uu.get(k) or 0
    premise = next((p.get("premise") for p, _uu in answers if p.get("premise")), "")
    _log({"kind": "premise", "brand": brand, "title": (title or "")[:80], "premise": (premise or "")[:400]})
    brk = cfg.get("sentence_breaks")
    out = {}
    for (parsed, _uu), mine in zip(answers, groups):
        for c in parsed.get("clips") or []:
            i = int(c.get("clip") or 0)
            if i not in mine:
                continue
            opts = []
            for o in c.get("options") or []:
                line = re.sub(r"\s+", " ", (o.get("line") or "")).strip()
                if line and line.lower() not in [x["line"].lower() for x in opts]:
                    opts.append({"line": line, "v3": settle_v3(line, o.get("v3") if v3 else None, brk)})
            best = int(c.get("best") or 1)
            out[segs[i - 1]["n"]] = {"options": opts[:OPTIONS + 2],
                                     "best": best if 1 <= best <= len(opts) else 1,
                                     "note": notes.get(segs[i - 1]["n"]) or ""}
    if cfg.get("argon_lines", True):
        for n, c in out.items():
            if n not in (fixes or {}):        # Argon misread a fixed clip - its lines go too
                _mix_argon(c, (watched.get(n) or {}).get("lines") or [], brk, (avoid or {}).get(n) or [])
    order = [sg["n"] for sg in segs]
    tm["openers_dropped"] = _vary_openers(out, order)
    # EDITQ1209: in the desk edit the line plays after its clip - no clip-length cut with editq_lines on
    tm["long_dropped"] = 0 if cfg.get("editq_lines") else _fit(out, segs)

    # THE FACT CHECK AND THE STAR PICK, per writer group, all side by side -
    # each needs only the lines. (One call each for the whole video took
    # 45-50 s and 62-77 s, one after the other before that.) The check works
    # on a copy and says which lines go; the pick ranks every line and is
    # applied to whatever survives.
    t1 = time.time()
    parts = [[segs[i - 1]["n"] for i in mine if segs[i - 1]["n"] in out] for mine in groups]
    parts = [p for p in parts if p]

    def job(kind, part):
        try:
            if kind == "check":
                return kind, check_lines(brand, title, json.loads(json.dumps({n: out[n] for n in part})))
            return kind, pick_stars(brand, title, {n: out[n] for n in part}, premise)
        except Exception as exc:                               # noqa: BLE001
            _log({"kind": kind, "brand": brand, "error": str(exc)[:200]})
            return kind, {}
    dropped, ranks = {}, {}
    with futures.ThreadPoolExecutor(max(1, 2 * len(parts))) as ex:
        for kind, got in ex.map(lambda a: job(*a), [(k, p) for p in parts for k in ("check", "star")]):
            (dropped if kind == "check" else ranks).update(got)
    tm["check_star"] = round(time.time() - t1, 1)
    tops = {}
    for n in order:
        c = out.get(n)
        if not c:
            continue
        gone = set(x.lower() for x in dropped.get(n) or [])
        if gone:
            _keep_best(c, lambda opts: [o for o in opts if o["line"].lower() not in gone])
        rank = ranks.get(n)
        if rank:
            # Most likely first (Grant 2026-10-25): the eye can stop early.
            pos = {line: k for k, line in enumerate(rank)}
            c["options"] = sorted(c["options"], key=lambda o: pos.get(o["line"], len(pos)))[:SHOW_MAX]
            c["best"] = 1
            # The groups were ranked apart: no two clips lead with the same
            # two words - the next line that opens differently goes first.
            if c["options"] and " ".join(_words(c["options"][0]["line"])[:2]) in tops:
                k = next((k for k, o in enumerate(c["options"])
                          if " ".join(_words(o["line"])[:2]) not in tops), 0)
                c["options"].insert(0, c["options"].pop(k))
        if c["options"]:
            tops[" ".join(_words(c["options"][c["best"] - 1]["line"])[:2])] = n
    if cfg.get("editq_lines") and cfg.get("editq_judge", True):     # EDITQ1209b: the quality bar
        t1 = time.time()
        try:
            tm["judge"] = (_editq_judge(brand, title, premise, out, order) or {}).get("dropped", 0)
        except Exception as exc:                               # noqa: BLE001
            _log({"kind": "judge", "brand": brand, "error": str(exc)[:200]})
        tm["judge_s"] = round(time.time() - t1, 1)
    if cfg.get("shapes"):                                      # MOOD1221: no line shape leads too many clips
        try:
            import vo_variety                                  # noqa: PLC0415
            tm["shapes"] = vo_variety.spread_shapes(out, order)
        except Exception as exc:                               # noqa: BLE001
            _log({"kind": "shapes", "brand": brand, "error": str(exc)[:200]})
    tm["total"] = round(time.time() - t0, 1)
    _log(dict(kind="timing", brand=brand, clips=len(segs), writers=len(groups),
              notes=sum(1 for sg in segs if notes.get(sg["n"])), **tm))
    u["usd"] = round(u["usd"], 4)
    return out, u


# ---- the star: a predictor trained on his picks (2026-10-19) --------------
# Grant: "the starred line i almost never use". The writer's own bet hit
# 21% (random 20%); this call sees his past choices and hit 43% on a
# held-out backtest (rdstage/vobt/backtest.py). Text only, no frames.
# 2026-10-25: it ranks EVERY line, most likely first, and the tab shows them
# in that order; on the model in voiceover.json star_model.
STAR_ROWS = 80            # newest rows of his shown to the predictor
STAR_SCHEMA = {
    "type": "object",
    "properties": {"picks": {"type": "array", "items": {
        "type": "object",
        "properties": {"clip": {"type": "integer"},
                       "order": {"type": "array", "items": {"type": "integer"}}},
        "required": ["clip", "order"], "additionalProperties": False}}},
    "required": ["picks"], "additionalProperties": False,
}


def _star_example(r):
    s = "\n".join("%d. %s" % (i, o) for i, o in enumerate(r.get("offered") or [], 1))
    if r["kind"] == "kept":
        a = "He used #%d unchanged." % r["option"]
    elif r["kind"] == "edited":
        a = "He used #%d, edited to: \"%s\"" % (r["option"], r["final"])
    else:
        a = "He used none of them and wrote his own: \"%s\"" % r["final"]
    return "Video: %s\n%s\n-> %s" % (r.get("title") or "", s, a)


def pick_stars(brand, title, clips, premise="", model=None, rows=None):
    """clips: {n: {"options": [{"line"}], ...}} -> {n: [every line, the one
    he is most likely to pick first]}. {} with too little history (under 20
    picks). `rows` (newest first) is for the backtest."""
    rows = [r for r in (rows if rows is not None else _human_rows(brand)) if r.get("offered")][:STAR_ROWS]
    if len(rows) < 20 or not clips:
        return {}
    keys = [n for n in clips if clips[n].get("options")]
    msg = ("Grant makes reaction Shorts (he and his editor Dio pick the lines - treat their picks as one taste). "
           "For each clip an AI offers several one-line reactions and they pick one (or edit one, or write their "
           "own). Below are the rules learned from that taste, then their past choices, oldest first. For each "
           "NEW clip rank EVERY numbered line by how likely they are to pick it, most likely first - the one they "
           "would use, not the one you like best. They do not want the same first words over and over: never "
           "put first, in two clips of this video, lines that open with the same two words - when two lines are "
           "close, rank the one that opens differently higher. When the clip references a movie, meme or song "
           "and a line plays off it, that is usually the pick.\n\n" + _editq_star(brand) + taste_text(brand) +
           "\n\n## Their past choices\n\n" + "\n\n".join(_star_example(r) for r in reversed(rows)) +
           "\n\n## New clips - video: %s\n\n" % (title or "(none)") +
           (("The video's premise - they want the line that plays off it, not one that only describes the "
             "clip: %s\n\n" % premise) if premise else "") +
           "\n\n".join("Clip %d.%s\n%s" % (k, (" What happens: " + clips[n]["note"][:700])
                                              if clips[n].get("note") else "",
                                              "\n".join("%d. %s" % (i, o["line"]) for i, o in
                                                        enumerate(clips[n]["options"], 1)))
                       for k, n in enumerate(keys, 1)))
    t0 = time.time()
    got, _u = _ask({"messages": [{"role": "user", "content": msg}],
                    "output_config": {"format": {"type": "json_schema", "schema": STAR_SCHEMA}}},
                   model or settings(brand).get("star_model") or QUICK, max_tokens=2000, effort="low")
    out = {}
    for p in got.get("picks") or []:
        k = int(p.get("clip") or 0)
        if not 1 <= k <= len(keys):
            continue
        opts = clips[keys[k - 1]]["options"]
        seen, rank = set(), []
        for b in p.get("order") or []:
            b = int(b or 0)
            if 1 <= b <= len(opts) and b not in seen:
                seen.add(b)
                rank.append(opts[b - 1]["line"])
        if rank:
            out[keys[k - 1]] = rank + [o["line"] for i, o in enumerate(opts, 1) if i not in seen]
    _log({"kind": "star", "brand": brand, "clips": len(keys), "picked": len(out),
          "changed": sum(1 for n, r in out.items()
                         if clips[n]["options"][(clips[n].get("best") or 1) - 1]["line"] != r[0]),
          "model": model or settings(brand).get("star_model"), "secs": round(time.time() - t0, 1)})
    return out


# ---- Gemini 4 Argon watches each clip with sound (2026-10-20) ------------
ARGON_EXAMPLES = 12       # his newest lines shown to Argon for the voice of its own lines


def watch_clips(video, title, segs, brand):
    """{n: {"note": what Argon saw and heard, "lines": its own}} for every
    clip, ALL AT ONCE (2026-10-25: 5 at a time made a 6-clip video two waves);
    {} when the channel has watch off or anything fails (argon_watch.watch
    returns an empty note per failed clip)."""
    if not settings(brand).get("watch", True) or not segs:
        return {}
    try:
        import argon_watch                                     # noqa: PLC0415
        from concurrent import futures                         # noqa: PLC0415
        ex_lines = [r["final"] for r in _human_rows(brand) if r.get("final")][:ARGON_EXAMPLES]
        if settings(brand).get("watch_engine", "astra") == "astra":   # ASTRA1216: Astra (ChatGPT Pro via Codex) watches
            import astra_watch                                 # noqa: PLC0415
            got = astra_watch.watch_many(video, title, segs, ex_lines)
            return {n: w for n, w in got.items() if w.get("note")}
        with futures.ThreadPoolExecutor(min(8, len(segs))) as ex:
            got = ex.map(lambda sg: (sg["n"], argon_watch.watch(video, sg["start"], sg["end"], title,
                                                                 ex_lines, holes=sg.get("holes"))), segs)
            return {n: w for n, w in got if w.get("note")}
    except Exception as exc:                                   # noqa: BLE001
        _log({"kind": "watch", "brand": brand, "error": str(exc)[:200]})
        return {}


def _mix_argon(clip, lines, brk, avoid=()):
    """Argon's own lines go in among Claude's at random places, unmarked on
    the page (src "argon" in the store) - the head-to-head Grant asked for."""
    opts = clip["options"]
    star = opts[clip["best"] - 1]["line"] if opts else ""
    have = {o["line"].lower() for o in opts} | {a.lower() for a in avoid}
    bags = [_bag(x) for x in have]
    for line in lines[:ARGON_LINES]:
        line = re.sub(r"\s+", " ", line).strip().rstrip(".")
        w = _bag(line)
        # Both writers draw on Argon's WORTH A LINE, so the same joke came back
        # twice in other words (2026-10-25) - one copy is enough.
        if any(len(w & b) / float(len(w | b) or 1) > SAME for b in bags):
            continue
        if line and line.lower() not in have:
            bags.append(w)
            opts.insert(random.randint(0, len(opts)), {"line": line, "v3": settle_v3(line, None, brk),
                                                       "src": "argon"})
            have.add(line.lower())
    clip["best"] = next((i for i, o in enumerate(opts, 1) if o["line"] == star), 1)


# ---- the line check: facts against what Argon watched (2026-10-20) -------
# Grant: "compare each line to actual context and frames to see if its legit".
CHECK_KEEP = 3            # never leave a clip with fewer lines than this
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"wrong": {"type": "array", "items": {
        "type": "object",
        "properties": {"clip": {"type": "integer"}, "line": {"type": "integer"}, "why": {"type": "string"}},
        "required": ["clip", "line", "why"], "additionalProperties": False}}},
    "required": ["wrong"], "additionalProperties": False,
}
CHECK_TASK = """Grant makes reaction Shorts. Below, for each clip: what REALLY happens in it (a model watched it
with sound) and the one-line reactions offered for it. Find the lines that state or assume something that does
NOT happen in the clip or contradicts it: the wrong person, animal or object, an action, sound or outcome that
is not there, a made-up detail, or a detail the notes call "unclear" stated as fact (a GRANT'S CORRECTION,
when there is one, is the truth). Jokes, exaggeration, opinions and "I would have..." are fine - flag a line only
when its FACTS are wrong for this clip. Also flag every line built on a stock soundboard sound the
uploader dropped on top (vine boom, "bruh", "emotional damage", the "oh no" laugh, fart reverb, metal pipe,
sad violin, airhorn and the like) instead of on what happens in the clip. When unsure, do not flag. List every wrong line (clip number, line
number, a few words why); an empty list if there are none."""


def check_lines(brand, title, clips):
    """Drop the lines whose facts are wrong for their clip. Subscription only,
    never the paid API - when the subscription cannot answer, nothing is
    dropped. Mutates `clips` (write_lines hands it a copy). -> {n: [dropped lines]}."""
    keys = [n for n in clips if clips[n].get("note") and clips[n].get("options")]
    if not settings(brand).get("check", True) or BRAIN != "subscription" or not keys:
        return {}
    msg = (CHECK_TASK + "\n\nVideo: %s\n\n" % (title or "(none)") +
           "\n\n".join("Clip %d.\nWHAT REALLY HAPPENS:\n%s\nLines:\n%s" % (
               k, clips[n]["note"], "\n".join("%d. %s" % (i, o["line"]) for i, o in
                                              enumerate(clips[n]["options"], 1)))
               for k, n in enumerate(keys, 1)))
    t0 = time.time()
    got, _u = _ask({"messages": [{"role": "user", "content": msg}],
                    "output_config": {"format": {"type": "json_schema", "schema": CHECK_SCHEMA}}},
                   QUICK, api_ok=False)
    bad = {}
    for w in got.get("wrong") or []:
        k, i = int(w.get("clip") or 0), int(w.get("line") or 0)
        if 1 <= k <= len(keys):
            bad.setdefault(keys[k - 1], {})[i] = (w.get("why") or "")[:120]
    out, why = {}, []
    for n, idx in bad.items():
        c = clips[n]
        opts = c["options"]
        star = opts[c["best"] - 1]["line"] if opts else ""
        keep = [o for i, o in enumerate(opts, 1) if i not in idx]
        for i, o in enumerate(opts, 1):           # flagged too many: keep the first ones back
            if len(keep) >= CHECK_KEEP:
                break
            if i in idx:
                keep.append(o)
        gone = [o for o in opts if o not in keep]
        if gone:
            c["options"] = keep
            c["best"] = next((i for i, o in enumerate(keep, 1) if o["line"] == star), 1)
            out[n] = [o["line"] for o in gone]
            why += [{"line": o["line"][:90], "src": o.get("src") or "claude",
                     "why": idx.get(opts.index(o) + 1, "")} for o in gone]
    _log({"kind": "check", "brand": brand, "clips": len(keys), "dropped": len(why),
          "argon_dropped": sum(1 for w in why if w["src"] == "argon"),
          "secs": round(time.time() - t0, 1), "wrong": why[:20]})
    return out


# ---- his lines on the past clips most like this one (2026-10-20) ---------
def similar_lines(brand, note, said, title):
    """vosim's section for one clip's text, or '' (off, no Argon note, no
    match strong enough, or anything failing - the lines go on without it)."""
    if not settings(brand).get("similar", True):
        return ""
    try:
        import vosim                                           # noqa: PLC0415
        return vosim.block(brand, note, said, title)
    except Exception as exc:                                   # noqa: BLE001
        _log({"kind": "similar", "brand": brand, "error": str(exc)[:200]})
        return ""


# ============================================================================
# learning: what Grant put on each clip, against what Claude offered
# ============================================================================
# Grant, 2026-10-01: "logs the differences in what i write into the scripts
# and update the corpus over time". One row per clip he voices, appended at
# Use; the line call reads the newest back (learned_text). Per brand: the
# Asteria narrator's lines are not Mystikos's, and corpus.md stays the
# transcribed published shorts it has always been.
LEARN_DIR = os.path.join(VOICE_DIR, "learned")
EDIT_RATIO = 0.5          # word overlap with an offer that makes it an EDIT
SHOW_EDITS = 40           # newest EDITED/WROTE pairs shown to Claude
SHOW_LINES = 150          # newest lines of his shown as the channel's sample
GRANT_EDITS = 28          # of SHOW_EDITS, how many may be Grant's own (they go first)


def _is_grant(r):
    return (r.get("who") or "Grant").lower() == "grant"


def _learn_path(brand):
    return os.path.join(LEARN_DIR, "%s.jsonl" % re.sub(r"[^a-z0-9_-]", "", (brand or "").lower()))


def learn(brand, offered, best, final, **ctx):
    """Log the line that went on a clip. -> the row, or None for no words.

    offered: the clip's [{"line", "v3"}]; best: Claude's starred index."""
    fw = _words(final)
    if not fw or not brand:
        return None
    pick, score, at = None, 0.0, 0
    for i, o in enumerate(offered or [], 1):
        r = difflib.SequenceMatcher(None, _words(o.get("line")), fw).ratio()
        if r > score:
            pick, score, at = o, r, i
    if pick and _words(pick.get("line")) == fw:
        kind = "kept"
    elif pick and score >= EDIT_RATIO:
        kind = "edited"
    else:
        kind = "wrote"
    row = dict(ctx, at=round(time.time()), kind=kind, final=flow(final, settings(brand).get("sentence_breaks")),
               claude=flow(pick["line"]) if pick and kind != "wrote" else "",
               match=round(score, 2), option=at if kind != "wrote" else 0,
               starred=bool(kind != "wrote" and at == best),
               offered=[flow(o.get("line") or "") for o in offered or []],
               # who wrote each offer and the one he used - the Argon/Claude head-to-head
               srcs=[o.get("src") or "claude" for o in offered or []],
               src=(pick.get("src") or "claude") if pick and kind != "wrote" else "")
    with _LOCK:
        os.makedirs(LEARN_DIR, exist_ok=True)
        with io.open(_learn_path(brand), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not ctx.get("auto"):
        maybe_rebuild_taste(brand)
    return row


# ---- adapting to his picks (2026-10-17) -----------------------------------
TASTE_EVERY = 8           # clips voiced between taste rebuilds
TASTE_ROWS = 150          # newest rows the taste is drawn from
# key: (low, high, default, exploration step) - ElevenLabs voice_settings
VOICE_KEYS = {"stability": (0.0, 1.0, 0.5, 0.12), "similarity_boost": (0.0, 1.0, 0.75, 0.08),
              "style": (0.0, 0.6, 0.0, 0.10), "speed": (0.85, 1.15, 1.0, 0.04)}
VOICE_WINDOW = 15         # newest picks the centre is the weighted mean of


def _slug(brand):
    return re.sub(r"[^a-z0-9_-]", "", (brand or "").lower())


def _taste_path(brand):
    return os.path.join(LEARN_DIR, "%s_taste.md" % _slug(brand))


def taste_text(brand):
    try:
        with io.open(_taste_path(brand), encoding="utf-8") as fh:
            t = fh.read().strip()
    except OSError:
        return ""
    return ("## Grant's taste on this channel - rules learned from every line he kept, edited or wrote\n\n"
            "Follow these; they are distilled from his own choices and outrank the sample.\n\n" + t) if t else ""


def _human_rows(brand):
    return [r for r in learned(brand) if not r.get("auto")]


def hit_stats(brand, n=30):
    rows = _human_rows(brand)[:n]
    k = len(rows)
    if not k:
        return {"n": 0}
    starred = sum(1 for r in rows if r.get("kind") == "kept" and r.get("starred"))
    kept = sum(1 for r in rows if r.get("kind") == "kept")
    return {"n": k, "starred": starred, "kept": kept,
            "edited": sum(1 for r in rows if r.get("kind") == "edited"),
            "wrote": sum(1 for r in rows if r.get("kind") == "wrote"),
            "rate": round(starred / float(k), 2), "total": len(_human_rows(brand)),
            "ab": ab_stats(brand)}


def ab_stats(brand):
    """The head-to-head: on clips that offered Argon's lines, whose line he used."""
    rows = [r for r in _human_rows(brand) if "argon" in (r.get("srcs") or [])]
    return {"clips": len(rows),
            "argon": sum(1 for r in rows if r.get("src") == "argon"),
            "claude": sum(1 for r in rows if r.get("src") == "claude"),
            "wrote": sum(1 for r in rows if r.get("kind") == "wrote"),
            "argon_share": round(sum((r.get("srcs") or []).count("argon") for r in rows) /
                                 float(sum(len(r.get("srcs") or []) for r in rows) or 1), 2)}


_TASTE_BUSY = set()


def maybe_rebuild_taste(brand):
    meta = _taste_path(brand)[:-3] + ".json"
    try:
        with io.open(meta, encoding="utf-8") as fh:
            done = int(json.load(fh).get("rows") or 0)
    except (OSError, ValueError):
        done = 0
    total = len(_human_rows(brand))
    if total - done < TASTE_EVERY or brand in _TASTE_BUSY:
        return False
    _TASTE_BUSY.add(brand)

    def run():
        try:
            build_taste(brand)
        except Exception as exc:                               # noqa: BLE001
            _log({"kind": "taste", "brand": brand, "error": str(exc)[:200]})
        finally:
            _TASTE_BUSY.discard(brand)
    threading.Thread(target=run, daemon=True, name="aivo-taste").start()
    return True


TASTE_TASK = """Below is every reaction line Grant put on a clip on this channel, newest first:
KEPT = he used one of your offered lines unchanged (STARRED = it was the one you bet on);
EDITED = what you offered -> what he changed it to; WROTE = nothing offered was close, so he wrote it.
For edits and kept lines, the other options he passed over are listed too.

Write the RULES behind his choices - what he consistently cuts, adds, prefers, avoids - as a short
markdown list (at most 25 bullets, under 450 words). Concrete and checkable ("drops 'bro' at the
start", "names the object instead of 'that'", "under 14 words"), each backed by the pattern you see.
Also say what makes the line he picks beat the others he passed over. If an older rule is
contradicted by newer rows, the newer ones win.
Describe what a line DOES, never how it starts: no opening phrase or sentence frame ("I love that...",
"Nah I would have...", "Okay that is the most...") may become a rule - most of his picks open with those
only because most offers did, and he does not want the same first words repeated (Grant, 2026-10-21).
If the rules you wrote last time list frames or openers, drop them.
A kind of line he WROTE himself (a movie or meme reference, a resemblance, a song) shows what the offers were
missing - never a reason to stop offering it; drop any rule that says not to (Grant, 2026-10-21).
Each row says who chose it: GRANT owns the channel; DIO is his editor, voicing for him. Learn from both, but
when they differ Grant wins, and Grant's EDITED and WROTE rows count double - they are the clearest word on
what the offers miss (Grant, 2026-10-25). Never make a rule against questions or casual profanity, and never
a rule that fixes the word count to one range - the line writer is told to offer questions, swearing and
short lines on purpose (from their own written lines, 2026-10-25).
Reply with only the list."""


def build_taste(brand):
    rows = _human_rows(brand)[:TASTE_ROWS]
    if not rows:
        return ""
    out = []
    for r in rows:
        who = " [GRANT]" if _is_grant(r) else " [DIO]"
        if r["kind"] == "edited":
            out.append('- EDITED%s: "%s" -> "%s"' % (who, r.get("claude", ""), r["final"]))
        elif r["kind"] == "wrote":
            out.append('- WROTE%s: "%s"' % (who, r["final"]))
        else:
            out.append('- KEPT%s%s: "%s"' % (" (STARRED)" if r.get("starred") else "", who, r["final"]))
        passed = [o for o in r.get("offered") or [] if o and o != r["final"] and o != r.get("claude")]
        if passed and r["kind"] != "wrote":
            out.append("  passed over: " + " | ".join('"%s"' % o for o in passed[:4]))
    old = ""
    try:
        with io.open(_taste_path(brand), encoding="utf-8") as fh:
            old = fh.read().strip()
    except OSError:
        pass
    msg = TASTE_TASK + ("\n\nThe rules you wrote last time (update them):\n" + old if old else "") + \
        "\n\nThe rows:\n" + "\n".join(out)
    r = _anthropic().beta.messages.create(model=MODEL, max_tokens=4000,
                                          system=[{"type": "text", "text": "You study one creator's editing choices."}],
                                          messages=[{"role": "user", "content": msg}])
    text = next((b.text for b in r.content if b.type == "text"), "").strip()
    if len(text) < 40:
        raise ProviderError("taste came back empty", 0, "empty")
    with _LOCK:
        os.makedirs(LEARN_DIR, exist_ok=True)
        with io.open(_taste_path(brand), "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        with io.open(_taste_path(brand)[:-3] + ".json", "w", encoding="utf-8") as fh:
            json.dump({"rows": len(_human_rows(brand)), "at": round(time.time())}, fh)
    _log({"kind": "taste", "brand": brand, "rows": len(rows), "chars": len(text)})
    return text


def tunable(brand):
    m = settings(brand).get("model") or EL_MODEL
    return not m.startswith(("eleven_v3", "eleven_v4"))


def tune_center(brand):
    t = settings(brand).get("tune") or {}
    return {k: round(float(t.get(k, d)), 3) for k, (lo, hi, d, st) in VOICE_KEYS.items()}


def variants(brand, n=RENDERS):
    """The voice settings for n renders: [centre, explorations...], or
    [None]*n on a model whose settings are not tuned (v3/v4)."""
    if not tunable(brand):
        return [None] * n
    c = tune_center(brand)
    out = [dict(c)]
    for _i in range(1, n):
        out.append({k: round(min(hi, max(lo, c[k] + random.choice((-1, 1)) * st * random.uniform(0.6, 1.4))), 3)
                    for k, (lo, hi, d, st) in VOICE_KEYS.items()})
    return out


def _voice_path(brand):
    return os.path.join(LEARN_DIR, "%s_voice.jsonl" % _slug(brand))


def learn_voice(brand, chosen, others):
    """He Used a render made with `chosen` over `others`: log it and move the
    centre to the weighted mean of his newest picks. -> the new centre."""
    if not chosen or not brand:
        return None
    with _LOCK:
        os.makedirs(LEARN_DIR, exist_ok=True)
        with io.open(_voice_path(brand), "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": round(time.time()), "chosen": chosen,
                                 "others": [o for o in others or [] if o]}) + "\n")
    try:
        with io.open(_voice_path(brand), encoding="utf-8") as fh:
            picks = [json.loads(x)["chosen"] for x in fh if x.strip()][-VOICE_WINDOW:]
    except (OSError, ValueError):
        return None
    w = list(range(1, len(picks) + 1))
    centre = {}
    for k, (lo, hi, d, st) in VOICE_KEYS.items():
        centre[k] = round(sum(float(p.get(k, d)) * wi for p, wi in zip(picks, w)) / float(sum(w)), 3)
    save_settings(brand, tune=centre)
    return centre


def voice_stats(brand):
    try:
        with io.open(_voice_path(brand), encoding="utf-8") as fh:
            n = sum(1 for x in fh if x.strip())
    except OSError:
        n = 0
    return {"picks": n, "tunable": tunable(brand), "centre": tune_center(brand) if tunable(brand) else None}


def learned(brand):
    """The brand's rows, newest first, the latest one per clip (a re-Use of
    the same clip replaces what it said)."""
    try:
        # 25 ms a parse and hit_stats() alone asks 4x per Voiceovers poll: once per version of the file now
        rows = fastio.jsonl_rows(_learn_path(brand))
    except (OSError, ValueError):
        return []
    out, seen = [], set()
    for r in reversed(rows):
        k = (r.get("cid"), r.get("seg")) if r.get("cid") else id(r)
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def learned_text(brand):
    """The prompt block: his newest edits, then his newest lines. '' when
    nothing has been logged on this channel yet."""
    rows = learned(brand)
    if not rows:
        return ""
    # Grant's own rewrites first (2026-10-25): he writes his own line 22% of
    # the time to Dio's 7%, so his edits are the sharpest signal of what the
    # offers miss - up to GRANT_EDITS of his, the rest of SHOW_EDITS Dio's.
    ch = [r for r in rows if r["kind"] != "kept"]
    mine = [r for r in ch if _is_grant(r)][:GRANT_EDITS]
    edits = sorted(mine + [r for r in ch if not _is_grant(r)][:SHOW_EDITS - len(mine)],
                   key=lambda r: -float(r.get("at") or 0))
    out = ["## What Grant (and Dio, his editor, who voices for him) did with the lines on this channel, newest first",
           "",
           "The desk logs every line put on a clip. These outrank the sample above:",
           "they are this channel, now. EDITED is the line you offered and what it was",
           "changed to - the nearest thing to being told what was wrong with it, so",
           "learn the most from those. WROTE is a line written by hand because nothing",
           "offered came close. The ones marked GRANT are the channel owner's own: when",
           "his and Dio's differ, his win. Do not reuse any of these lines; learn from them."]
    if edits:
        out.append("")
        for r in edits:
            who = " GRANT" if _is_grant(r) else ""
            if r["kind"] == "edited":
                out.append('- EDITED%s: "%s" -> "%s"' % (who, r["claude"], r["final"]))
            else:
                out.append('- WROTE%s: "%s"' % (who, r["final"]))
    lines = [r["final"] for r in rows if r["kind"] == "kept"][:SHOW_LINES]
    if lines:
        out += ["", "Lines he used as offered:", ""] + ["- " + x for x in lines]
    return "\n".join(out)


# ============================================================================
# the per-clip store: <batch>/takes/<id>/ai/vo.json + the renders beside it
# ============================================================================
def ai_dir(takes_dir):
    return os.path.join(takes_dir, "ai")


def load(takes_dir):
    try:
        with io.open(os.path.join(ai_dir(takes_dir), "vo.json"), encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        d = {}
    d.setdefault("lines", {"state": "idle", "clips": {}})
    d["lines"].setdefault("clips", {})
    d.setdefault("renders", {})
    return d


def peek(takes_dir):
    """load() for a READ-ONLY look (the write-ahead loop, patch_speed3_1027): vo.json parsed once per version of
    the file. Never read-modify-write with it - update() goes through load()."""
    d = fastio.json_file(os.path.join(ai_dir(takes_dir), "vo.json"))
    d.setdefault("lines", {"state": "idle", "clips": {}})
    d["lines"].setdefault("clips", {})
    d.setdefault("renders", {})
    return d


def update(takes_dir, fn):
    """Read-modify-write under the module lock. -> whatever fn returns."""
    with _LOCK:
        d = load(takes_dir)
        out = fn(d)
        os.makedirs(ai_dir(takes_dir), exist_ok=True)
        p = os.path.join(ai_dir(takes_dir), "vo.json")
        tmp = p + ".tmp"
        with io.open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1, ensure_ascii=False)
        for i in range(8):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                time.sleep(0.05 * (i + 1))
        return out


def log(**row):
    _log(row)


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "voices":
        for v in voices():
            print(v["id"], v["name"], v["category"], v["gender"], "LIBRARY" if v["library"] else "")
        print(account())
    elif cmd == "sheet" and len(sys.argv) == 6:
        with open(sys.argv[5], "wb") as fh:
            fh.write(contact_sheet(sys.argv[2], float(sys.argv[3]), float(sys.argv[4])))
        print("wrote", sys.argv[5])
    else:
        print("py aivo.py voices | sheet <video> <start> <end> <out.jpg>")
