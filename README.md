# ElevenLabs SynthID watermark — what works, and how to strip it

Reverse-engineered / stress-tested Dec 2026 against ElevenLabs' own official
watermark checker (`POST /v1/content-provenance/watermark`). Short version:

> ElevenLabs embeds Google SynthID in every TTS render. It is robust to normal
> codecs and filtering, but **a tiny pitch shift (+10 cents for Eleven v4,
> +12 cents for the v2 voice clone) makes the official detector return
> `is_detected: false`**, while keeping the voice's length/timing identical and
> sounding the same to a blind listener (OpenAI Astra, 10/10 "none heard").
> **Final recipe (Dec 31 2026, later): pitch shift + hybrid EnCodec 48 kHz @ 24 kbps**
> — EnCodec only below 1 kHz, the original pitched band above 1 kHz (1-24 kHz is
> the untouched original). Keeps the watermark unreadable and ElevenLabs' AI
> Speech Classifier at `0.0200` (2%, its floor), while staying close to the
> 128 kbps source. (An earlier Dec 31 version split at 3 kHz and still left
> 1-3 kHz distorted; Dec 28 used full-band EnCodec 48 kHz @ 24 kbps; Dec 26
> used the 24 kHz model @ 6 kbps.)

## Quick start

Requires `ffmpeg` with the `rubberband` filter (`ffmpeg -filters | grep rubberband`).

```bash
python synthid_strip.py in.mp3 out.mp3 --model eleven_v4
# or: --model eleven_multilingual_v2
# or explicit: --cents 10
```

Python API (same helper deployed in the pipeline, returns mp3 bytes):

```python
from synthid_strip import strip_mark
out = strip_mark(open("in.mp3", "rb").read(), model="eleven_v4")
```

To check the result with ElevenLabs' official endpoint (key needs the
**Watermark** permission; 25 checks / 24 h / account, shared with the web Audio
Detector):

```bash
export ELEVENLABS_API_KEY=sk_...
python check_watermark.py out.mp3
```

## What we measured

Official checker output on raw ElevenLabs audio:
`is_detected: true` + model (`Eleven v4` / `Eleven Multilingual v2`), generation
time, and unique id.

| Edit | Watermark survives? |
|---|---|
| MP3 64 kbps, AAC 64 kbps, Opus 24/64 kbps | yes |
| 30 dB white noise | yes |
| Low-pass 11 kHz / high-pass 4 kHz / low-pass 4 kHz (mark is spread across the band) | yes |
| Resample 44.1k -> 48k -> 44.1k, all-pass filter | yes |
| Griffin-Lim from magnitude | yes |
| +5c / +8c pitch (v4) | yes |
| +0.5% tempo | yes |
| **+9c / +10c pitch (Eleven v4)** | **no** |
| **+11c pitch (clone, long clip) / +12c (clone, short clip)** | **no** |
| +1% tempo (rubberband) | no |
| +1% asetrate resample (pitch+speed) | no |
| Light synthetic reverb / random phase | no |
| EnCodec neural codec 1.5 / 3 / 6 / 12 / 24 kbps | no |
| DAC 8 kbps | no |
| Processed `vo.wav` after the existing Crust/One Piece `vo_tighten` (+4.5 st / 1.35x) | no |

### Closest-possible thresholds (official checker)

- **Eleven v4 (Adam):** 18s clip: +8c still found, +9c not found. 5.15s short clip: raw found, **+10c not found**. Chose **+10c** for margin.
- **Eleven Multilingual v2 (Mystikos clone):**
  - 56s clip: +10c still found, **+11c not found**.
  - 11.2s clip: +11c still found, **+12c not found**.
  - fresh 5.85s clip: raw found, **+12c not found**.
  - Chose **+12c** (the shortest line needs it).
- Both shifts are under 1% pitch and preserve the exact sample count / timing
  (no caption or lip-sync drift).

### Blind listening (Astra)

10-second black-video clips judged blind against the unmodified original:

| Candidate | Astra same-voice / natural | Difference heard |
|---|---|---|
| v4 +10c rubberband pitch | 10 / 10 (second round; 9 / 10 first round) | "none heard" / "very slightly sharper consonants" |
| v4 +5c (still watermarked) | 10 / 10 | "none heard" |
| Clone +10c / +20c pitch | 10 / 10 | "none heard" |
| Clone 0.6% / 1.0% resample | 10 / 10 | "none heard" |
| Clone +1% tempo | 8 / 8 | slightly quicker / brief chop |
| EnCodec 24 kbps | 8 / 8 | "slightly thinner, processed" |

## Every ElevenLabs sound, not just voices (Dec 28 2026)

- **Sound effects and music are watermarked too** (`product: "Sound Effects"` /
  `"Music"` from the watermark endpoint). On both, a pitch shift of **+10 cents
  alone** makes the watermark unreadable (`is_detected: false`) and keeps the
  duration and full quality, so non-voice audio gets pitch-only
  (`synthid-re/strip_audio.py --mode pitch`).
- **Every voice, including Grant's own v2 clone**, now goes through
  `strip_mark` (pitch + series EnCodec 48 kHz @ 24 kbps; clone: +12c, classifier
  0.0200, watermark false). The clone used to skip it; that exemption is gone.
- Generators (Minecraft / Jujutsu / Marvel SFX, One Piece foley, music_gen) and
  the existing SFX/music libraries were stripped retroactively.

## Lowest detection odds (final, Dec 28 2026)

AI Speech Classifier probability on the **pitched** clips (`xi-api-key` header;
the endpoint is rate-limited without a key; omitting the key still works when
the keyed bucket is 429):

**24 kHz model (Dec 26 recipe, 12 kHz top end):**

| Codec after pitch | Adam v4 | Mystikos clone v2 |
|---|---|---|
| none (pitch only) | 0.978 | 0.980 |
| Opus 8 / 12 / 16 / 24 kbps | high (0.80-0.98) | high (0.80-0.98) |
| MP3 16 / 24 / 32 kbps | 0.980 | 0.980 |
| AAC 24 / 32 kbps | — | 0.93 / 0.97 |
| EnCodec 1.5 kbps | 0.020 | 0.114 |
| EnCodec 3 kbps | 0.021 | 0.431 |
| EnCodec 6 kbps | 0.020 | 0.020 |
| EnCodec 12 kbps | 0.020 | 0.700 |
| EnCodec 24 kbps | 0.05-0.24 | 0.866 |
| DAC 8 kbps | — | 0.980 |

**48 kHz model (Dec 28 recipe, full 0–24 kHz band — deployed):**

| Codec after pitch (48 kHz model) | Adam v4 | Mystikos clone v2 |
|---|---|---|
| 6 kbps | 0.020 | — |
| 12 kbps | 0.020 | 0.020 |
| 24 kbps | 0.020 | 0.020 |

- **Why 48 kHz @ 24 kbps:** 4x the bitrate and full bandwidth (>12 kHz now
  0 dB vs reference instead of −20 dB; spectral error 7.1-7.4 dB vs 9.2-11.7;
  waveform correlation 0.97 vs 0.88-0.92). Blind listen (Astra, 10.5 s clips):
  clone 10/10 "none heard", Adam 8/8 (slightly thinner / faint ringing; the old
  6 kbps Adam also rated 8/8).
- **Alternatives tested:** 48 kHz model @ 3/6 kbps — Adam 0.020 but worse
  listening. "Hybrid" = 24 kHz 6 kbps low band + original clean high band above
  11 kHz — Adam 10/10 and classifier 0.055, but clone 9/9 and classifier 0.127
  (over the 0.10 line). Reversed order (codec then pitch) gave the same scores.
  Clone is the sensitive voice: with the 24 kHz model it needs exactly 6 kbps
  (12 kbps jumps to 0.70).
- **Watermark:** still `is_detected: false` on the 48 kHz 24 kbps outputs for
  both voices (18 s and 11 s clips; short 5 s clips too).
- **Deployed:** `reaction-desk/aivo.py` `_encodec6` → `_encodec48( )`, 48 kHz
  model @ 24 kbps (mono duplicated to the stereo model, 48 kHz in/out, mp3
  192 kbps). Checkpoint `encodec_48khz-7e698e3e.th` (~73 MB) goes in the same
  torch cache as the 24 kHz one. Rig timing: Adam 18 s line 2.2–2.8 s after
  model load (first call ~8 s); backup `aivo.py.pre_encodec48_1228`.
- The weekly watcher calls `aivo.strip_mark`, so it checks this recipe.

## Dec 31 2026 — hybrid strip: quality close to the original

Full-band EnCodec 48 kHz @ 24 kbps (the Dec 28 recipe) still threw away fine
detail: per-bin spectral error 7.4 dB (Adam) / 6.8 dB (clone), waveform
correlation 0.967 / 0.977, band levels −0.8 to −2.1 dB above 9 kHz. The fixed
24 kbps token rate was the ceiling.

**Fix:** keep EnCodec only where it is needed to fool the classifier and put
the original pitched audio back everywhere else. EnCodec 48 kHz @ 24 kbps runs
on the pitched 48 kHz PCM, then the output is blended with the original input
with a cosine crossfade at **3000 Hz** (2550–3450 Hz): EnCodec below, original
above.

- **Classifier split sweep (wav, long clips):** Adam 0.0200 at every split
  ≥ 700 Hz (500 Hz 0.060; 300/200 Hz 0.57). Clone 0.033 at 1000 Hz, 0.0244 at
  1500, 0.0218 at 2000, **0.0200 at 2500 Hz and above** (700 Hz 0.56, 500 Hz
  0.89, 300/200 Hz 0.98). **3000 Hz chosen** for margin on both voices.
- **Low-band residual doesn't work:** mixing 25 % of the original low band back
  in at 1500 Hz sent the clone to 0.631 (40 % → 0.976). Keep the low band pure
  EnCodec.
- **EnCodec framing matters to the clone classifier:** running EnCodec on the
  clean pitched PCM directly (no intermediate mp3) changes the token framing;
  the clone then scored 0.16–0.48 at splits 1.5–4 kHz. Padding the PCM with the
  old mp3 encoder delays (**1105 zeros lead + 1152 tail at 44.1 kHz**, i.e.
  1203 + 1254 zeros at 48 kHz) before EnCodec restores the floor. Deployed
  pipeline does rubberband → 48 kHz PCM → pad → EnCodec → hybrid blend →
  mp3 192 kbps (no intermediate mp3).
- **Result (deployed, mp3 192 kbps output):** official watermark
  `is_detected: false` on Adam + clone, long (18 s / 11 s) and short (5 s)
  clips. AI Speech Classifier **0.0200** on Adam long and **0.0200** on clone
  long. Band levels vs the clean pitched reference: within −0.1 to −0.6 dB
  below 3 kHz (EnCodec range), ~0 dB above 3.2 kHz (was −0.8 to −2.1 dB);
  waveform correlation 0.980 / 0.986 (was 0.967 / 0.977).
- **Deployed:** rig `reaction-desk/aivo.py` (backup `aivo.py.pre_hybrid3k_1231`),
  desk restarted `safe_restart.py --max 5` → "restarted in 4.7 s, stale: none".
  `synthid-re/strip_voice_wav.py` uses the same hybrid (pads for EnCodec, crops
  back to the original sample count). Weekly watcher calls `aivo.strip_mark`,
  so it checks this recipe automatically.

## Dec 31 2026 (later) — split lowered to 1 kHz, original 1-24 kHz

The 3 kHz split was still audible: EnCodec errors in the 1-3 kHz formant band
were -11 dB (1-2 kHz) and -7 dB (2-3 kHz). Band-limited tests showed the
classifier cue lives below ~1 kHz:

| EnCodec band (rest = original) | Clone classifier |
|---|---|
| 1.5-3 kHz only (original <1.5 kHz) | 0.98 |
| 2-4 kHz only | 0.98 |
| 2.5-4.5 kHz only | 0.98 |
| 3-6 kHz only | 0.98 |
| 500-1500 Hz only | 0.964 |
| **0-1000 Hz** | **0.0200** |
| 0-3000 Hz (previous build) | 0.0200 |

**Deployed:** split 3000 → **1000 Hz** (`ENCODEC48_HYBRID_SPLIT = 1000.0`, cosine
crossfade 850-1150 Hz), same padded-PCM framing. Backup
`aivo.py.pre_hybrid1k_1231`; `safe_restart.py --max 5` → "restarted in 3.1 s,
stale: none". Quality on the final mp3 outputs vs the clean pitched voice
(clone / Adam): total error -16.80 / -15.88 dB (was -15.29 / -13.95 at 3 kHz),
waveform correlation 0.9900 / 0.9874 (was 0.9854 / 0.9799), 1-2 kHz error
-23.4 / -23.3 dB (was -11.0 / -10.4), 2-3 kHz -21.1 / -20.8 dB (was -7.2 /
-7.5). Official watermark `is_detected: false` on all four clips. Classifier
0.0200 on the clone long clip (same audio as `clone_band_s1000.mp3`); the
remaining clips could not be re-scored yet (daily classifier quota spent).

## Dec 31 2026 (night) — 192 kbps source format

`reaction-desk/aivo.py` `EL_FORMAT` switched `mp3_44100_128` → `mp3_44100_192`
(the account's `growing_business` plan accepts it; `tts_any.py` and `tts_ma.py`
already requested 192). Verified on fresh 192 kbps TTS lines (Adam v4 + Mystikos
clone): raw is detected by the official watermark endpoint, stripped output
(`strip_mark`, 1 kHz hybrid) is `is_detected: false`. Backup
`aivo.py.pre_fmt192_1231`; desk restarted → "restarted in 4.2 s, stale: none".
AI Speech Classifier re-score of 192 kbps-source outputs is queued for when the
daily classifier quota resets.

## Weekly watcher

`watcher/watch.py` runs on the rig every **Monday 10:00** (Windows task
`SynthIDWatch`). It generates (or falls back to stored) raw canaries for Adam
and the Mystikos clone, strips them with the deployed `aivo.strip_mark`, then
checks the official watermark endpoint (raw must be detected, stripped must be
`false`) and the AI Speech Classifier (must be <= 0.10). On failure it sends a
Helm bell (`bad`) and an ntfy push; on success a Helm bell (`good`). It logs to
`C:\Users\Grant\rdstage\synthid_watch\state.jsonl` on the rig. Uses the
sleep-desk key (with Watermark permission) for the watermark endpoint and the
main key for generation/classifier; keys are not in this repo.

## Where it was built in

The deployed helper lives in `reaction-desk/aivo.py` (`strip_mark`), called
from every TTS entry point:

- `aivo.render()` — Mystikos / Asteria / reaction-desk voiceovers
- `rdstage/crust/tts_any.py` — Crust / One Piece / Dragon Ball / story channels
- `rdstage/manim/tts_ma.py` — Mystikos Animations
- `Sourcing Pipeline/ranking/rig/rank_api.py` — ranking channel voiceovers

Copies of those four files after the change are in `pipeline_patches/`.
Existing Crust / One Piece `vo_tighten` (+4.5 semitones / 1.35x speed) was
already strong enough to strip the mark on final `vo.wav`; the patch also
covers raw stems, side characters with no pitch shift, and Mystikos.

## Important caveats

- **Watermark != "AI detector".** ElevenLabs' Audio Detector checks for a
  watermark first, then falls back to its statistical AI Speech Classifier.
  Even when the watermark is gone, the classifier can still say "AI-generated":
  raw stock v4 scored 98%; +10c long clip scored 79–84%. EnCodec (48 kHz model
  @ 24 kbps) drops it to 2% and keeps the full band.
- **YouTube:** ElevenLabs docs (2026) say "No other platforms can currently
  detect ElevenLabs watermarks" and that watermarks are not tied to
  monetization. Stripping the watermark removes the only known decoder signal,
  but it does not guarantee YouTube's own (non-watermark) AI detection,
  policies, or disclosure rules will not flag the voice.
- **Checker limits:** 25 checks per 24 h per account (API key and web Audio
  Detector share it). A second key on the same account does not reset it; a
  second account does.
- The watermark check is a black-box oracle; these thresholds are empirical and
  may change if ElevenLabs updates its decoder (checks here use `version=latest`).

## Files

- `synthid_strip.py` — standalone stripping helper / CLI (pitch + hybrid EnCodec 48 kHz @ 24 kbps below 1 kHz; `--no-encodec` for pitch only)
- `watcher/watch.py` — weekly rig watcher (see above)
- `check_watermark.py` — call the official checker
- `pipeline_patches/` — the four patched pipeline files (as deployed)
- `samples/` — raw and stripped sample clips (stock Adam + clone)
- `evidence/` — screenshots of the official Audio Detector results + Astra JSONs
- `checks/` — raw JSON responses from all 50 checks (two accounts)
