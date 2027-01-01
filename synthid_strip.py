#!/usr/bin/env python3
"""Strip the ElevenLabs SynthID audio watermark with a tiny pitch shift.

ElevenLabs' SynthID watermark is fragile to very small pitch / time changes
even though it survives MP3, AAC, Opus, resampling, EQ and noise.
A rubberband pitch shift of +10 to +12 cents makes ElevenLabs' Audio Detector
return "not detected" while keeping the duration/sample count identical.

Requires ffmpeg built with the rubberband filter.

Usage:
    python synthid_strip.py in.mp3 out.mp3 --model eleven_v4
    python synthid_strip.py in.mp3 out.mp3 --model eleven_multilingual_v2
    python synthid_strip.py in.mp3 out.mp3 --cents 10
    python synthid_strip.py in.mp3 out.mp3 --no-encodec   # pitch only

By default this does pitch + the HYBRID EnCodec 48 kHz strip (Dec 31 2026):
EnCodec model @ 24 kbps below 3 kHz (that low-band distortion is what drops
ElevenLabs' AI Speech Classifier to its 0.0200 floor on both voices) and the
original pitched band above 3 kHz (full detail and full 0-24 kHz band kept).
Official watermark: not detected.  The older full-band EnCodec 48 kHz @ 24 kbps
also scored 0.0200 but lost fine detail and top end.
EnCodec needs `pip install torch encodec` (CPU torch is fine).
"""
import argparse
import os
import subprocess
import sys

# Measured thresholds (Dec 2026):
#   eleven_v4 / v4-turbo / v3: +8c survives, +9c/+10c breaks -> default +10c.
#   eleven_multilingual_v2 clone: long +10c survives, +11c breaks;
#                                 short 11s +11c survives, +12c breaks -> +12c.
PITCH = {
    "eleven_v4": 1.005793,          # +10 cents
    "eleven_v4_turbo": 1.005793,
    "eleven_v3": 1.005793,
    "eleven_multilingual_v2": 1.006956,  # +12 cents
}
DEFAULT_PITCH = 1.006956
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HYBRID_SPLIT = 3000.0   # Hz crossover: below = EnCodec, above = original pitched band
HYBRID_WIDTH = 0.30     # cosine crossfade band, fraction of the split
PAD_LEAD = 1203         # 1105 samples @ 44.1 kHz -> 48 kHz (old mp3 encoder delay)
PAD_TAIL = 1254         # 1152 samples @ 44.1 kHz -> 48 kHz

_ENCODEC = None


def cents_to_ratio(cents):
    return 2.0 ** (float(cents) / 1200.0)


def _mp3_192(x, sr=48000):
    """48 kHz mono f32 PCM -> mp3 192k bytes (None on error)."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "pipe:0",
             "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"],
            input=x.astype("<f4").tobytes(), capture_output=True, timeout=120,
            creationflags=NO_WINDOW)
        if r.returncode == 0 and len(r.stdout) > 1000:
            return r.stdout
    except Exception:
        pass
    return None


def _pitch_pcm(audio, pitch):
    """mp3/audio bytes -> pitched 48 kHz mono f32 PCM, padded like the old mp3
    intermediate (lead 1105 / tail 1152 samples at 44.1 kHz). None on error."""
    try:
        import numpy as np
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0",
             "-af", "rubberband=pitch=%.6f" % pitch,
             "-ar", "48000", "-ac", "1", "-f", "f32le", "pipe:1"],
            input=audio, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if r.returncode == 0 and len(r.stdout) >= 9600:
            x = np.frombuffer(r.stdout, dtype=np.float32).copy()
            return np.concatenate([np.zeros(PAD_LEAD, dtype=np.float32), x,
                                   np.zeros(PAD_TAIL, dtype=np.float32)])
    except Exception:
        pass
    return None


def _encodec48_pcm(x):
    """Padded 48 kHz mono f32 PCM -> hybrid strip -> mp3 192k bytes (None on error)."""
    global _ENCODEC
    try:
        import numpy as np
        import torch
        from encodec import EncodecModel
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
        n = len(x)
        freqs = np.fft.rfftfreq(n, 1.0 / 48000.0)
        lo = HYBRID_SPLIT * (1.0 - HYBRID_WIDTH / 2.0)
        hi = HYBRID_SPLIT * (1.0 + HYBRID_WIDTH / 2.0)
        w = np.clip((freqs - lo) / (hi - lo), 0.0, 1.0)
        w = (0.5 - 0.5 * np.cos(np.pi * w)).astype(np.float32)
        y = np.fft.irfft(np.fft.rfft(y) * (1.0 - w) + np.fft.rfft(x) * w, n=n).astype(np.float32)
        return _mp3_192(y)
    except Exception:
        return None


def encodec48(audio):
    """mp3 bytes -> hybrid EnCodec strip -> mp3 192k bytes.
    Falls back to the input if torch / encodec is not installed or ffmpeg fails."""
    try:
        import numpy as np
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "48000", "-ac", "1",
             "-f", "f32le", "pipe:1"],
            input=audio, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if r.returncode != 0 or len(r.stdout) < 9600:
            return audio
        x = np.frombuffer(r.stdout, dtype=np.float32).copy()
        x = np.concatenate([np.zeros(PAD_LEAD, dtype=np.float32), x,
                            np.zeros(PAD_TAIL, dtype=np.float32)])
        out = _encodec48_pcm(x)
        return out if out is not None else audio
    except Exception:
        return audio


def strip_mark(audio, model=None, cents=None, encodec=True):
    """mp3/audio bytes -> mp3 bytes with the SynthID watermark made unrecognisable.

    Pitch shift (+10c v4 / +12c clone) + hybrid EnCodec 48 kHz strip (EnCodec
    below 3 kHz, original above).  Falls back to the original bytes if ffmpeg
    is missing or fails.  Output is mp3 192 kbps.
    """
    if cents is not None:
        pitch = cents_to_ratio(cents)
    else:
        pitch = PITCH.get((model or "").split("/")[0], DEFAULT_PITCH)
    try:
        x = _pitch_pcm(audio, pitch)
        if x is not None:
            if encodec:
                out = _encodec48_pcm(x)
                if out is not None:
                    return out
            out = _mp3_192(x)
            if out is not None:
                return out
    except Exception:
        pass
    try:
        r = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0",
             "-af", "rubberband=pitch=%.6f" % pitch,
             "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"],
            input=audio, capture_output=True, timeout=120,
            creationflags=NO_WINDOW)
        if r.returncode == 0 and len(r.stdout) > 1000:
            return r.stdout
    except Exception:
        pass
    return audio


def main(argv=None):
    ap = argparse.ArgumentParser(description="Strip ElevenLabs SynthID watermark (tiny pitch shift)")
    ap.add_argument("src", help="input audio (mp3/wav/anything ffmpeg reads)")
    ap.add_argument("dst", help="output mp3")
    ap.add_argument("--model", default="eleven_v4",
                    help="ElevenLabs model id (default: eleven_v4)")
    ap.add_argument("--cents", type=float, default=None,
                    help="override pitch shift in cents (e.g. 10 or 12)")
    ap.add_argument("--no-encodec", action="store_true",
                    help="pitch shift only (skip the hybrid EnCodec 48 kHz stage)")
    a = ap.parse_args(argv)
    raw = open(a.src, "rb").read()
    out = strip_mark(raw, a.model, a.cents, encodec=not a.no_encodec)
    if out is raw or out == raw:
        sys.stderr.write("warning: ffmpeg/rubberband failed; wrote input unchanged\n")
    open(a.dst, "wb").write(out)
    print("wrote", a.dst, len(out), "bytes")


if __name__ == "__main__":
    main()
