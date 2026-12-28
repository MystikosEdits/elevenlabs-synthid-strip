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

By default this does pitch + EnCodec 48 kHz model @ 24 kbps: the lowest-detection
version with the full band kept (official watermark not detected; AI Speech
Classifier 0.0200 on both voices). The older 24 kHz / 6 kbps setting scored the
same but cut everything above 12 kHz.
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


def cents_to_ratio(cents):
    return 2.0 ** (float(cents) / 1200.0)


def strip_mark(audio, model=None, cents=None):
    """mp3 bytes -> mp3 bytes with the SynthID watermark made unrecognisable.

    Falls back to the original bytes if ffmpeg is missing or fails.
    The output is mp3 192 kbps; the voice length/timing is unchanged.
    """
    if cents is not None:
        pitch = cents_to_ratio(cents)
    else:
        pitch = PITCH.get((model or "").split("/")[0], DEFAULT_PITCH)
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


_ENCODEC = None


def encodec48(audio):
    """EnCodec 48 kHz model @ 24 kbps round-trip (mono -> stereo -> mono) -> mp3 192k bytes.
    Drops the ElevenLabs AI Speech Classifier to its 0.0200 floor on both voices
    and makes the SynthID watermark unreadable, while keeping the full 0-24 kHz
    band. Falls back to the input if torch / encodec is not installed."""
    global _ENCODEC
    try:
        import numpy as np
        import torch
        from encodec import EncodecModel
        dec = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ar", "48000", "-ac", "1", "-f", "f32le", "pipe:1"],
            input=audio, capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if dec.returncode != 0 or len(dec.stdout) < 9600:
            return audio
        x = np.frombuffer(dec.stdout, dtype=np.float32).copy()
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
        enc = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "pipe:0",
             "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "192k", "-f", "mp3", "pipe:1"],
            input=y.astype(np.float32).tobytes(), capture_output=True, timeout=120, creationflags=NO_WINDOW)
        if enc.returncode == 0 and len(enc.stdout) > 1000:
            return enc.stdout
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
                    help="pitch shift only (skip the EnCodec 48 kHz 24 kbps stage)")
    a = ap.parse_args(argv)
    raw = open(a.src, "rb").read()
    out = strip_mark(raw, a.model, a.cents)
    if not a.no_encodec:
        out = encodec48(out)
    if out is raw or out == raw:
        sys.stderr.write("warning: ffmpeg/rubberband failed; wrote input unchanged\n")
    open(a.dst, "wb").write(out)
    print("wrote", a.dst, len(out), "bytes")


if __name__ == "__main__":
    main()
