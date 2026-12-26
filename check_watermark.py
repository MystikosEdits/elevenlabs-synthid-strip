#!/usr/bin/env python3
"""Check an audio file with ElevenLabs' official watermark endpoint.

    POST https://api.elevenlabs.io/v1/content-provenance/watermark
    header: xi-api-key: <key>   multipart field: file

The API key needs the "watermark" permission (ElevenLabs dashboard -> API Keys).
Limit: 25 checks per 24 h per ACCOUNT (the web Audio Detector shares it).

Usage:
    set ELEVENLABS_API_KEY=sk_...        (Windows)
    export ELEVENLABS_API_KEY=sk_...     (bash)
    python check_watermark.py sample.mp3
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid

API = "https://api.elevenlabs.io/v1/content-provenance/watermark"


def check(path, key):
    data = open(path, "rb").read()
    name = os.path.basename(path)
    b = "----b" + uuid.uuid4().hex
    body = (("--%s\r\nContent-Disposition: form-data; name=\"file\"; filename=\"%s\"\r\n"
             "Content-Type: audio/mpeg\r\n\r\n" % (b, name)).encode() + data
            + ("\r\n--%s--\r\n" % b).encode())
    req = urllib.request.Request(API, data=body, headers={
        "xi-api-key": key,
        "Content-Type": "multipart/form-data; boundary=" + b})
    try:
        r = urllib.request.urlopen(req, timeout=180)
        return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return {"http_status": e.code, "error": e.read().decode("utf-8", "replace")[:500]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--key", default=os.environ.get("ELEVENLABS_API_KEY", ""))
    a = ap.parse_args()
    if not a.key:
        sys.exit("set ELEVENLABS_API_KEY or pass --key")
    print(json.dumps(check(a.file, a.key), indent=2))
