"""The two paid calls the ranking lab needs, run ON THE RIG.

    py -X utf8 -u rank_api.py lines <job folder>
    py -X utf8 -u rank_api.py say   <job folder>
    py -X utf8 -u rank_api.py voices

The keys never leave the rig: this imports the desk's own aivo.py, which reads
data/anthropic.key and data/elevenlabs.key where they already are. The lab on
the laptop sends a job folder here, runs one of these, and fetches the answer
(rig.py over there). Nothing in the desk's tree is written: costs go to
rank_costs.jsonl beside this file, not to the desk's aivo.jsonl.

Only the client, the v3 guide and the ElevenLabs plumbing are borrowed from
aivo. The line call does NOT send the desk's corpus - see lines().
"""

import base64
import io
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# In the repo this is ranking/rig/ and the desk is ../../reaction-desk; the
# first copy lived in a folder of its own, hence the fallback.
DESK = next(p for p in (os.path.join(os.path.dirname(os.path.dirname(HERE)), "reaction-desk"),
                        r"C:\Users\Grant\Documents\Sourcing Pipeline\reaction-desk")
            if os.path.exists(os.path.join(p, "aivo.py")))
sys.path.insert(0, DESK)
import aivo                                                     # noqa: E402
# Channels with "brain": "subscription" answer through Claude Code on the
# subscription, falling back to the API (sub_claude.py, 2026-10-13).
sys.path.insert(0, HERE)
import sub_claude                                               # noqa: E402
sub_claude.install(aivo)

COSTS = os.path.join(os.path.dirname(HERE), "data", "rank_costs.jsonl")
OPTIONS = 3

SCHEMA = {
    "type": "object",
    "properties": {
        # One entry per SOURCE, each with the separate moments in it - a
        # compilation is several moments, each its own slot (2026-09-30).
        "clips": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "clip": {"type": "integer"},
                "burned_text": {"type": "boolean"},
                "burned_note": {"type": "string"},
                "moments": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "sees": {"type": "string"},
                        "first_frame": {"type": "integer"},
                        "last_frame": {"type": "integer"},
                        "strength": {"type": "integer"},
                        "hook": {"type": "integer"},
                        # Round 5 (2026-09-30): a blurry or hard-to-follow clip
                        # is left out; no emoji twice in a list; a subcaption
                        # "(The Last One ...)" that differs every video.
                        "clear": {"type": "integer"},
                        # 2026-10-01: is this moment about the video's own
                        # subject? A "dune sprint" got into "swing fails" when
                        # it was only folded into strength.
                        "on_topic": {"type": "boolean"},
                        # The moment library (library.py): what the moment is
                        # about, so a later video on any topic can find it.
                        "topics": {"type": "array", "items": {"type": "string"}},
                        "label": {"type": "string"},
                        "emojis": {"type": "array", "items": {"type": "string"}},
                        "last_one": {"type": "string"},
                        # the host's face on this moment's card (character.py moods)
                        "mood": {"type": "string", "enum": ["neutral", "shocked", "laugh", "smug"]},
                        # Round 6: "need sfx to play intermittently thru clips
                        # according to emotion and context". `kind` gets the
                        # library's ids as an enum (lines() below).
                        "sfx": {"type": "array", "items": {
                            "type": "object",
                            "properties": {"frame": {"type": "integer"}, "kind": {"type": "string"}},
                            "required": ["frame", "kind"], "additionalProperties": False}},
                        "options": {"type": "array", "items": {
                            "type": "object",
                            "properties": {"line": {"type": "string"}, "v3": {"type": "string"}},
                            "required": ["line", "v3"], "additionalProperties": False}},
                        "best": {"type": "integer"},
                    },
                    "required": ["sees", "first_frame", "last_frame", "strength", "hook", "clear", "on_topic", "topics", "label",
                                 "emojis", "last_one", "mood", "sfx", "options", "best"],
                    "additionalProperties": False}},
            },
            "required": ["clip", "burned_text", "burned_note", "moments"],
            "additionalProperties": False}},
    },
    "required": ["clips"],
    "additionalProperties": False,
}


def _cost(row):
    row["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with io.open(COSTS, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _text(path):
    with io.open(path, encoding="utf-8") as fh:
        return fh.read()


# USD per million tokens: input, output, 5-minute cache write, cache read.
# From Anthropic's price list as of 2026-09-25; a model not listed is costed as
# Opus 5 so an unknown one can only be over-counted.
PRICES = {
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 6.25, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 2.5, 0.20),
    "claude-haiku-4-5": (1.0, 5.0, 1.25, 0.10),
}
DEFAULT_MODEL = "claude-sonnet-5-5"


def _usd(u, model):
    pin, pout, pcw, pcr = PRICES.get(model, PRICES["claude-opus-5"])
    return round((u["in"] * pin + u["out"] * pout + u["cw"] * pcw + u["cr"] * pcr) / 1e6, 4)


def lines(job_dir):
    """One call: burned text, strength, label and lines for every clip.

    The system prompt is the 240-line voice sample (voice/sample.md in the
    lab), not the desk's whole corpus: the corpus is 180,567 tokens and cost
    $1.81 to cache for a single call. The job names its model and effort."""
    job = json.loads(_text(os.path.join(job_dir, "job.json")))
    model = job.get("model") or DEFAULT_MODEL
    system = "\n\n".join([_text(os.path.join(job_dir, "sample.md")),
                          _text(os.path.join(job_dir, "ranking.md")), aivo._read("v3.md"),
                          _text(os.path.join(job_dir, "task.md")).replace("{n}", str(job.get("options", OPTIONS)))])
    content = [{"type": "text", "text": "Video title: %s\n%d source clips. Return one entry in `clips` for EVERY "
                                        "one of the %d sources, in order, even when it has no usable moment."
                % (job["title"], len(job["clips"]), len(job["clips"]))}]
    schema = SCHEMA
    if job.get("sfx"):
        # The sound library (audio/catalog.json) as the allowed kinds.
        content.append({"type": "text", "text": "Sound effects you can place (`sfx` kind: what it is for):\n"
                        + "\n".join("- %s: %s" % kv for kv in sorted(job["sfx"].items()))})
        schema = json.loads(json.dumps(SCHEMA))
        mom = schema["properties"]["clips"]["items"]["properties"]["moments"]["items"]
        mom["properties"]["sfx"]["items"]["properties"]["kind"]["enum"] = sorted(job["sfx"])
    for c in job["clips"]:
        # lines.py writes each source's scene table into `text`.
        content.append({"type": "text", "text": c.get("text") or "Clip %d: %.1f s shown as %d frames."
                        % (c["n"], c["dur"], c["frames"])})
        with open(os.path.join(job_dir, c["sheet"]), "rb") as fh:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.b64encode(fh.read()).decode("ascii")}})
    kw = {"model": model, "max_tokens": 16000,
          # Cached for five minutes: a second video in the same sitting reads it.
          "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
          "messages": [{"role": "user", "content": content}]}
    fmt = {"format": {"type": "json_schema", "schema": schema}}
    client = aivo._anthropic()
    if model == "claude-haiku-4-5":
        # Haiku 4.5 takes neither `effort` nor the refusal fallback.
        r = client.messages.create(output_config=fmt, **kw)
    else:
        r = client.beta.messages.create(
            betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
            output_config=dict(fmt, effort=job.get("effort", "low")), **kw)
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens,
         "cw": getattr(r.usage, "cache_creation_input_tokens", 0) or 0,
         "cr": getattr(r.usage, "cache_read_input_tokens", 0) or 0,
         "stop": r.stop_reason, "model": getattr(r, "model", model)}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="lines", title=job["title"], clips=len(job["clips"])))
    if r.stop_reason != "end_turn":
        raise SystemExit("Claude stopped early (%s)" % r.stop_reason)
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    for c in out.get("clips", []):
        for m in c.get("moments") or [c]:
            for o in m.get("options") or []:
                o["v3"] = aivo.settle_v3(o["line"], o.get("v3"))
    out["usage"] = u
    with io.open(os.path.join(job_dir, "lines.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("lines: %d clips, $%.4f (in %d, out %d, cache write %d, cache read %d)"
          % (len(out.get("clips", [])), u["usd"], u["in"], u["out"], u["cw"], u["cr"]))


def _lines_request(job_dir):
    """lines()'s request, for the batch: (params, model). The same prompt,
    schema and images; no beta fallback (the Batch API takes plain params)."""
    job = json.loads(_text(os.path.join(job_dir, "job.json")))
    model = job.get("model") or DEFAULT_MODEL
    system = "\n\n".join([_text(os.path.join(job_dir, "sample.md")),
                          _text(os.path.join(job_dir, "ranking.md")), aivo._read("v3.md"),
                          _text(os.path.join(job_dir, "task.md")).replace("{n}", str(job.get("options", OPTIONS)))])
    content = [{"type": "text", "text": "Video title: %s\n%d source clips. Return one entry in `clips` for EVERY "
                                        "one of the %d sources, in order, even when it has no usable moment."
                % (job["title"], len(job["clips"]), len(job["clips"]))}]
    schema = json.loads(json.dumps(SCHEMA))
    if job.get("sfx"):
        content.append({"type": "text", "text": "Sound effects you can place (`sfx` kind: what it is for):\n"
                        + "\n".join("- %s: %s" % kv for kv in sorted(job["sfx"].items()))})
        mom = schema["properties"]["clips"]["items"]["properties"]["moments"]["items"]
        mom["properties"]["sfx"]["items"]["properties"]["kind"]["enum"] = sorted(job["sfx"])
    for c in job["clips"]:
        content.append({"type": "text", "text": c.get("text") or "Clip %d: %.1f s shown as %d frames."
                        % (c["n"], c["dur"], c["frames"])})
        with open(os.path.join(job_dir, c["sheet"]), "rb") as fh:
            content.append({"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg",
                "data": base64.b64encode(fh.read()).decode("ascii")}})
    params = {"model": model, "max_tokens": 16000,
              "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
              "messages": [{"role": "user", "content": content}],
              "output_config": {"format": {"type": "json_schema", "schema": schema},
                                "effort": job.get("effort", "medium")}}
    return params, model


def lines_batch(root):
    """Every job folder under `root` without an answer, judged in ONE Message
    Batch - half the price of single calls, answered within the hour for the
    moment library (library.py build --batch, Grant 2026-10-01: "yes build the
    libraries for all 3"). Each answer lands in its folder as lines.json."""
    todo = sorted(d for d in os.listdir(root)
                  if os.path.exists(os.path.join(root, d, "job.json"))
                  and not os.path.exists(os.path.join(root, d, "lines.json")))
    if not todo:
        print("lines_batch: nothing to judge")
        return
    reqs, models = [], {}
    for d in todo:
        params, model = _lines_request(os.path.join(root, d))
        reqs.append({"custom_id": d, "params": params})
        models[d] = model
    client = aivo._anthropic()
    b = client.messages.batches.create(requests=reqs)
    print("lines_batch: %d jobs sent as %s" % (len(reqs), b.id), flush=True)
    while True:
        b = client.messages.batches.retrieve(b.id)
        if b.processing_status == "ended":
            break
        c = b.request_counts
        print("  waiting: %d processing, %d done" % (c.processing, c.succeeded + c.errored), flush=True)
        time.sleep(60)
    total, ok = 0.0, 0
    for r in client.messages.batches.results(b.id):
        d = r.custom_id
        if r.result.type != "succeeded":
            print("  %s: %s" % (d, r.result.type))
            continue
        m = r.result.message
        u = {"in": m.usage.input_tokens, "out": m.usage.output_tokens,
             "cw": getattr(m.usage, "cache_creation_input_tokens", 0) or 0,
             "cr": getattr(m.usage, "cache_read_input_tokens", 0) or 0, "stop": m.stop_reason}
        u["usd"] = round(_usd(u, models[d]) / 2, 4)          # the Batch API is half price
        total += u["usd"]
        if m.stop_reason != "end_turn":
            print("  %s: stopped early (%s)" % (d, m.stop_reason))
            continue
        out = json.loads(next((x.text for x in m.content if x.type == "text"), "{}"))
        for c in out.get("clips", []):
            for mm in c.get("moments") or [c]:
                for o in mm.get("options") or []:
                    o["v3"] = aivo.settle_v3(o["line"], o.get("v3"))
        out["usage"] = u
        with io.open(os.path.join(root, d, "lines.json"), "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        ok += 1
    _cost({"kind": "lines_batch", "jobs": len(reqs), "ok": ok, "usd": round(total, 4), "batch": b.id})
    print("lines_batch: %d of %d answered, $%.4f" % (ok, len(reqs), total))


def say(job_dir):
    """Every line in say.json -> <key>.mp3 and its character timings."""
    job = json.loads(_text(os.path.join(job_dir, "say.json")))
    voice = job.get("voice_id") or aivo.settings(job.get("brand", "asteria"))["voice_id"]
    if not voice:
        raise SystemExit("no voice_id given and the brand has none")
    done, chars = {}, 0
    model = job.get("model") or aivo.EL_MODEL
    for key, text in job["lines"].items():
        # v3 reads [tags]; the other models would SAY them, so they go.
        text = aivo.clean_tags(text) if model == "eleven_v3" else re.sub(r"\s*\[[^\]]{1,40}\]\s*", " ", text).strip()
        settings = {"stability": aivo.STABILITY.get(job.get("stability", "natural"), 0.5)}
        if job.get("speed"):
            # Turbo/Flash/Multilingual take 0.7-1.2; quicker reads punchier.
            settings["speed"] = max(0.7, min(1.2, float(job["speed"])))
        body = {"text": text, "model_id": model, "voice_settings": settings}
        d = aivo._el("/v1/text-to-speech/%s/with-timestamps?output_format=%s" % (voice, aivo.EL_FORMAT),
                     body, timeout=90)
        with open(os.path.join(job_dir, key + ".mp3"), "wb") as fh:
            fh.write(aivo.strip_mark(base64.b64decode(d["audio_base64"]), model))
        sp = float(job.get("speed") or 1.0)
        if model in ("eleven_v3", "eleven_v4", "eleven_v4_turbo") and abs(sp - 1.0) > 0.01:
            # v3/v4 ignore voice_settings.speed (v4: 6.72 s at 1.0, 6.64 s at
            # 1.2, 2026-10-05): sped up here, pitch kept, timings scaled.
            sp = max(0.7, min(1.4, sp))
            mp = os.path.join(job_dir, key + ".mp3")
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp, "-filter:a", "atempo=%.3f" % sp,
                            "-c:a", "libmp3lame", "-b:a", "128k", mp + ".fast.mp3"], check=True)
            os.replace(mp + ".fast.mp3", mp)
            for al in (d.get("alignment"), d.get("normalized_alignment")):
                for k in ("character_start_times_seconds", "character_end_times_seconds"):
                    if al and al.get(k):
                        al[k] = [round(t / sp, 4) for t in al[k]]
        done[key] = {"text": text, "alignment": d.get("alignment"),
                     "normalized_alignment": d.get("normalized_alignment")}
        chars += len(text)
    _cost({"kind": "say", "lines": len(done), "chars": chars, "voice": voice, "model": model,
           "usd_at_api_rate": round(chars * aivo.USD_PER_CHAR, 4)})
    with io.open(os.path.join(job_dir, "said.json"), "w", encoding="utf-8") as fh:
        json.dump(done, fh, ensure_ascii=False)
    print("say: %d lines, %d characters, voice %s" % (len(done), chars, voice))


def voices():
    acct = aivo.account()
    print("account:", {k: acct.get(k) for k in ("tier", "used", "limit", "error")})
    for b in ("asteria", "mystikos"):
        s = aivo.settings(b)
        print("brand %s: voice %s (%s)" % (b, s["voice_name"] or "-", s["voice_id"] or "none"))
    for v in aivo.voices():
        if not v["library"]:
            print("%s  %-22s %s %s %s" % (v["id"], v["name"][:22], v["category"], v["gender"], v["desc"]))


RELINES_SCHEMA = {
    "type": "object",
    "properties": {"lines": {"type": "array", "items": {
        "type": "object", "properties": {"n": {"type": "integer"}, "line": {"type": "string"}},
        "required": ["n", "line"], "additionalProperties": False}}},
    "required": ["lines"], "additionalProperties": False}


def relines(job_dir):
    """One line per clip for a video cut from the moment library. Those
    lines were written while judging sources in batches of 12, blind to the
    other clips in the video, so a Needoh video had three "Nice cube..." lines
    (2026-10-01). Text only, no images: the title, every clip's description
    and the options it was given, and the channel's voice rules."""
    job = json.loads(_text(os.path.join(job_dir, "relines.json")))
    model = job.get("model") or DEFAULT_MODEL
    system = "\n\n".join([_text(os.path.join(job_dir, "sample.md")), _text(os.path.join(job_dir, "ranking.md"))])
    where = ("every line is said OVER its own clip, landing on the payoff - a reaction to what the viewer is "
             "watching (the opener's from its first second)" if job.get("format") == "react" else
             # Spiro (card_after, 2026-10-11): it was told "before", so lines
             # set up a clip the viewer had in fact just watched.
             "every line is said on a card AFTER its clip - the viewer has just watched it"
             if job.get("card_after") else
             "the first is the opener; its line is said over it, the others are said on a card before their clip")
    ask = ("Video title: %s\nThese clips play in this order (%s). For each, write the ONE commentary line it gets in "
           "this video: it must fit what the clip shows, never repeat another line's words, joke or opening, and use "
           "a different tool each time. The options it was offered before are ideas, not rules.\n" % (job["title"], where))
    if job.get("mix"):
        ask += "MIX THE LINES ACROSS THE VIDEO: %s\n" % job["mix"]
    ask += "\n".join("%d. %s - %s | earlier options: %s%s" % (c["n"], c["label"], c["sees"], " / ".join(c["options"]),
                                                               (" | " + c["heard"]) if c.get("heard") else "")
                     for c in job["clips"])
    r = aivo._anthropic().beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
        model=model, max_tokens=2000, system=system,
        output_config={"format": {"type": "json_schema", "schema": RELINES_SCHEMA}, "effort": "low"},
        messages=[{"role": "user", "content": ask}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="relines", title=job["title"]))
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    with io.open(os.path.join(job_dir, "relined.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("relines: %d lines, $%.4f" % (len(out.get("lines", [])), u["usd"]))


OPTIONS_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"},
                       "options": {"type": "array", "items": {"type": "string"}}},
        "required": ["n", "options"], "additionalProperties": False}}},
    "required": ["clips"], "additionalProperties": False}


def options(job_dir):
    """FIVE commentary lines per clip for Grant to pick from on the desk's Edit
    screen (2026-10-10: "we are gonna need some choices"). Text only: each
    clip's description, Gemini's watched-with-sound note and the channel's
    voice rules; one call for the whole video."""
    job = json.loads(_text(os.path.join(job_dir, "relines.json")))
    model = job.get("model") or DEFAULT_MODEL
    system = "\n\n".join([_text(os.path.join(job_dir, "sample.md")), _text(os.path.join(job_dir, "ranking.md"))])
    ask = ("Video title: %s\nFor EACH clip below write FIVE different commentary lines it could get - five "
           "different angles or tools (a question to the person in the clip, a plain opinion with a reason, "
           "something about the host himself/herself, a dumb literal joke, a hype or wince reaction), all in "
           "this channel's own voice and rules. Each must fit what the clip actually shows and what is heard in "
           "it. No two lines across the whole video may share an opening or a joke. Plain spoken English; no "
           "notes, labels or brackets in the lines.\n" % job["title"])
    ask += "\n".join("%d. %s - %s%s" % (c["n"], c["label"], c["sees"],
                                         (" | " + c["heard"]) if c.get("heard") else "")
                      for c in job["clips"])
    r = aivo._anthropic().beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
        model=model, max_tokens=4000, system=system,
        output_config={"format": {"type": "json_schema", "schema": OPTIONS_SCHEMA}, "effort": "low"},
        messages=[{"role": "user", "content": ask}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="options", title=job["title"]))
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    with io.open(os.path.join(job_dir, "optioned.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("options: %d clips, $%.4f" % (len(out.get("clips", [])), u["usd"]))


def describe(job_dir):
    """For each image in describe.json, the words someone would type into
    TikTok's search to find that clip - used to find the original of a repost
    that carries no handle and no caption (find_origins.py, 2026-10-01).
    Haiku: one short phrase an image."""
    job = json.loads(_text(os.path.join(job_dir, "describe.json")))
    content = [{"type": "text", "text": "Each image is a contact sheet of frames from one short video clip. For each, "
                                        "write the 3-7 word phrase someone would type into TikTok search to find this "
                                        "exact clip (what happens, the object, the setting). Reply as JSON: "
                                        "{\"queries\": [one string per image, in order]}."}]
    for name in job["images"]:
        with open(os.path.join(job_dir, name), "rb") as fh:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(fh.read()).decode("ascii")}})
    model = "claude-haiku-4-5"
    r = aivo._anthropic().messages.create(model=model, max_tokens=1500,
                                          messages=[{"role": "user", "content": content}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="describe", images=len(job["images"])))
    txt = next((b.text for b in r.content if b.type == "text"), "{}")
    txt = txt[txt.find("{"):txt.rfind("}") + 1]
    with io.open(os.path.join(job_dir, "described.json"), "w", encoding="utf-8") as fh:
        fh.write(txt)
    print("describe: %d images, $%.4f" % (len(job["images"]), u["usd"]))


TRIM_SCHEMA = {
    "type": "object",
    "properties": {"clips": {"type": "array", "items": {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "start_frame": {"type": "integer"},
                       "end_frame": {"type": "integer"}, "why": {"type": "string"}},
        "required": ["n", "start_frame", "end_frame", "why"], "additionalProperties": False}}},
    "required": ["clips"], "additionalProperties": False}

TRIM_RULES = """You are trimming the clips of a short ranking video. Each image shows ONE clip as 16 frames,
numbered left to right and top to bottom, with each frame's time in the source. The frames run from a
little BEFORE the chosen moment to a little after it. Pick two frames per clip:

- start_frame: where the viewer must start to enjoy it - the BUILD-UP. The person before they jump or
  sit on the swing, the box or shell BEFORE it is opened, the first beat of a skit's setup. Never start
  after the action or the reveal has begun ("rank 3 started after they opened it - where's the buildup?").
  Never earlier than the build-up needs: no dead time, no walking into frame for seconds.
- end_frame: the first frame after the payoff has fully landed - the crash, the fly-off, the reveal,
  the punchline and the immediate reaction to it. Then CUT: no aftermath, no people standing around, no
  camera wandering, no second look, no white flash or cutaway after it ("the second that payoff is over,
  we cut"). When in doubt, end EARLIER - a review after you kept finding endings that dragged.

A clip is as long as its moment needs - entertaining, never forced long or short. A skit keeps its whole
setup and punchline; a fail is build-up, hit, done. `why` says in a few words what the start and the end are."""


def trim(job_dir):
    """Second look at each kept clip with 16 close frames: where its build-up
    starts and where its payoff ends (Grant, 2026-10-01: clips that "drag on
    forever", one "SO short", a reveal "started after they opened it")."""
    job = json.loads(_text(os.path.join(job_dir, "trim.json")))
    model = job.get("model") or DEFAULT_MODEL
    content = [{"type": "text", "text": "Video title: %s. %d clips." % (job["title"], len(job["clips"]))}]
    for c in job["clips"]:
        content.append({"type": "text", "text": "Clip %d - %s. What happens: %s The commentary before it: \"%s\". "
                        "Frames: %s." % (c["n"], c["label"], c["sees"], c["line"],
                                         ", ".join("%d = %.2f s" % (k + 1, t) for k, t in enumerate(c["times"])))})
        with open(os.path.join(job_dir, c["sheet"]), "rb") as fh:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(fh.read()).decode("ascii")}})
    r = aivo._anthropic().beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
        model=model, max_tokens=3000, system=TRIM_RULES + (job.get("notes") or ""),
        output_config={"format": {"type": "json_schema", "schema": TRIM_SCHEMA}, "effort": "medium"},
        messages=[{"role": "user", "content": content}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="trim", title=job["title"], clips=len(job["clips"])))
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    with io.open(os.path.join(job_dir, "trimmed.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("trim: %d clips, $%.4f" % (len(out.get("clips", [])), u["usd"]))


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "pass": {"type": "boolean"},
        "issues": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "rank": {"type": ["integer", "null"]},
                "kind": {"type": "string", "enum": ["off_topic", "duplicate", "drags", "no_buildup", "too_short",
                                                    "low_quality", "not_entertaining", "weak_opener",
                                                    "line_mismatch", "bad_sfx", "audio", "caption_left", "other"]},
                "detail": {"type": "string"},
                "fix": {"type": "string", "enum": ["drop", "remove_sfx", "retrim", "rewrite_line", "none"]},
                # retrim: where the clip should start and end, in the VIDEO's
                # seconds as the sheets label them (null = keep that edge)
                "cut_start": {"type": ["number", "null"]},
                "cut_end": {"type": ["number", "null"]},
                # rewrite_line: the better line, same voice, 4-11 words
                "new_line": {"type": "string"}},
            "required": ["rank", "kind", "detail", "fix", "cut_start", "cut_end", "new_line"],
            "additionalProperties": False}},
        "summary": {"type": "string"}},
    "required": ["pass", "issues", "summary"], "additionalProperties": False}


def review(job_dir):
    """The finished video checked against everything Grant has said about the
    earlier ones (voice/review.md), before he sees it (2026-10-01: "look for
    things you can do to improve" - he was the only quality check)."""
    job = json.loads(_text(os.path.join(job_dir, "review.json")))
    model = job.get("model") or DEFAULT_MODEL
    content = [{"type": "text", "text": "Video title: %s\nTimeline:\n%s" % (job["title"], job["timeline"])}]
    for sh in job["sheets"]:
        with open(os.path.join(job_dir, sh), "rb") as fh:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(fh.read()).decode("ascii")}})
    r = aivo._anthropic().beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
        model=model, max_tokens=4000, system=_text(os.path.join(job_dir, "review.md")),
        output_config={"format": {"type": "json_schema", "schema": REVIEW_SCHEMA}, "effort": "medium"},
        messages=[{"role": "user", "content": content}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="review", title=job["title"]))
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    out["usd"] = u["usd"]
    with io.open(os.path.join(job_dir, "reviewed.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("review: %s, %d issues, $%.4f" % ("PASS" if out.get("pass") else "fix", len(out.get("issues", [])), u["usd"]))


REWORK_SCHEMA = {
    "type": "object",
    "properties": {
        # Grant's note in your own words: what is wrong, concretely.
        "understood": {"type": "string"},
        "clips": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "rank": {"type": "integer"},
                "drop": {"type": "boolean"},
                # the clip's new start and end in its SOURCE's seconds (null = keep)
                "new_in": {"type": ["number", "null"]},
                "new_out": {"type": ["number", "null"]},
                "new_line": {"type": "string"}},          # "" = keep the line
            "required": ["rank", "drop", "new_in", "new_out", "new_line"],
            "additionalProperties": False}},
        # spare moments to bring in, by key, best first
        "add": {"type": "array", "items": {"type": "string"}},
        # what the note says that holds for every later video ("" if nothing)
        "rule": {"type": "string"},
        "rule_scope": {"type": "string", "enum": ["all", "channel"]},
        "tune": {"type": "object",
                 "properties": {"max_clip": {"type": ["number", "null"]},
                                "max_seconds": {"type": ["number", "null"]}},
                 "required": ["max_clip", "max_seconds"], "additionalProperties": False},
        "summary": {"type": "string"}},
    "required": ["understood", "clips", "add", "rule", "rule_scope", "tune", "summary"],
    "additionalProperties": False}

REWORK_RULES = """You rework a ranking YouTube Short after its owner, Grant, watched it and wrote a note on
what is wrong. His note is the authority: fix exactly what it says, as fully as the footage allows, and change
nothing he did not ask about unless it is needed to do what he asked.

The video: a ranked countdown of short clips; before each clip the channel's host says one line on a card
(the opener's line is said over the clip itself). You get the finished video as labelled frame sheets, then
each clip in it: its source's length, where the clip starts and ends in its source now, its line, and a sheet
of frames from a few seconds before it to a few seconds after, labelled with SOURCE seconds - frames marked *
are inside the clip now. Then the spare moments from the same sources that were left out.

What you can do, per clip: change where it starts and ends (new_in / new_out, source seconds, inside
0..source length - you can run past what the clip shows now, using the context frames: if Grant says clips
are too short, give each one its whole build-up and let the payoff land, a skit its full setup and
punchline); drop it; rewrite its line (same voice, 4-11 words, matching what is on screen). new_line is ""
- keep the line - unless the note is about the lines or the line no longer fits the new cut. Sped-up clips
(marked) cannot be re-cut. Across the video: bring in spare moments by key (add) - when you drop one, bring
the best spare that fits in. Keep the whole video under 58 seconds.

Context frames are labelled with their shot (S1, S2...: a camera cut between them). Lengthening a clip
never runs it into a different shot that is not part of the same moment - a compilation's next clip, an
unrelated person, a black or title frame. The clip at the top of the video (shown first, its line said over
it) is the hook: it may gain its build-up but must hit within its first 2 seconds and stop right after the
payoff, never over 8 s.

The channel's max_clip and max_seconds are the caps the AUTOMATIC cut uses now, and they may be the very
reason for the note (clips too short = max_clip too low). Your cuts are NOT bound by them. When your clips
need more than max_clip, or the note shows a cap is wrong, set `tune` to the value that would have let the
automatic cut get it right, so later videos come out right without a note.

`rule`: what the note says that should hold for every later video, as one plain instruction for the people
cutting them (e.g. "Clips must keep their whole build-up; never cut a fail clip under 5 seconds."), or "" if
the note is only about this video. `rule_scope` "channel" when it is about this channel's kind of clip,
"all" when it would hold on any channel. `tune`: when the note shows the channel's clip-length cap
(max_clip, now given) or video cap (max_seconds) is wrong, the new value; else null.

`summary`: one or two plain sentences for Grant on what you changed."""


def rework(job_dir):
    """Grant's note on a finished video, acted on (rework.py): new cuts, drops,
    spare moments brought in, lines, and what holds for later videos."""
    job = json.loads(_text(os.path.join(job_dir, "rework.json")))
    model = job.get("model") or DEFAULT_MODEL
    img = lambda name: {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",  # noqa: E731
                                                     "data": base64.b64encode(open(os.path.join(job_dir, name), "rb").read()).decode("ascii")}}
    content = [{"type": "text", "text": "Video title: %s. Channel: %s (max_clip %s s, max_seconds %s s).\n"
                "GRANT'S NOTE: \"%s\"\n\nThe finished video, timeline:\n%s"
                % (job["title"], job["channel"], job.get("max_clip"), job.get("max_seconds"), job["note"],
                   job["timeline"])}]
    content += [img(s) for s in job["sheets"]]
    for c in job["clips"]:
        content.append({"type": "text", "text": "Clip #%d %s (key %s)%s. Source %.1f s long; the clip is %.2f-%.2f s "
                        "(%.1f s). Line: \"%s\". What happens: %s Context frames: %s." % (
                            c["rank"], c["label"], c["key"],
                            (" - SPED UP, cannot be re-cut" if c.get("ramp") else "")
                            + (" - THE OPENER (hook)" if c.get("opener") else ""),
                            c["dur"], c["in"], c["out"], c["out"] - c["in"], c["line"], c["sees"],
                            ", ".join("%d = %.1f s %s%s" % (k + 1, t, (c.get("shots") or [""] * 99)[k],
                                                            "*" if c["in"] <= t <= c["out"] else "")
                                      for k, t in enumerate(c["times"])))})
        if c.get("sheet"):
            content.append(img(c["sheet"]))
    content.append({"type": "text", "text": "Spare moments (left out):\n" + ("\n".join(
        "- key %s: %s - %s (strength %s, hook %s, clear %s, ~%.1f s; left out: %s)" % (
            s["key"], s["label"], s["sees"], s["strength"], s["hook"], s["clear"], s["len"], s["why"])
        for s in job["spares"]) or "none")})
    r = aivo._anthropic().beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
        model=model, max_tokens=4000, system=REWORK_RULES + (job.get("notes") or ""),
        output_config={"format": {"type": "json_schema", "schema": REWORK_SCHEMA}, "effort": "medium"},
        messages=[{"role": "user", "content": content}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="rework", title=job["title"]))
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    out["usd"] = u["usd"]
    with io.open(os.path.join(job_dir, "reworked.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("rework: %s ($%.4f)" % (out.get("summary", ""), u["usd"]))


POPUP_SCHEMA = {
    "type": "object",
    "properties": {
        "cards": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "n": {"type": "integer"},
                # 1-3 pop-ups, in the order they spring up (Grant, 2026-10-05:
                # "different images popping up, parts of the clip popping up")
                "pops": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "kind": {"type": "string", "enum": ["crop", "picture"]},
                        "word": {"type": "integer"},                 # the line's word it lands on, 1-based
                        "frame": {"type": "integer"},                # crop: which of the 16 frames
                        "box": {"type": "array", "items": {"type": "number"}},  # crop: x0, y0, x1, y1 as 0-1
                        "picture": {"type": "string"}},              # picture: what it shows
                    "required": ["kind", "word", "frame", "box", "picture"],
                    "additionalProperties": False}},
                "why": {"type": "string"}},
            "required": ["n", "pops", "why"],
            "additionalProperties": False}}},
    "required": ["cards"], "additionalProperties": False}

POPUP_RULES = """You choose the picture that pops up on each commentary card of a
ranking Short, the way Milo's channel does it (median Short 7M views, studied
2026-10-04): while the host says its line on a plain card, things spring up
next to it that make the line land. Grant (2026-10-05) wants a LOT going on:
"different images popping up, parts of the clip popping up as we talk about
it". So every card gets 2 or 3 pop-ups (1 only for a line of 5 words or
fewer), each landing on the WORD of the line it belongs to (`word`, 1-based;
the first usually on word 1). `word` is the FIRST word of the phrase the
pop-up shows - "rainbow candy" lands on "rainbow", "my whole couch" on "my" -
so it is on screen as the phrase is said, never a beat after it (Grant,
2026-10-14). Usually a crop of the clip first, then a picture
of what the line says; never two pictures of the same thing. Each pop-up is
one of:

- crop: a zoomed-in still from THIS clip, when the line points at something in
  it - the snake's tail, the face he pulls, the crack in the glass, the price.
  Give the frame (1-16) where that thing is clearest and a box around it as
  fractions of the frame [x0, y0, x1, y1]: at least 0.3 wide and 0.2 tall,
  the thing with a little room around it, never cutting through it. The box
  is CENTRED ON THE SUBJECT the line is about - the snake, the person's face,
  the hand on the machine - never background: no grass, floor, sky, walls,
  furniture or empty table (Grant, 2026-10-06: "half the images are just
  random parts of the image like some background grass"). If the subject is
  too small or blurry to fill a box, use a picture instead.
- picture: something the line MENTIONS or compares to that is NOT in the clip
  (a school building for "back to school", an ice pack for "that's going to
  hurt", a trophy for "gold medal"). INTENTIONAL ONLY: the picture must BE the
  joke - the thing the line compares to or names that the viewer needs to see
  for it to land ("bigger than my whole couch" -> a couch). Never filler for a
  word: no calendar for "Saturday", no clock for "time", no question mark, no
  generic props (Grant, 2026-10-06: "what is the fucking purpose of this
  image. be INTENTIONAL"). If no picture makes the line funnier, use a crop
  or fewer pop-ups. Describe it in 6-15 words for an image
  model: one plain subject, centred, like a clean photo or a simple
  illustration. No text, no logos, no brands, no real or famous people.
For a picture set frame 1 and box [0, 0, 1, 1]; for a crop set picture "".
Return exactly one entry per card, by its number."""


def popups(job_dir):
    """The pop-up for each commentary card (popups.py; Milo's format)."""
    job = json.loads(_text(os.path.join(job_dir, "popups.json")))
    model = job.get("model") or DEFAULT_MODEL
    content = [{"type": "text", "text": "Video title: %s. %d cards." % (job["title"], len(job["cards"]))}]
    if job.get("crops_only"):
        content.append({"type": "text", "text": "CROPS ONLY for this channel (Mystikos format): exactly ONE pop-up "
                        "per card - the clip's key moment replayed full-screen, zoomed in. The box must be centred on "
                        "the MAIN FOCAL POINT the line reacts to (the person's face or body doing the thing, the cake "
                        "hitting the face, the hit landing) - never background, floor, walls, furniture or an empty "
                        "corner. Make the box portrait-shaped (taller than wide), tight on the subject with a little "
                        "room. Pick the frame where the action peaks. Never a picture."})
    for c in job["cards"]:
        content.append({"type": "text", "text": "Card %d - clip \"%s\". What happens: %s The line said on this card: \"%s\". "
                        "Frames 1-16 of the clip:" % (c["n"], c["label"], c["sees"], c["line"])})
        with open(os.path.join(job_dir, c["sheet"]), "rb") as fh:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                        "data": base64.b64encode(fh.read()).decode("ascii")}})
    r = aivo._anthropic().beta.messages.create(
        betas=["server-side-fallback-2026-07-01"], extra_body={"fallbacks": "default"},
        model=model, max_tokens=3000, system=POPUP_RULES,
        output_config={"format": {"type": "json_schema", "schema": POPUP_SCHEMA}, "effort": "medium"},
        messages=[{"role": "user", "content": content}])
    u = {"in": r.usage.input_tokens, "out": r.usage.output_tokens, "cw": 0, "cr": 0}
    u["usd"] = _usd(u, model)
    _cost(dict(u, kind="popups", title=job["title"], cards=len(job["cards"])))
    out = json.loads(next((b.text for b in r.content if b.type == "text"), "{}"))
    with io.open(os.path.join(job_dir, "popped.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("popups: %d cards, $%.4f" % (len(out.get("cards", [])), u["usd"]))


PICTURE_MODEL = "fal-ai/bytedance/seedream/v4/text-to-image"
PICTURE_USD = 0.03


def picture(job_dir):
    """Generate the pop-up pictures (pictures.json: [{n, prompt}]) with FAL's
    Seedream - the key the desk's Sleep screen keeps (data/sleep/keys.json),
    read where it is. -> pic_<n>.png in job_dir. $0.03 a picture."""
    import urllib.request                                      # noqa: PLC0415
    job = json.loads(_text(os.path.join(job_dir, "pictures.json")))
    import sleep_store                                         # noqa: PLC0415 - the desk's
    key = sleep_store.key("FAL_KEY")
    if not key:
        raise SystemExit("no FAL_KEY in the desk's Sleep settings")
    os.environ["FAL_KEY"] = key
    import fal_client                                          # noqa: PLC0415
    made = 0
    for p in job["pictures"]:
        prompt = p["prompt"].strip().rstrip(".") + (". One clear subject, centred, simple clean image on a plain "
                                                    "light background, no text, no logos, no watermark.")
        res = fal_client.subscribe(PICTURE_MODEL, arguments={"prompt": prompt, "num_images": 1,
                                                             "image_size": {"width": 1024, "height": 1024},
                                                             "enable_safety_checker": True})
        url = ((res.get("images") or [{}])[0]).get("url")
        if not url:
            print("  picture %d: nothing came back" % p["n"])
            continue
        urllib.request.urlretrieve(url, os.path.join(job_dir, "pic_%d.png" % p["n"]))
        made += 1
    _cost({"kind": "pictures", "usd": round(PICTURE_USD * made, 4), "n": made, "model": PICTURE_MODEL})
    print("pictures: %d made, $%.2f" % (made, PICTURE_USD * made))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "popups":
        popups(sys.argv[2])
    elif cmd == "picture":
        picture(sys.argv[2])
    elif cmd == "rework":
        rework(sys.argv[2])
    elif cmd == "trim":
        trim(sys.argv[2])
    elif cmd == "review":
        review(sys.argv[2])
    elif cmd == "relines":
        relines(sys.argv[2])
    elif cmd == "options":
        options(sys.argv[2])
    elif cmd == "lines_batch":
        lines_batch(sys.argv[2])
    elif cmd == "lines":
        lines(sys.argv[2])
    elif cmd == "describe":
        describe(sys.argv[2])
    elif cmd == "say":
        say(sys.argv[2])
    elif cmd == "voices":
        voices()
    else:
        print(__doc__)
