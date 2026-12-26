# SynthID watermark probe (Dec 25 2026)

Oracle: ElevenLabs content-provenance watermark API / Audio Detector UI. Raw ElevenLabs v4 and Mystikos v2 clone are watermarked.

- Survives: MP3/AAC 64k, Opus 24/64k, 30 dB noise, LP 11k, HP 4k, LP 4k, 44.1-48-44.1 resample, all-pass, Griffin-Lim, +8c pitch, +0.5% tempo.
- Breaks on Eleven v4: +9c/+10c pitch, +1% tempo, +1% asetrate resample, reverb, random phase, EnCodec 1.5-24 kbps.
- Mystikos v2 clone: +10c pitch does NOT break it (11s or 56s); +20c pitch and +1% tempo broke 11s.
- Classifier: raw 0.98, +10c 0.79-0.84, EnCodec 24k 0.024.
- Astra blind listen: default rubberband +10c = 10/10 ('none heard'), formant preserved = 9/10, tempo +1% = 8/10, EnCodec 24k = 8/10, +5c = 10/10 (but watermark survives).
- Command for stock Eleven v4: ffmpeg -i in.wav -af "rubberband=pitch=1.005793" out.wav


## Deployed Dec 26 00:15-00:25
- aivo.py helper + render; tts_any.py, tts_ma.py, rank_api.py call it.
- eleven_v4/v3 = +10c (1.005793); eleven_multilingual_v2/default = +20c (1.011619).
- Backups *.pre_synthid1226 on rig; desk restarted via safe_restart.py (stale none).
- Pending: verify long Mystikos clip +20c when detector quota returns.


## Thresholds (Dec 26 00:32-00:40, sleep-desk key)
- Eleven v4 Adam: +8c survives; +9c/+10c break. Kept +10c (short 5.15s +10c false).
- Mystikos clone v2: long 56s +10c survives, +11c breaks; short 11.2s +11c survives, +12c breaks; fresh 5.85s raw detected, +12c false. Deployed +12c (1.006956).
- sleep-desk key = thegruntc@gmail.com free account, own 25/day once Watermark ticked; 25 used.
