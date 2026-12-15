"""Wake-turn audio stitching: transcribe "Hey Bob ..." as one piece.

Phone chunks after a wake are short (~2 s) and each was transcribed on its own, so words at chunk
boundaries were lost: 2026-12-01 16:20 "Hey, Bob." + "my Spotify" (the "pause" fell between the
chunks) -> agent path, nothing paused; the joined audio gives "Hey, Bob, pause my Spotify."

Once a wake chunk is seen, every following chunk of that device (up to OMI_WAKE_MAX_S + slack after
the wake) re-transcribes the cumulative audio from the wake phrase on: each ogg/opus chunk is
decoded to 16 kHz mono PCM with ffmpeg (concatenating ogg files directly corrupts packets), the
pre-roll of the wake chunk before the wake phrase is trimmed (only ~OMI_WAKE_STITCH_LEAD_S kept),
and the stitched text is stored on the new chunk as ``wake_stitch = {from, text, chunks, audio_s,
ms}``. recent.find_wake prefers that text for the question (and so for endpointing / fast intent).
OMI_WAKE_STITCH=0 disables it.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path
from typing import Callable

RATE = 16000
_NAME = re.compile(r"^omi-(?P<dev>.+)-(?P<ts>\d{8}-\d{6})(?:-\d+)?\.chunk\.json$")


def enabled() -> bool:
    return os.environ.get("OMI_WAKE_STITCH", "1") not in ("0", "false", "no")


def _f(name: str, default: str) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


def decode(path: Path, skip: float = 0.0) -> bytes:
    """ogg/opus/wav -> s16le 16 kHz mono PCM (from `skip` seconds on)."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error"]
    if skip > 0:
        cmd += ["-ss", f"{skip:.2f}"]
    cmd += ["-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(RATE), "-"]
    return subprocess.run(cmd, capture_output=True, check=True, timeout=20).stdout


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def _audio(archive: Path, name: str, d: dict) -> Path | None:
    import bisect
    from .recent import names
    ns = names(Path(archive))  # cached; archive.glob() relisted ~100k NFS entries per call
    i = bisect.bisect_left(ns, name + ".")
    sib = []
    while i < len(ns) and ns[i].startswith(name + "."):
        sib.append(archive / ns[i])
        i += 1
    for p in [archive / f"{name}.ogg", Path(d.get("audio") or "/nonexistent")] + sib:
        if p.is_file() and p.suffix.lower() in (".ogg", ".opus", ".wav", ".m4a", ".mp3", ".flac"):
            return p
    return None


def _prior(archive: Path, device: str, since: float, before: float) -> list[dict]:
    lo = time.strftime("%Y%m%d-%H%M%S", time.localtime(since - 120))
    out = []
    import bisect
    from .recent import _chunk_index
    ents, keys, _ = _chunk_index(Path(archive))  # ts-sorted; was a regex over all ~100k names
    hi = time.strftime("%Y%m%d-%H%M%S", time.localtime(before + 120))
    for ts, dev, n in ents[bisect.bisect_left(keys, lo):bisect.bisect_right(keys, hi)]:
        f = Path(archive) / n
        if dev != device:
            continue
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        s = d.get("start", 0)
        if s < since or s >= before:
            continue
        out.append({**d, "name": f.name[: -len(".chunk.json")]})
    out.sort(key=lambda d: d["start"])
    return out


def phone_chunk_name(name: str) -> dict | None:
    """Phone chunk file name `<start_s>_<dur>_<seq>_<wake_ms>[...].lp16` -> {start, wake_ms,
    prewake_s} (prewake_s = audio before the wake inside this chunk), or None for other names."""
    parts = Path(name).name.split(".")[0].split("_")
    try:
        start, wake_ms = int(parts[0]), int(parts[3])
    except (IndexError, ValueError):
        return None
    if wake_ms < start * 1000:
        return None
    return {"start": start, "wake_ms": wake_ms, "prewake_s": round(wake_ms / 1000 - start, 3)}


def prewake_window() -> float:
    """Seconds of audio kept before the phone wake time (OMI_WAKE_STITCH_PREWAKE_S, 1.75 s)."""
    return max(0.0, _f("OMI_WAKE_STITCH_PREWAKE_S", "1.75"))


def wake_skip(start: float, end: float, wake_ms: float | None) -> float | None:
    """Seconds to drop from the head of a chunk [start, end] so at most prewake_window() of audio
    before the phone wake time `wake_ms` is stitched; None when wake_ms isn't inside the chunk."""
    if not wake_ms:
        return None
    off = wake_ms / 1000 - start
    if off < -0.5 or (end > start and off > end - start + 0.5):
        return None
    return round(max(0.0, min(off, max(0.0, end - start)) - prewake_window()), 3)


def _phone_wake(p: dict) -> bool:
    return bool(p.get("wake_ms")) and wake_skip(p["start"], p.get("end", p["start"]), p["wake_ms"]) is not None


def plan(archive: Path, name: str, meta: dict) -> list[tuple[str, Path | None, float, dict]] | None:
    """Chunks (name, audio, skip_s, meta) to stitch for new chunk `name`, wake chunk first, or None
    when `name` does not continue an open wake turn."""
    from . import recent
    device = meta.get("device")
    if not device or meta.get("music") or recent.has_wake(meta.get("transcript") or ""):
        return None  # a chunk that holds the wake phrase itself is already one piece
    cap = _f("OMI_WAKE_MAX_S", "10") + _f("OMI_WAKE_STITCH_SLACK_S", "4")
    first_gap = max(_f("OMI_WAKE_PAUSE_S", "3"), _f("OMI_WAKE_FIRST_GAP_S", "12"))
    prior = _prior(archive, device, meta["start"] - cap - 12, meta["start"])
    wi = None
    for i in range(len(prior) - 1, -1, -1):
        p = prior[i]
        if p.get("music"):
            break
        if not p.get("bob_playback") and (recent.has_wake(p.get("transcript") or "") or _phone_wake(p)):
            wi = i
            break
    if wi is None:
        return None
    w = prior[wi]
    dur = max(0.0, w.get("end", w["start"]) - w["start"])
    # long pre-roll chunks (21 s, mostly chatter before the wake, 2026-12-15 14:27 'Next Track')
    # were stitched whole: whisper kept the chatter and the turn endpointed ~22 s late. The phone
    # wake time is exact, so trim to prewake_window() before it; the text estimate is the fallback.
    skip = wake_skip(w["start"], w.get("end", w["start"]), w.get("wake_ms"))
    if skip is None:
        t = w.get("transcript") or ""
        mt = list(recent.WAKE_RE.finditer(t))[-1]
        cps = _f("OMI_WAKE_CPS", "12")
        det_off = max(mt.start() / max(1, len(t)) * dur, dur - (len(t) - mt.start()) / cps)
        skip = max(0.0, min(det_off, dur) - _f("OMI_WAKE_STITCH_LEAD_S", "1.5"))
    if meta.get("end", meta["start"]) - (w["start"] + skip) > cap:
        return None  # past wake_max: the turn is over
    seq = [(w["name"], _audio(archive, w["name"], w), skip, w)]
    prev_end = w.get("end", w["start"])
    for p in prior[wi + 1:] + [{**meta, "name": name}]:
        if p.get("music") or p["start"] - prev_end > first_gap:
            return None
        prev_end = p.get("end", p["start"])
        if p.get("bob_playback"):
            continue
        seq.append((p["name"], None if p["name"] == name else _audio(archive, p["name"], p), 0.0, p))
    return seq


def stitch(archive: Path, audio: Path, meta: dict, transcribe: Callable[[Path], str]) -> dict | None:
    """-> wake_stitch dict for new chunk `audio` (meta already has its own transcript) or None."""
    if not enabled():
        return None
    t0 = time.time()
    try:
        seq = plan(Path(archive), audio.stem, meta)
        if not seq:
            return None
        pcm = []
        for n, p, skip, _ in seq:
            p = audio if n == audio.stem else p
            if p is None:
                return None  # a piece is missing: stitched text would drop words again
            pcm.append(decode(p, skip))
        buf = b"".join(pcm)
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / f"{audio.stem}.wakestitch.wav"
            write_wav(wav, buf)
            text = (transcribe(wav) or "").strip()
        return {"from": seq[0][0], "text": text, "chunks": [n for n, *_ in seq],
                "skip_s": seq[0][2],
                "audio_s": round(len(buf) / 2 / RATE, 2), "ms": int((time.time() - t0) * 1000)}
    except Exception as e:  # never break the chunk transcript
        print(f"[omi] wake stitch failed for {audio.name}: {e}", file=sys.stderr)
        return None
