"""Fast short-term transcript window for "Hey Bob, <question about what I just said>".

Source of truth is the durable per-chunk transcripts on the archive PVC (<archive>/*.chunk.json,
written by the watcher right after STT, ~10s chunks). No Hindsight round-trip, so the newest
words are available as soon as the chunk is transcribed.

GET /v1/transcripts/recent?minutes=15[&device=D][&since=EPOCH][&until=EPOCH]
  (Authorization: Bearer $OMI_INGEST_TOKEN) returns:
  {now, window:{start,end}, lag_s (now - end of newest transcribed chunk), chunks:[...],
   text, wake:{detected_at, chunk, question, context}|null}
`wake` is the newest "Hey Bob" in the window: `question` is the text after the wake phrase up to the
first pause (an empty chunk or a gap > OMI_WAKE_PAUSE_S, default 3s), `context` is the text before it.
Chunks flagged as song lyrics (chunk "music", lyrics.py) stay in `chunks` but are left out of
`text`, `context` and `question`.
So a responder gets "recent context + question" in one call.
"""
from __future__ import annotations

import datetime as dt
import bisect
import json
import os
import re
import time
from pathlib import Path

_NAME = re.compile(r"^omi-(?P<dev>.+)-(?P<ts>\d{8}-\d{6})(?:-\d+)?\.chunk\.json$")


# The archive holds ~90k files and responder.check() runs every second: iterdir() over all of it
# cost ~0.7 s CPU per call (several calls per tick), pinning the pod at its CPU limit and delaying
# wake dispatch by 5-15 s. Re-list only when the directory changes (mtime_ns), via scandir.
_LIST: dict[str, tuple[int, list[str]]] = {}


_LIST_AT: dict[str, float] = {}  # monotonic time of the last full relist per directory
_LIST_LOCK = __import__("threading").Lock()
_REFRESHING: set[str] = set()


def _relist(key: str) -> None:
    try:
        mt = os.stat(key).st_mtime_ns
        ns = sorted(os.listdir(key))
    except OSError:
        return
    finally:
        with _LIST_LOCK:
            _REFRESHING.discard(key)
    with _LIST_LOCK:
        _LIST[key] = (mt, ns)
        _LIST_AT[key] = time.monotonic()


def names(archive: Path) -> list[str]:
    """Sorted file names in `archive`, cached.

    The archive holds ~100k entries on NFS, and its mtime changes with every chunk.json/.pending
    write, so relisting on every change cost 0.6-9 s per call (scandir = READDIRPLUS, 2026-12-09)
    and made the 1 s heybob tick take 6-10 s. Now: in-process writers call note() so their files
    show up at once, and a stale cache (mtime changed) is relisted with os.listdir in a background
    thread at most every OMI_NAMES_REFRESH_S (3 s); callers keep the cached list meanwhile. Only
    the very first call per directory lists synchronously."""
    key = str(archive)
    with _LIST_LOCK:
        hit = _LIST.get(key)
    if hit is None:
        _relist(key)
        with _LIST_LOCK:
            hit = _LIST.get(key)
        return hit[1] if hit else []
    try:
        mt = os.stat(key).st_mtime_ns
    except OSError:
        return []
    if mt != hit[0]:
        age = time.monotonic() - _LIST_AT.get(key, 0.0)
        if age >= float(os.environ.get("OMI_NAMES_REFRESH_S", "3")):
            with _LIST_LOCK:
                start = key not in _REFRESHING
                _REFRESHING.add(key)
            if start:
                if os.environ.get("OMI_NAMES_SYNC") == "1":
                    _relist(key)
                else:
                    __import__("threading").Thread(target=_relist, args=(key,), daemon=True,
                                                   name="names-relist").start()
    with _LIST_LOCK:
        return _LIST[key][1]


def note(archive: Path, name: str, present: bool = True) -> None:
    """Tell the names() cache that `name` was just created (or removed) in `archive`."""
    key = str(archive)
    with _LIST_LOCK:
        hit = _LIST.get(key)
        if hit is None:
            return
        ns = hit[1]
        i = bisect.bisect_left(ns, name)
        there = i < len(ns) and ns[i] == name
        if present == there:
            return
        ns = ns[:i] + ([name] if present else []) + ns[i + (0 if present else 1):]
        _LIST[key] = (hit[0], ns)  # new list object: _chunk_index re-derives from it


# Parsed chunk names sorted by timestamp, cached per names() list. load() runs every second and
# re-matching + Path-joining ~30k chunk names cost ~0.6 s CPU per call (~35% of a core).
_CHUNKS: dict[str, tuple[list[str], list[tuple[str, str, str]], list[str], list[str]]] = {}


def _chunk_index(archive: Path) -> tuple[list[tuple[str, str, str]], list[str], list[str]]:
    """(entries sorted by ts as (ts, dev, name), their ts keys, .pending names)."""
    key = str(archive)
    ns = names(archive)
    hit = _CHUNKS.get(key)
    if hit and hit[0] is ns:
        return hit[1], hit[2], hit[3]
    ents = []
    for n in ns:
        m = _NAME.match(n) if n.endswith(".chunk.json") else None
        if m:
            ents.append((m["ts"], m["dev"], n))
    ents.sort()
    pend = [n for n in ns if n.endswith(".pending")]
    _CHUNKS[key] = (ns, ents, [e[0] for e in ents], pend)
    return ents, _CHUNKS[key][2], pend
# Whisper renders the wake phrase many ways: "Hey Bob", "Hey, Bob.", "hey bob!", "Hay Bob"
WAKE_RE = re.compile(r"\b(?:hey|hay|hi)[\s,.!-]+bob\b[\s,.!?:-]*", re.I)
MAX_MINUTES = 24 * 60


def has_wake(text: str) -> bool:
    return bool(WAKE_RE.search(text or ""))


def load(archive: Path, since: float, until: float, device: str | None = None) -> list[dict]:
    lo = dt.datetime.fromtimestamp(since - 120).strftime("%Y%m%d-%H%M%S")
    out = []
    ents, keys, _ = _chunk_index(Path(archive))
    for _ts, dev, n in ents[bisect.bisect_left(keys, lo):]:
        if device and dev != device:
            continue
        f = Path(archive) / n
        m = {"dev": dev}
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if d.get("end", d.get("start", 0)) < since or d.get("start", 0) > until:
            continue
        out.append({"name": f.name[: -len(".chunk.json")], "device": d.get("device", m["dev"]),
                    "start": d["start"], "end": d.get("end", d["start"]),
                    "speaker": d.get("speaker", "unlabeled"),
                    "bob_playback": bool(d.get("bob_playback")),
                    "text": (d.get("transcript") or "").strip(), "transcribed_at": f.stat().st_mtime,
                    "music": d.get("music"), "wake_stitch": d.get("wake_stitch"),
                    "received_at": d.get("received_at"), "eou": bool(d.get("eou")), "turn": bool(d.get("turn")),
                    "wake_stitch_pending": bool(d.get("wake_stitch_pending")),
                    "wake_ms": d.get("wake_ms"), "preroll": d.get("preroll")})
    # chunks can arrive out of order (the phone posts the command/eou chunk before the pre-roll):
    # order by audio time, the pre-roll first on a tie (its start is never after the wake)
    out.sort(key=lambda c: (c["start"], c.get("preroll") is not True))
    for c in out:
        c["wake"] = not c["music"] and not c.get("bob_playback") and has_wake(c["text"])
    phone_wake(out)
    return out


def phone_wake(chunks: list[dict]) -> None:
    """The phone's wake model fired (turn chunks) but STT dropped "Hey Bob" (07:44 2026-12-14:
    "Pause the Spotify" came out as "Paused by Spotify.", no wake in text -> turn silently lost).
    The first chunk of a turn run is the pre-roll that ends at the wake word: mark it as a wake
    at its end unless the run already has a text wake."""
    if os.environ.get("OMI_PHONE_WAKE", "1").lower() in ("0", "false", "no", "off"):
        return
    prev: dict[str, dict] = {}
    runs: list[list[dict]] = []
    open_run: dict[str, list[dict]] = {}
    for c in chunks:
        p, prev[c["device"]] = prev.get(c["device"]), c
        if not c.get("turn") or c.get("bob_playback"):
            open_run.pop(c["device"], None)
            continue
        run = open_run.get(c["device"])
        if run is None or p is None or c["start"] - p["end"] > 15:
            run = open_run[c["device"]] = []
            runs.append(run)
        run.append(c)
    for run in runs:
        if not any(x["wake"] for x in run):
            run[0]["wake"] = run[0]["phone_wake"] = True
            if run[0].get("preroll") is False:
                # new phone, pre-roll not here yet (posted after the command chunk): this chunk
                # starts right after the wake word, so the whole text is the question
                run[0]["phone_wake_start"] = True


def near_empty(text: str) -> bool:
    """A chunk with (almost) no words: the speaker has stopped."""
    return len(re.sub(r"[^\w]", "", text or "")) < 3


def unfinished(text: str) -> bool:
    """Text that looks cut mid-sentence: trailing '...' or no closing . ? !"""
    t = (text or "").strip().rstrip("\"')\u201d\u2019 ")
    return not t or t.endswith(("...", "\u2026")) or t[-1] not in ".?!"


def find_wake(chunks: list[dict], pause: float | None = None) -> dict | None:
    pause = float(os.environ.get("OMI_WAKE_PAUSE_S", "3")) if pause is None else pause
    idx = [i for i, c in enumerate(chunks) if c["wake"]]
    if not idx:
        return None
    i = idx[-1]
    c = chunks[i]
    ms_ = list(WAKE_RE.finditer(c["text"]))
    if ms_:
        m_start, m_end = ms_[-1].start(), ms_[-1].end()
    elif c.get("phone_wake_start"):  # post-wake chunk arrived before its pre-roll
        m_start = m_end = 0
    else:  # phone_wake: wake word at the end of the pre-roll chunk, not in its text
        m_start = m_end = len(c["text"])
    before = [x["text"] for x in chunks[:i] if x["text"] and not x.get("music") and not x.get("bob_playback")] + [c["text"][: m_start].strip()]
    q = [c["text"][m_end:].strip()]
    st = None  # newest stitched (wake chunk..x as one piece) question, wakestitch.py

    def stq(x: dict) -> str | None:
        ws = x.get("wake_stitch") or {}
        if ws.get("from") != c["name"]:
            return None
        ms = list(WAKE_RE.finditer(ws.get("text") or ""))
        return ws["text"][ms[-1].end():].strip() if ms else None
    prev_end = c["end"]
    ended = False  # issue #49 endpointing fix: an explicit end-of-question signal was seen
    for x in chunks[i + 1:]:
        if x.get("bob_playback"):
            prev_end = x["end"]  # Bob's own voice is never part of the question, but not a gap
            continue
        # before any question words, tolerate the gap after "Hey Bob." (people wait for a reply)
        gap = pause if any(q) else max(pause, float(os.environ.get("OMI_WAKE_FIRST_GAP_S", "12")))
        if x.get("music") or x["start"] - prev_end > gap:
            ended = True
            break
        sq = stq(x)
        if sq is not None:
            st = sq
        if near_empty(x["text"]):
            if any(q) or st:
                ended = True
                break
            continue  # bare "Hey Bob." then a quiet chunk: still waiting for the question
        q.append(x["text"])
        prev_end = x["end"]
    question = " ".join(t for t in q if t).strip()
    stitched = bool(st) and len(st) >= len(question) * 0.5
    if stitched:  # boundary words survive only in the stitched transcript
        question, q = st, [st]
    # detection time: interpolate the phrase position inside the chunk
    # issue: phone wake chunks carry up to ~10 s of pre-roll, so a bare "Hey, Bob." (frac 0) put
    # detected_at at the chunk START, ~9 s before Bob was said; the 10 s wake_max cap then fired at
    # once ("max") and truncated questions. Speech is at most ~OMI_WAKE_CPS chars/s, so the wake
    # phrase can't start earlier than end - (remaining chars / cps).
    frac = m_start / max(1, len(c["text"]))
    cps = float(os.environ.get("OMI_WAKE_CPS", "12"))
    det = max(c["start"] + frac * (c["end"] - c["start"]), c["end"] - (len(c["text"]) - m_start) / cps)
    det = min(det, c["end"])
    if c.get("phone_wake_start"):
        det = c["start"]
    out = {"detected_at": round(det, 2), "chunk": c["name"],
            "question": question, "question_complete": ended and bool(question),
            "question_end": prev_end, "unfinished": unfinished(question),
            "parts": [t for t in q if t], "stitched": stitched,  # per-chunk pieces, for the fast-intent prefix endpoint
            "context": " ".join(t for t in before if t).strip()}
    if c.get("wake_ms"):
        out["wake_ms"] = int(c["wake_ms"])  # stable turn key whichever chunk of the turn arrived first
    return out


def query(archive: Path, q: dict, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    minutes = min(float(q.get("minutes", 15)), MAX_MINUTES)
    until = float(q.get("until", now))
    since = float(q.get("since", until - minutes * 60))
    chunks = load(archive, since, until, q.get("device") or None)
    newest = max((c["end"] for c in chunks), default=None)
    return {"now": now, "window": {"start": since, "end": until},
            "lag_s": None if newest is None else round(now - newest, 1),
            "chunks": chunks, "text": " ".join(c["text"] for c in chunks if c["text"] and not c.get("music")),
            "wake": find_wake(chunks)}


def pending(archive: Path, device: str, now: float | None = None) -> bool:
    """True while a chunk from `device` has arrived but is still being transcribed (cli writes a
    <stem>.pending marker for the duration of the ASR); stale markers (> 30 s) are ignored."""
    import json as _j
    now = now or time.time()
    try:
        for f in (Path(archive) / n for n in _chunk_index(Path(archive))[2]):
            try:
                d = _j.loads(f.read_text())
            except (OSError, ValueError):
                continue
            if d.get("device") == device and now - float(d.get("received_at") or 0) < 30:
                return True
    except OSError:
        pass
    return False
