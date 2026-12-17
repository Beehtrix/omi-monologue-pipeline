"""Song-lyrics filter: don't store music the pendant overheard as things the boss said.

1. Now-playing history: a daemon thread polls Home Assistant `/api/states` every OMI_LYRICS_POLL_S
   (default 20s) for `media_player.*` entities that are `playing` with a media_title (Music
   Assistant players, the HA Spotify integration entity, Cast devices, ...). Each new
   (player, title, artist) play is appended to <archive>/lyrics/nowplaying.jsonl with start and
   last_seen; entries older than OMI_LYRICS_HISTORY_H (default 2h) are pruned. On startup the last
   2h are backfilled from HA's history API, so a pod restart doesn't lose the window.
2. Lyrics: LRCLIB (/api/get, then /api/search), plain text derived from synced LRC when present,
   cached in <archive>/lyrics/cache/<key>.json (misses cached too, retried after 1 day).
3. Matching: `tag(text, start, end)` compares the chunk to the lyrics of every track playing
   within +-OMI_LYRICS_WINDOW_S (default 300s) of the chunk. Score = share of the chunk's character
   trigrams found in the best-matching lyric window (tolerates Whisper misspellings and dropped
   words). score >= OMI_LYRICS_THRESHOLD (0.6) and >= OMI_LYRICS_MIN_WORDS (4) words -> music.
   Result is stored in chunk.json as "music": {title, artist, album, player, score}.

Mode (OMI_LYRICS_MODE, default "drop" since 2026-12-09 Hindsight cleanup): in tag mode the Hindsight doc keeps matched lines, marked
`[lyrics-match: <title> - <artist>, score 0.94] <text>` (tags lyrics-match, track:...); "drop" swaps
them for a `[music: ...]` note. The Hey Bob /recent path always excludes music.
Every match is appended to <archive>/lyrics/matches.jsonl (GET /v1/lyrics/matches?hours=24).

Fail open: every HA/LRCLIB/IO error is logged and the chunk is stored as normal speech.
Disabled unless HASS_TOKEN is set (OMI_LYRICS_ENABLED=0 forces off).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "omi-monologue-pipeline (https://github.com/inxaos-repo/omi-monologue-pipeline)"
_lock = threading.Lock()
_root: Path | None = None


def log(m: str) -> None:
    print(f"[omi-lyrics] {m}", file=sys.stderr, flush=True)


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def enabled() -> bool:
    if os.environ.get("OMI_LYRICS_ENABLED", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    return bool(os.environ.get("HASS_TOKEN"))


def configure(archive: Path) -> Path:
    global _root
    _root = Path(archive) / "lyrics"
    (_root / "cache").mkdir(parents=True, exist_ok=True)
    return _root


# ---------------- now-playing history ----------------

def _hist_path() -> Path | None:
    return None if _root is None else _root / "nowplaying.jsonl"


def history() -> list[dict]:
    p = _hist_path()
    if not p or not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _save(hist: list[dict]) -> None:
    p = _hist_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name per write (issue #80): a fixed nowplaying.tmp let two writers
    # race, and the loser's os.replace() raised FileNotFoundError.
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write("".join(json.dumps(h) + "\n" for h in hist))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def record(states: list[dict], now: float | None = None) -> int:
    """Merge currently-playing media_player states into the history. Returns new plays."""
    now = time.time() if now is None else now
    keep = now - _f("OMI_LYRICS_HISTORY_H", 2) * 3600
    new = 0
    with _lock:
        hist = [h for h in history() if h.get("last_seen", h["start"]) >= keep]
        for s in states:
            eid, a = s.get("entity_id", ""), s.get("attributes") or {}
            if not eid.startswith("media_player.") or s.get("state") != "playing":
                continue
            title = (a.get("media_title") or "").strip()
            if not title:
                continue
            artist = (a.get("media_artist") or a.get("media_album_artist") or "").strip()
            cur = next((h for h in reversed(hist) if h["player"] == eid), None)
            if cur and cur["title"] == title and cur["artist"] == artist and now - cur["last_seen"] < 900:
                cur["last_seen"] = now
                continue
            hist.append({"player": eid, "title": title, "artist": artist,
                         "album": (a.get("media_album_name") or "").strip(),
                         "duration": a.get("media_duration"), "start": now, "last_seen": now,
                         "source": "music_assistant" if a.get("mass_player_type") or a.get("app_id") == "music_assistant"
                         else ("spotify" if "spotify" in eid else "ha")})
            new += 1
        _save(hist)
    return new


def _ha(path: str, timeout: float = 10):
    base = os.environ.get("HASS_URL", "http://home-assistant.home-assistant.svc:8123").rstrip("/")
    req = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {os.environ['HASS_TOKEN']}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def backfill(now: float | None = None) -> int:
    """Replay HA history of media_player entities for the history window (pod restarts)."""
    now = time.time() if now is None else now
    since = dt.datetime.fromtimestamp(now - _f("OMI_LYRICS_HISTORY_H", 2) * 3600, dt.timezone.utc)
    ids = [s["entity_id"] for s in _ha("/api/states") if s["entity_id"].startswith("media_player.")]
    q = urllib.parse.urlencode({"filter_entity_id": ",".join(ids)})
    rows = _ha(f"/api/history/period/{since.isoformat()}?{q}", timeout=20)
    events = []
    for series in rows:
        for s in series:
            if s.get("state") == "playing" and (s.get("attributes") or {}).get("media_title"):
                events.append((dt.datetime.fromisoformat(s["last_changed"]).timestamp(), s))
    n = 0
    for ts, s in sorted(events, key=lambda e: e[0]):
        n += record([s], now=ts)
    return n


def poll_once() -> int:
    from . import metrics
    try:
        return record(_ha("/api/states"))
    except Exception as e:
        metrics.inc("omi_lyrics_errors_total", source="ha")
        log(f"!!! HA poll failed (lyrics filter degraded, chunks stored normally): {type(e).__name__}: {e}")
        return 0


def start_poller(archive: Path) -> threading.Thread | None:
    if not enabled():
        log("disabled (no HASS_TOKEN)")
        return None
    configure(archive)

    def loop():
        try:
            log(f"backfilled {backfill()} plays from HA history")
        except Exception as e:
            log(f"!!! HA history backfill failed: {type(e).__name__}: {e}")
        while True:
            poll_once()
            time.sleep(_f("OMI_LYRICS_POLL_S", 20))

    t = threading.Thread(target=loop, name="omi-lyrics-poller", daemon=True)
    t.start()
    log(f"now-playing poller started -> {_hist_path()}")
    return t


# ---------------- lyrics (LRCLIB) ----------------

_LRC_TS = re.compile(r"\[[0-9:.]+\]")
_PAREN = re.compile(r"\s*[\(\[].*?[\)\]]")


def _lrclib(path: str, params: dict, timeout: float = 8):
    base = os.environ.get("OMI_LRCLIB_URL", "https://lrclib.net").rstrip("/")
    req = urllib.request.Request(f"{base}{path}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def _text(rec: dict | None) -> str:
    if not rec:
        return ""
    if rec.get("syncedLyrics"):
        return "\n".join(_LRC_TS.sub("", ln).strip() for ln in rec["syncedLyrics"].splitlines()).strip()
    return (rec.get("plainLyrics") or "").strip()


def fetch_lyrics(title: str, artist: str, album: str = "", duration=None) -> str:
    title2 = _PAREN.sub("", title).split(" - ")[0].strip() or title
    rec = None
    p = {"track_name": title2, "artist_name": artist}
    if album:
        p["album_name"] = album
    if duration:
        p["duration"] = int(float(duration))
    rec = _lrclib("/api/get", p)
    if not _text(rec):
        res = _lrclib("/api/search", {"track_name": title2, "artist_name": artist}) or []
        rec = next((r for r in res if _text(r)), None)
    return _text(rec)


def lyrics_for(h: dict, now: float | None = None) -> str:
    """Cached on the PVC; misses cached for a day; LRCLIB errors fail open (empty, not cached)."""
    from . import metrics
    now = time.time() if now is None else now
    key = hashlib.sha1(f"{h['artist'].lower()}|{h['title'].lower()}".encode()).hexdigest()[:20]
    p = _root / "cache" / f"{key}.json"
    try:
        c = json.loads(p.read_text())
        if c.get("lyrics") or now - c.get("fetched_at", 0) < 86400:
            return c.get("lyrics", "")
    except (OSError, ValueError):
        pass
    try:
        text = fetch_lyrics(h["title"], h["artist"], h.get("album", ""), h.get("duration"))
    except Exception as e:
        metrics.inc("omi_lyrics_errors_total", source="lrclib")
        log(f"!!! LRCLIB failed for {h['title']} - {h['artist']}: {type(e).__name__}: {e}")
        return ""
    p.write_text(json.dumps({"title": h["title"], "artist": h["artist"], "lyrics": text, "fetched_at": now}))
    return text


# ---------------- matching ----------------

def norm_words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s.replace("\n", " ")).replace("'", "")
    return s.split()


def _tri(words: list[str]) -> set[str]:
    s = " " + " ".join(words) + " "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def score(chunk: str, lyrics: str) -> float:
    """Best share of the chunk's char trigrams present in a lyric window of similar length."""
    cw, lw = norm_words(chunk), norm_words(lyrics)
    if not cw or not lw:
        return 0.0
    ct = _tri(cw)
    n = max(len(cw) + max(2, len(cw) // 2), 6)
    best = 0.0
    step = max(1, n // 4)
    for i in range(0, max(1, len(lw) - n + 1) + step, step):
        win = _tri(lw[i:i + n])
        if win:
            best = max(best, len(ct & win) / len(ct))
        if best >= 0.999:
            break
    return round(best, 3)


def candidates(start: float, end: float) -> list[dict]:
    w = _f("OMI_LYRICS_WINDOW_S", 300)
    out, seen = [], set()
    for h in history():
        if h["start"] - w <= end and h.get("last_seen", h["start"]) + w >= start:
            k = (h["title"].lower(), h["artist"].lower())
            if k not in seen:
                seen.add(k)
                out.append(h)
    return out


def match(text: str, start: float, end: float) -> dict | None:
    if len(norm_words(text)) < _f("OMI_LYRICS_MIN_WORDS", 4):
        return None
    thr = _f("OMI_LYRICS_THRESHOLD", 0.6)
    best = None
    for h in candidates(start, end):
        ly = lyrics_for(h)
        s = score(text, ly) if ly else 0.0
        if s >= thr and (best is None or s > best["score"]):
            best = {"title": h["title"], "artist": h["artist"], "album": h.get("album", ""),
                    "player": h["player"], "score": s}
    return best


def tag(text: str, start: float, end: float) -> dict:
    """Hook for transcribe_chunk: {"music": {...}} on a lyric match, else {}. Never raises."""
    from . import metrics
    if _root is None or not text:
        return {}
    try:
        m = match(text, start, end)
    except Exception as e:
        log(f"!!! lyric match failed (stored as speech): {type(e).__name__}: {e}")
        return {}
    if not m:
        return {}
    metrics.inc("omi_lyrics_matched_total")
    log_match(m, text, start)
    log(f"chunk matched lyrics of {m['title']} - {m['artist']} (score {m['score']}, {m['player']})")
    return {"music": m}


def note(m: dict) -> str:
    return f"[music: {m.get('title', '?')} - {m.get('artist', '?')}]"


def mode() -> str:
    return "drop" if os.environ.get("OMI_LYRICS_MODE", "drop").strip().lower() != "tag" else "tag"


def marker(m: dict) -> str:
    return f"[lyrics-match: {m.get('title', '?')} - {m.get('artist', '?')}, score {m.get('score', 0)}]"


def track_tag(m: dict) -> str:
    return f"track:{m.get('title', '?')} - {m.get('artist', '?')}"


def _matches_path() -> Path | None:
    return None if _root is None else _root / "matches.jsonl"


def log_match(m: dict, text: str, start: float) -> None:
    """Review aid: one JSON line per match. Never raises."""
    try:
        rec = {"ts": start, "time": dt.datetime.fromtimestamp(start, dt.timezone.utc).isoformat(),
               "logged_at": time.time(), "title": m.get("title"), "artist": m.get("artist"),
               "player": m.get("player"), "score": m.get("score"), "mode": mode(),
               "text": text[:300]}
        with _lock, open(_matches_path(), "a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception as e:
        log(f"!!! could not log match: {type(e).__name__}: {e}")


def matches(archive: Path, hours: float = 24, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    p = Path(archive) / "lyrics" / "matches.jsonl"
    cut = now - hours * 3600
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("ts", 0) >= cut:
                out.append(r)
    return {"hours": hours, "mode": mode(), "count": len(out), "matches": out}
