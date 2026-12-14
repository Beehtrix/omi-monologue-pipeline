"""Intake-folder watcher (replaces the #3 polling stub).

Semantics:
- Picks up audio files (AUDIO_EXT) in the intake dir; ignores `*.part` and dotfiles.
- A file is "ready" once its size+mtime are unchanged across two scans and it is
  older than `settle` seconds (receiver writes .part then renames, phone uploads may not).
- State lives in `<intake>/.omi-state.json`: {name: {status, attempts, size, mtime, ...}}.
  Successful files are never reprocessed; failures retry with backoff up to `max_attempts`.
- Uses inotify via `watchdog` when installed (uv sync --extra watch) to wake immediately;
  otherwise polls every `interval` seconds. Either way the scan logic is identical.
- Never deletes or moves audio itself; the optional `tick` hook (retention.Periodic,
  7-day raw-audio retention, #4) runs after each scan and may delete published audio.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import urllib.error
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
TURN_SUFFIX = ".turn"  # wake-turn sidecar written by ingest.store (same constant there)

# Priority lane (#96): ingest.store calls note_turn() for every wake-turn/eou chunk. The scan loop
# drains this queue before EVERY ambient file (not only at scan start: a 06:58 turn waited 294 s
# behind a ~940-file backlog), and holds ambient work while a voice turn is active.
_turn_lock = threading.Lock()
_turn_queue: list[str] = []
_turn_event = threading.Event()
_last_turn = float("-inf")  # time.monotonic() of the newest turn chunk


def note_turn(name: str) -> None:
    global _last_turn
    with _turn_lock:
        _turn_queue.append(name)
        _last_turn = time.monotonic()
    _turn_event.set()


def turn_active() -> bool:
    """A voice turn is in progress: a turn chunk landed in the last OMI_TURN_ACTIVE_S (4 s)."""
    return time.monotonic() - _last_turn < float(os.environ.get("OMI_TURN_ACTIVE_S", "4"))


def _take_turns() -> list[str]:
    with _turn_lock:
        out = list(dict.fromkeys(_turn_queue))
        _turn_queue.clear()
        _turn_event.clear()
    return out

AUDIO_EXT = {".m4a", ".mp3", ".wav", ".opus", ".ogg", ".webm", ".flac"}
STATE_NAME = ".omi-state.json"
STATE_LOCK = threading.Lock()  # watcher scan and the background tick (retention) both rewrite the state


def write_state(p: Path, state: dict) -> None:
    """Atomic state write with a per-writer tmp name (pod + thread), so concurrent writers in this
    process (background tick) or another pod sharing the PVC never rename each other's tmp away."""
    tmp = p.with_name(f"{p.name}.{socket.gethostname()}.{os.getpid()}.{threading.get_ident()}.tmp")
    with STATE_LOCK:
        # compact: 28k entries took 2.3 s to dump with indent/sort_keys (0.28 s compact)
        tmp.write_text(json.dumps(state, separators=(",", ":")))
        tmp.replace(p)


def is_transient(e: BaseException) -> bool:
    """Network-ish failures (speaches on the GPU host down, DNS, timeouts, 5xx/429) -> retry later."""
    if isinstance(e, urllib.error.HTTPError):
        return e.code >= 500 or e.code in (408, 429)
    if isinstance(e, (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout, socket.gaierror)):
        return True
    cause = e.__cause__ or e.__context__
    return cause is not None and cause is not e and is_transient(cause)


def _count(name: str) -> None:
    from . import metrics
    metrics.inc(name)


def log(m: str) -> None:
    print(f"[omi-watch] {m}", file=sys.stderr, flush=True)


DONE = ("published", "dry-run", "transcribed", "held")


@dataclass
class Watcher:
    folder: Path
    handler: Callable[[Path], dict]
    settle: float = 10.0
    max_attempts: int = 3
    backoff: float = 300.0
    defer: float = 120.0   # wait after a transient failure; does not use up attempts
    now: Callable[[], float] = time.time
    tick: Callable[[], object] | None = None   # called after each scan (retention)
    async_save: bool = False  # write state on a background thread (serve mode)
    atomic: bool = False   # writer renames complete files into place (ingest): first sight is final
    state: dict = field(default_factory=dict)
    _seen: dict = field(default_factory=dict)
    _turn_names: set = field(default_factory=set)

    def __post_init__(self):
        self.folder = Path(self.folder)
        p = self.folder / STATE_NAME
        if p.exists():
            self.state = json.loads(p.read_text())

    def save(self) -> None:
        if not self.async_save:
            write_state(self.folder / STATE_NAME, self.state)
            return
        # off the scan thread: a sync save of the 5 MB state per chunk delayed the next voice chunk's STT
        self._save_ev = getattr(self, "_save_ev", None) or threading.Event()
        self._save_ev.set()
        th = getattr(self, "_save_thread", None)
        if th is None or not th.is_alive():
            self._save_thread = threading.Thread(target=self._saver, daemon=True, name="omi-state-save")
            self._save_thread.start()

    def _saver(self) -> None:
        while self._save_ev.wait(5):
            th = getattr(self, "_tick_thread", None)
            if (th is not None and th.is_alive()) or getattr(self, "_tick_reload", False):
                # retention may be rewriting the state file; save after the scan thread reloads it
                time.sleep(0.5)
                continue
            self._save_ev.clear()
            try:
                snap = {k: dict(v) for k, v in list(self.state.items())}
                write_state(self.folder / STATE_NAME, snap)
            except Exception as e:
                log(f"state save failed: {type(e).__name__}: {e}")

    def flush(self) -> None:
        if self.async_save:
            write_state(self.folder / STATE_NAME, {k: dict(v) for k, v in list(self.state.items())})

    def candidates(self) -> list[Path]:
        # os.scandir: d_type from readdir, no per-file stat. intake on NFS holds ~28k chunks;
        # iterdir()+is_file() stat'ed every one (1-6 s per scan, twice per new chunk) and held fresh
        # voice chunks 13-18 s before STT.
        with os.scandir(self.folder) as it:
            names, turn = [], set()
            for e in it:
                if e.name.endswith(TURN_SUFFIX):
                    turn.add(e.name[:-len(TURN_SUFFIX)])
                elif (not e.name.startswith(".") and os.path.splitext(e.name)[1].lower() in AUDIO_EXT
                      and e.is_file()):
                    names.append(e.name)
        # Wake-turn chunks (ingest wrote <audio>.turn: wake_ms/eou upload) go first: serial STT
        # queued them behind ambient 10 s chunks (+15-25 s voice latency, 2026-12-09). Ambient
        # chunks still follow in name order on the same scan.
        self._turn_names = turn
        return [self.folder / n for n in sorted(names, key=lambda n: (n not in turn, n))]

    def ready(self, f: Path) -> bool:
        st = f.stat()
        sig = (st.st_size, st.st_mtime)
        prev = self._seen.get(f.name)
        self._seen[f.name] = sig
        if st.st_size == 0:
            return False
        if self.atomic and self.settle <= 0 and prev is None:
            # ingest writes .part then renames: a visible file is complete; don't wait a second scan
            return True
        if prev != sig:
            return False
        # age since the file appeared (ctime: rename/utime in ingest), not mtime: mtime is the phone's
        # recording *start*, so settling on it held every chunk ~settle s after arrival (voice latency).
        return self.now() - max(st.st_ctime, st.st_mtime) >= self.settle

    def due(self, name: str) -> bool:
        s = self.state.get(name)
        if not s:
            return True
        if s["status"] in ("published", "dry-run", "transcribed", "held"):
            return False
        if s["status"] == "deferred":
            return self.now() - s.get("last", 0) >= self.defer
        if s.get("attempts", 0) >= self.max_attempts:
            return False
        return self.now() - s.get("last", 0) >= self.backoff * s.get("attempts", 1)

    def scan(self) -> list[str]:
        processed: list[str] = []
        cands = self.candidates()
        turn_names = set()
        for f in cands:
            if f.name in self._turn_names:
                turn_names.add(f.name)
        for f in cands:
            if f.name not in turn_names:
                # ambient file: voice turn chunks that arrived meanwhile go first (#96)
                self._priority(processed)
            if f.name in processed:
                continue
            self._process(f, processed)
        self._priority(processed)
        return processed

    def _priority(self, processed: list[str]) -> None:
        """Run queued turn chunks now; while a voice turn is active, hold ambient work (bounded by
        OMI_TURN_PAUSE_MAX_S, 15 s) so its STT never waits behind a 2.7 s ambient file."""
        deadline = None
        while True:
            for n in _take_turns():
                f = self.folder / n
                if n not in processed and f.exists():
                    self._process(f, processed)
            if not turn_active():
                return
            now = time.monotonic()
            if deadline is None:
                deadline = now + float(os.environ.get("OMI_TURN_PAUSE_MAX_S", "15"))
            if now >= deadline:
                return
            _turn_event.wait(min(0.25, deadline - now))

    def _process(self, f: Path, processed: list[str]) -> None:
        if f.name in self.state and self.state[f.name].get("status") in DONE:
            return
        if not f.exists() or not self.due(f.name) or not self.ready(f):
            return
        s = self.state.get(f.name, {"attempts": 0})
        s.update(last=self.now(), size=f.stat().st_size)
        try:
            r = self.handler(f)
            s.update(status=r.get("status", "unknown"), wiki=r.get("wiki_url") or r.get("wiki_path"))
            s.pop("error", None)
            log(f"{f.name}: {s['status']}")
            _count("omi_segments_transcribed_total")
            if s["status"] == "published":
                _count("omi_segments_published_total")
        except Exception as e:  # keep watching
            if is_transient(e):
                s.update(status="deferred", error=str(e)[:500], deferrals=s.get("deferrals", 0) + 1)
                _count("omi_segments_deferred_total")
                log(f"{f.name} deferred (transient: {e}); retry in {self.defer:.0f}s")
            else:
                s.update(status="failed", error=str(e)[:500], attempts=s.get("attempts", 0) + 1)
                _count("omi_segments_failed_total")
                log(f"{f.name} failed (attempt {s['attempts']}/{self.max_attempts}): {e}")
        self.state[f.name] = s
        self.save()
        processed.append(f.name)

    def run(self, interval: float = 30, once: bool = False) -> None:
        wake = threading.Event()
        stop = threading.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, lambda *_: (stop.set(), wake.set()))
            except ValueError:  # not main thread
                pass
        observer = _inotify(self.folder, wake) if not once else None
        log(f"watching {self.folder} ({'inotify' if observer else 'polling'}, interval {interval}s)")
        try:
            while not stop.is_set():
                self.scan()
                self._tick()
                if once:
                    # second pass so stable files get processed in one invocation
                    time.sleep(min(1.0, self.settle))
                    self.scan()
                    return
                # 1s re-scan while files are pending: stability check needs a 2nd look (low STT lag)
                wake.wait(interval if not self._pending() else min(interval, float(os.environ.get("OMI_WATCH_RESCAN_S", "0.25"))))
                wake.clear()
        finally:
            if observer:
                observer.stop()
            self.flush()

    def _tick(self) -> None:
        """Run closer/memory/retention off the scan thread. They walk the whole archive (seconds at
        20k+ files); inline they held new chunks 3-8 s before STT (voice latency). Throttled to one
        run per OMI_TICK_MIN_S (15 s); a run never overlaps the previous one."""
        if self.tick is None:
            return
        if getattr(self, "_tick_reload", False):
            self._tick_reload = False
            self._reload_state()
        th = getattr(self, "_tick_thread", None)
        if th is not None and th.is_alive():
            return
        gap = float(os.environ.get("OMI_TICK_MIN_S", "15"))
        if gap and time.monotonic() - getattr(self, "_last_tick", float("-inf")) < gap:
            return
        self._last_tick = time.monotonic()

        def run():
            try:
                if self.tick():  # retention may have updated the state file
                    self._tick_reload = True
            except Exception as e:  # never kill the watcher
                log(f"tick failed: {type(e).__name__}: {e}")
        if os.environ.get("OMI_TICK_INLINE") == "1":
            run()
            if self._tick_reload:
                self._tick_reload = False
                self._reload_state()
            return
        self._tick_thread = threading.Thread(target=run, daemon=True, name="omi-tick")
        self._tick_thread.start()

    def _reload_state(self) -> None:
        """Take retention's state file, keeping entries this loop added for files still present."""
        p = self.folder / STATE_NAME
        if not p.exists():
            return
        disk = json.loads(p.read_text())
        for k, v in self.state.items():
            if k not in disk and (self.folder / k).exists():
                disk[k] = v
        self.state = disk

    def _pending(self) -> bool:
        return any(f.name not in self.state for f in self.candidates())

    def stats(self) -> dict:
        out: dict = {}
        for s in self.state.values():
            out[s.get("status", "?")] = out.get(s.get("status", "?"), 0) + 1
        return out


_WAKE_EVENTS = ("created", "moved", "modified", "closed")


def wakes_watcher(event) -> bool:
    """Only audio arrivals should wake the scan loop. Every wake costs two scandirs of the ~29k-entry
    NFS intake (~0.4 s CPU). Waking on any event let read-only opens of mode.json,
    speak-playback.jsonl and the state/settings files (~3/s from other threads) pin the main
    thread at ~60% of a core (2026-12-07)."""
    if getattr(event, "is_directory", False) or event.event_type not in _WAKE_EVENTS:
        return False
    path = getattr(event, "dest_path", "") or event.src_path
    name = os.path.basename(os.fsdecode(path))
    return not name.startswith(".") and os.path.splitext(name)[1].lower() in AUDIO_EXT


def _inotify(folder: Path, wake: threading.Event):
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError:
        return None

    class H(FileSystemEventHandler):
        def on_any_event(self, event):
            if wakes_watcher(event):
                wake.set()

    obs = Observer()
    obs.schedule(H(), str(folder), recursive=False)
    obs.start()
    return obs
