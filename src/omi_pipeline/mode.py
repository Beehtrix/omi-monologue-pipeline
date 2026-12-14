"""Bob's communication mode: ONE shared state for every speech path (voice_modes task, 2026-11-30).

Modes (registry ``MODES``; add a new mode by adding an entry, e.g. a future "brief"):
  normal  (default) voice in -> voice out, plus the Telegram record.
  silent  Bob never speaks: every speak.enqueue() is dropped (fast-ack digging lines, answers, media
          confirmations, follow-up prompts, "Queued for your OK" lines, Test voice). Answers go to text
          (Telegram), actions still run, the pendant wake buzz stays the only "heard you" signal. The
          conversation follow-up window stays CLOSED (``followup_allowed()`` is False): a follow-up must
          start with "Hey Bob" again or be typed in Telegram.

State: ``$OMI_INTAKE_DIR/mode.json`` (on /data, survives restarts and is shared by pods on the PVC):
``{"mode", "until", "set_at", "source", "version"}``. ``until`` (epoch s) reverts to normal on the first
read after it passes and posts a Telegram note. The phone app's "Voice replies" toggle IS this state
(single source of truth): the app POSTs /v1/mode when the toggle changes and reads it back from
GET /v1/mode or the ``X-Omi-Mode`` header on every /v1/speak/next poll.

Every change is confirmed in Telegram only (never spoken) and logged to the shared input ledger file
(``$OMI_TELEMETRY_DIR/ledger-YYYY-MM-DD.jsonl``, source ``mode``) plus ``mode-changes.jsonl``.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

MODES = {
    "normal": {"speak": True, "followup": True, "surfaces": ["telegram"], "label": "normal (voice + Telegram)"},
    "silent": {"speak": False, "followup": False, "surfaces": ["telegram"], "label": "silent (text only, no voice)"},
}
DEFAULT = "normal"
_lock = threading.Lock()


def _path() -> Path:
    return Path(os.environ.get("OMI_INTAKE_DIR", "/data/intake")) / "mode.json"


def _read() -> dict:
    try:
        d = json.loads(_path().read_text())
        if d.get("mode") in MODES:
            return d
    except (OSError, ValueError):
        pass
    return {"mode": DEFAULT, "until": None, "set_at": 0, "source": "default", "version": 0}


def _write(d: dict) -> None:
    p = _path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, p)


def _log_change(d: dict, prev: str, reason: str) -> None:
    ev = {"ts": time.time(), "event_id": uuid.uuid4().hex[:12], "source": "mode", "device": d.get("device"),
          "text": f"mode {prev} -> {d['mode']}", "act": True, "reason": reason, "mode": d["mode"],
          "prev_mode": prev, "until": d.get("until"), "set_by": d.get("source")}
    try:
        from . import ledger
        ledger._write(ev)  # shared input ledger (telemetry ledger-YYYY-MM-DD.jsonl)
    except Exception:
        pass
    for f in (Path(os.environ.get("OMI_INTAKE_DIR", "/data/intake")) / "mode-changes.jsonl",):
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open("a") as fh:
                fh.write(json.dumps(ev) + "\n")
        except OSError:
            pass


def _notify(text: str) -> bool:
    from . import voiceguard
    return voiceguard.telegram_send(text)


def state(now: float | None = None) -> dict:
    """Current mode dict; reverts an expired timed mode to normal (with a Telegram note)."""
    now = now or time.time()
    with _lock:
        d = _read()
        if d.get("until") and now >= float(d["until"]) and d["mode"] != DEFAULT:
            prev = d["mode"]
            d = {"mode": DEFAULT, "until": None, "set_at": now, "source": "timer",
                 "version": int(d.get("version", 0)) + 1, "surfaces_off": d.get("surfaces_off") or []}
            _write(d)
            _log_change(d, prev, "expired")
            _notify(f"🔈 {prev.capitalize()} mode ended, back to normal (I'll talk again).")
    return {**d, "surfaces_off": d.get("surfaces_off") or [], "speak": MODES[d["mode"]]["speak"],
            "followup": MODES[d["mode"]]["followup"]}


def current() -> str:
    return state()["mode"]


def speech_allowed() -> bool:
    return state()["speak"]


def followup_allowed() -> bool:
    return state()["followup"]


def describe(d: dict | None = None) -> str:
    d = d or state()
    s = MODES[d["mode"]]["label"]
    if d.get("until"):
        s += " until " + datetime.fromtimestamp(float(d["until"])).strftime("%H:%M")
    return s


def set_mode(mode: str, until: float | None = None, source: str = "api", device: str | None = None,
             notify: bool = True) -> dict:
    mode = (mode or "").strip().lower()
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; one of {', '.join(MODES)}")
    now = time.time()
    if until is not None and float(until) <= now:
        raise ValueError("until is in the past")
    with _lock:
        old = _read()
        d = {"mode": mode, "until": float(until) if until and mode != DEFAULT else None, "set_at": now,
             "source": source, "device": device, "version": int(old.get("version", 0)) + 1,
             "surfaces_off": old.get("surfaces_off") or []}
        changed = old["mode"] != mode or old.get("until") != d["until"]
        if changed:
            _write(d)
            _log_change(d, old["mode"], f"set:{source}")
        else:
            d = old
    if notify:
        verb = "Now in" if changed else "Already in"
        _notify(f"{'🔇' if mode == 'silent' else '🔈'} {verb} {describe(d)} mode (set via {source}).")
    return {**state(), "changed": changed}


# ------------------------------------------------------------------ command parsing
_SILENT = r"(?:silent|quiet|mute|text[- ]only|no[- ]voice)(?: mode)?|go (?:quiet|silent)|be quiet|text only"
_NORMAL = (r"(?:normal|voice|talk(?:ing)?)(?: mode)?|back to normal|(?:you )?can talk again|"
           r"(?:un ?mute|speak again|talk again|voice on)")
_QUERY = re.compile(r"\b(?:what|which)(?:'s| is)? ?(?:mode|communication mode)\b|\bwhat mode are you\b"
                    r"|\bare you (?:in )?(?:silent|quiet|normal)(?: mode)?\b")
_PREFIX = re.compile(r"^(?:/mode\b|(?:hey |hi |ok |okay )?bob\b[, ]*|please |switch (?:to )?|go to |set (?:mode )?(?:to )?|go ahead and |i want(?:ed)? you to |i need you to |can you |could you )+")
_WORDNUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10, "fifteen": 15,
            "twenty": 20, "thirty": 30, "forty five": 45, "half an": 0.5, "half a": 0.5}


def _norm(text: str) -> str:
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9:/' -]+", " ", t)
    return " ".join(t.split())


def parse_until(s: str, now: datetime | None = None) -> float | None:
    """'for an hour' / 'for 20 minutes' / 'until 9am' / 'until 21:30' -> epoch seconds (None if absent)."""
    now = now or datetime.now()
    m = re.search(r"\bfor (\d+|half an|half a|an|a|one|two|three|four|five|ten|fifteen|twenty|thirty|"
                  r"forty five) ?(hours?|hrs?|h|minutes?|mins?|m)\b", s)
    if m:
        n = float(m.group(1)) if m.group(1).isdigit() else _WORDNUM[m.group(1)]
        sec = n * (3600 if m.group(2).startswith("h") else 60)
        return (now + timedelta(seconds=sec)).timestamp()
    m = re.search(r"\b(?:until|till|til) (\d{1,2})(?::(\d2))?(?:[ ]?(am|pm|a m|p m))?\b".replace("\\d2", "\\d{2}"), s)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").replace(" ", "")
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        if h > 23 or mi > 59:
            return None
        t = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if t <= now:
            t += timedelta(days=1)
        return t.timestamp()
    if re.search(r"\buntil (?:the )?morning\b", s):
        t = now.replace(hour=8, minute=0, second=0, microsecond=0)
        return (t if t > now else t + timedelta(days=1)).timestamp()
    return None


def parse(text: str, now: datetime | None = None) -> dict | None:
    """Mode command in a voice/text utterance -> {"action": "set", mode, until} | {"action": "query"} | None.

    Only short, command-shaped utterances match (<= 10 words after the wake/prefix), so a question that
    merely mentions "quiet" ("is the loft quiet?") never flips the mode."""
    t = _norm(text)
    if not t:
        return None
    if _QUERY.search(t) and len(t.split()) <= 10:
        return {"action": "query"}
    body = _PREFIX.sub("", t).strip(" ,.")
    body = re.sub(r"\b(?:please|now|thanks|thank you)\b", "", body)
    body = " ".join(body.split())
    if not body and t.startswith("/mode"):
        return {"action": "query"}
    if not body or len(body.split()) > 10:
        return None
    until = parse_until(body, now)
    core = re.sub(r"\b(?:for|until|till|til) .*$", "", body).strip()
    if text.strip().lower().startswith("/mode"):
        core = core or "query"
        if core == "query" or core in ("status", "?"):
            return {"action": "query"}
        if core in MODES:
            return {"action": "set", "mode": core, "until": until}
        return {"action": "error", "error": f"unknown mode {core!r}; use /mode {'|'.join(MODES)}"}
    m = re.fullmatch(r"(?:turn|switch|flip|put) (on|off) (?:the )?(silent|quiet|text[- ]only|voice|normal)(?: mode)?"
                     r"|(?:turn|switch) (?:the )?(silent|quiet|voice|normal)(?: mode)? (on|off)"
                     r"|(disable|exit|leave|stop|end|cancel|enable|enter|start) (?:the )?(silent|quiet|text[- ]only)(?: mode)?", core)
    if m:  # "turn off silent mode" must mean normal (it used to fuzzy-match to silent)
        g = [x for x in m.groups() if x]
        onoff = next(x for x in g if x in ("on", "off", "disable", "exit", "leave", "stop", "end", "cancel",
                                           "enable", "enter", "start"))
        on = onoff in ("on", "enable", "enter", "start")
        silent_word = any(x in ("silent", "quiet", "text only", "text-only") for x in g)
        if on == silent_word:
            return {"action": "set", "mode": "silent", "until": until}
        return {"action": "set", "mode": "normal", "until": None}
    if re.fullmatch(_SILENT, core):
        return {"action": "set", "mode": "silent", "until": until}
    if re.fullmatch(_NORMAL, core):
        return {"action": "set", "mode": "normal", "until": None}
    fz = _fuzzy(core)
    if fz:
        return {"action": "set", "mode": fz, "until": until if fz == "silent" else None}
    return None


# Whisper mangles the short spoken command ("Haunt mode Silence.", "Excellent mode."). Bias toward
# acting: a wrong switch is cheap (confirmed in Telegram), a missed one is the bug.
_SILENT_WORDS = {"silent", "silence", "silently", "quiet", "quite", "mute", "shush", "hush", "shh", "sh",
                 "excellent", "haunt", "silan", "silant", "salient", "silence's", "client", "siren",
                 "silens", "cylon", "island", "violent", "silo", "sighlent", "psilent", "slient", "quiet's"}
_NORMAL_WORDS = {"normal", "normally", "formal", "nominal", "voice", "talk", "talking", "loud", "speak",
                 "norman", "normo", "abnormal"}
_MODE_WORDS = {"mode", "modes", "mod", "mold", "moad", "mo", "moe", "load", "road", "code", "node"}


def _close(w: str, target: str) -> bool:
    if abs(len(w) - len(target)) > 2 or len(w) < 4:
        return False
    a, b = w, target
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] <= (1 if len(target) <= 5 else 2)


def _fuzzy(core: str) -> str | None:
    words = [w.strip("'") for w in core.split()]
    if not words or len(words) > 6:
        return None
    has_mode = any(w in _MODE_WORDS for w in words)
    sil = any(w in _SILENT_WORDS or _close(w, "silent") or _close(w, "silence") for w in words) \
        or "text only" in core
    nor = any(w in _NORMAL_WORDS or _close(w, "normal") for w in words) or "back to normal" in core
    if sil == nor:
        return None
    # bare "silence"/"shush" (<= 2 words) counts; otherwise it must mention a mode
    bare = {"silence", "shush", "hush", "shh", "quiet", "mute"}
    if not has_mode and not (len(words) <= 2 and any(w in bare for w in words)):
        return None
    return "silent" if sil else "normal"


def handle_command(text: str, source: str, device: str | None = None) -> dict | None:
    """Apply a parsed command. Confirmation goes to Telegram only (never spoken). None = not a command."""
    from . import surfaces
    try:
        sc = surfaces.handle_command(text, source)
    except ValueError as e:
        _notify(f"⚠️ {e}")
        return {"action": "error", "error": str(e)}
    if sc:
        return {"action": "surface", **sc}
    c = parse(text)
    if not c:
        return None
    if c["action"] == "query":
        d = state()
        off = d.get("surfaces_off") or []
        _notify(f"ℹ️ I'm in {describe(d)} mode." + (f" Surfaces off: {', '.join(off)}." if off else ""))
        return {"action": "query", **d}
    if c["action"] == "error":
        _notify(f"⚠️ {c['error']}")
        return c
    return {"action": "set", **set_mode(c["mode"], c.get("until"), source=source, device=device)}
