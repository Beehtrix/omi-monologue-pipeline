"""Per-wake voice turn telemetry ("Hey Bob ..." -> endpoint -> dispatch -> action -> spoken reply).

One JSON line per wake, keyed by ``turn_id``, appended to
``$OMI_TELEMETRY_DIR/turns-YYYY-MM-DD.jsonl`` (default ``/data/telemetry``; kept
``OMI_TELEMETRY_RETENTION_DAYS`` = 30 days; no audio is stored). Read back with
``GET /v1/voice/turns?limit=N`` or ``kubectl -n omi-ingest exec deploy/omi-ingest -- sh -c 'tail -n 20 /data/telemetry/turns-$(date -u +%F).jsonl'``.

``t`` holds unix epoch **milliseconds** per stage (missing = not reached / not observable):

  wake_phone        phone wake-word detection (``wake_ms`` on the chunk POST, phone clock)
  speech_end_est    estimated end of speech = phone end-of-chunk (``sent_ms``) of the last chunk with text
  chunk_sent        phone sent that chunk (phone clock)
  chunk_recv        server stored that chunk
  asr_start/asr_end whisper on that chunk
  endpoint          responder endpoint fired (command complete)
  dispatch          path chosen (``path``: fast-media | confirmation | agent | suppressed)
  agent_return      agent backend returned (hook accepted for openclaw = no streamed first token)
  action_done       media service call returned / answer or delegation finished
  ack_queued        first filler ("digging"/confirm) queued
  speak_queued      first real reply queued for TTS (for delegated turns = agent done, via omi__speak)
  tts_first_byte    TTS stream opened for that reply
  playback_start/playback_end  phone-reported playback of that reply (``/v1/speak/played``)

Also: ``transcript``, ``intent`` (media command), ``result``, ``errors``, ``timers`` (endpoint / settle
values in effect), ``d_ms`` (delta from the previous present server-clock stage) and ``from_recv_ms``.
Prometheus: ``omi_voice_stage_seconds{stage}`` and ``omi_voice_turn_seconds{until}`` histograms.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

STAGES = ("wake_phone", "speech_end_est", "chunk_sent", "chunk_recv", "asr_start", "asr_end", "endpoint",
          "dispatch", "agent_return", "action_done", "ack_queued", "speak_queued", "tts_first_byte",
          "playback_start", "playback_end")
PHONE = ("wake_phone", "speech_end_est", "chunk_sent")  # phone clock: shown, not in delta histograms
SIDE = ("ack_queued",)  # parallel branch: not a delta anchor
BUCKETS = (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 7.5, 10, 15, 20, 30, 60)
ACK_SOURCES = ("voice-ack", "voice-confirm")
TIMER_ENV = (("OMI_WAKE_QUIET_S", "1.2"), ("OMI_WAKE_ACK_QUIET_S", "1.5"), ("OMI_WAKE_UNFINISHED_S", "3"),
             ("OMI_WAKE_COMPLETE_S", "0.5"), ("OMI_WAKE_GRACE_S", "1.5"),
             ("OMI_WAKE_MAX_S", "10"), ("OMI_WATCH_SETTLE_S", "1"), ("OMI_WATCH_RESCAN_S", "0.25"),
             ("OMI_ANSWER_ACK_S", "1.5"))
PATHS = {"media": "fast-media", "ha": "fast-ha", "ha_done": "fast-ha", "confirmation": "confirmation", "suppressed": "suppressed",
         "answer": "agent", "delegated": "agent", "error": "agent"}

_lock = threading.Lock()
_chunks: dict[str, dict] = {}       # chunk stem -> {device, stage: epoch s, chars}
_open: dict[str, dict] = {}         # device -> open turn
_by_item: dict[str, dict] = {}      # speak item id -> turn (reply)
_hist: dict[tuple[str, str], list] = {}
_pruned = [0.0]


def _dir() -> Path:
    return Path(os.environ.get("OMI_TELEMETRY_DIR", "/data/telemetry"))


def _timeout() -> float:
    return float(os.environ.get("OMI_TURN_TIMEOUT_S", "120"))


def configure(intake: Path | str) -> None:
    """Default the telemetry dir to <intake parent>/telemetry (/data/telemetry in the pod)."""
    os.environ.setdefault("OMI_TELEMETRY_DIR", str(Path(intake).resolve().parent / "telemetry"))


def chunk(stem: str, device: str | None = None, chars: int | None = None, **stages) -> None:
    with _lock:
        c = _chunks.setdefault(stem, {})
        if device:
            c["device"] = device
        if chars is not None:
            c["chars"] = chars
        c.update({k: v for k, v in stages.items() if v})
        if len(_chunks) > 2000:
            for k in list(_chunks)[:1000]:
                _chunks.pop(k, None)

_note: list = []


def note(device: str, key: str, value) -> bool:
    """Append `value` to list field `key` of the open turn (e.g. ledger decisions). -> False if no open turn."""
    with _lock:
        tr = _open.get(device)
        if tr is None:
            return False
        tr.setdefault(key, []).append(value)
        return True


def open_turn(device: str | None = None) -> dict | None:
    """Open turn for `device`, or the most recent open turn when device is None (copy, no timers)."""
    with _lock:
        if device:
            tr = _open.get(device)
        else:
            tr = max(_open.values(), key=lambda t: t["_t"].get("endpoint", 0), default=None)
        return {k: v for k, v in tr.items() if k != "_t"} if tr else None


def start(device: str, wake: dict, t0: float) -> dict:
    flush()
    with _lock:
        if device in _open:
            _finish_locked(_open.pop(device), "superseded")
        wc = _chunks.get(str(wake.get("chunk") or ""), {})
        t_from = wc.get("chunk_recv", t0 - 60)
        mine = sorted((c for c in _chunks.values() if c.get("device") == device
                       and t_from <= c.get("chunk_recv", 0) <= t0), key=lambda c: c.get("chunk_recv", 0))
        wk = (wake.get("wake_ms") or 0) / 1000 or wc.get("wake_phone")
        if wk:  # phone turn: drop chunks of the NEXT wake (2026-12-15 14:27: its pre-roll set chunk_sent)
            mine = [c for c in mine if not c.get("wake_phone") or abs(c["wake_phone"] - wk) <= 1.0]
        spoken = [c for c in mine if c.get("chars", 1) > 0] or mine or [wc]
        last = spoken[-1]
        eous = [c for c in mine if c.get("eou") and c.get("chunk_sent")]
        tr = {"turn_id": uuid.uuid4().hex[:16], "device": device, "chunk": wake.get("chunk"),
              "transcript": wake.get("question"), "chunks": len(mine), "errors": [], "_t": {"endpoint": t0},
              "timers": {k.removeprefix("OMI_").lower(): float(os.environ.get(k, d)) for k, d in TIMER_ENV}}
        for k in ("chunk_sent", "chunk_recv", "asr_start", "asr_end"):
            if k in last:
                tr["_t"][k] = last[k]
        dbg = {**(wake.get("endpoint_debug") or {}), "chunks": len(mine)}
        if eous:  # phone VAD end_of_utterance chunk: the speech end, not when a long chunk arrived
            tr["_t"]["speech_end_est"] = eous[-1]["chunk_sent"]
            dbg["speech_end_src"] = "eou_chunk"
        elif last.get("chunk_sent"):
            tr["_t"]["speech_end_est"] = last["chunk_sent"]
            dbg["speech_end_src"] = "last_chunk"
        if wk and tr["_t"].get("speech_end_est"):
            dbg["speech_end_after_wake_s"] = round(tr["_t"]["speech_end_est"] - wk, 2)
        ws = wake.get("wake_stitch") or {}
        if ws:
            dbg["stitch"] = {k: ws[k] for k in ("from", "skip_s", "audio_s", "ms") if k in ws}
        wakes = [c["wake_phone"] for c in mine + [wc] if c.get("wake_phone")]
        if wakes:
            tr["_t"]["wake_phone"] = min(wakes)
        if wake.get("ledger"):
            tr["ledger"] = wake["ledger"]
        if wake.get("endpoint_reason"):
            tr["endpoint_reason"] = wake["endpoint_reason"]  # fast_intent / silence / max
            dbg.setdefault("reason", wake["endpoint_reason"])
        tr["endpoint_debug"] = dbg  # why the endpoint fired when it did (slow turns self-explain)
        fu = wake.get("followup")
        if fu:
            tr["parent_turn_id"] = fu.get("parent_turn_id")
            tr["conversation_id"] = fu.get("conversation_id") or fu.get("parent_turn_id")
            tr["followup_depth"] = fu.get("depth", 1)
            tr["followup"] = {k: fu[k] for k in ("score", "start_delta_s", "features") if k in fu}
            if fu.get("playback_end"):
                tr["followup"]["accept_after_playback_ms"] = int((t0 - fu["playback_end"]) * 1000)
        else:
            tr["conversation_id"] = tr["turn_id"]
        _open[device] = tr
        return tr


def mark(device: str, stage: str, t: float | None = None) -> None:
    with _lock:
        tr = _open.get(device)
        if tr is not None:
            tr["_t"].setdefault(stage, time.time() if t is None else t)


def annotate(device: str, rec: dict) -> None:
    """Responder's answer record: path, intent, result and errors for the open turn."""
    with _lock:
        tr = _open.get(device)
        if tr is None:
            return
        kind = rec.get("kind")
        tr["kind"], tr["path"] = kind, PATHS.get(kind, kind)
        if rec.get("media_cmd"):
            tr["intent"] = rec["media_cmd"]
        if rec.get("ha_cmd"):
            tr["intent"] = rec["ha_cmd"]
        if rec.get("ha_fallback"):
            tr["fallback_reason"] = rec["ha_fallback"]
        res = {k: rec[k] for k in ("ok", "service", "entity", "entities", "context_id", "spoken", "telegram",
                                   "reason") if k in rec}
        if res:
            tr["result"] = res
        if rec.get("error"):
            tr["errors"].append(str(rec["error"])[:200])
        if kind == "suppressed":
            _finish_locked(_open.pop(device), "suppressed")


def error(device: str, msg: str) -> None:
    with _lock:
        if device in _open:
            _open[device]["errors"].append(str(msg)[:200])


def on_speak(device: str, item: dict) -> None:
    with _lock:
        tr = _open.get(device)
        if tr is None:
            return
        q = (item.get("queued_at") or time.time())
        if (item.get("source") or "") in ACK_SOURCES:
            tr["_t"].setdefault("ack_queued", q)
        elif "speak_queued" not in tr["_t"]:
            tr["_t"]["speak_queued"] = q
            tr["speak_id"], tr["speak_source"] = item.get("id"), item.get("source")
            _by_item[str(item.get("id"))] = tr
            _note.append((device, tr["turn_id"], item.get("text") or "", item.get("source") or ""))
    while _note:
        from . import followup
        followup.note_reply(*_note.pop())


def on_tts(item_id: str) -> None:
    with _lock:
        tr = _by_item.get(str(item_id))
        if tr is not None:
            tr["_t"].setdefault("tts_first_byte", time.time())


def on_played(item_id: str, start: float | None, end: float | None) -> dict | None:
    """Returns the follow-up window state when this reply opened one (phone buzzes on it)."""
    tr = _played(item_id, start, end)
    if tr is None:
        return None
    from . import followup
    return followup.on_played(tr)


def on_expired(item: dict, age: float) -> None:
    """Reply dropped unplayed (phone offline past its TTL): close the turn as speech_expired now
    instead of waiting for the turn timeout."""
    with _lock:
        tr = _by_item.pop(str(item.get("id")), None)
        if tr is None:
            return
        tr["speech_expired"] = {"source": item.get("source"), "age_s": age}
        if _open.get(tr["device"]) is tr:
            _open.pop(tr["device"])
        if "closed" not in tr:
            _finish_locked(tr, "speech_expired")


def _played(item_id: str, start: float | None, end: float | None) -> dict | None:
    with _lock:
        tr = _by_item.pop(str(item_id), None)
        if tr is None:
            return None
        if start:
            tr["_t"]["playback_start"] = start
        if end:
            tr["_t"]["playback_end"] = end
        if _open.get(tr["device"]) is tr:
            _open.pop(tr["device"])
        if "closed" not in tr:
            _finish_locked(tr, "played")
        return tr


def end(device: str, reason: str) -> None:
    with _lock:
        if device in _open:
            _finish_locked(_open.pop(device), reason)


def flush(now: float | None = None) -> None:
    now = time.time() if now is None else now
    with _lock:
        for dev, tr in list(_open.items()):
            if now - tr["_t"].get("endpoint", now) > _timeout():
                _finish_locked(_open.pop(dev), "timeout")
        for k, tr in list(_by_item.items()):
            if "closed" in tr:
                _by_item.pop(k, None)
    if now - _pruned[0] > 3600:
        _pruned[0] = now
        prune(now)
        from . import ledger
        ledger.prune(now)


def prune(now: float | None = None) -> list[str]:
    """Delete turns-*.jsonl older than OMI_TELEMETRY_RETENTION_DAYS (30)."""
    now = time.time() if now is None else now
    keep = float(os.environ.get("OMI_TELEMETRY_RETENTION_DAYS", "30")) * 86400
    out = []
    if keep <= 0 or not _dir().is_dir():
        return out
    for f in list(_dir().glob("turns-*.jsonl")) + list(_trace_dir().glob("phone-*.jsonl")):
        try:
            day = datetime.strptime(f.stem.split("-", 1)[1], "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
        if now - (day + 86400) > keep:
            f.unlink(missing_ok=True)
            out.append(f.name)
    return out


def _observe(metric: str, label: str, v: float) -> None:
    h = _hist.setdefault((metric, label), [0] * (len(BUCKETS) + 2))
    for i, b in enumerate(BUCKETS):
        if v <= b:
            h[i] += 1
    h[-2] += v
    h[-1] += 1


def _finish_locked(tr: dict, reason: str) -> dict:
    tr["closed"] = reason
    ts = tr.pop("_t")
    tr["t"] = {s: int(round(ts[s] * 1000)) for s in STAGES if isinstance(ts.get(s), (int, float))}
    d, prev = {}, None
    for s in tr["t"]:
        if s in PHONE:
            continue
        if prev is not None:
            d[s] = tr["t"][s] - tr["t"][prev]
            _observe("omi_voice_stage_seconds", s, max(d[s], 0) / 1000)
        if s not in SIDE:
            prev = s
    tr["d_ms"] = d
    tr["where_ms"] = where(tr["t"])
    for k, v in tr["where_ms"].items():
        _observe("omi_voice_where_seconds", k, max(v, 0) / 1000)
    anchor = tr["t"].get("chunk_recv") or tr["t"].get("endpoint")
    tr["from_recv_ms"] = {}
    for s in ("endpoint", "dispatch", "action_done", "ack_queued", "speak_queued", "tts_first_byte",
              "playback_start", "playback_end"):
        if anchor and s in tr["t"]:
            tr["from_recv_ms"][s] = tr["t"][s] - anchor
            _observe("omi_voice_turn_seconds", s, max(tr["from_recv_ms"][s], 0) / 1000)
    tr["t"]["closed"] = int(time.time() * 1000)
    try:
        _dir().mkdir(parents=True, exist_ok=True)
        day = datetime.fromtimestamp(tr["t"].get("endpoint", time.time() * 1000) / 1000, timezone.utc)
        with (_dir() / f"turns-{day:%Y-%m-%d}.jsonl").open("a") as f:
            f.write(json.dumps(tr, default=str) + "\n")
    except OSError:
        pass
    return tr


# "where did the time go": wake -> reply, by phase. Phone-clock stamps (wake_phone, chunk_sent) vs
# server stamps can skew by the phone clock offset; phone_capture is phone-only so it is exact.
WHERE = (("phone_capture", "wake_phone", "chunk_sent"),   # phone waited for VAD gap / chunk to close
         ("upload", "chunk_sent", "chunk_recv"),          # network + spool (cross-clock)
         ("asr_queue", "chunk_recv", "asr_start"),
         ("asr", "asr_start", "asr_end"),
         ("endpoint_wait", "asr_end", "endpoint"),        # server waiting for silence / max cap
         ("dispatch", "endpoint", "dispatch"),
         ("agent", "dispatch", "agent_return"),
         ("action", "dispatch", "action_done"),
         ("tts", "speak_queued", "tts_first_byte"),
         ("to_playback", "tts_first_byte", "playback_start"),
         ("playback", "playback_start", "playback_end"),
         ("total", "wake_phone", "playback_start"))


def where(t: dict) -> dict:
    return {k: t[b] - t[a] for k, a, b in WHERE if isinstance(t.get(a), (int, float)) and isinstance(t.get(b), (int, float))}


def _trace_dir() -> Path:
    return _dir() / "diag"  # /data/telemetry/diag


def phone_trace(device: str, rec: dict) -> dict:
    """Store one phone-side per-turn trace (from POST /v1/bridge-log?kind=trace) next to the turn
    telemetry, as phone-YYYY-MM-DD.jsonl (pruned with the turns files). Joined to server turns by
    turn_id, else by the phone wake time (wake_phone within 3 s) in recent()."""
    rec = {**rec, "device": device, "received": int(time.time() * 1000)}
    day = datetime.fromtimestamp((rec.get("wake_ms") or rec["received"]) / 1000, timezone.utc)
    try:
        _trace_dir().mkdir(parents=True, exist_ok=True)
        with (_trace_dir() / f"phone-{day:%Y-%m-%d}.jsonl").open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
    except OSError:
        pass
    return rec


def _traces(days: list[str]) -> list[dict]:
    out = []
    for d in days:
        f = _trace_dir() / f"phone-{d}.jsonl"
        if f.is_file():
            for x in f.read_text().splitlines():
                try:
                    out.append(json.loads(x))
                except ValueError:
                    pass
    return out


def join_traces(rows: list[dict]) -> list[dict]:
    days = sorted({p.name[6:16] for p in _trace_dir().glob("phone-*.jsonl")}) if _trace_dir().is_dir() else []
    tr = _traces(days[-3:])
    if not tr:
        return rows
    for r in rows:
        wp = (r.get("t") or {}).get("wake_phone")
        for x in tr:
            if (x.get("turn_id") and x["turn_id"] == r.get("turn_id")) or (
                    wp and x.get("wake_ms") and x.get("device") == r.get("device") and abs(x["wake_ms"] - wp) <= 3000):
                r["phone"] = x
                break
    return rows


def render() -> list[str]:
    out: list[str] = []
    with _lock:
        hist = {k: list(v) for k, v in _hist.items()}
    for metric, help_, lab in (
            ("omi_voice_stage_seconds", "Voice turn: seconds from the previous stage to this stage", "stage"),
            ("omi_voice_turn_seconds", "Voice turn: seconds from the command's last speech chunk arriving", "until"),
            ("omi_voice_where_seconds", "Voice turn: seconds spent per phase, wake to reply", "phase")):
        out += [f"# HELP {metric} {help_}", f"# TYPE {metric} histogram"]
        for (m, label), h in sorted(hist.items()):
            if m != metric:
                continue
            for i, b in enumerate(BUCKETS):
                out.append(f'{m}_bucket{{{lab}="{label}",le="{b}"}} {h[i]}')
            out.append(f'{m}_bucket{{{lab}="{label}",le="+Inf"}} {h[-1]}')
            out.append(f'{m}_sum{{{lab}="{label}"}} {round(h[-2], 3)}')
            out.append(f'{m}_count{{{lab}="{label}"}} {h[-1]}')
    return out


def recent(limit: int = 50) -> list[dict]:
    files = sorted(_dir().glob("turns-*.jsonl")) if _dir().is_dir() else []
    rows: list[dict] = []
    for f in reversed(files):
        rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] + rows
        if len(rows) >= limit:
            break
    return join_traces(rows[-limit:])


def reset() -> None:  # tests
    with _lock:
        _chunks.clear()
        _open.clear()
        _by_item.clear()
        _hist.clear()
