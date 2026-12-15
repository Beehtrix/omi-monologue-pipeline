"""HTTP ingest endpoint for ESP32-S3 BLE bridges (and anything else that has audio).

Runs in the same container as the watcher (`omi-pipeline serve`). Bridges POST either
finished files or raw Opus frames; everything lands in the intake dir as `<name>.part`
then is atomically renamed, so the watcher only sees complete files.

Endpoints (all POST bodies raw, `Authorization: Bearer $OMI_INGEST_TOKEN` if set):
  GET  /healthz                         -> 200 "ok"
  GET  /metrics                         -> Prometheus text format (no auth; counts only)
  GET  /v1/transcripts/recent?minutes=15[&device=D]  recent chunk transcripts + latest Hey Bob question (recent.py)
  POST /v1/speak, /v1/speak/test, /v1/speak/played; GET /v1/speak/next, /v1/speak/audio  (speak.py)
  GET/POST /v1/mode, POST /v1/mode/command, POST /v1/surface  (mode.py / surfaces.py)
  POST /v1/bridge-health?device=D       body = JSON health line (rssi, ram_q, spool, posts_ok, wake_*, ...)
  POST /v1/bridge-log?device=D          body = UTF-8 app log lines, appended to <intake>/../bridge-logs/D.log
  POST /v1/bridge-log?device=D&kind=trace  body = JSON lines, one per-turn phone trace -> telemetry
        phone-YYYY-MM-DD.jsonl, joined into GET /v1/voice/turns as "phone" (turn_id or wake time)
  POST /v1/segments?device=D&start=EPOCH&ext=ogg
        body = complete audio file (ogg/opus/wav/m4a/mp3/flac/webm)
  POST /v1/frames?device=D&start=EPOCH[&format=lp16|omi-sd][&codec=21]
        body = raw Opus frames, muxed here into Ogg Opus:
          lp16   (default): repeated [len u16 LE][opus frame]   - what a live-stream bridge sends
          omi-sd          : pendant storage bytes (440-byte blocks of [len u8][frame]),
                            forwarded verbatim from a 3.0.19 storage READ (block-aligned)
Response: 201 {"file": "<name>", "frames": N, "bytes": N}
Errors: 400 bad input, 401 bad token, 413 too large, 415 unsupported codec/ext.

`start` (unix epoch of first sample) becomes the file mtime, which the pipeline uses as the
page date; if missing/implausible the server receive time is used.
"""
from __future__ import annotations

import datetime as dt
import hmac
import json
import os
import re
import struct
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import omi_protocol as O

SEGMENT_EXT = {"ogg", "opus", "wav", "m4a", "mp3", "flac", "webm"}
MAX_BODY = int(os.environ.get("OMI_INGEST_MAX_BYTES", 64 * 1024 * 1024))
_lock = threading.Lock()


def log(m: str) -> None:
    print(f"[omi-ingest] {m}", file=sys.stderr, flush=True)


def parse_lp16(body: bytes) -> list[bytes]:
    frames, o = [], 0
    while o < len(body):
        if o + 2 > len(body):
            raise ValueError("truncated length prefix")
        (n,) = struct.unpack_from("<H", body, o)
        if n == 0 or n > 1275 or o + 2 + n > len(body):
            raise ValueError(f"bad frame length {n} at offset {o}")
        frames.append(body[o + 2:o + 2 + n])
        o += 2 + n
    return frames


def _safe(s: str, default: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]", "", s or "")[:32]
    return s or default


TURN_SUFFIX = ".turn"  # sidecar <audio>.turn: chunk belongs to an active wake turn (wake_ms / eou)


def _turn(q: dict) -> bool:
    return bool(str(q.get("wake_ms") or "").strip())


def _turn_meta(q: dict) -> dict:
    """Sidecar payload for wake-turn chunks: the phone wake time and whether this is the pre-roll
    (audio up to the wake word) or post-wake audio. The phone posts the command/eou chunk before the
    pre-roll (omi-phone-bridge upload priority), so they can arrive out of order."""
    out: dict = {}
    try:
        out["wake_ms"] = int(float(q.get("wake_ms") or 0))
    except ValueError:
        pass
    pr = str(q.get("preroll") or "").lower()
    if pr:
        out["preroll"] = pr in ("1", "true", "yes")
    return out


def _eou(q: dict) -> bool:
    v = str(q.get("eou") or q.get("end_of_utterance") or "").lower()
    return v in ("1", "true", "yes")


def store(intake: Path, data: bytes, ext: str, device: str, start: float, eou: bool = False,
          turn: bool = False, turn_meta: dict | None = None) -> Path:
    intake.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.fromtimestamp(start).strftime("%Y%m%d-%H%M%S")
    with _lock:
        base = f"omi-{device}-{stamp}"
        final, n = intake / f"{base}.{ext}", 2
        while final.exists() or final.with_name(final.name + ".part").exists():
            final, n = intake / f"{base}-{n}.{ext}", n + 1
        part = final.with_name(final.name + ".part")
        part.write_bytes(data)
    os.utime(part, (start, start))
    if eou:  # phone VAD: speech ended in this chunk (end_of_utterance); read by cli.transcribe_chunk
        final.with_name(final.name + ".eou").write_text("1")
    if turn or eou:  # wake-turn audio: watcher transcribes it ahead of ambient backlog (TURN_SUFFIX)
        final.with_name(final.name + TURN_SUFFIX).write_text(json.dumps(turn_meta) if turn_meta else "1")
    part.rename(final)
    if turn or eou:
        from .watcher import note_turn
        note_turn(final.name)  # priority lane: preempt the ambient backlog between files (#96)
    return final


LOG_MAX_POST = 512 * 1024
LOG_MAX_FILE = int(os.environ.get("OMI_BRIDGE_LOG_MAX_BYTES", 8 * 1024 * 1024))


def append_bridge_log(intake: Path, device: str, data: bytes) -> Path:
    """Append bridge app log lines to <intake>/../bridge-logs/<device>.log (rotated once to .log.1)."""
    d = Path(intake).parent / "bridge-logs"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{device}.log"
    if f.exists() and f.stat().st_size + len(data) > LOG_MAX_FILE:
        os.replace(f, d / f"{device}.log.1")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    text = data.decode("utf-8", "replace").replace("\r", "")
    if not text.endswith("\n"):
        text += "\n"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write(f"=== upload {stamp} {len(data)} bytes ===\n{text}")
    return f


def make_handler(intake: Path, token: str | None, whisper_url: str | None = None):
    from . import metrics, turns
    turns.configure(intake)
    from . import outreach
    outreach.configure(Path(os.environ.get("OMI_ARCHIVE_DIR", intake.parent / "archive")))
    class H(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError) as e:
                print(f"[omi-ingest] client {self.client_address[0]} disconnected ({type(e).__name__})", flush=True)

        server_version = "omi-ingest/1"

        def log_message(self, fmt, *a):  # quieter default logging
            log(f"{self.client_address[0]} {fmt % a}")

        def _reply(self, code: int, obj) -> None:
            body = (json.dumps(obj) if not isinstance(obj, str) else obj).encode()
            self.send_response(code)
            self.send_header("content-type", "application/json" if not isinstance(obj, str) else "text/plain")
            self.send_header("content-length", str(len(body)))
            self._mode_headers()
            self.end_headers()
            self.wfile.write(body)

        def _mode_headers(self) -> None:
            """Every reply carries the shared mode so the phone app's speech toggle stays in sync
            from its /v1/speak/next long-poll (two-way sync; see mode.py)."""
            try:
                from . import mode
                st = mode.state()
                self.send_header("x-omi-mode", st["mode"])
                self.send_header("x-omi-mode-version", str(st.get("version", 0)))
                self.send_header("x-omi-surfaces-off", ",".join(st.get("surfaces_off") or []))
            except Exception:
                pass

        def do_GET(self):
            if urlparse(self.path).path == "/healthz":
                return self._reply(200, "ok")
            if urlparse(self.path).path == "/metrics":
                body = metrics.render(intake, whisper_url).encode()
                self.send_response(200)
                self.send_header("content-type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            if urlparse(self.path).path.startswith("/v1/outreach"):
                if token and not hmac.compare_digest(self.headers.get("authorization", ""), f"Bearer {token}"):
                    return self._reply(401, {"error": "unauthorized"})
                from . import outreach
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                oid = urlparse(self.path).path[len("/v1/outreach"):].strip("/")
                if not oid:
                    return self._reply(200, {"outreach": outreach.recent_list(int(q.get("limit", 20)))})
                try:
                    wait = float(q.get("wait", 0))
                except ValueError:
                    return self._reply(400, {"error": "bad wait"})
                rec = outreach.get(oid, wait)
                return self._reply(200, rec) if rec else self._reply(404, {"error": "unknown outreach id"})
            if urlparse(self.path).path == "/v1/oura/summary":
                if token and not hmac.compare_digest(self.headers.get("authorization", ""), f"Bearer {token}"):
                    return self._reply(401, {"error": "unauthorized"})
                from . import health_db  # HA REST sensors (docs/oura-home-assistant.md)
                try:
                    s = health_db.summary()
                except Exception as e:  # noqa: BLE001
                    return self._reply(503, {"error": f"health db: {type(e).__name__}"})
                return self._reply(200, s) if s is not None else self._reply(503, {"error": "health db not configured"})
            if urlparse(self.path).path == "/v1/transcripts/recent":
                if token and not hmac.compare_digest(self.headers.get("authorization", ""), f"Bearer {token}"):
                    return self._reply(401, {"error": "unauthorized"})
                from . import recent
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                try:
                    return self._reply(200, recent.query(Path(os.environ.get("OMI_ARCHIVE_DIR", intake.parent / "archive")), q))
                except (ValueError, OSError) as e:
                    return self._reply(400, {"error": str(e)})
            if urlparse(self.path).path in ("/v1/voice/answers", "/v1/voice/confirmations", "/v1/voice/turns", "/v1/ledger"):
                if token and not hmac.compare_digest(self.headers.get("authorization", ""), f"Bearer {token}"):
                    return self._reply(401, {"error": "unauthorized"})
                from . import responder, voiceguard
                if urlparse(self.path).path == "/v1/ledger":
                    from . import ledger
                    return self._reply(200, {"events": ledger.recent(int((parse_qs(urlparse(self.path).query).get("limit") or ["50"])[0]))})
                if self.path.startswith("/v1/voice/turns"):
                    return self._reply(200, {"turns": turns.recent(int((parse_qs(urlparse(self.path).query).get("limit") or ["50"])[0]))})
                if self.path.startswith("/v1/voice/answers"):
                    return self._reply(200, {"status": responder.status(), "answers": responder.answers()})
                return self._reply(200, {"confirmations": voiceguard.confirmations()})
            if urlparse(self.path).path == "/v1/voice/followup":
                if not self._authed():
                    return self._reply(401, {"error": "unauthorized"})
                from . import followup
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                return self._reply(200, followup.state(_safe(q.get("device", ""), "bridge")))
            if urlparse(self.path).path in ("/v1/ha/actions", "/v1/ha/search", "/v1/ha/status", "/v1/ha/resolve"):
                if not self._authed():
                    return self._reply(401, {"error": "unauthorized"})
                from . import haact, halisten
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                pth = urlparse(self.path).path
                try:
                    if pth == "/v1/ha/actions":
                        rows = haact.recent(int(q.get("limit", 50)), q.get("source"),
                                            time.time() - float(q["hours"]) * 3600 if q.get("hours") else None)
                        return self._reply(200, {"actions": rows, "lines": [haact.summary_line(r) for r in rows]})
                    if pth == "/v1/ha/search":
                        return self._reply(200, {"entities": haact.search(q.get("q", ""), q.get("domain"))})
                    if pth == "/v1/ha/resolve":  # dry run: what a voice command would do; calls no service
                        return self._reply(200, haact.dry_run(q.get("q", "")))
                    return self._reply(200, {"listener": halisten.status(), "log": str(haact.log_path())})
                except Exception as e:
                    return self._reply(502, {"error": f"{type(e).__name__}: {e}"[:200]})
            if urlparse(self.path).path == "/v1/lyrics/matches":
                if token and not hmac.compare_digest(self.headers.get("authorization", ""), f"Bearer {token}"):
                    return self._reply(401, {"error": "unauthorized"})
                from . import lyrics
                q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
                try:
                    hours = float(q.get("hours", 24))
                    return self._reply(200, lyrics.matches(Path(os.environ.get("OMI_ARCHIVE_DIR", intake.parent / "archive")), hours))
                except (ValueError, OSError) as e:
                    return self._reply(400, {"error": str(e)})
            if urlparse(self.path).path == "/v1/mode":
                if not self._authed():
                    return self._reply(401, {"error": "unauthorized"})
                from . import mode, surfaces
                st = mode.state()
                return self._reply(200, {**st, "modes": list(mode.MODES), "describe": mode.describe(st),
                                         "targets": surfaces.targets(st["mode"]),
                                         "surfaces": sorted(set(surfaces.KNOWN) | set(surfaces.REGISTRY))})
            if urlparse(self.path).path.startswith("/v1/speak"):
                return self._speak_get()
            self._reply(404, {"error": "not found"})

        def _authed(self) -> bool:
            return not token or hmac.compare_digest(self.headers.get("authorization", ""), f"Bearer {token}")

        def _speak_get(self):
            from . import speak
            if not self._authed():
                return self._reply(401, {"error": "unauthorized"})
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if u.path == "/v1/speak/next":
                try:
                    wait = float(q.get("wait", 25))
                except ValueError:
                    return self._reply(400, {"error": "bad wait"})
                item = speak.next_item(_safe(q.get("device", ""), "bridge"), wait)
                if not item:
                    self.send_response(204)
                    self._mode_headers()
                    self.end_headers()
                    return None
                from . import outreach
                return self._reply(200, {**speak.public(item), **outreach.speak_meta(item["id"])})
            if u.path == "/v1/speak/audio":
                item = speak.get(q.get("id", ""))
                if not item:
                    return self._reply(404, {"error": "unknown or expired id"})
                if not speak.tts_url():
                    return self._reply(503, {"error": "OMI_TTS_URL not set"})
                t0 = time.time()
                try:
                    up = speak.open_tts(item)
                except (urllib.error.URLError, OSError) as e:
                    metrics.inc("omi_speak_tts_failures_total")
                    log(f"speak {item['id']} TTS failed: {e}")
                    return self._reply(502, {"error": f"tts: {e}"})
                self.send_response(200)
                self.send_header("content-type", "audio/L16; rate=24000; channels=1")
                self.send_header("x-sample-rate", str(speak.SAMPLE_RATE))
                self.send_header("x-audio-format", "pcm_s16le")
                self.end_headers()
                n, first = 0, None
                try:
                    with up:
                        while chunk := up.read(8192):
                            if first is None:
                                first = time.time() - t0
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            n += len(chunk)
                except (OSError, ValueError) as e:
                    log(f"speak {item['id']} stream aborted after {n} B: {e}")
                metrics.inc("omi_speak_rendered_total", device=item["device"])
                log(f"speak {item['id']} rendered {n} B ({n / 2 / speak.SAMPLE_RATE:.1f}s audio) "
                    f"tts_first_byte={int((first or 0) * 1000)}ms total={int((time.time() - t0) * 1000)}ms")
                self.close_connection = True
                return None
            return self._reply(404, {"error": "not found"})

        def _speak_post(self, u, q, body: bytes):
            from . import speak
            device = _safe(q.get("device", ""), "bridge")
            if not speak.tts_url() and u.path != "/v1/speak/played":
                return self._reply(503, {"error": "OMI_TTS_URL not set"})
            try:
                data = json.loads(body) if body.strip() else {}
                if not isinstance(data, dict):
                    raise ValueError("not an object")
            except ValueError as e:
                return self._reply(400, {"error": f"bad json: {e}"})
            if u.path == "/v1/speak/played":
                for k in ("ttfa_ms", "played_ms"):
                    try:
                        v = float(data.get(k, 0))
                    except (TypeError, ValueError):
                        v = 0
                    metrics.set_gauge(f"omi_speak_last_{k}", v, device=device)
                metrics.inc("omi_speak_played_total", device=device)
                from . import playback
                w = playback.record(intake, device, speak.get(str(data.get("id", ""))), data)
                fu = turns.on_played(str(data.get("id", "")), (w or {}).get("start"), (w or {}).get("end"))
                if not fu:
                    from . import outreach
                    fu = outreach.on_played(str(data.get("id", "")), (w or {}).get("end"))
                log(f"speak played on {device}: id={data.get('id')} ttfa={data.get('ttfa_ms')}ms "
                    f"played={data.get('played_ms')}ms bytes={data.get('bytes')}"
                    + (f" followup open until {fu['until']}" if fu else ""))
                return self._reply(200, {"ok": True, "followup": fu or {"open": False}})
            try:
                if u.path == "/v1/speak/test":
                    item = speak.enqueue_test(device)
                elif u.path == "/v1/speak":
                    from . import ledger
                    why = ledger.device_cancelled(device)
                    if why:  # agent reply to a voice turn that turned out to be Telegram dictation
                        ledger.log("cancel", "dictation-agent-speak", device=device, text=str(data.get("text", ""))[:200])
                        return self._reply(200, {"ok": True, "dropped": "dictation"})
                    item = speak.enqueue(device, str(data.get("text", "")), data.get("voice"))
                else:
                    return self._reply(404, {"error": "not found"})
            except ValueError as e:
                return self._reply(400, {"error": str(e)})
            if item.get("suppressed"):  # silent mode: nothing spoken; text routed to surfaces
                metrics.inc("omi_speak_silenced_total", device=device)
                log(f"speak silenced for {device} ({item['source']}, mode {item['mode']})")
                return self._reply(200, {"id": None, "suppressed": True, "mode": item["mode"],
                                         "routed": item.get("routed"),
                                         "message": "Silent mode: not spoken. Put the answer in your text reply."})
            metrics.inc("omi_speak_queued_total", device=device)
            log(f"speak queued {item['id']} for {device} ({len(item['text'])} chars, {item['source']})")
            return self._reply(202, {"id": item["id"], "device": device, "chars": len(item["text"])})

        def _mode_post(self, u, body: bytes):
            """POST /v1/mode {mode, until?, minutes?, source?} (phone app toggle, main Bob, scripts);
            POST /v1/mode/command {text, source?} (raw phrase or /mode, /surface slash command);
            POST /v1/surface {surface, on, source?}."""
            from . import mode, surfaces
            try:
                data = json.loads(body) if body.strip() else {}
                if not isinstance(data, dict):
                    raise ValueError("not an object")
                src = str(data.get("source") or "api")[:32]
                if u.path == "/v1/mode/command":
                    r = mode.handle_command(str(data.get("text", "")), source=src)
                    return self._reply(200 if r else 422, r or {"error": "not a mode/surface command"})
                if u.path == "/v1/surface":
                    return self._reply(200, surfaces.set_enabled(str(data.get("surface", "")),
                                                                 bool(data.get("on")), src))
                until = data.get("until")
                if until is None and data.get("minutes"):
                    until = time.time() + float(data["minutes"]) * 60
                return self._reply(200, mode.set_mode(str(data.get("mode", "")), until, source=src,
                                                      device=data.get("device"),
                                                      notify=data.get("notify", True) is not False))
            except (ValueError, TypeError) as e:
                return self._reply(400, {"error": str(e)})

        def do_POST(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            if token:
                got = self.headers.get("authorization", "")
                if not hmac.compare_digest(got, f"Bearer {token}"):
                    return self._reply(401, {"error": "unauthorized"})
            try:
                n = int(self.headers.get("content-length", "0"))
            except ValueError:
                return self._reply(400, {"error": "bad content-length"})
            if u.path == "/v1/ledger/event":
                from . import ledger
                try:
                    b = json.loads(self.rfile.read(min(n, 16384)) or b"{}")
                    ev = ledger.admit(str(b.get("source") or "other"), b.get("device"), str(b.get("text") or ""),
                                      key=b.get("key"), ts=b.get("ts"), intent=b.get("intent"))
                except (ValueError, TypeError) as e:
                    return self._reply(400, {"error": str(e)})
                return self._reply(200, ev)
            if u.path == "/v1/ha/music_move":  # agent tool: move Spotify to a named room/group (musicmove)
                if n > 4096:
                    return self._reply(413, {"error": "too large"})
                try:
                    j = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self._reply(400, {"error": "bad json"})
                from . import musicmove
                cmd = musicmove.target(musicmove._clean(str(j.get("target") or "")))
                if not cmd:
                    return self._reply(400, {"error": "unknown target", "targets": musicmove.target_names()})
                if j.get("dry"):
                    return self._reply(200, {"dry": True, "cmd": cmd, "plan": musicmove.plan(cmd, dry=True)})
                ot = turns.open_turn(j.get("device"))
                r = musicmove.execute(cmd, device=j.get("device") or (ot or {}).get("device"),
                                      turn_id=j.get("turn_id") or (ot or {}).get("turn_id"),
                                      transcript=j.get("transcript") or (ot or {}).get("transcript"))
                return self._reply(200, {**r, "cmd": cmd})
            if u.path == "/v1/ha/call":
                if n > 16384:
                    return self._reply(413, {"error": "too large"})
                try:
                    j = json.loads(self.rfile.read(n) or b"{}")
                except ValueError:
                    return self._reply(400, {"error": "bad json"})
                from . import haact
                _turns = turns  # module imported once in make_handler (never re-import locally: makes 'turns' a local -> UnboundLocalError)
                if not j.get("domain") or not j.get("service"):
                    return self._reply(400, {"error": "domain and service required"})
                agent = j.get("agent")
                ot = _turns.open_turn(j.get("device"))
                if agent not in ("voice", "main"):
                    agent = "voice" if ot else "main"
                tid = j.get("turn_id") or (ot or {}).get("turn_id") if agent == "voice" else j.get("turn_id")
                ents = j.get("entity_id") or j.get("entities") or []
                r = haact.call(str(j["domain"]), str(j["service"]), j.get("data") or {},
                               entities=[ents] if isinstance(ents, str) else list(ents), path="agent", agent=agent,
                               device=j.get("device") or (ot or {}).get("device"), turn_id=tid,
                               transcript=j.get("transcript") or (ot or {}).get("transcript"),
                               session_key=j.get("session_key"))
                return self._reply(200, r)
            if u.path in ("/v1/mode", "/v1/mode/command", "/v1/surface"):
                return self._mode_post(u, self.rfile.read(min(n, 4096)) if n > 0 else b"")
            if u.path.startswith("/v1/speak"):
                if n > 16384:
                    return self._reply(413, {"error": "speak body > 16384"})
                return self._speak_post(u, q, self.rfile.read(n) if n > 0 else b"")
            if n <= 0:
                return self._reply(400, {"error": "empty body"})
            if n > MAX_BODY:
                return self._reply(413, {"error": f"body > {MAX_BODY}"})
            body = self.rfile.read(n)
            device = _safe(q.get("device", ""), "bridge")
            if u.path == "/v1/outreach":
                from . import outreach
                try:
                    data = json.loads(body)
                    rec = outreach.ask(str(data.get("text") or ""), str(data.get("urgency") or "normal"),
                                       str(data.get("source") or "main"), _safe(str(data.get("device") or ""), "omi-phone"),
                                       data.get("reply_to"), data.get("ref"))
                except (ValueError, TypeError, AttributeError) as e:
                    return self._reply(400, {"error": str(e)})
                metrics.inc("omi_outreach_total", surface=str(rec.get("surface") or "pending"), urgency=rec["urgency"])
                return self._reply(202, rec)
            if u.path == "/v1/ledger/telegram":
                # Telegram message from Damon (OpenClaw message:received hook): dictation dedupe + continuation
                try:
                    data = json.loads(body)
                    text = str(data.get("text") or "")[:4000]
                    ts = float(data.get("ts") or time.time())
                    if ts > 1e12:
                        ts /= 1000
                except (ValueError, TypeError, AttributeError) as e:
                    return self._reply(400, {"error": f"bad json: {e}"})
                from . import ledger, recent
                arch = Path(os.environ.get("OMI_ARCHIVE_DIR", intake.parent / "archive"))
                try:
                    cs = recent.load(arch, ts - float(os.environ.get("OMI_DICTATION_WINDOW_S", "60")) - 15, ts + 10)
                except Exception:  # noqa: BLE001
                    cs = []
                out = ledger.telegram(text, ts, cs)
                # same shared ledger event as every other input (continuation / memory dedupe)
                ev = ledger.admit("telegram", "telegram", text, ts=ts)
                out["event_id"], out["reason"] = ev.get("event_id"), ("dictation" if out["dictation"] else ev.get("reason"))
                metrics.inc("omi_ledger_telegram_total", dictation=str(out["dictation"]).lower())
                return self._reply(200, out)
            if u.path == "/v1/oura/events":
                # Oura ring history frames from the phone bridge (raw kept, known bodies decoded)
                from . import oura
                try:
                    out = oura.ingest(intake.parent, device, json.loads(body))
                except ValueError as e:
                    return self._reply(400, {"error": f"bad oura batch: {e}"})
                metrics.inc("omi_oura_events_total", device=device)
                return self._reply(200, {"device": device, **out})
            if u.path == "/v1/bridge-health":
                if n > 4096:
                    return self._reply(413, {"error": "health body > 4096"})
                try:
                    data = json.loads(body)
                    if not isinstance(data, dict):
                        raise ValueError("not an object")
                except ValueError as e:
                    return self._reply(400, {"error": f"bad json: {e}"})
                vals = metrics.record_bridge(device, data)
                return self._reply(200, {"device": device, "fields": len(vals) - 1})
            if u.path == "/v1/bridge-log":
                if n > LOG_MAX_POST:
                    return self._reply(413, {"error": f"log body > {LOG_MAX_POST}"})
                if q.get("kind") == "trace":  # per-turn phone trace JSON lines (wake/VAD/chunk/upload/play)
                    n_ok = 0
                    for line in body.decode("utf-8", "replace").splitlines():
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(rec, dict):
                            turns.phone_trace(device, rec); n_ok += 1
                    return self._reply(200, {"device": device, "traces": n_ok})
                f = append_bridge_log(intake, device, body)
                return self._reply(200, {"device": device, "file": f.name, "bytes": n})
            try:
                start = float(q.get("start", "0"))
            except ValueError:
                start = 0
            if not 1_600_000_000 < start < time.time() + 86400:
                start = time.time()
            try:
                if u.path == "/v1/segments":
                    ext = _safe(q.get("ext", "ogg"), "ogg").lower()
                    if ext not in SEGMENT_EXT:
                        return self._reply(415, {"error": f"ext {ext} not allowed"})
                    f = store(intake, body, ext, device, start, _eou(q), _turn(q), _turn_meta(q))
                    frames = None
                elif u.path == "/v1/frames":
                    codec = int(q.get("codec", O.CODEC_OPUS_FS320))
                    if codec not in (O.CODEC_OPUS, O.CODEC_OPUS_FS320):
                        return self._reply(415, {"error": f"codec {codec} unsupported (Opus only)"})
                    fmt = q.get("format", "lp16")
                    if fmt == "lp16":
                        fl = parse_lp16(body)
                    elif fmt == "omi-sd":
                        fl = list(O.iter_stored_frames(body))
                    else:
                        return self._reply(400, {"error": f"unknown format {fmt}"})
                    if not fl:
                        return self._reply(400, {"error": "no frames"})
                    f = store(intake, O.ogg_opus(fl), "ogg", device, start, _eou(q), _turn(q), _turn_meta(q))
                    frames = len(fl)
                else:
                    return self._reply(404, {"error": "not found"})
            except ValueError as e:
                return self._reply(400, {"error": str(e)})
            metrics.inc("omi_segments_stored_total", device=device)

            def _ms(k):
                try:
                    v = float(q.get(k, "")) / 1000
                    return v if 1_600_000_000 < v < time.time() + 86400 else None
                except ValueError:
                    return None
            turns.chunk(f.stem, device=device, chunk_recv=time.time(), chunk_sent=_ms("sent_ms"),
                        wake_phone=_ms("wake_ms"), eou=_eou(q))
            log(f"stored {f.name} ({len(body)} B, frames={frames}) from {device}")
            self._reply(201, {"file": f.name, "frames": frames, "bytes": len(body)})

    return H


def make_server(intake: Path, host: str = "0.0.0.0", port: int = 8080, token: str | None = None,
                whisper_url: str | None = None):
    return ThreadingHTTPServer((host, port), make_handler(Path(intake), token, whisper_url))


def serve_background(intake: Path, host: str, port: int, token: str | None, whisper_url: str | None = None):
    srv = make_server(intake, host, port, token, whisper_url)
    if os.environ.get("OMI_TTS_PREWARM", "1") not in ("0", "false", "no"):
        from . import speak  # render "Paused." / "Done." ... into the TTS cache once, off the hot path
        threading.Thread(target=speak.prewarm, name="tts-prewarm", daemon=True).start()
    from . import health_db  # Oura -> health Postgres: startup backfill, daily prune (no-op if unset)
    if health_db.dsn():
        threading.Thread(target=health_db.maintain, args=(intake.parent,), name="health-db", daemon=True).start()
    t = threading.Thread(target=srv.serve_forever, name="ingest", daemon=True)
    t.start()
    log(f"listening on {host}:{srv.server_address[1]} -> {intake} (auth {'on' if token else 'OFF'})")
    return srv
