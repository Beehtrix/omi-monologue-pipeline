"""Hey Bob spoken answers (issue #49). Off unless OMI_ANSWER_ENABLED=1.

Flow, per device, run after every transcribed chunk and by a 1 s ticker:
  recent.find_wake over the last few minutes -> once the question is complete (see ready():
  an empty follow-up chunk, ~4 s quiet after the newest chunk is transcribed, or a 30 s cap)
  and not yet answered:
  1. voiceguard.classify. "action" -> confirmation request, spoken "needs a Telegram tap", stop.
  2. "read" -> backend.answer(question, context) in a thread. If nothing is back after
     OMI_ANSWER_ACK_S (1.5 s), queue a short in-character "digging" line first.
   Early ack: while the endpoint window is still open, once the newest user chunk has been quiet for
   OMI_WAKE_ACK_QUIET_S (1.5 s) after transcription, ONE digging line is queued right away (check/ack_due).
  Media commands (media.classify) never get a digging line and run at the 1.5 s quiet gap; short
  acks ("Yep.") within OMI_ACK_SUPPRESS_S (8 s) of Bob speaking / a media action are suppressed.
  Backend prompts carry the last 5 min of media actions framed as Bob's own (media_context).
  3. speak.enqueue(device, spoken). Long answers are cut to 1-2 sentences plus "details in
     Telegram" (full text sent to Damon when OMI_TELEGRAM_BOT_TOKEN is set, always kept in
     <intake>/voice-answers.jsonl and GET /v1/voice/answers).

Backends (OMI_ANSWER_BACKEND):
  anthropic (default, interim): direct Messages API call, no tools, read-only system prompt and
      the recent transcript as context. Read-only by construction.
  openclaw: POST <OMI_OPENCLAW_HOOK_URL>/hooks/agent to Bob's gateway. Needs hooks enabled in
      openclaw.json and a read-only "voice" agent (boss approval; see the plan page). The hook
      never returns model text: the agent speaks with its omi__speak MCP tool and its reply goes to
      Telegram; this backend returns None (digging line only if nothing spoken within ACK_S).
      Any hook error falls back to the anthropic backend.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from pathlib import Path

from . import trivia, followup, haact, ledger, media, mode, recent, speak, voiceguard, musicmove
from . import status as qstatus
from . import turns

DIGGING = [
    "Hang on, digging.", "One sec, let me look.", "Give me a moment.", "Checking.",
    "Let me think about that.", "On it, one second.", "Hmm, let me see.", "Looking that up.",
]
ACCEPTED = ["On it.", "On it, one sec.", "Got it, working on it.", "Yep, on it.", "Sure, give me a sec."]
CONFIRM_LINES = [
    "That's an action, so I'll need you to confirm it in Telegram.",
    "I can't do that from voice. Check Telegram to confirm.",
    "Voice is read-only for actions. I've put it in Telegram for you to confirm.",
]

_lock = threading.Lock()
_done: dict[str, float] = {}       # wake key -> handled at
_acked: dict[str, float] = {}      # wake key -> early digging ack spoken at (one per wake)
_inflight: dict[str, dict] = {}    # device -> dispatched turn still inside its grace window (#97)
_ACK_RE = re.compile(r"^(?:yep|yup|yes|yeah|yea|ya|ok|okay|k|cool|nice|great|good|perfect|sure|right|"
                     r"alright|all right|thanks|thank you|thank you bob|thanks bob|cheers|got it|"
                     r"gotcha|awesome|sweet|nope|no|nah|mhm|uh huh|ok thanks|okay thanks|"
                     r"ok cool|okay cool|yep thanks|great thanks|perfect thanks|that's it|thats it)$")
MAIN_SESSION = "agent:main:telegram:direct:321403065"
_stats = {"answered": 0, "confirmations": 0, "errors": 0, "acks": 0, "last": None}


def enabled() -> bool:
    return os.environ.get("OMI_ANSWER_ENABLED", "0").lower() in ("1", "true", "yes", "on")


def _f(name: str, default: str) -> float:
    return float(os.environ.get(name, default))


# ---------------------------------------------------------------- backends
class AnthropicAnswer:
    def answer(self, question: str, context: str, device: str) -> str | None:
        key = os.environ["ANTHROPIC_API_KEY"]
        model = os.environ.get("OMI_ANSWER_MODEL") or os.environ.get("OMI_ANTHROPIC_MODEL", "claude-sonnet-5-5")
        now = time.strftime("%A %Y-%m-%d %H:%M %Z", time.localtime())
        user = (f"Local time: {now}.\nRecent things Damon said before the question (may be noisy "
                f"speech-to-text):\n{context[-3000:] or '(nothing)'}\n\n"
                + (f"{mc}\n\n" if (mc := media_context(device)) else "") + f"Question: {question}")
        body = {"model": model, "max_tokens": int(_f("OMI_ANSWER_MAX_TOKENS", "500")),
                "system": voiceguard.READ_ONLY_SYSTEM,
                "messages": [{"role": "user", "content": user}]}  # no "tools": read-only by construction
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
                                     {"x-api-key": key, "anthropic-version": "2023-06-01",
                                      "content-type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=_f("OMI_ANSWER_TIMEOUT_S", "25")) as r:
            d = json.loads(r.read())
        return "".join(b.get("text", "") for b in d.get("content", [])).strip() or None


class OpenClawAnswer:
    """One Bob voice path: POST /hooks/agent to Bob's gateway as the read-only "voice" agent.

    The agent speaks by calling its omi__speak MCP tool and its normal reply (the full answer) is
    delivered to Damon in Telegram. The hook only returns {ok, runId}, so answer() returns None
    ("delegated"). On any hook HTTP/transport error it falls back to AnthropicAnswer."""

    def __init__(self, fallback=None):
        self.fallback = fallback or AnthropicAnswer()

    def prompt(self, question: str, context: str, device: str) -> str:
        return (f"[VOICE REQUEST] {voiceguard.ACTION_SYSTEM}\n\n"
                f"Damon asked this out loud via his Omi pendant (device {device}).\n"
                f"Recent things he said before the question (noisy speech-to-text):\n"
                f"{context[-3000:] or '(nothing)'}\n\n"
                + (f"{mc}\n\n" if (mc := media_context(device)) else "") +
                f"Question: {question}\n\n"
                f"How to answer:\n"
                f"1. SPEED MATTERS (he is waiting, listening): if you can answer from what you already know, "
                f"speak FIRST (step 2) as your very first tool call, before any other tool. Only when the "
                f"question depends on earlier conversation, read the recent main Telegram session with "
                f"sessions_history (sessionKey {MAIN_SESSION}) first.\n"
                + (f"2. SILENT MODE is on: do NOT call omi__speak and never speak; answer in text only.\n"
                   if not mode.speech_allowed() else
                   f"2. Speak the answer by calling the omi__speak tool once with text = 1-2 short plain "
                   f"sentences (no markdown) and device = \"{device}\". Use the tool, never curl or HTTP.\n") +
                f"3. Your normal reply is sent to Damon in Telegram: put the full answer there.\n"
                f"4. If he asked for something, do it: use your own tools, or hand it off to main Bob with "
                f"sessions_send (sessionKey {MAIN_SESSION}) including his words. A short 'On it' was already spoken for you, so "
                f"don't repeat it: speak only the answer or a one-line result. Never "
                f"answer 'main Bob can do that from Telegram'. Only messaging/emailing other people, spending, "
                f"deleting/overwriting data and unlock/garage/alarm need his OK: end with 'APPROVAL NEEDED: <action>'.\n"
                f"5. Home control: if the text above has a [Home control: ...] note, do that one Home "
                f"Assistant action with omi__ha_call as the note says (it is logged and gated), then speak a "
                f"one-line confirmation. If it returns APPROVAL NEEDED, say so and end your reply with that line.")

    def answer(self, question: str, context: str, device: str) -> str | None:
        url = os.environ["OMI_OPENCLAW_HOOK_URL"].rstrip("/") + "/hooks/agent"
        body = {"message": self.prompt(question, context, device), "name": "Hey Bob voice",
                "agentId": os.environ.get("OMI_OPENCLAW_AGENT", "voice"),
                "sessionKey": os.environ.get("OMI_OPENCLAW_SESSION_KEY", "hook:voice:damon"),
                "sessionMode": "persistent", "deliver": True,
                "channel": os.environ.get("OMI_OPENCLAW_CHANNEL", "telegram"),
                "to": os.environ.get("OMI_OPENCLAW_TO", "321403065"),
                "timeoutSeconds": int(_f("OMI_OPENCLAW_RUN_TIMEOUT_S", "120"))}
        req = urllib.request.Request(url, json.dumps(body).encode(), {
            "Authorization": f"Bearer {os.environ['OMI_OPENCLAW_HOOK_TOKEN']}",
            "Content-Type": "application/json", "Idempotency-Key": f"omi-{device}-{int(time.time() * 1000)}"},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=_f("OMI_OPENCLAW_HOOK_TIMEOUT_S", "10")) as r:
                d = json.loads(r.read() or b"{}")
            if not d.get("ok", True):
                raise RuntimeError(f"hook not ok: {str(d.get('error'))[:120]}")
        except Exception as e:  # HTTPError/URLError/timeouts/bad JSON -> interim direct backend
            _stats["fallbacks"] = _stats.get("fallbacks", 0) + 1
            _stats["last_hook_error"] = f"{type(e).__name__}: {e}"[:200]
            return self.fallback.answer(question, context, device)
        return None  # delegated: the agent speaks via omi__speak and replies in Telegram


BACKENDS = {"anthropic": AnthropicAnswer, "openclaw": OpenClawAnswer}


def backend():
    return BACKENDS[os.environ.get("OMI_ANSWER_BACKEND", "anthropic")]()


def short_ack(text: str) -> bool:
    """'Yep.' / 'ok thanks' / 'got it': <= 3 words, no question mark, from the ack vocabulary."""
    if not text or "?" in text:
        return False
    t = " ".join(re.sub(r"[^a-z' ]+", " ", text.lower().replace("’", "'")).split())
    t = re.sub(r"^(?:hey |hi |ok |okay )?bob\b ?", "", t).strip() or t
    return bool(t) and len(t.split()) <= 3 and bool(_ACK_RE.match(t))


def media_recent(device: str | None = None, now: float | None = None) -> list[dict]:
    """Media actions from voice-answers.jsonl in the last OMI_MEDIA_CONTEXT_S (300 s)."""
    now = now or time.time()
    win = _f("OMI_MEDIA_CONTEXT_S", "300")
    try:
        recs = answers(200)
    except Exception:
        return []
    return [r for r in recs if r.get("kind") == "media" and now - (r.get("ts") or 0) <= win
            and (device is None or r.get("device") == device)]


def media_context(device: str | None = None, now: float | None = None, live: bool = True) -> str:
    """Framing + recent media actions for the backend prompt ('' when none)."""
    now = now or time.time()
    recs = media_recent(device, now)
    if not recs:
        return ""
    lines = []
    for r in recs[-5:]:
        cmd = (r.get("media_cmd") or {}).get("cmd") or r.get("service") or "media"
        ago = int(now - r["ts"])
        s = f"- {ago}s ago Damon said \"{r.get('question')}\" -> you ran {cmd}"
        s += f" ({r['service']})" if r.get("service") else ""
        s += f" on {r.get('entity')}" if r.get("entity") else ""
        s += ": ok" if r.get("ok") else f": FAILED ({r.get('error')})"
        if r.get("track_before"):
            s += f"; was playing {r['track_before']}"
        lines.append(s)
    last = next((r for r in reversed(recs) if r.get("ok") and r.get("entity")), None)
    if live and last:
        st, tr = media.now_playing(last["entity"])
        if st or tr:
            lines.append(f"- right now {last['entity']} is {st or 'unknown'}" + (f", playing {tr}" if tr else ""))
    return ("Recent playback commands. These were YOUR actions (Bob's own voice media control in the "
            "Omi pipeline): answer in first person, e.g. 'I skipped it, now playing X'. Never say you "
            "don't control media or can't tell whether it happened; use these records.\n" + "\n".join(lines))


# ---------------------------------------------------------------- shaping
def _sentences(t: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]


def shape(answer: str) -> tuple[str, str | None]:
    """-> (spoken, details). Spoken is at most ~2 sentences / OMI_ANSWER_SPOKEN_CHARS."""
    answer = re.sub(r"[*_`#>]", "", answer or "").strip()
    head, _, details = answer.partition("---DETAILS---")
    head, details = " ".join(head.split()), details.strip() or None
    limit = int(_f("OMI_ANSWER_SPOKEN_CHARS", "260"))
    if len(head) > limit or len(_sentences(head)) > 2:
        s = _sentences(head)
        short = " ".join(s[:2]) if len(" ".join(s[:2])) <= limit else (s[0] if s else head)[:limit]
        details = (head + ("\n\n" + details if details else "")).strip()
        head = short
    return head, details


def _log(rec: dict) -> None:
    if rec.get("device"):
        turns.annotate(rec["device"], rec)
    f = Path(os.environ.get("OMI_INTAKE_DIR", "/data/intake")) / "voice-answers.jsonl"
    with _lock:
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")


def answers(limit: int = 50) -> list[dict]:
    f = Path(os.environ.get("OMI_INTAKE_DIR", "/data/intake")) / "voice-answers.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()[-limit:] if x.strip()] if f.exists() else []


def _say(device: str, text: str, source: str) -> None:
    speak.enqueue(device, text[: speak.max_chars()], source=source)


# ---------------------------------------------------------------- core
def _dictated(device: str, key: str | None, rec: dict, stage: str) -> bool:
    """Retroactive cancel: a matching Telegram message (Gboard dictation) landed while this ran."""
    why = key and ledger.cancelled(key)
    if not why:
        return False
    rec.update(kind="dictation", reason=f"telegram-{why}-{stage}")
    _stats["dictation"] = _stats.get("dictation", 0) + 1
    ledger.log("cancel", f"dictation-{stage}", key=key, device=device, text=rec.get("question", "")[:200])
    _log(rec)
    turns.end(device, "dictation")
    return True


def handle(device: str, wake: dict, be=None) -> dict:
    t0 = time.time()
    q = wake["question"]
    rec = {"ts": t0, "device": device, "question": q, "chunk": wake.get("chunk"),
           "detected_at": wake.get("detected_at")}
    tr = turns.start(device, wake, t0)
    tid = tr.get("turn_id")
    if wake.get("ledger"):
        rec["ledger"] = wake["ledger"]
    lk = wake.get("_lkey")
    if lk:
        ledger.bind(lk, (tr or {}).get("turn_id"))
    if wake.get("followup"):
        rec["followup"] = wake["followup"]
        rec["parent_turn_id"] = wake["followup"].get("parent_turn_id")
    hold = _f("OMI_DICTATION_HOLD_S", "0.5")  # let a racing Telegram copy of this speech land first
    if lk and hold > 0:
        time.sleep(hold)
    if _dictated(device, lk, rec, "before-action") or _graced(wake, rec):
        return rec
    rec["mode"] = mode.current()
    turns.annotate(device, {"mode": rec["mode"]})
    mcmd = mode.handle_command(q, source="voice", device=device)
    if mcmd:  # "Bob, silent mode" / "no glasses" / "what mode are you in": confirmed in Telegram only
        rec.update(kind="mode", mode_cmd=mcmd.get("action"), mode=mcmd.get("mode", rec["mode"]))
        _stats["mode"] = _stats.get("mode", 0) + 1
        _log(rec)
        return rec
    if suppressed(device, wake, t0):  # 'Yep.' right after Bob spoke / a media action: not a question
        rec.update(kind="suppressed", reason="short-ack")
        _stats["suppressed"] = _stats.get("suppressed", 0) + 1
        _log(rec)
        return rec
    mm = musicmove.classify(q) if musicmove.enabled() and haact.enabled() else None
    if mm:  # 'play in the media room' / 'move the music to the loft': Spotify source switch, no LLM
        turns.mark(device, "dispatch")
        r = musicmove.execute(mm, device=device, turn_id=tid, transcript=q)
        turns.mark(device, "action_done")
        _say(device, r["spoken"], "voice-music-move")
        tg = voiceguard.telegram_send(f"🎵 {q} -> {r.get('source') or mm['source']}: "
                                      f"{'ok' if r['ok'] else r.get('error')}")
        rec.update(kind="music_move", music_cmd=mm, ok=r["ok"], error=r.get("error"), spoken=r["spoken"],
                   telegram=tg, answer_latency_s=round(time.time() - t0, 2))
        _stats["music_move"] = _stats.get("music_move", 0) + 1
        _log(rec)
        _stats["last"] = {k: rec.get(k) for k in ("ts", "kind", "answer_latency_s", "ack")}
        return rec
    mc = wake.get("media_cmd") or (media.classify(q) if media.enabled() else None)
    if mc:  # voice media transport control: act on HA directly, no LLM round-trip
        turns.mark(device, "dispatch")
        r = media.execute(mc, device=device, turn_id=tid, transcript=q)
        turns.mark(device, "action_done")
        if r.get("already"):
            ledger.already_done(wake.get("ledger"), r["already"])
        _say(device, r["spoken"], "voice-media")
        tg = voiceguard.telegram_send(f"🎙️ {q} -> {r.get('service') or 'media'} "
                                      f"{r.get('entity') or ''}: {'ok' if r['ok'] else r.get('error')}")
        rec.update(kind="media", media_cmd=mc, ok=r["ok"], service=r.get("service"), entity=r.get("entity"),
                   data=r.get("data"), track_before=r.get("track_before"), error=r.get("error"), spoken=r["spoken"], telegram=tg,
                   answer_latency_s=round(time.time() - t0, 2))
        _stats["media"] = _stats.get("media", 0) + 1
        _log(rec)
        _stats["last"] = {k: rec.get(k) for k in ("ts", "kind", "answer_latency_s", "ack")}
        return rec
    sc = qstatus.classify(q) if qstatus.enabled() and haact.enabled() else None
    if sc:  # read-only quick status ("what's playing", "is the media room tv on"): no LLM round-trip
        spoken = qstatus.answer(sc)
        if spoken:
            _say(device, spoken, "voice-status")
            rec.update(kind="status", status_cmd=sc, spoken=spoken, answer_latency_s=round(time.time() - t0, 2))
            _stats["status"] = _stats.get("status", 0) + 1
            turns.annotate(device, rec)
            _log(rec)
            _stats["last"] = {k: rec.get(k) for k in ("ts", "kind", "answer_latency_s", "ack")}
            return rec
    hc = haact.classify(q) if haact.enabled() else None
    if (not hc and wake.get("endpoint_reason") in ("silence", "max", "eou") and fragment(q)
            and os.environ.get("OMI_DROP_FRAGMENTS", "1") not in ("0", "false", "no")):
        # truncated half-sentence ("turn off the", "can you") that never finished: a whole agent turn
        # on it is slow and useless; ask once to repeat instead
        _say(device, "Sorry, I missed the end of that.", "voice-fragment")
        rec.update(kind="fragment", spoken="Sorry, I missed the end of that.",
                   answer_latency_s=round(time.time() - t0, 2))
        _stats["fragment"] = _stats.get("fragment", 0) + 1
        turns.annotate(device, rec)
        _log(rec)
        return rec
    triv = None if hc else trivia.answer(q)
    if triv:  # "what time is it?": answer locally, no agent round-trip
        turns.mark(device, "dispatch")
        _say(device, triv, "voice-fast")
        rec.update(kind="fast", spoken=triv, answer_latency_s=round(time.time() - t0, 2))
        _stats["fast"] = _stats.get("fast", 0) + 1
        turns.annotate(device, {**rec, "path": "fast"})
        _log(rec)
        return rec
    ha_hint = ""
    if hc:  # direct home control (lights/switch/climate/scene/cover): act on HA, no LLM round-trip
        turns.mark(device, "dispatch")
        r = haact.fast(hc, device=device, turn_id=tid, transcript=q, source_event=wake.get("ledger"))
        if r.get("handled"):
            turns.mark(device, "action_done")
            _say(device, r["spoken"], "voice-ha")
            tg = voiceguard.telegram_send(f"🏠 {q} -> {r.get('service')} {', '.join(r.get('entities') or [])}: "
                                          f"{r.get('already') or ('ok' if r['ok'] else r.get('error'))}")
            rec.update(kind="ha_done" if r.get("already") else "ha", ha_cmd=hc, ok=r["ok"], service=r.get("service"),
                       entities=r.get("entities"), data=r.get("data"), context_id=r.get("context_id"),
                       already=r.get("already"), error=r.get("error"), spoken=r["spoken"], telegram=tg,
                       answer_latency_s=round(time.time() - t0, 2))
            _stats["ha"] = _stats.get("ha", 0) + 1
            turns.annotate(device, rec)
            _log(rec)
            _stats["last"] = {k: rec.get(k) for k in ("ts", "kind", "answer_latency_s", "ack")}
            return rec
        rec.update(ha_cmd=hc, ha_fallback=r.get("fallback_reason"))
        turns.annotate(device, {"kind": "answer", "ha_cmd": hc, "ha_fallback": r.get("fallback_reason")})
        _stats["ha_fallback"] = _stats.get("ha_fallback", 0) + 1
        ha_hint = (f"\n[Home control: the fast path could not do this ({r.get('fallback_reason')}). Do it with the "
                   f"omi__ha_call tool, agent=\"voice\", turn_id=\"{tid}\", device=\"{device}\". Use omi__ha_search "
                   f"to find the entity. Unlock, garage open, alarm disarm and deletes return APPROVAL NEEDED: say "
                   f"that and stop.]")
    if not hc and musicmove.looks_like_move(q):  # 09:48: agent only ha_search'd and never moved the music
        ha_hint = (ha_hint or "") + (
            f"\n[Music move: this asks to move Spotify playback to a room. Call the omi__music_move tool with "
            f"target=<room> (one of: {', '.join(musicmove.target_names())}), turn_id=\"{tid}\", "
            f"device=\"{device}\". Do not search entities first; if the room is unclear, ask which room.]")
    be = be or backend()
    # The action-capable gateway agent handles ordinary actions itself; only the hard-gated ones
    # (other people, money, deletes, unlock/garage/alarm) and toolless backends get a confirmation.
    if not hc and (voiceguard.gated(q) if isinstance(be, OpenClawAnswer)
                   else voiceguard.classify(q) == "action"):
        turns.mark(device, "dispatch")
        c = voiceguard.request_confirmation(q, device, wake)
        turns.mark(device, "action_done")
        _say(device, random.choice(CONFIRM_LINES), "voice-confirm")
        rec.update(kind="confirmation", telegram=c["telegram"], latency_s=round(time.time() - t0, 2))
        _stats["confirmations"] += 1
        _log(rec)
        return rec
    be = be or backend()
    box: dict = {}
    ctx = wake.get("context", "")
    if wake.get("followup"):
        ctx = ("[Follow-up in an ongoing voice conversation (no wake word). Bob just said: "
               f"\"{ctx[:600]}\"]")

    def run():
        try:
            box["a"] = be.answer(q, ctx + ha_hint, device)
        except Exception as e:  # never raise into the watcher
            box["err"] = f"{type(e).__name__}: {e}"[:200]
        box["t"] = time.time()
    th = threading.Thread(target=run, daemon=True)
    turns.mark(device, "dispatch")
    th.start()
    if wake.get("early_ack"):
        rec["ack"] = rec["early_ack"] = True  # digging line already spoken during endpointing
    th.join(_f("OMI_ANSWER_ACK_S", "1.5"))
    if th.is_alive() and not rec.get("ack"):
        _say(device, random.choice(DIGGING), "voice-ack")
        rec["ack"] = True
        _stats["acks"] += 1
    if th.is_alive():
        th.join(_f("OMI_ANSWER_TIMEOUT_S", "25") + 5)
    rec["answer_latency_s"] = round(time.time() - t0, 2)
    turns.mark(device, "agent_return", box.get("t"))
    turns.mark(device, "action_done")
    if "err" in box or (th.is_alive()):
        rec.update(kind="error", error=box.get("err", "timeout"))
        _stats["errors"] += 1
        _say(device, "Sorry, I couldn't get an answer just now.", "voice-answer")
    elif _dictated(device, lk, rec, "before-speak"):
        return rec
    elif box.get("a"):
        spoken, details = shape(box["a"])
        if not mode.speech_allowed():  # silent: the full answer goes to the text surfaces, nothing spoken
            from . import surfaces
            r = surfaces.deliver(f"🎙️ {q}\n\n{spoken}" + (f"\n\n{details}" if details else ""))
            rec.update(kind="answer", spoken=None, details=details, telegram=any(x.get("sent") for x in r),
                       surfaces=r)
            _stats["answered"] += 1
            _log(rec)
            return rec
        tg = bool(details) and voiceguard.telegram_send(f"🎙️ {q}\n\n{spoken}\n\n{details}")
        if details:
            spoken += " Details in Telegram." if tg else " There's more on the Omi page."
        _say(device, spoken, "voice-answer")
        rec.update(kind="answer", spoken=spoken, details=details, telegram=tg)
        _stats["answered"] += 1
    else:
        rec.update(kind="delegated")  # openclaw backend speaks via its omi__speak tool
        if not rec.get("ack"):
            # The agent accepted the request: say a short Bob-style "on it" right away (OMI_DELEGATED_ACK_S,
            # default 0 s) instead of waiting out the old 1.5 s gap; the real answer follows via omi__speak.
            # _say -> speak.enqueue drops it in silent mode.
            left = _f("OMI_DELEGATED_ACK_S", "0") - (time.time() - t0)
            if left > 0:
                time.sleep(left)
            if not speak.spoken_since(device, t0):
                _say(device, random.choice(ACCEPTED), "voice-ack")
                rec["ack"] = True
                _stats["acks"] += 1
    _log(rec)
    _stats["last"] = {k: rec.get(k) for k in ("ts", "kind", "answer_latency_s", "ack")}
    return rec


def suppressed(device: str, wake: dict, now: float | None = None) -> bool:
    """Short acknowledgement within OMI_ACK_SUPPRESS_S (8 s) after Bob spoke or a media action."""
    if not short_ack(wake.get("question", "")):
        return False
    win = _f("OMI_ACK_SUPPRESS_S", "8")
    ref = wake.get("detected_at") or now or time.time()
    last = speak.last_spoken(device)
    last = max([last] + [r["ts"] + (r.get("answer_latency_s") or 0) for r in media_recent(device, now)])
    return last > 0 and ref - last <= win


def claim(key: str, now: float | None = None) -> bool:
    """Cross-pod/restart idempotency (moved to the shared input ledger)."""
    return ledger.claim(key, now)


def _key(device: str, w: dict) -> str:
    # phone wake turns: key on the phone wake time, so a pre-roll that arrives after the command
    # chunk (it moves the wake chunk / detected_at) can't re-open or duplicate the finished turn
    if w.get("wake_ms"):
        return f"{device}:wake:{int(w['wake_ms'])}"
    return f"{device}:{w.get('chunk')}:{w.get('detected_at')}"


def endpoint_reason(w: dict, chunks: list[dict], now: float) -> str | None:
    """Endpointing (issue #49 endpointing fix). Chunks are transcribed after they end, so a question
    is done only when:
      (a) a following chunk came back (near-)empty, music, or after a real gap (find_wake) -> "silence"
      (b) nothing new for OMI_WAKE_QUIET_S (2 s) after the newest chunk was *transcribed*
          (its end + transcription lag); if the text looks unfinished ('...' or no . ? !) the
          wait is longer (OMI_WAKE_UNFINISHED_S, 4 s) for the next piece -> "silence", or
      (c) the question has run OMI_WAKE_MAX_S (10 s) of speech, or that long past detection
          plus the transcription lag (safety net; music defeats silence detection) -> "max".
    Fast-path commands (media / HA / mode) end earlier via fast_intent()."""
    if not w or not w.get("question"):
        return None
    if w.get("endpoint_reason") != "fast_intent" and any(
            c.get("wake_stitch_pending") for c in chunks if c["end"] >= w["detected_at"]):
        return None  # stitched (boundary-safe) transcript still coming; fast_intent() is not gated
    eou_at = _eou_arrived(w, chunks)
    if eou_at is not None and now - eou_at >= _f("OMI_WAKE_EOU_MAX_WAIT_S", "1.5"):
        return "eou"  # phone VAD ended the speech: messy/unfinished-looking text can't stall it
    if w.get("question_complete"):
        return w.get("endpoint_reason") or "silence"
    cap = _f("OMI_WAKE_MAX_S", "10")
    if w.get("question_end", 0) - w["detected_at"] >= cap:
        return "max"
    recent_cs = [c for c in chunks if c["end"] >= w["detected_at"]]  # playback counts as "still streaming"
    newest = max(recent_cs, key=lambda c: c["end"], default=None)
    if newest is None:
        return None
    shape_ = question_shape(w)
    if newest.get("eou") and not w.get("unfinished") and not dangling(str(w.get("question") or "")):
        return "eou"  # phone VAD saw the speech end (omi-phone-bridge end_of_utterance)
    arrived = max(newest.get("transcribed_at") or newest["end"], newest["end"])
    lag = max(0.0, arrived - newest["end"])
    if now - w["detected_at"] >= cap + lag + _f("OMI_WAKE_QUIET_S", "1.2"):
        return "max"
    if w.get("_pending"):
        return None  # a newer chunk is mid-transcription: not quiet yet
    if newest.get("received_at") and os.environ.get("OMI_QUIET_FROM_ARRIVAL", "1") not in ("0", "false", "no"):
        # quiet timer from when the newest audio *arrived*, not when its ASR finished: the ASR time
        # no longer adds to the wait (a later chunk still in ASR is covered by _pending above)
        arrived = max(float(newest["received_at"]), newest["end"])
    return "silence" if now - arrived > endpoint_wait(shape_) else None


def _eou_arrived(w: dict, chunks: list[dict]) -> float | None:
    """When the phone's end_of_utterance chunk of this turn arrived (None if not yet)."""
    ts = [max(float(c.get("received_at") or c["end"]), c["end"]) for c in chunks
          if c.get("eou") and c["end"] >= w["detected_at"]]
    return min(ts) if ts else None


def endpoint_debug(w: dict, chunks: list[dict], now: float) -> dict:
    """Turn telemetry (turns.endpoint_debug): the inputs endpoint_reason() decided on, so a slow
    turn explains itself (stitch pending, eou seen when, question shape, newest chunk age)."""
    cs = [c for c in chunks if c["end"] >= w["detected_at"]]
    newest = max(cs, key=lambda c: c["end"], default=None)
    eou_at = _eou_arrived(w, chunks)
    d = {"reason": w.get("endpoint_reason"), "shape": question_shape(w),
         "since_detect_s": round(now - w["detected_at"], 2),
         "stitch_pending": any(c.get("wake_stitch_pending") for c in cs),
         "eou_seen": eou_at is not None, "pending_asr": bool(w.get("_pending"))}
    if eou_at is not None:
        d["since_eou_s"] = round(now - eou_at, 2)
    if newest is not None:
        d["newest"] = newest.get("name")
        d["since_newest_end_s"] = round(now - newest["end"], 2)
        ws = newest.get("wake_stitch") or {}
        if ws:
            d["stitch"] = {k: ws[k] for k in ("from", "skip_s", "audio_s", "ms") if k in ws}
    return d


def question_shape(w: dict) -> str:
    """#97: 'unfinished' (no closing . ? !, trailing '...' or a dangling last word like 'turn off
    the'), 'complete' (ends ? / !, or '.' after 3+ words that aren't a fragment) or 'open' (a
    short '.'-ended bit like "Okay so." that may well continue)."""
    q = str(w.get("question") or "")
    t = q.strip().rstrip("\"')\u201d\u2019 ")
    if w.get("unfinished") or recent.unfinished(t) or dangling(t):
        return "unfinished"
    if t.endswith(("?", "!")) or (len(t.split()) >= 3 and not fragment(t)):
        return "complete"
    return "open"


def endpoint_wait(shape_: str) -> float:
    """Quiet time before ending the turn (#97, env-tunable): complete sentence OMI_WAKE_COMPLETE_S
    (0.5 s), open OMI_WAKE_QUIET_S (1.2 s), unfinished-looking OMI_WAKE_UNFINISHED_S (3 s)."""
    if shape_ == "complete":
        return _f("OMI_WAKE_COMPLETE_S", "0.5")
    if shape_ == "unfinished":
        return _f("OMI_WAKE_UNFINISHED_S", "3")
    return _f("OMI_WAKE_QUIET_S", "1.2")


def _grace_merge(device: str, k: str, w: dict, now: float) -> str | None:
    """Grace window (#97): the fast endpoint (0.5 s after a complete sentence) can cut off a
    follow-on ("Bob, what's the weather. ... In Seattle?"). If the same wake's question grew within
    OMI_WAKE_GRACE_S (1.5 s) of dispatch and the turn has not committed (no action, agent call or
    answer yet), cancel it and return a new key so the merged question runs as the same turn."""
    g = _inflight.get(device)
    if not g or g["base"] != (w.get("_key") or _key(device, w)) or g["ctl"]["committed"]:
        return None
    if now - g["at"] > _f("OMI_WAKE_GRACE_S", "1.5"):
        return None
    q = str(w.get("question") or "")
    if len(q.strip()) <= len(g["q"].strip()) or recent.near_empty(q[len(g["q"]):]):
        return None
    with _lock:
        if g["ctl"]["committed"]:
            return None
        g["ctl"]["cancel"].set()
    g["n"] = g.get("n", 0) + 1
    _stats["grace_merged"] = _stats.get("grace_merged", 0) + 1
    return f"{g['base']}:g{g['n']}"


def _graced(wake: dict, rec: dict) -> bool:
    """Commit point for the grace window: True (drop this run) if a merged re-run replaced it."""
    ctl = wake.get("_grace")
    if not ctl:
        return False
    with _lock:
        merged = ctl["cancel"].is_set()
        ctl["committed"] = ctl["committed"] or not merged
    if merged:
        rec.update(kind="merged")
        _log(rec)  # takes _lock itself
    return merged


def ready(w: dict, chunks: list[dict], now: float) -> bool:
    return endpoint_reason(w, chunks, now) is not None


# a command can't end on these: "turn off the", "set brightness to", "volume" (number expected next)
_DANGLING = {"the", "a", "an", "to", "at", "in", "on", "of", "for", "by", "with", "into", "from", "my",
             "and", "or", "but", "set", "turn", "switch", "volume", "brightness", "temperature", "percent",
             "up", "down"}
_DANGLING_OK = re.compile(r"\b(?:turn|switch|flip|put|volume|it|music|track|song|this|that|lights?)\s+(?:up|down|on)$")


def fragment(q: str) -> bool:
    """A short question that stops mid-phrase ("turn off the", "can you", "what's the") -> True."""
    n = re.sub(r"[^a-z' ]", " ", (q or "").lower()).split()
    if not n or len(n) > 6:
        return False
    if (q or "").rstrip().endswith(("?", "!")):
        return False
    return dangling(q) or n[-1] in ("can", "could", "would", "what's", "whats", "is", "are", "please")


def dangling(text: str) -> bool:
    words = re.sub(r"[^\w\s%]", " ", (text or "").lower()).split()
    if not words:
        return True
    if words[-1] in ("up", "down", "on") and _DANGLING_OK.search(" ".join(words)):
        return False  # "turn it up", "turn the lights on"
    return words[-1] in _DANGLING


def fast_intent(w: dict) -> dict | None:
    """Incremental fast-path endpoint: as soon as the question so far (the wake chunk's tail, then each
    following chunk added in order) parses as a complete media / HA / mode command, end the turn without
    waiting for silence (music playing keeps silence from ever arriving). Guards: the parser must succeed
    and the text must not end on a dangling word ("turn off the", "set the volume to"). Returns
    {"question", "kind", "cmd"} or None; agent-path questions keep silence endpointing."""
    if not w or w.get("followup") or os.environ.get("OMI_FAST_ENDPOINT", "1") in ("0", "false", "no"):
        return None
    parts = w.get("parts") or ([w["question"]] if w.get("question") else [])
    for i in range(1, len(parts) + 1):
        q = " ".join(parts[:i]).strip()
        if not q or dangling(q):
            continue
        try:
            mp = mode.parse(q)
        except Exception:
            mp = None
        if mp and mp.get("action") == "set":
            return {"question": q, "kind": "mode", "cmd": mp}
        mm = musicmove.classify(q) if musicmove.enabled() else None
        if mm:
            return {"question": q, "kind": "music_move", "cmd": mm}
        mc = media.classify(q) if media.enabled() else None
        if mc:
            return {"question": q, "kind": "media", "cmd": mc}
        hc = haact.classify(q) if haact.enabled() else None
        if hc:
            return {"question": q, "kind": "ha", "cmd": hc}
    return None


def ack_due(w: dict, chunks: list[dict], now: float) -> bool:
    """Early 'digging' ack (decoupled from endpointing): the newest *user* chunk (not Bob playback, not
    music, not near-empty) was transcribed >= OMI_WAKE_ACK_QUIET_S (1.5 s) ago, while the endpoint window
    is still open. Bob's own playback is ignored here (never the user talking, never a trigger)."""
    if not w or not w.get("question"):
        return False
    user = [c for c in chunks if c["end"] >= w["detected_at"] and not c.get("bob_playback") and not c.get("music")]
    newest = max(user, key=lambda c: c["end"], default=None)
    if newest is None or recent.near_empty(newest.get("text") or ""):
        return False
    arrived = max(newest.get("transcribed_at") or newest["end"], newest["end"])
    return now - arrived >= _f("OMI_WAKE_ACK_QUIET_S", "1.5")


def check(archive: Path, device: str | None = None, now: float | None = None, be=None) -> list[dict]:
    """Find completed, unanswered wake questions and answer each in a thread."""
    if not enabled():
        return []
    now = now or time.time()
    win = _f("OMI_ANSWER_WINDOW_S", "180")
    chunks = recent.load(archive, now - win, now + 60, device)
    devs = sorted({c["device"] for c in chunks})
    started = []
    for d in devs:
        cs = [c for c in chunks if c["device"] == d]  # find_wake skips bob-playback text itself
        ledger.tag(cs)
        w = recent.find_wake(cs)
        if w and any(c.get("dictation") for c in cs if c["name"] == w["chunk"]):
            w = None  # Omi overheard Gboard dictation already sent to Telegram: never a wake
        fw = followup.find(d, cs, w) if followup.enabled() else None
        if fw and fw.get("_handled"):
            continue
        if fw:
            w = fw
        if not w:
            continue
        k = w.get("_key") or _key(d, w)
        gk = _grace_merge(d, k, w, now)
        if gk:
            k = gk  # follow-on speech inside the grace window: re-run the turn with the merged question
        from . import outreach
        if w.get("followup") and outreach.owns(w["followup"].get("parent_turn_id")):
            # Damon answering a question Bob raised (voice outreach): wait for the full answer (no
            # digging ack), then return it to the asker instead of starting a new voice-agent turn
            if not ready(w, cs, now):
                continue
            with _lock:
                if k in _done:
                    continue
                _done[k] = now
            if outreach.answer(w["followup"]["parent_turn_id"], str(w.get("question") or ""), d,
                               w["followup"].get("score")):
                _stats["outreach_answers"] = _stats.get("outreach_answers", 0) + 1
            continue
        w = {**w, "_pending": recent.pending(archive, d, now)}
        fi = fast_intent(w)
        if fi:  # complete fast-path command: endpoint now, drop trailing lyrics/noise chunks
            w = {**w, "question": fi["question"], "question_complete": True, "unfinished": False,
                 "endpoint_reason": "fast_intent"}
            if fi["kind"] == "media":
                w["media_cmd"] = fi["cmd"]
        else:
            w = {**w, "endpoint_reason": endpoint_reason(w, cs, now)}
        if w.get("endpoint_reason"):
            w = {**w, "endpoint_debug": endpoint_debug(w, cs, now)}
        mc = media.classify(w["question"]) if media.enabled() else None
        quick = bool(mc) or short_ack(w["question"])  # never a digging line for these
        if mc and not w.get("question_complete") and ack_due(w, cs, now):
            w = {**w, "media_cmd": mc}  # media command: act at the 1.5 s quiet gap, not the full endpoint
        elif short_ack(w["question"]) and suppressed(d, w, now) and ack_due(w, cs, now):
            pass  # handle() logs it as suppressed without waiting for the endpoint
        elif not ready(w, cs, now):
            if not quick and ack_due(w, cs, now):
                with _lock:
                    first = k not in _acked and k not in _done
                    if first:
                        _acked[k] = now
                if first:
                    _say(d, random.choice(DIGGING), "voice-ack")
                    _stats["acks"] += 1
            continue
        if k in _acked:
            w = {**w, "early_ack": True}
        with _lock:
            if k in _done:
                continue
            _done[k] = now
            ev = ledger.admit("omi-wake-followup" if w.get("followup") else "omi-wake", d, str(w.get("question") or ""), key=k, ts=now)
            if not ev["act"]:
                _stats["dup_claims" if ev["reason"] == "duplicate-key" else "ledger_suppressed"] = \
                    _stats.get("dup_claims" if ev["reason"] == "duplicate-key" else "ledger_suppressed", 0) + 1
                continue
            w = {**w, "ledger": {"event_id": ev["event_id"], "reason": ev["reason"]}}
        with _lock:
            wch = [c["name"] for c in cs if c["end"] >= w["detected_at"] - 1
                   and c["start"] <= w.get("question_end", w["detected_at"]) + 0.5]
            # dictation gate: Omi overheard Gboard dictation sent (or about to be sent) to Telegram
            ok, why = ledger.voice_gate(k, d, w["question"], w["detected_at"], wch,
                                        kind="followup" if w.get("followup") else "wake",
                                        event_id=ev["event_id"])
            if not ok:
                _stats["ledger_" + why] = _stats.get("ledger_" + why, 0) + 1
                if w.get("followup"):
                    followup.close(d, "ledger-" + why)
                continue
            w = {**w, "_lkey": k, "_grace": {"cancel": threading.Event(), "committed": False}}
            _inflight[d] = {"k": k, "base": w.get("_key") or _key(d, w), "q": str(w.get("question") or ""),
                            "at": now, "ctl": w["_grace"], "n": _inflight.get(d, {}).get("n", 0)
                            if gk else 0}
            if w.get("followup"):
                followup.accepted(d, w["followup"])
            for old in [x for x, t in _done.items() if now - t > 3600]:
                _done.pop(old, None)
            for old in [x for x, t in _acked.items() if now - t > 3600]:
                _acked.pop(old, None)
        threading.Thread(target=handle, args=(d, w, be), daemon=True, name=f"heybob-{d}").start()
        started.append({"device": d, **w})
    return started


_check_lock = threading.Lock()  # one check() at a time: ticker and kick() share the dedup state
_kicked = threading.Event()


def _timed_check(archive: Path, why: str) -> list[dict]:
    t0 = time.time()
    with _check_lock:
        t1 = time.time()
        r = check(archive)
    dt_ = time.time() - t0
    if dt_ > _f("OMI_ANSWER_SLOW_CHECK_S", "1"):
        print(f"[heybob] slow check ({why}): {dt_:.2f}s (lock wait {t1 - t0:.2f}s)", file=sys.stderr)
    return r


def kick(archive: Path, why: str = "turn") -> list[dict]:
    """Run check() now in the caller's thread (watcher, right after a wake-turn chunk.json lands)
    instead of waiting for the 1 s ticker. 2026-12-09: 'pause my Spotify' was answerable at +16 s
    but the ticker endpointed it at +40 s. If a check is already running, wake the ticker to run
    again as soon as it finishes (that check may predate this chunk)."""
    if not enabled():
        return []
    if not _check_lock.acquire(blocking=False):
        _kicked.set()
        return []
    _check_lock.release()
    try:
        return _timed_check(archive, why)
    except Exception:
        _stats["errors"] += 1
        return []


def start_ticker(archive: Path) -> None:
    if not enabled():
        return

    def loop():
        while True:
            try:
                _timed_check(archive, "tick")
                turns.flush()
            except Exception:
                _stats["errors"] += 1
            _kicked.wait(_f("OMI_ANSWER_TICK_S", "1"))
            _kicked.clear()
    threading.Thread(target=loop, daemon=True, name="heybob-ticker").start()


def status() -> dict:
    return {"enabled": enabled(), "backend": os.environ.get("OMI_ANSWER_BACKEND", "anthropic"), **_stats}
