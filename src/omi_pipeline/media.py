"""Voice media transport control: "Hey Bob, skip" acts on the playing HA media_player directly.

The one narrow write path from voice (boss-approved 2026-11-30); everything else stays read-only.
Before a Hey Bob question goes to the answer backend, responder.handle() calls classify(). A match
is executed against Home Assistant REST (OMI_HASS_URL / OMI_HASS_TOKEN) and a short confirmation is
spoken. No match (or anything ambiguous / question-like) falls through to the normal backend.

Chosen path: direct HA REST from the pipeline. The gateway "voice" agent is read-only with no HA
tool, and an LLM round-trip would be slow for "skip"; direct REST is fast and narrowly scoped to
media_player transport services.

Off with OMI_MEDIA_CONTROL=0 (default on; also inert when OMI_HASS_URL/TOKEN are unset).
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

PREFERRED = "media_player.spotify_damon"

_FILLER = (r"(?:please|ok(?:ay)?|hey|yo|bob|can you|could you|would you|will you|just|now|and|go ahead and"
           r"|thanks|thank you)")
_OBJ = (r"(?:the|this|that|it|a|one|music|song|track|tune|spotify|playback|audio|sound|volume|"
        r"some|me|please|for me|now|again|back|thanks|thank you|current|player|my|your|our|on|in|to|speaker|speakers|sonos|tv|phone|youtube|radio|podcast|"
        r"playlist|album|stuff|whatever|tunes|songs|for a sec|for a second|a sec|a second|real quick)")
# Each command is the transport verb plus only filler/object words, nothing else -> tight match.
_COMMANDS: list[tuple[str, re.Pattern]] = [
    ("next", re.compile(r"^(?:skip|skipping|skip next|skip next (?:song|track|one)|next|next (?:song|track|one)|skip ahead|skip forward)$")),
    ("previous", re.compile(r"^(?:previous|prev|previous (?:song|track|one)|last (?:song|track)|go back"
                            r"|back(?: up)?|rewind|play (?:the )?previous|play (?:the )?last song)$")),
    ("pause", re.compile(r"^(?:pause|hold)$")),
    ("play", re.compile(r"^(?:play|resume|unpause|continue|keep playing|start (?:the )?music|play music)$")),
    ("stop", re.compile(r"^stop(?: playing| playback)?$")),
    ("unmute", re.compile(r"^unmute$")),
    ("mute", re.compile(r"^(?:mute|silence|shush)$")),
    ("volume_up", re.compile(r"^(?:turn up|louder|volume up|crank up|raise|increase volume)$")),
    ("volume_down", re.compile(r"^(?:turn down|quieter|softer|volume down|lower|decrease volume)$")),
]
_QUESTION = re.compile(r"^(?:what|whats|when|where|who|why|how|is|are|was|were|do|does|did|which|tell|"
                       r"should|explain)\b")
_NUM_WORDS = {"zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
              "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "a hundred": 100,
              "one hundred": 100, "max": 100, "full": 100, "half": 50}
_VOL_RE = re.compile(r"^(?:set (?:the )?)?volume (?:to |at )?(\d{1,3}|[a-z ]+?)(?: percent| %|%)?$"
                     r"|^(?:turn it|set it|put it) (?:to )?(\d{1,3}|[a-z ]+?)(?: percent|%)?$")

SERVICES = {
    "next": ("media_next_track", {}), "previous": ("media_previous_track", {}),
    "pause": ("media_pause", {}), "play": ("media_play", {}), "stop": ("media_stop", {}),
    "mute": ("volume_mute", {"is_volume_muted": True}), "unmute": ("volume_mute", {"is_volume_muted": False}),
}
SPOKEN = {"next": "Skipped.", "previous": "Going back.", "pause": "Paused.", "play": "Playing.",
          "stop": "Stopped.", "mute": "Muted.", "unmute": "Unmuted."}


def enabled() -> bool:
    return os.environ.get("OMI_MEDIA_CONTROL", "1").lower() in ("1", "true", "yes", "on")


def _norm(text: str) -> str:
    t = (text or "").lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9%' ]+", " ", t)
    t = " ".join(t.split())
    t = re.sub(r"^(?:hey |hi |okay |ok )?bob\b ?", "", t)
    return t


def _strip(t: str) -> str:
    """Drop filler around the verb ('can you skip this song please' -> 'skip')."""
    prev = None
    while prev != t:
        prev = t
        t = re.sub(rf"^{_FILLER}\b ?", "", t).strip()
        t = re.sub(rf" ?\b{_FILLER}$", "", t).strip()
    words = t.split()
    # remove object/filler words except where they are part of a command phrase
    keep = {"song", "track", "one", "back", "music", "volume", "playing", "playback", "last"}
    core = [w for w in words if not re.fullmatch(_OBJ, w) or w in keep]
    t = " ".join(core)
    t = re.sub(r"\b(?:song|track|one|music)\b(?= (?:song|track|one|music)\b)", "", t)  # 'this song track'
    t = re.sub(r"^(skip|pause|stop|mute|unmute|resume|play) (?:song|track|music|playback)$", r"\1", t)
    t = re.sub(r"^go back (?:song|track|one)$", "go back", t)
    t = re.sub(r"^turn (up|down) (?:music|volume)$", r"turn \1", t)
    t = re.sub(r"^turn (?:music|volume) (up|down)$", r"turn \1", t)
    t = re.sub(r"^(?:music|volume) (up|down)$", r"volume \1", t)
    t = re.sub(r"^back (?:song|track|one)$", "back", t)
    t = re.sub(r"^(?:louder|quieter|softer)(?: (?:music|volume))?$", lambda m: m.group(0).split()[0], t)
    t = re.sub(r"^(?:raise|lower) (?:volume|music)$", lambda m: m.group(0).split()[0], t)
    return " ".join(t.split())


def _num(s: str) -> int | None:
    s = s.strip()
    if s.isdigit():
        n = int(s)
    else:
        parts = s.replace("-", " ").split()
        if s in _NUM_WORDS:
            n = _NUM_WORDS[s]
        elif len(parts) == 2 and parts[0] in _NUM_WORDS and parts[1] in (
                "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"):
            n = _NUM_WORDS[parts[0]] + ["one", "two", "three", "four", "five", "six", "seven", "eight",
                                        "nine"].index(parts[1]) + 1
        else:
            return None
    return n if 0 <= n <= 100 else None


def classify(text: str) -> dict | None:
    """-> {"cmd": ..., ["level": 0-100]} or None (fall through to the answer backend)."""
    t = _norm(text)
    if not t or len(t.split()) > 9 or _QUESTION.match(t):
        return None
    t = re.sub(rf"^{_FILLER}\b ?", "", t)
    t = re.sub(r"^(?:please |can you |could you |just )+", "", t).strip()
    if _QUESTION.match(t):
        return None
    m = _VOL_RE.match(re.sub(r" ?(?:please|thanks)$", "", t))
    if m:
        n = _num(m.group(1) or m.group(2) or "")
        if n is not None:
            return {"cmd": "volume_set", "level": n}
    core = _strip(t)
    # 'turn it up' -> 'turn up' after object strip; 'turn the music down' likewise
    # 2nd pass: drop every object/app/device word too ('pause the music' -> 'pause')
    bare = " ".join(w for w in core.split() if (w == "back" or not re.fullmatch(_OBJ, w))
                    and w not in ("song", "track", "music", "playback", "playing"))
    for cand in dict.fromkeys((core, bare)):
        for cmd, rx in _COMMANDS:
            if cand and rx.match(cand):
                return {"cmd": cmd}
    return None


# ---------------------------------------------------------------- Home Assistant
def _ha(method: str, path: str, body: dict | None = None):
    url = os.environ["OMI_HASS_URL"].rstrip("/") + path
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Authorization": f"Bearer {os.environ['OMI_HASS_TOKEN']}",
                                  "Content-Type": "application/json"}, method=method)
    with urllib.request.urlopen(req, timeout=float(os.environ.get("OMI_HASS_TIMEOUT_S", "5"))) as r:
        raw = r.read()
    return json.loads(raw) if raw else None


def resolve(states: list[dict], cmd: str) -> dict | None:
    """Active media_player: 'playing' first (fallback 'paused' for play/resume and also for
    previous/stop/volume/mute); several -> spotify_damon, then most recently changed."""
    players = [s for s in states if s.get("entity_id", "").startswith("media_player.")]
    order = ["playing"] + (["paused"] if cmd != "pause" else [])
    for st in order:
        cands = [p for p in players if p.get("state") == st]
        if not cands:
            continue
        for p in cands:
            if p["entity_id"] == PREFERRED:
                return p
        return max(cands, key=lambda p: p.get("last_changed") or "")
    return None


def plan(cmd: dict, player: dict) -> tuple[str, dict, str]:
    """-> (service, data, spoken confirmation). Volume: 0-100 -> 0-1; up/down nudge 10 %."""
    eid = player["entity_id"]
    c = cmd["cmd"]
    if c in SERVICES:
        svc, extra = SERVICES[c]
        return svc, {"entity_id": eid, **extra}, SPOKEN[c]
    cur = (player.get("attributes") or {}).get("volume_level")
    if c == "volume_set":
        lvl = cmd["level"] / 100
    else:
        cur = 0.5 if cur is None else float(cur)
        lvl = cur + (0.1 if c == "volume_up" else -0.1)
    lvl = round(min(1.0, max(0.0, lvl)), 2)
    return "volume_set", {"entity_id": eid, "volume_level": lvl}, f"Volume {round(lvl * 100)}."


def track(state: dict | None) -> str | None:
    """'Title - Artist' from an HA media_player state (None if unknown)."""
    a = (state or {}).get("attributes") or {}
    t = " - ".join(x for x in (a.get("media_title"), a.get("media_artist")) if x)
    return t or None


def now_playing(entity: str) -> tuple[str | None, str | None]:
    """-> (state, track) of one media_player right now; (None, None) on any error. Never raises."""
    try:
        if not entity or not os.environ.get("OMI_HASS_URL") or not os.environ.get("OMI_HASS_TOKEN"):
            return None, None
        st = _ha("GET", f"/api/states/{entity}") or {}
        return st.get("state"), track(st)
    except Exception:
        return None, None


def execute(cmd: dict, device: str | None = None, turn_id: str | None = None, transcript: str | None = None) -> dict:
    """Run cmd on the active player. -> {ok, service, entity, spoken[, error]}. Never raises."""
    try:
        if not os.environ.get("OMI_HASS_URL") or not os.environ.get("OMI_HASS_TOKEN"):
            return {"ok": False, "error": "no HA config", "spoken": "Media control isn't set up."}
        player = resolve(_ha("GET", "/api/states") or [], cmd["cmd"])
        if not player:
            return {"ok": False, "error": "no active player", "spoken": "Nothing's playing."}
        if cmd["cmd"] == "play" and player.get("state") == "playing":  # ledger: already true -> no-op
            return {"ok": True, "already": f"{player['entity_id']} already playing", "entity": player["entity_id"],
                    "spoken": "It's already playing.", "track_before": track(player)}
        svc, data, spoken = plan(cmd, player)
        from . import haact  # logged + context-attributed as bob_voice_fast
        d = {k: v for k, v in data.items() if k != "entity_id"}
        r = haact.call("media_player", svc, d, entities=[data["entity_id"]], path="fast", device=device,
                       turn_id=turn_id, transcript=transcript)
        if not r.get("ok"):
            raise RuntimeError(r.get("error") or "call failed")
        return {"ok": True, "context_id": r.get("context_id"), "service": f"media_player.{svc}", "entity": data["entity_id"], "data": data,
                "spoken": spoken, "track_before": track(player)}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"[:200], "spoken": "Couldn't reach the player."}
