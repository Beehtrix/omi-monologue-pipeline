"""Home Assistant actions: Bob's gated executor, fast-path voice classifier, and the action log.

Every HA call Bob makes goes through `call()`: it refuses gated services (unlock, garage open, alarm
disarm, deletes/overwrites) with an approval line, otherwise runs the call over the HA websocket so the
call's context id comes back, registers that id as Bob's, and appends one line to the action log.

Action log: $OMI_HA_LOG (default <intake>/../ha-actions.jsonl, i.e. /data/ha-actions.jsonl), JSONL, one line
per HA action:
  {ts, source, path, user, device, turn_id, transcript, domain, service, entities, data, result,
   context_id, parent_id, ha_user_id, error?}
source: bob_voice_fast | bob_voice_agent | bob_main | bob_other | ha_user | voice_satellite | ha_voice_automation
path:   fast | agent | token | ha_direct | satellite | automation   (agent: voice|main for Bob's own lines)
`halisten` writes the non-Bob lines from HA's event bus and skips context ids already logged here.

Fast path (`classify` + `fast`): direct lights/switch/climate/scene/cover-position commands resolve an
entity from the HA state list by name/area and execute in <1.5 s with a one-line spoken confirmation.
Anything ambiguous returns a fallback reason and the turn goes to the voice agent.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path

from . import hawire

_lock = threading.Lock()
_bob_ctx: "OrderedDict[str, dict]" = OrderedDict()   # context_id -> meta (also feeds halisten dedupe)
_logged: "OrderedDict[str, float]" = OrderedDict()   # context ids already written
_states_cache: dict = {"t": 0.0, "states": []}
_retain_q: list[dict] = []
MAX_IDS = 5000

BOB_SOURCES = ("bob_voice_fast", "bob_voice_agent", "bob_main")


def bob_source(path: str, agent: str) -> str:
    if path == "fast":
        return "bob_voice_fast"
    return "bob_main" if agent == "main" else "bob_voice_agent"


# --- gating -------------------------------------------------------------------------------------
GATED_SERVICES = {
    ("lock", "unlock"), ("lock", "open"),
    ("alarm_control_panel", "alarm_disarm"),
    ("homeassistant", "restart"), ("homeassistant", "stop"), ("recorder", "purge"),
    ("recorder", "purge_entities"),
}
DESTRUCTIVE = re.compile(r"(^|_)(delete|remove|purge|clear|reset|overwrite|wipe|erase|factory)(_|$)")
GARAGE = re.compile(r"garage|gate", re.I)
# Main Bob only acts on Damon's typed Telegram request, so HA restart/reloads are not gated for him.
# Voice (overheard speech) stays gated; homeassistant.stop stays gated for everyone.
MAIN_UNGATED = {("homeassistant", "restart")}


def gate(domain: str, service: str, entities: list[str], states: list[dict] | None = None,
         agent: str = "voice") -> str | None:
    """-> reason string when the call needs Damon's approval, else None."""
    d, s = (domain or "").lower(), (service or "").lower()
    if agent == "main" and ((d, s) in MAIN_UNGATED or (d == "homeassistant" and s.startswith("reload"))):
        return None
    if (d, s) in GATED_SERVICES or (d == "alarm_control_panel" and s.startswith("alarm_disarm")):
        return f"{d}.{s}"
    if d == "cover" and s in ("open_cover", "toggle", "set_cover_position"):
        by_id = {x.get("entity_id"): x for x in (states or [])}
        for e in entities or []:
            a = (by_id.get(e) or {}).get("attributes") or {}
            if GARAGE.search(e) or a.get("device_class") in ("garage", "gate") or GARAGE.search(str(a.get("friendly_name", ""))):
                return f"cover.{s} on {e} (garage/gate)"
    if DESTRUCTIVE.search(s):
        return f"{d}.{s} (delete/overwrite)"
    return None


# --- log ----------------------------------------------------------------------------------------
def log_path() -> Path:
    p = os.environ.get("OMI_HA_LOG")
    if p:
        return Path(p)
    intake = os.environ.get("OMI_INTAKE_DIR", "/data/intake")
    return Path(intake).parent / "ha-actions.jsonl"


def _remember(od: OrderedDict, k: str, v) -> None:
    od[k] = v
    od.move_to_end(k)
    while len(od) > MAX_IDS:
        od.popitem(last=False)


def is_bob(ctx_id: str | None) -> dict | None:
    with _lock:
        return _bob_ctx.get(ctx_id) if ctx_id else None


def already_logged(ctx_id: str | None) -> bool:
    with _lock:
        return bool(ctx_id) and ctx_id in _logged


def write(rec: dict) -> dict:
    rec = {"ts": round(rec.get("ts") or time.time(), 3), **{k: v for k, v in rec.items() if k != "ts"}}
    cid = rec.get("context_id")
    with _lock:
        if cid:
            if cid in _logged:
                return rec
            _remember(_logged, cid, rec["ts"])
        p = log_path()
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except OSError:
            pass
        _retain_q.append(rec)
    return rec


def load_seen() -> None:
    """On start: reload recent context ids so listener dedupe survives a pod restart."""
    p = log_path()
    try:
        lines = p.read_text().splitlines()[-MAX_IDS:]
    except OSError:
        return
    with _lock:
        for ln in lines:
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("context_id"):
                _remember(_logged, r["context_id"], r.get("ts", 0))
                if r.get("source") in BOB_SOURCES:
                    _remember(_bob_ctx, r["context_id"], {k: r.get(k) for k in
                                                          ("source", "path", "agent", "turn_id", "device", "session_key")})


def recent(limit: int = 50, source: str | None = None, since: float | None = None) -> list[dict]:
    try:
        lines = log_path().read_text().splitlines()
    except OSError:
        return []
    out = []
    for ln in reversed(lines):
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if since and r.get("ts", 0) < since:
            break
        if source and r.get("source") != source:
            continue
        out.append(r)
        if len(out) >= limit:
            break
    return out


def summary_line(r: dict) -> str:
    who = {"bob_voice_fast": "Voice Bob (fast path)", "bob_voice_agent": "Voice Bob (agent)",
           "bob_main": "Main Bob", "bob_other": "Bob's HA token (unattributed)",
           "ha_user": f"HA user {r.get('user') or r.get('ha_user_id')}",
           "voice_satellite": f"HA voice satellite {r.get('device') or ''}".strip(),
           "ha_voice_automation": "HA voice-triggered automation"}.get(r.get("source"), r.get("source"))
    t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r.get("ts", 0)))
    what = f"{r.get('domain')}.{r.get('service')}" if r.get("service") else "state change"
    ents = ", ".join(r.get("entities") or []) or "-"
    said = f' after "{r["transcript"]}"' if r.get("transcript") else ""
    return f"[{t}] {who}: {what} on {ents}{said} -> {r.get('result') or r.get('error') or 'ok'}"


def flush_retain() -> int:
    """Best-effort: push queued action lines into Hindsight (bank bob) so main Bob can recall them."""
    from . import memory
    with _lock:
        items, _retain_q[:] = list(_retain_q), []
    # HA device/action events are no longer retained into Hindsight (they were 82% of bank `bob`,
    # 2026-12-09 cleanup). Opt back in with OMI_HA_RETAIN=1; the queue is drained either way.
    if os.environ.get("OMI_HA_RETAIN", "0").strip().lower() not in ("1", "true", "yes", "on"):
        return 0
    if not items or not memory.enabled() or not os.environ.get("HINDSIGHT_API_KEY"):
        return 0
    batch = [{"content": "Home Assistant action log: " + summary_line(r),
              "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r["ts"])),
              "context": "home-assistant-action", "document_id": f"ha-action-{r.get('context_id') or int(r['ts']*1000)}",
              "tags": ["source:home-assistant", f"ha-source:{r.get('source')}", f"ha-path:{r.get('path')}"]}
             for r in items]
    try:
        memory.retain(batch, timeout=10)
        return len(batch)
    except Exception:
        with _lock:
            _retain_q[:0] = items[-200:]
        return 0


# --- HA access ----------------------------------------------------------------------------------
def configured() -> bool:
    return bool(os.environ.get("OMI_HASS_URL") and os.environ.get("OMI_HASS_TOKEN"))


def states(max_age: float = 20.0) -> list[dict]:
    if time.time() - _states_cache["t"] < max_age and _states_cache["states"]:
        return _states_cache["states"]
    from .media import _ha
    st = _ha("GET", "/api/states") or []
    _states_cache.update(t=time.time(), states=st)
    return st


def _ws_call(domain: str, service: str, data: dict, target: dict | None) -> dict:
    t = float(os.environ.get("OMI_HASS_TIMEOUT_S", "5"))
    with hawire.HAWS(timeout=t) as ws:
        msg = {"type": "call_service", "domain": domain, "service": service, "service_data": data or {}}
        if target:
            msg["target"] = target
        return ws.command(msg, timeout=t) or {}


def _rest_call(domain: str, service: str, data: dict, target: dict | None) -> dict:
    """REST fallback; the context id comes from the first changed state (None if nothing changed)."""
    from . import media
    t = dict(target or {})
    if isinstance(t.get("entity_id"), list) and len(t["entity_id"]) == 1:
        t["entity_id"] = t["entity_id"][0]
    out = media._ha("POST", f"/api/services/{domain}/{service}", {**data, **t}) or []
    ctx = next(((x.get("context") or {}) for x in out if isinstance(x, dict) and x.get("context")), {})
    return {"context": ctx, "via": "rest"}


def _default_call(domain: str, service: str, data: dict, target: dict | None) -> dict:
    try:
        return _ws_call(domain, service, data, target)
    except (hawire.WSError, OSError):
        return _rest_call(domain, service, data, target)


def call(domain: str, service: str, data: dict | None = None, *, entities: list[str] | None = None,
         path: str = "agent", agent: str = "voice", device: str | None = None, turn_id: str | None = None,
         transcript: str | None = None, session_key: str | None = None, caller=None) -> dict:
    """Bob's single HA entry point. -> {ok, gated?, approval?, context_id?, result, error?}. Never raises."""
    data = dict(data or {})
    ents = list(entities or [])
    if "entity_id" in data:
        e = data.pop("entity_id")
        ents += [e] if isinstance(e, str) else list(e)
    src = bob_source(path, agent)
    base = {"source": src, "path": path, "agent": agent, "user": "bob", "device": device, "turn_id": turn_id,
            "session_key": session_key,
            "transcript": transcript, "domain": domain, "service": service, "entities": ents, "data": data}
    try:
        st = states() if domain == "cover" else None
    except Exception:
        st = None
    g = gate(domain, service, ents, st, agent=agent if path != "fast" else "voice")
    if g:
        msg = f"APPROVAL NEEDED: {g} for {', '.join(ents) or 'no entity'}. Bob does not run this without Damon's explicit OK."
        write({**base, "result": "refused: approval needed", "gated": g})
        return {"ok": False, "gated": True, "approval": msg}
    if not configured():
        return {"ok": False, "error": "no HA config"}
    try:
        ctx = (caller or _default_call)(domain, service, data, {"entity_id": ents} if ents else None)
        c = (ctx.get("context") or {}) if isinstance(ctx, dict) else {}
        cid = c.get("id")
        if cid:
            with _lock:
                _remember(_bob_ctx, cid, {"source": src, "path": path, "agent": agent, "turn_id": turn_id,
                                          "device": device, "session_key": session_key})
        _states_cache["t"] = 0.0
        resp = ctx.get("response") if isinstance(ctx, dict) else None
        write({**base, "result": "ok", "context_id": cid, "parent_id": c.get("parent_id"), "ha_user_id": c.get("user_id")})
        return {"ok": True, "context_id": cid, "result": "ok", **({"response": resp} if resp is not None else {})}
    except Exception as e:
        err = f"{type(e).__name__}: {e}"[:200]
        write({**base, "result": "error", "error": err})
        return {"ok": False, "error": err}


_meta_cache: dict = {"t": 0.0, "meta": {}}


def _fetch_meta() -> dict:
    """Entity registry aliases + area name per entity (entity area, else its device's area)."""
    t = float(os.environ.get("OMI_HASS_TIMEOUT_S", "5"))
    with hawire.HAWS(timeout=t) as ws:
        ents = ws.command({"type": "config/entity_registry/list"}, timeout=t) or []
        devs = {d["id"]: d for d in (ws.command({"type": "config/device_registry/list"}, timeout=t) or [])}
        areas = {a["area_id"]: a.get("name") or a["area_id"]
                 for a in (ws.command({"type": "config/area_registry/list"}, timeout=t) or [])}
        ids = [e["entity_id"] for e in ents if e.get("entity_id", "").split(".")[0] in META_DOMAINS]
        full: dict = {}
        for i in range(0, len(ids), 300):
            full.update(ws.command({"type": "config/entity_registry/get_entries", "entity_ids": ids[i:i + 300]},
                                   timeout=t) or {})
    out = {}
    for e in ents:
        eid = e.get("entity_id", "")
        f = full.get(eid) or {}
        area_id = e.get("area_id") or (devs.get(e.get("device_id") or "") or {}).get("area_id")
        al = [a for a in (f.get("aliases") or []) if isinstance(a, str) and a.strip()]
        out[eid] = {"aliases": al, "area": areas.get(area_id) if area_id else None, "name": e.get("name")}
    return out


META_DOMAINS = ("light", "switch", "media_player", "climate", "scene", "cover", "fan", "remote")


def meta(max_age: float = 600.0) -> dict:
    """{entity_id: {aliases, area, name}}; cached; {} when HA's registry isn't reachable (never raises)."""
    if time.time() - _meta_cache["t"] < max_age and _meta_cache["meta"]:
        return _meta_cache["meta"]
    if not configured():
        return {}
    try:
        m = _fetch_meta()
    except Exception:
        _meta_cache["t"] = time.time() - max_age + 60  # retry in a minute
        return _meta_cache["meta"]
    _meta_cache.update(t=time.time(), meta=m)
    return m


def annotate(st: list[dict], m: dict | None = None) -> list[dict]:
    """States + `_aliases`/`_area` from the registry (entries that already carry them are kept)."""
    m = meta() if m is None else m
    if not m:
        return st
    out = []
    for s in st:
        x = m.get(s.get("entity_id", ""))
        if x and "_aliases" not in s:
            names = list(x.get("aliases") or []) + ([x["name"]] if x.get("name") else [])
            s = {**s, "_aliases": names, "_area": x.get("area")}
        out.append(s)
    return out


def _norm(s) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(s or "").lower().replace("'", "")))


def _names(s: dict) -> list[str]:
    """Normalised friendly name + registry aliases/name for one state."""
    return [n for n in [_norm((s.get("attributes") or {}).get("friendly_name"))] + [_norm(a) for a in s.get("_aliases") or []] if n]


def search(q: str, domain: str | None = None, limit: int = 15) -> list[dict]:
    """Alias/area-aware entity search. Best first: exact alias/name match, then available entities;
    unavailable ones sort last (and are labelled) so the agent never picks a dead duplicate."""
    words = [w for w in re.findall(r"[a-z0-9]+", (q or "").lower()) if w not in STOP or w == "room"]
    phrase = _norm(q)
    out = []
    for s in annotate(states()):
        eid = s.get("entity_id", "")
        if domain and not eid.startswith(domain + "."):
            continue
        name = (s.get("attributes") or {}).get("friendly_name", "")
        names = _names(s)
        hay = " ".join([eid.replace("_", " ").lower(), name.lower(), " ".join(names), _norm(s.get("_area"))])
        if not all(w in hay for w in words):
            continue
        score = 0
        if phrase and phrase in names:
            score += 100
        elif phrase and any(phrase in n for n in names):
            score += 30
        st = s.get("state")
        if st in ("unavailable", "unknown") or st is None:
            score -= 200
        r = {"entity_id": eid, "name": name, "state": st}
        if s.get("_aliases"):
            r["aliases"] = s["_aliases"]
        if s.get("_area"):
            r["area"] = s["_area"]
        out.append((score, len(out), r))
    out.sort(key=lambda x: (-x[0], x[1]))
    return [r for _, _, r in out[:limit]]


ON_STATES = {"on", "open", "playing", "heat", "cool", "heat_cool", "auto"}


def state_holds(service: str, entities: list[str], states: list[dict], data: dict | None = None) -> str | None:
    """-> 'already off' style reason when every target already holds the requested state, else None."""
    if not entities:
        return None
    by = {s.get("entity_id"): s for s in states or []}
    want = {"turn_off": "off", "turn_on": "on", "close_cover": "closed", "open_cover": "open",
            "media_pause": "paused", "media_play": "playing", "media_stop": "idle"}.get(service)
    data = data or {}
    for e in entities:
        s = by.get(e)
        if not s:
            return None
        st, a = s.get("state"), s.get("attributes") or {}
        if service == "turn_on" and "brightness_pct" in data:
            b = a.get("brightness")
            if st != "on" or b is None or abs(round(b / 2.55) - int(data["brightness_pct"])) > 2:
                return None
            continue
        if service == "set_temperature":
            if a.get("temperature") != data.get("temperature"):
                return None
            continue
        if service == "set_cover_position":
            if a.get("current_position") != data.get("position"):
                return None
            continue
        if want is None or st != want:
            return None
    return {"turn_off": "already off", "turn_on": "already on", "close_cover": "already closed",
            "open_cover": "already open", "set_temperature": "already set", "set_cover_position": "already there",
            "media_pause": "already paused", "media_play": "already playing"}.get(service, "already done")


# --- fast path ----------------------------------------------------------------------------------
STOP = {"the", "a", "an", "my", "please", "bob", "hey", "in", "on", "of", "to", "light", "lights", "lamp", "lamps",
        "switch", "all", "room", "and", "turn", "set", "can", "you", "could", "would", "up", "down", "off", "it"}
FAST_DOMAINS = ("light", "switch", "climate", "scene", "cover")
_WORDNUM = {"ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
            "eighty": 80, "ninety": 90, "hundred": 100, "half": 50}


def _num(s: str) -> int | None:
    s = s.strip().lower()
    if s.isdigit():
        return int(s)
    return _WORDNUM.get(s)


def _clean(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"^\s*(hey|hi|ok|okay)?[\s,]*bob[\s,.!:]*", "", t)
    t = re.sub(r"[^\w\s%]", " ", t)
    t = re.sub(r"\b(please|can you|could you|would you|for me|now|thanks|thank you)\b", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    # 'go ahead and turn ...' / 'i want(ed) you to turn ...' / ASR doubling 'turn turn off' / 'turn out the light'
    t = re.sub(r"^(?:(?:go ahead and|i want(?:ed)? you to|i need you to|just) )+", "", t)
    t = re.sub(r"^(turn|switch)(?: \1)+\b", r"\1", t)
    t = re.sub(r"^turn out\b", "turn off", t)
    return t


def classify(text: str) -> dict | None:
    """Direct home-control command -> {action, target, value?}; None when it isn't one (agent handles it)."""
    t = _clean(text)
    if not t or len(t.split()) > 12 or re.search(r"\b(if|when|until|after|before|every|tomorrow|tonight|minutes?|hours?|why|what|how|is|are)\b", t):
        return None
    m = re.match(r"^(?:turn|switch|flip|put) (on|off) (?:the )?(.+)$", t) or re.match(r"^(?:turn|switch|flip|put) (?:the )?(.+?) (on|off)$", t)
    if m:
        a, b = m.groups()
        on, tgt = (a, b) if a in ("on", "off") else (b, a)
        parts = [p.strip() for p in re.split(r"\s+and\s+(?:the\s+)?|\s*,\s*", tgt) if p.strip()]
        if len(parts) > 1:
            return {"action": f"turn_{on}", "target": tgt, "targets": parts}
        return {"action": f"turn_{on}", "target": tgt}
    m = re.match(r"^(?:set|dim|brighten|put) (?:the )?(.+?) (?:to|at) (\w+) ?(?:%|percent)?$", t)
    if m and re.search(r"\b(light|lights|lamp|lamps)\b", m.group(1)) and _num(m.group(2)) is not None:
        return {"action": "brightness", "target": m.group(1), "value": _num(m.group(2))}
    m = re.match(r"^(?:set )?(?:the )?(?:thermostat|heat|heating|ac|temperature|temp)(?: (?:in|for) (?:the )?(.+?))? to (\d+)(?: degrees)?$", t) \
        or re.match(r"^set (?:the )?(.+?) (?:thermostat|temperature|temp) to (\d+)(?: degrees)?$", t)
    if m:
        return {"action": "temperature", "target": m.group(1) or "", "value": int(m.group(2))}
    m = re.match(r"^(?:activate|turn on|start|run|set) (?:the )?(.+?) scene$", t) or re.match(r"^(?:activate|run) (?:scene )?(?:the )?(.+)$", t)
    if m:
        return {"action": "scene", "target": m.group(1)}
    m = re.match(r"^(?:set|open|close|put) (?:the )?(.+?(?:blinds?|shades?|curtains?|covers?)) (?:to )?(\w+) ?(?:%|percent)?(?: open)?$", t)
    if m and _num(m.group(2)) is not None:
        return {"action": "cover_position", "target": m.group(1), "value": _num(m.group(2))}
    m = re.match(r"^(open|close) (?:the )?(.+?(?:blinds?|shades?|curtains?))$", t)
    if m:
        return {"action": "cover_position", "target": m.group(2), "value": 100 if m.group(1) == "open" else 0}
    return None


def _domains_for(cmd: dict) -> tuple[str, ...]:
    return {"brightness": ("light",), "temperature": ("climate",), "scene": ("scene",),
            "cover_position": ("cover",)}.get(cmd["action"], ("light", "switch", "media_player"))


def _fz_names(s: dict) -> list[str]:
    a = s.get("attributes") or {}
    out = [s["entity_id"].split(".", 1)[1].replace("_", " "), str(a.get("friendly_name", ""))]
    out += [str(x) for x in s.get("_aliases") or []]
    return [n for n in {" ".join(re.findall(r"[a-z0-9]+", n.lower().replace("'", ""))) for n in out} if n]


def fuzzy_resolve(phrase: str, cands: list[dict], cmd: dict) -> tuple[list[str] | None, str | None]:
    """Mis-heard names ('duck hot' -> 'duck hut'): difflib similarity of the spoken phrase against every
    candidate's names (with and without the domain word). Strong + clear winner (>= OMI_HA_FUZZY_STRONG,
    0.8, and >= 0.08 ahead of the next entity) acts; a weaker best guess (>= 0.6) falls back to the agent
    with a 'confirm' reason so Bob asks first. Never fuzzy-picks garage/gate/lock entities."""
    import difflib
    if os.environ.get("OMI_HA_FUZZY", "1") in ("0", "false", "no") or not phrase or len(phrase) < 4:
        return None, None
    strong = float(os.environ.get("OMI_HA_FUZZY_STRONG", "0.8"))
    dw = re.compile(r"\b(lights?|lamps?|switch(?:es)?|fan|thermostat|scene|blinds?|shades?)\b")
    p2 = re.sub(r"\s+", " ", dw.sub(" ", phrase)).strip() or phrase
    scored = []
    for s in cands:
        if GARAGE.search(s["entity_id"]) or s["entity_id"].startswith(("lock.", "alarm_control_panel.")):
            continue
        best = 0.0
        for n in _fz_names(s):
            n2 = re.sub(r"\s+", " ", dw.sub(" ", n)).strip() or n
            best = max(best, difflib.SequenceMatcher(None, phrase, n).ratio(),
                       difflib.SequenceMatcher(None, p2, n2).ratio())
        scored.append((best, s["entity_id"]))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < 0.6:
        return None, None
    top, eid = scored[0]
    nxt = scored[1][0] if len(scored) > 1 else 0.0
    if top >= strong and top - nxt >= 0.08:
        return [eid], None
    return None, f"weak match '{phrase}' ~ {eid} ({top:.2f}); confirm with Damon before acting"


def resolve(cmd: dict, st: list[dict]) -> tuple[list[str] | None, str | None]:
    """-> (entities, None) or (None, fallback_reason). Exact unambiguous name match only."""
    doms = _domains_for(cmd)
    raw = cmd.get("target") or ""
    words = [w for w in re.findall(r"[a-z0-9]+", raw.lower()) if w not in STOP]
    words = [w[:-1] if w.endswith("s") and len(w) > 3 and w not in ("blinds", "shades", "curtains") else w for w in words]
    cands = [s for s in st if s.get("entity_id", "").split(".")[0] in doms and s.get("state") != "unavailable"]
    if cmd["action"] == "temperature" and not words:
        return ([cands[0]["entity_id"]], None) if len(cands) == 1 else (None, f"ambiguous thermostat ({len(cands)})")
    if not words:
        return None, "no target"
    # 1) exact name match ("office lights" -> light.office_lights). Lights beat switches with the same
    #    name (HA often exposes a relay as both); an object id equal to the phrase beats "_2" copies.
    phrase = " ".join(w for w in re.findall(r"[a-z0-9]+", raw.lower().replace("'", "")) if w not in ("the", "my", "a"))
    variants = {phrase, re.sub(r"s$", "", phrase), phrase + "s"}

    # 0) an HA entity alias / registry name equal to the phrase wins outright ("media room receiver" ->
    #    the Yamaha, never an offline Onkyo copy). Only available entities are candidates.
    al = [s for s in cands if any(_norm(a) in variants for a in s.get("_aliases") or [])]
    if len(al) == 1:
        return [al[0]["entity_id"]], None

    def nm(s):
        return " ".join(re.findall(r"[a-z0-9]+", str((s.get("attributes") or {}).get("friendly_name", "")).lower().replace("'", "")))
    for dom in doms:
        ex = [s for s in cands if s["entity_id"].startswith(dom + ".") and
              (nm(s) in variants or s["entity_id"].split(".", 1)[1].replace("_", " ") in variants)]
        if ex:
            oid = [s for s in ex if s["entity_id"].split(".", 1)[1].replace("_", " ") in variants]
            return [(oid or ex)[0]["entity_id"]], None

    def hay(s):
        n = str((s.get("attributes") or {}).get("friendly_name", "")).lower()
        extra = " ".join(_names(s)[1:] + [_norm(s.get("_area"))])
        return re.sub(r"[^a-z0-9 ]", " ", f"{s['entity_id'].split('.', 1)[1].replace('_', ' ')} {n} {extra}")
    ws = [w.rstrip("s") for w in words]
    hits = [s for s in cands if all(re.search(rf"\b{re.escape(w)}", hay(s)) for w in ws)]
    if not hits:
        fz, why = fuzzy_resolve(phrase, cands, cmd)
        if fz:
            return fz, None
        return None, why or f"no entity for '{raw}'"
    # an area/group phrase ("kitchen lights") may legitimately hit several lights: allow up to 6 lights
    if len(hits) == 1:
        return [hits[0]["entity_id"]], None
    lights = [s for s in hits if s["entity_id"].startswith("light.")]
    if cmd["action"] in ("turn_on", "turn_off", "brightness") and len(lights) == len(hits) <= 6:
        return [s["entity_id"] for s in lights], None
    return None, f"ambiguous '{raw}' ({len(hits)} matches)"


def _name(eid: str, st: list[dict]) -> str:
    for s in st:
        if s.get("entity_id") == eid:
            return str((s.get("attributes") or {}).get("friendly_name") or eid.split(".", 1)[1].replace("_", " "))
    return eid.split(".", 1)[1].replace("_", " ")


def plan(cmd: dict, ents: list[str], st: list[dict]) -> tuple[str, str, dict, str]:
    """-> (domain, service, data, spoken)."""
    nm = _name(ents[0], st) if len(ents) == 1 else (cmd.get("target") or "those").strip()
    a = cmd["action"]
    if a in ("turn_on", "turn_off"):
        doms = {e.split(".")[0] for e in ents}
        dom = doms.pop() if len(doms) == 1 else "homeassistant"
        return dom, a, {}, f"{nm} {a.split('_')[1]}."
    if a == "brightness":
        v = max(0, min(100, int(cmd["value"])))
        return ("light", "turn_off", {}, f"{nm} off.") if v == 0 else ("light", "turn_on", {"brightness_pct": v}, f"{nm} at {v} percent.")
    if a == "temperature":
        return "climate", "set_temperature", {"temperature": cmd["value"]}, f"{nm} set to {cmd['value']}."
    if a == "scene":
        return "scene", "turn_on", {}, f"{nm} on."
    v = max(0, min(100, int(cmd["value"])))
    return "cover", "set_cover_position", {"position": v}, f"{nm} at {v} percent." if v not in (0, 100) else f"{nm} {'open' if v else 'closed'}."


def fast(cmd: dict, *, device: str | None, turn_id: str | None, transcript: str | None, caller=None,
         st: list[dict] | None = None, source_event: dict | None = None) -> dict:
    """-> {handled: True, ok, spoken, ...} or {handled: False, fallback_reason}. Never raises."""
    if not configured() and st is None:
        return {"handled": False, "fallback_reason": "no HA config"}
    try:
        st = st if st is not None else states()
    except Exception as e:
        return {"handled": False, "fallback_reason": f"states: {type(e).__name__}"}
    st = annotate(st)
    if cmd.get("targets"):
        return _fast_multi(cmd, device=device, turn_id=turn_id, transcript=transcript, caller=caller, st=st,
                           source_event=source_event)
    ents, why = resolve(cmd, st)
    if not ents:
        return {"handled": False, "fallback_reason": why}
    dom, svc, data, spoken = plan(cmd, ents, st)
    if gate(dom, svc, ents, st):
        return {"handled": False, "fallback_reason": "gated"}
    from . import ledger
    done = state_holds(svc, ents, st, data)
    if done:
        ledger.already_done(source_event, f"{done}: {dom}.{svc} {','.join(ents)}")
        nm = _name(ents[0], st) if len(ents) == 1 else (cmd.get("target") or "those").strip()
        return {"handled": True, "ok": True, "already": done, "spoken": f"{nm} is {done}.",
                "service": f"{dom}.{svc}", "entities": ents, "data": data}
    r = call(dom, svc, data, entities=ents, path="fast", device=device, turn_id=turn_id,
             transcript=transcript, caller=caller)
    if not r.get("ok"):
        return {"handled": True, "ok": False, "error": r.get("error"), "spoken": "Couldn't reach Home Assistant.",
                "service": f"{dom}.{svc}", "entities": ents}
    return {"handled": True, "ok": True, "spoken": spoken, "service": f"{dom}.{svc}", "entities": ents,
            "data": data, "context_id": r.get("context_id")}


def _areas(st: list[dict]) -> list[str]:
    return sorted({_norm(s.get("_area")) for s in st if s.get("_area")} | {"media room", "loft"}, key=len, reverse=True)


def split_targets(cmd: dict, st: list[dict]) -> list[str]:
    """'the media room tv and the receiver' -> ['media room tv', 'media room receiver']: a later part
    without a room inherits the room named by an earlier part."""
    areas, cur, out = _areas(st), None, []
    for p in cmd.get("targets") or [cmd.get("target") or ""]:
        n = _norm(re.sub(r"^(the|my)\s+", "", p.strip()))
        a = next((x for x in areas if re.search(rf"\b{re.escape(x)}\b", n)), None)
        if a:
            cur = a
        elif cur:
            n = f"{cur} {n}"
        out.append(n)
    return out


def resolve_all(cmd: dict, st: list[dict]) -> tuple[list[tuple[str, list[str]]] | None, str | None]:
    res = []
    for t in split_targets(cmd, st):
        ents, why = resolve({**cmd, "target": t, "targets": None}, st)
        if not ents:
            return None, why
        res.append((t, ents))
    return res, None


def _fast_multi(cmd: dict, *, device, turn_id, transcript, caller, st, source_event) -> dict:
    res, why = resolve_all(cmd, st)
    if not res:
        return {"handled": False, "fallback_reason": why}
    ents = [e for _, es in res for e in es]
    for e in ents:
        if gate(e.split(".")[0], cmd["action"], [e], st):
            return {"handled": False, "fallback_reason": "gated"}
    svc = cmd["action"]
    todo = [e for e in ents if not state_holds(svc, [e], st)]
    word = svc.split("_")[1]
    names = " and ".join(_name(es[0], st) if len(es) == 1 else t for t, es in res)
    if not todo:
        return {"handled": True, "ok": True, "already": f"already {word}", "spoken": f"{names} already {word}.",
                "service": f"homeassistant.{svc}", "entities": ents}
    by_dom: dict = {}
    for e in todo:
        by_dom.setdefault(e.split(".")[0], []).append(e)
    ok, ctx = True, None
    for dom, es in by_dom.items():
        r = call(dom, svc, {}, entities=es, path="fast", device=device, turn_id=turn_id, transcript=transcript,
                 caller=caller)
        ok = ok and bool(r.get("ok"))
        ctx = ctx or r.get("context_id")
    if not ok:
        return {"handled": True, "ok": False, "spoken": "Couldn't reach Home Assistant.",
                "service": f"homeassistant.{svc}", "entities": ents}
    return {"handled": True, "ok": True, "spoken": f"{names} {word}.", "service": f"homeassistant.{svc}",
            "entities": ents, "context_id": ctx}


def dry_run(text: str, st: list[dict] | None = None) -> dict:
    """Resolve-only: what a voice command would do, without calling HA services."""
    from . import musicmove
    mm = musicmove.classify(text)
    if mm:
        return {"kind": "music_move", "cmd": mm, "plan": musicmove.plan(mm, dry=True)}
    cmd = classify(text)
    if not cmd:
        return {"kind": None}
    st = annotate(st if st is not None else states())
    if cmd.get("targets"):
        res, why = resolve_all(cmd, st)
        return {"kind": "ha", "cmd": cmd, "resolved": [{"target": t, "entities": e} for t, e in res or []],
                "fallback_reason": why}
    ents, why = resolve(cmd, st)
    return {"kind": "ha", "cmd": cmd, "entities": ents, "fallback_reason": why,
            "plan": list(plan(cmd, ents, st)) if ents else None}


def reset() -> None:  # tests
    with _lock:
        _bob_ctx.clear()
        _logged.clear()
        _retain_q.clear()
    _states_cache.update(t=0.0, states=[])
    _meta_cache.update(t=0.0, meta={})


def enabled() -> bool:
    return os.environ.get("OMI_HA_FASTPATH", "1").lower() in ("1", "true", "yes", "on")
