import json
import time

import pytest

from omi_pipeline import responder, speak, voiceguard


@pytest.mark.parametrize("q", [
    "what's the weather tomorrow", "what did I add to the shopping list", "when is my dentist appointment",
    "can you tell me what time it is", "how many tasks are open", "is the garage door closed",
    "tell me about the next session", "who won the game last night",
])
def test_reads(q):
    assert voiceguard.classify(q) == "read"


@pytest.mark.parametrize("q", [
    "add milk to the shopping list", "delete the reminder", "buy more coffee", "send Sarah a message",
    "can you email the landlord", "please turn off the lights", "go ahead and merge the PR",
    "remind me to call mom", "could you order a pizza", "text Joe I'm late", "restart the cluster",
])
def test_actions(q):
    assert voiceguard.classify(q) == "action"


def test_shape_long():
    spoken, details = responder.shape("One. Two. Three. Four.")
    assert spoken == "One. Two." and "Four." in details
    spoken, details = responder.shape("Short answer.\n---DETAILS---\nmore")
    assert spoken == "Short answer." and details == "more"
    assert responder.shape("Just this.") == ("Just this.", None)


class Fake:
    def __init__(self, delay, text="It's sunny. Around twenty degrees."):
        self.delay, self.text, self.calls = delay, text, 0

    def answer(self, q, ctx, dev):
        self.calls += 1
        time.sleep(self.delay)
        return self.text


def _drain(dev):
    out = []
    while (it := speak.next_item(dev, 0)):
        out.append(it)
    return out


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_INTAKE_DIR", str(tmp_path))
    monkeypatch.delenv("OMI_TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.setenv("OMI_ANSWER_ACK_S", "0.2")
    yield


def test_action_never_reaches_backend(tmp_path):
    be = Fake(0)
    r = responder.handle("devA", {"question": "delete all my tasks", "chunk": "c"}, be)
    assert r["kind"] == "confirmation" and be.calls == 0
    assert voiceguard.confirmations()[-1]["question"] == "delete all my tasks"
    assert [i["source"] for i in _drain("devA")] == ["voice-confirm"]


def test_fast_answer_no_ack():
    r = responder.handle("devB", {"question": "what's the weather"}, Fake(0))
    assert r["kind"] == "answer" and not r.get("ack")
    assert [i["source"] for i in _drain("devB")] == ["voice-answer"]


def test_slow_answer_acks_first():
    r = responder.handle("devC", {"question": "what's the weather"}, Fake(0.5))
    assert r["ack"]
    assert [i["source"] for i in _drain("devC")] == ["voice-ack", "voice-answer"]


def test_check_dedupes(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_ANSWER_ENABLED", "1")
    arch = tmp_path / "archive"
    arch.mkdir()
    now = time.time()
    name = time.strftime("omi-devD-%Y%m%d-%H%M%S", time.localtime(now - 10))
    (arch / f"{name}.chunk.json").write_text(json.dumps(
        {"device": "devD", "start": now - 10, "end": now - 6, "transcript": "Hey Bob, what's on my calendar?"}))
    be = Fake(0)
    assert responder.check(arch, now=now, be=be) == []  # just transcribed: quiet window open
    assert len(responder.check(arch, now=now + 5, be=be)) == 1
    assert responder.check(arch, now=now + 6, be=be) == []


def test_disabled_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("OMI_ANSWER_ENABLED", raising=False)
    assert responder.check(tmp_path) == []


class _Resp:
    def __init__(self, body=b'{"ok": true, "runId": "r1"}'):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _oc_env(monkeypatch):
    monkeypatch.setenv("OMI_OPENCLAW_HOOK_URL", "http://gw:18789/")
    monkeypatch.setenv("OMI_OPENCLAW_HOOK_TOKEN", "t")


def test_openclaw_payload(monkeypatch):
    _oc_env(monkeypatch)
    seen = {}

    def fake(req, timeout=None):
        seen["url"], seen["body"], seen["auth"] = req.full_url, json.loads(req.data), req.headers["Authorization"]
        return _Resp()
    monkeypatch.setattr(responder.urllib.request, "urlopen", fake)
    fb = Fake(0)
    assert responder.OpenClawAnswer(fallback=fb).answer("what's on today", "ctx", "omi-phone") is None
    b = seen["body"]
    assert seen["url"] == "http://gw:18789/hooks/agent" and seen["auth"] == "Bearer t"
    assert b["agentId"] == "voice" and b["sessionKey"] == "hook:voice:damon" and b["sessionMode"] == "persistent"
    assert b["deliver"] is True and b["channel"] == "telegram" and b["to"] == "321403065"
    assert "omi__speak" in b["message"] and "curl" in b["message"]  # "never curl"
    assert "agent:main:telegram:direct:321403065" in b["message"] and "sessions_history" in b["message"]
    assert "Voice CAN act" in b["message"] and "READ-ONLY" not in b["message"] and fb.calls == 0


@pytest.mark.parametrize("err", ["http", "url", "notok"])
def test_openclaw_falls_back(monkeypatch, err):
    import urllib.error
    _oc_env(monkeypatch)

    def fake(req, timeout=None):
        if err == "http":
            raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, None)
        if err == "url":
            raise urllib.error.URLError("refused")
        return _Resp(b'{"ok": false, "error": "nope"}')
    monkeypatch.setattr(responder.urllib.request, "urlopen", fake)
    fb = Fake(0, "Fallback answer.")
    assert responder.OpenClawAnswer(fallback=fb).answer("q", "", "d") == "Fallback answer."
    assert fb.calls == 1


class Delegating:
    def __init__(self, speak_after=None):
        self.speak_after = speak_after

    def answer(self, q, ctx, dev):
        if self.speak_after is not None:
            def later():
                time.sleep(self.speak_after)
                speak.enqueue(dev, "Agent answer.", source="api")
            import threading
            threading.Thread(target=later, daemon=True).start()
        return None


def test_delegated_digging_when_silent():
    dev = "oc-silent"
    _drain(dev)
    rec = responder.handle(dev, {"question": "what's the weather", "chunk": "c", "detected_at": 1}, Delegating())
    assert rec["kind"] == "delegated" and rec.get("ack")
    assert [i["source"] for i in _drain(dev)] == ["voice-ack"]


def test_delegated_acks_immediately_then_agent_answers():
    dev = "oc-ack"
    _drain(dev)
    rec = responder.handle(dev, {"question": "plan my week", "chunk": "c", "detected_at": 2},
                           Delegating(speak_after=0.3))
    assert rec["kind"] == "delegated" and rec.get("ack")
    time.sleep(0.6)
    items = _drain(dev)
    assert items[0]["source"] == "voice-ack" and items[0]["text"] in responder.ACCEPTED
    assert [i["text"] for i in items[1:]] == ["Agent answer."]


def test_delegated_ack_silent_mode_not_spoken(monkeypatch):
    from omi_pipeline import mode
    monkeypatch.setattr(mode, "speech_allowed", lambda *a, **k: False)
    dev = "oc-silent"
    _drain(dev)
    responder.handle(dev, {"question": "plan my week", "chunk": "c", "detected_at": 2}, Delegating(speak_after=0.3))
    assert not [i for i in _drain(dev) if i["source"] == "voice-ack"]


def test_delegated_no_digging_when_agent_spoke(monkeypatch):
    monkeypatch.setenv("OMI_DELEGATED_ACK_S", "1.5")  # opt back into the old wait-then-ack timing
    dev = "oc-fast"
    _drain(dev)
    rec = responder.handle(dev, {"question": "what's the weather", "chunk": "c", "detected_at": 2},
                           Delegating(speak_after=0.05))
    assert rec["kind"] == "delegated" and not rec.get("ack")
    assert [i["text"] for i in _drain(dev)] == ["Agent answer."]


def _chunk(arch, dev, now, text, ago_end, **kw):
    name = time.strftime(f"omi-{dev}-%Y%m%d-%H%M%S", time.localtime(now - ago_end - 4))
    (arch / f"{name}.chunk.json").write_text(json.dumps(
        {"device": dev, "start": now - ago_end - 4, "end": now - ago_end, "transcript": text, **kw}))


def test_early_ack_once_then_answer(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_ANSWER_ENABLED", "1")
    monkeypatch.setenv("OMI_WAKE_QUIET_S", "4")  # timings below model the old 4 s quiet window
    monkeypatch.setenv("OMI_WAKE_COMPLETE_S", "4")
    arch = tmp_path / "archive"; arch.mkdir()
    dev = "devE"; _drain(dev)
    now = time.time()
    _chunk(arch, dev, now, "Hey Bob, what's on my calendar?", 0)
    be = Fake(0.5)
    assert responder.check(arch, now=now + 0.5, be=be) == [] and _drain(dev) == []
    assert responder.check(arch, now=now + 2, be=be) == []
    assert [i["source"] for i in _drain(dev)] == ["voice-ack"]
    assert responder.check(arch, now=now + 3, be=be) == [] and _drain(dev) == []  # one ack per wake
    assert len(responder.check(arch, now=now + 5, be=be)) == 1
    time.sleep(0.8)
    assert [i["source"] for i in _drain(dev)] == ["voice-answer"]  # no second digging line
    assert responder.answers()[-1]["early_ack"]


def test_no_early_ack_when_endpoint_already_done(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_ANSWER_ENABLED", "1")
    arch = tmp_path / "archive"; arch.mkdir()
    dev = "devF"; _drain(dev)
    now = time.time()
    _chunk(arch, dev, now, "Hey Bob, what's the weather?", 0)
    assert len(responder.check(arch, now=now + 5, be=Fake(0))) == 1  # answered at first look
    time.sleep(0.3)
    assert [i["source"] for i in _drain(dev)] == ["voice-answer"]
    assert responder.check(arch, now=now + 6, be=Fake(0)) == [] and _drain(dev) == []


# ---------------------------------------------------------------- voice media UX (2026-11-30)
@pytest.mark.parametrize("t", ["Yep.", "ok", "Yeah", "Thanks!", "got it", "Okay, thanks.", "thank you Bob"])
def test_short_ack_yes(t):
    assert responder.short_ack(t)


@pytest.mark.parametrize("t", ["Yep?", "yeah what's on my calendar", "ok skip the next one too", "what", "", "skip"])
def test_short_ack_no(t):
    assert not responder.short_ack(t)


class FakeMedia:
    def __init__(self):
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append(cmd)
        return {"ok": True, "service": "media_player.media_next_track", "entity": "media_player.spotify_damon",
                "data": {}, "spoken": "Skipped.", "track_before": "Song A - Band"}


def test_media_no_ack_and_fast(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_ANSWER_ENABLED", "1")
    monkeypatch.setenv("OMI_WAKE_QUIET_S", "4")  # timings below model the old 4 s quiet window
    fm = FakeMedia(); monkeypatch.setattr(responder.media, "execute", fm)
    arch = tmp_path / "archive"; arch.mkdir()
    dev = "devM"; _drain(dev)
    now = time.time()
    _chunk(arch, dev, now, "Hey Bob, skip?", 0)
    be = Fake(0)
    # complete fast-path command: endpoints on first look (fast_intent), no 1.5 s / 4 s wait
    assert len(responder.check(arch, now=now + 0.5, be=be)) == 1
    time.sleep(0.3)
    assert [i["source"] for i in _drain(dev)] == ["voice-media"]  # no digging line
    assert be.calls == 0 and len(fm.calls) == 1
    r = responder.answers()[-1]
    assert r["kind"] == "media" and r["track_before"] == "Song A - Band" and not r.get("ack")


def test_yep_after_media_suppressed(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_ANSWER_ENABLED", "1")
    monkeypatch.setattr(responder.media, "execute", FakeMedia())
    arch = tmp_path / "archive"; arch.mkdir()
    dev = "devY"; _drain(dev)
    now = time.time()
    responder.handle(dev, {"question": "skip", "chunk": "c1", "detected_at": now - 3})
    _drain(dev)
    _chunk(arch, dev, now, "Hey Bob, yep.", 0)
    be = Fake(0)
    assert responder.check(arch, now=now + 0.5, be=be) == [] and _drain(dev) == []
    assert len(responder.check(arch, now=now + 2, be=be)) == 1
    time.sleep(0.3)
    assert _drain(dev) == [] and be.calls == 0
    assert responder.answers()[-1]["kind"] == "suppressed"


def test_yep_long_after_is_not_suppressed(monkeypatch):
    dev = "devZ"; _drain(dev)
    assert not responder.suppressed(dev, {"question": "Yep.", "detected_at": time.time()})
    speak.enqueue(dev, "Skipped.", source="voice-media")
    assert responder.suppressed(dev, {"question": "Yep.", "detected_at": time.time() + 2})
    assert not responder.suppressed(dev, {"question": "Yep.", "detected_at": time.time() + 20})
    assert not responder.suppressed(dev, {"question": "what's playing", "detected_at": time.time() + 2})


def test_media_context_in_hook_prompt(monkeypatch):
    monkeypatch.setattr(responder.media, "execute", FakeMedia())
    monkeypatch.setattr(responder.media, "now_playing", lambda e: ("playing", "Song B - Band"))
    dev = "devP"
    responder.handle(dev, {"question": "skip", "chunk": "c2", "detected_at": time.time()})
    _drain(dev)
    p = responder.OpenClawAnswer().prompt("did that skip work", "", dev)
    assert "YOUR actions" in p and "first person" in p and "media_next_track" in p
    assert "Song A - Band" in p and "Song B - Band" in p
    assert "media_context" not in p and "Recent playback" not in responder.OpenClawAnswer().prompt("q", "", "other")


def test_media_context_window(monkeypatch):
    monkeypatch.setattr(responder.media, "now_playing", lambda e: (None, None))
    responder._log({"ts": time.time() - 600, "device": "d", "kind": "media", "question": "skip", "ok": True})
    assert responder.media_context("d") == ""


def test_media_once_across_pods(tmp_path, monkeypatch):
    """Rolling-update overlap: a 2nd pod (fresh in-memory _done) must not replay 'Play.'."""
    monkeypatch.setenv("OMI_ANSWER_ENABLED", "1")
    fm = FakeMedia(); monkeypatch.setattr(responder.media, "execute", fm)
    arch = tmp_path / "archive"; arch.mkdir()
    dev = "devD"; _drain(dev)
    now = time.time()
    _chunk(arch, dev, now, "Hey Bob, play.", 0)
    be = Fake(0)
    assert len(responder.check(arch, now=now + 2, be=be)) == 1
    responder._done.clear(); responder._acked.clear()  # other pod
    assert responder.check(arch, now=now + 5, be=be) == []
    assert responder.check(arch, now=now + 6, be=be) == []
    time.sleep(0.3)
    assert len(fm.calls) == 1


def test_claim(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_INTAKE_DIR", str(tmp_path))
    assert responder.claim("a") and not responder.claim("a") and responder.claim("b")


@pytest.mark.parametrize("q,g", [
    ("delete the reminder", True), ("buy more coffee", True), ("send Sarah a message", True),
    ("can you email the landlord", True), ("could you order a pizza", True), ("unlock the front door", True),
    ("add milk to the shopping list", False), ("remind me to call mom", False),
    ("let's go ahead and set up the OpenClaw Home Assistant plugin", False),
    ("go ahead and merge the PR", False), ("please turn off the lights", False),
    ("what's the weather tomorrow", False),
])
def test_gated(q, g):
    assert voiceguard.gated(q) is g
