"""#97: shape-aware endpoint timing (env-tunable) and the grace-window merge."""
import threading

from omi_pipeline import responder


def _w(q, unfinished=False):
    return {"detected_at": 0.0, "parts": [], "unfinished": unfinished, "question": q}


def test_shapes():
    assert responder.question_shape(_w("what's on my calendar today?")) == "complete"
    assert responder.question_shape(_w("Turn on the kitchen lights.")) == "complete"
    assert responder.question_shape(_w("Okay so.")) == "open"
    assert responder.question_shape(_w("turn off the")) == "unfinished"
    assert responder.question_shape(_w("tell me about...")) == "unfinished"
    assert responder.question_shape(_w("what is the", unfinished=True)) == "unfinished"


def test_waits_default_and_env(monkeypatch):
    for k in ("OMI_WAKE_COMPLETE_S", "OMI_WAKE_QUIET_S", "OMI_WAKE_UNFINISHED_S"):
        monkeypatch.delenv(k, raising=False)
    assert (responder.endpoint_wait("complete"), responder.endpoint_wait("open"),
            responder.endpoint_wait("unfinished")) == (0.5, 1.2, 3.0)
    monkeypatch.setenv("OMI_WAKE_COMPLETE_S", "0.8")
    assert responder.endpoint_wait("complete") == 0.8


def test_complete_sentence_ends_after_half_second(monkeypatch):
    monkeypatch.delenv("OMI_WAKE_COMPLETE_S", raising=False)
    ch = [{"start": 0, "end": 2, "transcribed_at": 2.1, "received_at": 2.0}]
    w = _w("what's on my calendar today?")
    assert responder.endpoint_reason(w, ch, 2.4) is None
    assert responder.endpoint_reason(w, ch, 2.6) == "silence"
    w2 = _w("turn off the")
    assert responder.endpoint_reason(w2, ch, 4.5) is None
    assert responder.endpoint_reason(w2, ch, 5.1) == "silence"


def test_grace_merge_cancels_uncommitted_turn(monkeypatch):
    monkeypatch.setenv("OMI_WAKE_GRACE_S", "1.5")
    monkeypatch.setattr(responder, "_log", lambda rec: None)
    ctl = {"cancel": threading.Event(), "committed": False}
    w = {"_key": "d|c|1", "question": "what's the weather."}
    responder._inflight["dg"] = {"k": "d|c|1", "base": "d|c|1", "q": w["question"], "at": 10.0, "ctl": ctl, "n": 0}
    try:
        assert responder._grace_merge("dg", "d|c|1", w, 10.5) is None  # nothing new
        w2 = {**w, "question": "what's the weather. In Seattle?"}
        assert responder._grace_merge("dg", "d|c|1", w2, 12.0) is None  # past the window
        k = responder._grace_merge("dg", "d|c|1", w2, 11.0)
        assert k == "d|c|1:g1" and ctl["cancel"].is_set()
        rec = {}
        assert responder._graced({"_grace": ctl}, rec) is True and rec["kind"] == "merged"
    finally:
        responder._inflight.pop("dg", None)


def test_committed_turn_is_not_merged():
    ctl = {"cancel": threading.Event(), "committed": False}
    assert responder._graced({"_grace": ctl}, {}) is False and ctl["committed"]
    responder._inflight["dh"] = {"k": "a", "base": "a", "q": "x.", "at": 0.0, "ctl": ctl, "n": 0}
    try:
        assert responder._grace_merge("dh", "a", {"_key": "a", "question": "x. and more words"}, 0.5) is None
    finally:
        responder._inflight.pop("dh", None)
