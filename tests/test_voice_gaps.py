import time
from datetime import datetime
from zoneinfo import ZoneInfo

from omi_pipeline import speak, trivia, turns
from omi_pipeline.watcher import Watcher

NOW = datetime(2026, 12, 4, 16, 10, tzinfo=ZoneInfo("America/Los_Angeles"))


def test_trivia_time_date():
    assert trivia.answer("What time is it?", NOW) == "It's 4:10 PM."
    assert trivia.answer("Hey Bob, what's the time", NOW) == "It's 4:10 PM."
    assert trivia.answer("what's the date today?", NOW) == "It's Friday, December 4."
    assert trivia.answer("what day is it", NOW) == "It's Friday."
    assert trivia.answer("what time is it in Tokyo?", NOW) is None
    assert trivia.answer("what time does the store close", NOW) is None
    assert trivia.answer("pause my Spotify", NOW) is None


def test_watcher_first_sight_settle0(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x" * 10)
    seen = []
    w = Watcher(tmp_path, handler=lambda f: seen.append(f.name) or {"status": "transcribed"}, settle=0, atomic=True)
    assert w.scan() == ["a.ogg"]  # one scan, no second-look stability wait
    assert w.scan() == []
    (tmp_path / "b.ogg").write_bytes(b"")
    (tmp_path / ".c.ogg.part").write_bytes(b"x")
    assert w.scan() == []


def test_watcher_settle_still_two_looks(tmp_path):
    (tmp_path / "a.ogg").write_bytes(b"x" * 10)
    w = Watcher(tmp_path, handler=lambda f: {"status": "transcribed"}, settle=0.0001)
    assert w.scan() == []
    time.sleep(0.01)
    assert w.scan() == ["a.ogg"]


def test_reply_expires_clean(monkeypatch):
    monkeypatch.setenv("OMI_SPEAK_REPLY_TTL_S", "30")
    monkeypatch.setattr(speak, "_on_expired", lambda it, now: speak.expired_log.append({"id": it["id"]}))
    it = speak.enqueue("devx", "Paused.", source="voice-media")
    it["queued_at"] -= 31
    assert speak.next_item("devx", 0) is None
    assert speak.expired_log[-1]["id"] == it["id"]
    it2 = speak.enqueue("devx", "Paused.", source="voice-media")
    it2["queued_at"] -= 10
    assert speak.next_item("devx", 0)["id"] == it2["id"]  # reconnect within window -> delivered


def test_turn_closes_speech_expired():
    assert callable(turns.on_expired)
    turns.on_expired({"id": "nope"}, 1.0)  # unknown item: no-op


def test_async_save_writes_compact_state(tmp_path):
    import json as _j
    (tmp_path / "a.ogg").write_bytes(b"x" * 10)
    w = Watcher(tmp_path, handler=lambda f: {"status": "transcribed"}, settle=0, atomic=True, async_save=True)
    assert w.scan() == ["a.ogg"]
    for _ in range(50):
        p = tmp_path / ".omi-state.json"
        if p.exists():
            break
        time.sleep(0.05)
    w.flush()
    raw = (tmp_path / ".omi-state.json").read_text()
    assert "\n" not in raw and _j.loads(raw)["a.ogg"]["status"] == "transcribed"


# ---- fix 3 (#98): agent turns from the logs that now take the fast path
import pytest as _pt
from omi_pipeline import haact as _ha, media as _me, mode as _mo, status as _st


@_pt.mark.parametrize("q,exp", [
    ("turn Turn off the duck hut light.", "duck hut light"),
    ("go ahead and turn out the duck hot light.", "duck hot light"),
])
def test_fix3_ha_phrasings(q, exp):
    assert _ha.classify(q) == {"action": "turn_off", "target": exp}


@_pt.mark.parametrize("q", ["skip to the next track.", "skipping this track?"])
def test_fix3_skip(q):
    assert _me.classify(q) == {"cmd": "next"}


def test_fix3_mode_wanted_you_to():
    assert _mo.parse("I wanted you to turn off silent mode.")["mode"] == "normal"


@_pt.mark.parametrize("q,kind", [("how's the TV?", "entity"), ("what time? sunset tonight.", "sun"),
                                 ("when is sunrise", "sun"), ("what's the weather", "weather"),
                                 ("what's the temperature outside", "weather"), ("how's the weather looking", "weather")])
def test_fix3_status(q, kind):
    assert _st.classify(q)["kind"] == kind


@_pt.mark.parametrize("q", ["what is the temperature in the office", "how is my day going", "how's the project"])
def test_fix3_status_negatives(q):
    assert _st.classify(q) is None


def test_fix3_sun_and_weather_answers():
    st = [{"entity_id": "sun.sun", "state": "below_horizon", "attributes": {"next_setting": "2026-12-15T00:47:00+00:00",
                                                                            "next_rising": "2026-12-15T15:44:00+00:00"}},
          {"entity_id": "weather.forecast_home", "state": "partlycloudy", "attributes": {"temperature": 47.6}}]
    assert _st.answer({"kind": "sun", "which": "sunset"}, st).startswith("Next sunset is at ")
    assert _st.answer({"kind": "weather"}, st) == "Partly cloudy, 48 degrees."
    assert _st.answer({"kind": "weather"}, st[:1]) is None
