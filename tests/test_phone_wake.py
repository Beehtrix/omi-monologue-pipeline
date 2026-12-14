"""07:44 2026-12-14: phone wake fired, STT lost "Hey Bob" -> turn must still open."""
import json
import time

from omi_pipeline import recent as R, responder

T = time.time() - 60  # find_wake only looks at recent wakes


def _w(arch, name, start, end, text, **kw):
    import datetime as dt
    name = dt.datetime.fromtimestamp(start).strftime("%Y%m%d-%H%M%S")  # load() bisects on name time
    (arch / f"omi-omi-phone-{name}.chunk.json").write_text(json.dumps(
        {"device": "omi-phone", "start": start, "end": end, "transcript": text, "received_at": end + 1, **kw}))


def test_phone_wake_without_text_wake(tmp_path):
    _w(tmp_path, "20261214-074300", T - 60, T - 20, "some ambient talk about lunch.")
    _w(tmp_path, "20261214-074405", T, T + 38.4, "", turn=True)
    _w(tmp_path, "20261214-074444", T + 39, T + 41, "Paused by Spotify.", turn=True)
    _w(tmp_path, "20261214-074446", T + 41, T + 41.04, "", turn=True, eou=True)
    cs = R.load(tmp_path, T - 100, T + 60)
    w = R.find_wake(cs)
    assert w and w["chunk"] and w["question"] == "Paused by Spotify."
    assert "lunch" in w["context"]
    assert responder.endpoint_reason(w, [c for c in cs if c["start"] >= T], T + 43) in ("eou", "silence")


def test_text_wake_in_run_wins(tmp_path):
    _w(tmp_path, "20261214-074405", T, T + 5, "Hey Bob, what time is it?", turn=True)
    _w(tmp_path, "20261214-074410", T + 5, T + 6, "", turn=True, eou=True)
    w = R.find_wake(R.load(tmp_path, T - 10, T + 60))
    assert w["question"] == "what time is it?"


def test_no_turn_no_wake(tmp_path, monkeypatch):
    _w(tmp_path, "20261214-074444", T, T + 2, "Paused by Spotify.")
    assert R.find_wake(R.load(tmp_path, T - 10, T + 60)) is None
    _w(tmp_path, "20261214-074450", T + 3, T + 5, "Pause it.", turn=True)
    monkeypatch.setenv("OMI_PHONE_WAKE", "0")
    R._CHUNKS.clear() if hasattr(R, "_CHUNKS") else None
    assert R.find_wake(R.load(tmp_path, T - 10, T + 60)) is None
