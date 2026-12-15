"""16:06 2026-12-14 'Pause my Spotify': the phone now posts the command/eou chunk before the big
pre-roll chunk (upload priority), so turn chunks arrive out of order on the server."""
import json
import time

from omi_pipeline import recent as R, responder
from omi_pipeline.ingest import _turn_meta

T = time.time() - 60
WAKE_MS = int((T + 10) * 1000)


def _w(arch, start, end, text, suffix="", **kw):
    import datetime as dt
    name = dt.datetime.fromtimestamp(start).strftime("%Y%m%d-%H%M%S") + suffix
    fn = f"omi-omi-phone-{name}.chunk.json"
    (arch / fn).write_text(json.dumps(
        {"device": "omi-phone", "start": start, "end": end, "transcript": text, "received_at": end + 1, **kw}))
    R.note(arch, fn)  # the transcriber does this for every new chunk.json


def _cmd(arch):  # post-wake command chunk with eou: arrives first
    _w(arch, T + 10, T + 11.9, "Pause my Spotify.", turn=True, eou=True, wake_ms=WAKE_MS, preroll=False)


def _pre(arch, text="Hey Bob."):  # pre-roll ending at the wake word: arrives ~8 s later
    _w(arch, T + 8, T + 10, text, turn=True, wake_ms=WAKE_MS, preroll=True)


def test_eou_before_preroll_answers_from_command_chunk(tmp_path):
    _cmd(tmp_path)
    cs = R.load(tmp_path, T - 10, T + 60)
    w = R.find_wake(cs)
    assert w and w["question"] == "Pause my Spotify."
    assert w["wake_ms"] == WAKE_MS and abs(w["detected_at"] - (T + 10)) < 0.01
    assert responder.endpoint_reason(w, [c for c in cs if c["start"] >= T + 10], T + 12.5) == "eou"


def test_late_preroll_keeps_same_turn_key(tmp_path):
    _cmd(tmp_path)
    k1 = responder._key("omi-phone", R.find_wake(R.load(tmp_path, T - 10, T + 60)))
    for text in ("Hey Bob.", ""):  # text wake or STT lost it: either way the same turn
        _pre(tmp_path, text)
        cs = R.load(tmp_path, T - 10, T + 60)
        assert cs[0].get("preroll") is True  # sorted by audio time, not arrival
        w = R.find_wake(cs)
        assert w["question"] == "Pause my Spotify."
        assert responder._key("omi-phone", w) == k1  # finished turn is not re-opened/duplicated


def test_preroll_tie_sorts_first(tmp_path):
    _w(tmp_path, T + 10, T + 11, "Pause my Spotify.", suffix="-2", turn=True, eou=True,
       wake_ms=WAKE_MS, preroll=False)
    _w(tmp_path, T + 10, T + 10.5, "Hey Bob.", turn=True, wake_ms=WAKE_MS, preroll=True)
    cs = R.load(tmp_path, T - 10, T + 60)
    assert [c.get("preroll") for c in cs] == [True, False]
    assert R.find_wake(cs)["question"] == "Pause my Spotify."


def test_old_phone_without_preroll_flag_unchanged(tmp_path):
    _w(tmp_path, T + 10, T + 11.9, "Pause my Spotify.", turn=True, eou=True)
    w = R.find_wake(R.load(tmp_path, T - 10, T + 60))
    assert w["question"] == ""  # wake still at the END of the first turn chunk (legacy pre-roll)
    assert ":wake:" not in responder._key("omi-phone", w)


def test_turn_meta_parsing():
    assert _turn_meta({"wake_ms": "1765757160123", "preroll": "1"}) == {"wake_ms": 1765757160123, "preroll": True}
    assert _turn_meta({"wake_ms": "5", "preroll": "false"}) == {"wake_ms": 5, "preroll": False}
    assert _turn_meta({}) == {"wake_ms": 0}
