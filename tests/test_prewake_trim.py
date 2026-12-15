"""Long pre-wake chunk regression (2026-12-15 14:27:46 'Next Track'): the phone's pre-roll chunk
1797373645_21_001939_1797373666701.lp16 held ~21.7 s of audio before the wake and was stitched
whole -> whisper kept the chatter and the turn endpointed ~22 s after wake. The fast 14:28:08 turn
had a 10 s pre-roll."""
import json
import time

import pytest

from omi_pipeline import responder, turns, wakestitch as W

SLOW = "1797373645_21_001939_1797373666701.lp16"
NEXT = "1797373666_21_001940_1797373666701.lp16"
WAKE_MS = 1797373666701


def test_phone_chunk_name():
    assert W.phone_chunk_name(SLOW) == {"start": 1797373645, "wake_ms": WAKE_MS, "prewake_s": 21.701}
    assert W.phone_chunk_name("omi-omi-phone-20261215-142725.ogg") is None


def test_wake_skip_trims_to_window(monkeypatch):
    p = W.phone_chunk_name(SLOW)
    assert W.wake_skip(p["start"], p["start"] + 22.0, p["wake_ms"]) == pytest.approx(21.701 - 1.75)
    monkeypatch.setenv("OMI_WAKE_STITCH_PREWAKE_S", "2")
    assert W.wake_skip(p["start"], p["start"] + 22.0, p["wake_ms"]) == pytest.approx(19.701)
    assert W.wake_skip(p["start"], p["start"] + 5.0, p["wake_ms"]) is None  # wake outside the chunk
    assert W.wake_skip(p["start"], p["start"] + 22.0, None) is None
    assert W.wake_skip(1797373665, 1797373675, WAKE_MS) == 0.0  # wake 1.7 s in: keep it all


def _write(arch, start, end, **kw):
    name = f"omi-omi-phone-{time.strftime('%Y%m%d-%H%M%S', time.localtime(start))}"
    (arch / f"{name}.ogg").write_bytes(b"")
    (arch / f"{name}.chunk.json").write_text(json.dumps(
        {"device": "omi-phone", "start": start, "end": end, **kw}))
    return name


@pytest.mark.parametrize("pre_text", ["so anyway the thing about the dog was Hey Bob", "so anyway the dog"])
def test_plan_uses_phone_wake_time(tmp_path, pre_text):
    """Pre-roll chunk with/without a transcribed wake phrase: skip comes from wake_ms, not text."""
    arch = tmp_path / "archive"
    arch.mkdir()
    s = W.phone_chunk_name(SLOW)["start"]
    w = _write(arch, s, s + 22.0, transcript=pre_text, wake_ms=WAKE_MS, preroll=True)
    nxt = W.phone_chunk_name(NEXT)["start"]
    seq = W.plan(arch, "omi-omi-phone-next", {"device": "omi-phone", "start": nxt + 1.0, "end": nxt + 3.0,
                                              "transcript": "Next track.", "wake_ms": WAKE_MS})
    assert seq and seq[0][0] == w
    assert seq[0][2] == pytest.approx(21.701 - 1.75)  # <= 1.75 s of pre-wake audio stitched


def _turn_chunks(t, eou_sent):
    turns.chunk("pre", device="p", chunk_recv=t + 2.4, chunk_sent=t + 2.3, wake_phone=t)
    turns.chunk("cmd", device="p", chunk_recv=t + 3.0, chunk_sent=eou_sent, wake_phone=t, eou=True)
    # the NEXT turn's pre-roll (contains this command's audio) must not set speech_end_est
    turns.chunk("next", device="p", chunk_recv=t + 21.6, chunk_sent=t + 22.1, wake_phone=t + 22.1)


@pytest.fixture
def tel(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    turns.reset()
    yield
    turns.reset()


def test_speech_end_from_eou_chunk(tel):
    t = WAKE_MS / 1000
    _turn_chunks(t, t + 2.9)
    tr = turns.start("p", {"chunk": "pre", "question": "Next track.", "wake_ms": WAKE_MS,
                           "endpoint_reason": "eou", "endpoint_debug": {"shape": "complete"}}, t + 22.5)
    assert tr["_t"]["speech_end_est"] == t + 2.9
    d = tr["endpoint_debug"]
    assert d["speech_end_src"] == "eou_chunk" and d["reason"] == "eou" and d["shape"] == "complete"
    assert d["speech_end_after_wake_s"] == pytest.approx(2.9)
    assert d["chunks"] == 2


def _w(t, q="so anyway the dog Hey Bob next track and the"):
    return {"detected_at": t, "question": q, "question_end": t + 3, "unfinished": True}


def test_eou_beats_messy_text_after_stitch():
    t = 1_800_000_000.0
    cs = [{"name": "pre", "start": t - 20, "end": t + 1, "received_at": t + 2},
          {"name": "cmd", "start": t + 1, "end": t + 3, "received_at": t + 3.2, "eou": True,
           "wake_stitch_pending": True}]
    w = _w(t)
    assert responder.endpoint_reason(w, cs, t + 4.8) is None  # stitch still pending: wait for it
    cs[1]["wake_stitch_pending"] = False
    assert responder.endpoint_reason(w, cs, t + 3.5) is None  # inside the eou grace
    assert responder.endpoint_reason(w, cs, t + 4.8) == "eou"  # messy unfinished text: no stall
    d = responder.endpoint_debug({**w, "endpoint_reason": "eou"}, cs, t + 4.8)
    assert d["eou_seen"] and not d["stitch_pending"] and d["since_eou_s"] == pytest.approx(1.6)
    assert d["shape"] == "unfinished" and d["newest"] == "cmd"
