"""Hey Bob endpointing over 10 s chunks (live failures 2026-11-30 11:46-11:52)."""
from omi_pipeline import recent as R, responder

T0 = 1_800_000_000.0
LAG = 3.0  # transcription lag after a chunk ends

import pytest


@pytest.fixture(autouse=True)
def _legacy_10s_chunk_timers(monkeypatch):
    # these cases model the old 10 s phone chunks; the 2 s-chunk defaults (max 10 s, quiet 2 s, unfinished 4 s)
    # are covered in test_fast_endpoint.py
    monkeypatch.setenv("OMI_WAKE_UNFINISHED_S", "14")
    monkeypatch.setenv("OMI_WAKE_MAX_S", "30")
    monkeypatch.setenv("OMI_WAKE_QUIET_S", "4")
    monkeypatch.setenv("OMI_WAKE_COMPLETE_S", "4")  # pre-#97 single quiet timer


def ch(i, text, lag=LAG, **kw):
    s = T0 + 10 * i
    return {"name": f"c{i}", "device": "d", "start": s, "end": s + 10, "text": text,
            "transcribed_at": s + 10 + lag, "music": False, "wake": R.has_wake(text), **kw}


def arrived(cs, now):
    return [c for c in cs if c["transcribed_at"] <= now]


def answer_at(cs, until=120):
    """First tick (1 s) at which the responder would fire, and the question it would send."""
    t = cs[0]["start"]
    while t < T0 + until:
        got = arrived(cs, t)
        w = R.find_wake(got)
        if responder.ready(w, got, t):
            return t, w["question"]
        t += 1
    return None, None


def test_dwarf_names_joined_across_chunks():
    cs = [ch(0, "Hey, Bob, why were you just suggesting..."), ch(1, "dwarf names."), ch(2, "")]
    t, q = answer_at(cs)
    assert q == "why were you just suggesting... dwarf names."
    # not mid-sentence after chunk 0: 4 s quiet after "dwarf names." is transcribed
    assert t == T0 + 20 + LAG + 4 + 1


def test_empty_follow_up_ends_immediately():
    cs = [ch(0, "Hey Bob, why were you just suggesting"), ch(1, "dwarf names", lag=1), ch(2, "", lag=1)]
    t, q = answer_at(cs)
    assert q == "why were you just suggesting dwarf names"
    assert t == T0 + 30 + 1


def test_unfinished_text_waits_for_next_chunk_even_when_slow():
    cs = [ch(0, "Hey Bob, what's the name of the"), ch(1, "guy who fixed the roof?", lag=8)]
    t, q = answer_at(cs)
    assert q == "what's the name of the guy who fixed the roof?"
    assert t == T0 + 20 + 8 + 4 + 1  # quiet window after the second chunk is transcribed


def test_finished_sentence_answers_after_quiet_window():
    cs = [ch(0, "talking. Hey Bob, what time is it?")]
    t, q = answer_at(cs)
    assert q == "what time is it?"
    assert t == T0 + 10 + LAG + 4 + 1


def test_three_chunk_question_and_playback_excluded():
    cs = [ch(0, "Hey Bob, can you tell me what we decided"), ch(1, "Sorry, digging.", bob_playback=True),
          ch(2, "about the kitchen tiles yesterday?"), ch(3, "uh")]
    t, q = answer_at(cs)
    assert q == "can you tell me what we decided about the kitchen tiles yesterday?"
    assert "digging" not in q


def test_hard_cap():
    cs = [ch(0, "Hey Bob, so")] + [ch(i, f"and then part {i}") for i in range(1, 8)]
    t, q = answer_at(cs)
    # detection is anchored near where "Hey Bob" was actually said (chunk end - text/cps, not chunk start)
    assert t is not None and t <= T0 + 10 + 30 + LAG + 4 + 1
    assert "part 1" in q


def test_unfinished_helper():
    assert R.unfinished("why were you just suggesting...")
    assert R.unfinished("what is the")
    assert not R.unfinished("dwarf names.")
    assert not R.unfinished('what time is it?"')
    assert R.near_empty("") and R.near_empty(" uh ") and not R.near_empty("dwarf names")


def _ack_run(cs, until=120, be_ready=True):
    """Return (first ack tick, ready tick) using ack_due/ready over 1 s ticks."""
    t, ack = cs[0]["start"], None
    while t < T0 + until:
        got = arrived(cs, t)
        w = R.find_wake(got)
        if be_ready and responder.ready(w, got, t):
            return ack, t
        if ack is None and responder.ack_due(w, got, t):
            ack = t
        t += 1
    return ack, None


def test_early_ack_fires_before_endpoint():
    cs = [ch(0, "Hey Bob, what time is it?")]
    ack, t = _ack_run(cs)
    assert ack == T0 + 10 + LAG + 2  # first 1 s tick >= 1.5 s after transcription
    assert t == T0 + 10 + LAG + 4 + 1  # endpoint unchanged


def test_early_ack_ignores_playback_and_empty():
    cs = [ch(0, "Hey Bob, can you tell me"), ch(1, "Sorry, digging.", bob_playback=True)]
    w = R.find_wake(cs)
    # playback chunk arrived recently; ack is timed from the user chunk, playback never the trigger
    assert responder.ack_due(w, cs, cs[0]["transcribed_at"] + 2)
    only_pb = [dict(ch(0, "Hey Bob, what's up?")), ch(1, "", bob_playback=True)]
    w2 = R.find_wake(only_pb)
    assert not responder.ack_due(w2, only_pb, only_pb[0]["transcribed_at"] + 1)
    assert not responder.ack_due(None, [], T0)


def test_stitch_pending_holds_silence_endpoint():
    # cli writes chunk.json before the stitch ASR finishes; agent questions wait for the stitch
    cs = [ch(0, "Hey Bob, what's the weather today?", lag=0), ch(1, "", lag=0, eou=True, wake_stitch_pending=True)]
    w = R.find_wake(cs)
    assert responder.endpoint_reason(w, cs, T0 + 30) is None
    cs[1]["wake_stitch_pending"] = False
    assert responder.endpoint_reason(w, cs, T0 + 30) is not None
