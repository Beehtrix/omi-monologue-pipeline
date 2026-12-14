import json

import pytest

from omi_pipeline import metrics, responder, speak, turns


@pytest.fixture(autouse=True)
def tel(tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    turns.reset()
    yield tmp_path / "telemetry"
    turns.reset()


def rows(d):
    return [json.loads(x) for f in sorted(d.glob("turns-*.jsonl")) for x in f.read_text().splitlines()]


def test_media_turn_record_and_histograms(tel):
    turns.chunk("omi-p-1", device="p", chunk_recv=1796079985.0, wake_phone=1796079984.0,
                chunk_sent=1796079984.8, chars=25, asr_start=1796079985.1, asr_end=1796079985.5)
    turns.chunk("omi-p-2", device="p", chunk_recv=1796079987.0, chunk_sent=1796079986.9, chars=0)
    turns.start("p", {"chunk": "omi-p-1", "question": "skip this track"}, 1796079988.0)
    turns.mark("p", "dispatch", 1796079988.01)
    turns.mark("p", "action_done", 1796079988.4)
    turns.on_speak("p", {"id": "x1", "source": "voice-media", "queued_at": 1796079988.5})
    turns.annotate("p", {"kind": "media", "media_cmd": "next_track", "ok": True, "service": "media_player.media_next_track"})
    turns.on_tts("x1")
    turns.on_played("x1", 1796079990.0, 1796079990.6)
    (r,) = rows(tel)
    assert r["turn_id"] and r["path"] == "fast-media" and r["intent"] == "next_track" and r["result"]["ok"]
    assert r["transcript"] == "skip this track" and r["closed"] == "played" and r["errors"] == []
    t = r["t"]
    assert t["chunk_recv"] == 1796079985000 and t["speech_end_est"] == 1796079984800  # last chunk WITH text
    assert t["wake_phone"] == 1796079984000 and "tts_first_byte" in t
    assert r["from_recv_ms"]["action_done"] == 3400 and r["d_ms"]["endpoint"] == 2500
    assert r["timers"]["wake_quiet_s"] == 1.2 and "watch_settle_s" in r["timers"]
    out = "\n".join(turns.render())
    assert 'omi_voice_turn_seconds_bucket{until="action_done",le="4"} 1' in out
    assert 'omi_voice_stage_seconds_count{stage="endpoint"} 1' in out
    assert "omi_voice_stage_seconds" in metrics.render(None)
    assert turns.recent(5)[0]["turn_id"] == r["turn_id"]


def test_ack_and_timeout_and_suppressed(tel):
    turns.start("p", {"chunk": "none", "question": "q"}, 10.0)
    turns.on_speak("p", {"id": "a", "source": "voice-ack", "queued_at": 11.0})
    turns.flush(now=500.0)
    turns.start("p", {"chunk": "none", "question": "ok"}, 600.0)
    turns.annotate("p", {"kind": "suppressed", "reason": "short-ack"})
    a, b = rows(tel)
    assert a["closed"] == "timeout" and a["t"]["ack_queued"] == 11000 and "speak_queued" not in a["t"]
    assert b["closed"] == "suppressed" and b["path"] == "suppressed"


def test_speak_and_responder_log_hook(tel, tmp_path, monkeypatch):
    monkeypatch.setenv("OMI_INTAKE_DIR", str(tmp_path))
    turns.start("dev-t", {"chunk": "c", "question": "q"}, 1.0)
    it = speak.enqueue("dev-t", "Done.", source="voice-answer")
    assert turns._open["dev-t"]["speak_id"] == it["id"]
    responder._log({"device": "dev-t", "kind": "error", "error": "boom"})
    assert turns._open["dev-t"]["errors"] == ["boom"] and turns._open["dev-t"]["path"] == "agent"


def test_prune_keeps_30_days(tel):
    tel.mkdir()
    (tel / "turns-2026-01-01.jsonl").write_text("{}\n")
    (tel / "turns-2026-11-29.jsonl").write_text("{}\n")
    now = 1796079988.0  # 2026-11-30
    assert turns.prune(now) == ["turns-2026-01-01.jsonl"] and (tel / "turns-2026-11-29.jsonl").exists()
