import json
from pathlib import Path

import pytest

from omi_pipeline import oura


def frame(tag: int, ts: int, body: bytes) -> str:
    payload = ts.to_bytes(4, "little") + body
    return (bytes([tag, len(payload)]) + payload).hex()


def test_hrv_decode():
    ev = oura.decode_frame(frame(0x5D, 1234, bytes([55, 40, 60, 32])))
    assert ev["name"] == "hrv_event"
    assert ev["ring_ts_ds"] == 1234
    assert ev["decoded"] == {"hr_bpm": [55, 60], "rmssd_ms": [40, 32], "interval_min": 5}


def test_temp_activity_sleep_decode():
    t = oura.decode_frame(frame(0x46, 1, (3512).to_bytes(2, "little", signed=True)))
    assert t["decoded"] == {"temps_c": [35.12]}
    a = oura.decode_frame(frame(0x50, 1, bytes([2, 10, 0x81])))
    assert a["decoded"] == {"state": 2, "met": [1.0, 13.0]}
    s = oura.decode_frame(frame(0x5A, 1, bytes([0, 0b00011011])))
    assert s["decoded"]["phases"] == ["deep", "light", "rem", "awake"]


def test_unknown_tag_kept_raw_and_malformed_counted(tmp_path):
    good = frame(0x99, 7, b"\x01\x02")
    out = oura.ingest(tmp_path, "pixel", {"ring": "EB7FBD8652F8", "battery_percent": 63,
                                           "cursor_from": 0, "cursor_to": 8, "frames": [good, "zz", "0102"]})
    assert out["stored"] == 1 and out["malformed"] == 2
    files = list((tmp_path / "oura").glob("events-*.jsonl"))
    rec = json.loads(files[0].read_text().splitlines()[0])
    assert rec["events"][0]["raw"] == "0102" and "decoded" not in rec["events"][0]
    assert oura.latest(tmp_path)["battery_percent"] == 63


def test_rejects_non_list_frames(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        oura.ingest(tmp_path, "pixel", {"frames": "nope"})


def test_live_hr_validates_and_stores(tmp_path):
    import time as _t
    from omi_pipeline import oura as _o
    now = _t.time()
    live = [{"t": now - 5, "bpm": 61}, {"t": now, "bpm": 300}, {"t": 5, "bpm": 60}, {"t": now, "bpm": True}, "x"]
    assert _o.live_hr(live) == [{"t": now - 5, "bpm": 61}]
    assert _o.live_hr(None) == []
    out = _o.ingest(tmp_path, "phone", {"frames": [], "ring": "R", "live_hr": live})
    assert out["live_hr"] == 1
    line = next((tmp_path / "oura").glob("events-*.jsonl")).read_text()
    assert '"live_hr"' in line


R5 = json.loads((Path(__file__).parent / "fixtures" / "oura_r5_night_2026-12-14.json").read_text())


def test_ring5_spo2_r_pi_real_rows():
    from omi_pipeline import health_db
    rows = [r for r in R5 if r["tag"] == 0x8B]
    assert rows
    for r in rows:
        d = oura.DECODERS[0x8B](bytes.fromhex(r["body"]))
        assert len(d["r"]) == 4 and 90 <= d["spo2_percent"] <= 100
        out = list(health_db.samples({"tag": 0x8B, "ring_ts_ds": r["ring_ts_ds"], "decoded": d},
                                     (r["ts"], r["ring_ts_ds"], True)))
        assert out[0][0] == "spo2" and out[0][1]["ts"].timestamp() == pytest.approx(r["ts"])
    assert oura.spo2_from_r(0.0) == 100.0 and oura.spo2_from_r(2.0) == 85.0


def test_ring5_bedtime_period_real_row():
    from omi_pipeline import health_db
    r = next(r for r in R5 if r["tag"] == 0x76)
    d = oura.DECODERS[0x76](bytes.fromhex(r["body"]))
    (table, row), = health_db.samples({"tag": 0x76, "ring_ts_ds": r["ring_ts_ds"], "decoded": d},
                                      (r["ts"], r["ring_ts_ds"], False))
    assert table == "sleep_period"
    assert row["start_ts"].isoformat()[:16] == "2026-12-14T06:38"  # 22:38 PST
    assert row["end_ts"].isoformat()[:16] == "2026-12-14T14:02"    # 06:02 PST
    assert 440 <= (row["end_ts"] - row["start_ts"]).total_seconds() / 60 <= 450
