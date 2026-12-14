import json
import os
import time
from datetime import datetime, timedelta, timezone

import pytest

from omi_pipeline import health_db, oura


def frame(tag: int, ts: int, body: bytes) -> str:
    payload = ts.to_bytes(4, "little") + body
    return (bytes([tag, len(payload)]) + payload).hex()


def batch(**kw):
    d = {"ring": "EB7FBD8652F8", "battery_percent": 63, "cursor_from": 0, "cursor_to": 3,
         "frames": [frame(0x5D, 1000, bytes([55, 40, 60, 32])),
                    frame(0x5A, 1100, bytes([0, 0b00011011])),
                    frame(0x99, 1200, b"\x01")]}
    d.update(kw)
    return d


def test_wall_time_from_anchor():
    t = health_db.wall(900, 1_000_000.0, 1000)  # 100 ds = 10 s before the anchor
    assert t == datetime.fromtimestamp(999_990.0, timezone.utc)


def test_anchor_exact_vs_estimated():
    ev = [{"ring_ts_ds": 5}, {"ring_ts_ds": 9}]
    assert health_db.anchor_for({"received": 10.0, "events": ev}) == (10.0, 9, True)
    assert health_db.anchor_for({"received": 10.0, "events": ev, "anchor_utc": 50, "anchor_ring_ds": 7}) == (50.0, 7, False)
    assert health_db.anchor_for({"received": 10.0, "events": []}) is None


def test_hrv_samples_step_back_from_event_time():
    ev = oura.decode_frame(frame(0x5D, 1000, bytes([55, 40, 60, 32])))
    rows = list(health_db.samples(ev, (3000.0, 1000, False)))
    assert [r[0] for r in rows] == ["heart_rate", "heart_rate"]
    assert rows[1][1]["ts"] == datetime.fromtimestamp(3000.0, timezone.utc)
    assert rows[0][1]["ts"] == datetime.fromtimestamp(2700.0, timezone.utc)
    assert rows[0][1]["bpm"] == 55 and rows[1][1]["rmssd_ms"] == 32


def test_disabled_without_env(tmp_path, monkeypatch):
    monkeypatch.delenv("HEALTH_DB_URL", raising=False)
    monkeypatch.delenv("HEALTH_PGHOST", raising=False)
    out = oura.ingest(tmp_path, "pixel", batch())
    assert "db" not in out
    assert health_db.prune(tmp_path, 0) == []  # never prune the only copy


def test_dsn_from_cnpg_env(monkeypatch):
    monkeypatch.delenv("HEALTH_DB_URL", raising=False)
    monkeypatch.setenv("HEALTH_PGHOST", "health-pgsql-rw")
    monkeypatch.setenv("HEALTH_PGPASSWORD", "x")
    assert health_db.dsn() == "host=health-pgsql-rw port=5432 dbname=health user=health password=x"


def test_prune_keeps_recent_and_pending(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALTH_DB_URL", "postgresql://unused")
    d = tmp_path / "oura"
    d.mkdir()
    for day in ("2026-01-01", "2026-01-02", "2026-12-01"):
        (d / f"events-{day}.jsonl").write_text("")
    (d / "db-pending-2026-01-02").touch()
    now = datetime(2026, 12, 8, tzinfo=timezone.utc).timestamp()
    assert health_db.prune(tmp_path, 90, now) == ["events-2026-01-01.jsonl"]
    assert (d / "events-2026-01-02.jsonl").exists() and (d / "events-2026-12-01.jsonl").exists()


def test_failed_db_write_marks_day_pending(tmp_path, monkeypatch):
    monkeypatch.setenv("HEALTH_DB_URL", "postgresql://x@127.0.0.1:1/none?connect_timeout=1")
    out = oura.ingest(tmp_path, "pixel", batch())
    assert out["stored"] == 3 and "error" in out["db"]
    assert list((tmp_path / "oura").glob("db-pending-*"))


PG = os.environ.get("HEALTH_TEST_DB_URL")


@pytest.mark.skipif(not PG, reason="HEALTH_TEST_DB_URL not set")
def test_roundtrip_idempotent_and_backfill(tmp_path, monkeypatch):
    import psycopg
    monkeypatch.setenv("HEALTH_DB_URL", PG)
    health_db._ready.clear()
    with psycopg.connect(PG) as c:
        c.execute("DROP TABLE IF EXISTS oura_event_raw, oura_batch, battery, heart_rate, temperature,"
                  " spo2, activity, sleep_phase, sleep_period CASCADE")
    out = oura.ingest(tmp_path, "pixel", batch(anchor_utc=time.time(), anchor_ring_ds=1200))
    assert out["db"]["new_raw"] == 3
    assert out["db"]["derived"] == {"heart_rate": 2, "sleep_phase": 4}
    again = oura.ingest(tmp_path, "pixel", batch())  # phone re-upload: nothing new
    assert again["db"]["new_raw"] == 0 and again["db"]["derived"] == {}
    assert health_db.backfill(tmp_path)["new_raw"] == 0
    with psycopg.connect(PG) as c:
        n = c.execute("SELECT (SELECT count(*) FROM oura_event_raw), (SELECT count(*) FROM heart_rate),"
                      " (SELECT count(*) FROM battery), (SELECT bool_and(NOT ts_estimated) FROM heart_rate)").fetchone()
    assert n[0] == 3 and n[1] == 2 and n[2] >= 1 and n[3] is True
    assert json.loads((tmp_path / "oura" / next((tmp_path / "oura").glob("events-*.jsonl")).name).read_text().splitlines()[0])


@pytest.mark.skipif(not PG, reason="HEALTH_TEST_DB_URL not set")
def test_summary_last_night(tmp_path, monkeypatch):
    import psycopg
    monkeypatch.setenv("HEALTH_DB_URL", PG)
    health_db._ready.clear()
    with psycopg.connect(PG) as c:
        c.execute("DROP TABLE IF EXISTS oura_event_raw, oura_batch, battery, heart_rate, temperature,"
                  " spo2, activity, sleep_phase, sleep_period CASCADE")
    oura.ingest(tmp_path, "pixel", batch(anchor_utc=time.time(), anchor_ring_ds=1200))
    s = health_db.summary()
    assert s["sleep_minutes"] == {"deep": 5, "light": 5, "rem": 5, "awake": 5}
    assert s["sleep_total_min"] == 15
    assert s["resting_hr_bpm"] == 55 and s["latest_hr_bpm"] == 60
    assert s["battery_percent"] == 63 and s["last_sync"]


# --- Ring 5 server-side sleep staging (open_oura GBT stager sidecar) -----------------------
NIGHT = os.path.join(os.path.dirname(__file__), "fixtures", "oura_night_2026-12-14.json.gz")
STAGER = os.environ.get("OURA_STAGER_BIN") or __import__("shutil").which("oura-stager")


def _night():
    import gzip
    with gzip.open(NIGHT, "rt") as f:
        return json.load(f)


@pytest.mark.skipif(not STAGER, reason="oura-stager not built (cargo build in oura-stager/)")
def test_stager_real_night(monkeypatch):
    """Damon's Ring 5, 2026-12-13 22:38 -> 12-14 06:02 PST: raw 0x72/0x60/0x75 events."""
    monkeypatch.setenv("OURA_STAGER_BIN", STAGER)
    d = _night()
    out = health_db.run_stager(d["events"], *d["bedtime"], scalars=[40, -1, -1])
    assert "error" not in out
    assert out["n_acm"] == 878 and out["n_temp"] == 877
    mins = {health_db.STAGE_PHASE[k]: out["stages"].count(k) / 2 for k in (1, 2, 3, 4)}
    assert mins == {"deep": 58.5, "light": 228.0, "rem": 69.5, "awake": 87.5}
    ts = out["timestamps_ms"]
    assert all(b - a == 30_000 for a, b in zip(ts, ts[1:]))
    assert d["bedtime"][0] - 30_000 <= ts[0] and ts[-1] <= d["bedtime"][1] + 30_000


@pytest.mark.skipif(not STAGER, reason="oura-stager not built")
def test_stager_rejects_empty_night(monkeypatch):
    monkeypatch.setenv("OURA_STAGER_BIN", STAGER)
    d = _night()
    out = health_db.run_stager([], *d["bedtime"])
    assert out.get("error")


@pytest.mark.skipif(not (PG and STAGER), reason="needs HEALTH_TEST_DB_URL and oura-stager")
def test_stage_sleep_idempotent_summary(monkeypatch):
    import psycopg
    monkeypatch.setenv("HEALTH_DB_URL", PG)
    monkeypatch.setenv("OURA_STAGER_BIN", STAGER)
    health_db._ready.clear()
    health_db._staged.clear()
    with psycopg.connect(PG) as c:
        c.execute("DROP TABLE IF EXISTS oura_event_raw, oura_batch, battery, heart_rate, temperature,"
                  " spo2, activity, sleep_phase, sleep_period CASCADE")
    conn = health_db._connect()
    d = _night()
    s0, e0 = (datetime.fromtimestamp(x / 1000, timezone.utc) for x in d["bedtime"])
    with conn.cursor() as cur:
        cur.execute("INSERT INTO sleep_period VALUES ('R', %s, %s, 'bedtime_period', false)", (s0, e0))
        for i, (tag, ms, body) in enumerate(d["events"]):
            cur.execute("INSERT INTO oura_event_raw (serial, tag, name, ring_ts_ds, body, ts, ts_estimated)"
                        " VALUES ('R', %s, '', %s, %s, %s, false)",
                        (tag, i, bytes.fromhex(body), datetime.fromtimestamp(ms / 1000, timezone.utc)))
    conn.commit()
    r1 = health_db.stage_sleep(conn)
    assert r1["nights"] == 1 and r1["epochs"] == 887 and not r1["errors"]
    assert health_db.stage_sleep(conn)["skipped"] == 1  # unchanged raw: no re-run
    assert health_db.stage_sleep(conn, force=True)["epochs"] == 887  # forced re-run replaces, no dupes
    s = health_db.summary_from(conn, now=e0 + timedelta(hours=2))
    conn.close()
    assert s["sleep_minutes"] == {"deep": 58.5, "light": 228.0, "rem": 69.5, "awake": 87.5}
    assert s["sleep_total_min"] == 356.0 and s["sleep_source"] == "sleep_phase"
