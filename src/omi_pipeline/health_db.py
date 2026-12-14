"""Oura ring batches -> dedicated health Postgres (Archives reference/health-data-storage).

The daily ``oura/events-YYYY-MM-DD.jsonl`` files written by :mod:`oura` stay the raw
landing copy. This module mirrors each accepted batch into Postgres so Grafana, the
household dashboard and Home Assistant can query it.

Design notes:
- Enabled only when ``HEALTH_DB_URL`` (or the CNPG ``HEALTH_PG*`` env) is set and
  psycopg is installed; otherwise every call is a cheap no-op. Never fails ingest.
- Idempotent: raw frames are unique on (serial, tag, ring_ts_ds, body) like
  open_oura's store, and derived samples are unique on (serial, ts[, kind]), so a
  phone re-upload after a failed 2xx (cursor not advanced) writes nothing new.
- Ring timestamps are the ring's boot-relative counter in deciseconds, not wall time.
  Wall time = anchor_utc - (anchor_ring_ds - ring_ts_ds) / 10. The phone may send an
  exact anchor (``anchor_utc`` + ``anchor_ring_ds``, from the SyncTime reply); without
  one we estimate "newest event in the batch happened at receive time" and mark the
  rows ``ts_estimated``.
- Batched samples end at the event time and step back by the tag's interval
  (open_oura docs/native-decoder.md). Intervals marked "assumed" are not confirmed.
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

# tag -> (kind, sample interval seconds)
INTERVAL_S = {
    0x5d: ("hrv", 300),            # confirmed: HRV 5 min
    0x46: ("temp_ambient", 300),   # confirmed: ambient 5 min
    0x75: ("temp_sleep", 30),      # confirmed: sleep-temp 30 s
    0x69: ("temp_period", 60),     # assumed
    0x6f: ("spo2", 1),             # confirmed: SpO2 1 s
    0x50: ("activity", 60),        # assumed: MET per minute
    0x4b: ("sleep_phase", 300),    # assumed: 5 min hypnogram epochs
    0x4e: ("sleep_phase", 300),    # assumed
    0x5a: ("sleep_phase", 300),    # assumed
    0x8b: ("spo2_r", 0),           # Ring 5: one row per event (mean of its ~4 samples) at event time
    0x76: ("bedtime", 0),          # Ring 5: sleep window, start/end are ring timestamps in the body
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS oura_batch (
  id bigserial PRIMARY KEY,
  received_at timestamptz NOT NULL,
  device text NOT NULL,
  serial text NOT NULL,
  battery_percent smallint,
  cursor_from bigint,
  cursor_to bigint,
  anchor_utc timestamptz,
  anchor_ring_ds bigint,
  anchor_estimated boolean NOT NULL,
  n_events integer NOT NULL,
  n_malformed integer NOT NULL
);
CREATE TABLE IF NOT EXISTS oura_event_raw (
  serial text NOT NULL,
  tag smallint NOT NULL,
  name text NOT NULL,
  ring_ts_ds bigint NOT NULL,
  body bytea NOT NULL,
  ts timestamptz,
  ts_estimated boolean NOT NULL DEFAULT true,
  batch_id bigint REFERENCES oura_batch(id),
  UNIQUE (serial, tag, ring_ts_ds, body)
);
CREATE TABLE IF NOT EXISTS battery (
  serial text NOT NULL, ts timestamptz NOT NULL, percent smallint NOT NULL,
  PRIMARY KEY (serial, ts));
CREATE TABLE IF NOT EXISTS heart_rate (
  serial text NOT NULL, ts timestamptz NOT NULL, bpm smallint,
  rmssd_ms smallint, ts_estimated boolean NOT NULL,
  PRIMARY KEY (serial, ts));
CREATE TABLE IF NOT EXISTS temperature (
  serial text NOT NULL, ts timestamptz NOT NULL, kind text NOT NULL,
  celsius real NOT NULL, ts_estimated boolean NOT NULL,
  PRIMARY KEY (serial, ts, kind));
CREATE TABLE IF NOT EXISTS spo2 (
  serial text NOT NULL, ts timestamptz NOT NULL, percent smallint NOT NULL,
  ts_estimated boolean NOT NULL, PRIMARY KEY (serial, ts));
CREATE TABLE IF NOT EXISTS activity (
  serial text NOT NULL, ts timestamptz NOT NULL, state smallint,
  met real NOT NULL, ts_estimated boolean NOT NULL, PRIMARY KEY (serial, ts));
CREATE TABLE IF NOT EXISTS sleep_phase (
  serial text NOT NULL, ts timestamptz NOT NULL, phase text NOT NULL,
  ts_estimated boolean NOT NULL, PRIMARY KEY (serial, ts));
ALTER TABLE sleep_phase ADD COLUMN IF NOT EXISTS epoch_s smallint NOT NULL DEFAULT 300;
CREATE TABLE IF NOT EXISTS sleep_period (
  serial text NOT NULL, start_ts timestamptz NOT NULL, end_ts timestamptz NOT NULL,
  source text NOT NULL, ts_estimated boolean NOT NULL, PRIMARY KEY (serial, start_ts, source));
"""

_ready: dict[str, bool] = {}


def dsn() -> str | None:
    if os.environ.get("HEALTH_DB_URL"):
        return os.environ["HEALTH_DB_URL"]
    h = os.environ.get("HEALTH_PGHOST")
    if not h:
        return None
    parts = {
        "host": h,
        "port": os.environ.get("HEALTH_PGPORT", "5432"),
        "dbname": os.environ.get("HEALTH_PGDATABASE", "health"),
        "user": os.environ.get("HEALTH_PGUSER", "health"),
        "password": os.environ.get("HEALTH_PGPASSWORD", ""),
    }
    return " ".join(f"{k}={v}" for k, v in parts.items() if v)


def wall(ring_ts_ds: int, anchor_utc: float, anchor_ring_ds: int) -> datetime:
    return datetime.fromtimestamp(anchor_utc - (anchor_ring_ds - ring_ts_ds) / 10.0, timezone.utc)


def anchor_for(rec: dict) -> tuple[float, int, bool] | None:
    """(anchor_utc, anchor_ring_ds, estimated) for a stored batch record."""
    a_utc, a_ds = rec.get("anchor_utc"), rec.get("anchor_ring_ds")
    if isinstance(a_utc, (int, float)) and isinstance(a_ds, int):
        return float(a_utc), a_ds, False
    ts = [e["ring_ts_ds"] for e in rec.get("events") or []]
    if not ts:
        return None
    return float(rec["received"]), max(ts), True


def samples(ev: dict, a: tuple[float, int, bool]):
    """Yield (table, row-dict) for one decoded event."""
    d = ev.get("decoded")
    spec = INTERVAL_S.get(ev["tag"])
    if not d or not spec:
        return
    kind, step = spec
    end = wall(ev["ring_ts_ds"], a[0], a[1])
    est = a[2]

    def at(i: int, n: int) -> datetime:
        return end - timedelta(seconds=(n - 1 - i) * step)

    if kind == "hrv":
        hr, rm = d.get("hr_bpm") or [], d.get("rmssd_ms") or []
        for i, bpm in enumerate(hr):
            yield "heart_rate", {"ts": at(i, len(hr)), "bpm": bpm or None,
                                 "rmssd_ms": (rm[i] if i < len(rm) else None) or None, "ts_estimated": est}
    elif kind.startswith("temp"):
        t = d.get("temps_c") or []
        for i, c in enumerate(t):
            yield "temperature", {"ts": at(i, len(t)), "kind": kind, "celsius": c, "ts_estimated": est}
    elif kind == "spo2":
        v = d.get("spo2_percent") or []
        for i, p in enumerate(v):
            if 50 <= p <= 100:
                yield "spo2", {"ts": at(i, len(v)), "percent": p, "ts_estimated": est}
    elif kind == "spo2_r":
        p = d.get("spo2_percent")
        if p is not None:
            yield "spo2", {"ts": end, "percent": int(round(p)), "ts_estimated": est}
    elif kind == "bedtime":
        yield "sleep_period", {"start_ts": wall(d["bedtime_start_ds"], a[0], a[1]),
                               "end_ts": wall(d["bedtime_end_ds"], a[0], a[1]),
                               "source": "bedtime_period", "ts_estimated": est}
    elif kind == "activity":
        m = d.get("met") or []
        for i, x in enumerate(m):
            yield "activity", {"ts": at(i, len(m)), "state": d.get("state"), "met": x, "ts_estimated": est}
    elif kind == "sleep_phase":
        p = d.get("phases") or []
        for i, ph in enumerate(p):
            yield "sleep_phase", {"ts": at(i, len(p)), "phase": ph, "ts_estimated": est}


_UPSERT = {
    "heart_rate": "INSERT INTO heart_rate (serial, ts, bpm, rmssd_ms, ts_estimated) VALUES "
                  "(%(serial)s, %(ts)s, %(bpm)s, %(rmssd_ms)s, %(ts_estimated)s) ON CONFLICT DO NOTHING",
    "temperature": "INSERT INTO temperature (serial, ts, kind, celsius, ts_estimated) VALUES "
                   "(%(serial)s, %(ts)s, %(kind)s, %(celsius)s, %(ts_estimated)s) ON CONFLICT DO NOTHING",
    "spo2": "INSERT INTO spo2 (serial, ts, percent, ts_estimated) VALUES "
            "(%(serial)s, %(ts)s, %(percent)s, %(ts_estimated)s) ON CONFLICT DO NOTHING",
    "activity": "INSERT INTO activity (serial, ts, state, met, ts_estimated) VALUES "
                "(%(serial)s, %(ts)s, %(state)s, %(met)s, %(ts_estimated)s) ON CONFLICT DO NOTHING",
    "sleep_phase": "INSERT INTO sleep_phase (serial, ts, phase, ts_estimated) VALUES "
                   "(%(serial)s, %(ts)s, %(phase)s, %(ts_estimated)s) ON CONFLICT DO NOTHING",
    "sleep_period": "INSERT INTO sleep_period (serial, start_ts, end_ts, source, ts_estimated) VALUES "
                    "(%(serial)s, %(start_ts)s, %(end_ts)s, %(source)s, %(ts_estimated)s) ON CONFLICT DO NOTHING",
}

ACTIVE_MET = 1.5  # >= 1.5 MET = not sedentary (light activity or more)
REPROCESS_TAGS = (0x8b, 0x76)  # decoders added after rows were already stored


def reprocess_raw(conn, tags=REPROCESS_TAGS, since: datetime | None = None) -> dict:
    """Re-derive samples from stored oura_event_raw rows (idempotent: ON CONFLICT DO NOTHING).
    Each row's own ``ts`` anchors it (anchor = (ts, ring_ts_ds)), so no batch file is needed.
    Rows without a wall time are skipped."""
    from . import oura
    derived: dict[str, int] = {}
    q = ("SELECT serial, tag, name, ring_ts_ds, body, ts, ts_estimated FROM oura_event_raw"
         " WHERE tag = ANY(%s) AND ts IS NOT NULL")
    params: list = [list(tags)]
    if since is not None:
        q += " AND ts >= %s"
        params.append(since)
    with conn.cursor() as cur:
        cur.execute(q, params)
        rows = cur.fetchall()
        for serial, tag, name, ring_ds, body, ts, est in rows:
            dec = oura.DECODERS.get(tag)
            d = dec(bytes(body)) if dec else None
            if d is None:
                continue
            ev = {"tag": tag, "name": name, "ring_ts_ds": ring_ds, "decoded": d}
            for table, row in samples(ev, (ts.timestamp(), ring_ds, bool(est))):
                cur.execute(_UPSERT[table], {"serial": serial, **row})
                derived[table] = derived.get(table, 0) + cur.rowcount
    conn.commit()
    return {"raw_rows": len(rows), "derived": derived}


# --- Ring 5 sleep staging -----------------------------------------------------------------
# Ring 5 sends no hypnogram, so stages are computed here from raw events with open_oura's
# bundled GBT stager (MIT, built into the image as the ``oura-stager`` sidecar, see oura-stager/).
STAGE_TAGS = (0x72, 0x60, 0x75, 0x76)  # sleep_acm_period, ibi_and_amplitude, sleep_temp, bedtime_period
STAGE_PHASE = {1: "deep", 2: "light", 3: "rem", 4: "awake"}
_staged: dict[tuple, int] = {}  # (serial, start, end) -> raw rows used; skip unchanged nights


def stager_scalars() -> list[float]:
    """[age, BMI, sex] for the stager; -1 = unknown (BMI/sex), sex 2 male / 1 female."""
    def f(name: str, d: float) -> float:
        try:
            return float(os.environ.get(name, d))
        except ValueError:
            return d
    return [f("OURA_USER_AGE", 40.0), f("OURA_USER_BMI", -1.0), f("OURA_USER_SEX", -1.0)]


def run_stager(events: list, start_ms: int, end_ms: int, scalars: list | None = None) -> dict:
    """events: [[tag, unix_ms, body_hex], ...] in ring order. Returns the sidecar's JSON."""
    import json
    import subprocess
    exe = os.environ.get("OURA_STAGER_BIN", "oura-stager")
    payload = json.dumps({"events": events, "bedtime": [start_ms, end_ms], "scalars": scalars or stager_scalars()})
    p = subprocess.run([exe], input=payload, capture_output=True, text=True, timeout=120)
    out = json.loads(p.stdout or "{}")
    if p.returncode != 0 and "error" not in out:
        out["error"] = (p.stderr or "stager failed").strip()[-300:]
    return out


def stage_sleep(conn, since: datetime | None = None, force: bool = False) -> dict:
    """Stage every bedtime_period ending after ``since`` and replace its sleep_phase rows
    (30 s epochs). Idempotent: delete+insert inside the night's window in one transaction."""
    res: dict = {"nights": 0, "epochs": 0, "skipped": 0, "errors": []}
    with conn.cursor() as cur:
        q = "SELECT serial, start_ts, end_ts FROM sleep_period WHERE source = 'bedtime_period'"
        params: list = []
        if since is not None:
            q += " AND end_ts >= %s"
            params.append(since)
        cur.execute(q + " ORDER BY end_ts", params)
        nights = cur.fetchall()
    for serial, start, end in nights:
        with conn.cursor() as cur:
            cur.execute("SELECT tag, (extract(epoch from ts) * 1000)::bigint, body FROM oura_event_raw"
                        " WHERE serial = %s AND tag = ANY(%s) AND ts IS NOT NULL AND ts >= %s AND ts <= %s"
                        " ORDER BY ring_ts_ds", (serial, [0x72, 0x60, 0x75], start - timedelta(minutes=5),
                                                 end + timedelta(minutes=5)))
            rows = cur.fetchall()
        key = (serial, start, end)
        if not force and _staged.get(key) == len(rows):
            res["skipped"] += 1
            continue
        events = [[t, int(ms), bytes(b).hex()] for t, ms, b in rows]
        out = run_stager(events, int(start.timestamp() * 1000), int(end.timestamp() * 1000))
        if out.get("error") or not out.get("stages"):
            res["errors"].append(f"{start.isoformat()}: {out.get('error') or 'no epochs'}")
            _staged[key] = len(rows)
            continue
        with conn.cursor() as cur:
            cur.execute("DELETE FROM sleep_phase WHERE serial = %s AND ts >= %s AND ts <= %s", (serial, start, end))
            for ms, st in zip(out["timestamps_ms"], out["stages"]):
                cur.execute("INSERT INTO sleep_phase (serial, ts, phase, ts_estimated, epoch_s) VALUES"
                            " (%s,%s,%s,%s,30) ON CONFLICT (serial, ts) DO UPDATE SET phase = EXCLUDED.phase,"
                            " epoch_s = 30", (serial, datetime.fromtimestamp(ms / 1000, timezone.utc),
                                              STAGE_PHASE.get(int(st), "awake"), False))
        conn.commit()
        _staged[key] = len(rows)
        res["nights"] += 1
        res["epochs"] += len(out["stages"])
    return res


def write_batch(conn, rec: dict) -> dict:
    """Insert one batch record (as written to the jsonl landing file). Returns counts."""
    serial = rec.get("ring") or "unknown"
    a = anchor_for(rec)
    events = rec.get("events") or []
    new_raw = 0
    derived: dict[str, int] = {}
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO oura_batch (received_at, device, serial, battery_percent, cursor_from, cursor_to,"
            " anchor_utc, anchor_ring_ds, anchor_estimated, n_events, n_malformed) VALUES"
            " (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id",
            (datetime.fromtimestamp(rec["received"], timezone.utc), rec.get("device") or "", serial,
             rec.get("battery_percent"), rec.get("cursor_from"), rec.get("cursor_to"),
             datetime.fromtimestamp(a[0], timezone.utc) if a else None, a[1] if a else None,
             a[2] if a else True, len(events), rec.get("malformed") or 0))
        batch_id = cur.fetchone()[0]
        bp = rec.get("battery_percent")
        if isinstance(bp, int) and 0 <= bp <= 100:
            cur.execute("INSERT INTO battery (serial, ts, percent) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                        (serial, datetime.fromtimestamp(rec["received"], timezone.utc), bp))
        for ev in events:
            ts = wall(ev["ring_ts_ds"], a[0], a[1]) if a else None
            cur.execute(
                "INSERT INTO oura_event_raw (serial, tag, name, ring_ts_ds, body, ts, ts_estimated, batch_id)"
                " VALUES (%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (serial, ev["tag"], ev["name"], ev["ring_ts_ds"], bytes.fromhex(ev.get("raw") or ""),
                 ts, a[2] if a else True, batch_id))
            if cur.rowcount != 1:
                continue  # already stored: its samples are too
            new_raw += 1
            for table, row in samples(ev, a):
                cur.execute(_UPSERT[table], {"serial": serial, **row})
                derived[table] = derived.get(table, 0) + cur.rowcount
        for s in rec.get("live_hr") or []:  # phone-decoded live stream: real wall clock
            cur.execute(_UPSERT["heart_rate"], {"serial": serial, "ts": datetime.fromtimestamp(s["t"], timezone.utc),
                                                "bpm": s["bpm"], "rmssd_ms": None, "ts_estimated": False})
            derived["heart_rate"] = derived.get("heart_rate", 0) + cur.rowcount
    conn.commit()
    return {"batch_id": batch_id, "new_raw": new_raw, "derived": derived}


def _connect():
    url = dsn()
    if not url:
        return None
    try:
        import psycopg  # type: ignore
    except ImportError:
        log.warning("health db configured but psycopg missing")
        return None
    conn = psycopg.connect(url, connect_timeout=5)
    if not _ready.get(url):
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
        conn.commit()
        _ready[url] = True
    return conn


def store(rec: dict) -> dict | None:
    """Best-effort mirror of one batch; never raises into the HTTP handler."""
    try:
        conn = _connect()
    except Exception as e:  # noqa: BLE001
        log.warning("health db connect failed: %s", e)
        return {"error": "connect"}
    if conn is None:
        return None
    try:
        res = write_batch(conn, rec)
        if res.get("new_raw") and any(e.get("tag") in STAGE_TAGS for e in rec.get("events") or []):
            try:
                res["staging"] = stage_sleep(conn, since=datetime.now(timezone.utc) - timedelta(hours=36))
            except Exception as e:  # noqa: BLE001
                log.warning("sleep staging failed: %s", e)
                conn.rollback()
        return res
    except Exception as e:  # noqa: BLE001
        log.warning("health db write failed: %s", e)
        try:
            conn.rollback()
        except Exception:  # noqa: BLE001
            pass
        return {"error": "write"}
    finally:
        conn.close()


def backfill(root: Path) -> dict:
    """Re-read every landing file into the DB (idempotent). For first deploy / recovery.
    Clears a day's ``db-pending-*`` marker once all its batches were written."""
    tot = {"batches": 0, "new_raw": 0, "failed": 0}
    if not dsn():
        return tot
    for p in sorted((root / "oura").glob("events-*.jsonl")):
        ok = True
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = store(json.loads(line))
            if r and "new_raw" in r:
                tot["batches"] += 1
                tot["new_raw"] += r["new_raw"]
            else:
                ok = False
                tot["failed"] += 1
        if ok:
            (p.parent / ("db-pending-" + p.stem[len("events-"):])).unlink(missing_ok=True)
    return tot


def prune(root: Path, keep_days: int = 90, now: float | None = None) -> list[str]:
    """Delete landing files older than ``keep_days`` once ingested: only when the DB is
    enabled and the day has no ``db-pending-*`` marker (failed write awaiting backfill)."""
    if not dsn():
        return []
    cutoff = (now or time.time()) - keep_days * 86400
    gone = []
    for p in (root / "oura").glob("events-*.jsonl"):
        try:
            day = datetime.strptime(p.stem[len("events-"):], "%Y-%m-%d").timestamp()
        except ValueError:
            continue
        if day + 86400 < cutoff and not (p.parent / ("db-pending-" + p.stem[len("events-"):])).exists():
            p.unlink()
            gone.append(p.name)
    return gone


def backfill_pending(root: Path) -> dict:
    """Backfill only days whose live DB write failed (``db-pending-*`` markers)."""
    tot = {"batches": 0, "new_raw": 0, "failed": 0}
    for m in sorted((root / "oura").glob("db-pending-*")):
        p = root / "oura" / ("events-" + m.name[len("db-pending-"):] + ".jsonl")
        if not p.exists():
            m.unlink(missing_ok=True)
            continue
        ok = True
        for line in p.read_text().splitlines():
            if line.strip():
                r = store(json.loads(line))
                if r and "new_raw" in r:
                    tot["batches"] += 1
                    tot["new_raw"] += r["new_raw"]
                else:
                    ok, tot["failed"] = False, tot["failed"] + 1
        if ok:
            m.unlink(missing_ok=True)
    return tot


def maintain(root: Path, period_s: float = 86400.0, stop=None) -> None:
    """Background loop for omi-ingest: full idempotent backfill once at start (first
    deploy picks up files that predate the DB), then daily pending-backfill + prune."""
    if not dsn():
        return
    try:
        log.info("health db backfill: %s", backfill(root))
    except Exception as e:  # noqa: BLE001
        log.warning("health db backfill failed: %s", e)
    try:
        conn = _connect()
        if conn is not None:
            try:
                log.info("health db reprocess raw: %s", reprocess_raw(conn))
            finally:
                conn.close()
    except Exception as e:  # noqa: BLE001
        log.warning("health db reprocess failed: %s", e)
    try:
        conn = _connect()
        if conn is not None:
            try:
                log.info("health db sleep staging: %s", stage_sleep(conn, since=datetime.now(timezone.utc) - timedelta(days=3)))
            finally:
                conn.close()
    except Exception as e:  # noqa: BLE001
        log.warning("health db sleep staging failed: %s", e)
    keep = int(os.environ.get("OURA_RAW_KEEP_DAYS", "90"))
    import threading
    stop = stop or threading.Event()
    while not stop.wait(period_s):
        try:
            log.info("health db pending: %s pruned: %s", backfill_pending(root), prune(root, keep))
        except Exception as e:  # noqa: BLE001
            log.warning("health db maintenance failed: %s", e)


def summary_from(conn, now: datetime | None = None) -> dict:
    """Last-night sleep + latest vitals for Home Assistant REST sensors.
    "Last night" = sleep_phase epochs in the 18 h before ``now`` (each row carries its epoch_s:
    300 for ring hypnograms, 30 for server-side Ring 5 staging)."""
    now = now or datetime.now(timezone.utc)
    since = now - timedelta(hours=18)
    out: dict = {"sleep_minutes": {}, "sleep_total_min": 0}
    with conn.cursor() as cur:
        cur.execute("SELECT phase, sum(epoch_s) FROM sleep_phase WHERE ts > %s AND ts <= %s GROUP BY phase", (since, now))
        for phase, secs in cur.fetchall():
            out["sleep_minutes"][phase] = round(int(secs) / 60, 1)
        out["sleep_total_min"] = sum(v for k, v in out["sleep_minutes"].items() if k != "awake")
        cur.execute("SELECT min(ts), max(ts) FROM sleep_phase WHERE ts > %s AND ts <= %s AND phase <> 'awake'", (since, now))
        a, b = cur.fetchone()
        out["sleep_start"] = a.isoformat() if a else None
        out["sleep_end"] = b.isoformat() if b else None
        out["sleep_source"] = "sleep_phase" if a else None
        # Ring 5 sends no hypnogram; fall back to the ring's bedtime_period window (time in bed).
        cur.execute("SELECT start_ts, end_ts FROM sleep_period WHERE end_ts > %s AND end_ts <= %s"
                    " ORDER BY end_ts DESC LIMIT 1", (since, now + timedelta(hours=1)))
        bp = cur.fetchone()
        out["time_in_bed_min"] = round((bp[1] - bp[0]).total_seconds() / 60) if bp else None
        if not a and bp:
            out["sleep_start"], out["sleep_end"] = bp[0].isoformat(), bp[1].isoformat()
            out["sleep_total_min"] = out["time_in_bed_min"]
            out["sleep_source"] = "bedtime_period"
        cur.execute("SELECT min(bpm), avg(rmssd_ms) FROM heart_rate WHERE ts > %s AND ts <= %s", (since, now))
        lo, hrv = cur.fetchone()
        out["resting_hr_bpm"] = lo
        out["avg_hrv_ms"] = round(float(hrv), 1) if hrv is not None else None
        cur.execute("SELECT bpm, ts FROM heart_rate WHERE bpm IS NOT NULL ORDER BY ts DESC LIMIT 1")
        r = cur.fetchone()
        out["latest_hr_bpm"], out["latest_hr_at"] = (r[0], r[1].isoformat()) if r else (None, None)
        cur.execute("SELECT percent FROM battery ORDER BY ts DESC LIMIT 1")
        r = cur.fetchone()
        out["battery_percent"] = r[0] if r else None
        cur.execute("SELECT avg(celsius), max(ts) FROM temperature WHERE ts > %s AND ts <= %s", (since, now))
        t, tat = cur.fetchone()
        out["avg_temp_c"] = round(float(t), 2) if t is not None else None
        out["latest_temp_at"] = tat.isoformat() if tat else None
        cur.execute("SELECT avg(percent), min(percent) FROM spo2 WHERE ts > %s AND ts <= %s", (since, now))
        s_avg, s_min = cur.fetchone()
        out["avg_spo2_percent"] = round(float(s_avg), 1) if s_avg is not None else None
        out["min_spo2_percent"] = s_min
        cur.execute("SELECT count(*) FILTER (WHERE met >= %s), count(*), avg(met) FROM activity"
                    " WHERE ts > %s AND ts <= %s", (ACTIVE_MET, now - timedelta(hours=24), now))
        n_act, n_worn, met = cur.fetchone()
        out["activity_minutes_24h"] = n_act or 0  # minutes >= 1.5 MET (was: all MET rows)
        out["worn_minutes_24h"] = n_worn or 0
        out["avg_met_24h"] = round(float(met), 2) if met is not None else None
        cur.execute("SELECT max(ts) FROM oura_event_raw")
        r = cur.fetchone()
        out["history_through"] = r[0].isoformat() if r and r[0] else None
        cur.execute("SELECT max(received_at) FROM oura_batch")
        r = cur.fetchone()
        out["last_sync"] = r[0].isoformat() if r and r[0] else None
    return out


def summary() -> dict | None:
    conn = _connect()
    if conn is None:
        return None
    try:
        return summary_from(conn)
    finally:
        conn.close()
