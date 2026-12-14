"""Oura ring history events from the phone bridge.

The phone (omi-phone-bridge, see its docs/oura.md) authenticates to the ring,
pages history events and POSTs the raw frames here. Frames are
``tag | len | u32 ts (deciseconds, ring clock) | body``. We keep every frame
raw (lossless, so decoders can improve later) and decode the bodies whose
layout is known from Th0rgal/open_oura (crates/oura-protocol/src/events.rs).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

TAG_NAMES = {
    0x41: "ring_start", 0x42: "time_sync", 0x43: "debug_event",
    0x44: "ibi_event", 0x45: "state_change", 0x46: "temp_event",
    0x47: "motion_event", 0x48: "sleep_period_information", 0x49: "sleep_summary_1",
    0x4a: "ppg_amplitude", 0x4b: "sleep_phase_information", 0x4c: "sleep_summary_2",
    0x4d: "ring_sleep_feature_information", 0x4e: "sleep_phase_details", 0x4f: "sleep_summary_3",
    0x50: "activity_information", 0x51: "activity_summary_1", 0x52: "activity_summary_2",
    0x53: "wear_event", 0x54: "recovery_summary", 0x55: "sleep_heart_rate",
    0x56: "alert_event", 0x57: "ring_sleep_feature_information_2", 0x58: "sleep_summary_4",
    0x59: "eda_event", 0x5a: "sleep_phase_data", 0x5b: "ble_connection",
    0x5c: "user_information", 0x5d: "hrv_event", 0x5e: "self_test_event",
    0x5f: "raw_acm_event", 0x60: "ibi_and_amplitude_event", 0x61: "debug_data",
    0x62: "on_demand_meas", 0x63: "ppg_peak_event", 0x64: "raw_ppg_event",
    0x65: "on_demand_session", 0x66: "on_demand_motion", 0x67: "raw_ppg_summary",
    0x68: "raw_ppg_data", 0x69: "temp_period", 0x6a: "sleep_period_information_2",
    0x6b: "motion_period", 0x6c: "feature_session", 0x6d: "meas_quality_event",
    0x6e: "spo2_ibi_and_amplitude_event", 0x6f: "spo2_event", 0x70: "spo2_smoothed_event",
    0x71: "green_ibi_and_amplitude_event", 0x72: "sleep_acm_period", 0x73: "ehr_trace_event",
    0x74: "ehr_acm_intensity_event", 0x75: "sleep_temp_event", 0x76: "bedtime_period",
    0x77: "spo2_dc_event", 0x79: "self_test_data_event", 0x7a: "tag_event",
    0x7e: "real_step_event_feature_1", 0x7f: "real_step_event_feature_2", 0x80: "green_ibi_quality_event",
    0x81: "cva_raw_ppg_data", 0x8b: "spo2_r_pi_event", 0x82: "scan_start",
    0x83: "scan_end", 0x85: "rtc_beacon",
}
_PHASE = ("deep", "light", "rem", "awake")


def _hrv(b: bytes):
    if not b or len(b) % 2:
        return None
    return {"hr_bpm": list(b[0::2]), "rmssd_ms": list(b[1::2]), "interval_min": 5}


def _temps(b: bytes):
    if not b or len(b) % 2:
        return None
    out = []
    for i in range(0, len(b), 2):
        c = int.from_bytes(b[i:i + 2], "little", signed=True) / 100.0
        if not -40.0 <= c <= 85.0:
            return None
        out.append(round(c, 2))
    return {"temps_c": out}


def _activity(b: bytes):
    if not b:
        return None
    met = [round(x * 0.1 if x < 0x80 else 12.8 + (x - 128) * 0.2, 2) for x in b[1:]]
    return {"state": b[0], "met": met}


def _spo2(b: bytes):
    if len(b) < 2:
        return None
    end = len(b) - 1 if b[-1] == 0xFF else len(b)
    vals = list(b[1:end])
    return {"spo2_percent": vals} if vals else None


def _phases(b: bytes):
    if len(b) < 2:
        return None
    return {"header": b[0], "phases": [_PHASE[(x >> s) & 3] for x in b[1:] for s in (6, 4, 2, 0)]}


# SpO2 "simple" calibration SpO2 = a*r^2 + b*r + c, clamped to [85, 100].
# open_oura docs/spo2-calibration.md ("The formula" table) and tools/run_spo2.py COEFFS:
# coefficients from the Oura app (com/ouraring/oura/workitem/data/items/d.java).
# Ring 5 is not in that table; open_oura defaults to gen4/oreo (cooper differs by <1%).
SPO2_COEFFS = {"gen4": (-13.4, -5.1, 105.2), "cooper": (-12.1, -6.9, 106.3)}


def spo2_from_r(r: float, hw: str = "gen4") -> float:
    a, b, c = SPO2_COEFFS[hw]
    return min(100.0, max(85.0, a * r * r + b * r + c))


def _spo2_r_pi(b: bytes):
    """spo2_r_pi_event (Ring 5 tag 0x8b). Port of open_oura
    crates/oura-protocol/src/events.rs decode_spo2_r_pi (~l.466-483): one header byte,
    then 3-byte samples (R: u16 big-endian / 16384, PI: u8 / 255 * 0.05).
    Samples with r <= 0 are dropped (open_oura tools/run_spo2.py); open_oura uses no
    PI threshold (docs/spo2-calibration.md), and on Ring 5 the PI byte is mostly 0xff."""
    if len(b) < 4 or (len(b) - 1) % 3:
        return None
    r, pi = [], []
    for o in range(1, len(b) - 2, 3):
        r.append(round(int.from_bytes(b[o:o + 2], "big") / 16384.0, 3))
        pi.append(round(b[o + 2] / 255.0 * 0.05, 4))
    good = [x for x in r if x > 0]
    out = {"r": r, "perfusion_index": pi}
    if good:
        out["spo2_percent"] = round(sum(spo2_from_r(x) for x in good) / len(good), 1)
    return out


def _bedtime(b: bytes):
    """bedtime_period (tag 0x76): two u32 LE ring timestamps (deciseconds), the ring's
    detected sleep window. open_oura events.rs decode_bedtime_period (~l.615-629)."""
    if len(b) < 8:
        return None
    s, e = int.from_bytes(b[0:4], "little"), int.from_bytes(b[4:8], "little")
    return {"bedtime_start_ds": s, "bedtime_end_ds": e} if e > s else None


DECODERS = {
    0x5d: _hrv, 0x46: _temps, 0x69: _temps, 0x75: _temps, 0x50: _activity,
    0x6f: _spo2, 0x4b: _phases, 0x4e: _phases, 0x5a: _phases,
    0x8b: _spo2_r_pi, 0x76: _bedtime,
}


def decode_frame(hexstr: str) -> dict | None:
    """Decode one ``tag|len|ts|body`` frame; None if malformed."""
    try:
        f = bytes.fromhex(hexstr)
    except ValueError:
        return None
    if len(f) < 6 or len(f) < 2 + f[1]:
        return None
    tag, ln = f[0], f[1]
    payload = f[2:2 + ln]
    ts = int.from_bytes(payload[:4], "little")
    body = payload[4:]
    ev = {"tag": tag, "name": TAG_NAMES.get(tag, f"0x{tag:02x}"), "ring_ts_ds": ts, "raw": body.hex()}
    dec = DECODERS.get(tag)
    if dec:
        try:
            d = dec(body)
        except Exception:  # noqa: BLE001 - never lose a frame to a decoder bug
            d = None
        if d is not None:
            ev["decoded"] = d
    return ev


def live_hr(raw) -> list[dict]:
    """On-demand live HR samples from the bridge's 'Take reading now' ([{"t": unix_s, "bpm": int}]).
    The ring's live stream (2f..28) is not an event-log frame, so the phone decodes it and sends
    wall-clock samples. Invalid entries are dropped; at most 600."""
    if not isinstance(raw, list):
        return []
    out, now = [], time.time()
    for s in raw[:600]:
        if not isinstance(s, dict):
            continue
        t, bpm = s.get("t"), s.get("bpm")
        if isinstance(t, (int, float)) and not isinstance(t, bool) and 1_600_000_000 < t < now + 300 \
                and isinstance(bpm, int) and not isinstance(bpm, bool) and 25 <= bpm <= 240:
            out.append({"t": float(t), "bpm": bpm})
    return out


def ingest(root: Path, device: str, data: dict) -> dict:
    """Validate + store one sync batch. Returns a summary for the HTTP reply."""
    if not isinstance(data, dict):
        raise ValueError("not an object")
    frames = data.get("frames") or []
    if not isinstance(frames, list) or len(frames) > 50000:
        raise ValueError("frames must be a list (<= 50000)")
    ring = str(data.get("ring") or "")[:32]
    live = live_hr(data.get("live_hr"))
    events, bad = [], 0
    for h in frames:
        ev = decode_frame(str(h)) if isinstance(h, str) else None
        if ev is None:
            bad += 1
        else:
            events.append(ev)
    now = time.time()
    rec = {
        "received": now, "device": device, "ring": ring,
        "battery_percent": data.get("battery_percent"),
        "cursor_from": data.get("cursor_from"), "cursor_to": data.get("cursor_to"),
        "anchor_utc": data.get("anchor_utc"), "anchor_ring_ds": data.get("anchor_ring_ds"),
        "events": events, "malformed": bad,
    }
    if live:
        rec["live_hr"] = live
    d = root / "oura"
    d.mkdir(parents=True, exist_ok=True)
    with (d / time.strftime("events-%Y-%m-%d.jsonl", time.localtime(now))).open("a") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    counts: dict[str, int] = {}
    for e in events:
        counts[e["name"]] = counts.get(e["name"], 0) + 1
    state = {"updated": now, "device": device, "ring": ring,
             "battery_percent": data.get("battery_percent"), "last_batch_events": len(events),
             "cursor_to": data.get("cursor_to")}
    (d / "state.json").write_text(json.dumps(state))
    out = {"stored": len(events), "malformed": bad, "by_type": counts}
    if live:
        out["live_hr"] = len(live)
    from . import health_db  # Postgres mirror; no-op unless HEALTH_DB_URL/HEALTH_PGHOST set
    db = health_db.store(rec)
    if db is not None:
        out["db"] = db
        if "error" in db:  # keep this day's landing file until a backfill succeeds
            (d / time.strftime("db-pending-%Y-%m-%d", time.localtime(now))).touch()
    return out


def latest(root: Path) -> dict:
    p = root / "oura" / "state.json"
    return json.loads(p.read_text()) if p.exists() else {}
