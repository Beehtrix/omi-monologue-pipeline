import os

# The dictation hold (sleep before acting, responder.handle) would slow every responder test.
os.environ.setdefault("OMI_DICTATION_HOLD_S", "0")

import pytest


@pytest.fixture(autouse=True)
def _isolated_telemetry(tmp_path, monkeypatch):
    """Turn telemetry + input ledger write to a per-test dir and start empty."""
    from omi_pipeline import haact, ledger, turns
    monkeypatch.setenv("OMI_TELEMETRY_DIR", str(tmp_path / "telemetry"))
    monkeypatch.setenv("OMI_NAMES_SYNC", "1")  # recent.names(): relist inline, no throttle
    monkeypatch.setenv("OMI_NAMES_REFRESH_S", "0")
    monkeypatch.setenv("OMI_HA_LOG", str(tmp_path / "ha-actions.jsonl"))  # HA action log per test
    ledger.reset()
    haact.reset()
    turns.reset()
    yield
    ledger.reset()
    turns.reset()

import os as _os
_os.environ.setdefault("OMI_TTS_CACHE", "0")
_os.environ.setdefault("OMI_TTS_PREWARM", "0")
_os.environ.setdefault("OMI_WHISPER_VOCAB_AUTO", "0")


@pytest.fixture(autouse=True)
def _reset_turn_lane():
    """Priority lane state is module-global (#96); don't let one test's turn hold another's scan."""
    import omi_pipeline.watcher as W
    W._take_turns()
    W._last_turn = float("-inf")
    yield
    W._take_turns()
    W._last_turn = float("-inf")
