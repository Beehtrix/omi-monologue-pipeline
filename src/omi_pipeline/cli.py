"""omi-pipeline CLI: audio -> transcript -> LLM -> Wiki.js + Todoist."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import re
import sys
import time
from pathlib import Path

from . import core
from . import providers as P

AUDIO_EXT = {".m4a", ".mp3", ".wav", ".opus", ".ogg", ".webm", ".flac"}


def is_test(audio: Path, args) -> bool:
    """Test recordings: --test, or files from a device id starting with 'test' (omi-test*-...)."""
    return bool(getattr(args, "test", False)) or audio.name.startswith("omi-test")


def publish_enabled() -> bool:
    """OMI_PUBLISH_ENABLED=false pauses wiki pages, Todoist and index updates. Audio is still
    stored and transcribed and shows in /review; closed sessions are marked "held" (never
    published later, never retention-deleted)."""
    from . import settings
    return settings.get("publish_enabled")


def llm_enabled() -> bool:
    from . import settings
    return settings.get("llm_enabled")


HELD_NOTE = "publishing paused (toggle in /review)"
LLM_OFF_NOTE = "LLM summarization off (toggle in /review)"


def wiki_prefix(test: bool) -> str:
    if test:
        return os.environ.get("OMI_WIKI_TEST_PREFIX", "test/omi-monologues")
    return os.environ.get("OMI_WIKI_PREFIX", "journal/monologues")


def process(audio: Path, args) -> dict:
    archive = Path(args.archive_dir).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    date = dt.datetime.fromtimestamp(audio.stat().st_mtime).strftime("%Y-%m-%d")
    log = lambda m: print(f"[omi] {m}", file=sys.stderr)

    raw = _transcribe(audio, args)
    result = {"audio": str(audio), "transcript": raw, "date": date}
    if not args.dry_run and (not publish_enabled() or not llm_enabled()):
        result.update(status="held", note=HELD_NOTE if not publish_enabled() else LLM_OFF_NOTE)
        return _finish(result, audio, archive, args)
    return _analyse_publish(audio, raw, result, date, archive, args)


def _transcribe(audio: Path, args) -> str:
    from . import turns
    turns.chunk(audio.stem, asr_start=time.time())
    text = ""
    try:
        text = _transcribe_inner(audio, args)
        return text
    finally:
        turns.chunk(audio.stem, chars=len((text or "").strip()), asr_end=time.time())
        if (text or "").strip():
            from . import ledger
            m = re.match(r"omi-(.+)-\d{8}-\d{6}", audio.stem)
            ledger.admit("omi-segment", m.group(1) if m else None, text, key=None)


def _transcribe_inner(audio: Path, args) -> str:
    log = lambda m: print(f"[omi] {m}", file=sys.stderr)
    if args.transcriber == "local":
        log(f"transcribing {audio.name} locally on CPU ({args.local_model})")
        raw = P.transcribe_local(audio, args.local_model)
    else:
        log(f"transcribing {audio.name} via {args.whisper_url} ({args.whisper_model})")
        try:
            raw = P.transcribe(audio, args.whisper_url, args.whisper_model)
        except Exception as e:
            if not args.fallback_local:
                raise
            log(f"remote whisper failed ({e}); falling back to local CPU ({args.local_model})")
            raw = P.transcribe_local(audio, args.local_model)
    log(f"transcript: {len(raw)} chars")
    return raw


def _analyse_publish(audio: Path, raw: str, result: dict, date: str, archive: Path, args) -> dict:
    log = lambda m: print(f"[omi] {m}", file=sys.stderr)

    a = core.parse_analysis(P.get_llm(args.llm, args.llm_model).complete(P.PROMPT.format(t=raw)))

    test = is_test(audio, args)
    if test:
        a.title = f"TEST {a.title}"
    base = f"{wiki_prefix(test)}/{date}-{core.slugify(a.title)}"
    tags = ["monologue", "journal"] + a.tags + (["test"] if test else [])
    result.update(title=a.title, summary=a.summary, action_items=a.action_items, tags=tags)
    md = core.render_page(a, raw, date, audio.name)
    md_file = archive / f"{audio.stem}.md"
    md_file.write_text(md)

    if args.dry_run:
        result.update(status="dry-run", wiki_path=base, markdown=str(md_file))
        log(f"dry-run: would publish {base} and create {len(a.action_items)} tasks")
        return _finish(result, audio, archive, args)

    path = P.free_wiki_path(base)
    P.wiki_publish(path, md_file, a.title, tags)
    url = f"{P.wiki_base()}/{path}"
    result.update(wiki_path=path, wiki_url=url)
    log(f"wiki: {url}")

    tasks = _todoist(a, url, test, args)
    result.update(status="published", todoist=tasks)
    log(f"todoist: {len(tasks)} tasks")
    out = _finish(result, audio, archive, args)
    update_index(archive, test)
    return out


def _todoist(a, url: str, test: bool, args) -> list[dict]:
    if not a.action_items:
        return []
    inbox = P.todoist_inbox_id()
    tasks = []
    for item in a.action_items:
        t = P.todoist_create(f"TEST {item}" if test else item, f"From monologue: [{a.title}]({url})",
                             inbox, "omi-test" if test else args.label)
        tasks.append({"id": t["id"], "content": item})
    return tasks


_KEEPERS: dict[str, object] = {}


def update_index(archive: Path | None, test: bool) -> None:
    """Rebuild the wiki index page (<prefix>) after any monologue page create/update.
    In --serve/--watch the background IndexKeeper does it (retry with backoff, never skipped);
    in one-shot CLI mode it runs synchronously with the same retries."""
    from . import sessions as S
    if os.environ.get("OMI_WIKI_INDEX", "1") == "0" or not publish_enabled():
        return
    prefix = wiki_prefix(test)
    k = _KEEPERS.get(prefix)
    if k is not None:
        k.request()
        return
    S.IndexKeeper(prefix, "Test monologues" if test else "Monologues").run_until_ok()


def start_index_keepers() -> None:
    from . import sessions as S
    if os.environ.get("OMI_WIKI_INDEX", "1") == "0":
        return
    prefix = wiki_prefix(False)
    # always running so a /review toggle can trigger it; rebuild at startup only if publishing is on
    _KEEPERS[prefix] = S.IndexKeeper(prefix, "Monologues").start(rebuild_now=publish_enabled())


def on_settings_changed(st: dict) -> None:
    """Called by /review after a toggle: publishing switched on -> full index rebuild (self-heal)."""
    if st.get("publish_enabled"):
        for k in _KEEPERS.values():
            k.request()


def _finish_stitch_later(fut, ex, archive: Path, audio: Path, meta: dict, raw: str, is_turn):
    """Write the final chunk.json (wake_stitch added, wake_stitch_pending cleared) once the
    background stitch ASR finishes, then kick the responder."""
    import threading
    from . import atomicio, recent

    def run():
        try:
            ws = fut.result()
        except Exception as e:  # noqa: BLE001
            print(f"[omi] wake stitch failed for {audio.name}: {e}", file=sys.stderr)
            ws = None
        ex.shutdown(wait=False)
        if ws and (meta.get("music") or recent.has_wake(raw)):
            ws = None
        out = {**meta, **({"wake_stitch": ws} if ws else {})}
        out.pop("wake_stitch_pending", None)
        try:
            atomicio.write_json(archive / f"{audio.stem}.chunk.json", out)
        except OSError as e:
            print(f"[omi] chunk.json rewrite failed for {audio.name}: {e}", file=sys.stderr)
        _kick(archive, is_turn or meta.get("eou"))

    t = threading.Thread(target=run, daemon=True, name="wake-stitch")
    t.start()
    return t


def transcribe_chunk(audio: Path, args) -> dict:
    """Session mode stage 1: transcribe one chunk, keep it for the session closer."""
    from .review import duration
    from .sessions import chunk_meta
    archive = Path(args.archive_dir).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    import time as _t
    received_at = _t.time()
    turn_f = audio.with_name(audio.name + ".turn")  # ingest: wake-turn upload (wake_ms / eou)
    is_turn = turn_f.exists()
    try:  # stage timing: stored (file mtime = rename by ingest) -> STT start -> STT end -> chunk.json
        queued_s = received_at - audio.stat().st_ctime
    except OSError:
        queued_s = -1.0
    meta = chunk_meta(audio, duration(audio))
    pending = archive / f"{audio.stem}.pending"  # endpoint: this device is still streaming
    try:
        pending.write_text(json.dumps({"device": meta.get("device"), "received_at": received_at}))
        from . import recent as _rc
        _rc.note(archive, pending.name)
    except OSError:
        pass
    from . import atomicio, wakestitch  # after a wake: re-transcribe wake chunk..this chunk as one piece
    # The stitch ASR does not need this chunk's own text, so run it in parallel with the chunk ASR
    # (was serial: chunk ASR + stitch ASR). Its result is dropped below if this chunk turns out to
    # hold the wake phrase itself or music (what plan() would have checked with the transcript).
    ex = fut = None
    early = deferred = False
    if os.environ.get("OMI_WAKE_STITCH_PARALLEL", "1") not in ("0", "false", "no"):
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(1)
        fut = ex.submit(wakestitch.stitch, archive, audio, {**meta, "transcript": ""},
                        lambda p: _transcribe_inner(p, args))
    try:
        t_stt = _t.time()
        raw = _transcribe(audio, args)
        t_stt_end = _t.time()
    finally:
        try:
            pending.unlink()
        except OSError:
            pass
        from . import recent as _rc
        _rc.note(archive, pending.name, present=False)
    meta.update(audio=str(audio), transcript=raw, received_at=round(received_at, 3))
    if is_turn:
        meta["turn"] = True  # phone heard the wake word: recent.find_wake trusts it without text
        try:  # new phones: {"wake_ms": .., "preroll": bool}; old ones wrote "1"
            tm = json.loads(turn_f.read_text() or "1")
        except (OSError, ValueError):
            tm = None
        if isinstance(tm, dict):
            if tm.get("wake_ms"):
                meta["wake_ms"] = int(tm["wake_ms"])
            if "preroll" in tm:
                meta["preroll"] = bool(tm["preroll"])
    eou_f = audio.with_name(audio.name + ".eou")
    if eou_f.exists():
        meta["eou"] = True
        try:
            eou_f.unlink()
        except OSError:
            pass
    from . import lyrics
    meta.update(lyrics.tag(raw, meta.get("start", 0), meta.get("end", meta.get("start", 0))))
    from . import playback  # ad-lib check + bob-playback self-echo tag
    playback.check(meta, audio.parent)
    from . import recent
    if fut is not None:
        if not fut.done() and os.environ.get("OMI_EARLY_CHUNK_JSON", "1") not in ("0", "false", "no"):
            # Publish the chunk ASR now; the stitch ASR (seconds on a long pre-roll chunk) used to
            # hold chunk.json back, so fast-intent/EOU endpointing waited for it (+3-7 s, 2026-12-07).
            # The responder treats wake_stitch_pending as "not quiet yet" for agent questions.
            atomicio.write_json(archive / f"{audio.stem}.chunk.json", {**meta, "wake_stitch_pending": True})
            early = True
            recent.note(archive, f"{audio.stem}.chunk.json")
            _kick(archive, is_turn or meta.get("eou"))
            if os.environ.get("OMI_WAKE_STITCH_BACKGROUND", "1") not in ("0", "false", "no"):
                # Don't hold the single worker on the stitch ASR (post=3-10 s while later turn
                # chunks sat queued 15-25 s, 2026-12-09): finish it on its own thread.
                _finish_stitch_later(fut, ex, archive, audio, meta, raw, is_turn)
                ws = fut = None
                deferred = True
        if fut is not None:
            ws = fut.result()
            ex.shutdown(wait=False)
            if ws and (meta.get("music") or recent.has_wake(raw)):
                ws = None
        else:
            ws = None
    else:
        ws = wakestitch.stitch(archive, audio, meta, lambda p: _transcribe_inner(p, args))
    if ws:
        meta["wake_stitch"] = ws
    if args.keep_in_archive and audio.parent.resolve() != archive.resolve():
        dest = archive / audio.name
        if not dest.exists():
            shutil.copy2(audio, dest)
    if not deferred:  # else the wake-stitch thread writes the final chunk.json
        atomicio.write_json(archive / f"{audio.stem}.chunk.json", meta)
        recent.note(archive, f"{audio.stem}.chunk.json")
    t_done = _t.time()
    if is_turn:
        try:
            turn_f.unlink()
        except OSError:
            pass
    print(f"[omi] timing {audio.name}: turn={int(bool(is_turn or meta.get('eou')))} queued={queued_s:.2f}s "
          f"pre={t_stt - received_at:.2f}s stt={t_stt_end - t_stt:.2f}s post={t_done - t_stt_end:.2f}s "
          f"chars={len(raw or '')}", file=sys.stderr)
    if not early:
        _kick(archive, is_turn or meta.get("eou"))
    return {"status": "transcribed"}


def _kick(archive: Path, turn) -> None:
    """Wake-turn chunk just landed in chunk.json: endpoint/dispatch now, not on the next ticker pass."""
    if not turn or os.environ.get("OMI_TURN_KICK", "1") in ("0", "false", "no"):
        return
    from . import responder
    responder.kick(archive, "turn-chunk")


def publish_session(sess: list[dict], sid: str, args) -> dict:
    """Session mode stage 2: one LLM pass, one wiki page, one Todoist pass for the whole session."""
    from . import sessions as S
    archive = Path(args.archive_dir).expanduser()
    log = lambda m: print(f"[omi] {m}", file=sys.stderr)
    date = S.local(sess[0]["start"]).strftime("%Y-%m-%d")
    joined = S.stitch(sess)
    speech = "".join((c.get("transcript") or "").strip() for c in sess)
    test = bool(getattr(args, "test", False)) or sess[0]["name"].startswith("omi-test")
    if not args.dry_run and (not publish_enabled() or not llm_enabled()):
        note = HELD_NOTE if not publish_enabled() else LLM_OFF_NOTE
        log(f"{sid}: {note}; held, not published")
        return {"status": "held", "note": note, "date": date, "transcript": joined}
    if len(speech) < int(os.environ.get("OMI_SESSION_MIN_CHARS", "20")):
        log(f"{sid}: only {len(speech)} chars of speech; not publishing")
        return {"status": "published", "note": "no speech", "date": date, "transcript": joined}
    a = core.parse_analysis(P.get_llm(args.llm, args.llm_model).complete(P.PROMPT.format(t=joined)))
    if test:
        a.title = f"TEST {a.title}"
    base = f"{wiki_prefix(test)}/{date}-{core.slugify(a.title)}"
    tags = ["monologue", "journal"] + a.tags + (["test"] if test else [])
    md_file = archive / f"{sid}.md"
    md_file.write_text(S.core_page(a, sess, date))
    r = {"date": date, "title": a.title, "summary": a.summary, "action_items": a.action_items,
         "tags": tags, "transcript": joined}
    if args.dry_run:
        r.update(status="dry-run", wiki_path=base)
        return r
    path = P.free_wiki_path(base)
    P.wiki_publish(path, md_file, a.title, tags)
    url = f"{P.wiki_base()}/{path}"
    r.update(wiki_path=path, wiki_url=url, status="published")
    r["todoist"] = _todoist(a, url, test, args)
    # session.json is written by the closer after we return; index needs it, so write it now too
    (archive / f"{sid}.session.json").write_text(json.dumps({**r, "start": sess[0]["start"],
                                                            "chunks": [c["name"] for c in sess]}, indent=2))
    update_index(archive, test)
    return r


def _finish(result: dict, audio: Path, archive: Path, args) -> dict:
    # Keep raw audio local; deleted after OMI_RAW_RETENTION_DAYS once published (retention.py).
    if args.keep_in_archive and audio.parent.resolve() != archive.resolve():
        dest = archive / audio.name
        if not dest.exists():
            shutil.copy2(audio, dest)
    (archive / f"{audio.stem}.result.json").write_text(json.dumps(result, indent=2))
    return result


def watch(folder: Path, args) -> None:
    """Watch an intake folder and run process() on each new, settled audio file."""
    from .retention import Periodic
    from .watcher import Watcher
    folder.mkdir(parents=True, exist_ok=True)
    archive = Path(args.archive_dir).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    from . import settings
    settings.configure(folder)
    print(f"[omi] settings: {settings.all_settings()}", file=sys.stderr)
    if not args.dry_run:
        start_index_keepers()   # full rebuild at startup, then on every publish
    retention = Periodic(folder, archive, args.retention_days)
    handler = lambda f: process(f, args)
    tick = retention
    if args.session_pause > 0:
        from . import sessions as S
        from .sessions import SessionCloser
        closer = SessionCloser(folder, archive, lambda sess, sid: publish_session(sess, sid, args),
                               pause=args.session_pause, retry=args.defer)
        handler = lambda f: transcribe_chunk(f, args)
        from . import lyrics
        lyrics.start_poller(archive)  # song-lyrics filter (lyrics.py); fail-open
        from . import memory as M
        if M.enabled():
            closer.memory = M.Outbox(archive)
            sender = M.Sender(archive)
            from . import diarize as DZ
            if DZ.enabled():
                DZ.Diarizer(archive).start()
                print("[omi-diarize] speaker labeling via "
                      f"{os.environ.get('OMI_DIARIZE_MODEL', 'claude-sonnet-5-5')} (text-only) enabled"
                      + ("" if os.environ.get("ANTHROPIC_API_KEY") else
                         " BUT ANTHROPIC_API_KEY MISSING: sessions will be retained unlabeled"),
                      file=sys.stderr)
            tick = lambda: bool(closer()) | bool(sender()) | bool(retention())
            print("[omi-memory] transcripts -> Hindsight bank "
                  f"{os.environ.get('OMI_MEMORY_BANK', 'bob')} enabled", file=sys.stderr)
        else:
            tick = lambda: bool(closer()) | bool(retention())
            print("[omi-memory] disabled (no HINDSIGHT_API_KEY)", file=sys.stderr)
        if not publish_enabled():
            print(f"[omi] {HELD_NOTE}: transcribing + storing only", file=sys.stderr)
        print(f"[omi-session] session mode: pause {args.session_pause:g}s or "
              f"{S.max_span() / 60:g} min span closes a session", file=sys.stderr)
    print(f"[omi-retention] raw audio retention: "
          f"{f'{args.retention_days:g} days' if args.retention_days > 0 else 'disabled'}", file=sys.stderr)
    Watcher(folder, handler, settle=args.settle,
            atomic=os.environ.get("OMI_WATCH_ATOMIC", "1") not in ("0", "false", "no"),
            async_save=os.environ.get("OMI_WATCH_ASYNC_SAVE", "1") not in ("0", "false", "no"), max_attempts=args.max_attempts,
            defer=args.defer, tick=tick).run(interval=args.interval, once=args.once)


def serve(folder: Path, args) -> None:
    """Container entrypoint: HTTP ingest for ESP32 bridges + intake watcher in one process."""
    from .ingest import serve_background
    folder.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("OMI_INGEST_TOKEN") or None
    srv = serve_background(folder, args.host, args.port, token, args.whisper_url)
    review = None
    if args.review_port > 0:
        from .review import serve_review_background
        review = serve_review_background(folder, Path(args.archive_dir).expanduser(), args.host, args.review_port)
    from . import responder  # Hey Bob spoken answers (#49); no-op unless OMI_ANSWER_ENABLED=1
    responder.start_ticker(Path(args.archive_dir).expanduser())
    from . import halisten  # HA action log listener; OMI_HA_LISTEN=0 disables
    try:
        halisten.start()
    except Exception as e:  # never block ingest on HA
        print(f"[halisten] start failed: {e}", file=sys.stderr)
    try:
        watch(folder, args)
    finally:
        srv.shutdown()
        if review:
            review.shutdown()


def main(argv=None) -> int:
    P.load_env()
    ap = argparse.ArgumentParser(prog="omi-pipeline", description=__doc__)
    ap.add_argument("file", nargs="?", help="audio file (m4a/mp3/wav/opus)")
    ap.add_argument("--watch", metavar="DIR", help="watch a drop folder instead")
    ap.add_argument("--serve", metavar="DIR", nargs="?", const=os.environ.get("OMI_INTAKE_DIR", "/data/intake"),
                    help="run HTTP ingest + watcher on DIR (container mode; default $OMI_INTAKE_DIR)")
    ap.add_argument("--host", default=os.environ.get("OMI_INGEST_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("OMI_INGEST_PORT", "8080")))
    ap.add_argument("--review-port", type=int, default=int(os.environ.get("OMI_REVIEW_PORT", "0")),
                    help="with --serve: read-only transcript review UI port (0=off; needs SSO header)")
    ap.add_argument("--session-pause", type=float, default=float(os.environ.get("OMI_SESSION_PAUSE", "300")),
                    help="with --watch/--serve: aggregate chunks per device into one page per session; "
                         "a session closes after this many seconds without audio or at day end (0 = one page per file)")
    ap.add_argument("--defer", type=float, default=float(os.environ.get("OMI_DEFER_SECONDS", "120")),
                    help="seconds to wait before retrying after a transient (network) failure")
    ap.add_argument("--once", action="store_true", help="with --watch: single scan")
    ap.add_argument("--interval", type=int, default=30, help="with --watch: max seconds between scans")
    ap.add_argument("--settle", type=float, default=float(os.environ.get("OMI_WATCH_SETTLE_S", "1")),
                    help="with --watch: min seconds since a file appeared (ctime) before processing (env OMI_WATCH_SETTLE_S)")
    ap.add_argument("--max-attempts", type=int, default=3, help="with --watch: retries per failing file")
    ap.add_argument("--dry-run", action="store_true", help="transcribe+LLM only; write nothing external")
    ap.add_argument("--test", action="store_true", help="tag wiki page 'test'")
    ap.add_argument("--llm", default=os.environ.get("OMI_LLM", "ollama"), choices=list(P.PROVIDERS))
    ap.add_argument("--llm-model", default=None)
    ap.add_argument("--whisper-url", default=os.environ.get("OMI_WHISPER_URL"),
                    help="speaches/OpenAI-compatible transcription URL (env OMI_WHISPER_URL; required for remote)")
    ap.add_argument("--whisper-model", default=os.environ.get("OMI_WHISPER_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2"))
    ap.add_argument("--transcriber", default=os.environ.get("OMI_TRANSCRIBER", "remote"), choices=["remote", "local"])
    ap.add_argument("--fallback-local", action="store_true", help="use local CPU whisper if remote fails")
    ap.add_argument("--local-model", default=os.environ.get("OMI_LOCAL_WHISPER_MODEL", "small.en"))
    ap.add_argument("--archive-dir", default=os.environ.get("OMI_ARCHIVE_DIR", "~/omi-monologues"))
    ap.add_argument("--no-archive-copy", dest="keep_in_archive", action="store_false")
    ap.add_argument("--label", default="monologue")
    ap.add_argument("--retention-days", type=float, default=float(os.environ.get("OMI_RAW_RETENTION_DAYS", "7")),
                    help="with --watch/--serve: delete published raw audio older than N days (0 = keep forever)")
    args = ap.parse_args(argv)
    if args.serve:
        serve(Path(args.serve).expanduser(), args)
        return 0
    if args.watch:
        watch(Path(args.watch).expanduser(), args)
        return 0
    if not args.file:
        ap.error("file or --watch required")
    if args.session_pause > 0 and not args.dry_run:
        # session mode: clips only reach the LLM as part of a stitched session (no per-clip pages)
        ap.error("single-file publishing is legacy mode only: use --session-pause 0 "
                 "(OMI_SESSION_PAUSE=0), --dry-run, or drop the file into the watched intake")
    r = process(Path(args.file).expanduser(), args)
    print(json.dumps({k: v for k, v in r.items() if k != "transcript"}, indent=2))
    return 0 if r["status"] in ("published", "dry-run") else 3


if __name__ == "__main__":
    sys.exit(main())
