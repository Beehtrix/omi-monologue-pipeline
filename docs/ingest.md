# Ingest service (k8s) — HTTP endpoint + watcher

`omi-pipeline --serve /data/intake` (container default) runs:
- an HTTP ingest on `:8080` for ESP32-S3 BLE bridges on the IoT VLAN, and
- the intake watcher (transcribe on speaches → LLM → Wiki.js + Todoist).

Image: `ghcr.io/inxaos-repo/omi-monologue-pipeline` (GHA `image.yml`; tags `latest`, `sha-<full sha>`, `v*`).

## API
Auth: `Authorization: Bearer $OMI_INGEST_TOKEN` (auth is disabled if the variable is unset; always set it in k8s).
- `GET /healthz` → `ok`
- `POST /v1/frames?device=<id>&start=<epoch>&format=lp16|omi-sd&codec=21`. The body is raw Opus.
  - `lp16` = repeated `[len u16 LE][frame]` (live stream from a bridge).
  - `omi-sd` = block-aligned pendant storage bytes (440-byte blocks of `[len u8][frame]`).
  - The server muxes the frames into Ogg Opus.
- `POST /v1/segments?device=<id>&start=<epoch>&ext=ogg|opus|wav|m4a|mp3|flac|webm`. The body is a complete file.
- Responses:
  - `201 {"file","frames","bytes"}` on success.
  - Errors: 400, 401, 413 (> `OMI_INGEST_MAX_BYTES`, default 64 MiB), 415.
- Writes are atomic (`.part` → rename). `start` becomes the file's mtime, which becomes the wiki page date.

Example:
`curl -H "Authorization: Bearer $T" --data-binary @seg.ogg "http://omi-ingest:8080/v1/segments?device=desk&start=$(date +%s)"`

## Watcher behaviour
- A file is processed once it is settled (unchanged across two scans and older than `--settle`).
- State is kept in `/data/intake/.omi-state.json`. Published raw audio is deleted after `OMI_RAW_RETENTION_DAYS` (default 7, #4); unprocessed audio is never deleted.
- **Transient failures are deferred, not failed.** This covers speaches on the GPU host unreachable, timeouts, DNS errors, HTTP 5xx and 429. The file is retried every `OMI_DEFER_SECONDS` (default 120) forever, and these retries don't use up attempts.
- Other errors count as attempts (`--max-attempts`, default 3) with backoff.
- Wiki pages are created via GraphQL `pages.create` with a no-clobber check (`OMI_WIKI_MODE=graphql`; the image has no wiki_push.py).

## Environment
| Var | Purpose |
|---|---|
| `ANTHROPIC_API_KEY` | LLM (secret) |
| `WIKIJS_TOKEN`, `WIKIJS_URL` | wiki (secret; URL required, e.g. `https://wiki.example.lan`) |
| `TODOIST_TOKEN` | tasks (secret) |
| `OMI_INGEST_TOKEN` | bridge auth (secret) |
| `OMI_WHISPER_URL` | required, e.g. `http://<ix-host>:8001/v1/audio/transcriptions` |
| `OMI_INTAKE_DIR` / `OMI_ARCHIVE_DIR` | `/data/intake`, `/data/archive` |
| `OMI_DEFER_SECONDS`, `OMI_INGEST_PORT` | 120, 8080 |
| `OMI_WIKI_PREFIX` / `OMI_WIKI_TEST_PREFIX` | `journal/monologues` / `test/omi-monologues`. Files from a device id starting with `test` (`omi-test*`) are TEST: test prefix, `test` tag, Todoist label `omi-test`, titles prefixed TEST. |

## What the inxaos-flux HelmRelease needs (not opened yet)
- **Deployment:** 1 replica, strategy `Recreate`. The state file is single-writer.
  - Image: `ghcr.io/inxaos-repo/omi-monologue-pipeline:sha-…` (digest-pinned).
  - Runs as uid 10001 with `fsGroup: 10001`.
  - Probes: `httpGet /healthz :8080`.
- **Storage:** one NAS-backed PVC (NFS, RWX or RWO) mounted at `/data`, holding `intake/` and `archive/`. Size it for audio at about 14 MB per recorded hour, with 7-day raw retention (#4) — roughly a week of audio plus small transcripts.
- **SOPS secret** with `ANTHROPIC_API_KEY`, `WIKIJS_TOKEN`, `TODOIST_TOKEN` and `OMI_INGEST_TOKEN`, injected through `envFrom`.
- **Network:**
  - A Service on port 8080 that the ESP32 bridges on the IoT VLAN can reach. Options: a LoadBalancer IP (MetalLB) on the LAN, or an ingress with TLS, but a plain-HTTP LB IP is simpler for ESP32. Firewall: IoT VLAN → that IP:8080 only.
  - Egress from the pod to the GPU host `<ix-host>:8001` (speaches), `<wiki-host>`, `api.anthropic.com` and `api.todoist.com`.
- **Ghcr pull:** the package must be public, or the cluster needs an imagePullSecret.

## Transcripts -> Hindsight memory (bank `bob`)

When a session closes (before wiki publish, so a held/failed publish never blocks it) the closer
queues one memory item in `<archive>/memory-outbox/<sid>.json`. A watcher tick retains it via
`POST /v1/default/banks/bob/memories` (document_id `omi:<sid>`, idempotent) and moves it to
`memory-sent/`. Tags: `source:omi`, `channel:omi-pendant`, `device:<id>`, `speaker:<label>`
(`unlabeled` until diarization is wired), `wake:hey-bob` when a chunk carries a detection.
Failures back off exponentially (cap `OMI_MEMORY_MAX_BACKOFF`, 1800s), log `!!! HINDSIGHT RETAIN
FAILED`, and count `omi_memory_failures_total`; gauge `omi_memory_outbox_pending`. The outbox is
bounded (`OMI_MEMORY_OUTBOX_MAX`, 5000): overflow moves the oldest to `memory-dead/` (kept on disk).
Raw transcripts remain in the archive PVC chunk JSON regardless. Env: `HINDSIGHT_API_KEY`
(required, enables), `HINDSIGHT_URL`, `OMI_MEMORY_BANK`, `OMI_MEMORY_ENABLED=0` to disable.

## Short-term transcript window (Hey Bob context)

`GET /v1/transcripts/recent?minutes=15[&device=D][&since=EPOCH&until=EPOCH]` with
`Authorization: Bearer $OMI_INGEST_TOKEN` reads the per-chunk transcripts on the archive PVC
(durable, written right after STT; no Hindsight round-trip). Returns `chunks`, joined `text`,
`lag_s` (now minus end of the newest transcribed chunk) and `wake`: the newest "Hey Bob" in the
window with `detected_at`, `question` (text after the phrase until an empty chunk or a gap over
`OMI_WAKE_PAUSE_S`, 3s), `question_complete`, and `context` (everything said before it).
Wake detection is a text match on the transcript (hey/hay/hi + bob); segments with a match are
also tagged `wake:hey-bob` in Hindsight. The watcher re-scans pending files every 1s (was 5s).

## Speaker labels (Sonnet, text-only)

At session close the Hindsight outbox item is labeled by `diarize.Diarizer` (background thread,
Anthropic Messages API, `OMI_DIARIZE_MODEL`, default `claude-sonnet-5-5`). This is text-only
inference, not acoustic diarization: one dominant speaker per ~10 s line (`Damon` = wearer,
`Speaker A/B` or a clearly established name) plus a confidence. Labels are persisted in
`<archive>/<sid>.speakers.json` and in each `*.chunk.json` (`speaker`, so `/v1/transcripts/recent`
shows them after the session closes; the Hey Bob path is untouched). Tags: `speaker:damon`,
`speaker:other`, `speaker:<name>`. Failure (no key, API error, cap, >`OMI_DIARIZE_WAIT_S`) ->
retained unlabeled, `omi_diarize_failures_total`. Cost guards: `OMI_DIARIZE_CHUNK_TOKENS` (12000),
`OMI_DIARIZE_MAX_INPUT_TOKENS` (60000/session), `OMI_DIARIZE_DAILY_CALLS` (200/day).

## Outbound speech (Bob's voice, Higgs TTS)

This is the speech OUTPUT path only (see `speak.py`). Nothing here acts on voice input. Set `OMI_TTS_URL`
(Higgs on Ix: `http://192.168.2.25:8040/v1/audio/speech`). Optional: `OMI_TTS_MODEL`,
`OMI_TTS_VOICE` (default `bob`), `OMI_SPEAK_TTL_S` (120), `OMI_SPEAK_MAX_CHARS` (600).

- `POST /v1/speak?device=D` `{"text": "..."}`: queue an utterance for device D (202)
- `POST /v1/speak/test?device=D`: queue a canned test line
- `GET /v1/speak/next?device=D&wait=25`: long-poll, returns 200 with item JSON or 204
- `GET /v1/speak/audio?id=ID`: raw PCM s16le mono 24 kHz, streamed live from Higgs
- `POST /v1/speak/played?device=D` `{"id","ttfa_ms","played_ms","bytes"}`: phone playback report (log + gauges)

The queue is in-memory and items expire after the TTL, so stale speech never plays late.
Measured 2026-11-30: Higgs first audio byte arrives in ~0.42-0.72 s, and rendering runs at ~0.6x realtime.

## `POST /v1/oura/events` live HR

Besides `frames` (ring event-log hex), a batch may carry `live_hr: [{"t": <unix s>, "bpm": <int>}]`
(at most 600; bpm 25-240; anything else is dropped). The phone bridge's **Take reading now** sends
these from the ring's live HR stream. They land in the jsonl file and in `heart_rate` with
`ts_estimated = false`, so they show up as `latest_hr_bpm` / `latest_hr_at` in `/v1/oura/summary`.
