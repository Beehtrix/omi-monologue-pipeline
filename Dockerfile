# omi-monologue-pipeline: HTTP ingest (ESP32 BLE bridges) + intake watcher in one container.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev --extra watch

# oura-stager: Ring 5 sleep staging sidecar (open_oura's GBT stager, MIT; see oura-stager/)
FROM rust:1-slim-bookworm AS stager
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /stager
COPY oura-stager/Cargo.toml oura-stager/Cargo.lock ./
COPY oura-stager/src ./src
RUN cargo build --release --locked && strip target/release/oura-stager

FROM python:3.12-slim-bookworm
# ffmpeg: decode ogg/opus wake chunks to PCM for wake-turn stitching (wakestitch.py)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN useradd -u 10001 -m omi && mkdir -p /data/intake /data/archive && chown -R omi /data
COPY --from=build /app /app
COPY --from=stager /stager/target/release/oura-stager /usr/local/bin/oura-stager
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMI_INTAKE_DIR=/data/intake \
    OMI_ARCHIVE_DIR=/data/archive \
    OMI_INGEST_PORT=8080 \
    OMI_WIKI_MODE=graphql
USER 10001
WORKDIR /data
EXPOSE 8080
HEALTHCHECK CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"OMI_INGEST_PORT\"]}/healthz',timeout=3)"
ENTRYPOINT ["omi-pipeline"]
# no --settle: default OMI_WATCH_SETTLE_S (1 s since arrival); was 15 s since recording start (~5 s voice lag)
CMD ["--serve", "/data/intake", "--interval", "60"]
