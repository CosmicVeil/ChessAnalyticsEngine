# One image for every Python process: Flask, the three web workers,
# the core pipeline supervisor, and the migration job. Compose picks
# the process with `command`.

# Stockfish for the player-check worker. The player model was trained on
# Stockfish 19 and scores shift with another version, so this is the official
# release, pinned by checksum, and not Debian's older package. Measure the
# player model again before changing the version.
FROM python:3.14-slim AS stockfish-arm64
ADD --checksum=sha256:fe26cfd1d9db4c8af3d21e24d9ff34cacb31c1f940085a7583da11796f2bac01 \
    https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-arm64-universal.tar.gz \
    /stockfish.tar.gz

FROM python:3.14-slim AS stockfish-amd64
ADD --checksum=sha256:9defc0d4e55d49c65a6d042f3e571a39fcea499ade6dbe741b53b8c65e03611f \
    https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-linux-x86-64-universal.tar.gz \
    /stockfish.tar.gz

# BuildKit only builds the stage that matches the machine.
FROM stockfish-${TARGETARCH} AS stockfish
RUN tar -xzf /stockfish.tar.gz -C /tmp \
    && install -D -m 755 /tmp/stockfish/stockfish-linux-*-universal /opt/stockfish/stockfish \
    && install -m 644 /tmp/stockfish/Copying.txt /opt/stockfish/

FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first so code edits do not reinstall torch and xgboost.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY --from=stockfish /opt/stockfish/ /opt/stockfish/
ENV STOCKFISH_PATH=/opt/stockfish/stockfish

COPY alembic.ini ./
COPY webapp/ webapp/
COPY python-pipeline/ python-pipeline/
# Includes ml-model/models/ when it exists locally; the inference workers
# refuse to start without those trained artifacts.
COPY ml-model/ ml-model/

EXPOSE 5000
