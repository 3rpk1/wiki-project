#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

if docker info >/dev/null 2>&1; then
    DOCKER=(docker)
elif command -v sudo >/dev/null 2>&1 && sudo docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
else
    echo "ERROR: Docker is not accessible." >&2
    echo "Run Docker as your user or with sudo privileges." >&2
    exit 1
fi

exec "${DOCKER[@]}" compose run --rm \
    --user "${HOST_UID}:${HOST_GID}" \
    --env HOME=/tmp \
    training \
    "$@"
