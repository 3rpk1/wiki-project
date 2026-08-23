#!/usr/bin/env bash
set -euo pipefail

# Download the English Wikipedia multistream article dump and matching index.
#
# Usage:
#   ./scripts/download_wikipedia_dump.sh YYYYMMDD
#
# Example:
#   ./scripts/download_wikipedia_dump.sh 20260801
#
# The exact dump version used for the final project should be documented
# explicitly. The script is not run automatically by DVC because the raw
# Wikipedia dump is tens of gigabytes.

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <dump-version>"
    echo "Example: $0 20260801"
    exit 1
fi

DUMP_VERSION="$1"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${ROOT_DIR}/data/raw"

BASE_URL="https://dumps.wikimedia.org/enwiki/${DUMP_VERSION}"

XML="enwiki-${DUMP_VERSION}-pages-articles-multistream.xml.bz2"
INDEX="enwiki-${DUMP_VERSION}-pages-articles-multistream-index.txt.bz2"
CHECKSUMS="enwiki-${DUMP_VERSION}-md5sums.txt"

command -v curl >/dev/null 2>&1 || {
    echo "ERROR: curl is required."
    exit 1
}

command -v md5sum >/dev/null 2>&1 || {
    echo "ERROR: md5sum is required."
    exit 1
}

mkdir -p "${RAW_DIR}"

download() {
    local filename="$1"

    if [[ -f "${RAW_DIR}/${filename}" ]]; then
        echo "Already exists: ${RAW_DIR}/${filename}"
        return
    fi

    echo "Downloading: ${filename}"

    curl \
        --fail \
        --location \
        --retry 3 \
        --continue-at - \
        --output "${RAW_DIR}/${filename}" \
        "${BASE_URL}/${filename}"
}

download "${XML}"
download "${INDEX}"
download "${CHECKSUMS}"

echo
echo "Verifying checksums..."

cd "${RAW_DIR}"

grep -E "[ *]${XML}$" "${CHECKSUMS}" | md5sum -c -
grep -E "[ *]${INDEX}$" "${CHECKSUMS}" | md5sum -c -

echo
echo "Wikipedia dump ready:"
echo "  ${RAW_DIR}/${XML}"
echo "  ${RAW_DIR}/${INDEX}"
