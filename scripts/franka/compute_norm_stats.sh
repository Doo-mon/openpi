#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_PYTHON="${OPENPI_PYTHON:-python}"

if ! command -v "${OPENPI_PYTHON}" >/dev/null 2>&1; then
    echo "Python interpreter not found: ${OPENPI_PYTHON}" >&2
    exit 1
fi
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 CONFIG [additional compute_norm_stats_new.py arguments...]" >&2
    exit 2
fi

CONFIG="$1"
shift

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
exec "${OPENPI_PYTHON}" scripts/compute_norm_stats_new.py --config-name "${CONFIG}" "$@"
