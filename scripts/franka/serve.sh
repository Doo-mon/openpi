#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_PYTHON="${OPENPI_PYTHON:-/workspace/zzh/E0dev/.venv-roboreward/bin/python}"

if [[ ! -x "${OPENPI_PYTHON}" ]]; then
    echo "Python environment not found: ${OPENPI_PYTHON}" >&2
    exit 1
fi
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 CONFIG CHECKPOINT_DIR [PORT] [additional serve_policy.py arguments...]" >&2
    exit 2
fi

CONFIG="$1"
CHECKPOINT_DIR="$2"
PORT="${3:-8000}"
if [[ $# -ge 3 ]]; then
    shift 3
else
    shift 2
fi

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
exec "${OPENPI_PYTHON}" scripts/serve_policy.py --port "${PORT}" policy:checkpoint \
    --policy.config "${CONFIG}" \
    --policy.dir "${CHECKPOINT_DIR}" \
    "$@"
