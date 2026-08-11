#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_PYTHON="${OPENPI_PYTHON:-/workspace/zzh/E0dev/.venv-roboreward/bin/python}"

if [[ ! -x "${OPENPI_PYTHON}" ]]; then
    echo "Python environment not found: ${OPENPI_PYTHON}" >&2
    echo "Set OPENPI_PYTHON to the existing OpenPI environment's Python executable." >&2
    exit 1
fi
if [[ $# -lt 2 ]]; then
    echo "Usage: $0 CONFIG EXP_NAME [additional train.py arguments...]" >&2
    exit 2
fi

CONFIG="$1"
EXP_NAME="$2"
shift 2

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
exec "${OPENPI_PYTHON}" scripts/train.py "${CONFIG}" --exp-name "${EXP_NAME}" "$@"
