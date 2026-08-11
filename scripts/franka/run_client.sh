#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_PYTHON="${OPENPI_PYTHON:-python}"

if ! command -v "${OPENPI_PYTHON}" >/dev/null 2>&1; then
    echo "Python interpreter not found: ${OPENPI_PYTHON}" >&2
    exit 1
fi

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
exec "${OPENPI_PYTHON}" -m examples.franka_real.main "$@"
