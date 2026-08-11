#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OPENPI_PYTHON="${OPENPI_PYTHON:-/workspace/zzh/E0dev/.venv-roboreward/bin/python}"

if [[ ! -x "${OPENPI_PYTHON}" ]]; then
    echo "Python environment not found: ${OPENPI_PYTHON}" >&2
    exit 1
fi

export PYTHONPATH="${REPO_ROOT}/src:${REPO_ROOT}/packages/openpi-client/src:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
cd "${REPO_ROOT}"
exec "${OPENPI_PYTHON}" -m examples.franka_real.main "$@"
