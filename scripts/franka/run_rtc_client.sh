#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

exec "${REPO_ROOT}/scripts/franka/run_client.sh" --args.rtc "$@"
