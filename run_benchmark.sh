#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

uv run --python 3.12 python -m masmerge.runner --limit 1 --output results/workers.jsonl "$@"
