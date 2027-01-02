#!/usr/bin/env bash
# Run workflow fixtures and a prepared issuer bundle without network access.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ "$#" -ne 1 || ! -s "$1" ]]; then
  echo "Usage: $0 <prepared-app-token-bundle>" >&2
  exit 2
fi
python3 "$ROOT/scripts/check-writer-workflows.py"
python3 "$ROOT/scripts/test-writer-workflows.py"
node "$ROOT/scripts/test-app-token.mjs" "$1"
