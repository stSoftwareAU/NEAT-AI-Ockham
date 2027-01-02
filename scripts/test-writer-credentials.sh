#!/usr/bin/env bash
# Run local workflow fixtures and the pinned provider's bundle against fake HTTP.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

python3 "$ROOT/scripts/check-writer-workflows.py"
python3 "$ROOT/scripts/test-writer-workflows.py"

# Preparation downloads public action code, never credentials. The tests make
# no network calls and generate an ephemeral, unregistered signing key in memory.
provider_ref="$(python3 - "$ROOT" <<'PY'
import importlib.util
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
root = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location('writers', root / 'scripts/check-writer-workflows.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
steps = module.load_workflows(root)['cargo-upgrade.yml']['jobs']['open-pull-request']['steps']
refs = [step['uses'].split('@', 1)[1] for step in steps
        if step.get('uses', '').startswith(module.APP_TOKEN)]
if len(refs) != 1 or re.fullmatch('[a-f0-9]{40}', refs[0]) is None:
    raise ValueError('expected one SHA-pinned App token issuer')
print(refs[0])
PY
)"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT
curl --fail --silent --show-error --retry 3 --retry-all-errors --max-time 30 \
  "https://raw.githubusercontent.com/actions/create-github-app-token/${provider_ref}/dist/main.cjs" \
  -o "$WORK_DIR/app-token.cjs"
node "$ROOT/scripts/test-app-token.mjs" "$WORK_DIR/app-token.cjs"
