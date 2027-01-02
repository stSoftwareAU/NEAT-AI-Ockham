#!/usr/bin/env bash
# Download the workflow-pinned public issuer bundle before running offline tests.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"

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
curl --fail --silent --show-error --retry 3 --retry-all-errors --max-time 30 \
  "https://raw.githubusercontent.com/actions/create-github-app-token/${provider_ref}/dist/main.cjs"
