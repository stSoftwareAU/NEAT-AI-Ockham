#!/usr/bin/env bash
# Local gate — mirrors `.github/workflows/ci.yml` quality checks.
set -euo pipefail


if [ -f "$HOME/.cargo/env" ]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

# The canonical helper owns build output for this complete gate, including failures.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ "${NEAT_CARGO_CLEANUP_ROOT:-}" != "$REPO_ROOT" ]]; then
  exec bash "$REPO_ROOT/scripts/cargo-build-cleanup.sh" "$REPO_ROOT" -- bash "$REPO_ROOT/quality.sh" "$@"
fi

export RUSTFLAGS="-D warnings"
echo "Pre-deployment Quality Check (NEAT-AI-Ockham)"
echo "=============================================="

echo "Checking bash script syntax..."
find . -name "*.sh" -type f -not -path "./target/*" -not -path "./.git/*" -exec bash -n {} \;

echo "Running shellcheck on bash scripts..."
if ! command -v shellcheck &>/dev/null; then
  echo "shellcheck is required — install: https://github.com/koalaman/shellcheck#installing"
  exit 1
fi
SHELLCHECK_FAILED=0
while IFS= read -r script; do
  echo "  shellcheck: $script"
  if ! shellcheck -x -s bash "$script"; then
    SHELLCHECK_FAILED=1
  fi
done < <(find . -name "*.sh" -type f -not -path "./target/*" -not -path "./.git/*")
if [[ "$SHELLCHECK_FAILED" -ne 0 ]]; then
  echo "shellcheck: FAILED"
  exit 1
fi
echo "shellcheck: all scripts passed"

echo "Checking the canonical scripts/runlib.sh contract (Issue #209)..."
./scripts/test-runlib.sh

echo "Checking the CI step that refreshes scripts/runlib.sh (Issue #209)..."
./scripts/test-runlib-refresh.sh

echo "Checking the canonical scripts/family-pins.sh contract (Issue #210)..."
./scripts/test-family-pins.sh

echo "Checking the CI steps that refresh and run scripts/family-pins.sh (Issue #210)..."
./scripts/test-family-pins-refresh.sh

echo "Checking routine writer workflows and credential recovery..."
writer_bundle="$(mktemp)"
trap 'rm -f "$writer_bundle"' EXIT
./scripts/prepare-writer-test-provider.sh >"$writer_bundle"
./scripts/test-writer-credentials.sh "$writer_bundle" < /dev/null
rm -f "$writer_bundle"
trap - EXIT

echo "Running codespell preflight..."
if ! ./scripts/spell-check.sh; then
  echo "spell-check: FAILED — fix the typos above or update .codespellrc"
  exit 1
fi

if command -v markdownlint-cli2 &>/dev/null; then
  echo "Running markdownlint-cli2..."
  markdownlint-cli2
else
  echo "markdownlint-cli2 not installed — skipping (CI runs it for real)"
fi

if command -v actionlint &>/dev/null; then
  echo "Running actionlint..."
  actionlint
else
  echo "actionlint not installed — skipping (CI runs it for real)"
fi

echo "Checking owned build cleanup..."
./scripts/test-build-cleanup.sh

echo "Running licence and dependency audit (cargo-deny)..."
if ! command -v cargo-deny &>/dev/null; then
  echo "cargo-deny is required — install: cargo install cargo-deny --locked"
  exit 1
fi
cargo deny check

echo "Checking formatting..."
cargo fmt --all -- --check

echo "Running linter..."
cargo clippy --workspace --all-targets --all-features -- \
  -D warnings \
  -D clippy::filter_next \
  -D clippy::collapsible_if

echo "Running tests..."
cargo test --workspace --all-features -- --test-threads=2

echo "Building documentation..."
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --all-features

echo "All quality checks passed!"
