#!/usr/bin/env bash
# Hermetic tests for the canonical scripts/cargo-build-cleanup.sh command
# wrapper (Issue #306):
#
#   bash scripts/cargo-build-cleanup.sh ROOT -- COMMAND [ARG ...]
#
# The wrapper gives COMMAND a unique owned CARGO_TARGET_DIR under
# ROOT/.rust-build-targets/run-XXXXXXXX/target and reclaims it afterwards,
# whether COMMAND succeeds or fails. An abandoned run (owner marker present,
# lock free) is reclaimed by the next invocation's sweep. A caller-set
# CARGO_TARGET_DIR is preserved untouched.
#
# A cargo shim answers `metadata`, so no real cargo, network or sleep is used.
# Every path lives under a throwaway work directory.
set -euo pipefail

# The quality wrapper exports these; the test must stay hermetic.
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR NEAT_CARGO_CLEANUP_ROOT

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLEANUP="${SCRIPT_DIR}/cargo-build-cleanup.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
REAL_PATH="${PATH}"

PASSED=0
FAILED=0

if [[ ! -f "${CLEANUP}" ]]; then
  echo "FAIL: cleanup helper not found: ${CLEANUP}" >&2
  exit 2
fi

assert_eq() {
  local desc="$1" expected="$2" actual="$3"
  if [[ "${expected}" == "${actual}" ]]; then
    echo "  PASS: ${desc}"
    PASSED=$((PASSED + 1))
  else
    echo "  FAIL: ${desc}"
    echo "    expected: '${expected}'"
    echo "    actual:   '${actual}'"
    FAILED=$((FAILED + 1))
  fi
}

# A fixture checkout, printed as its physical path.
make_fixture() {
  mkdir -p "${WORK_DIR}/$1"
  (cd "${WORK_DIR}/$1" && pwd -P)
}

# A cargo that answers `metadata` with $2 as the target directory, on PATH
# ahead of everything else for the wrapper only.
install_cargo_shim() {
  mkdir -p "$1"
  cat >"$1/cargo" <<SHIM
#!/usr/bin/env bash
if [[ "\${1:-}" == "metadata" ]]; then
  printf '%s\n' '{"target_directory":"$2"}'
  exit 0
fi
echo "UNEXPECTED cargo: \$*" >&2
exit 99
SHIM
  chmod +x "$1/cargo"
}

count_runs() {
  local n=0 d
  for d in "$1"/.rust-build-targets/run-*; do
    [[ -e "${d}" ]] && n=$((n + 1))
  done
  echo "${n}"
}

# Run the wrapper over fixture $1 as case $2; the rest is the wrapped command.
run_wrapper() {
  local fixture="$1" name="$2"
  shift 2
  PATH="${WORK_DIR}/shim-${name}:${REAL_PATH}" \
    bash "${CLEANUP}" "${fixture}" -- "$@" \
    >"${WORK_DIR}/${name}.out" 2>"${WORK_DIR}/${name}.err" && RC=0 || RC=$?
}

# Writes 64 KiB into the target directory and records what it saw.
cat >"${WORK_DIR}/cmd.sh" <<'EOF2'
#!/usr/bin/env bash
mkdir -p "${CARGO_TARGET_DIR}"
dd if=/dev/zero of="${CARGO_TARGET_DIR}/ballast" bs=1024 count=64 2>/dev/null
printf '%s\n' "${CARGO_TARGET_DIR}" >"$1.target"
printf '%s\n' "${NEAT_CARGO_CLEANUP_ROOT:-}" >"$1.root"
exit "${2:-0}"
EOF2

echo ""
echo "=== a successful command's output is reclaimed ==="
FIXTURE="$(make_fixture ok)"
install_cargo_shim "${WORK_DIR}/shim-ok" "${FIXTURE}/target"
run_wrapper "${FIXTURE}" ok bash "${WORK_DIR}/cmd.sh" "${WORK_DIR}/ok.seen" 0
assert_eq "wrapper exits 0" "0" "${RC}"
assert_eq "command saw an owned CARGO_TARGET_DIR" "yes" \
  "$(case "$(cat "${WORK_DIR}/ok.seen.target")" in "${FIXTURE}/.rust-build-targets/run-"*) echo yes ;; *) echo no ;; esac)"
assert_eq "command saw NEAT_CARGO_CLEANUP_ROOT" "${FIXTURE}" "$(cat "${WORK_DIR}/ok.seen.root")"
assert_eq "no run-* directory is left" "0" "$(count_runs "${FIXTURE}")"
assert_eq "stderr reports the reclaim" "0" \
  "$(grep -qF "Rust cleanup: reclaimed " "${WORK_DIR}/ok.err"; echo $?)"

echo ""
echo "=== a failing command's output is reclaimed and its status kept ==="
FIXTURE="$(make_fixture fail)"
install_cargo_shim "${WORK_DIR}/shim-fail" "${FIXTURE}/target"
run_wrapper "${FIXTURE}" fail bash "${WORK_DIR}/cmd.sh" "${WORK_DIR}/fail.seen" 7
assert_eq "wrapper exits with the command's status" "7" "${RC}"
assert_eq "no run-* directory is left" "0" "$(count_runs "${FIXTURE}")"
assert_eq "stderr reports the reclaim" "0" \
  "$(grep -qF "Rust cleanup: reclaimed " "${WORK_DIR}/fail.err"; echo $?)"

echo ""
echo "=== an abandoned run is reclaimed by a later invocation's sweep ==="
FIXTURE="$(make_fixture sweep)"
install_cargo_shim "${WORK_DIR}/shim-sweep" "${FIXTURE}/target"
ABANDONED="${FIXTURE}/.rust-build-targets/run-abandoned"
mkdir -p "${ABANDONED}/target"
printf 'neat-ai-cargo-build-v1\n' >"${ABANDONED}/owner"
: >"${ABANDONED}/lock"
dd if=/dev/zero of="${ABANDONED}/target/ballast" bs=1024 count=64 2>/dev/null
run_wrapper "${FIXTURE}" sweep bash "${WORK_DIR}/cmd.sh" "${WORK_DIR}/sweep.seen" 0
assert_eq "wrapper exits 0" "0" "${RC}"
assert_eq "abandoned run is gone" "absent" \
  "$([[ -e "${ABANDONED}" ]] && echo present || echo absent)"
assert_eq "stderr reports the abandoned run reclaimed" "0" \
  "$(grep -qF "Rust cleanup: reclaimed " "${WORK_DIR}/sweep.err" &&
    grep -qF "from ${ABANDONED}" "${WORK_DIR}/sweep.err"; echo $?)"
assert_eq "no run-* directory is left" "0" "$(count_runs "${FIXTURE}")"

echo ""
echo "=== a caller-set CARGO_TARGET_DIR is preserved ==="
FIXTURE="$(make_fixture custom)"
install_cargo_shim "${WORK_DIR}/shim-custom" "${FIXTURE}/target"
CUSTOM="${FIXTURE}/custom-target"
mkdir -p "${CUSTOM}"
printf 'keep\n' >"${CUSTOM}/keepme"
CARGO_TARGET_DIR="${CUSTOM}" run_wrapper "${FIXTURE}" custom \
  bash "${WORK_DIR}/cmd.sh" "${WORK_DIR}/custom.seen" 0
assert_eq "wrapper exits 0" "0" "${RC}"
assert_eq "command saw the caller's exact value" "${CUSTOM}" "$(cat "${WORK_DIR}/custom.seen.target")"
assert_eq "the caller's contents are kept" "present" \
  "$([[ -f "${CUSTOM}/keepme" ]] && echo present || echo absent)"
assert_eq "stderr reports the preserved target" "0" \
  "$(grep -qF "Rust cleanup: preserving operator/shared target ${CUSTOM}" "${WORK_DIR}/custom.err"; echo $?)"
assert_eq "no run-* directory is created" "0" "$(count_runs "${FIXTURE}")"

echo ""
echo "=== a missing -- is a usage error ==="
FIXTURE="$(make_fixture usage)"
bash "${CLEANUP}" "${FIXTURE}" cmd >"${WORK_DIR}/usage.out" 2>"${WORK_DIR}/usage.err" && RC=0 || RC=$?
assert_eq "usage error exits 2" "2" "${RC}"
assert_eq "usage line on stderr" \
  "usage: cargo-build-cleanup.sh ROOT -- COMMAND [ARG ...]" "$(cat "${WORK_DIR}/usage.err")"

echo ""
echo "=== summary: ${PASSED} passed, ${FAILED} failed ==="
[[ "${FAILED}" -eq 0 ]]
