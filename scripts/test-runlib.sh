#!/usr/bin/env bash
# Hermetic tests for the canonical scripts/runlib.sh (Issue #209).
#
# scripts/runlib.sh is a byte-identical copy of NEAT-AI-core's
# `scripts/runlib.sh` (NEAT-AI-core#680) and is never edited here — these
# tests pin the contract that copy must keep for Ockham:
#
#   * an up-to-date install runs NO cargo command at all and prints
#     `[neat_ai_ockham] already installed v<x>` on stderr, the bin path on
#     stdout;
#   * a missing or stale stamp rebuilds;
#   * the checkout's target/ contract (Issue #306), pinned on a fixture
#     checkout built under the work directory and never on the real one — a
#     build that succeeds makes runlib `rm -rf` the checkout's target/:
#       - an owned target/ is removed after a successful install, and stderr
#         names the path removed and the bytes freed (at least 64 KiB here);
#       - a failed build keeps target/, writes no stamp and removes nothing;
#       - a target directory outside the checkout (a shared CARGO_TARGET_DIR)
#         is kept, and stderr says so.
#
# Every case runs from a fixture checkout under the work directory, never the
# real one, because runlib removes the current checkout's target/.
#
# A cargo shim stands in for the real toolchain and fails loud on any
# invocation the test did not expect, so no real build ever runs. The target/
# cases use a build shim beside it: its `build` creates the artefact the build
# would have left, or fails with exit 101 when SHIM_BUILD_FAILS=1. rustc and
# rustup are shimmed beside it: since NEAT-AI-core#706 runlib.sh gates a build
# on the dependency graph's highest `rust-version`, read through `rustc -vV`
# and `cargo metadata`, and asks rustup for a toolchain when rustc is missing
# or too old. Every case here runs under a throwaway HOME, where a real rustup
# proxy has no default toolchain to offer, so the shim answers as an adequate
# rustc and rustup fails loud — this toolchain needs no repair, and a run that
# reached for one would be a contract change worth seeing.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNLIB="${SCRIPT_DIR}/runlib.sh"
MANIFEST="${REPO_ROOT}/ockham/Cargo.toml"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT
REAL_PATH="${PATH}"
REAL_HOME="${HOME}"

PASSED=0
FAILED=0

if [[ ! -x "${RUNLIB}" ]]; then
  echo "FAIL: runlib not found or not executable: ${RUNLIB}" >&2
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

# The crate version as cargo reads it — the [package] table only, so the
# `version` of a dependency can never be mistaken for the crate's own.
crate_version() {
  awk '
    /^[[:space:]]*\[/ { in_pkg = ($0 ~ /^[[:space:]]*\[package\]/) ? 1 : 0; next }
    !in_pkg { next }
    /^[[:space:]]*version[[:space:]]*=/ {
      sub(/^[^=]*=[[:space:]]*/, "")
      gsub(/"/, "")
      gsub(/[[:space:]]/, "")
      print
      exit
    }
  ' "${MANIFEST}"
}

# A cargo that answers `metadata` with the shape $1 — the `--no-deps` shape
# read for the crate's targets and the resolved graph read for `rust-version`
# alike; it declares none, so no toolchain repair is ever owed — refuses
# everything else — notably `build`, which no test here may reach by accident
# — and records every invocation in CARGO_LOG so "ran no cargo command" can be
# asserted on the calls themselves rather than on their output. Beside it, a
# rustc that reports an adequate version and host, and a rustup that fails
# loud: the toolchain gate must pass through both without a repair.
install_cargo_shim() {
  local bin_dir="$1" metadata="$2"
  mkdir -p "${bin_dir}"
  cat >"${bin_dir}/cargo" <<EOF
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "\$*" >>"\${CARGO_LOG}"
if [[ "\${1:-}" == "metadata" ]]; then
  printf '%s\n' '${metadata}'
  exit 0
fi
echo "UNEXPECTED cargo: \$*" >&2
exit 99
EOF
  cat >"${bin_dir}/rustc" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in
  --version) printf 'rustc 1.99.0 (test shim)\n' ;;
  -vV) printf 'rustc 1.99.0 (test shim)\nhost: x86_64-unknown-linux-gnu\n' ;;
  *) echo "UNEXPECTED rustc: $*" >&2; exit 98 ;;
esac
EOF
  cat >"${bin_dir}/rustup" <<'EOF'
#!/usr/bin/env bash
echo "UNEXPECTED rustup: $* — the shimmed toolchain is adequate, nothing should ask for a repair" >&2
exit 97
EOF
  chmod +x "${bin_dir}/cargo" "${bin_dir}/rustc" "${bin_dir}/rustup"
}

# A cargo that answers `metadata` with $1, as install_cargo_shim does, and
# answers `build` by creating $2/release/neat_ai_ockham — the artefact a real
# build leaves in the target directory the metadata names — or by failing with
# exit 101 when SHIM_BUILD_FAILS=1. Anything else exits 99. rustc and rustup
# come from install_cargo_shim unchanged; its cargo is replaced here.
install_build_shim() {
  local bin_dir="$1" metadata="$2" target_dir="$3"
  install_cargo_shim "${bin_dir}" "${metadata}"
  cat >"${bin_dir}/cargo" <<EOF
#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "\$*" >>"\${CARGO_LOG}"
if [[ "\${1:-}" == "metadata" ]]; then
  printf '%s\n' '${metadata}'
  exit 0
fi
if [[ "\${1:-}" == "build" ]]; then
  if [[ "\${SHIM_BUILD_FAILS:-0}" == "1" ]]; then
    echo "error: test build failure (SHIM_BUILD_FAILS=1)" >&2
    exit 101
  fi
  mkdir -p '${target_dir}/release'
  printf '#!/bin/sh\nexit 0\n' >'${target_dir}/release/neat_ai_ockham'
  chmod +x '${target_dir}/release/neat_ai_ockham'
  exit 0
fi
echo "UNEXPECTED cargo: \$*" >&2
exit 99
EOF
  chmod +x "${bin_dir}/cargo"
}

# A fixture checkout under the work directory holding only what runlib reads:
# the root manifest, the toolchain pin and Ockham's own manifest. Prints its
# physical path, which is the path runlib logs once it resolves symlinks.
make_fixture() {
  local dir="${WORK_DIR}/$1"
  mkdir -p "${dir}/ockham"
  cp "${REPO_ROOT}/Cargo.toml" "${dir}/Cargo.toml"
  cp "${REPO_ROOT}/rust-toolchain.toml" "${dir}/rust-toolchain.toml"
  cp "${REPO_ROOT}/ockham/Cargo.toml" "${dir}/ockham/Cargo.toml"
  (cd "${dir}" && pwd -P)
}

# The `cargo metadata` reply for the fixture whose manifest is $1 and whose
# target directory is $2. It carries Ockham's real shape: a lib and a bin
# target, both named neat_ai_ockham, and the manifest's rust-version of 1.99.
fixture_metadata() {
  printf '%s' "{\"packages\":[{\"name\":\"neat_ai_ockham\",\"version\":\"${VERSION}\",\"manifest_path\":\"$1\",\"rust_version\":\"1.99\",\"targets\":[{\"kind\":[\"lib\"],\"name\":\"neat_ai_ockham\"},{\"kind\":[\"bin\"],\"name\":\"neat_ai_ockham\"}]}],\"target_directory\":\"$2\"}"
}

VERSION="$(crate_version)"
if [[ -z "${VERSION}" ]]; then
  echo "FAIL: could not read the crate version from ${MANIFEST}" >&2
  exit 2
fi
echo "crate version under test: ${VERSION}"

# The four install cases below run from this fixture checkout. Its
# ockham/src/main.rs is the one file the no-cargo fast path reads, so the
# up-to-date case sees the binary shape it expects.
CURRENT_FIXTURE="$(make_fixture current)"
mkdir -p "${CURRENT_FIXTURE}/ockham/src"
: >"${CURRENT_FIXTURE}/ockham/src/main.rs"

METADATA="{\"packages\":[{\"name\":\"neat_ai_ockham\",\"version\":\"${VERSION}\",\"manifest_path\":\"${CURRENT_FIXTURE}/ockham/Cargo.toml\",\"targets\":[{\"kind\":[\"bin\"],\"name\":\"neat_ai_ockham\"}]}],\"target_directory\":\"${WORK_DIR}/target\"}"

# Every case installs into a throwaway CARGO_HOME, never the real one.
new_cargo_home() {
  local dir="${WORK_DIR}/$1/.cargo"
  mkdir -p "${dir}/bin"
  printf '%s' "${dir}"
}

stamp_install() {
  local cargo_home="$1" version="$2"
  printf 'fake\n' >"${cargo_home}/bin/neat_ai_ockham"
  chmod +x "${cargo_home}/bin/neat_ai_ockham"
  printf '%s\n' "${version}" >"${cargo_home}/bin/.neat_ai_ockham.version"
}

cd "${CURRENT_FIXTURE}"

echo ""
echo "=== up to date: no cargo command at all, bin path on stdout ==="
CARGO_HOME="$(new_cargo_home current)"
stamp_install "${CARGO_HOME}" "${VERSION}"
install_cargo_shim "${WORK_DIR}/shim" "${METADATA}"
CARGO_LOG="${WORK_DIR}/current.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
HOME="${WORK_DIR}/current" PATH="${WORK_DIR}/shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/current.out" 2>"${WORK_DIR}/current.err" && RC=0 || RC=$?
assert_eq "up-to-date exits 0" "0" "${RC}"
assert_eq "up-to-date stdout is the installed CLI path" \
  "${CARGO_HOME}/bin/neat_ai_ockham" "$(cat "${WORK_DIR}/current.out")"
assert_eq "up-to-date names the version on stderr" "0" \
  "$(grep -qF "[neat_ai_ockham] already installed v${VERSION}" "${WORK_DIR}/current.err"; echo $?)"
assert_eq "up-to-date runs no cargo command at all" "" \
  "$(cat "${CARGO_LOG}")"

echo ""
echo "=== missing stamp: rebuilds (the shim refuses the build) ==="
CARGO_HOME="$(new_cargo_home nostamp)"
stamp_install "${CARGO_HOME}" "${VERSION}"
rm -f "${CARGO_HOME}/bin/.neat_ai_ockham.version"
CARGO_LOG="${WORK_DIR}/nostamp.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
HOME="${WORK_DIR}/nostamp" PATH="${WORK_DIR}/shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/nostamp.out" 2>"${WORK_DIR}/nostamp.err" && RC=0 || RC=$?
assert_eq "missing stamp attempts a build and the shim refuses it" "99" "${RC}"
assert_eq "refused build names the unexpected cargo build" "0" \
  "$(grep -q 'UNEXPECTED cargo: build' "${WORK_DIR}/nostamp.err"; echo $?)"

echo ""
echo "=== stale stamp: a different version rebuilds ==="
CARGO_HOME="$(new_cargo_home stale)"
stamp_install "${CARGO_HOME}" "0.0.0-not-this-version"
CARGO_LOG="${WORK_DIR}/stale.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
HOME="${WORK_DIR}/stale" PATH="${WORK_DIR}/shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/stale.out" 2>"${WORK_DIR}/stale.err" && RC=0 || RC=$?
assert_eq "stale stamp attempts a build and the shim refuses it" "99" "${RC}"
assert_eq "stale stamp does not report an install" "1" \
  "$(grep -q 'already installed' "${WORK_DIR}/stale.err"; echo $?)"

echo ""
echo "=== missing binary beside a matching stamp rebuilds ==="
CARGO_HOME="$(new_cargo_home nobin)"
stamp_install "${CARGO_HOME}" "${VERSION}"
rm -f "${CARGO_HOME}/bin/neat_ai_ockham"
CARGO_LOG="${WORK_DIR}/nobin.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
HOME="${WORK_DIR}/nobin" PATH="${WORK_DIR}/shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/nobin.out" 2>"${WORK_DIR}/nobin.err" && RC=0 || RC=$?
assert_eq "missing binary attempts a build and the shim refuses it" "99" "${RC}"

cd "${REPO_ROOT}"

echo ""
echo "=== owned target/ removed after a successful install ==="
FIXTURE="$(make_fixture repo-ok)"
mkdir -p "${FIXTURE}/target"
dd if=/dev/zero of="${FIXTURE}/target/ballast" bs=1024 count=64 2>/dev/null
CARGO_HOME="$(new_cargo_home ok)"
install_build_shim "${WORK_DIR}/ok-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${FIXTURE}/target")" "${FIXTURE}/target"
CARGO_LOG="${WORK_DIR}/ok.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
cd "${FIXTURE}"
HOME="${WORK_DIR}/ok" PATH="${WORK_DIR}/ok-shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/ok.out" 2>"${WORK_DIR}/ok.err" && RC=0 || RC=$?
cd "${REPO_ROOT}"
FREED="$(sed -n 's/.*(freed \([0-9][0-9]*\) bytes).*/\1/p' "${WORK_DIR}/ok.err")"
assert_eq "owned target/ build exits 0" "0" "${RC}"
assert_eq "the build ran for the bin target" "0" \
  "$(grep -qF 'build --release --package neat_ai_ockham --bin neat_ai_ockham' "${CARGO_LOG}"; echo $?)"
assert_eq "owned target/ is gone after the install" "absent" \
  "$([[ -e "${FIXTURE}/target" ]] && echo present || echo absent)"
assert_eq "stderr names the removed fixture target/" "0" \
  "$(grep -qF "[neat_ai_ockham] removed ${FIXTURE}/target (freed " "${WORK_DIR}/ok.err"; echo $?)"
assert_eq "the removal frees at least 64 KiB" "yes" \
  "$(if [[ "${FREED:-0}" -ge 65536 ]]; then echo yes; else echo no; fi)"
assert_eq "stdout is exactly the installed CLI path" \
  "${CARGO_HOME}/bin/neat_ai_ockham" "$(cat "${WORK_DIR}/ok.out")"
assert_eq "the version stamp holds the version" "${VERSION}" \
  "$(cat "${CARGO_HOME}/bin/.neat_ai_ockham.version")"

echo ""
echo "=== owned target/ kept after a failed build ==="
FIXTURE="$(make_fixture repo-fail)"
mkdir -p "${FIXTURE}/target"
dd if=/dev/zero of="${FIXTURE}/target/ballast" bs=1024 count=64 2>/dev/null
CARGO_HOME="$(new_cargo_home fail)"
install_build_shim "${WORK_DIR}/fail-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${FIXTURE}/target")" "${FIXTURE}/target"
CARGO_LOG="${WORK_DIR}/fail.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
cd "${FIXTURE}"
SHIM_BUILD_FAILS=1 HOME="${WORK_DIR}/fail" PATH="${WORK_DIR}/fail-shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/fail.out" 2>"${WORK_DIR}/fail.err" && RC=0 || RC=$?
cd "${REPO_ROOT}"
assert_eq "failed build exits with cargo's status" "101" "${RC}"
assert_eq "the failed build was attempted" "0" \
  "$(grep -qF 'build --release' "${CARGO_LOG}"; echo $?)"
assert_eq "owned target/ is kept after the failed build" "present" \
  "$([[ -d "${FIXTURE}/target" ]] && echo present || echo absent)"
assert_eq "owned target/ ballast is kept after the failed build" "present" \
  "$([[ -f "${FIXTURE}/target/ballast" ]] && echo present || echo absent)"
assert_eq "no version stamp is written after the failed build" "absent" \
  "$([[ -e "${CARGO_HOME}/bin/.neat_ai_ockham.version" ]] && echo present || echo absent)"
assert_eq "stderr reports no removal after the failed build" "1" \
  "$(grep -qF 'removed' "${WORK_DIR}/fail.err"; echo $?)"

echo ""
echo "=== shared target directory outside the checkout is kept ==="
FIXTURE="$(make_fixture repo-shared)"
mkdir -p "${WORK_DIR}/shared-target/other-crate"
printf 'keep\n' >"${WORK_DIR}/shared-target/other-crate/keepme"
SHARED="$(cd "${WORK_DIR}/shared-target" && pwd -P)"
CARGO_HOME="$(new_cargo_home shared)"
install_build_shim "${WORK_DIR}/shared-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${SHARED}")" "${SHARED}"
CARGO_LOG="${WORK_DIR}/shared.cargo-calls"
: >"${CARGO_LOG}"
export CARGO_HOME CARGO_LOG
cd "${FIXTURE}"
HOME="${WORK_DIR}/shared" PATH="${WORK_DIR}/shared-shim:${REAL_PATH}" \
  bash "${RUNLIB}" >"${WORK_DIR}/shared.out" 2>"${WORK_DIR}/shared.err" && RC=0 || RC=$?
cd "${REPO_ROOT}"
assert_eq "shared target build exits 0" "0" "${RC}"
assert_eq "shared target keeps the other crate's files" "present" \
  "$([[ -f "${SHARED}/other-crate/keepme" ]] && echo present || echo absent)"
assert_eq "stderr reports the shared target kept outside the checkout" "0" \
  "$(grep -qF "[neat_ai_ockham] kept ${SHARED} (outside the checkout ${FIXTURE})" "${WORK_DIR}/shared.err"; echo $?)"
assert_eq "stderr has no removed line for the shared target" "1" \
  "$(grep -qF 'removed' "${WORK_DIR}/shared.err"; echo $?)"

unset CARGO_HOME CARGO_LOG
HOME="${REAL_HOME}"
export HOME

echo ""
echo "=== summary: ${PASSED} passed, ${FAILED} failed ==="
[[ "${FAILED}" -eq 0 ]]
