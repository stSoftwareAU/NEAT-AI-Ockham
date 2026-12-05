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
#   * the owned build output contract (Issue #306, NEAT-AI-core's
#     scripts/cargo-build-cleanup.sh), pinned on fixture checkouts built under
#     the work directory and never on the real one:
#       - a default build goes into a unique
#         <checkout>/.rust-build-targets/run-XXXXXXXX/target, which is
#         reclaimed after success or failure (`Rust cleanup: reclaimed <N>
#         bytes from <run>`); an unmarked legacy <checkout>/target/ is kept;
#       - a caller-set CARGO_TARGET_DIR, or a target directory other than
#         <checkout>/target, is kept (`preserving operator/shared target`);
#       - the already-installed fast path sweeps abandoned run-* directories
#         whose owner marker is present and lock is free, and skips active
#         ones and unrecognised ones.
#
# Every case runs from a fixture checkout under the work directory, never the
# real one.
#
# A cargo shim stands in for the real toolchain and fails loud on any
# invocation the test did not expect, so no real build ever runs. The build
# cases use a build shim beside it: its `build` writes the artefact (and some
# ballast) into the target directory cargo would use, or fails with exit 101
# when SHIM_BUILD_FAILS=1. rustc and rustup are shimmed beside it: since
# NEAT-AI-core#706 runlib.sh gates a build on the dependency graph's highest
# `rust-version`, read through `rustc -vV` and `cargo metadata`, and asks
# rustup for a toolchain when rustc is missing or too old. Every case here
# runs under a throwaway HOME, where a real rustup proxy has no default
# toolchain to offer, so the shim answers as an adequate rustc and rustup
# fails loud — this toolchain needs no repair, and a run that reached for one
# would be a contract change worth seeing.
set -euo pipefail

# The quality wrapper exports these; the test must stay hermetic.
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR NEAT_CARGO_CLEANUP_ROOT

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
  out="\${CARGO_TARGET_DIR:-${target_dir}}"
  mkdir -p "\${out}/release"
  dd if=/dev/zero of="\${out}/ballast" bs=1024 count=64 2>/dev/null
  if [[ "\${SHIM_BUILD_FAILS:-0}" == "1" ]]; then
    echo "error: test build failure (SHIM_BUILD_FAILS=1)" >&2
    exit 101
  fi
  printf '#!/bin/sh\nexit 0\n' >"\${out}/release/neat_ai_ockham"
  chmod +x "\${out}/release/neat_ai_ockham"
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

# Run runlib from fixture $1 with the build shim in $2 and CARGO_HOME $3, under
# the case name $4; extra environment (NAME=value) follows. Sets RC.
run_case() {
  local fixture="$1" shim="$2" cargo_home="$3" name="$4"
  shift 4
  CARGO_LOG="${WORK_DIR}/${name}.cargo-calls"
  : >"${CARGO_LOG}"
  CARGO_HOME="${cargo_home}"
  export CARGO_HOME CARGO_LOG
  cd "${fixture}"
  env "$@" HOME="${WORK_DIR}/${name}" PATH="${shim}:${REAL_PATH}" \
    bash "${RUNLIB}" >"${WORK_DIR}/${name}.out" 2>"${WORK_DIR}/${name}.err" && RC=0 || RC=$?
  cd "${REPO_ROOT}"
}

# Number of run-* directories left under the fixture's scratch root.
count_runs() {
  local n=0 d
  for d in "$1"/.rust-build-targets/run-*; do
    [[ -e "${d}" ]] && n=$((n + 1))
  done
  echo "${n}"
}

legacy_ballast() {
  mkdir -p "$1/target"
  dd if=/dev/zero of="$1/target/ballast" bs=1024 count=64 2>/dev/null
}

echo ""
echo "=== owned build output reclaimed after a successful install ==="
FIXTURE="$(make_fixture repo-ok)"
legacy_ballast "${FIXTURE}"
install_build_shim "${WORK_DIR}/ok-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${FIXTURE}/target")" "${FIXTURE}/target"
CARGO_HOME="$(new_cargo_home ok)"
run_case "${FIXTURE}" "${WORK_DIR}/ok-shim" "${CARGO_HOME}" ok
RECLAIMED="$(sed -n "s|^Rust cleanup: reclaimed \([0-9][0-9]*\) bytes from ${FIXTURE}/.rust-build-targets/run-.*|\1|p" "${WORK_DIR}/ok.err")"
assert_eq "owned success exits 0" "0" "${RC}"
assert_eq "the build ran for the bin target" "0" \
  "$(grep -qF 'build --release --package neat_ai_ockham --bin neat_ai_ockham' "${CARGO_LOG}"; echo $?)"
assert_eq "stdout is exactly the installed CLI path" \
  "${CARGO_HOME}/bin/neat_ai_ockham" "$(cat "${WORK_DIR}/ok.out")"
assert_eq "the version stamp holds the version" "${VERSION}" \
  "$(cat "${CARGO_HOME}/bin/.neat_ai_ockham.version")"
assert_eq "no run-* directory is left behind" "0" "$(count_runs "${FIXTURE}")"
assert_eq "stderr reports the reclaimed run directory" "yes" \
  "$(if [[ -n "${RECLAIMED}" ]]; then echo yes; else echo no; fi)"
assert_eq "the reclaim is at least 64 KiB" "yes" \
  "$(if [[ "${RECLAIMED:-0}" -ge 65536 ]]; then echo yes; else echo no; fi)"
assert_eq "the unmarked legacy target/ is preserved" "present" \
  "$([[ -f "${FIXTURE}/target/ballast" ]] && echo present || echo absent)"

echo ""
echo "=== owned build output reclaimed after a failed build ==="
FIXTURE="$(make_fixture repo-fail)"
legacy_ballast "${FIXTURE}"
install_build_shim "${WORK_DIR}/fail-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${FIXTURE}/target")" "${FIXTURE}/target"
CARGO_HOME="$(new_cargo_home fail)"
run_case "${FIXTURE}" "${WORK_DIR}/fail-shim" "${CARGO_HOME}" fail SHIM_BUILD_FAILS=1
assert_eq "failed build exits with cargo's status" "101" "${RC}"
assert_eq "the failed build was attempted" "0" \
  "$(grep -qF 'build --release' "${CARGO_LOG}"; echo $?)"
assert_eq "no version stamp is written after the failed build" "absent" \
  "$([[ -e "${CARGO_HOME}/bin/.neat_ai_ockham.version" ]] && echo present || echo absent)"
assert_eq "no run-* directory is left behind" "0" "$(count_runs "${FIXTURE}")"
assert_eq "stderr reports the reclaim after the failed build" "0" \
  "$(grep -qF "Rust cleanup: reclaimed " "${WORK_DIR}/fail.err"; echo $?)"
assert_eq "the unmarked legacy target/ is preserved" "present" \
  "$([[ -f "${FIXTURE}/target/ballast" ]] && echo present || echo absent)"

echo ""
echo "=== shared target directory outside the checkout is preserved ==="
FIXTURE="$(make_fixture repo-shared)"
legacy_ballast "${FIXTURE}"
mkdir -p "${WORK_DIR}/shared-target/other-crate"
printf 'keep\n' >"${WORK_DIR}/shared-target/other-crate/keepme"
SHARED="$(cd "${WORK_DIR}/shared-target" && pwd -P)"
install_build_shim "${WORK_DIR}/shared-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${SHARED}")" "${SHARED}"
CARGO_HOME="$(new_cargo_home shared)"
run_case "${FIXTURE}" "${WORK_DIR}/shared-shim" "${CARGO_HOME}" shared
assert_eq "shared target build exits 0" "0" "${RC}"
assert_eq "shared target keeps the other crate's files" "present" \
  "$([[ -f "${SHARED}/other-crate/keepme" ]] && echo present || echo absent)"
assert_eq "stderr reports the preserved shared target" "0" \
  "$(grep -qF "Rust cleanup: preserving operator/shared target ${SHARED}" "${WORK_DIR}/shared.err"; echo $?)"
assert_eq "stderr has no reclaim line" "1" \
  "$(grep -qF 'reclaimed' "${WORK_DIR}/shared.err"; echo $?)"
assert_eq "no scratch run directory is created" "0" "$(count_runs "${FIXTURE}")"

echo ""
echo "=== caller-provided CARGO_TARGET_DIR inside the checkout is preserved ==="
FIXTURE="$(make_fixture repo-custom)"
legacy_ballast "${FIXTURE}"
mkdir -p "${FIXTURE}/custom-target"
printf 'keep\n' >"${FIXTURE}/custom-target/keepme"
install_build_shim "${WORK_DIR}/custom-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${FIXTURE}/target")" "${FIXTURE}/target"
CARGO_HOME="$(new_cargo_home custom)"
run_case "${FIXTURE}" "${WORK_DIR}/custom-shim" "${CARGO_HOME}" custom \
  "CARGO_TARGET_DIR=${FIXTURE}/custom-target"
assert_eq "custom target build exits 0" "0" "${RC}"
assert_eq "custom target contents are kept" "present" \
  "$([[ -f "${FIXTURE}/custom-target/keepme" ]] && echo present || echo absent)"
assert_eq "stderr reports the preserved custom target" "0" \
  "$(grep -qF "Rust cleanup: preserving operator/shared target ${FIXTURE}/custom-target" "${WORK_DIR}/custom.err"; echo $?)"
assert_eq "stderr has no reclaim line" "1" \
  "$(grep -qF 'reclaimed' "${WORK_DIR}/custom.err"; echo $?)"
assert_eq "no scratch run directory is created" "0" "$(count_runs "${FIXTURE}")"

echo ""
echo "=== abandoned run reclaimed by the already-installed sweep ==="
FIXTURE="$(make_fixture repo-sweep)"
mkdir -p "${FIXTURE}/ockham/src"
: >"${FIXTURE}/ockham/src/main.rs"
legacy_ballast "${FIXTURE}"
SCRATCH="${FIXTURE}/.rust-build-targets"
for run in run-abandoned run-active; do
  mkdir -p "${SCRATCH}/${run}/target"
  printf 'neat-ai-cargo-build-v1\n' >"${SCRATCH}/${run}/owner"
  : >"${SCRATCH}/${run}/lock"
  dd if=/dev/zero of="${SCRATCH}/${run}/target/ballast" bs=1024 count=64 2>/dev/null
done
mkdir -p "${SCRATCH}/run-unmarked/target"
dd if=/dev/zero of="${SCRATCH}/run-unmarked/target/ballast" bs=1024 count=64 2>/dev/null
# Hold run-active's lock the way a live build does (flock, or the helper's Perl
# fallback where flock is absent); fd 7 is released once the run is over.
exec 7<>"${SCRATCH}/run-active/lock"
if command -v flock >/dev/null 2>&1; then
  flock -n 7
else
  perl -MFcntl=:flock -e 'flock(STDIN, LOCK_EX | LOCK_NB) or exit 1' <&7
fi
CARGO_HOME="$(new_cargo_home sweep)"
stamp_install "${CARGO_HOME}" "${VERSION}"
install_cargo_shim "${WORK_DIR}/sweep-shim" \
  "$(fixture_metadata "${FIXTURE}/ockham/Cargo.toml" "${FIXTURE}/target")"
run_case "${FIXTURE}" "${WORK_DIR}/sweep-shim" "${CARGO_HOME}" sweep
exec 7>&-
assert_eq "sweep run exits 0" "0" "${RC}"
assert_eq "sweep run runs no build" "0" "$(grep -c '^build' "${CARGO_LOG}" || true)"
assert_eq "abandoned run is gone" "absent" \
  "$([[ -e "${SCRATCH}/run-abandoned" ]] && echo present || echo absent)"
assert_eq "abandoned run is reported reclaimed" "0" \
  "$(grep -E '^Rust cleanup: reclaimed [0-9]+ bytes from ' "${WORK_DIR}/sweep.err" | grep -qF "bytes from ${SCRATCH}/run-abandoned"; echo $?)"
assert_eq "active run is kept" "present" \
  "$([[ -f "${SCRATCH}/run-active/target/ballast" ]] && echo present || echo absent)"
assert_eq "active run is reported skipped" "0" \
  "$(grep -qF "Rust cleanup: skipped active build/test output ${SCRATCH}/run-active" "${WORK_DIR}/sweep.err"; echo $?)"
assert_eq "unmarked run is kept" "present" \
  "$([[ -f "${SCRATCH}/run-unmarked/target/ballast" ]] && echo present || echo absent)"
assert_eq "unmarked run is reported skipped" "0" \
  "$(grep -qF "Rust cleanup: skipped unrecognised or symlinked output ${SCRATCH}/run-unmarked" "${WORK_DIR}/sweep.err"; echo $?)"
assert_eq "the unmarked legacy target/ is preserved" "present" \
  "$([[ -f "${FIXTURE}/target/ballast" ]] && echo present || echo absent)"

unset CARGO_HOME CARGO_LOG
HOME="${REAL_HOME}"
export HOME

echo ""
echo "=== summary: ${PASSED} passed, ${FAILED} failed ==="
[[ "${FAILED}" -eq 0 ]]
