#!/usr/bin/env bash
# Hermetic tests for the CI step that refreshes scripts/runlib.sh and its
# sourced helper scripts/cargo-build-cleanup.sh (Issues #209, #306).
#
# The step is the only thing standing between NEAT-AI-core's `Develop` and a
# commit on this repository's PR branch, so its failure paths are worth more
# than a reading of the YAML. The step's own `run:` body is lifted out of
# `.github/workflows/ci.yml` and executed against a `gh` shim — no network, no
# token, nothing fetched — over a throwaway fixture repository.
#
# What it pins:
#   * an unfetchable file fails the step and leaves the local copy alone;
#   * a body that is not a script fails the step and leaves the copy alone;
#   * a differing, healthy copy is installed;
#   * an identical copy is left alone;
#   * a copy that is valid bash but breaks the install contract fails the step
#     — the gate that stops ungated bytes riding the job's commit;
#   * the runlib.sh / cargo-build-cleanup.sh pair travels together: a failure
#     fetching or validating either leaves BOTH local copies unchanged, a
#     differing or missing helper alone is installed, and a helper that breaks
#     the cleanup contract fails the step;
#   * the commit step stages and commits a refreshed cargo-build-cleanup.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORKFLOW="${REPO_ROOT}/.github/workflows/ci.yml"
CANONICAL="${SCRIPT_DIR}/runlib.sh"
CANONICAL_HELPER="${SCRIPT_DIR}/cargo-build-cleanup.sh"
WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

PASSED=0
FAILED=0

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

# The `run:` body of the step named $2, dedented to column 0 — the same lines
# the runner executes.
extract_step() {
  awk -v want="      - name: $2" '
    $0 == want { found = 1; next }
    !found { next }
    !collecting && /^        run: \|$/ { collecting = 1; next }
    !collecting { next }
    /^[^ ]/ { exit }
    /^ {0,9}[^ ]/ { exit }
    { print substr($0, 11) }
  ' "$1"
}

STEP="${WORK_DIR}/step.sh"
extract_step "${WORKFLOW}" "Refresh scripts/runlib.sh from NEAT-AI-core" >"${STEP}"
if [[ ! -s "${STEP}" ]]; then
  echo "FAIL: could not extract the refresh step from ${WORKFLOW}" >&2
  exit 2
fi
bash -n "${STEP}" || {
  echo "FAIL: the extracted refresh step is not valid bash" >&2
  exit 2
}

# A `gh` that serves <payload dir>/<name> for whichever `scripts/<name>` is in
# its arguments, or fails when that file is missing or holds exactly `FAIL`.
# Nothing here touches the network.
install_gh_shim() {
  local bin_dir="$1" payload_dir="$2"
  mkdir -p "${bin_dir}"
  cat >"${bin_dir}/gh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
file=""
for arg in "\$@"; do
  case "\${arg}" in
    *scripts/runlib.sh\?*) file="${payload_dir}/runlib.sh" ;;
    *scripts/cargo-build-cleanup.sh\?*) file="${payload_dir}/cargo-build-cleanup.sh" ;;
    *) ;;
  esac
done
if [[ -z "\${file}" || ! -f "\${file}" || "\$(cat "\${file}")" == "FAIL" ]]; then
  echo "gh: simulated fetch failure" >&2
  exit 1
fi
cat "\${file}"
EOF
  chmod +x "${bin_dir}/gh"
}

# A payload directory serving $2 as runlib.sh and $3 as cargo-build-cleanup.sh
# (each a file path, or the literal FAIL). Prints the directory.
new_payload() {
  local dir="${WORK_DIR}/$1.payload"
  mkdir -p "${dir}"
  if [[ "$2" == "FAIL" ]]; then printf 'FAIL' >"${dir}/runlib.sh"; else cp "$2" "${dir}/runlib.sh"; fi
  if [[ "$3" == "FAIL" ]]; then printf 'FAIL' >"${dir}/cargo-build-cleanup.sh"; else cp "$3" "${dir}/cargo-build-cleanup.sh"; fi
  printf '%s' "${dir}"
}

# A fixture repository: just enough for runlib.sh and its contract tests to run.
new_fixture() {
  local dir="${WORK_DIR}/$1"
  mkdir -p "${dir}/scripts" "${dir}/ockham/src"
  cp "${REPO_ROOT}/Cargo.toml" "${dir}/Cargo.toml"
  cp "${REPO_ROOT}/ockham/Cargo.toml" "${dir}/ockham/Cargo.toml"
  : >"${dir}/ockham/src/main.rs"
  cp "${SCRIPT_DIR}/test-runlib.sh" "${dir}/scripts/test-runlib.sh"
  cp "${SCRIPT_DIR}/test-cargo-build-cleanup.sh" "${dir}/scripts/test-cargo-build-cleanup.sh"
  printf '#!/usr/bin/env bash\n# a stale copy\nexit 0\n' >"${dir}/scripts/runlib.sh"
  printf '#!/usr/bin/env bash\n# a stale helper\nexit 0\n' >"${dir}/scripts/cargo-build-cleanup.sh"
  chmod +x "${dir}/scripts/runlib.sh" "${dir}/scripts/cargo-build-cleanup.sh"
  printf '%s' "${dir}"
}

run_step() {
  local dir="$1" payload_dir="$2" name="$3"
  install_gh_shim "${WORK_DIR}/${name}-bin" "${payload_dir}"
  (
    cd "${dir}"
    PATH="${WORK_DIR}/${name}-bin:${PATH}" \
      RUNNER_TEMP="${WORK_DIR}" \
      CORE_REF=Develop \
      CORE_REPO=stSoftwareAU/NEAT-AI-core \
      bash "${STEP}"
  ) >"${WORK_DIR}/${name}.out" 2>"${WORK_DIR}/${name}.err"
}

is_exec() { if [[ -x "$1" ]]; then echo yes; else echo no; fi; }
has() { grep -q "$1" "$2" && echo 0 || echo 1; }

echo "=== an unfetchable scripts/runlib.sh fails the step ==="
DIR="$(new_fixture unfetchable)"
BEFORE="$(cksum <"${DIR}/scripts/runlib.sh")"
run_step "${DIR}" "$(new_payload unfetchable FAIL "${CANONICAL_HELPER}")" unfetchable && RC=0 || RC=$?
assert_eq "unfetchable exits non-zero" "1" "${RC}"
assert_eq "unfetchable names the repository and ref" "0" \
  "$(grep -q 'Cannot fetch scripts/runlib.sh from stSoftwareAU/NEAT-AI-core@Develop' \
    "${WORK_DIR}/unfetchable.err"; echo $?)"
assert_eq "unfetchable leaves the local copy alone" "${BEFORE}" \
  "$(cksum <"${DIR}/scripts/runlib.sh")"

echo ""
echo "=== a body that is not a script fails the step ==="
DIR="$(new_fixture notascript)"
BEFORE="$(cksum <"${DIR}/scripts/runlib.sh")"
printf '<html><body>404: Not Found</body></html>\n' >"${WORK_DIR}/notascript.body"
run_step "${DIR}" "$(new_payload notascript "${WORK_DIR}/notascript.body" "${CANONICAL_HELPER}")" notascript && RC=0 || RC=$?
assert_eq "a non-script body exits non-zero" "1" "${RC}"
assert_eq "a non-script body says so" "0" \
  "$(grep -q 'is not a bash script' "${WORK_DIR}/notascript.err"; echo $?)"
assert_eq "a non-script body leaves the local copy alone" "${BEFORE}" \
  "$(cksum <"${DIR}/scripts/runlib.sh")"

echo ""
echo "=== a differing, healthy copy is installed ==="
DIR="$(new_fixture differs)"
run_step "${DIR}" "$(new_payload healthy "${CANONICAL}" "${CANONICAL_HELPER}")" differs && RC=0 || RC=$?
assert_eq "a differing copy exits 0" "0" "${RC}"
assert_eq "a differing copy is overwritten byte for byte" \
  "$(cksum <"${CANONICAL}")" "$(cksum <"${DIR}/scripts/runlib.sh")"
assert_eq "the stale helper is installed byte for byte" \
  "$(cksum <"${CANONICAL_HELPER}")" "$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"
assert_eq "the refreshed copy stays executable" "yes" "$(is_exec "${DIR}/scripts/runlib.sh")"
assert_eq "the refreshed helper is executable" "yes" "$(is_exec "${DIR}/scripts/cargo-build-cleanup.sh")"

echo ""
echo "=== an identical copy is left alone ==="
run_step "${DIR}" "$(new_payload healthy "${CANONICAL}" "${CANONICAL_HELPER}")" identical && RC=0 || RC=$?
assert_eq "an identical copy exits 0" "0" "${RC}"
assert_eq "an identical copy is reported as already matching" "0" \
  "$(grep -q 'already match' "${WORK_DIR}/identical.out"; echo $?)"

echo ""
echo "=== valid bash that breaks the install contract fails the step ==="
DIR="$(new_fixture contract)"
BEFORE_CANONICAL="$(cksum <"${CANONICAL}")"
printf '#!/usr/bin/env bash\n# parses, installs nothing\nset -euo pipefail\nexit 0\n' \
  >"${WORK_DIR}/contract.body"
run_step "${DIR}" "$(new_payload contract "${WORK_DIR}/contract.body" "${CANONICAL_HELPER}")" contract && RC=0 || RC=$?
assert_eq "a contract-breaking copy fails the step" "1" "${RC}"
assert_eq "the failure is the contract test, not the fetch" "0" \
  "$(grep -q 'FAIL: up-to-date' "${WORK_DIR}/contract.out"; echo $?)"
assert_eq "the repository's own canonical copy is untouched by these tests" \
  "${BEFORE_CANONICAL}" "$(cksum <"${CANONICAL}")"

echo ""
echo "=== an unfetchable scripts/cargo-build-cleanup.sh fails the step and leaves both copies alone ==="
DIR="$(new_fixture nohelper)"
B1="$(cksum <"${DIR}/scripts/runlib.sh")"
B2="$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"
run_step "${DIR}" "$(new_payload nohelper "${CANONICAL}" FAIL)" nohelper && RC=0 || RC=$?
assert_eq "an unfetchable helper exits non-zero" "1" "${RC}"
assert_eq "an unfetchable helper names the repository and ref" "0" \
  "$(has 'Cannot fetch scripts/cargo-build-cleanup.sh from stSoftwareAU/NEAT-AI-core@Develop' "${WORK_DIR}/nohelper.err")"
assert_eq "runlib.sh is not overwritten when the helper fails" "${B1}" "$(cksum <"${DIR}/scripts/runlib.sh")"
assert_eq "the helper is left alone" "${B2}" "$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"

echo ""
echo "=== a non-script helper body fails the step and leaves both copies alone ==="
DIR="$(new_fixture badhelper)"
B1="$(cksum <"${DIR}/scripts/runlib.sh")"
B2="$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"
printf '<html>404</html>\n' >"${WORK_DIR}/badhelper.body"
run_step "${DIR}" "$(new_payload badhelper "${CANONICAL}" "${WORK_DIR}/badhelper.body")" badhelper && RC=0 || RC=$?
assert_eq "a non-script helper exits non-zero" "1" "${RC}"
assert_eq "a non-script helper says so" "0" \
  "$(has 'scripts/cargo-build-cleanup.sh is not a bash script' "${WORK_DIR}/badhelper.err")"
assert_eq "runlib.sh is left alone" "${B1}" "$(cksum <"${DIR}/scripts/runlib.sh")"
assert_eq "the helper is left alone" "${B2}" "$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"

echo ""
echo "=== runlib.sh identical but the helper differs: the helper is installed ==="
DIR="$(new_fixture helperonly)"
cp "${CANONICAL}" "${DIR}/scripts/runlib.sh"
chmod +x "${DIR}/scripts/runlib.sh"
run_step "${DIR}" "$(new_payload helperonly "${CANONICAL}" "${CANONICAL_HELPER}")" helperonly && RC=0 || RC=$?
assert_eq "a differing helper alone exits 0" "0" "${RC}"
assert_eq "the helper is installed byte for byte" \
  "$(cksum <"${CANONICAL_HELPER}")" "$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"
assert_eq "the helper is executable" "yes" "$(is_exec "${DIR}/scripts/cargo-build-cleanup.sh")"
assert_eq "only the helper is reported as refreshed" "1" \
  "$(has 'Refreshing scripts/runlib.sh' "${WORK_DIR}/helperonly.out")"

echo ""
echo "=== a helper missing locally is installed ==="
DIR="$(new_fixture helpermissing)"
rm "${DIR}/scripts/cargo-build-cleanup.sh"
run_step "${DIR}" "$(new_payload helpermissing "${CANONICAL}" "${CANONICAL_HELPER}")" helpermissing && RC=0 || RC=$?
assert_eq "a missing helper exits 0" "0" "${RC}"
assert_eq "the missing helper is installed byte for byte" \
  "$(cksum <"${CANONICAL_HELPER}")" "$(cksum <"${DIR}/scripts/cargo-build-cleanup.sh")"
assert_eq "the installed helper is executable" "yes" "$(is_exec "${DIR}/scripts/cargo-build-cleanup.sh")"

echo ""
echo "=== a helper that is valid bash but breaks the cleanup contract fails the step ==="
DIR="$(new_fixture helpercontract)"
printf '#!/usr/bin/env bash\n# parses, cleans nothing\nset -euo pipefail\nrust_build_cleanup() { :; }\ncargo_build_cleanup() { :; }\n' \
  >"${WORK_DIR}/helpercontract.body"
run_step "${DIR}" "$(new_payload helpercontract "${CANONICAL}" "${WORK_DIR}/helpercontract.body")" helpercontract && RC=0 || RC=$?
assert_eq "a contract-breaking helper fails the step" "1" "$([[ "${RC}" -ne 0 ]] && echo 1 || echo 0)"
assert_eq "the failure is reported by the contract tests" "0" \
  "$(has 'FAIL:' "${WORK_DIR}/helpercontract.out")"

echo ""
echo "=== the commit step commits a refreshed scripts/cargo-build-cleanup.sh ==="
COMMIT_STEP="${WORK_DIR}/commit-step.sh"
extract_step "${WORKFLOW}" "Commit and push the bump, the pin and any refresh" >"${COMMIT_STEP}"
bash -n "${COMMIT_STEP}" || {
  echo "FAIL: the extracted commit step is not valid bash" >&2
  exit 2
}
REAL_GIT="$(command -v git)"
CDIR="${WORK_DIR}/commitfix"
mkdir -p "${CDIR}/scripts" "${CDIR}/ockham" "${WORK_DIR}/commit-bin"
cp "${REPO_ROOT}/ockham/Cargo.toml" "${CDIR}/ockham/Cargo.toml"
cp "${SCRIPT_DIR}/auto-version.sh" "${CDIR}/scripts/auto-version.sh"
printf '# lock\n' >"${CDIR}/Cargo.lock"
for f in runlib.sh family-pins.sh cargo-build-cleanup.sh; do
  if [[ -f "${SCRIPT_DIR}/${f}" ]]; then cp "${SCRIPT_DIR}/${f}" "${CDIR}/scripts/${f}"
  else printf '#!/usr/bin/env bash\nexit 0\n' >"${CDIR}/scripts/${f}"; fi
done
cat >"${WORK_DIR}/commit-bin/git" <<EOF
#!/usr/bin/env bash
if [[ "\${1:-}" == "push" ]]; then
  echo "\$*" >>"${WORK_DIR}/pushes.log"
  exit 0
fi
exec "${REAL_GIT}" "\$@"
EOF
chmod +x "${WORK_DIR}/commit-bin/git"
(
  cd "${CDIR}"
  export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1
  "${REAL_GIT}" init -q -b main .
  "${REAL_GIT}" config user.name fixture
  "${REAL_GIT}" config user.email fixture@example.invalid
  "${REAL_GIT}" add -A
  "${REAL_GIT}" commit -q -m fixture
  printf '# refreshed from core\n' >>scripts/cargo-build-cleanup.sh
) >/dev/null 2>&1
(
  cd "${CDIR}"
  PATH="${WORK_DIR}/commit-bin:${PATH}" \
    GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 \
    RUNNER_TEMP="${WORK_DIR}" \
    HEAD_REF=feature PUSH_TOKEN=dummy REPOSITORY=o/r \
    bash "${COMMIT_STEP}"
) >"${WORK_DIR}/commit.out" 2>"${WORK_DIR}/commit.err" && RC=0 || RC=$?
assert_eq "the commit step exits 0" "0" "${RC}"
assert_eq "a push was recorded" "0" "$(has 'push' "${WORK_DIR}/pushes.log" 2>/dev/null)"
assert_eq "the commit includes scripts/cargo-build-cleanup.sh" "0" \
  "$("${REAL_GIT}" -C "${CDIR}" show --name-only --format= HEAD | grep -qx 'scripts/cargo-build-cleanup.sh'; echo $?)"
assert_eq "the commit subject names the refresh" "🪒 refresh the canonical scripts from NEAT-AI-core" \
  "$("${REAL_GIT}" -C "${CDIR}" log -1 --format=%s)"

echo ""
echo "=== summary: ${PASSED} passed, ${FAILED} failed ==="
[[ "${FAILED}" -eq 0 ]]
