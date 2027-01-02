## Summary

Both routine writers now publish with a repository-scoped, short-lived App
token. The shared `ACTIONS_PUSH` credential and the native-token fallback are
gone from `cargo-upgrade.yml` and `ci.yml`.

- `cargo-upgrade.yml`: a read-only job prepares a dependency patch; a separate
  job applies only the three Cargo files, mints the token and opens the PR.
- `ci.yml`: `version-commit` uses core's `bot-push` v0.51.10 with fallback
  disabled, and fails visibly when the App configuration is missing, including
  on Dependabot runs. Every job declares its own minimal native permissions.
- The ShellCheck and contract test of each refreshed canonical script moved from
  the fetching step into the next step.
- CONTRIBUTING lists Python/PyYAML and Node 24 prerequisites for the writer tests,
  matching README's Routine writer credentials section.
- The `neat-core` and `neat-cli` pins move from v0.51.8 to v0.51.10, with
  `Cargo.lock`, and the crate version moves from 0.1.156 to 0.1.157. This is the
  change the `version-increment` job prepared for this PR and `version-commit`
  could not push.

The weekly schedule, optional dispatch, PR triggers, 24-hour dependency
quarantine and the `ci-required` chain are unchanged.

Closes #357

## Spec

### Intent and Rationale

- Bot-written heads need normal downstream checks, which a push made with the
  native token does not start. The callers reuse GitHub's App issuer and core's
  `bot-push` rather than a local credential implementation.
- The refresh checks moved because the worker's pre-push gate replays each
  workflow step that runs ShellCheck, without that step's `env:`. The fetching
  steps died there with `RUNNER_TEMP: unbound variable`, which blocked the
  previous attempt at this issue from being pushed.

### Essential Design Decisions

- The token is minted after preparation, in a job limited to ten minutes, so no
  credential spans a dependency build or a later run. The issuer retries server
  and network faults three times; a permanent refusal fails at once.
- The pinned `bot-push` warns and succeeds on a Dependabot run without secrets.
  The caller's `credential-check` step fails before that path. No shared action
  is copied here.
- Each refreshed script is still checked before anything else in the job runs or
  commits it. The family-pins contract test now also runs when the copy already
  matches core; before, that case exited early.
- App installation and key provisioning stay separate from this change, as the
  issue asks. README lists the secret names, including the Dependabot store.
- The first CI run failed `Commit the Version Increment` because the App inputs
  were not available to it. The guard is left as it is. The pin and version
  change was made here with the job's own `scripts/family-pins.sh` and
  `scripts/auto-version.sh`, so the job has nothing left to commit on this PR.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5a7695a4acf0 — since
  2027-01-01T07:26:33Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**.
- The replay without step `env:` is in stSoftwareAU/VibeCoder,
  `worker/deno/lib/pre_push_gate.ts` (`runAffectedShellcheckChecks`). This
  repository no longer depends on that behaviour changing.
- `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY` still need
  provisioning, as far as the failed run shows. Until they are available, the
  dependency writer fails visibly, and so does `version-commit` on any later PR
  that needs a version bump, pin move or script refresh. That blocks
  `CI Required Checks` unless the branch already carries the change.

## Evidence

Workflow, script, documentation, dependency-pin and version changes; no visual
surface.

```mermaid
flowchart LR
    A[Read-only preparation] --> B[Restricted patch artefact]
    B --> C[Separate publication job]
    C --> D[Fresh repository-scoped App token]
    D --> E[Version push or Develop dependency PR]
    E --> F[Automatic PR checks on updated head]
    C --> G[Missing configuration fails]
    D --> H[Refusal or exhausted retry fails]
```

- The initial implementation's `./quality.sh < /dev/null` passed with neat-core v0.51.10,
  including Clippy, the workspace tests, cargo-deny, actionlint and Markdown
  lint.
- During PR #359 feedback, `timeout 1200 ./quality.sh < /dev/null` failed at
  Markdown lint: `.git/graft/ockham/build.md:3:60` reports MD033. The scan
  includes worker-generated Graft Markdown under `.git/`; no repository lint
  exclusions were added. Later gate stages were not reached in this run.
- Feedback checks passed: `scripts/test-writer-credentials.sh` against the
  prepared pinned issuer bundle, `actionlint`, `scripts/spell-check.sh`,
  `git diff --check`, and `markdownlint-cli2 --no-globs CONTRIBUTING.md
  docs/archive/pr-summaries/pr-summary-357.md`. CONTRIBUTING's Prerequisites
  and Local gate sections now include the writer-test requirements already
  documented in README's Routine writer credentials section.
- The `version-increment` job's pin, bump and preparation steps were replayed
  from `ci.yml` on a throwaway commit of this change. They reported nothing to
  commit and set no `changed` output, so `version-commit` is skipped. The
  canonical scripts matched core `Develop` at the same time.
- The worker's own `runAffectedShellcheckChecks` was run against this branch: it
  failed with `line 4: RUNNER_TEMP: unbound variable` before the step split and
  passes after it, running all three ShellCheck steps.
- The fleet's 15 file-scoped workflow checks report nothing on either workflow;
  a deliberately unpinned copy was reported, so the run was not vacuous.
- The core, App issuer, download-artifact and setup-node pins were re-resolved
  from their tags and match.
- PyYAML 6.0.5 was published on 2026-12-15 and is not yanked; every pinned hash
  is on PyPI, and OSV lists no advisory for it.
- Issue numbers cited as provenance:
  - #209: Adopt the canonical NEAT-AI-core runlib.sh, refreshed by the existing
    version-increment job
  - #210: Pin neat-core to a release tag and refresh the pin in the
    version-increment job
  - #357: Migrate routine CI/CD writers to repository-scoped short-lived
    credentials

## Test Plan

- `scripts/test-writer-workflows.py` (new): 15 tests passed. They cover
  triggers, the gating chain, permissions, App scope, fallback expressions,
  hidden failures and the order of the refresh checks. They also run the live
  hand-over, credential-check and `ci-required` steps, with refused and allowed
  cases.
- `test_refreshed_scripts_are_checked_by_the_next_step` was seen failing in all
  14 cases before its rule was added to `scripts/check-writer-workflows.py`.
- `scripts/test-app-token.mjs` (new): passed against the pinned issuer's shipped
  bundle with simulated HTTP. It covers scope, renewal, recovery, exhausted
  retries, permanent refusal and missing configuration. It pins upstream
  behaviour, so it was never red.
- Validator corpus: 22 expected diagnostics on the base copies of the two
  workflows, none on this branch.
- `scripts/test-runlib-refresh.sh` (edited): 15 assertions passed.
  `scripts/test-family-pins-refresh.sh` (edited): 24 passed. Both now run the
  refresh step and then the check step, as the runner does, with `RUNNER_TEMP`,
  `CORE_REF` and `CORE_REPO` unset for the check.
  - No assertion was removed and no expected value changed. Two labels now say
    "fails the job", because the check step is what refuses a broken copy.
  - One assertion was added to each, proving the refresh step passed first.
- Existing `ockham/tests/workflow_overlap.rs`, `ockham/tests/workflow_pins.rs`,
  `ockham/tests/workflow_preamble.rs` and `ockham/tests/readme_contract.rs`
  passed in the full gate, unedited.

## Not checked

- Live App issuance, a real App-written push and the checks it starts.
- The CI `pip install` step locally: this container has PyYAML but no `pip`.
  The `Shell Script Quality` job that runs it passed on the first CI run.
- The real-scorer tests against neat-core v0.51.10: no `rust_scorer` build is
  available here, so they skip.
- GitHub-hosted CI on the head carrying the pin and version change.
