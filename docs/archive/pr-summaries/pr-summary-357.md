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

## Owner approval needed

One job reads two stored secrets that it did not read before. Review treats this
as blocking until the owner approves it out of band, and no push can clear it.

- **Job:** `open-pull-request` in `cargo-upgrade.yml`.
- **Secrets:** `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY`,
  passed only to `actions/create-github-app-token`.
- **Why:** issue #357 requires downstream checks to start on the bot-created PR
  without manual approval, and removes the shared `ACTIONS_PUSH` credential. The
  job's own `GITHUB_TOKEN` cannot meet the first requirement. The minted token
  is limited to this repository, with contents and pull-request write.

`version-commit` in `ci.yml` needs no new approval: it passes the two secrets
only to `bot-push`, as `Develop` already does.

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
- Without an App token the pinned `bot-push` fails the job for every actor but
  Dependabot, where it warns and succeeds with `pushed=false`. The caller's
  `push-check` step fails that Dependabot run from the `pushed` output, so it
  reads no secret. No shared action is copied here.
- A Dependabot run whose head branch is deleted mid-job also reports
  `pushed=false`, so it fails the same step. Other actors keep the action's
  notice.
- For other actors the failure message is the pinned action's own, which also
  names the `ACTIONS_PUSH` input that this caller no longer passes.
- Each refreshed script is still checked before anything else in the job runs or
  commits it. The family-pins contract test now also runs when the copy already
  matches core; before, that case exited early.
- App installation and key provisioning stay separate from this change, as the
  issue asks. README lists the secret names, including the Dependabot store.
- The first CI run failed `Commit the Version Increment` because the App inputs
  were not available to it. The pin and version change was made here with the
  job's own `scripts/family-pins.sh` and `scripts/auto-version.sh`, and CI on
  head `886d810` skipped `version-commit`.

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
    D --> G[Missing configuration, refusal or exhausted retry fails]
```

- `./quality.sh < /dev/null` passed with this change, including the writer tests,
  codespell, Markdown lint, actionlint, cargo-deny, Clippy, the workspace tests
  and the documentation build.
- The validator reports 22 diagnostics on the `Develop` copies of the two
  workflows and none on this branch. On the copies at head `886d810`, which had
  the pre-push secret guard, it reports 3.
- The initial implementation also ran the worker's
  `runAffectedShellcheckChecks`: it failed with
  `line 4: RUNNER_TEMP: unbound variable` before the step split and passed after
  it.
- The initial implementation re-resolved the core, App issuer, download-artifact
  and setup-node pins from their tags.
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
  hidden failures, the order of the refresh checks, and that `version-commit`
  passes the App secrets only to `bot-push` and checks its result next. They also
  run the live hand-over, push-check and `ci-required` steps, with refused and
  allowed cases.
- `test_refreshed_scripts_are_checked_by_the_next_step` was seen failing in all
  14 cases before its rule was added to `scripts/check-writer-workflows.py`.
- `scripts/test-app-token.mjs` (new): 7 tests passed against the pinned issuer's
  shipped bundle with simulated HTTP. It covers scope, renewal, recovery,
  exhausted retries, permanent refusal and missing configuration. It pins
  upstream behaviour, so it was never red.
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
- A live Dependabot run. The `pushed=false` path was read from the pinned
  action's source.
- The CI `pip install` step locally. The `Shell Script Quality` job that runs it
  passed on head `886d810`.
- The real-scorer tests against neat-core v0.51.10: no `rust_scorer` build is
  available here, so they skip.
- GitHub-hosted CI on the head carrying this change.
