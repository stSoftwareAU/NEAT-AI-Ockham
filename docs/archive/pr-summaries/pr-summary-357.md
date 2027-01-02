## Summary

Routine dependency and version writers now use repository-scoped, short-lived
App tokens without PAT or native-token fallback. Cargo preparation hands a
restricted patch to a separate publication job; the version caller explicitly
fails when App configuration is missing, including on Dependabot runs. Weekly
scheduling, optional dispatch, quarantine, Develop PRs and required checks remain.

Closes #357

## Spec

### Intent and Rationale

- Bot-written heads need automatic downstream checks. The callers reuse the
  canonical App issuer and NEAT-AI-core `bot-push` rather than introduce another
  credential implementation. Native job tokens remain read-only except the
  existing security workflow's unchanged check/report permissions; the
  result-only `ci-required` aggregator receives no token permissions.
- The local YAML validator owns these two callers' workflow contracts and runs
  with its fixtures in `shell-checks` and `quality.sh`.

### Essential Design Decisions

- Credentials are minted after preparation, whenever there is a patch to
  publish. Publication jobs expire after ten minutes; each invocation obtains
  a fresh hour-long installation token. No lease spans dependency builds or
  subsequent runs. The canonical issuer retries network/server failures three
  times, then fails; permanent refusals fail immediately.
- The released core action moves to v0.51.10, which supplies git credentials
  through a pipe. Its historical credential-less Dependabot success path is
  blocked by the caller's executable preflight. No shared action is copied or
  changed locally, and `ci-required` still depends on both version jobs.
- `cargo-upgrade/open-pull-request` newly reads
  `ACTIONS_PUSH_APP_CLIENT_ID` and `ACTIONS_PUSH_APP_PRIVATE_KEY`; version-commit
  retains those names. Bootstrap and the matching Dependabot-secret names are
  documented in README. Installation/key provisioning is separate from this
  code-only task; no live secret value was inspected or credential provisioned.
- The implementation follows the contracts of
  [VibeCoder #6566](https://github.com/stSoftwareAU/VibeCoder/issues/6566) and
  [#6567](https://github.com/stSoftwareAU/VibeCoder/issues/6567): bounded scoped
  issuance, visible failure, automatic triggers and fixture validation.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@5a7695a4acf0 — since
  2027-01-01T07:26:33Z (issue opened) — 0 overlapping, 0 cited by an owner, 0
  delivered by this issue. Classification: **actionable**. No root `INTENT.md`
  or `AGENTS.md` was present.
- The pinned issuer's `lib/main.js` implements three retries for network and
  server errors. Its real shipped bundle passed the fixture tests; no provider
  or renewal logic was reimplemented here.
- Administrative provisioning and live credential readiness were not checked.
  The issue explicitly excludes them as prerequisites for this code change.

## Evidence

Workflow, validation and documentation changes only; no visual surface.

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

- The two live-workflow tests failed against the unchanged base before the
  migration and pass after it. Provider fixtures characterise existing upstream
  behaviour and were already green; they are not claimed as a new provider fix.
- `./quality.sh < /dev/null` passed, including the new fixtures, family-script
  regressions, spelling, Markdown, actionlint, owned build cleanup, cargo-deny,
  formatting, Clippy, workspace tests and documentation build. Cargo-deny emitted
  duplicate-version warnings, with advisories/bans/licences/sources all passing.
- The released canonical action's
  [upstream regression suite](https://github.com/stSoftwareAU/NEAT-AI-core/blob/abb24d372963153100ef53f6a59fb526aba66614/tests/scripts/bot_push_action.bats)
  passed all 18 cases against its pinned source and temporary git repositories.
- Action SHAs were resolved through GitHub: core v0.51.10, App issuer v3.2.0,
  download-artifact v8.0.1, upload-artifact v7.0.1 and setup-node v7.2.0.
  PyYAML 6.0.5 predates the quarantine floor; its downloaded wheel hash matches
  the requirements, and OSV returned no known advisories for that version.
- Provenance checked: #357 — Migrate routine CI/CD writers to repository-scoped
  short-lived credentials; VibeCoder #6566 — Make managed fleet authentication
  fail closed and renew least-privilege credentials autonomously; VibeCoder
  #6567 — Enforce continuous unattended CI/CD and least-privilege workflow
  conformance across managed repositories.

## Test Plan

- Added `scripts/test-writer-workflows.py`: 14 tests passed. Accepted/rejected
  parsed YAML fixtures cover preserved triggers, downstream gating, explicit
  permissions, repository scope, fallback expressions (including bracket and
  wrapped forms), hidden failures, missing configuration and publication
  separation. Executable production steps cover dependency patch filtering,
  unchanged dependencies, forbidden-only patches, credential refusals for each
  missing input and actor, and aggregation of failed writer jobs.
- Added `scripts/test-app-token.mjs`: seven Node test entries passed using the
  pinned issuer's bundle. Fixtures exercise contents-only and contents/PR
  scopes, fresh issuance on successive invocations, network/server recovery,
  exhausted recovery, permanent failure, token-mint failures after successful
  installation lookup, and missing inputs for maintainers and Dependabot.
  HTTP and retry delays are simulated; signing keys are generated in memory.
- Added `scripts/test-writer-credentials.sh`, which validates the actual YAML
  and runs those suites offline against a supplied bundle. The separate
  `scripts/prepare-writer-test-provider.sh` command downloads that public bundle
  at the workflow's SHA. The runner passed with that prepared bundle; tests use
  no live App or credential.
- Corpus: both policed workflow files on base and head. The final validator
  reports 20 expected diagnostics on base and zero on head; no false positives
  or known misses against the contract fixtures. Markdown archives and test
  source are outside this YAML validator's input set. Hostile secret-reference
  text and malformed/missing YAML are included in the fixtures.
- Existing `ockham/tests/workflow_overlap.rs`,
  `ockham/tests/workflow_pins.rs` and `ockham/tests/workflow_preamble.rs` passed
  directly (ten tests) and in the full gate. Existing
  `ockham/tests/readme_contract.rs` passed all ten tests after correcting the
  README setup example. No existing test or assertion was changed or removed.
- Existing `scripts/test-runlib.sh`, `scripts/test-runlib-refresh.sh`,
  `scripts/test-family-pins.sh` and `scripts/test-family-pins-refresh.sh` passed
  in the full gate. No canonical family script was edited.

## Security

- New App access is confined to publication steps and this repository. No
  administration rights, ambient fallback, persistent checkout credential or
  test/start-up network call was introduced. Public source download is an
  explicit test-preparation command.
- Patch application and PR staging allow only dependency files; the existing
  version patch allow-list stays intact. Native read/test jobs receive no App
  configuration. Dependencies and actions are pinned; no secret material is
  included in the change.

## Merge verification

GitHub-hosted CI and the normal independent review remain pending. App-triggered
checks are supported by the preserved PR triggers and GitHub's
[documented App event behaviour](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow#triggering-a-workflow-from-a-workflow),
rather than a claimed live publication test.

Not checked: live provisioning/readiness, GitHub-hosted publication and checks on
a real App-written head. The container has PyYAML but no pip module, so the CI
installation command was not exercised locally; wheel integrity and the parser
itself were verified. No push was assigned to this executor pass.
