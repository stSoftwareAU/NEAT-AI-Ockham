# PR Summary — Issue #306

## Summary

Checked how Ockham cleans up the Cargo output in its own checkout. All of the
cleanup lives in `scripts/runlib.sh`, which is a byte-identical copy of
NEAT-AI-core's script: CI overwrites it from core `Develop`, so it is never
edited here.

The current copy behaves like this:

- **Success:** it removes the checkout's `target/` and logs the bytes freed.
- **Failure or interruption:** it keeps `target/`, and the next successful
  build removes it.
- **Shared target directory:** it keeps a target directory outside the checkout
  and logs why.
- **Gap:** the already-installed path runs no cargo and never reclaims anything.
  So a `target/` left by `./quality.sh`, `cargo test` or
  `cargo run --example`, or by an interrupted removal, stays on the host for
  good.

This PR:

- pins the success, failure and shared-directory behaviour for Ockham's
  manifest shape in `scripts/test-runlib.sh`;
- moves every case in that test onto a fixture checkout, so the core change can
  never delete a developer's real `target/` while the test runs;
- records the verified behaviour in the README.

The gap is fixed where the script lives. A NEAT-AI-core branch,
`issue-914-reclaim-idle-target`, adds a next-run reclaim of an idle `target/`
and is declared for a cross-repo PR. Ockham takes it up when CI next refreshes
the copy after that PR merges. Part of #306.

## Spec

### Intent and Rationale

- The issue asks whether checkout-local Cargo output is reclaimed after
  success, failure and interruption, and through entry points that bypass the
  wrapper. Every case except "already installed after a bypass or interrupted
  removal" is handled. That one gap is in core's `runlib.sh`, so the fix goes
  there rather than into a local copy that CI would overwrite.
- Before this PR the existing skip cases in `test-runlib.sh` ran from the real
  checkout. With the core change refreshed in, the "up to date" case would have
  deleted a developer's idle `target/`. Running every case from a fixture
  removes that risk.

### Essential Design Decisions

- `scripts/runlib.sh` is not edited, because of its copy contract (README →
  "Canonical runlib.sh"). Its behaviour changes only through NEAT-AI-core.
- A failed build keeps `target/` on purpose, because the retry reuses the
  compiled dependencies. It is reclaimed by the next successful build, or, once
  the core change lands, by an already-installed run after 60 idle minutes.
- In the core change, the already-installed reclaim keeps:
  - a symlinked `target/`;
  - a `target/` named by `CARGO_TARGET_DIR`;
  - a `target/` written to within the last 60 minutes, which stands in for an
    active build.

  It reuses `_runlib_remove_target`, which already refuses directories outside
  the checkout and logs the bytes freed.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@dba105782e52 — since
  2026-12-05T07:00:29Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- NEAT-AI-core#914 is the core twin of this issue. It is open, with no PR before
  this run. The core branch is commit `41ab6c1` on
  `stSoftwareAU/NEAT-AI-core:issue-914-reclaim-idle-target`, and it is part of
  that issue.
- The issue reports a fleet log in which the wrapper reclaimed 121 MiB on a
  normal run. No fleet data was read in this run. The verdict comes from code
  and tests on one host.

## Evidence

Backend and shell change only. No UI files are touched.

```mermaid
flowchart TD
    A[runlib.sh run] --> B{artefact + stamp current?}
    B -- no --> C[cargo build]
    C -- ok --> D[install, stamp, remove checkout target/ — pinned here]
    C -- fails / interrupted --> E[keep target/ for the retry — pinned here]
    D --> F{target dir outside checkout?}
    F -- yes --> G[kept, logged — pinned here]
    B -- yes --> H[already installed, no cargo]
    H --> I[core branch: reclaim an idle checkout target/, or log why it is kept]
```

- `scripts/test-runlib.sh`: 26 passed, 0 failed against the current copy. It
  also gave 26 passed, 0 failed with the core branch's `runlib.sh` copied in
  temporarily, which mirrors CI's refresh step. The copy was then restored.
- Core branch: `bats tests/scripts/runlib.bats` gave 111 ok, 0 not ok, and
  `bats tests/scripts` gave 792 ok. Both shellcheck runs were clean.

## Acceptance Criteria

- **missing** — "add a safe next-run cleanup path for interrupted builds if
  needed" — reason: needed, and implemented and tested in NEAT-AI-core
  (`scripts/runlib.sh` `_runlib_reclaim_idle_target`, commit `41ab6c1`).
  `runlib.sh` here is a CI-refreshed byte-identical copy, so it reaches Ockham
  only after the declared core PR merges.
- **missing** — "Preserve active builds" on the next-run path — reason: the
  60-minute idle guard ships with that same core change. The current copy's
  success-path removal is unchanged.

## Test Plan

- `scripts/test-runlib.sh` adds three cases, each on a fixture checkout with a
  build shim:
  - **Owned `target/`, successful install:** the build exits 0. The fixture's
    `target/` is removed, stderr shows `removed <fixture>/target (freed N
    bytes)` with N ≥ 65536, stdout is exactly the installed path, and the stamp
    holds the version.
  - **Owned `target/`, failed build:** the build fails with exit 101. `target/`
    and its ballast survive, no stamp is written, and no `removed` line
    appears.
  - **Shared `target_directory` outside the checkout:** the build exits 0.
    `other-crate/keepme` survives, stderr shows `kept <shared> (outside the
    checkout <fixture>)`, and no `removed` line appears.
- `scripts/test-runlib.sh` changes four existing cases: up to date, missing
  stamp, stale stamp and missing binary.
  - **What changed:** they now `cd` into a fixture checkout holding copies of
    the manifests and an empty `ockham/src/main.rs`. Their metadata
    `manifest_path` names the fixture's manifest.
  - **What stayed the same:** no assertion was removed or changed. The
    up-to-date case still asserts an empty cargo log, which proves the no-cargo
    fast path is still taken.
  - **What became untrue:** only the old cwd, the real checkout, which runlib
    treats as the checkout it may clean.
- `./quality.sh < /dev/null` passed on the final head: shellcheck, all four
  script contract tests, codespell, cargo-deny, fmt, clippy, the full
  `cargo test` run and docs.

Not done or not checked: the core PR is opened by the worker from the marker
and is not merged. The idle-reclaim path is not yet exercised by Ockham's own
test, because it would fail against the current copy. The macOS `find -mmin
… -quit` behaviour of the core change was not run on a macOS host; it is used
as documented for BSD find. No fleet data was read.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
