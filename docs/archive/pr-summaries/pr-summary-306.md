# PR Summary — Issue #306

## Summary

Ockham now uses NEAT-AI-core's owned build-output lifecycle on every build path
it runs itself:

- `scripts/runlib.sh` and the new `scripts/cargo-build-cleanup.sh` are copied
  byte-for-byte from NEAT-AI-core `Develop` (`dcb1b96`). The new runlib sources
  the helper, so the two are a pair.
- `quality.sh` re-enters itself through the helper, so every cargo command in
  the gate builds into owned scratch output that is reclaimed on exit.
- The CI refresh step fetches, validates and installs the pair together. The
  version-increment commit carries the helper, and `shell-checks` runs its
  contract test.
- `scripts/test-runlib.sh` and the new `scripts/test-cargo-build-cleanup.sh`
  pin owned, failed, shared, caller-provided, abandoned and active-build
  outcomes. `scripts/test-runlib-refresh.sh` pins the refresh and commit of the
  pair.

Closes #306.

## Spec

### Intent and Rationale

- On the base branch, runlib removed `target/` only after a successful install.
  A failed or interrupted build, and every direct cargo entry point
  (`quality.sh` above all), left `target/` on the host. NEAT-AI-core fixed this
  at the source (NEAT-AI-core#914, commit `6eff1087`) with
  `cargo-build-cleanup.sh`. Ockham adopts that copy rather than writing its
  own, because runlib's copy contract forbids local edits.
- Before this change, CI's refresh step would have copied the new runlib without
  its helper. It would then have failed its own contract test on the next PR,
  because the `source` target was missing. Refreshing the pair together closes
  that gap.

### Essential Design Decisions

- Both canonical files stay byte-identical to core, and behaviour changes only
  there. Cleanup scope follows core:
  - it removes only `.rust-build-targets/run-*` directories that carry the
    `neat-ai-cargo-build-v1` marker and whose lock is free;
  - a held lock marks an active build, which is kept and logged;
  - a caller's `CARGO_TARGET_DIR`/`CARGO_BUILD_TARGET_DIR`, or a
    Cargo-configured target other than `<checkout>/target`, is kept and logged;
  - an unmarked legacy `target/` is never removed.
- The refresh step fetches and validates both files before it overwrites
  either, so a failed fetch of one leaves both local copies untouched.
- Trade-off: with no caller target, `./quality.sh` builds from scratch on every
  run, with no incremental reuse across runs. The README says so.
- Direct `cargo test` / `cargo run --release --example …` are not wrapped. They
  are developer commands, not host entry points, and the README shows the
  wrapper form to use instead. CI runners are ephemeral, so the CI jobs keep
  calling cargo directly.

### Undiscoverable Facts

- Intent revalidation: clear — reviewed Develop@dba105782e52 — since
  2026-12-05T07:00:29Z (issue opened) — 0 overlapping, 0 cited by an owner,
  0 delivered by this issue. Classification: **actionable**.
- The earlier attempt on this branch declared a core PR
  (NEAT-AI-core#916, branch `issue-914-reclaim-idle-target`). Core then closed
  #914 with a different design (`6eff1087`, `705ab2a5`). This PR follows the
  design that landed on core `Develop`. #916 is still open in core and is
  superseded by it.
- On this worker host, `CARGO_TARGET_DIR` is set to a shared
  `/var/tmp/vibe-cargo-target/…`. The full gate run logged
  `Rust cleanup: preserving operator/shared target …` and left no
  `.rust-build-targets` behind.
- The issue's fleet log (121 MiB reclaimed) was not re-read. The verdict here
  comes from code, tests and one-host runs.

## Evidence

Shell, CI and docs change only. No UI files are touched.

```mermaid
flowchart TD
    Q["./quality.sh or scripts/runlib.sh"] --> S["sweep: reclaim abandoned<br/>run-* (marker + free lock)"]
    S --> C{caller or shared target?}
    C -- yes --> K["use it, keep it,<br/>log 'preserving operator/shared target'"]
    C -- no --> R["CARGO_TARGET_DIR = .rust-build-targets/run-X/target<br/>lock held on fd 9 by every descendant"]
    R --> B["cargo commands"]
    B -- "success / failure / SIGINT-TERM-HUP" --> X["reclaim run-X,<br/>log bytes freed"]
    B -- "SIGKILL" --> L["left locked until descendants exit;<br/>the next run's sweep reclaims it"]
```

- A real run of the copied helper with no caller target:
  `bash scripts/cargo-build-cleanup.sh "$PWD" -- <write 200 kB into $CARGO_TARGET_DIR>`
  printed `Rust cleanup: reclaimed 212992 bytes from
  …/.rust-build-targets/run-lQkwBd59` and left the scratch root empty.
- `cmp` confirmed that both canonical files match core `Develop` `dcb1b96`
  byte for byte.

## Test Plan

- `scripts/test-cargo-build-cleanup.sh` (new, 19 passed) covers the command
  wrapper `quality.sh` uses:
  - a successful command's output is reclaimed;
  - a failing command's output is reclaimed and its exit status kept;
  - an abandoned run is reclaimed by a later invocation's sweep;
  - a caller-set `CARGO_TARGET_DIR` is preserved and logged;
  - a missing `--` is a usage error.
- `scripts/test-runlib.sh` (42 passed):
  - **Kept:** the four existing install cases (up to date with no cargo
    command, missing stamp, stale stamp, missing binary), with every assertion
    unchanged.
  - **Replaced:** this branch's earlier Issue #306 cases asserted the old
    behaviour: `target/` removed on success, kept on failure, and the
    `kept … (outside the checkout …)` line. Core's new contract makes those
    untrue. In their place:
    - owned success: scratch reclaimed and at least 64 KiB logged, stdout and
      stamp correct, legacy `target/` kept;
    - owned failure: exit 101, scratch reclaimed, no stamp;
    - shared target outside the checkout: preserved and logged;
    - caller `CARGO_TARGET_DIR` inside the checkout: preserved and logged;
    - already-installed sweep: an abandoned run is reclaimed, a run whose lock
      the test holds is kept as active, and an unmarked run is kept.
  - **Hermeticity:** the test unsets `CARGO_TARGET_DIR`,
    `CARGO_BUILD_TARGET_DIR` and `NEAT_CARGO_CLEANUP_ROOT`, because
    `quality.sh` now exports them.
- `scripts/test-runlib-refresh.sh` (37 passed):
  - **Kept:** every existing case and assertion. The `gh` shim now serves each
    file by name.
  - **Added:**
    - an unfetchable helper, and a non-script helper: either fails and leaves
      both copies unchanged;
    - a helper that differs locally, or is missing, is installed and made
      executable;
    - a contract-breaking helper fails the step;
    - the commit step, run in a fixture repo behind a `git` shim that swallows
      the push, commits `scripts/cargo-build-cleanup.sh`.
- `./quality.sh < /dev/null` passed (rc=0) on the head, before this summary
  file was rewritten. It ran shellcheck, all five script contract tests,
  codespell, markdownlint, actionlint, cargo-deny, fmt, clippy, the full
  `cargo test` run and docs.

Not done or not checked: the macOS (Perl lock) path was not run on a macOS
host. Hosts that already have a legacy unmarked `target/` keep it until someone
deletes it by hand, which follows core's preserve rule. NEAT-AI-core#916 is left
open in core, because this run cannot write there.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
