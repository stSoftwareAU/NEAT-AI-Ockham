//! Workflow-as-contract test: the neat-core pin moves with the bump.
//!
//! `scripts/family-pins.sh` is owned by NEAT-AI-core (NEAT-AI-core#681) and
//! copied here byte-for-byte, exactly as `scripts/runlib.sh` is. It is what
//! moves the `neat-core` release-tag pin in `ockham/Cargo.toml`, and the
//! `version-increment` job both refreshes it and runs it (Issue #210). That job
//! can only read the repository; `version-commit` commits the patch it makes.
//!
//! Three things must hold, and none is visible to a reviewer scanning YAML:
//! the copy is refreshed *before* it is run, the run happens *before* the bump
//! rewrites the manifest, and the moved pin is in the patch that commit is
//! built from. Drop any of them and a moved pin either never lands,
//! or lands in a commit of its own that the bump cannot reach.
//!
//! What the steps *do* — refuse an unfetchable file, refuse a body that is not
//! a script, overwrite a stale copy, leave an identical one alone, record a
//! moved pin for the commit step — is asserted by executing their own `run:`
//! bodies against a `gh` shim in `scripts/test-family-pins-refresh.sh`.
//! Behaviour belongs in the test that runs it, not in a substring match on
//! YAML.

use std::path::{Path, PathBuf};

const CORE_REPO: &str = "stSoftwareAU/NEAT-AI-core";
const FAMILY_PINS_PATH: &str = "scripts/family-pins.sh";
const MOVE_INVOCATION: &str = "./scripts/family-pins.sh\n";
const BUMP_INVOCATION: &str = "./scripts/auto-version.sh ockham/Cargo.toml";

fn ci_workflow() -> String {
    let path: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("../.github/workflows/ci.yml");
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The body of the `version-increment` job, which runs the scripts.
fn version_increment_job(workflow: &str) -> String {
    job_named(workflow, "version-increment")
}

/// The body of a job: its lines, up to the next two-space job key.
fn job_named(workflow: &str, name: &str) -> String {
    let key = format!("  {name}:");
    let mut lines = workflow.lines().skip_while(|l| *l != key);
    let header = lines
        .next()
        .unwrap_or_else(|| panic!("ci.yml declares a {name} job"));
    let is_job_key = |line: &str| {
        line.starts_with("  ")
            && !line.starts_with("   ")
            && !line.trim_start().starts_with('#')
            && line.trim_end().ends_with(':')
    };
    let body: Vec<&str> = lines.take_while(|line| !is_job_key(line)).collect();
    format!("{header}\n{}", body.join("\n"))
}

/// The files the change handed to `version-commit` may touch: the `git diff`
/// that makes the patch and the step that commits it must both name
/// each one, or a moved pin is left behind.
fn assert_committed(workflow: &str, file: &str) {
    let job = version_increment_job(workflow);
    let diff = job
        .lines()
        .find(|line| line.trim_start().starts_with("git diff --binary "))
        .unwrap_or_else(|| panic!("the version-increment job must make a patch; job:\n{job}"));
    assert!(diff.contains(file), "the patch must cover {file}: {diff}");
    let commit = job_named(workflow, "version-commit");
    assert!(
        commit.lines().any(|line| line.trim() == file),
        "version-commit must name {file} in the paths it commits; job:\n{commit}"
    );
}

/// Offset of the step that refreshes `scripts/family-pins.sh` from core: the
/// one step naming both the file and the repository that owns it. How it
/// fetches — `gh api`, `curl`, a checkout — is the step's business.
fn refresh_offset(job: &str) -> usize {
    let step = job
        .split("- name:")
        .find(|step| step.contains(FAMILY_PINS_PATH) && step.contains(CORE_REPO))
        .unwrap_or_else(|| {
            panic!(
                "a version-increment step must refresh {FAMILY_PINS_PATH} from {CORE_REPO}; \
                 job:\n{job}"
            )
        });
    job.find(step)
        .expect("the refresh step is part of the job it was taken from")
}

/// Offset of the line that actually runs the script over this checkout.
fn move_offset(job: &str) -> usize {
    job.find(MOVE_INVOCATION).unwrap_or_else(|| {
        panic!("the version-increment job must run {FAMILY_PINS_PATH}; job:\n{job}")
    })
}

#[test]
fn the_pin_is_moved_by_the_copy_that_was_just_refreshed() {
    let workflow = ci_workflow();
    let job = version_increment_job(&workflow);
    assert!(
        refresh_offset(&job) < move_offset(&job),
        "the family-pins refresh must run before the script does, so the pin is moved by \
         core's current copy and not by a stale one"
    );
}

#[test]
fn the_pin_moves_before_the_bump_so_both_land_in_one_commit() {
    let workflow = ci_workflow();
    let job = version_increment_job(&workflow);
    let bump = job
        .find(BUMP_INVOCATION)
        .expect("the version-increment job must still bump ockham/Cargo.toml");
    assert!(
        move_offset(&job) < bump,
        "the pin must move before the bump rewrites ockham/Cargo.toml, so the moved tag and \
         whatever bump the commit carries reach the same commit"
    );
}

/// A moved pin is committed by this job, and nothing else in the run ever
/// compiles it: the push is made with a token that starts no new workflow run,
/// so `quality` only ever saw the pre-move checkout. The build has to happen in
/// the move step itself, or a breaking core release merges ungated.
#[test]
fn a_moved_pin_is_compiled_before_it_is_committed() {
    let workflow = ci_workflow();
    let job = version_increment_job(&workflow);
    let move_at = move_offset(&job);
    let commit_at = job
        .find("git diff --binary")
        .expect("the version-increment job must hand its changes over");
    let build = job[move_at..commit_at]
        .find("cargo test --workspace")
        .or_else(|| job[move_at..commit_at].find("cargo build --workspace"))
        .unwrap_or_else(|| {
            panic!(
                "the version-increment job must build the moved pin between moving it and \
                 committing it — otherwise a breaking core release lands with ci-required \
                 already green and nothing having compiled it; job:\n{job}"
            )
        });
    assert!(
        build + move_at < commit_at,
        "the moved pin must be compiled before it is committed"
    );
}

#[test]
fn the_moved_pin_and_the_refreshed_script_ride_the_commit_that_is_pushed() {
    let workflow = ci_workflow();
    for file in [FAMILY_PINS_PATH, "ockham/Cargo.toml", "Cargo.lock"] {
        assert_committed(&workflow, file);
    }
}

/// The version-increment job runs scripts fetched from core `Develop` before
/// anyone here has reviewed them, so nothing it holds may be able to push; the
/// job that can push runs none of them.
#[test]
fn the_job_that_runs_the_fetched_scripts_cannot_push() {
    let workflow = ci_workflow();
    let runs = version_increment_job(&workflow);
    for held in ["contents: write", "ACTIONS_PUSH"] {
        assert!(
            !runs.contains(held),
            "version-increment runs unreviewed scripts, so it must not hold {held}"
        );
    }
    let commits = job_named(&workflow, "version-commit");
    for run in ["./scripts/", "cargo "] {
        assert!(
            !commits.contains(run),
            "version-commit holds the push token, so it must not run {run}"
        );
    }
}

/// Core's shared action is the only thing that commits and pushes here
/// (NEAT-AI-core#1105): it fails the job when GitHub is unreachable or refuses
/// the push, so no workflow carries a push of its own.
#[test]
fn the_commit_and_the_push_are_cores_shared_action() {
    let commits = job_named(&ci_workflow(), "version-commit");
    assert!(
        commits.contains("uses: stSoftwareAU/NEAT-AI-core/.github/actions/bot-push@"),
        "version-commit must push through core's bot-push action; job:\n{commits}"
    );
    for own in ["git push", "git commit", "git apply"] {
        assert!(
            !commits.contains(own),
            "version-commit must leave `{own}` to core's bot-push action"
        );
    }
}
