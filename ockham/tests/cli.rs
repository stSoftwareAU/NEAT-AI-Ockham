//! CLI: help/version plus the Issue #2 baseline gate.

use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

use neat_ai_ockham::corpus::write_bin_file;
use neat_ai_ockham::fixtures::{
    hidden_identity_creature, identity_creature_json, recurrent_flagged_creature_json,
    wide_creature,
};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_neat_ai_ockham"))
}

fn stdout(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn fake_scorer(dir: &Path, body: &str) -> PathBuf {
    let path = dir.join("fake_scorer");
    let script = format!("#!/bin/sh\ncat <<'EOF'\n{body}\nEOF\n");
    std::fs::write(&path, script).unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

fn write_training(dir: &Path, n: usize) {
    let recs: Vec<(Vec<f32>, Vec<f32>)> =
        (0..n).map(|i| (vec![i as f32], vec![i as f32])).collect();
    write_bin_file(&dir.join("0.bin"), &recs).unwrap();
}

/// Fake scorer that appends its argument list to `args.log` beside it, then
/// prints a baseline-only result.
fn logging_scorer(dir: &Path) -> PathBuf {
    let path = dir.join("logging_scorer");
    let script = format!(
        "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\ncat <<'EOF'\n{}\nEOF\n",
        dir.join("args.log").display(),
        r#"{"baseline":{"score":0.91,"error":0.09,"complexityPenalty":1e-8,"recordCount":4,"costName":"MSE","timeTaken":0.01}}"#
    );
    std::fs::write(&path, script).unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

/// Issue #310: the documented cohort opt-in is `--scorer-arg=--cohort`. clap
/// reads a bare `--scorer-arg --cohort` as an unknown Ockham flag, so the
/// documentation must (and does) use the `=` form, and the scorer must receive
/// the flag verbatim.
#[test]
fn the_documented_cohort_opt_in_reaches_the_scorer() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 4);
    let scorer = logging_scorer(tmp.path());

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(tmp.path().join("out"))
        .arg("--scorer")
        .arg(&scorer)
        .arg("--scorer-arg=--cohort")
        // The exact feasibility scan covers this flat fixture's one edge, so
        // this test of the cohort screen path opts out of it (Issue #321).
        .arg("--scan=false")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let log = std::fs::read_to_string(tmp.path().join("args.log")).unwrap();
    assert!(!log.is_empty(), "the scorer was never called");
    let carries = |line: &str| line.split_whitespace().any(|a| a == "--cohort");
    // The exact-cleanup pre-pass scores single creatures that may be published,
    // so its calls are ordinary (Issue #310); cohort mode reaches the rest.
    let first = log.lines().next().unwrap();
    assert!(!carries(first), "the opening baseline is ordinary: {first}");
    assert!(
        log.lines().skip(1).any(carries),
        "--cohort never reached a cohort-mode call: {log}"
    );
    for line in log.lines().skip(1) {
        assert!(carries(line), "later calls carry --cohort: {line}");
    }
    // The baseline record names the scorer that produced it: the pre-pass's
    // ordinary call, so its scorerArgs must omit the flag (Issue #310).
    let baseline = std::fs::read_to_string(tmp.path().join("out/workspace/baseline.json"))
        .expect("the run records its authoritative baseline");
    let record: neat_ai_ockham::AuthoritativeBaseline = serde_json::from_str(&baseline).unwrap();
    assert!(
        !record.scorer_args.iter().any(|a| a == "--cohort"),
        "the baseline record names the scorer that produced it: {baseline}"
    );
}

/// The bare form is a usage error, which is why no document may show it.
#[test]
fn a_bare_scorer_arg_cohort_is_a_usage_error() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 4);
    let scorer = logging_scorer(tmp.path());

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--scorer")
        .arg(&scorer)
        .arg("--scorer-arg")
        .arg("--cohort")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--cohort"), "{}", stderr(&out));
    assert!(!tmp.path().join("args.log").exists());
}

#[test]
fn help_and_version_succeed() {
    let help = bin().arg("--help").output().unwrap();
    assert!(help.status.success(), "{}", stderr(&help));
    let help_text = stdout(&help);
    assert!(help_text.contains("neat_ai_ockham"));
    assert!(help_text.contains("[CREATURE]"));
    assert!(help_text.contains("[TRAINING_DATA]"));
    assert!(help_text.contains("--timeout-seconds"));
    assert!(help_text.contains("--version"));

    let version = bin().arg("--version").output().unwrap();
    assert!(version.status.success(), "{}", stderr(&version));
    assert!(stdout(&version).contains(env!("CARGO_PKG_VERSION")));
}

#[test]
fn missing_positionals_print_usage() {
    let out = bin().output().unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("usage: neat_ai_ockham"));
}

#[test]
fn baseline_gate_writes_workspace_without_pruning() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    let text = identity_creature_json(1, 1);
    std::fs::write(&creature, &text).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 4);
    let out_dir = tmp.path().join("out");
    let scorer = fake_scorer(
        tmp.path(),
        r#"{"baseline":{"score":0.91,"error":0.09,"complexityPenalty":1e-8,"recordCount":4,"costName":"MSE","timeTaken":0.01}}"#,
    );

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(&out_dir)
        .arg("--scorer")
        .arg(&scorer)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let report: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("json");
    assert_eq!(report["optimisation"], "complete");
    assert_eq!(report["baseline"]["score"], 0.91);
    assert!(report["baseline"]["score"].as_f64().unwrap() > 0.0);
    assert_eq!(std::fs::read_to_string(&creature).unwrap(), text);
    assert_eq!(
        std::fs::read_to_string(out_dir.join("best.json")).unwrap(),
        text
    );
    assert!(out_dir.join("workspace/incumbent.json").exists());
    assert!(out_dir.join("workspace/incumbent.meta.json").exists());
    assert!(out_dir.join("workspace/baseline.json").exists());
}

#[test]
fn stats_sample_records_bounds_the_activation_scan_and_zero_restores_the_full_one() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(
        &creature,
        neat_core::creature_to_json_pretty(&hidden_identity_creature(0.0, 1.0)).unwrap(),
    )
    .unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 4_000);
    let scorer = fake_scorer(
        tmp.path(),
        r#"{"baseline":{"score":0.5,"error":0.5,"complexityPenalty":1e-8,"recordCount":4000,"costName":"MSE","timeTaken":0.01}}"#,
    );

    let activation = |sample: &str| -> serde_json::Value {
        let out = bin()
            .arg(&creature)
            .arg(&train)
            .arg("--output-dir")
            .arg(tmp.path().join(format!("out-{sample}")))
            .arg("--scorer")
            .arg(&scorer)
            .arg("--stats-sample-records")
            .arg(sample)
            // The hidden neuron this measures is an IDENTITY, which the exact
            // cleanup pre-pass would collapse before the scan (Issue #110).
            .arg("--no-exact-cleanup")
            .arg("--timeout-seconds")
            .arg("1")
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", stderr(&out));
        serde_json::from_str::<serde_json::Value>(&stdout(&out)).expect("json")["activation"]
            .clone()
    };

    let sampled = activation("500");
    assert_eq!(sampled["corpusRecordCount"], 4_000);
    assert!(
        sampled["recordCount"].as_u64().unwrap() <= 500,
        "sampled scan must stay inside the cap: {sampled}"
    );
    assert!(sampled["recordCount"].as_u64().unwrap() > 0);
    assert_eq!(sampled["sample"]["maxRecords"], 500);
    assert_eq!(sampled["neurons"][0]["count"], sampled["recordCount"]);

    let full = activation("0");
    assert_eq!(full["recordCount"], 4_000);
    assert_eq!(full["sample"]["maxRecords"], 0);
}

/// Issue #109: merging is opt-in end to end. Without the flag the run retains
/// no probe records at all; with it, the scan carries the signatures merge
/// discovery needs.
///
/// The hidden neuron squashes with `TANH` so the exact cleanup pre-pass (#110)
/// leaves it standing — an `IDENTITY` hidden neuron is collapsed before the
/// scan runs, and a creature with nothing hidden left probes nothing.
#[test]
fn merge_correlation_turns_on_probe_capture_and_nothing_else_does() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(
        &creature,
        neat_core::creature_to_json_pretty(&wide_creature(1, 1, "TANH")).unwrap(),
    )
    .unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 2_000);
    let scorer = fake_scorer(
        tmp.path(),
        r#"{"baseline":{"score":0.5,"error":0.5,"complexityPenalty":1e-8,"recordCount":2000,"costName":"MSE","timeTaken":0.01}}"#,
    );

    let activation = |label: &str, extra: &[&str]| -> serde_json::Value {
        let out = bin()
            .arg(&creature)
            .arg(&train)
            .arg("--output-dir")
            .arg(tmp.path().join(format!("out-{label}")))
            .arg("--scorer")
            .arg(&scorer)
            .arg("--stats-sample-records")
            .arg("500")
            .arg("--timeout-seconds")
            .arg("1")
            .args(extra)
            .output()
            .unwrap();
        assert!(out.status.success(), "{}", stderr(&out));
        serde_json::from_str::<serde_json::Value>(&stdout(&out)).expect("json")["activation"]
            .clone()
    };

    let control = activation("control", &[]);
    assert_eq!(control["sample"]["probes"], 0);
    assert_eq!(
        control["probes"].as_array().map(Vec::len),
        Some(0),
        "a control run must retain no probe records: {control}"
    );

    let merging = activation(
        "merging",
        &["--merge-correlation", "0.99", "--merge-probes", "24"],
    );
    assert_eq!(merging["sample"]["probes"], 24);
    let probes = merging["probes"].as_array().expect("probes array");
    assert_eq!(probes.len(), 1, "one hidden neuron: {merging}");
    assert_eq!(probes[0]["uuid"], "h0");
    assert_eq!(probes[0]["values"].as_array().map(Vec::len), Some(24));
}

#[test]
fn an_invalid_merge_correlation_names_the_flag() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let out = bin()
        .arg(&creature)
        .arg(tmp.path())
        .arg("--merge-correlation")
        .arg("1.5")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(
        stderr(&out).contains("--merge-correlation"),
        "{}",
        stderr(&out)
    );
}

#[test]
fn non_forward_only_is_rejected_and_source_untouched() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    let text = recurrent_flagged_creature_json(1, 1);
    std::fs::write(&creature, &text).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 2);
    let scorer = fake_scorer(tmp.path(), r#"{"baseline":{"score":1,"error":0}}"#);

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(tmp.path().join("out"))
        .arg("--scorer")
        .arg(&scorer)
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("forward-only") || stderr(&out).contains("forwardOnly"),
        "{}",
        stderr(&out)
    );
    assert_eq!(std::fs::read_to_string(&creature).unwrap(), text);
    assert!(!tmp.path().join("out/best.json").exists());
}

#[test]
fn fake_scorer_failure_aborts_without_best() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 2);
    let scorer = fake_scorer_fail(tmp.path());
    let out_dir = tmp.path().join("out");

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(&out_dir)
        .arg("--scorer")
        .arg(&scorer)
        .output()
        .unwrap();
    assert!(!out.status.success(), "{}", stdout(&out));
    assert!(!out_dir.join("best.json").exists());
}

fn fake_scorer_fail(dir: &Path) -> PathBuf {
    let path = dir.join("fake_scorer_fail");
    std::fs::write(&path, "#!/bin/sh\necho boom >&2\nexit 1\n").unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

#[test]
fn invalid_candidates_names_the_flag() {
    let out = bin()
        .arg("creature.json")
        .arg("training")
        .arg("--candidates")
        .arg("0")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(stderr(&out).contains("--candidates"));
}

#[test]
fn an_unknown_ordering_names_the_valid_strategies() {
    let out = bin()
        .arg("creature.json")
        .arg("training")
        .arg("--ordering")
        .arg("cleverest")
        .output()
        .unwrap();
    assert!(!out.status.success());
    let err = stderr(&out);
    assert!(err.contains("cleverest"), "{err}");
    assert!(err.contains("low-variance"), "{err}");
    assert!(err.contains("random"), "{err}");
}

#[test]
fn an_out_of_range_ordering_random_quota_names_the_flag() {
    let out = bin()
        .arg("creature.json")
        .arg("training")
        .arg("--ordering-random-quota")
        .arg("1.0")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(stderr(&out).contains("--ordering-random-quota"));
}

#[test]
fn help_lists_the_ordering_flags() {
    let help = bin().arg("--help").output().unwrap();
    assert!(help.status.success(), "{}", stderr(&help));
    let text = stdout(&help);
    assert!(text.contains("--ordering"), "{text}");
    assert!(text.contains("--ordering-random-quota"), "{text}");
}

/// Issue #96: the accept cap is gone — a run stops on its budget, never on an
/// accept — so the flag is rejected outright rather than quietly ignored.
#[test]
fn max_accepts_is_gone_from_the_cli() {
    let help = bin().arg("--help").output().unwrap();
    assert!(help.status.success(), "{}", stderr(&help));
    let text = stdout(&help);
    assert!(!text.contains("--max-accepts"), "{text}");

    let out = bin()
        .arg("creature.json")
        .arg("training")
        .arg("--max-accepts")
        .arg("1")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--max-accepts"), "{}", stderr(&out));
}

/// Issue #77: a run that ends without adding a single uuid to the screened set
/// while unchecked neurons remain must say so on stderr. The overnight plateau
/// of #63 produced no signal at all; after this, eight silent runs are eight
/// warnings.
#[test]
fn a_run_that_screens_nothing_warns_that_it_advanced_no_coverage() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(
        &creature,
        neat_core::creature_to_json_pretty(&hidden_identity_creature(0.0, 1.0)).unwrap(),
    )
    .unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 8);
    let scorer = fake_scorer(
        tmp.path(),
        r#"{"baseline":{"score":0.5,"error":0.5,"complexityPenalty":1e-8,"recordCount":8,"costName":"MSE","timeTaken":0.01}}"#,
    );

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(tmp.path().join("out"))
        .arg("--scorer")
        .arg(&scorer)
        .arg("--learnings-dir")
        .arg(tmp.path().join("learnings"))
        // Stops the loop before a single batch is filled.
        .arg("--max-experiments")
        .arg("0")
        // The unchecked neuron this warning counts is an IDENTITY, which the
        // exact cleanup pre-pass would collapse first (Issue #110).
        .arg("--no-exact-cleanup")
        .arg("--timeout-seconds")
        .arg("30")
        .output()
        .unwrap();

    assert!(out.status.success(), "{}", stderr(&out));
    let log = stderr(&out);
    assert!(
        log.contains("no progress: 0 newly checked visit(s) this run"),
        "a zero-progress run must warn: {log}"
    );
    // Issue #137 widened both figures from hidden neurons to visits, so a run
    // that reached only synapses is progress and the remainder counts edges.
    assert!(
        log.contains("visit(s) remain unchecked"),
        "the warning must name the unchecked figure too: {log}"
    );
    let summary: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("json");
    assert_eq!(summary["newlyScreened"], 0, "{summary}");
}

/// Issue #104: a malformed or contradictory ladder is a configuration fault,
/// refused with exit 2 before any scorer is spawned — never a silently ignored
/// flag that leaves the run screening at some other rate.
#[test]
fn a_bad_screening_ladder_is_refused_with_exit_two() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 4);

    let refuse = |args: &[&str]| -> String {
        let out = bin()
            .arg(&creature)
            .arg(&train)
            .arg("--output-dir")
            .arg(tmp.path().join("out"))
            .args(args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(2), "{}", stderr(&out));
        stderr(&out)
    };

    assert!(refuse(&["--screen-stages", "0.05,0.01"]).contains("ascend"));
    assert!(refuse(&["--screen-stages", "0.0025:0,0.05"]).contains("more evidence"));
    assert!(refuse(&["--screen-stages", "0.0025,2.0"]).contains("(0, 1)"));
    assert!(
        refuse(&[
            "--screen-stages",
            "0.0025,0.05",
            "--screen-sample-rate",
            "0"
        ])
        .contains("--screen-stages")
    );
    // A margin with no ladder to apply it to would otherwise be a silent no-op.
    assert!(
        refuse(&["--screen-reject-margin", "0.5"]).contains("--screen-reject-margin has no effect")
    );
}

/// Issue #107: the learned ranker is fitted offline from the candidate logs a
/// run writes, so the CLI has to close that loop end to end — log rows in,
/// versioned model out, and a model the sweep will then accept.
#[test]
fn train_ordering_fits_a_model_from_candidate_logs_and_reports_its_ranking_quality() {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("candidates.jsonl");
    let stamp = neat_ai_ockham::RunStamp {
        host: "GRQ-1".into(),
        corpus_identity: "corpus-a".into(),
        creature_checksum: "abc".into(),
        ordering: "composite".into(),
        seed: 7,
    };
    // Quiet neurons are the wins; loud ones are not. Nothing here decides
    // anything — these are outcomes a scorer already returned.
    let rows: Vec<neat_ai_ockham::CandidateRecord> = (0..40)
        .map(|i| {
            let quiet = i % 2 == 0;
            let features = neat_ai_ockham::CandidateFeatures {
                measured: true,
                mean_abs: if quiet { 0.01 } else { 3.0 },
                outgoing_weight: 1.0,
                cascade_growth_units: 2.0,
                ..Default::default()
            };
            let mut record = neat_ai_ockham::CandidateRecord::new(
                &stamp,
                &format!("h{i}"),
                "ablation",
                &features,
                if quiet {
                    neat_ai_ockham::CandidateOutcome::Accepted
                } else {
                    neat_ai_ockham::CandidateOutcome::Rejected
                },
            );
            record.full_delta = Some(if quiet { 0.02 } else { -0.02 });
            record
        })
        .collect();
    neat_ai_ockham::telemetry::append(&log, &rows).unwrap();

    let model = tmp.path().join("model.json");
    let out = bin()
        .arg("train-ordering")
        .arg(&log)
        .arg("--out")
        .arg(&model)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let report: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["records"], 40);
    assert_eq!(report["skippedRecords"], 0);
    assert_eq!(report["evaluatedOn"], "holdout");
    assert_eq!(report["corpora"][0], "corpus-a");
    let auc = report["evaluation"]["auc"].as_f64().unwrap();
    assert!(
        auc > 0.9,
        "the model must rank the signal it was given: {auc}"
    );
    assert!(report["coefficients"]["logMeanAbs"].as_f64().unwrap() < 0.0);

    // The model the trainer wrote is the model the sweep accepts.
    let loaded = neat_ai_ockham::PriorityModel::load(&model).unwrap();
    assert_eq!(
        loaded.format_version(),
        neat_ai_ockham::PRIORITY_MODEL_FORMAT_VERSION
    );
    assert_eq!(loaded.training().rows, 32, "every fifth row is held out");
    assert_eq!(loaded.training().config.corpora, ["corpus-a"]);
}

/// Helper: a candidate log whose quiet rows are the wins.
fn write_candidate_log(path: &Path) {
    let stamp = neat_ai_ockham::RunStamp {
        host: "GRQ-1".into(),
        corpus_identity: "corpus-a".into(),
        creature_checksum: "abc".into(),
        ordering: "composite".into(),
        seed: 7,
    };
    let rows: Vec<neat_ai_ockham::CandidateRecord> = (0..40)
        .map(|i| {
            let quiet = i % 2 == 0;
            let features = neat_ai_ockham::CandidateFeatures {
                measured: true,
                mean_abs: if quiet { 0.01 } else { 3.0 },
                outgoing_weight: 1.0,
                cascade_growth_units: 2.0,
                ..Default::default()
            };
            let mut record = neat_ai_ockham::CandidateRecord::new(
                &stamp,
                &format!("h{i}"),
                "ablation",
                &features,
                if quiet {
                    neat_ai_ockham::CandidateOutcome::Accepted
                } else {
                    neat_ai_ockham::CandidateOutcome::Rejected
                },
            );
            record.full_delta = Some(if quiet { 0.02 } else { -0.02 });
            record
        })
        .collect();
    neat_ai_ockham::telemetry::append(path, &rows).unwrap();
}

/// `--holdout-every 0` is the documented "no holdout" setting, and the report
/// must say which rows the numbers came from rather than implying a holdout.
#[test]
fn train_ordering_without_a_holdout_says_it_evaluated_on_the_training_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("candidates.jsonl");
    write_candidate_log(&log);
    let out = bin()
        .arg("train-ordering")
        .arg(&log)
        .arg("--out")
        .arg(tmp.path().join("model.json"))
        .arg("--holdout-every")
        .arg("0")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    let report: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(report["evaluatedOn"], "train");
    assert_eq!(report["holdoutRows"], 0);
    assert_eq!(report["trainingRows"], 40);
}

/// Holding out every row leaves nothing to fit; refused by name rather than
/// quietly reinterpreted.
#[test]
fn train_ordering_refuses_a_holdout_of_every_row() {
    let tmp = tempfile::tempdir().unwrap();
    let log = tmp.path().join("candidates.jsonl");
    write_candidate_log(&log);
    let model = tmp.path().join("model.json");
    let out = bin()
        .arg("train-ordering")
        .arg(&log)
        .arg("--out")
        .arg(&model)
        .arg("--holdout-every")
        .arg("1")
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("--holdout-every"), "{}", stderr(&out));
    assert!(!model.exists(), "a refused fit must write no model");
}

#[test]
fn train_ordering_without_logs_prints_usage() {
    let tmp = tempfile::tempdir().unwrap();
    let out = bin()
        .arg("train-ordering")
        .arg("--out")
        .arg(tmp.path().join("model.json"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(stderr(&out).contains("train-ordering"), "{}", stderr(&out));
}

/// A `learned` run with no model must stop rather than rank by something else.
#[test]
fn learned_ordering_without_a_model_names_the_flag() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let train = tmp.path().join("training");
    std::fs::create_dir_all(&train).unwrap();
    write_training(&train, 4);
    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--ordering")
        .arg("learned")
        .arg("--output-dir")
        .arg(tmp.path().join("out"))
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("--ordering-model"),
        "{}",
        stderr(&out)
    );
}

/// Scorer that reads the structure it is handed: fewer synapses score a little
/// better, a lost hidden neuron scores far worse (Issue #138).
///
/// The shape a pure synapse win needs. Every candidate is judged against the
/// `baseline.json` written beside it in the same cohort directory, so the
/// script encodes a rule — "the redundant edge costs nothing, the neuron
/// carries signal" — rather than the fixture's own numbers.
fn structural_scorer(dir: &Path) -> PathBuf {
    let path = dir.join("structural_scorer");
    let script = r#"#!/bin/sh
set -eu
cohort=""
for arg in "$@"; do
  if [ -d "$arg" ] && [ -f "$arg/baseline.json" ]; then cohort="$arg"; fi
done
if [ -z "$cohort" ]; then
  echo "structural_scorer: no cohort directory with a baseline.json in: $*" >&2
  exit 1
fi
count() { grep -o "$2" "$1" | wc -l | tr -d ' \n'; }
base_syn=$(count "$cohort/baseline.json" '"fromUUID"')
base_hid=$(count "$cohort/baseline.json" '"type": *"hidden"')
# Fail loud on a miscount: a zero here would silently price every candidate the
# same and turn a broken fixture into a passing test.
if [ "$base_syn" -eq 0 ] || [ "$base_hid" -eq 0 ]; then
  echo "structural_scorer: read $base_syn synapses and $base_hid hidden neurons from $cohort/baseline.json" >&2
  exit 1
fi
printf '{'
sep=''
for f in "$cohort"/*.json; do
  stem=$(basename "$f" .json)
  syn=$(count "$f" '"fromUUID"')
  hid=$(count "$f" '"type": *"hidden"')
  score=$(awk -v bs="$base_syn" -v s="$syn" -v bh="$base_hid" -v h="$hid" \
    'BEGIN { printf "%.8f", 0.9 + 0.0001 * (bs - s) - 0.2 * (bh - h) }')
  err=$(awk -v s="$score" 'BEGIN { printf "%.8f", 1 - s }')
  printf '%s"%s":{"score":%s,"error":%s,"complexityPenalty":0,"recordCount":4,"costName":"MSE","timeTaken":0.01}' \
    "$sep" "$stem" "$score" "$err"
  sep=','
done
printf '}\n'
"#;
    std::fs::write(&path, script).unwrap();
    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&path, perms).unwrap();
    path
}

fn structure_of(path: &Path) -> (usize, usize) {
    let creature = neat_core::parse_creature_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    let hidden = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "hidden")
        .count();
    (hidden, creature.synapses.len())
}

/// Issue #138: a candidate that removes one synapse and no hidden neuron is
/// accepted on the full-corpus scorer alone, and every surface accounts for it.
/// Issue #321: `--scan` covers every eligible visit with an exact prediction
/// in one pass, files `estimated` coverage records, proposes the promising cut
/// straight to full scoring and writes the predicted-vs-scored calibration
/// beside the coverage report.
#[test]
fn the_feasibility_scan_estimates_proposes_and_calibrates() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(&creature, identity_creature_json(1, 1)).unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    // Targets pinned to the input mean: the folded output reads them exactly,
    // so the scan predicts the single-edge cut as a clear win.
    write_bin_file(
        &train.join("0.bin"),
        &[
            (vec![1.0f32], vec![1.5f32]),
            (vec![2.0f32], vec![1.5f32]),
            (vec![3.0f32], vec![1.5f32]),
            (vec![4.0f32], vec![1.5f32]),
        ],
    )
    .unwrap();
    let out_dir = tmp.path().join("out");
    let learnings = tmp.path().join("learnings");
    // Scores whatever stems the cohort directory holds: the baseline at 0.91,
    // every candidate at 0.93 — so the scan's proposal wins the cohort.
    let scorer = tmp.path().join("stem_scorer");
    let script = "#!/bin/sh\n\
dir=\"$1\"\n\
printf '{'\n\
first=1\n\
for f in \"$dir\"/*.json; do\n\
  stem=$(basename \"$f\" .json)\n\
  [ \"$first\" -eq 1 ] || printf ','\n\
  first=0\n\
  if [ \"$stem\" = baseline ]; then\n\
    printf '\"baseline\":{\"score\":0.91,\"error\":0.09,\"complexityPenalty\":1e-8,\"recordCount\":4,\"costName\":\"MSE\",\"timeTaken\":0.01}'\n\
  else\n\
    printf '\"%s\":{\"score\":0.93,\"error\":0.07,\"complexityPenalty\":1e-8,\"recordCount\":4,\"costName\":\"MSE\",\"timeTaken\":0.01}' \"$stem\"\n\
  fi\n\
done\n\
printf '}'\n";
    std::fs::write(&scorer, script).unwrap();
    let mut perms = std::fs::metadata(&scorer).unwrap().permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&scorer, perms).unwrap();
    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(&out_dir)
        .arg("--scorer")
        .arg(&scorer)
        .arg("--learnings-dir")
        .arg(&learnings)
        .arg("--scan")
        .arg("--scan-block-records")
        .arg("16")
        .arg("--min-improvement")
        .arg("0.000000001")
        .arg("--max-experiments")
        .arg("2")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));

    // The journal records the scan and its back-test columns.
    let journal = std::fs::read_to_string(out_dir.join("experiments.jsonl")).unwrap();
    assert!(journal.contains("\"record\":\"scan\""), "{journal}");
    // Coverage: the scan's own lines and the `estimated` state.
    let coverage = std::fs::read_to_string(out_dir.join("coverage.txt")).unwrap();
    assert!(coverage.contains("scan:"), "{coverage}");
    assert!(coverage.contains("est/h"), "{coverage}");
    let screens = std::fs::read_dir(learnings.join("screens"))
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| std::fs::read_to_string(e.path()).unwrap())
        .collect::<String>();
    assert!(screens.contains("\"kind\":\"estimated\""), "{screens}");
    // The proposal went to full scoring and the cohort's verdict is compared
    // against the prediction.
    let calibration = std::fs::read_to_string(out_dir.join("scan-calibration.jsonl")).unwrap();
    assert!(!calibration.trim().is_empty(), "a calibration row is filed");
    let row: serde_json::Value = serde_json::from_str(calibration.lines().next().unwrap()).unwrap();
    assert!(row.get("predictedDeltaScore").is_some(), "{row}");
    assert!(row.get("scoredDelta").is_some(), "{row}");
    // A scan cache exists for the next run to reuse.
    assert!(
        std::fs::read_dir(out_dir.join("workspace"))
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().starts_with("scan.v")),
        "the scan cache is written"
    );
}

#[test]
fn a_pure_synapse_win_is_accepted_and_reported_end_to_end() {
    let tmp = tempfile::tempdir().unwrap();
    let creature = tmp.path().join("creature.json");
    std::fs::write(
        &creature,
        neat_core::creature_to_json_pretty(&neat_ai_ockham::fixtures::shortcut_edge_creature())
            .unwrap(),
    )
    .unwrap();
    let train = tmp.path().join("train");
    std::fs::create_dir(&train).unwrap();
    write_training(&train, 4);
    let out_dir = tmp.path().join("out");
    let learnings = tmp.path().join("learnings");
    let scorer = structural_scorer(tmp.path());

    let out = bin()
        .arg(&creature)
        .arg(&train)
        .arg("--output-dir")
        .arg(&out_dir)
        .arg("--scorer")
        .arg(&scorer)
        .arg("--learnings-dir")
        .arg(&learnings)
        .arg("--seed")
        .arg("7")
        .arg("--max-experiments")
        .arg("2")
        .arg("--timeout-seconds")
        .arg("60")
        .arg("--candidate-log")
        .arg(out_dir.join("candidates.jsonl"))
        .arg("--scan=false")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", stderr(&out));

    // The accept itself: one synapse fewer, every neuron still in place.
    let (hidden, synapses) = structure_of(&out_dir.join("best.json"));
    assert_eq!(hidden, 2, "no hidden neuron may be cut: {}", stderr(&out));
    assert_eq!(synapses, 3, "one synapse must go: {}", stderr(&out));

    // The journal files it as a synapse accept beside the other kinds.
    let journal = std::fs::read_to_string(out_dir.join("experiments.jsonl")).unwrap();
    let cascade: serde_json::Value = journal
        .lines()
        .map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap())
        .find(|v| v["record"] == "cascade")
        .expect("an accept writes a cascade record");
    assert_eq!(cascade["kind"], "synapse", "{cascade}");
    assert_eq!(cascade["actual_hidden"], 0, "{cascade}");
    assert_eq!(cascade["actual_synapses"], 1, "{cascade}");
    // The dry run predicted the edge, so the estimate-vs-actual audit compares
    // like with like rather than 0.1 removed against a promise of nothing.
    assert_eq!(cascade["estimated_hidden"], 0, "{cascade}");
    assert_eq!(cascade["estimated_synapses"], 1, "{cascade}");
    assert!(
        (cascade["estimated_growth_units"].as_f64().unwrap() - 0.1).abs() < 1e-9,
        "{cascade}"
    );

    // Coverage counts the edge visit as checked.
    let coverage: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out_dir.join("coverage.json")).unwrap())
            .unwrap();
    assert!(
        coverage["synapsesChecked"].as_u64().unwrap() >= 1,
        "{coverage}"
    );

    // `report` accounts for the 0.1 growth units the cut removed.
    let report = bin()
        .arg("report")
        .arg(out_dir.join("experiments.jsonl"))
        .output()
        .unwrap();
    assert!(report.status.success(), "{}", stderr(&report));
    let summary: serde_json::Value = serde_json::from_str(&stdout(&report)).unwrap();
    assert_eq!(summary["synapseAccepts"], 1, "{summary}");
    assert_eq!(summary["synapseCutsAccepted"], 1, "{summary}");
    assert_eq!(summary["synapseSynapsesRemoved"], 1, "{summary}");
    assert_eq!(summary["synapseHiddenRemoved"], 0, "{summary}");
    assert!(
        (summary["cascadeEstimateRatio"].as_f64().unwrap() - 1.0).abs() < 1e-9,
        "the estimate audit reconciles with a synapse accept in it: {summary}"
    );
    let removed = summary["synapseGrowthUnitsRemoved"].as_f64().unwrap();
    assert!((removed - 0.1).abs() < 1e-9, "{summary}");
    let saved = summary["growthUnitsSaved"].as_f64().unwrap();
    assert!(
        (saved - 0.1).abs() < 1e-9,
        "growth units saved must reconcile with the opening and final structure: {summary}"
    );

    // The candidate log names the edge cut it could not hold a row for: an edge
    // carries no hidden-neuron feature vector, so the per-kind tally is where
    // its proposal and its accept are reported rather than swallowed.
    assert!(
        stderr(&out).contains("synapse 1 proposed, 1 accepted, 0 logged"),
        "the telemetry must report the synapse accept: {}",
        stderr(&out)
    );
}
