//! NEAT-AI-scorer integration — the final judge.
//!
//! Ockham never duplicates scoring logic. The external `rust_scorer` binary is
//! invoked in directory mode:
//! `rust_scorer [--sample-rate R --sample-phase P] <dir-of-creatures> <training-dir>`
//! and prints one JSON object keyed by creature file stem. Any failure —
//! non-zero exit, malformed JSON, missing `baseline` entry, non-finite score —
//! is an error. Nothing here ever guesses a score.
//! A `--cohort` note on stderr (NEAT-AI-scorer #683) is surfaced as a
//! [`CohortNote`] and logged, but it never changes a score.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

/// One scorer result. `score` is the acceptance metric — **larger is better**.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ScoreResult {
    /// `1 - error - complexityPenalty - versionPenalty`.
    pub score: f64,
    /// Mean cost over scored records.
    pub error: f64,
    /// Structural penalty.
    #[serde(default)]
    pub complexity_penalty: f64,
    /// Records scored (the sampled count in sample mode).
    #[serde(default)]
    pub record_count: u64,
    /// Sample rate when the scorer ran in sample mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<f64>,
    /// Scorer-reported backend label (`cpu-fallback`, `metal`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_backend: Option<String>,
    /// Scorer-reported cost function name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_name: Option<String>,
    /// Scorer wall time in seconds.
    #[serde(default, rename = "timeTaken")]
    pub time_taken: f64,
}

/// How the scorer is asked to run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScorerMode {
    /// Full canonical corpus — the only authoritative mode.
    Full,
    /// Record sub-sampling — a cheap, explicitly non-authoritative screen.
    Sample {
        /// Rate in `(0, 1)`.
        rate: f64,
        /// Stride phase so successive screens see different records.
        phase: u64,
    },
}

impl ScorerMode {
    /// `true` only for [`ScorerMode::Full`].
    pub fn is_authoritative(self) -> bool {
        matches!(self, Self::Full)
    }

    /// Label used in the journal.
    pub fn label(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Sample { .. } => "sample",
        }
    }
}

/// Scorer failure — always fail closed.
#[derive(Debug, Clone, PartialEq)]
pub enum ScorerError {
    /// Could not spawn the binary.
    Spawn(String),
    /// Non-zero exit.
    Failed {
        /// Exit status description.
        status: String,
        /// Tail of stderr.
        stderr: String,
    },
    /// Output was not the expected JSON.
    Malformed(String),
    /// Reserved `baseline` stem missing from output.
    MissingBaseline,
    /// A score/error was NaN/∞.
    NonFinite(String),
}

impl fmt::Display for ScorerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(m) => write!(f, "cannot run scorer: {m}"),
            Self::Failed { status, stderr } => write!(f, "scorer failed ({status}): {stderr}"),
            Self::Malformed(m) => write!(f, "scorer output malformed: {m}"),
            Self::MissingBaseline => write!(f, "scorer output has no `baseline` entry"),
            Self::NonFinite(k) => write!(f, "scorer returned a non-finite result for `{k}`"),
        }
    }
}

impl std::error::Error for ScorerError {}

/// What `rust_scorer --cohort` reported on stderr (NEAT-AI-scorer #683).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase", tag = "status")]
pub enum CohortNote {
    /// The union network hosted the cohort; `detail` is the rest of the line after `[cohort] hosted `.
    Hosted {
        /// Text after the `[cohort] hosted ` prefix, trimmed.
        detail: String,
    },
    /// The scorer could not host the cohort and scored it on the ordinary directory path.
    Fallback {
        /// Text after the `[cohort] fallback to directory mode: ` prefix, trimmed.
        reason: String,
    },
}

/// Scorer results plus whatever `--cohort` note the scorer wrote to stderr.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredDirectory {
    /// Parsed scorer output, keyed by creature file stem.
    pub results: BTreeMap<String, ScoreResult>,
    /// The `[cohort]` note, when the scorer printed one.
    pub cohort: Option<CohortNote>,
}

const COHORT_FALLBACK_PREFIX: &str = "[cohort] fallback to directory mode: ";
const COHORT_HOSTED_PREFIX: &str = "[cohort] hosted ";

/// The first `[cohort]` note in `stderr`, if any.
///
/// Each line is trimmed first, so only a note that starts the line matches; a
/// look-alike mid-line never does. Plain line iteration, so the work is linear.
pub fn cohort_note(stderr: &str) -> Option<CohortNote> {
    stderr.lines().find_map(|line| {
        let line = line.trim();
        if let Some(reason) = line.strip_prefix(COHORT_FALLBACK_PREFIX) {
            Some(CohortNote::Fallback {
                reason: reason.trim().to_string(),
            })
        } else {
            line.strip_prefix(COHORT_HOSTED_PREFIX)
                .map(|detail| CohortNote::Hosted {
                    detail: detail.trim().to_string(),
                })
        }
    })
}

/// Scores a directory of creature JSON files in one corpus pass.
pub trait DirectoryScorer {
    /// Score every `*.json` in `creature_dir` against `training_dir`.
    fn score_directory(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError>;

    /// Stable identity of the scorer (binary digest or test label) for the
    /// baseline record.
    fn identity(&self) -> String;

    /// This scorer with cohort mode (`--cohort`) switched off, or `None` when
    /// it is not in cohort mode.
    ///
    /// A cohort-mode score may be used to rank and to screen, but a result is
    /// published only after an ordinary full verification (Issue #310), so the
    /// publisher asks for the ordinary scorer here.
    fn without_cohort(&self) -> Option<Box<dyn DirectoryScorer>> {
        None
    }
}

/// The scorer flag that turns on cohort mode.
pub const COHORT_FLAG: &str = "--cohort";

/// The real `rust_scorer` binary.
#[derive(Debug, Clone)]
pub struct ExternalScorer {
    /// Path (or `$PATH` name) of the scorer binary.
    pub binary: PathBuf,
    /// Extra arguments appended verbatim (e.g. `--cost MSE`, `--gpu off`).
    pub extra_args: Vec<String>,
}

impl ExternalScorer {
    /// Scorer at `binary` with no extra arguments.
    pub fn new(binary: impl Into<PathBuf>) -> Self {
        Self {
            binary: binary.into(),
            extra_args: Vec::new(),
        }
    }

    /// Score `creature_dir` like [`DirectoryScorer::score_directory`], also
    /// returning the `--cohort` note the scorer wrote to stderr, if any.
    pub fn score_directory_reporting(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<ScoredDirectory, ScorerError> {
        self.score_command(Command::new(&self.binary), creature_dir, training_dir, mode)
    }

    fn score_command(
        &self,
        mut cmd: Command,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<ScoredDirectory, ScorerError> {
        if let ScorerMode::Sample { rate, phase } = mode {
            cmd.arg("--sample-rate")
                .arg(format!("{rate}"))
                .arg("--sample-phase")
                .arg(phase.to_string());
        }
        cmd.args(&self.extra_args);
        cmd.arg(creature_dir).arg(training_dir);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let n_json = std::fs::read_dir(creature_dir)
            .ok()
            .map(|it| {
                it.filter_map(|e| e.ok())
                    .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
                    .count()
            })
            .unwrap_or(0);
        crate::log::detail(&format!(
            "scorer {}  {n_json} creatures  {}",
            self.binary.display(),
            mode.label()
        ));
        crate::log::flush();
        let out = cmd
            .output()
            .map_err(|e| ScorerError::Spawn(format!("{}: {e}", self.binary.display())))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: String = stderr
                .chars()
                .rev()
                .take(2000)
                .collect::<Vec<_>>()
                .into_iter()
                .rev()
                .collect();
            return Err(ScorerError::Failed {
                status: out.status.to_string(),
                stderr: tail.trim().to_string(),
            });
        }
        let results = parse_scorer_output(&String::from_utf8_lossy(&out.stdout))?;
        let cohort = cohort_note(&String::from_utf8_lossy(&out.stderr));
        Ok(ScoredDirectory { results, cohort })
    }
}

/// Parse scorer stdout; every entry must be finite and `baseline` must exist.
pub fn parse_scorer_output(stdout: &str) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
    let parsed: BTreeMap<String, ScoreResult> =
        serde_json::from_str(stdout.trim()).map_err(|e| ScorerError::Malformed(e.to_string()))?;
    if !parsed.contains_key("baseline") {
        return Err(ScorerError::MissingBaseline);
    }
    check_finite(&parsed)?;
    Ok(parsed)
}

/// Reject any non-finite score or error.
pub fn check_finite(results: &BTreeMap<String, ScoreResult>) -> Result<(), ScorerError> {
    for (key, value) in results {
        if !value.score.is_finite() || !value.error.is_finite() {
            return Err(ScorerError::NonFinite(key.clone()));
        }
    }
    Ok(())
}

impl DirectoryScorer for ExternalScorer {
    fn score_directory(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
        let scored = self.score_directory_reporting(creature_dir, training_dir, mode)?;
        match &scored.cohort {
            Some(CohortNote::Hosted { detail }) => {
                crate::log::detail(&format!("scorer cohort hosted {detail}"));
            }
            Some(CohortNote::Fallback { reason }) => {
                crate::log::warn(&format!(
                    "scorer cohort fallback to directory mode: {reason}"
                ));
            }
            None => {}
        }
        Ok(scored.results)
    }

    fn without_cohort(&self) -> Option<Box<dyn DirectoryScorer>> {
        if !self.extra_args.iter().any(|a| a == COHORT_FLAG) {
            return None;
        }
        Some(Box::new(ExternalScorer {
            binary: self.binary.clone(),
            extra_args: self
                .extra_args
                .iter()
                .filter(|a| *a != COHORT_FLAG)
                .cloned()
                .collect(),
        }))
    }

    fn identity(&self) -> String {
        match std::fs::read(&self.binary) {
            Ok(bytes) => format!("sha256:{}", &crate::incumbent::sha256_hex(&bytes)[..16]),
            Err(_) => format!("path:{}", self.binary.display()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_score(score: f64, error: f64) -> ScoreResult {
        ScoreResult {
            score,
            error,
            complexity_penalty: 0.0,
            record_count: 0,
            sample_rate: None,
            gpu_backend: None,
            cost_name: None,
            time_taken: 0.0,
        }
    }

    #[test]
    fn without_cohort_strips_only_the_cohort_flag() {
        let plain = ExternalScorer {
            binary: "rust_scorer".into(),
            extra_args: vec!["--cost".into(), "MSE".into()],
        };
        assert!(plain.without_cohort().is_none());

        let cohort = ExternalScorer {
            binary: "rust_scorer".into(),
            extra_args: vec!["--cost".into(), "MSE".into(), COHORT_FLAG.into()],
        };
        let ordinary = cohort.without_cohort().expect("cohort mode is on");
        assert!(ordinary.without_cohort().is_none());
        // The ordinary scorer keeps the binary and every other argument; it is
        // observable through the stub's argument echo below.
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("args.log");
        let stub = dir.path().join("stub");
        std::fs::write(
            &stub,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$*\" >> '{}'\necho '{{\"baseline\":{{\"score\":0.5,\"error\":0.5}}}}'\n",
                log.display()
            ),
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let both = ExternalScorer {
            binary: stub,
            extra_args: vec!["--cost".into(), "MSE".into(), COHORT_FLAG.into()],
        };
        let creatures = dir.path().join("c");
        std::fs::create_dir(&creatures).unwrap();
        both.score_directory(&creatures, dir.path(), ScorerMode::Full)
            .unwrap();
        both.without_cohort()
            .unwrap()
            .score_directory(&creatures, dir.path(), ScorerMode::Full)
            .unwrap();
        let lines: Vec<String> = std::fs::read_to_string(&log)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert!(lines[0].contains("--cohort") && lines[0].contains("--cost MSE"));
        assert!(!lines[1].contains("--cohort") && lines[1].contains("--cost MSE"));
    }

    #[test]
    fn parses_directory_output() {
        let stdout = r#"{"baseline":{"score":0.9,"error":0.1,"complexityPenalty":1e-8,"recordCount":4,"timeTaken":0.1,"costName":"MSE"},
                    "candidate-000":{"score":0.95,"error":0.05}}"#;
        let parsed = parse_scorer_output(stdout).unwrap();
        assert_eq!(parsed["baseline"].record_count, 4);
        assert_eq!(parsed["candidate-000"].score, 0.95);
        assert_eq!(parsed["baseline"].cost_name.as_deref(), Some("MSE"));
        assert!(ScorerMode::Full.is_authoritative());
        assert!(
            !ScorerMode::Sample {
                rate: 0.05,
                phase: 0
            }
            .is_authoritative()
        );
    }

    #[test]
    fn missing_baseline_and_malformed_fail_closed() {
        assert_eq!(
            parse_scorer_output(r#"{"x":{"score":1,"error":0}}"#),
            Err(ScorerError::MissingBaseline)
        );
        assert!(matches!(
            parse_scorer_output("not json"),
            Err(ScorerError::Malformed(_))
        ));
        assert!(matches!(
            parse_scorer_output("{}"),
            Err(ScorerError::MissingBaseline)
        ));
    }

    #[test]
    fn non_finite_is_rejected() {
        // serde_json refuses NaN/∞ literals and out-of-range exponents at parse
        // time (Malformed); a hand-built map exercises the explicit guard.
        let stdout = r#"{"baseline":{"score":1e999,"error":0}}"#;
        assert!(parse_scorer_output(stdout).is_err());
        let mut results = BTreeMap::new();
        results.insert("baseline".to_string(), empty_score(f64::NAN, 0.0));
        assert!(matches!(
            check_finite(&results),
            Err(ScorerError::NonFinite(_))
        ));
    }

    #[test]
    fn spawn_failure_is_reported() {
        let scorer = ExternalScorer::new("/definitely/not-a-scorer");
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            scorer.score_directory(tmp.path(), tmp.path(), ScorerMode::Full),
            Err(ScorerError::Spawn(_))
        ));
        assert!(scorer.identity().starts_with("path:"));
    }

    #[test]
    fn failed_exit_is_reported() {
        let scorer = ExternalScorer::new("false");
        let tmp = tempfile::tempdir().unwrap();
        assert!(matches!(
            scorer.score_directory(tmp.path(), tmp.path(), ScorerMode::Full),
            Err(ScorerError::Failed { .. })
        ));
    }

    #[test]
    fn cohort_note_reads_a_hosted_line() {
        let stderr = "[cohort] hosted 64 creatures: 8083 neuron activations per record (directory mode 499611, 0.0162x), 9100 synapses per record (directory mode 512000, 0.0178x)\n";
        assert_eq!(
            cohort_note(stderr),
            Some(CohortNote::Hosted {
                detail: "64 creatures: 8083 neuron activations per record (directory mode 499611, 0.0162x), 9100 synapses per record (directory mode 512000, 0.0178x)"
                    .to_string(),
            })
        );
    }

    #[test]
    fn cohort_note_reads_a_fallback_line() {
        let stderr = "[cohort] fallback to directory mode: creature c003 has a MEAN neuron\n";
        assert_eq!(
            cohort_note(stderr),
            Some(CohortNote::Fallback {
                reason: "creature c003 has a MEAN neuron".to_string(),
            })
        );
    }

    #[test]
    fn cohort_note_finds_the_note_after_other_noise() {
        let stderr = "warning: slow disk\n  [cohort] hosted 3 creatures: 12 neuron activations per record\nnoise\n";
        assert_eq!(
            cohort_note(stderr),
            Some(CohortNote::Hosted {
                detail: "3 creatures: 12 neuron activations per record".to_string(),
            })
        );
    }

    #[test]
    fn cohort_note_is_none_without_a_note_or_with_a_look_alike() {
        assert_eq!(cohort_note("scoring 3 creatures\nall done\n"), None);
        assert_eq!(cohort_note("note: [cohort] hosted 3 creatures"), None);
        assert_eq!(cohort_note(""), None);
    }

    #[cfg(unix)]
    #[test]
    fn cohort_note_is_surfaced_without_changing_the_scores() {
        use std::os::unix::fs::PermissionsExt;

        const MAP: &str = r#"{"baseline":{"score":0.5,"error":0.5,"timeTaken":0.0},"c000":{"score":0.6,"error":0.4,"timeTaken":0.0}}"#;
        let tmp = tempfile::tempdir().unwrap();
        let creatures = tmp.path().join("creatures");
        let training = tmp.path().join("training");
        std::fs::create_dir(&creatures).unwrap();
        std::fs::create_dir(&training).unwrap();
        // A stub that prints the JSON map on stdout and one `[cohort]` note on stderr.
        let stub = |name: &str, note: &str| -> PathBuf {
            let path = tmp.path().join(name);
            let script =
                format!("#!/bin/sh\nprintf '%s\\n' '{MAP}'\nprintf '%s\\n' '{note}' >&2\nexit 0\n");
            std::fs::write(&path, script).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            path
        };

        let fallback = ExternalScorer::new(stub(
            "fallback.sh",
            "[cohort] fallback to directory mode: union too large",
        ));
        let scored = fallback
            .score_directory_reporting(&creatures, &training, ScorerMode::Full)
            .unwrap();
        assert_eq!(scored.results["baseline"].score, 0.5);
        assert_eq!(scored.results["c000"].score, 0.6);
        assert_eq!(
            scored.cohort,
            Some(CohortNote::Fallback {
                reason: "union too large".to_string(),
            })
        );
        // The trait method returns the same map and discards the note.
        assert_eq!(
            fallback
                .score_directory(&creatures, &training, ScorerMode::Full)
                .unwrap(),
            scored.results
        );

        let hosted = ExternalScorer::new(stub(
            "hosted.sh",
            "[cohort] hosted 1 creatures: 10 neuron activations per record (directory mode 20, 0.5000x), 12 synapses per record (directory mode 24, 0.5000x)",
        ));
        let scored = hosted
            .score_directory_reporting(&creatures, &training, ScorerMode::Full)
            .unwrap();
        assert_eq!(
            scored.cohort,
            Some(CohortNote::Hosted {
                detail: "1 creatures: 10 neuron activations per record (directory mode 20, 0.5000x), 12 synapses per record (directory mode 24, 0.5000x)"
                    .to_string(),
            })
        );
        assert_eq!(scored.results["c000"].score, 0.6);
    }
}
