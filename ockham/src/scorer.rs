//! NEAT-AI-scorer integration — the final judge.
//!
//! Ockham never duplicates scoring logic. The external `rust_scorer` binary is
//! invoked in directory mode:
//! `rust_scorer [--sample-rate R --sample-phase P] <dir-of-creatures> <training-dir>`
//! and prints one JSON object keyed by creature file stem. Any failure —
//! non-zero exit, malformed JSON, missing `baseline` entry, non-finite score —
//! is an error. Nothing here ever guesses a score. Running the binary and
//! parsing its output belong to `neat_cli::scorer` in NEAT-AI-core
//! (NEAT-AI-core#1104); the cohort policy and the scorer identity belong here.
//! A `--cohort` note on stderr (NEAT-AI-scorer #683) is surfaced as a
//! [`CohortNote`] and logged, but it never changes a score.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::Serialize;

pub use neat_cli::scorer::{
    ScoreResult, ScorerError, ScorerMode, check_finite, parse_scorer_output,
};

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
        let run = neat_cli::scorer::ExternalScorer {
            binary: self.binary.clone(),
            extra_args: self.extra_args.clone(),
        }
        .score_directory(creature_dir, training_dir, mode)?;
        Ok(ScoredDirectory {
            results: run.results,
            cohort: cohort_note(&run.stderr),
        })
    }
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
        let stderr = "[cohort] fallback to directory mode: creature c003 is recurrent\n";
        assert_eq!(
            cohort_note(stderr),
            Some(CohortNote::Fallback {
                reason: "creature c003 is recurrent".to_string(),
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
