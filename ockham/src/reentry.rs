//! Population re-entry gate against the latest global champion (Issue #9).
//!
//! A local Ockham win is never discarded. Population-ready status requires a
//! fresh same-call full-corpus comparison of Ockham `best.json` against the
//! **latest** global champion. Sample scores and stored scores from other
//! processes are not used.

use std::path::Path;

use neat_core::creature_to_json;
use serde::Serialize;

use crate::incumbent::{Incumbent, sha256_hex};
use crate::scorer::{DirectoryScorer, ScorerMode};

/// Result of the re-entry comparison. `best.json` is never deleted.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReentryOutcome {
    /// Opening Ockham parent score (from this run's baseline).
    pub opening_score: f64,
    /// Final Ockham best score from the same-call comparison.
    pub ockham_score: f64,
    /// Latest global champion score from the same-call comparison.
    pub champion_score: f64,
    /// `ockham_score - opening_score`.
    pub cumulative_gain: f64,
    /// `champion_score - opening_score`.
    pub frontier_movement: f64,
    /// `ockham_score - champion_score`.
    pub population_headroom: f64,
    /// Ockham best checksum.
    pub ockham_checksum: String,
    /// Champion checksum.
    pub champion_checksum: String,
    /// True only when headroom exceeds `min_improvement`.
    pub population_ready: bool,
}

/// Compare Ockham best with `champion` in one full-corpus scorer call.
///
/// The comparison is what publishes `population-candidate.json`, so it runs on
/// the ordinary scorer even when the run is in cohort mode (Issue #310): a
/// cohort score ranks and screens but is never the publication evidence. The
/// call holds three creatures, so cohort mode would save nothing here.
#[allow(clippy::too_many_arguments)]
pub fn compare_with_champion(
    scorer: &dyn DirectoryScorer,
    training_dir: &Path,
    ockham: &Incumbent,
    champion: &Incumbent,
    opening_score: f64,
    min_improvement: f64,
    dir: &Path,
    population_candidate_path: &Path,
) -> Result<ReentryOutcome, String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    std::fs::write(dir.join("ockham.json"), &ockham.text)
        .map_err(|e| format!("ockham.json: {e}"))?;
    std::fs::write(dir.join("champion.json"), &champion.text)
        .map_err(|e| format!("champion.json: {e}"))?;
    // `baseline` is the reserved stem; the champion is the comparison parent.
    std::fs::write(dir.join("baseline.json"), &champion.text)
        .map_err(|e| format!("baseline.json: {e}"))?;

    let ordinary = scorer.without_cohort();
    let scorer: &dyn DirectoryScorer = ordinary.as_deref().unwrap_or(scorer);
    let results = scorer
        .score_directory(dir, training_dir, ScorerMode::Full)
        .map_err(|e| e.to_string())?;
    let champion_score = results
        .get("baseline")
        .or_else(|| results.get("champion"))
        .ok_or_else(|| "re-entry: scorer returned no champion/baseline entry".to_string())?
        .score;
    let ockham_score = results
        .get("ockham")
        .ok_or_else(|| "re-entry: scorer returned no `ockham` entry".to_string())?
        .score;

    let population_headroom = ockham_score - champion_score;
    let population_ready = population_headroom > min_improvement;
    let outcome = ReentryOutcome {
        opening_score,
        ockham_score,
        champion_score,
        cumulative_gain: ockham_score - opening_score,
        frontier_movement: champion_score - opening_score,
        population_headroom,
        ockham_checksum: ockham.checksum.clone(),
        champion_checksum: champion.checksum.clone(),
        population_ready,
    };

    if population_ready {
        if let Some(parent) = population_candidate_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
        let json = creature_to_json(&ockham.creature).map_err(|e| e.to_string())?;
        if sha256_hex(json.as_bytes()) != ockham.checksum {
            return Err("re-entry: exported Ockham JSON checksum drifted".into());
        }
        std::fs::write(population_candidate_path, json)
            .map_err(|e| format!("population-candidate.json: {e}"))?;
        let meta_path = population_candidate_path.with_extension("meta.json");
        let meta = serde_json::to_string_pretty(&outcome).map_err(|e| e.to_string())?;
        std::fs::write(&meta_path, meta).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    }

    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::fake::ScriptedScorer;
    use crate::fixtures::hidden_identity_creature;
    use crate::incumbent::Incumbent;
    use std::collections::BTreeMap;

    #[test]
    fn ockham_ahead_of_champion_is_population_ready() {
        let ockham = Incumbent::from_creature(hidden_identity_creature(0.0, 1.0), "o").unwrap();
        let champion = Incumbent::from_creature(hidden_identity_creature(0.1, 1.0), "c").unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("champion".into(), 0.50);
        stem_scores.insert("ockham".into(), 0.80);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let cand = tmp.path().join("population-candidate.json");
        let out = compare_with_champion(
            &scorer,
            tmp.path(),
            &ockham,
            &champion,
            0.40,
            1e-6,
            &tmp.path().join("reentry"),
            &cand,
        )
        .unwrap();
        assert!(out.population_ready);
        assert!(out.population_headroom > 0.0);
        assert!(cand.exists());
        assert!(
            tmp.path().join("population-candidate.meta.json").exists()
                || cand.with_extension("meta.json").exists()
        );
    }

    #[test]
    fn ockham_behind_champion_keeps_local_best_only() {
        let ockham = Incumbent::from_creature(hidden_identity_creature(0.0, 1.0), "o").unwrap();
        let champion = Incumbent::from_creature(hidden_identity_creature(0.1, 1.0), "c").unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.90);
        stem_scores.insert("ockham".into(), 0.60);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.90, 0.10)
        };
        let cand = tmp.path().join("population-candidate.json");
        let out = compare_with_champion(
            &scorer,
            tmp.path(),
            &ockham,
            &champion,
            0.50,
            1e-6,
            &tmp.path().join("reentry"),
            &cand,
        )
        .unwrap();
        assert!(!out.population_ready);
        assert!(out.population_headroom < 0.0);
        assert!(!cand.exists(), "must not emit a stale population candidate");
    }

    /// Issue #310: a frontier win seen only in cohort mode publishes nothing.
    /// The comparison is scored by the ordinary scorer the cohort one hands
    /// back, and it is that verdict that decides `population-candidate.json`.
    struct CohortThenOrdinary {
        cohort_ockham: f64,
        ordinary_ockham: f64,
        ordinary: bool,
        calls: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
    }

    impl DirectoryScorer for CohortThenOrdinary {
        fn score_directory(
            &self,
            creature_dir: &Path,
            training_dir: &Path,
            mode: ScorerMode,
        ) -> Result<BTreeMap<String, crate::scorer::ScoreResult>, crate::scorer::ScorerError>
        {
            self.calls
                .lock()
                .unwrap()
                .push(if self.ordinary { "ordinary" } else { "cohort" });
            let mut stem_scores = BTreeMap::new();
            stem_scores.insert("baseline".into(), 0.50);
            stem_scores.insert(
                "ockham".into(),
                if self.ordinary {
                    self.ordinary_ockham
                } else {
                    self.cohort_ockham
                },
            );
            ScriptedScorer {
                stem_scores,
                ..ScriptedScorer::ok(0.50, 0.50)
            }
            .score_directory(creature_dir, training_dir, mode)
        }

        fn identity(&self) -> String {
            "cohort-then-ordinary".into()
        }

        fn without_cohort(&self) -> Option<Box<dyn DirectoryScorer>> {
            if self.ordinary {
                return None;
            }
            Some(Box::new(CohortThenOrdinary {
                ordinary: true,
                calls: self.calls.clone(),
                ..*self
            }))
        }
    }

    fn reentry_in_cohort_mode(
        cohort_ockham: f64,
        ordinary_ockham: f64,
    ) -> (bool, bool, Vec<&'static str>) {
        let ockham = Incumbent::from_creature(hidden_identity_creature(0.0, 1.0), "o").unwrap();
        let champion = Incumbent::from_creature(hidden_identity_creature(0.1, 1.0), "c").unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let scorer = CohortThenOrdinary {
            cohort_ockham,
            ordinary_ockham,
            ordinary: false,
            calls: calls.clone(),
        };
        let cand = tmp.path().join("population-candidate.json");
        let out = compare_with_champion(
            &scorer,
            tmp.path(),
            &ockham,
            &champion,
            0.40,
            1e-6,
            &tmp.path().join("reentry"),
            &cand,
        )
        .unwrap();
        let calls = calls.lock().unwrap().clone();
        (out.population_ready, cand.exists(), calls)
    }

    #[test]
    fn a_frontier_win_seen_only_in_cohort_mode_writes_no_population_candidate() {
        let (ready, written, calls) = reentry_in_cohort_mode(0.80, 0.50);
        assert!(!ready, "the ordinary comparison found no headroom");
        assert!(!written, "no population-candidate.json on a cohort score");
        assert_eq!(calls, vec!["ordinary"], "the cohort scorer is not asked");
    }

    #[test]
    fn a_frontier_win_the_ordinary_scorer_confirms_is_published() {
        let (ready, written, calls) = reentry_in_cohort_mode(0.50, 0.80);
        assert!(ready && written);
        assert_eq!(calls, vec!["ordinary"]);
    }
}
