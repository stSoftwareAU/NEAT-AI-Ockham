//! Corpus-decided IF branches (Issue #302).
//!
//! Core's cleanup treats an observation as varying, so an IF whose condition
//! reads an input that keeps one sign on this corpus still carries its dead
//! branch into the prune search. This module proves the sign over every record
//! and hands the proof to core's `flatten_corpus_decided_ifs`, which owns the
//! flatten; Ockham only decides what the corpus proves.

use std::collections::HashMap;
use std::ops::ControlFlow;
use std::path::Path;

use neat_core::training_data::TrainingDataConfig;
use neat_core::{CreatureExport, StaticIfRewrite, SynapseType, compile_creature};

use crate::corpus::{CorpusInfo, for_each_selected_chunk};
use crate::stats::SampleSpec;

/// Rule name the corpus-decided IF flatten is reported under.
pub const CORPUS_IF_RULE: &str = "corpusDecidedIf";

/// Where one IF stands while the corpus streams past.
#[derive(Clone, Copy, PartialEq)]
enum Verdict {
    /// No record seen yet.
    Open,
    /// Every record so far took this branch, provably.
    Branch(SynapseType),
    /// Some record is mixed or too close to zero to prove; final.
    Undecided,
}

/// One IF whose condition can be proved, with where its sources live.
struct Candidate {
    uuid: String,
    /// `(activation index, f32 weight)` of each condition synapse.
    terms: Vec<(usize, f64)>,
    verdict: Verdict,
}

/// Activation index of `uuid` if it is read on the current tick by the neuron
/// at `reader`: an input, or a neuron placed earlier in the creature.
fn current_tick_index(
    creature: &CreatureExport,
    index_of: &HashMap<&str, usize>,
    uuid: &str,
    reader: usize,
) -> Option<usize> {
    if let Some(n) = uuid.strip_prefix("input-") {
        let n: usize = n.parse().ok()?;
        return (n < creature.input && format!("input-{n}") == uuid).then_some(n);
    }
    let j = *index_of.get(uuid)?;
    (j < reader).then_some(creature.input + j)
}

/// Scan every corpus record and return one [`StaticIfRewrite`] per IF whose
/// condition keeps one sign throughout, in creature neuron order.
///
/// `Positive` means the f32 condition sum is `> 0` on every record; `Negative`
/// means `<= 0` on every record (zero takes the negative arm, as in core's
/// forward pass). An IF is decided only when the sign is proved under any
/// f32 summation order, and only when every condition source is read on the
/// current tick; a back edge or unknown source is never decided.
///
/// # Errors
///
/// Fails when the creature does not compile, the corpus cannot be read, or the
/// scan streams a different number of records than `corpus.record_count`
/// (a partial scan proves nothing, so it is never used).
pub fn decide_corpus_ifs(
    creature: &CreatureExport,
    training_dir: &Path,
    corpus: &CorpusInfo,
    chunk_records: usize,
) -> Result<Vec<StaticIfRewrite>, String> {
    let index_of: HashMap<&str, usize> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(i, n)| (n.uuid.as_str(), i))
        .collect();
    let mut candidates: Vec<Candidate> = Vec::new();
    for (i, n) in creature.neurons.iter().enumerate() {
        if n.squash.as_deref() != Some("IF") {
            continue;
        }
        let conditions: Vec<_> = creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == n.uuid && s.synapse_type.as_deref() == Some("condition"))
            .collect();
        if conditions.is_empty() {
            continue;
        }
        let terms: Option<Vec<(usize, f64)>> = conditions
            .iter()
            .map(|s| {
                current_tick_index(creature, &index_of, &s.from_uuid, i)
                    .map(|a| (a, f64::from(s.weight as f32)))
            })
            .collect();
        if let Some(terms) = terms {
            candidates.push(Candidate {
                uuid: n.uuid.clone(),
                terms,
                verdict: Verdict::Open,
            });
        }
    }
    if candidates.is_empty() || corpus.record_count == 0 {
        return Ok(Vec::new());
    }

    let mut net = compile_creature(creature).map_err(|e| e.to_string())?;
    let cfg = TrainingDataConfig::new(creature.input, creature.output);
    let plan = SampleSpec::full().plan(corpus);
    let mut all_undecided = false;
    let streamed =
        for_each_selected_chunk(training_dir, &cfg, &plan, chunk_records.max(1), |chunk| {
            for r in 0..chunk.records {
                let inputs = &chunk.inputs[r * creature.input..(r + 1) * creature.input];
                let _ = net.activate(inputs, creature.output);
                let acts = net.activations();
                for c in candidates
                    .iter_mut()
                    .filter(|c| c.verdict != Verdict::Undecided)
                {
                    let record = record_branch(&c.terms, acts);
                    c.verdict = match (c.verdict, record) {
                        (_, None) => Verdict::Undecided,
                        (Verdict::Open, Some(b)) => Verdict::Branch(b),
                        (Verdict::Branch(prev), Some(b)) if prev == b => Verdict::Branch(prev),
                        _ => Verdict::Undecided,
                    };
                }
            }
            all_undecided = candidates.iter().all(|c| c.verdict == Verdict::Undecided);
            Ok(if all_undecided {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            })
        })?;
    if all_undecided {
        return Ok(Vec::new());
    }
    if streamed != corpus.record_count {
        return Err(format!(
            "corpus IF scan streamed {streamed} records but the corpus identity has {}",
            corpus.record_count
        ));
    }
    Ok(candidates
        .into_iter()
        .filter_map(|c| match c.verdict {
            Verdict::Branch(branch) => Some(StaticIfRewrite {
                uuid: c.uuid,
                branch,
            }),
            _ => None,
        })
        .collect())
}

/// The branch one record provably takes, or `None` when it cannot be proved.
///
/// The relative rounding bound holds only while every `f32` product the forward
/// pass forms is normal and no `f32` partial sum can overflow, so a record that
/// underflows or overflows in `f32` is left undecided.
fn record_branch(terms: &[(usize, f64)], acts: &[f32]) -> Option<SynapseType> {
    let mut sum = 0.0f64;
    let mut magnitude = 0.0f64;
    for &(a, w) in terms {
        let t = w * f64::from(acts[a]);
        // `w` holds an exact f32 weight, so this is the forward pass's product.
        let p = acts[a] * (w as f32);
        if !t.is_finite() || !p.is_finite() {
            return None;
        }
        if t != 0.0 && !p.is_normal() {
            // Underflowed to zero or a subnormal: the error is not relative.
            return None;
        }
        sum += t;
        magnitude += t.abs();
    }
    if magnitude == 0.0 {
        // An f32 sum of zeros is not `> 0`, so the negative arm is taken.
        return Some(SynapseType::Negative);
    }
    if magnitude > f64::from(f32::MAX) {
        // Some f32 partial sum could overflow to infinity.
        return None;
    }
    // Rounding bound on an f32 sum of n terms in any order, so a sign outside it is certain.
    let margin = (terms.len() as f64 + 2.0) * f64::from(f32::EPSILON) * magnitude;
    if sum > margin {
        Some(SynapseType::Positive)
    } else if sum < -margin {
        Some(SynapseType::Negative)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::{corpus_info, write_bin_file};
    use crate::fixtures::{creature, neuron, synapse, typed_synapse};
    use neat_core::training_data::TrainingDataConfig;
    use neat_core::{CreatureExport, SynapseType};

    /// `input-0` is the condition of IF `m`; `h_pos` and `h_neg` are its arms.
    pub(crate) fn if_creature(extra: Vec<neat_core::SynapseExport>) -> CreatureExport {
        let mut synapses = vec![
            synapse("input-1", "h_pos", 1.0),
            synapse("input-1", "h_neg", 1.0),
            typed_synapse("input-0", "m", 1.0, "condition"),
            typed_synapse("h_pos", "m", 1.0, "positive"),
            typed_synapse("h_neg", "m", 1.0, "negative"),
            synapse("m", "output-0", 1.0),
        ];
        synapses.extend(extra);
        creature(
            2,
            1,
            vec![
                neuron("hidden", "h_pos", 0.0, Some("IDENTITY")),
                neuron("hidden", "h_neg", 0.0, Some("TANH")),
                neuron("hidden", "m", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            synapses,
        )
    }

    fn scan(c: &CreatureExport, rows: &[(f32, f32)]) -> Vec<StaticIfRewrite> {
        let tmp = tempfile::tempdir().unwrap();
        let recs: Vec<(Vec<f32>, Vec<f32>)> =
            rows.iter().map(|&(a, b)| (vec![a, b], vec![0.0])).collect();
        write_bin_file(&tmp.path().join("0.bin"), &recs).unwrap();
        let corpus = corpus_info(tmp.path(), &TrainingDataConfig::new(2, 1)).unwrap();
        decide_corpus_ifs(c, tmp.path(), &corpus, 2).unwrap()
    }

    fn rewrite(branch: SynapseType) -> Vec<StaticIfRewrite> {
        vec![StaticIfRewrite {
            uuid: "m".into(),
            branch,
        }]
    }

    #[test]
    fn a_condition_that_is_always_positive_decides_the_positive_branch() {
        let rows = [(2.0, 0.1), (2.0, -3.0), (2.0, 7.0)];
        assert_eq!(
            scan(&if_creature(vec![]), &rows),
            rewrite(SynapseType::Positive)
        );
    }

    #[test]
    fn a_condition_that_is_always_negative_decides_the_negative_branch() {
        let rows = [(-1.5, 0.1), (-1.5, 2.0)];
        assert_eq!(
            scan(&if_creature(vec![]), &rows),
            rewrite(SynapseType::Negative)
        );
    }

    #[test]
    fn a_condition_that_changes_sign_decides_nothing() {
        let rows = [(2.0, 0.0), (3.0, 0.0), (-0.5, 0.0), (4.0, 0.0)];
        assert!(scan(&if_creature(vec![]), &rows).is_empty());
    }

    #[test]
    fn an_exactly_zero_condition_takes_the_negative_arm() {
        let rows = [(0.0, 1.0), (0.0, 2.0)];
        assert_eq!(
            scan(&if_creature(vec![]), &rows),
            rewrite(SynapseType::Negative)
        );
    }

    #[test]
    fn a_sum_too_close_to_zero_to_prove_is_left_undecided() {
        // 2.0 * 1.0 + 1.0 * -2.0 == 0 with non-zero terms: no sign is provable.
        let mut c = if_creature(vec![typed_synapse("c", "m", -2.0, "condition")]);
        c.neurons.insert(0, neuron("constant", "c", 1.0, None));
        let rows = [(2.0, 0.0), (2.0, 1.0)];
        assert!(scan(&c, &rows).is_empty());
    }

    #[test]
    fn a_product_that_underflows_in_f32_is_left_undecided() {
        // 1e-23 * 1e-23 is 1e-46 in f64 but 0 in f32, so the forward pass takes
        // the negative arm while the f64 sum is positive.
        let mut c = if_creature(vec![]);
        for s in &mut c.synapses {
            if s.from_uuid == "input-0" {
                s.weight = 1e-23;
            }
        }
        let rows = [(1e-23, 1.0), (1e-23, 2.0)];
        assert!(scan(&c, &rows).is_empty());
        // Control: the same creature with a normal product is decided.
        assert_eq!(
            scan(&c, &[(1e20, 1.0), (1e20, 2.0)]),
            rewrite(SynapseType::Positive)
        );
    }

    #[test]
    fn a_sum_that_overflows_in_f32_is_left_undecided() {
        // The f64 sum is 3e38 + 3e38 - 3e38 - 3e38 - 1e38 = -1e38, but every
        // product is finite in f32 and `3e38 + 3e38` overflows to infinity there.
        let mut c = if_creature(vec![
            typed_synapse("input-1", "m", 1.0, "condition"),
            typed_synapse("c1", "m", -3.0, "condition"),
            typed_synapse("c2", "m", -3.0, "condition"),
            typed_synapse("c3", "m", -1.0, "condition"),
        ]);
        for id in ["c1", "c2", "c3"] {
            c.neurons.insert(0, neuron("constant", id, 1e38, None));
        }
        let rows = [(3e38, 3e38), (3e38, 3e38)];
        assert!(scan(&c, &rows).is_empty());
    }

    #[test]
    fn a_product_that_overflows_in_f32_is_left_undecided() {
        // 1e30 * 1e30 is finite in f64 but infinite in f32.
        let mut c = if_creature(vec![]);
        for s in &mut c.synapses {
            if s.from_uuid == "input-0" {
                s.weight = 1e30;
            }
        }
        let rows = [(1e30, 1.0), (1e30, 2.0)];
        assert!(scan(&c, &rows).is_empty());
    }

    #[test]
    fn a_condition_read_from_a_later_neuron_is_never_decided() {
        // `late` is fixed at 2.0, but it sits after `m`, so `m` reads last tick's value.
        let late = |c: &mut CreatureExport| {
            c.neurons
                .push(neuron("hidden", "late", 2.0, Some("IDENTITY")));
        };
        let mut back = if_creature(vec![typed_synapse("late", "m", 1.0, "condition")]);
        back.synapses.retain(|s| s.from_uuid != "input-0");
        late(&mut back);
        let rows = [(0.0, 1.0), (0.0, 2.0)];
        assert!(scan(&back, &rows).is_empty());

        // Positive control: the same source placed before `m` is decided.
        let mut fwd = if_creature(vec![typed_synapse("late", "m", 1.0, "condition")]);
        fwd.synapses.retain(|s| s.from_uuid != "input-0");
        fwd.neurons
            .insert(0, neuron("hidden", "late", 2.0, Some("IDENTITY")));
        assert_eq!(scan(&fwd, &rows), rewrite(SynapseType::Positive));
    }

    #[test]
    fn an_empty_corpus_proves_nothing() {
        assert!(scan(&if_creature(vec![]), &[]).is_empty());
    }
}
