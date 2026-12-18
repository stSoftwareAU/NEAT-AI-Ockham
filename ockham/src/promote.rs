//! Full-corpus scoring of sampled winners and grouped bundles (Issue #7).
//!
//! Every sampled winner is scored on the full corpus together with the current
//! Ockham incumbent, and combination bundles are built from **every** winner —
//! this batch's and the confirmed ones carried forward (Issues #45, #54, #55).
//! Individual score deltas are never assumed additive: [`apply_bundle`]
//! re-proposes each cut against the creature the previous cut produced.
//!
//! The highest full-corpus score strictly above the incumbent by
//! `min_improvement` wins. A sampled win is never enough to update `best.json`.
//! A ranked single-synapse edge (Issue #308) is the one exception to the floor:
//! it is scored alone and wins on any strictly higher full-corpus score.

use std::collections::HashSet;
use std::path::Path;

use neat_core::{CreatureExport, creature_to_json};
use serde::Serialize;

use crate::ablation::StructureSnapshot;
use crate::clock::Clock;
use crate::incumbent::{sha256_hex, validate_creature};
use crate::ordering::RankedEdges;
use crate::scorer::{DirectoryScorer, ScoreResult, ScorerMode};
use crate::select::sort_capped_by;
use crate::signature::MergeIndex;
use crate::stats::ActivationStats;
use crate::sweep::{
    CandidateKind, SampledWinner, SweepCandidate, propose, propose_group, visit_present,
};

/// Most bundle plans one cohort may carry (Issue #55).
///
/// A batch can screen hundreds of winners; without a cap the plan generator
/// would eat the wall clock it is meant to spend on cuts.
pub const MAX_BUNDLE_PLANS: usize = 12;

/// Winner count at which complementary disjoint plans start being emitted.
///
/// Below this a nested prefix chain already covers the list, and the halves
/// would duplicate plans that exist anyway.
pub const DISJOINT_HALVES_MIN: usize = 8;

/// Smallest number of members a kind-grouped plan is worth emitting for.
const KIND_GROUP_MIN: usize = 2;

/// One fully-scored candidate (individual or bundle).
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FullCandidate {
    /// Cohort file stem.
    pub stem: String,
    /// `individual`, `synapse`, `group`, `bundle` or a prebuilt `proposal`.
    ///
    /// A single edge cut is its own kind (Issue #138): it is scored and
    /// accepted exactly as an individual is, but it removes no hidden neuron,
    /// so the accept series can only tell the two apart if the cohort says
    /// which one it was.
    pub kind: &'static str,
    /// Visit keys applied, in order; empty for a prebuilt proposal whose
    /// provenance is recorded by its caller.
    pub uuids: Vec<String>,
    /// Full-corpus score.
    pub score: f64,
    /// Full-corpus error.
    pub error: f64,
    /// Complexity penalty when the scorer reported it.
    pub complexity_penalty: f64,
    /// Structure after the transform.
    pub after: StructureSnapshot,
    /// `score - incumbent_score`.
    pub delta: f64,
}

/// Authoritative local winner. Tiny deltas are retained.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LocalWinner {
    /// Winning candidate.
    pub candidate: FullCandidate,
    /// Checksum of the exported JSON that won.
    pub checksum: String,
    /// Winning creature (not journalled as nested JSON).
    #[serde(skip)]
    pub creature: CreatureExport,
}

/// Outcome of one full-score cohort. Sample results never accept.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FullOutcome {
    /// Same-call full incumbent score.
    pub incumbent_score: f64,
    /// Same-call full incumbent error.
    pub incumbent_error: f64,
    /// Individual sampled-winner full scores.
    pub individuals: Vec<FullCandidate>,
    /// Bundle full scores (skipped bundles are omitted).
    pub bundles: Vec<FullCandidate>,
    /// Structural neighbourhood group full scores (Issue #108).
    ///
    /// Kept apart from both: a group is one proposal that cuts several neurons,
    /// so it is neither an individual verdict on a uuid nor a combination of
    /// verdicts already taken. Folding it into either would attribute a group's
    /// delta to a neuron nothing measured on its own.
    pub groups: Vec<FullCandidate>,
    /// Sampled winners whose full score did not beat the incumbent.
    pub sample_false_positives: Vec<String>,
    /// Authoritative local winner, if any.
    pub winner: Option<LocalWinner>,
    /// Full scorer wall time (ms).
    pub full_ms: u64,
    /// Wall time (ms) of the ordinary full verification that gated a
    /// cohort-mode publication (Issue #310); `None` when none ran.
    ///
    /// Kept apart from `full_ms` so the cohort's per-creature cost estimate is
    /// not skewed by a call that scores two creatures on the ordinary path, yet
    /// still visible to the run's deadline arithmetic.
    pub confirm_ms: Option<u64>,
    /// Plans dropped because the razor could no longer build them (#55, #108).
    ///
    /// A bundle whose next cut no longer proposes, or a group whose
    /// neighbourhood the transform now refuses.
    pub skipped_bundles: usize,
    /// Individual entries dropped to fit the wall-clock budget (Issue #58).
    pub dropped_individuals: usize,
    /// Bundle and group entries dropped to fit the wall clock (#58, #108).
    ///
    /// One counter for both: a group is a multi-neuron plan trimmed on the same
    /// terms as a bundle, and splitting the figure would imply the budget
    /// treats them differently.
    pub dropped_bundles: usize,
    /// Plans the generator's own cap refused to build (Issue #55).
    pub capped_plans: usize,
}

impl FullOutcome {
    /// Creatures the scorer was asked for, excluding the incumbent baseline.
    pub fn entries(&self) -> usize {
        self.individuals.len() + self.bundles.len() + self.groups.len()
    }

    /// Entries dropped to fit the budget.
    pub fn dropped(&self) -> usize {
        self.dropped_individuals + self.dropped_bundles
    }
}

/// Configuration for [`evaluate_full`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FullConfig<'a> {
    /// Strict minimum `score - incumbent` to accept.
    pub min_improvement: f64,
    /// Directory for the full-score cohort.
    pub dir: &'a Path,
    /// When set, a winner is written here as `best.json`.
    pub best_path: Option<&'a Path>,
    /// Extra UUID plans scored as bundles (largest-first replay, etc.).
    pub extra_plans: &'a [Vec<String>],
    /// Neighbourhood memberships rebuilt as one group cut each (Issue #108).
    ///
    /// Kept apart from [`Self::extra_plans`] because a group is not a sequence
    /// of independent cuts: applying a chain member by member strands the rest
    /// of the chain in the cleanup cascade, so the second member is "already
    /// gone" and the plan is dropped. Rebuilt with the group transform, the cut
    /// the scorer once accepted is the cut it is asked about again.
    pub group_plans: &'a [Vec<String>],
    /// Cap on winners written as **individual** cohort entries (Issue #54).
    ///
    /// Never restricts bundle membership: an operator capping a short run's
    /// individual scoring must not silently shrink the combinations tried.
    pub max_individuals: Option<usize>,
    /// Confirmed winners carried from earlier batches (Issue #56).
    ///
    /// Bundle membership only — they already have a full-corpus verdict, so
    /// re-scoring them individually would buy nothing.
    pub pool: &'a [BundleMember],
    /// Cap on entries actually scored, to fit the wall clock (Issue #58).
    pub max_entries: Option<usize>,
    /// Merge proposals the bundles re-propose members with (Issue #109).
    ///
    /// Empty for a run with correlated-neuron merging off, which is exactly the
    /// behaviour every earlier issue had.
    pub merges: &'a MergeIndex,
}

impl<'a> FullConfig<'a> {
    /// Full-score config with no extra plans, no caps and no carried pool.
    pub fn new(min_improvement: f64, dir: &'a Path, best_path: Option<&'a Path>) -> Self {
        Self {
            min_improvement,
            dir,
            best_path,
            extra_plans: &[],
            group_plans: &[],
            max_individuals: None,
            pool: &[],
            max_entries: None,
            merges: MergeIndex::empty(),
        }
    }
}

/// One winner offered to bundle construction.
///
/// Bundles are UUID plans re-proposed from the incumbent, so a member needs
/// only its uuid, the kind of cut it represents and the delta it is ranked by
/// — never a candidate creature. That is what lets a confirmed winner from an
/// earlier batch join a bundle without being scored again (Issue #56).
#[derive(Debug, Clone, PartialEq)]
pub struct BundleMember {
    /// Hidden neuron UUID, or the synapse visit key of an edge cut (#136).
    pub uuid: String,
    /// How the cut was proposed.
    pub kind: CandidateKind,
    /// Ranking delta: the sample delta for a fresh winner, the measured
    /// full-corpus delta for a carried one.
    pub delta: f64,
}

/// Bundle members for this batch's sampled winners.
///
/// Group winners are left out (Issue #108): a bundle member is ranked by the
/// delta measured for **its** cut, and a group's delta belongs to the whole
/// neighbourhood. Borrowing it for one member would rank that neuron on
/// evidence about three others.
pub fn members_of(winners: &[SampledWinner]) -> Vec<BundleMember> {
    winners
        .iter()
        .filter(|w| !w.candidate.is_group())
        .map(|w| BundleMember {
            uuid: w.candidate.uuid.clone(),
            kind: w.candidate.kind,
            delta: w.delta,
        })
        .collect()
}

/// Bundle plans for one cohort, in **keep-priority order** (Issue #55).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BundlePlans {
    /// Plans to score, most valuable first.
    pub plans: Vec<Vec<String>>,
    /// How many leading plans are structurally distinct rather than nested
    /// prefixes: the all-winners plan, the disjoint halves and the kind groups.
    pub primary: usize,
    /// Plans the cap refused to emit.
    pub dropped: usize,
}

/// Rank members by delta and build combination plans over **all** of them.
///
/// A single ranked prefix chain cannot localise a winner that poisons every
/// bundle it joins: if member three is the culprit, every prefix from four up
/// is spoiled and the run learns nothing about the other thirty-five. So the
/// generator emits structurally different plans and orders them by how much
/// they are worth keeping when the budget bites (Issue #58):
///
/// 1. the all-winners plan;
/// 2. the two disjoint halves, which between them isolate a poisoning member
///    to one half in a single cohort;
/// 3. all-identity and all-ablation groups, which interact with cleanup
///    differently;
/// 4. nested power-of-two prefixes, largest first.
///
/// Plans shorter than two are skipped, duplicates are de-duplicated on the
/// joined uuid key, and the order is deterministic for a given member list —
/// ties in delta are broken by uuid.
pub fn bundle_plans(members: &[BundleMember]) -> BundlePlans {
    let mut ranked = members.to_vec();
    ranked.sort_by(|a, b| {
        b.delta
            .partial_cmp(&a.delta)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.uuid.cmp(&b.uuid))
    });
    let ids: Vec<String> = ranked.iter().map(|m| m.uuid.clone()).collect();
    let n = ids.len();

    let mut out = BundlePlans::default();
    let mut seen = HashSet::new();
    let mut push = |out: &mut BundlePlans, plan: Vec<String>| {
        if plan.len() < 2 {
            return;
        }
        if !seen.insert(plan.join("\0")) {
            return;
        }
        if out.plans.len() >= MAX_BUNDLE_PLANS {
            out.dropped += 1;
            return;
        }
        out.plans.push(plan);
    };

    if n >= 2 {
        push(&mut out, ids.clone());
    }
    if n >= DISJOINT_HALVES_MIN {
        let half = n / 2;
        push(&mut out, ids[..half].to_vec());
        push(&mut out, ids[half..].to_vec());
    }
    let by_kind = |kind: CandidateKind| -> Vec<String> {
        ranked
            .iter()
            .filter(|m| m.kind == kind)
            .map(|m| m.uuid.clone())
            .collect()
    };
    let identity = by_kind(CandidateKind::Identity);
    let ablation = by_kind(CandidateKind::Ablation);
    if identity.len() >= KIND_GROUP_MIN && ablation.len() >= KIND_GROUP_MIN {
        push(&mut out, identity);
        push(&mut out, ablation);
    }
    // Edge cuts bundle like any other kind (Issue #138). Emitted on their own
    // count rather than paired with a neuron kind: a batch of confirmed
    // synapse wins is a plan worth scoring whether or not the neuron ladder
    // produced two winners of its own that pass.
    let synapse = by_kind(CandidateKind::Synapse);
    if synapse.len() >= KIND_GROUP_MIN {
        push(&mut out, synapse);
    }
    out.primary = out.plans.len();

    let mut prefixes: Vec<usize> = Vec::new();
    let mut len = 2usize;
    while len < n {
        prefixes.push(len);
        len *= 2;
    }
    for len in prefixes.into_iter().rev() {
        push(&mut out, ids[..len].to_vec());
    }
    out
}

/// Apply `uuids` in order on a clone of `incumbent`, with cleanup after each.
///
/// `merges` is the run's own merge index (#109). It is threaded through rather
/// than defaulted so a bundle re-proposes each cut the way the sweep proposed
/// it: a member that won as a merge and is rebuilt here as an ablation would be
/// a different cut wearing the winner's uuid.
pub fn apply_bundle(
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    merges: &MergeIndex,
    uuids: &[String],
) -> Result<CreatureExport, String> {
    let mut current = incumbent.clone();
    for uuid in uuids {
        // A visit key, not necessarily a neuron: a synapse win names the edge
        // it cut (Issue #136), and checked against the neuron list alone it
        // would read as "already gone" on a creature that still carries it.
        if !visit_present(&current, uuid) {
            return Err(format!("bundle: `{uuid}` already gone after a prior step"));
        }
        let proposed =
            propose(&current, stats, merges, uuid).map_err(|blocked| blocked.to_string())?;
        current = proposed.creature;
    }
    validate_creature(&current).map_err(|e| e.to_string())?;
    Ok(current)
}

/// Apply every visit key that still proposes, skipping the rest.
///
/// Used by known-win replay: a stale cut must not abort the whole bundle. A key
/// is a hidden neuron UUID or a synapse visit key (Issue #136) — a confirmed
/// edge cut replays exactly as a confirmed neuron cut does.
pub fn apply_available(
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    merges: &MergeIndex,
    uuids: &[String],
) -> (Vec<String>, CreatureExport) {
    let mut current = incumbent.clone();
    let mut applied = Vec::new();
    for uuid in uuids {
        // Neurons and synapse visit keys alike (Issue #136): a confirmed
        // synapse win replays like any other, and a neuron-only presence test
        // would drop it silently before `propose` ever saw it.
        if !visit_present(&current, uuid) {
            continue;
        }
        match propose(&current, stats, merges, uuid) {
            Ok(proposed) => {
                current = proposed.creature;
                applied.push(uuid.clone());
            }
            Err(_) => continue,
        }
    }
    (applied, current)
}

/// Most plans one replay cohort may carry (Issue #57).
pub const MAX_REPLAY_PLANS: usize = 6;

/// Known wins to probe individually when every replay plan misses (Issue #57).
///
/// Replaces the old `--max-full` fallback: an individual-scoring cap for the
/// search loop was never a sensible size for a replay probe.
pub const REPLAY_PROBE_LIMIT: usize = 8;

/// Combined replay plan plus bounded greedy shrink steps (Issue #57).
///
/// `applied` must already be ranked best-measured-delta first: the plans are
/// largest-first prefixes, so shrinking drops the **weakest** members rather
/// than the most recently filed ones. Every step is a plan in the same cohort,
/// so "does the bundle work without its two worst members?" is answered by the
/// scorer call that asked the combined question, not a run later.
///
/// Lengths are `n`, `n - 1`, `n / 2`, `16`, `8`, `4`, de-duplicated, clamped to
/// `2..=n` and capped at [`MAX_REPLAY_PLANS`].
pub fn replay_plans(applied: &[String]) -> Vec<Vec<String>> {
    let n = applied.len();
    if n < 2 {
        return Vec::new();
    }
    let mut lengths: Vec<usize> = [n, n.saturating_sub(1), n / 2, 16, 8, 4]
        .into_iter()
        .filter(|len| (2..=n).contains(len))
        .collect();
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    lengths.dedup();
    lengths.truncate(MAX_REPLAY_PLANS);
    lengths
        .into_iter()
        .map(|len| applied[..len].to_vec())
        .collect()
}

/// Full-score sampled winners and their combination bundles in one scorer call.
///
/// Individuals come from `sampled`, ranked by sample delta and capped by
/// [`FullConfig::max_individuals`]. Bundles are built over every winner —
/// `sampled` plus [`FullConfig::pool`] — because a cap on individual scoring
/// must never decide which combinations are tried (Issue #54). When
/// [`FullConfig::max_entries`] is set, the cohort is trimmed to fit the run's
/// wall clock, keeping the structurally distinct plans and the strongest
/// individuals and dropping nested prefixes first (Issue #58).
///
/// A ranked edge (Issue #308 — a candidate whose
/// [`SweepCandidate::range_product`] is `Some`) is judged on its own terms: it
/// never joins a bundle, a cohort whose sampled winners are all ranked edges
/// carries no bundle plans at all, and it is accepted on any strictly higher
/// full-corpus score (`delta > 0.0`) rather than by
/// [`FullConfig::min_improvement`], which would refuse every one-synapse gain.
/// Every other entry keeps `min_improvement`.
///
/// Scorer failure means no winner. A sampled win cannot update `best.json`.
///
/// `clock` times the cohort: `full_ms` is what the run's cohort sizing of
/// Issue #58 is estimated from, so it is read from the run's own time source
/// (#214) rather than the wall clock directly.
pub fn evaluate_full(
    clock: &dyn Clock,
    scorer: &dyn DirectoryScorer,
    training_dir: &Path,
    incumbent: &CreatureExport,
    stats: &ActivationStats,
    sampled: &[SampledWinner],
    cfg: FullConfig<'_>,
) -> Result<FullOutcome, String> {
    std::fs::create_dir_all(cfg.dir).map_err(|e| format!("{}: {e}", cfg.dir.display()))?;
    let baseline_json =
        creature_to_json(incumbent).map_err(|e| format!("serialise incumbent: {e}"))?;
    std::fs::write(cfg.dir.join("baseline.json"), baseline_json)
        .map_err(|e| format!("baseline.json: {e}"))?;

    // Rank here rather than trusting the caller: the cap must keep the best
    // sample deltas, and equal deltas must break the same way on every host.
    let mut ranked: Vec<&SampledWinner> = sampled.iter().collect();
    sort_capped_by(
        &mut ranked,
        cfg.max_individuals,
        |a, b| {
            b.delta
                .partial_cmp(&a.delta)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.candidate.uuid.cmp(&b.candidate.uuid))
        },
        |w| !w.delta.is_nan(),
    );

    // Bundle membership is the union of this batch's winners and the confirmed
    // winners carried forward; a fresh sample delta wins a uuid collision.
    //
    // A ranked edge (Issue #308) never joins a bundle: it is judged alone, on
    // its own full score, and a bundle would hide it behind other members.
    //
    // A bare deletion (Issue #309) is the same, ranked or not: it is accepted
    // only on its own paired full score against the creature it was cut from,
    // so it joins no bundle and no carried pool plan. That also keeps it from
    // sharing a plan with the compensated cut of its own pair, which would
    // read as already gone once the first of the two was applied.
    let edges = RankedEdges::new(incumbent, stats);
    let not_ranked = |m: &BundleMember| {
        !crate::sweep::is_bare_deletion_key(&m.uuid)
            && crate::sweep::parse_synapse_key(&m.uuid)
                .is_none_or(|(from, to)| edges.product(from, to).is_none())
    };
    let mut members = members_of(sampled);
    members.retain(&not_ranked);
    let fresh: HashSet<&str> = members.iter().map(|m| m.uuid.as_str()).collect();
    let carried: Vec<BundleMember> = cfg
        .pool
        .iter()
        .filter(|m| !fresh.contains(m.uuid.as_str()) && not_ranked(m))
        .cloned()
        .collect();
    members.extend(carried);
    // When every sampled winner is a ranked edge the cohort is the baseline
    // plus the edge(s) alone: no bundle, pool bundle included, may share it.
    let only_ranked =
        !sampled.is_empty() && sampled.iter().all(|w| w.candidate.range_product.is_some());
    let plans = if only_ranked {
        BundlePlans::default()
    } else {
        bundle_plans(&members)
    };

    // Trim priority: structurally distinct plans, then the strongest
    // individuals, then the nested prefixes that add the least.
    let mut ordered: Vec<Entry<'_>> = Vec::new();
    for plan in cfg.group_plans {
        ordered.push(Entry::Group(plan.clone()));
    }
    for plan in cfg
        .extra_plans
        .iter()
        .chain(plans.plans[..plans.primary].iter())
    {
        ordered.push(Entry::Bundle(plan.clone()));
    }
    ordered.extend(ranked.into_iter().map(Entry::Individual));
    for plan in &plans.plans[plans.primary..] {
        ordered.push(Entry::Bundle(plan.clone()));
    }
    let (dropped_individuals, dropped_bundles) = match cfg.max_entries {
        Some(max) => {
            let keep = max.max(1);
            let dropped: (usize, usize) =
                ordered.iter().skip(keep).fold((0, 0), |acc, e| match e {
                    Entry::Individual(_) => (acc.0 + 1, acc.1),
                    Entry::Bundle(_) | Entry::Group(_) => (acc.0, acc.1 + 1),
                });
            ordered.truncate(keep);
            dropped
        }
        None => (0, 0),
    };

    // Trim priority decided which entries survive; the cohort is still written
    // individuals-first, in the order each group was ranked, so stems and the
    // first-strictly-better winner rule keep the meaning they always had.
    let mut pending: Vec<(String, &'static str, Vec<String>, CreatureExport, f64)> = Vec::new();
    let mut skipped_bundles = 0usize;
    for (i, w) in ordered
        .iter()
        .filter_map(|e| match e {
            Entry::Individual(w) => Some(*w),
            Entry::Bundle(_) | Entry::Group(_) => None,
        })
        .enumerate()
    {
        let stem = format!("i{i:03}");
        write_creature(cfg.dir, &stem, &w.candidate.creature)?;
        // A group carries every neuron it cut, so the winner it may become
        // names the whole neighbourhood rather than the member it was keyed on.
        // A synapse candidate names an edge and no neuron at all (#138), and it
        // is judged on exactly the same terms — the label is what lets the
        // journal, `report` and the telemetry count edge cuts apart from
        // neuron cuts, never a gate on the accept.
        let kind = match w.candidate.kind {
            CandidateKind::Group => "group",
            CandidateKind::Synapse => "synapse",
            _ => "individual",
        };
        // A ranked edge gains one synapse of complexity, a score step far below
        // `min_improvement`, so it is accepted on any strictly higher full
        // score; every other entry keeps the configured floor (Issue #308).
        let floor = if w.candidate.range_product.is_some() {
            0.0
        } else {
            cfg.min_improvement
        };
        pending.push((
            stem,
            kind,
            w.candidate.cuts().to_vec(),
            w.candidate.creature.clone(),
            floor,
        ));
    }
    let mut bundle_i = 0usize;
    let mut group_i = 0usize;
    for entry in ordered {
        let (kind, plan, built) = match entry {
            Entry::Individual(_) => continue,
            Entry::Bundle(plan) => {
                let built = apply_bundle(incumbent, stats, cfg.merges, &plan);
                ("bundle", plan, built)
            }
            // Rebuilt with the group transform the neighbourhood was cut by,
            // so a chain is not dropped for stranding its own tail (#108).
            Entry::Group(plan) => {
                let built = propose_group(incumbent, stats, &plan)
                    .map(|a| a.creature)
                    .map_err(|b| b.to_string());
                // A neighbourhood the transform now refuses is named, with the
                // reason: a replayed group that quietly stopped being buildable
                // would look exactly like one that was never recorded (#108).
                if let Err(reason) = &built {
                    crate::log::detail(&format!(
                        "group plan {} not rebuilt: {reason}",
                        plan.join(" + ")
                    ));
                }
                ("group", plan, built)
            }
        };
        match built {
            Ok(creature) => {
                let stem = if kind == "group" {
                    let stem = format!("g{group_i:03}");
                    group_i += 1;
                    stem
                } else {
                    let stem = format!("b{bundle_i:03}");
                    bundle_i += 1;
                    stem
                };
                write_creature(cfg.dir, &stem, &creature)?;
                pending.push((stem, kind, plan, creature, cfg.min_improvement));
            }
            Err(_) => skipped_bundles += 1,
        }
    }

    let started = clock.now();
    let results = scorer
        .score_directory(cfg.dir, training_dir, ScorerMode::Full)
        .map_err(|e| e.to_string())?;
    let full_ms = clock.ms_since(started);
    let baseline = results
        .get("baseline")
        .ok_or_else(|| "full: scorer returned no `baseline` entry".to_string())?;

    let mut individuals = Vec::new();
    let mut bundles = Vec::new();
    let mut groups = Vec::new();
    let mut sample_false_positives = Vec::new();
    let mut best: Option<(f64, LocalWinner, CreatureExport, f64)> = None;

    for (stem, kind, uuids, creature, floor) in pending {
        let result = results
            .get(&stem)
            .ok_or_else(|| format!("full: scorer returned no entry for `{stem}`"))?;
        let cand = full_candidate(stem, kind, uuids, &creature, result, baseline.score);
        // A synapse candidate is an individual verdict on one visit, so a
        // sampled win the full corpus does not confirm is a false positive
        // exactly as a neuron's is (#138).
        if is_solo(kind) && cand.delta <= floor {
            sample_false_positives.push(cand.uuids[0].clone());
        }
        if let Some(winner) = local_winner(&cand, &creature, floor)? {
            let take = match &best {
                None => true,
                Some((score, _, _, _)) => cand.score > *score,
            };
            if take {
                best = Some((cand.score, winner, creature, floor));
            }
        }
        match kind {
            "group" => groups.push(cand),
            k if is_solo(k) => individuals.push(cand),
            _ => bundles.push(cand),
        }
    }

    let mut confirm_ms = None;
    let winner = if let Some((_, winner, creature, floor)) = best {
        match cfg.best_path {
            Some(path) => {
                // Cohort scores rank and screen, but nothing is published on
                // one: the winner must first beat the baseline again under the
                // ordinary scorer (Issue #310).
                let confirm_started = clock.now();
                let confirmed =
                    confirm_ordinary(scorer, training_dir, incumbent, &creature, floor, cfg.dir)?;
                if scorer.without_cohort().is_some() {
                    confirm_ms = Some(clock.ms_since(confirm_started));
                }
                if confirmed {
                    if let Some(parent) = path.parent() {
                        std::fs::create_dir_all(parent)
                            .map_err(|e| format!("{}: {e}", parent.display()))?;
                    }
                    let json = creature_to_json(&creature).map_err(|e| e.to_string())?;
                    std::fs::write(path, json).map_err(|e| format!("best.json: {e}"))?;
                    Some(winner)
                } else {
                    None
                }
            }
            None => Some(winner),
        }
    } else {
        None
    };

    Ok(FullOutcome {
        incumbent_score: baseline.score,
        incumbent_error: baseline.error,
        individuals,
        bundles,
        groups,
        sample_false_positives,
        winner,
        full_ms,
        confirm_ms,
        skipped_bundles,
        dropped_individuals,
        dropped_bundles,
        capped_plans: plans.dropped,
    })
}

/// Ordinary full verification of a winner scored in cohort mode (Issue #310).
///
/// Returns `true` when `scorer` is not in cohort mode (its full score already
/// is the ordinary one). Otherwise the incumbent and the winner are scored
/// together, paired in one call, by the ordinary scorer, and the winner is
/// confirmed only if it still beats the incumbent by more than `floor`.
/// A refused winner is logged and never published.
fn confirm_ordinary(
    scorer: &dyn DirectoryScorer,
    training_dir: &Path,
    incumbent: &CreatureExport,
    winner: &CreatureExport,
    floor: f64,
    cohort_dir: &Path,
) -> Result<bool, String> {
    let Some(ordinary) = scorer.without_cohort() else {
        return Ok(true);
    };
    let dir = cohort_dir.join("confirm");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    write_creature(&dir, "baseline", incumbent)?;
    write_creature(&dir, "winner", winner)?;
    let results = ordinary
        .score_directory(&dir, training_dir, ScorerMode::Full)
        .map_err(|e| e.to_string())?;
    crate::scorer::check_finite(&results).map_err(|e| e.to_string())?;
    let baseline = results
        .get("baseline")
        .ok_or("confirm: ordinary scorer returned no `baseline` entry")?;
    let scored = results
        .get("winner")
        .ok_or("confirm: ordinary scorer returned no `winner` entry")?;
    let delta = scored.score - baseline.score;
    if delta.partial_cmp(&floor) == Some(std::cmp::Ordering::Greater) {
        crate::log::detail(&format!(
            "ordinary full verification confirmed the cohort winner (delta {delta:.6})"
        ));
        Ok(true)
    } else {
        crate::log::warn(&format!(
            "ordinary full verification refused the cohort winner (delta {delta:.6} <= {floor}); not published"
        ));
        Ok(false)
    }
}

fn local_winner(
    candidate: &FullCandidate,
    creature: &CreatureExport,
    min_improvement: f64,
) -> Result<Option<LocalWinner>, String> {
    if candidate.delta.partial_cmp(&min_improvement) != Some(std::cmp::Ordering::Greater) {
        return Ok(None);
    }
    let json = creature_to_json(creature).map_err(|e| e.to_string())?;
    Ok(Some(LocalWinner {
        checksum: sha256_hex(json.as_bytes()),
        candidate: candidate.clone(),
        creature: creature.clone(),
    }))
}

/// One cohort entry before it is written and scored.
enum Entry<'a> {
    /// A sampled winner scored on its own.
    Individual(&'a SampledWinner),
    /// A UUID plan applied in order from the incumbent.
    Bundle(Vec<String>),
    /// A neighbourhood rebuilt as one group cut (Issue #108).
    Group(Vec<String>),
}

/// Whether `kind` is a cohort entry the scorer judged **on its own**.
///
/// One test for "is this an individual verdict?", so the false-positive list
/// and the `individuals` series can never disagree about a synapse candidate
/// (Issue #138): an edge cut is one visit scored alone, exactly as a neuron cut
/// is, and only the label differs.
fn is_solo(kind: &str) -> bool {
    matches!(kind, "individual" | "synapse")
}

fn write_creature(dir: &Path, stem: &str, creature: &CreatureExport) -> Result<(), String> {
    let json = creature_to_json(creature).map_err(|e| format!("{stem}: {e}"))?;
    std::fs::write(dir.join(format!("{stem}.json")), json).map_err(|e| format!("{stem}: {e}"))
}

fn full_candidate(
    stem: String,
    kind: &'static str,
    uuids: Vec<String>,
    creature: &CreatureExport,
    result: &ScoreResult,
    incumbent_score: f64,
) -> FullCandidate {
    FullCandidate {
        stem,
        kind,
        uuids,
        score: result.score,
        error: result.error,
        complexity_penalty: result.complexity_penalty,
        after: StructureSnapshot::of(creature),
        delta: result.score - incumbent_score,
    }
}

/// Build a [`SampledWinner`] for tests from an already-valid candidate.
pub fn sampled(
    candidate: SweepCandidate,
    sample_score: f64,
    sample_baseline: f64,
) -> SampledWinner {
    SampledWinner {
        delta: sample_score - sample_baseline,
        score: sample_score,
        baseline_score: sample_baseline,
        candidate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::baseline::fake::ScriptedScorer;
    use crate::clock::SystemClock;
    use crate::fixtures::{creature, neuron, synapse};
    use crate::incumbent::validate_creature;
    use crate::stats::{ActivationStats, NeuronStats, STATS_FORMAT_VERSION, SampleSpec};
    use crate::sweep::Sweep;
    use std::collections::BTreeMap;

    fn three_hidden() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("IDENTITY")),
                neuron("hidden", "h2", 0.0, Some("IDENTITY")),
                neuron("hidden", "h3", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h2", 1.0),
                synapse("input-0", "h3", 1.0),
                synapse("h1", "output-0", 1.0),
                synapse("h2", "output-0", 1.0),
                synapse("h3", "output-0", 1.0),
            ],
        )
    }

    fn stats_for(creature: &CreatureExport) -> ActivationStats {
        ActivationStats {
            format_version: STATS_FORMAT_VERSION,
            creature_checksum: "t".into(),
            corpus_identity: "c".into(),
            record_count: 1,
            corpus_record_count: 1,
            sample: SampleSpec::full(),
            stopped_early: false,
            scan_ms: 0,
            from_cache: false,
            inputs: Vec::new(),
            probes: Vec::new(),
            neurons: creature
                .neurons
                .iter()
                .enumerate()
                .filter(|(_, n)| n.neuron_type == "hidden")
                .map(|(i, n)| NeuronStats {
                    uuid: n.uuid.clone(),
                    neuron_index: i,
                    count: 1,
                    mean: 0.0,
                    variance: 0.0,
                    std_dev: 0.0,
                    mean_abs: 0.0,
                    min: 0.0,
                    max: 0.0,
                })
                .collect(),
        }
    }

    fn candidates(incumbent: &CreatureExport, stats: &ActivationStats) -> Vec<SweepCandidate> {
        let mut sweep = Sweep::new(incumbent, 1);
        // Promotion is judged per candidate, whatever built it. These fixtures
        // are about the full-scoring ladder, so they walk the neuron half of
        // the permutation and leave the synapse half (#135) to the sweep's own
        // tests — the sweep still visits it, this helper simply does not.
        sweep.retain_neuron_visits();
        let (batch, skips) = sweep.fill_batch(incumbent, stats, 8);
        assert!(skips.is_empty(), "{skips:?}");
        batch
    }

    fn winners_from(batch: Vec<SweepCandidate>, sample_scores: &[f64]) -> Vec<SampledWinner> {
        batch
            .into_iter()
            .zip(sample_scores)
            .map(|(c, s)| sampled(c, *s, 0.50))
            .collect()
    }

    #[test]
    fn sample_false_positive_is_rejected_by_full_scoring() {
        let incumbent = three_hidden();
        validate_creature(&incumbent).unwrap();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        let one = vec![sampled(batch.into_iter().next().unwrap(), 0.90, 0.50)];
        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("best.json");
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("i000".into(), 0.40);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &one,
            FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
        )
        .unwrap();
        assert!(out.winner.is_none());
        assert_eq!(out.sample_false_positives.len(), 1);
        assert!(!best.exists(), "sample win must not write best.json");
    }

    /// A scorer in cohort mode: the cohort pass scores the cohort entry
    /// `i000` at `cohort_score`, and the ordinary scorer it hands back scores
    /// the confirmation's `winner` entry at `ordinary_score`.
    struct CohortStub {
        cohort_score: f64,
        ordinary_score: f64,
        ordinary: bool,
        calls: std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>,
        /// Per-creature delay spent on `clock` (Issue #214); with a clock the
        /// confirmation's `confirm_ms` is this delay times the two creatures
        /// it scores.
        delay_per_creature: std::time::Duration,
        clock: Option<crate::clock::ManualClock>,
    }

    impl DirectoryScorer for CohortStub {
        fn score_directory(
            &self,
            creature_dir: &Path,
            training_dir: &Path,
            mode: ScorerMode,
        ) -> Result<BTreeMap<String, ScoreResult>, crate::scorer::ScorerError> {
            self.calls
                .lock()
                .unwrap()
                .push(if self.ordinary { "ordinary" } else { "cohort" });
            let mut stem_scores = BTreeMap::new();
            stem_scores.insert("baseline".into(), 0.50);
            stem_scores.insert("i000".into(), self.cohort_score);
            stem_scores.insert("winner".into(), self.ordinary_score);
            ScriptedScorer {
                stem_scores,
                delay_per_creature: self.delay_per_creature,
                clock: self.clock.clone(),
                ..ScriptedScorer::ok(0.50, 0.50)
            }
            .score_directory(creature_dir, training_dir, mode)
        }

        fn identity(&self) -> String {
            "cohort-stub".into()
        }

        fn without_cohort(&self) -> Option<Box<dyn DirectoryScorer>> {
            if self.ordinary {
                return None;
            }
            Some(Box::new(CohortStub {
                ordinary: true,
                calls: self.calls.clone(),
                cohort_score: self.cohort_score,
                ordinary_score: self.ordinary_score,
                delay_per_creature: self.delay_per_creature,
                clock: self.clock.clone(),
            }))
        }
    }

    fn publish_with_cohort_stub(
        cohort_score: f64,
        ordinary_score: f64,
    ) -> (Option<LocalWinner>, bool, Vec<&'static str>) {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        let one = vec![sampled(batch.into_iter().next().unwrap(), 0.90, 0.50)];
        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("best.json");
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let scorer = CohortStub {
            cohort_score,
            ordinary_score,
            ordinary: false,
            calls: calls.clone(),
            delay_per_creature: std::time::Duration::ZERO,
            clock: None,
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &one,
            FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
        )
        .unwrap();
        let calls = calls.lock().unwrap().clone();
        (out.winner, best.exists(), calls)
    }

    /// Issue #310: a win scored only in cohort mode is not published without
    /// the ordinary full verification.
    #[test]
    fn a_cohort_win_the_ordinary_scorer_refuses_is_not_published() {
        let (winner, published, calls) = publish_with_cohort_stub(0.80, 0.50);
        assert!(winner.is_none(), "the ordinary check refused the win");
        assert!(!published, "a refused cohort win must not write best.json");
        assert_eq!(calls, vec!["cohort", "ordinary"]);
    }

    /// The confirmation is a scorer call of its own, so its time is reported
    /// for the run's deadline arithmetic (Issue #310); an ordinary scorer has
    /// none to report. The value is the charged time of the ordinary call:
    /// two creatures at the scorer's per-creature delay, so a stub that
    /// reports a constant cannot pass this test.
    #[test]
    fn the_confirmation_time_is_reported_only_when_one_ran() {
        let run = |ordinary: bool| {
            let incumbent = three_hidden();
            let stats = stats_for(&incumbent);
            let batch = candidates(&incumbent, &stats);
            let one = vec![sampled(batch.into_iter().next().unwrap(), 0.90, 0.50)];
            let tmp = tempfile::tempdir().unwrap();
            let best = tmp.path().join("best.json");
            let clock = crate::clock::ManualClock::new();
            let scorer = CohortStub {
                cohort_score: 0.80,
                ordinary_score: 0.79,
                ordinary,
                calls: Default::default(),
                delay_per_creature: std::time::Duration::from_millis(7),
                clock: Some(clock.clone()),
            };
            let out = evaluate_full(
                &clock,
                &scorer,
                tmp.path(),
                &incumbent,
                &stats,
                &one,
                FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
            )
            .unwrap();
            out.confirm_ms
        };
        assert_eq!(
            run(false),
            Some(14),
            "the confirmation scores two creatures, so its time is two \
             per-creature delays"
        );
        assert!(run(true).is_none(), "ordinary mode does not confirm");
    }

    #[test]
    fn a_cohort_win_the_ordinary_scorer_confirms_is_published() {
        let (winner, published, calls) = publish_with_cohort_stub(0.80, 0.79);
        assert!(winner.is_some());
        assert!(published, "a confirmed win writes best.json");
        assert_eq!(calls, vec!["cohort", "ordinary"]);
    }

    #[test]
    fn an_ordinary_scorer_publishes_with_no_second_verification() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        let one = vec![sampled(batch.into_iter().next().unwrap(), 0.90, 0.50)];
        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("best.json");
        let calls = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let scorer = CohortStub {
            cohort_score: 0.80,
            ordinary_score: 0.0,
            ordinary: true,
            calls: calls.clone(),
            delay_per_creature: std::time::Duration::ZERO,
            clock: None,
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &one,
            FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
        )
        .unwrap();
        assert!(out.winner.is_some());
        assert!(best.exists());
        assert_eq!(calls.lock().unwrap().len(), 1);
    }

    /// Issue #138: a candidate that removes **one synapse and no hidden
    /// neuron** is accepted on the full-corpus scorer alone. Nothing in the
    /// accept path asks for a hidden removal or a minimum growth-unit saving —
    /// only `min_improvement`, which the scorer comparison already applies.
    ///
    /// The delta here is deliberately tiny: a lone edge is 0.1 growth units, so
    /// any incidental minimum-saving gate would silently discard exactly this
    /// win.
    #[test]
    fn a_pure_synapse_win_is_accepted_on_the_scorer_alone() {
        let incumbent = crate::fixtures::shortcut_edge_creature();
        validate_creature(&incumbent).unwrap();
        let stats = stats_for(&incumbent);
        let cut = crate::sweep::synapse_key("a", "output-0");
        let mut sweep = Sweep::new(&incumbent, 1);
        sweep.prefer(std::slice::from_ref(&cut));
        let (batch, _) = sweep.fill_batch(&incumbent, &stats, 8);
        let candidate = batch
            .into_iter()
            .find(|c| c.uuid == cut)
            .expect("the shortcut edge must be proposed");
        assert_eq!(candidate.kind, CandidateKind::Synapse);
        let before = StructureSnapshot::of(&incumbent);
        let after = StructureSnapshot::of(&candidate.creature);
        assert_eq!(
            after.hidden_neurons, before.hidden_neurons,
            "the fixture must offer a cut that removes no neuron"
        );
        assert_eq!(after.synapses, before.synapses - 1);
        assert!((before.growth_units - after.growth_units - 0.1).abs() < 1e-9);

        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("best.json");
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        // Barely above the incumbent, and above `min_improvement`: a real
        // full-corpus improvement, and nothing more.
        stem_scores.insert("i000".into(), 0.50 + 1e-5);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &[sampled(candidate, 0.90, 0.50)],
            FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
        )
        .unwrap();

        assert!(
            out.sample_false_positives.is_empty(),
            "{:?}",
            out.sample_false_positives
        );
        let win = out.winner.expect("the full corpus accepts the edge cut");
        assert_eq!(win.candidate.kind, "synapse");
        assert_eq!(win.candidate.uuids, vec![cut]);
        assert_eq!(win.candidate.after.hidden_neurons, before.hidden_neurons);
        assert_eq!(win.candidate.after.synapses, before.synapses - 1);
        assert_eq!(out.individuals.len(), 1, "an edge cut is judged alone");
        assert!(best.exists(), "the accept publishes the winner");
    }

    /// A synapse candidate the full corpus does **not** confirm is a sample
    /// false positive, exactly as a neuron candidate is (Issue #138).
    #[test]
    fn a_synapse_candidate_the_full_corpus_refuses_is_a_sample_false_positive() {
        let incumbent = crate::fixtures::shortcut_edge_creature();
        let stats = stats_for(&incumbent);
        let cut = crate::sweep::synapse_key("a", "output-0");
        let mut sweep = Sweep::new(&incumbent, 1);
        sweep.prefer(std::slice::from_ref(&cut));
        let (batch, _) = sweep.fill_batch(&incumbent, &stats, 8);
        let candidate = batch.into_iter().find(|c| c.uuid == cut).unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("i000".into(), 0.40);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &[sampled(candidate, 0.90, 0.50)],
            FullConfig::new(1e-6, &tmp.path().join("full"), None),
        )
        .unwrap();
        assert!(out.winner.is_none());
        assert_eq!(out.sample_false_positives, vec![cut]);
    }

    /// `input-0 → g1 → g2 → output-0`, beside a lone `h1 → output-0`.
    fn chain_creature() -> CreatureExport {
        creature(
            1,
            1,
            vec![
                neuron("hidden", "g1", 0.0, Some("TANH")),
                neuron("hidden", "g2", 0.0, Some("TANH")),
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "g1", 1.0),
                synapse("g1", "g2", 1.0),
                synapse("g2", "output-0", 0.01),
                synapse("input-0", "h1", 1.0),
                synapse("h1", "output-0", 1.0),
            ],
        )
    }

    #[test]
    fn a_group_candidate_wins_as_a_group_and_names_every_neuron_it_cut() {
        // Issue #108: the chain is only removable as a unit, so the winner must
        // record both members rather than crediting the one it was keyed on.
        let incumbent = chain_creature();
        let stats = stats_for(&incumbent);
        let batch = crate::neighbourhood::group_batch(
            &incumbent,
            &stats,
            crate::neighbourhood::NeighbourhoodConfig::default(),
            &HashSet::new(),
        );
        let group = batch
            .candidates
            .into_iter()
            .find(|c| c.candidate.members == vec!["g1".to_string(), "g2".to_string()])
            .expect("the chain must be proposed")
            .candidate;
        let sampled_winners = vec![sampled(group, 0.90, 0.50)];
        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("best.json");
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("i000".into(), 0.80);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &sampled_winners,
            FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
        )
        .unwrap();
        assert!(out.individuals.is_empty(), "{:?}", out.individuals);
        assert_eq!(out.groups.len(), 1);
        assert_eq!(out.entries(), 1);
        // A group's delta is never attributed to one of its members.
        assert!(
            out.sample_false_positives.is_empty(),
            "{:?}",
            out.sample_false_positives
        );
        let win = out.winner.expect("the group beats the incumbent");
        assert_eq!(win.candidate.kind, "group");
        assert_eq!(win.candidate.uuids, vec!["g1", "g2"]);
        assert!(win.candidate.delta > 0.0);
        assert!(best.exists(), "a full-corpus win writes best.json");
        validate_creature(&win.creature).unwrap();
    }

    #[test]
    fn a_group_winner_is_not_offered_as_a_bundle_member() {
        let incumbent = chain_creature();
        let stats = stats_for(&incumbent);
        let group = crate::neighbourhood::group_batch(
            &incumbent,
            &stats,
            crate::neighbourhood::NeighbourhoodConfig::default(),
            &HashSet::new(),
        )
        .candidates
        .remove(0)
        .candidate;
        let single = candidates(&incumbent, &stats)
            .into_iter()
            .find(|c| c.uuid == "h1")
            .expect("h1 proposes on its own");
        let winners = vec![sampled(group, 0.9, 0.5), sampled(single, 0.8, 0.5)];
        let members = members_of(&winners);
        assert_eq!(
            members.iter().map(|m| m.uuid.as_str()).collect::<Vec<_>>(),
            vec!["h1"],
            "a group's delta belongs to the whole neighbourhood"
        );
    }

    #[test]
    fn interacting_bundle_is_not_assumed_additive() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        assert!(batch.len() >= 2);
        let sampled = winners_from(batch.into_iter().take(2).collect(), &[0.70, 0.60]);
        let tmp = tempfile::tempdir().unwrap();
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("i000".into(), 0.70);
        stem_scores.insert("i001".into(), 0.60);
        stem_scores.insert("b000".into(), 0.40);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &sampled,
            FullConfig::new(1e-6, &tmp.path().join("full"), None),
        )
        .unwrap();
        assert_eq!(out.bundles.len(), 1);
        assert!(out.bundles[0].delta < 0.0);
        let win = out.winner.expect("an individual should win");
        assert_eq!(win.candidate.kind, "individual");
        assert!(win.candidate.delta > 0.0);
    }

    #[test]
    fn bundle_can_outperform_every_individual() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        let sampled = winners_from(batch.into_iter().take(2).collect(), &[0.52, 0.51]);
        let tmp = tempfile::tempdir().unwrap();
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("i000".into(), 0.52);
        stem_scores.insert("i001".into(), 0.51);
        stem_scores.insert("b000".into(), 0.80);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &sampled,
            FullConfig::new(1e-6, &tmp.path().join("full"), None),
        )
        .unwrap();
        let win = out.winner.expect("bundle should win");
        assert_eq!(win.candidate.kind, "bundle");
        assert_eq!(win.candidate.score, 0.80);
    }

    #[test]
    fn tiny_positive_full_delta_is_accepted_as_next_parent() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        let one = vec![sampled(batch.into_iter().next().unwrap(), 0.51, 0.50)];
        let tmp = tempfile::tempdir().unwrap();
        let best = tmp.path().join("out").join("best.json");
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        stem_scores.insert("i000".into(), 0.50 + 2e-6);
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &one,
            FullConfig::new(1e-6, &tmp.path().join("full"), Some(&best)),
        )
        .unwrap();
        let win = out.winner.expect("tiny win");
        assert!(win.candidate.delta > 1e-6);
        assert!(best.exists());
        assert_eq!(win.candidate.kind, "individual");
    }

    /// Issue #136: a confirmed synapse win replays like any other. The key
    /// names an edge rather than a neuron, so a neuron-only presence test would
    /// drop it before `propose` ever saw it — silently, which is the failure
    /// this asserts against.
    #[test]
    fn apply_available_replays_a_confirmed_synapse_win() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let key = crate::sweep::synapse_key("h1", "output-0");
        let (applied, creature) = apply_available(
            &incumbent,
            &stats,
            MergeIndex::empty(),
            std::slice::from_ref(&key),
        );
        assert_eq!(applied, vec![key.clone()]);
        assert!(
            !creature
                .synapses
                .iter()
                .any(|s| s.from_uuid == "h1" && s.to_uuid == "output-0"),
            "the edge the verdict named is the edge that went"
        );

        // Replayed a second time against the creature the first cut left, the
        // same key proposes nothing: the edge has gone, so it is skipped rather
        // than aborting the replay.
        let (again, _) = apply_available(
            &creature,
            &stats,
            MergeIndex::empty(),
            std::slice::from_ref(&key),
        );
        assert!(again.is_empty(), "a cut edge is not still present");
        assert_eq!(
            apply_bundle(&creature, &stats, MergeIndex::empty(), &[key]).unwrap_err(),
            "bundle: `synapse\u{1F}h1\u{1F}output-0` already gone after a prior step"
        );
    }

    #[test]
    fn apply_available_skips_unproposable_uuids() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let before = incumbent
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .count();
        let (applied, creature) = apply_available(
            &incumbent,
            &stats,
            MergeIndex::empty(),
            &["nope".into(), "h1".into()],
        );
        assert_eq!(applied, vec!["h1".to_string()]);
        let after = creature
            .neurons
            .iter()
            .filter(|n| n.neuron_type == "hidden")
            .count();
        assert!(after < before);
    }

    #[test]
    fn replay_plans_shrink_from_the_weakest_end() {
        let ids: Vec<String> = (0..10).map(|i| format!("h{i}")).collect();
        let plans = replay_plans(&ids);
        let lengths: Vec<usize> = plans.iter().map(Vec::len).collect();
        assert_eq!(lengths, vec![10, 9, 8, 5, 4]);
        for plan in &plans {
            assert_eq!(plan[0], "h0", "every plan keeps the strongest member");
        }
        assert!(
            plans[1].iter().all(|u| u != "h9"),
            "the first shrink drops the weakest: {:?}",
            plans[1]
        );
        assert!(replay_plans(&ids[..1]).is_empty());
    }

    #[test]
    fn a_replay_cohort_is_bounded() {
        let ids: Vec<String> = (0..40).map(|i| format!("h{i:02}")).collect();
        let plans = replay_plans(&ids);
        assert!(plans.len() <= MAX_REPLAY_PLANS, "{}", plans.len());
        assert_eq!(plans[0].len(), 40, "the combined plan is tried first");
        assert!(plans.len() > 1, "a combined miss must have somewhere to go");
    }

    /// Bundle members with alternating kinds, deltas descending by index.
    fn members(n: usize) -> Vec<BundleMember> {
        (0..n)
            .map(|i| BundleMember {
                uuid: format!("h{i:02}"),
                kind: if i % 2 == 0 {
                    CandidateKind::Identity
                } else {
                    CandidateKind::Ablation
                },
                delta: 1.0 - i as f64 / 100.0,
            })
            .collect()
    }

    #[test]
    fn thirty_eight_winners_produce_every_power_of_two_prefix_and_the_whole_set() {
        let plans = bundle_plans(&members(38));
        let lengths: HashSet<usize> = plans.plans.iter().map(Vec::len).collect();
        for n in [2usize, 4, 8, 16, 32, 38] {
            assert!(lengths.contains(&n), "missing a {n}-cut plan: {lengths:?}");
        }
        assert_eq!(plans.dropped, 0);
        assert!(plans.plans.len() <= MAX_BUNDLE_PLANS);
    }

    #[test]
    fn thirty_eight_winners_produce_two_complementary_disjoint_plans() {
        let plans = bundle_plans(&members(38));
        // Documented order: all-winners, then the two halves.
        assert_eq!(plans.plans[0].len(), 38);
        let a: HashSet<&String> = plans.plans[1].iter().collect();
        let b: HashSet<&String> = plans.plans[2].iter().collect();
        assert_eq!(a.len(), 19);
        assert_eq!(b.len(), 19);
        assert!(a.is_disjoint(&b), "the halves must not overlap");
        assert_eq!(a.union(&b).count(), 38, "their union must be every winner");
    }

    #[test]
    fn both_kinds_present_emit_an_identity_and_an_ablation_plan() {
        let plans = bundle_plans(&members(38));
        let identity: Vec<String> = members(38)
            .iter()
            .filter(|m| m.kind == CandidateKind::Identity)
            .map(|m| m.uuid.clone())
            .collect();
        assert!(
            plans.plans.iter().any(|p| {
                p.len() == identity.len()
                    && p.iter().collect::<HashSet<_>>() == identity.iter().collect::<HashSet<_>>()
            }),
            "no all-identity plan: {:?}",
            plans.plans
        );
    }

    #[test]
    fn one_kind_only_emits_no_duplicate_of_the_all_winners_plan() {
        let single: Vec<BundleMember> = members(10)
            .into_iter()
            .map(|m| BundleMember {
                kind: CandidateKind::Ablation,
                ..m
            })
            .collect();
        let plans = bundle_plans(&single);
        let all = plans.plans.iter().filter(|p| p.len() == 10).count();
        assert_eq!(
            all, 1,
            "the all-winners plan appears once: {:?}",
            plans.plans
        );
    }

    /// Issue #138: a batch of confirmed edge cuts bundles like any other kind.
    #[test]
    fn confirmed_synapse_wins_are_bundled_as_a_per_kind_plan() {
        let synapse_keys: Vec<String> = (0..3)
            .map(|i| crate::sweep::synapse_key(&format!("h{i}"), "output-0"))
            .collect();
        let mut members: Vec<BundleMember> = synapse_keys
            .iter()
            .enumerate()
            .map(|(i, uuid)| BundleMember {
                uuid: uuid.clone(),
                kind: CandidateKind::Synapse,
                delta: 0.9 - i as f64 / 100.0,
            })
            .collect();
        // Two neuron cuts beside them, so the all-winners plan is not itself
        // the synapse plan: the per-kind plan has to be emitted on its own.
        members.push(BundleMember {
            uuid: "h_x".into(),
            kind: CandidateKind::Ablation,
            delta: 0.5,
        });
        members.push(BundleMember {
            uuid: "h_y".into(),
            kind: CandidateKind::Ablation,
            delta: 0.4,
        });

        let plans = bundle_plans(&members);
        let expected: HashSet<&String> = synapse_keys.iter().collect();
        assert!(
            plans
                .plans
                .iter()
                .any(|p| p.iter().collect::<HashSet<&String>>() == expected),
            "no all-synapse plan: {:?}",
            plans.plans
        );
    }

    /// A lone confirmed edge cut is not a bundle, exactly as a lone neuron cut
    /// is not: a per-kind plan needs at least two members (Issue #138).
    #[test]
    fn one_synapse_winner_emits_no_per_kind_plan() {
        let members = vec![
            BundleMember {
                uuid: crate::sweep::synapse_key("h0", "output-0"),
                kind: CandidateKind::Synapse,
                delta: 0.9,
            },
            BundleMember {
                uuid: "h_x".into(),
                kind: CandidateKind::Ablation,
                delta: 0.5,
            },
        ];
        let plans = bundle_plans(&members);
        assert_eq!(plans.plans.len(), 1, "{:?}", plans.plans);
        assert_eq!(plans.plans[0].len(), 2, "only the all-winners pair");
    }

    #[test]
    fn two_winners_still_produce_exactly_one_plan() {
        let plans = bundle_plans(&members(2));
        assert_eq!(plans.plans.len(), 1);
        assert_eq!(plans.plans[0].len(), 2);
        assert_eq!(plans.primary, 1);
        assert_eq!(bundle_plans(&members(1)).plans.len(), 0);
        assert_eq!(bundle_plans(&[]).plans.len(), 0);
    }

    #[test]
    fn the_plan_cap_bounds_the_cohort_and_says_what_it_dropped() {
        let plans = bundle_plans(&members(4096));
        assert_eq!(plans.plans.len(), MAX_BUNDLE_PLANS);
        assert!(plans.dropped > 0, "a dropped count is the audit trail");
    }

    #[test]
    fn plans_are_deduplicated_and_deterministic() {
        let first = bundle_plans(&members(20));
        let mut shuffled = members(20);
        shuffled.reverse();
        assert_eq!(first, bundle_plans(&shuffled), "ranking, not input order");
        let keys: HashSet<String> = first.plans.iter().map(|p| p.join("\0")).collect();
        assert_eq!(keys.len(), first.plans.len(), "no duplicate plans");
    }

    /// Winners whose kinds and deltas are known, for cohort-shape assertions.
    fn many_winners(n: usize) -> (CreatureExport, ActivationStats, Vec<SampledWinner>) {
        let uuids: Vec<String> = (0..n).map(|i| format!("h{i:02}")).collect();
        let mut neurons: Vec<_> = uuids
            .iter()
            .map(|u| neuron("hidden", u, 0.0, Some("IDENTITY")))
            .collect();
        neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
        let mut synapses = Vec::new();
        for u in &uuids {
            synapses.push(synapse("input-0", u, 1.0));
            synapses.push(synapse(u, "output-0", 1.0));
        }
        let incumbent = creature(1, 1, neurons, synapses);
        validate_creature(&incumbent).unwrap();
        let stats = stats_for(&incumbent);
        let mut sweep = Sweep::new(&incumbent, 1);
        // `n` **neuron** winners, as before (#135) — see `candidates` above.
        sweep.retain_neuron_visits();
        let (batch, _) = sweep.fill_batch(&incumbent, &stats, n);
        let winners = batch
            .into_iter()
            .enumerate()
            .map(|(i, c)| sampled(c, 0.60 - i as f64 / 1000.0, 0.50))
            .collect();
        (incumbent, stats, winners)
    }

    /// The exact shape of the fleet log in Issue #45: 38 screened winners and
    /// the `--max-full 8` GRQ used to pass.
    #[test]
    fn a_cap_on_individual_scoring_never_shrinks_bundle_membership() {
        let (incumbent, stats, winners) = many_winners(38);
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("full");
        let scorer = ScriptedScorer::ok(0.50, 0.50);
        let out = evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            &incumbent,
            &stats,
            &winners,
            FullConfig {
                max_individuals: Some(8),
                ..FullConfig::new(1e-6, &dir, None)
            },
        )
        .unwrap();
        assert_eq!(out.individuals.len(), 8, "the cap applies to individuals");
        assert!(
            out.bundles.iter().any(|b| b.uuids.len() == 38),
            "bundles must still see every winner: {:?}",
            out.bundles
                .iter()
                .map(|b| b.uuids.len())
                .collect::<Vec<_>>()
        );
        // The kept individuals are the strongest sample deltas.
        let kept: HashSet<&String> = out.individuals.iter().flat_map(|c| &c.uuids).collect();
        let mut ranked = winners.clone();
        ranked.sort_by(|a, b| {
            b.delta
                .partial_cmp(&a.delta)
                .unwrap()
                .then_with(|| a.candidate.uuid.cmp(&b.candidate.uuid))
        });
        for w in ranked.iter().take(8) {
            assert!(kept.contains(&w.candidate.uuid), "{kept:?}");
        }
    }

    /// Equal sample deltas must break the same way on every host, or two hosts
    /// under one cap score different individuals from the same screen.
    #[test]
    fn a_cap_on_equal_deltas_is_deterministic() {
        let (incumbent, stats, winners) = many_winners(8);
        let flat: Vec<SampledWinner> = winners
            .into_iter()
            .map(|w| SampledWinner { delta: 0.1, ..w })
            .collect();
        let tmp = tempfile::tempdir().unwrap();
        let kept = |dir: &str| -> Vec<String> {
            let out = evaluate_full(
                &SystemClock,
                &ScriptedScorer::ok(0.50, 0.50),
                tmp.path(),
                &incumbent,
                &stats,
                &flat,
                FullConfig {
                    max_individuals: Some(3),
                    ..FullConfig::new(1e-6, &tmp.path().join(dir), None)
                },
            )
            .unwrap();
            out.individuals
                .iter()
                .filter_map(|c| c.uuids.first().cloned())
                .collect()
        };
        let mut expected: Vec<String> = flat.iter().map(|w| w.candidate.uuid.clone()).collect();
        expected.sort();
        expected.truncate(3);
        assert_eq!(kept("a"), expected, "ties break on uuid");
        assert_eq!(kept("b"), kept("c"), "and repeat");
    }

    #[test]
    fn no_cap_full_scores_every_winner_individually() {
        let (incumbent, stats, winners) = many_winners(12);
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("full");
        let out = evaluate_full(
            &SystemClock,
            &ScriptedScorer::ok(0.50, 0.50),
            tmp.path(),
            &incumbent,
            &stats,
            &winners,
            FullConfig::new(1e-6, &dir, None),
        )
        .unwrap();
        assert_eq!(out.individuals.len(), 12);
        assert_eq!(out.dropped(), 0);
    }

    #[test]
    fn carried_winners_join_bundles_without_being_scored_individually() {
        let (incumbent, stats, winners) = many_winners(12);
        let (fresh, carried) = winners.split_at(4);
        let pool: Vec<BundleMember> = members_of(carried);
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("full");
        let out = evaluate_full(
            &SystemClock,
            &ScriptedScorer::ok(0.50, 0.50),
            tmp.path(),
            &incumbent,
            &stats,
            fresh,
            FullConfig {
                pool: &pool,
                ..FullConfig::new(1e-6, &dir, None)
            },
        )
        .unwrap();
        assert_eq!(out.individuals.len(), 4, "only this batch's winners");
        assert!(
            out.bundles.iter().any(|b| b.uuids.len() == 12),
            "the pool joins bundle membership"
        );
    }

    #[test]
    fn a_tight_budget_keeps_the_distinct_plans_and_drops_nested_prefixes() {
        let (incumbent, stats, winners) = many_winners(12);
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("full");
        let untrimmed = evaluate_full(
            &SystemClock,
            &ScriptedScorer::ok(0.50, 0.50),
            tmp.path(),
            &incumbent,
            &stats,
            &winners,
            FullConfig::new(1e-6, &dir, None),
        )
        .unwrap();
        assert!(untrimmed.entries() > 6);

        let dir = tmp.path().join("trimmed");
        let out = evaluate_full(
            &SystemClock,
            &ScriptedScorer::ok(0.50, 0.50),
            tmp.path(),
            &incumbent,
            &stats,
            &winners,
            FullConfig {
                max_entries: Some(6),
                ..FullConfig::new(1e-6, &dir, None)
            },
        )
        .unwrap();
        assert!(out.entries() <= 6, "{}", out.entries());
        assert_eq!(
            out.entries() + out.dropped(),
            untrimmed.entries(),
            "every dropped entry is counted"
        );
        assert!(out.dropped_individuals > 0);
        assert!(
            out.bundles.iter().any(|b| b.uuids.len() == 12),
            "the all-winners plan survives a trim: {:?}",
            out.bundles
                .iter()
                .map(|b| b.uuids.len())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            out.bundles.iter().filter(|b| b.uuids.len() == 6).count(),
            2,
            "so do the disjoint halves"
        );
    }

    #[test]
    fn a_stale_plan_is_counted_rather_than_discarded() {
        let incumbent = three_hidden();
        let stats = stats_for(&incumbent);
        let batch = candidates(&incumbent, &stats);
        let one = vec![sampled(batch.into_iter().next().unwrap(), 0.60, 0.50)];
        let tmp = tempfile::tempdir().unwrap();
        let gone = vec!["h1".to_string(), "not-a-neuron".to_string()];
        let out = evaluate_full(
            &SystemClock,
            &ScriptedScorer::ok(0.50, 0.50),
            tmp.path(),
            &incumbent,
            &stats,
            &one,
            FullConfig {
                extra_plans: std::slice::from_ref(&gone),
                ..FullConfig::new(1e-6, &tmp.path().join("full"), None)
            },
        )
        .unwrap();
        assert_eq!(out.skipped_bundles, 1);
        assert!(out.bundles.is_empty());
    }

    // ---------------------------------------------------------------------
    // Ranked single-synapse edges (Issue #308)
    // ---------------------------------------------------------------------

    /// `h1`, `h2`, `h3` (TANH) feed `d` (TANH), each with an observed range of 1.0.
    ///
    /// Every `hN → d` edge is untyped, weighs 0.5 and leaves `d` a fan of two,
    /// so each is a ranked edge.
    fn ranked_incumbent() -> (CreatureExport, ActivationStats) {
        let incumbent = creature(
            1,
            1,
            vec![
                neuron("hidden", "h1", 0.0, Some("TANH")),
                neuron("hidden", "h2", 0.0, Some("TANH")),
                neuron("hidden", "h3", 0.0, Some("TANH")),
                neuron("hidden", "d", 0.0, Some("TANH")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-0", "h2", 1.0),
                synapse("input-0", "h3", 1.0),
                synapse("h1", "d", 0.5),
                synapse("h2", "d", 0.5),
                synapse("h3", "d", 0.5),
                synapse("d", "output-0", 1.0),
            ],
        );
        validate_creature(&incumbent).unwrap();
        let mut stats = stats_for(&incumbent);
        for n in &mut stats.neurons {
            n.min = -0.5;
            n.max = 0.5;
        }
        (incumbent, stats)
    }

    /// The candidates the sweep builds for `visits`, in that order.
    fn built(
        incumbent: &CreatureExport,
        stats: &ActivationStats,
        visits: &[String],
    ) -> Vec<SweepCandidate> {
        visits
            .iter()
            .map(|v| {
                // One sweep per visit: a ranked edge is a batch of one.
                let mut sweep = Sweep::new(incumbent, 1);
                sweep.prefer(std::slice::from_ref(v));
                let (mut batch, skips) = sweep.fill_batch_ranked_alone(
                    incumbent,
                    stats,
                    crate::signature::MergeIndex::empty(),
                    1,
                    &std::collections::HashSet::new(),
                );
                assert!(skips.is_empty(), "{skips:?}");
                assert_eq!(batch.len(), 1, "`{v}` was not proposed");
                assert_eq!(&batch[0].uuid, v);
                batch.remove(0)
            })
            .collect()
    }

    fn ranked_edge() -> (CreatureExport, ActivationStats, SweepCandidate) {
        let (incumbent, stats) = ranked_incumbent();
        let key = crate::sweep::synapse_key("h1", "d");
        let candidate = built(&incumbent, &stats, &[key]).remove(0);
        assert_eq!(candidate.kind, CandidateKind::Synapse);
        assert_eq!(candidate.range_product, Some(0.5));
        (incumbent, stats, candidate)
    }

    /// Full-score `winners` with the scripted per-stem scores; baseline is 0.5.
    fn full_with(
        incumbent: &CreatureExport,
        stats: &ActivationStats,
        winners: &[SampledWinner],
        scores: &[(&str, f64)],
        pool: &[BundleMember],
    ) -> FullOutcome {
        let tmp = tempfile::tempdir().unwrap();
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".into(), 0.50);
        for (stem, score) in scores {
            stem_scores.insert((*stem).to_string(), *score);
        }
        let scorer = ScriptedScorer {
            stem_scores,
            ..ScriptedScorer::ok(0.50, 0.50)
        };
        let full_dir = tmp.path().join("full");
        let mut cfg = FullConfig::new(1e-6, &full_dir, None);
        cfg.pool = pool;
        evaluate_full(
            &SystemClock,
            &scorer,
            tmp.path(),
            incumbent,
            stats,
            winners,
            cfg,
        )
        .unwrap()
    }

    #[test]
    fn a_ranked_edge_is_accepted_on_a_one_synapse_gain_below_min_improvement() {
        let (incumbent, stats, candidate) = ranked_edge();
        let out = full_with(
            &incumbent,
            &stats,
            &[sampled(candidate, 0.499, 0.50)],
            &[("i000", 0.50 + 1e-8)],
            &[],
        );
        let win = out.winner.expect("a strictly higher score accepts it");
        assert_eq!(win.candidate.kind, "synapse");
        assert!(win.candidate.delta > 0.0 && win.candidate.delta < 1e-6);
        assert!(out.sample_false_positives.is_empty());
    }

    #[test]
    fn the_same_gain_on_an_unranked_candidate_is_not_accepted() {
        let (incumbent, stats, mut candidate) = ranked_edge();
        candidate.range_product = None;
        let out = full_with(
            &incumbent,
            &stats,
            &[sampled(candidate, 0.51, 0.50)],
            &[("i000", 0.50 + 1e-8)],
            &[],
        );
        assert!(out.winner.is_none(), "min_improvement still gates it");
        assert_eq!(out.sample_false_positives.len(), 1);
    }

    #[test]
    fn a_ranked_edge_at_no_gain_or_a_loss_is_not_accepted() {
        for score in [0.50, 0.50 - 1e-9] {
            let (incumbent, stats, candidate) = ranked_edge();
            let out = full_with(
                &incumbent,
                &stats,
                &[sampled(candidate, 0.50, 0.50)],
                &[("i000", score)],
                &[],
            );
            assert!(out.winner.is_none(), "score {score}");
            assert_eq!(out.sample_false_positives.len(), 1, "score {score}");
        }
    }

    #[test]
    fn winners_that_are_all_ranked_edges_build_no_bundle_even_with_a_pool() {
        let (incumbent, stats) = ranked_incumbent();
        let keys: Vec<String> = ["h1", "h2"]
            .iter()
            .map(|f| crate::sweep::synapse_key(f, "d"))
            .collect();
        let winners: Vec<SampledWinner> = built(&incumbent, &stats, &keys)
            .into_iter()
            .map(|c| sampled(c, 0.50, 0.50))
            .collect();
        assert!(winners.iter().all(|w| w.candidate.range_product.is_some()));
        let pool = [
            BundleMember {
                uuid: "h3".into(),
                kind: CandidateKind::Ablation,
                delta: 0.1,
            },
            BundleMember {
                uuid: crate::sweep::synapse_key("h3", "d"),
                kind: CandidateKind::Synapse,
                delta: 0.1,
            },
        ];
        let out = full_with(&incumbent, &stats, &winners, &[("i000", 0.50)], &pool);
        assert_eq!(out.individuals.len(), 2, "each edge is scored on its own");
        assert!(out.bundles.is_empty(), "{:?}", out.bundles);
        assert_eq!(out.capped_plans, 0);
    }

    #[test]
    fn a_ranked_edge_in_a_mixed_cohort_is_in_no_bundle() {
        let (incumbent, stats) = ranked_incumbent();
        let edge = crate::sweep::synapse_key("h1", "d");
        let visits = vec![edge.clone(), "h2".to_string(), "h3".to_string()];
        let batch = built(&incumbent, &stats, &visits);
        assert!(batch[0].range_product.is_some());
        assert!(batch[1..].iter().all(|c| c.range_product.is_none()));
        let winners: Vec<SampledWinner> =
            batch.into_iter().map(|c| sampled(c, 0.51, 0.50)).collect();
        // A carried ranked edge must be left out of the pool's bundles too.
        let pool = [BundleMember {
            uuid: crate::sweep::synapse_key("h2", "d"),
            kind: CandidateKind::Synapse,
            delta: 0.1,
        }];
        let out = full_with(&incumbent, &stats, &winners, &[], &pool);
        assert!(!out.bundles.is_empty(), "the two neurons still bundle");
        for bundle in &out.bundles {
            assert!(
                bundle
                    .uuids
                    .iter()
                    .all(|u| { *u != edge && *u != crate::sweep::synapse_key("h2", "d") }),
                "{:?}",
                bundle.uuids
            );
        }
    }

    /// Issue #309: an unranked bare deletion (here a weight in the lost band, so
    /// no range product) is accepted only on its own paired full score, so it
    /// joins no bundle, and a bundle cannot carry it.
    #[test]
    fn an_unranked_bare_deletion_is_in_no_bundle_and_is_judged_on_its_own_delta() {
        let (mut incumbent, _) = ranked_incumbent();
        for s in &mut incumbent.synapses {
            if s.from_uuid == "h1" && s.to_uuid == "d" {
                s.weight = 2e-6;
            }
        }
        let at = incumbent
            .synapses
            .iter()
            .position(|s| s.from_uuid == "h1" && s.to_uuid == "d")
            .unwrap();
        incumbent
            .synapses
            .insert(at + 1, synapse("h1", "output-0", 1.0));
        validate_creature(&incumbent).unwrap();
        let mut stats = stats_for(&incumbent);
        for n in &mut stats.neurons {
            n.min = -0.5;
            n.max = 0.5;
        }
        let bare = crate::sweep::bare_deletion_key("h1", "d");
        let comp = crate::sweep::synapse_key("h1", "d");
        let visits = vec![bare.clone(), "h2".to_string(), "h3".to_string()];
        let batch = built(&incumbent, &stats, &visits);
        assert_eq!(batch[0].uuid, bare);
        assert!(batch[0].range_product.is_none(), "the pair is unranked");
        let winners: Vec<SampledWinner> = batch
            .into_iter()
            .enumerate()
            .map(|(i, c)| sampled(c, 0.60 - i as f64 / 100.0, 0.50))
            .collect();
        // The compensated sibling of the pair is an ordinary unranked member: it
        // may bundle, but never beside the bare key.
        let pool = [BundleMember {
            uuid: comp.clone(),
            kind: CandidateKind::Synapse,
            delta: 0.1,
        }];
        // No bundle scores above the baseline; the bare deletion gains 1e-5.
        let out = full_with(
            &incumbent,
            &stats,
            &winners,
            &[("i000", 0.50 + 1e-5)],
            &pool,
        );
        assert!(!out.bundles.is_empty(), "the two neurons still bundle");
        for bundle in &out.bundles {
            assert!(
                bundle.uuids.iter().all(|u| *u != bare),
                "{:?}",
                bundle.uuids
            );
        }
        let win = out.winner.expect("its own delta accepts it");
        assert_eq!(win.candidate.uuids, vec![bare]);
        assert_eq!(win.candidate.kind, "synapse");
    }

    /// Sixty-five winners, the first 24 distinct and the rest tied. Under a cap the
    /// individuals must be the uncapped run's prefix (Issue #335). Bundles and
    /// groups are built over every winner, so they must match under any cap, and
    /// the accepted winner must match too.
    #[test]
    fn a_capped_individual_list_is_the_prefix_of_the_full_ranking() {
        let (incumbent, stats, winners) = many_winners(65);
        let mixed: Vec<SampledWinner> = winners
            .into_iter()
            .enumerate()
            .map(|(i, w)| {
                if i < 24 {
                    w
                } else {
                    SampledWinner { delta: 0.1, ..w }
                }
            })
            .collect();
        assert!(
            mixed.len() >= crate::select::PARTIAL_MIN_LEN,
            "{}",
            mixed.len()
        );
        // A full score per stem, so the individuals differ and the winner rule
        // has something to choose between. `i000` is the top-ranked winner and
        // scores highest, so it is the accepted winner under every cap (the
        // smallest is 1); bundles score below it, with varied bits to compare.
        let mut stem_scores = BTreeMap::new();
        stem_scores.insert("baseline".to_string(), 0.50);
        for j in 0..120 {
            stem_scores.insert(format!("i{j:03}"), 0.50 + ((j * 7) % 13) as f64 / 100.0);
        }
        stem_scores.insert("i000".to_string(), 0.70);
        for j in 0..200 {
            stem_scores.insert(format!("b{j:03}"), 0.50 + ((j * 3) % 11) as f64 / 100.0);
        }
        let tmp = tempfile::tempdir().unwrap();
        let run = |max_individuals: Option<usize>, dir: &str| {
            let scorer = ScriptedScorer {
                stem_scores: stem_scores.clone(),
                ..ScriptedScorer::ok(0.50, 0.50)
            };
            let clock = crate::clock::ManualClock::new();
            evaluate_full(
                &clock,
                &scorer,
                tmp.path(),
                &incumbent,
                &stats,
                &mixed,
                FullConfig {
                    max_individuals,
                    ..FullConfig::new(1e-6, &tmp.path().join(dir), None)
                },
            )
            .unwrap()
        };
        let full = run(None, "full");
        assert!(!full.bundles.is_empty(), "no bundles to compare");
        let uncapped_winner = full.winner.as_ref().expect("the top winner is accepted");
        assert_eq!(uncapped_winner.candidate.stem, "i000");
        for k in [1usize, 3, 12] {
            let capped = run(Some(k), &format!("cap{k}"));
            assert_eq!(capped.individuals.len(), k, "k {k}");
            for (got, want) in capped.individuals.iter().zip(&full.individuals) {
                assert_eq!(got.stem, want.stem, "k {k}");
                assert_eq!(got.kind, want.kind, "k {k}");
                assert_eq!(got.uuids, want.uuids, "k {k}");
                assert_eq!(got.score.to_bits(), want.score.to_bits(), "k {k}");
                assert_eq!(got.delta.to_bits(), want.delta.to_bits(), "k {k}");
            }
            assert_eq!(capped.full_ms, full.full_ms, "k {k}");
            // Bundles and groups are built over every winner, whatever the cap.
            for (label, got, want) in [
                ("bundles", &capped.bundles, &full.bundles),
                ("groups", &capped.groups, &full.groups),
            ] {
                assert_eq!(got.len(), want.len(), "{label}, k {k}");
                for (g, w) in got.iter().zip(want) {
                    assert_eq!(g.stem, w.stem, "{label}, k {k}");
                    assert_eq!(g.kind, w.kind, "{label}, k {k}");
                    assert_eq!(g.uuids, w.uuids, "{label}, k {k}");
                    assert_eq!(g.score.to_bits(), w.score.to_bits(), "{label}, k {k}");
                    assert_eq!(g.delta.to_bits(), w.delta.to_bits(), "{label}, k {k}");
                }
            }
            // The accepted winner is compared whole, and it lies inside the prefix.
            assert!(
                capped
                    .individuals
                    .iter()
                    .any(|c| c.stem == uncapped_winner.candidate.stem),
                "k {k}: the uncapped winner is outside the prefix"
            );
            assert_eq!(capped.winner, full.winner, "k {k}");
        }
    }

    /// Equal sample deltas under a cap keep the smallest UUIDs, in UUID order
    /// (Issue #335). The expectation is sorted separately from the run.
    #[test]
    fn equal_deltas_under_a_cap_keep_the_smallest_uuids_in_order() {
        let (incumbent, stats, winners) = many_winners(65);
        let flat: Vec<SampledWinner> = winners
            .into_iter()
            .map(|w| SampledWinner { delta: 0.1, ..w })
            .collect();
        assert!(
            flat.len() >= crate::select::PARTIAL_MIN_LEN,
            "the partial path needs {} winners, got {}",
            crate::select::PARTIAL_MIN_LEN,
            flat.len()
        );
        let mut expected: Vec<String> = flat.iter().map(|w| w.candidate.uuid.clone()).collect();
        expected.sort();
        let tmp = tempfile::tempdir().unwrap();
        let out = evaluate_full(
            &SystemClock,
            &ScriptedScorer::ok(0.50, 0.50),
            tmp.path(),
            &incumbent,
            &stats,
            &flat,
            FullConfig {
                max_individuals: Some(3),
                ..FullConfig::new(1e-6, &tmp.path().join("cap"), None)
            },
        )
        .unwrap();
        let kept: Vec<String> = out
            .individuals
            .iter()
            .filter_map(|c| c.uuids.first().cloned())
            .collect();
        assert_eq!(kept, expected[..3].to_vec());
    }
}
