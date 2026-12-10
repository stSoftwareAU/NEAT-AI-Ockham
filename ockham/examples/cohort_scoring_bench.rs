//! Native cohort scoring against the ordinary directory path for pruning
//! batches (Issue #310).
//!
//! The recorded results and conclusion are in `docs/cohort-scoring-experiment.md`.
//!
//! Each (shape, seed) builds one real sweep batch and scores it three ways:
//!
//! * `ordinary` — the sampled screen and full-corpus promotion through
//!   `rust_scorer` in plain directory mode;
//! * `cohort` — the same two stages with `--cohort`, so a hostable batch is
//!   scored as one union network;
//! * `hybrid` — one cohort call ranks every candidate on the full corpus, and
//!   the top `--verify` positive candidates are confirmed by the **ordinary**
//!   paired full score.
//!
//! Every arm runs the real [`Sweep`], [`screen_batch`], [`evaluate_full`] and
//! [`ExternalScorer`]. There is no second scorer and no pruning logic here. The
//! two screen arms promote with a `best.json` path inside the benchmark's own
//! temporary directory, so a cohort win pays the same ordinary full
//! verification production demands before it publishes, and that cost is
//! charged to the cohort arm. Nothing leaves the temporary directory.
//! The fixtures are synthetic and public: every creature is built from
//! `neat_ai_ockham::fixtures`, and every corpus is generated in a temporary
//! directory.
//!
//! Timings are indicative only, because the host is shared. The deterministic
//! evidence is parity (screen deltas, ranks, winners, accepted identity) and the
//! counts of scorer calls and cohort notes.
//!
//! ```bash
//! cargo run --release -p neat_ai_ockham --example cohort_scoring_bench -- \
//!     --scorer /path/to/rust_scorer --seeds 3 --candidates 100 --records 20000
//! ```

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::exit;
use std::rc::Rc;
use std::str::FromStr;
use std::time::Instant;

use neat_ai_ockham::clock::SystemClock;
use neat_ai_ockham::corpus::write_bin_file;
use neat_ai_ockham::fixtures::{creature, neuron, synapse, typed_synapse};
use neat_ai_ockham::incumbent::{sha256_hex, validate_creature};
use neat_ai_ockham::promote::{FullCandidate, FullConfig, FullOutcome, evaluate_full};
use neat_ai_ockham::scorer::{
    COHORT_FLAG, CohortNote, DirectoryScorer, ExternalScorer, ScoreResult, ScoredDirectory,
    ScorerError, ScorerMode,
};
use neat_ai_ockham::screening::DEFAULT_SCREEN_REJECT_MARGIN;
use neat_ai_ockham::stats::{
    ActivationStats, DEFAULT_CHUNK_RECORDS, SampleSpec, compute_activation_stats,
};
use neat_ai_ockham::sweep::{SampledWinner, ScreenConfig, Sweep, SweepCandidate, screen_batch};
use neat_ai_ockham::{
    DEFAULT_MIN_IMPROVEMENT, DEFAULT_SCREEN_SAMPLE_RATE, DEFAULT_SCREEN_THRESHOLD, corpus_info,
};
use neat_core::training_data::TrainingDataConfig;
use neat_core::{CreatureExport, SynapseExport, creature_to_json};
use serde_json::{Value, json};

/// Salts that keep each shape's generator and the corpus on their own streams.
const SALT_LAYERED: u64 = 0x1A7E_5ED0_0000_0001;
const SALT_FOREST: u64 = 0x0F0E_57AB_0000_0002;
const SALT_CORPUS: u64 = 0xC0FF_EE00_0000_0003;

/// Magnitude of a dead-wood edge's weight (outgoing from a dead neuron).
const DEAD_WOOD_WEIGHT: f64 = 1e-4;

const USAGE: &str = "usage: cohort_scoring_bench --scorer <path> [--scorer-arg <arg>]... \
[--seeds N] [--candidates N] [--records N] [--sample-rate R] [--min-improvement X] \
[--verify N] [--shape layered|forest-if|mean-fallback]... [--out <path>]";

/// Deterministic 64-bit linear congruential generator.
struct Lcg(u64);

impl Lcg {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// Index in `0..n`.
    fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 33) as usize) % n
    }

    /// `magnitude` with a random sign.
    fn signed(&mut self, magnitude: f64) -> f64 {
        if self.next_u64() >> 63 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
}

/// A live edge weight: magnitude in `[0.1, 0.8]`, random sign.
fn weight(rng: &mut Lcg) -> f64 {
    let magnitude = rng.range(0.1, 0.8);
    rng.signed(magnitude)
}

/// A dead-wood edge weight: about `1e-4`, random sign.
fn dead_weight(rng: &mut Lcg) -> f64 {
    let magnitude = DEAD_WOOD_WEIGHT * rng.range(0.9, 1.1);
    rng.signed(magnitude)
}

/// A small random bias.
fn bias(rng: &mut Lcg) -> f64 {
    rng.range(-0.1, 0.1)
}

/// Wire `target` to up to `count` distinct sources drawn from `sources`.
///
/// An edge out of a dead-wood source gets a near-zero weight, so removing that
/// neuron is a cheap complexity win for the scorer to judge.
fn wire_fan_in(
    rng: &mut Lcg,
    sources: &[String],
    target: &str,
    count: usize,
    dead: &BTreeSet<String>,
    synapses: &mut Vec<SynapseExport>,
) {
    let picked: BTreeSet<usize> = (0..count).map(|_| rng.below(sources.len())).collect();
    for index in picked {
        let source = &sources[index];
        let w = if dead.contains(source) {
            dead_weight(rng)
        } else {
            weight(rng)
        };
        synapses.push(synapse(source, target, w));
    }
}

/// Fail loud on a fixture the sweep could never work on, then return it.
fn checked(creature: CreatureExport) -> CreatureExport {
    validate_creature(&creature).expect("benchmark creature must validate");
    let mut position: BTreeMap<String, usize> = (0..creature.input)
        .map(|i| (format!("input-{i}"), i))
        .collect();
    for (i, n) in creature.neurons.iter().enumerate() {
        position.insert(n.uuid.clone(), creature.input + i);
    }
    for s in &creature.synapses {
        let from = position[&s.from_uuid];
        let to = position[&s.to_uuid];
        assert!(
            from < to,
            "edge {} -> {} runs backwards",
            s.from_uuid,
            s.to_uuid
        );
    }
    creature
}

/// Layered dense-ish network: 32 inputs, two TANH layers of 96, two outputs.
///
/// Every fifth hidden neuron (counting across both layers) is dead wood. With
/// `mean` set, one MEAN neuron reads four layer-1 neurons and feeds `output-0`.
/// Every hidden neuron is given at least one outward edge so the fixture validates.
fn layered(seed: u64, mean: bool) -> CreatureExport {
    const INPUTS: usize = 32;
    const HIDDEN_PER_LAYER: usize = 96;
    const OUTPUTS: usize = 2;
    const FAN_IN: usize = 12;
    const OUTPUT_FAN_IN: usize = HIDDEN_PER_LAYER / 2;
    const DEAD_EVERY: usize = 5;

    let mut rng = Lcg::new(seed ^ SALT_LAYERED);
    let inputs: Vec<String> = (0..INPUTS).map(|i| format!("input-{i}")).collect();
    let layer1: Vec<String> = (0..HIDDEN_PER_LAYER).map(|i| format!("h1-{i}")).collect();
    let layer2: Vec<String> = (0..HIDDEN_PER_LAYER).map(|i| format!("h2-{i}")).collect();
    let outputs: Vec<String> = (0..OUTPUTS).map(|i| format!("output-{i}")).collect();
    let dead: BTreeSet<String> = layer1
        .iter()
        .chain(&layer2)
        .enumerate()
        .filter(|(i, _)| (i + 1) % DEAD_EVERY == 0)
        .map(|(_, uuid)| uuid.clone())
        .collect();

    let mut neurons = Vec::new();
    let mut synapses = Vec::new();
    for uuid in &layer1 {
        neurons.push(neuron("hidden", uuid, bias(&mut rng), Some("TANH")));
        wire_fan_in(&mut rng, &inputs, uuid, FAN_IN, &dead, &mut synapses);
    }
    for uuid in &layer2 {
        neurons.push(neuron("hidden", uuid, bias(&mut rng), Some("TANH")));
        wire_fan_in(&mut rng, &layer1, uuid, FAN_IN, &dead, &mut synapses);
    }
    if mean {
        // The scorer's cohort mode cannot host MEAN, so this shape charges the fallback.
        neurons.push(neuron("hidden", "mean-0", 0.0, Some("MEAN")));
        wire_fan_in(&mut rng, &layer1, "mean-0", 4, &dead, &mut synapses);
        synapses.push(synapse("mean-0", "output-0", 0.2));
    }
    for uuid in &outputs {
        neurons.push(neuron("output", uuid, 0.0, Some("IDENTITY")));
        wire_fan_in(&mut rng, &layer2, uuid, OUTPUT_FAN_IN, &dead, &mut synapses);
    }
    // Random fan-in can leave a hidden neuron without outward edges, which fails validation.
    for (layer, targets) in [(&layer1, &layer2), (&layer2, &outputs)] {
        for (i, from) in layer.iter().enumerate() {
            if synapses.iter().any(|s| &s.from_uuid == from) {
                continue;
            }
            let to = &targets[i % targets.len()];
            let w = if dead.contains(from) {
                dead_weight(&mut rng)
            } else {
                weight(&mut rng)
            };
            synapses.push(synapse(from, to, w));
        }
    }
    checked(creature(INPUTS, OUTPUTS, neurons, synapses))
}

/// Forest of shallow trees with IF gates and dead-wood leaves, and no MEAN
/// collectors, so the cohort mode can host it.
fn forest_if(seed: u64) -> CreatureExport {
    const INPUTS: usize = 16;
    const TREES: usize = 60;
    const FAN: usize = 4;
    const GATE_EVERY: usize = 4;
    const DEAD_LEAF_EVERY: usize = 7;

    let mut rng = Lcg::new(seed ^ SALT_FOREST);
    let mut neurons = Vec::new();
    let mut synapses = Vec::new();
    let mut leaf_no = 0usize;
    for t in 0..TREES {
        let input = format!("input-{}", t % INPUTS);
        let root = format!("r{t}");
        neurons.push(neuron("hidden", &root, bias(&mut rng), Some("TANH")));
        synapses.push(synapse(&input, &root, weight(&mut rng)));
        for f in 0..FAN {
            let leaf = format!("l{t}_{f}");
            neurons.push(neuron("hidden", &leaf, bias(&mut rng), Some("TANH")));
            synapses.push(synapse(&root, &leaf, weight(&mut rng)));
            let out = if leaf_no.is_multiple_of(DEAD_LEAF_EVERY) {
                dead_weight(&mut rng)
            } else {
                weight(&mut rng)
            };
            synapses.push(synapse(&leaf, "output-0", out));
            leaf_no += 1;
        }
        if t % GATE_EVERY == 0 {
            let gate = format!("g{t}");
            neurons.push(neuron("hidden", &gate, 0.0, Some("IF")));
            synapses.push(typed_synapse(&root, &gate, 1.0, "condition"));
            synapses.push(typed_synapse(&input, &gate, 1.0, "positive"));
            synapses.push(typed_synapse(&input, &gate, -1.0, "negative"));
            synapses.push(synapse(&gate, "output-0", weight(&mut rng)));
        }
    }
    neurons.push(neuron("output", "output-0", 0.0, Some("IDENTITY")));
    checked(creature(INPUTS, 1, neurons, synapses))
}

/// The three synthetic shapes this benchmark generates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Layered,
    ForestIf,
    MeanFallback,
}

impl Shape {
    const ALL: [Shape; 3] = [Shape::Layered, Shape::ForestIf, Shape::MeanFallback];

    fn name(self) -> &'static str {
        match self {
            Shape::Layered => "layered",
            Shape::ForestIf => "forest-if",
            Shape::MeanFallback => "mean-fallback",
        }
    }

    fn parse(name: &str) -> Option<Shape> {
        Self::ALL.into_iter().find(|shape| shape.name() == name)
    }

    fn build(self, seed: u64) -> CreatureExport {
        match self {
            Shape::Layered => layered(seed, false),
            Shape::ForestIf => forest_if(seed),
            Shape::MeanFallback => layered(seed, true),
        }
    }
}

/// Write `records` deterministic records to `dir/0.bin`.
///
/// Inputs are uniform in `[-1, 1]`. The targets are fixed functions of the
/// inputs, truncated to the creature's output count.
fn write_corpus(
    dir: &Path,
    records: usize,
    inputs: usize,
    outputs: usize,
    seed: u64,
) -> Result<(), String> {
    assert!(
        (1..=2).contains(&outputs),
        "corpus targets cover one or two outputs"
    );
    let mut rng = Lcg::new(seed ^ SALT_CORPUS);
    let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..records)
        .map(|_| {
            let x: Vec<f64> = (0..inputs).map(|_| rng.range(-1.0, 1.0)).collect();
            let targets = [
                0.5 * (x[0] + x[1] - x[2]).tanh(),
                0.5 * (x[3] * x[4]).tanh(),
            ];
            (
                x.iter().map(|v| *v as f32).collect(),
                targets[..outputs].iter().map(|v| *v as f32).collect(),
            )
        })
        .collect();
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    write_bin_file(&dir.join("0.bin"), &rows).map_err(|e| format!("{}: {e}", dir.display()))
}

/// The ranked-edge threshold the run uses on its final stage (`screening.rs`):
/// `threshold.min(-margin)` with the default margin, because this bench runs a
/// single stage that carries no margin of its own.
fn ranked_threshold() -> f64 {
    DEFAULT_SCREEN_THRESHOLD.min(-DEFAULT_SCREEN_REJECT_MARGIN)
}

/// Delegates to one [`ExternalScorer`] and records the `--cohort` note of each call.
struct RecordingScorer {
    scorer: ExternalScorer,
    notes: Rc<RefCell<Vec<Option<CohortNote>>>>,
}

impl RecordingScorer {
    fn new(scorer: ExternalScorer) -> Self {
        Self {
            scorer,
            notes: Rc::new(RefCell::new(Vec::new())),
        }
    }
}

impl DirectoryScorer for RecordingScorer {
    fn score_directory(
        &self,
        creature_dir: &Path,
        training_dir: &Path,
        mode: ScorerMode,
    ) -> Result<BTreeMap<String, ScoreResult>, ScorerError> {
        let ScoredDirectory { results, cohort } =
            self.scorer
                .score_directory_reporting(creature_dir, training_dir, mode)?;
        self.notes.borrow_mut().push(cohort);
        Ok(results)
    }

    fn identity(&self) -> String {
        self.scorer.identity()
    }

    /// The ordinary scorer production uses to verify a cohort win before it is
    /// published. It records into the same notes, so the verification call is
    /// counted and its time falls inside the arm's second stage.
    fn without_cohort(&self) -> Option<Box<dyn DirectoryScorer>> {
        if !self.scorer.extra_args.iter().any(|a| a == COHORT_FLAG) {
            return None;
        }
        Some(Box::new(RecordingScorer {
            scorer: ExternalScorer {
                binary: self.scorer.binary.clone(),
                extra_args: self
                    .scorer
                    .extra_args
                    .iter()
                    .filter(|a| *a != COHORT_FLAG)
                    .cloned()
                    .collect(),
            },
            notes: Rc::clone(&self.notes),
        }))
    }
}

/// Command-line options.
struct Args {
    scorer: PathBuf,
    scorer_args: Vec<String>,
    seeds: u64,
    candidates: usize,
    records: usize,
    sample_rate: f64,
    min_improvement: f64,
    verify: usize,
    shapes: Vec<Shape>,
    out: Option<PathBuf>,
}

fn take(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("{flag} needs a value"))
}

fn number<T: FromStr>(text: &str, flag: &str) -> Result<T, String> {
    text.parse()
        .map_err(|_| format!("{flag}: `{text}` is not a valid number"))
}

impl Args {
    fn parse(mut it: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut scorer = None;
        let mut scorer_args = Vec::new();
        let mut seeds = 3;
        let mut candidates = 100;
        let mut records = 20_000;
        let mut sample_rate = DEFAULT_SCREEN_SAMPLE_RATE;
        let mut min_improvement = DEFAULT_MIN_IMPROVEMENT;
        let mut verify = 8;
        let mut shapes = Vec::new();
        let mut out = None;
        while let Some(flag) = it.next() {
            match flag.as_str() {
                "--scorer" => scorer = Some(PathBuf::from(take(&mut it, &flag)?)),
                "--scorer-arg" => scorer_args.push(take(&mut it, &flag)?),
                "--seeds" => seeds = number(&take(&mut it, &flag)?, &flag)?,
                "--candidates" => candidates = number(&take(&mut it, &flag)?, &flag)?,
                "--records" => records = number(&take(&mut it, &flag)?, &flag)?,
                "--sample-rate" => sample_rate = number(&take(&mut it, &flag)?, &flag)?,
                "--min-improvement" => min_improvement = number(&take(&mut it, &flag)?, &flag)?,
                "--verify" => verify = number(&take(&mut it, &flag)?, &flag)?,
                "--shape" => {
                    let name = take(&mut it, &flag)?;
                    shapes.push(
                        Shape::parse(&name)
                            .ok_or_else(|| format!("--shape: unknown shape `{name}`"))?,
                    );
                }
                "--out" => out = Some(PathBuf::from(take(&mut it, &flag)?)),
                other => return Err(format!("unknown argument `{other}`")),
            }
        }
        let scorer = scorer.ok_or("--scorer is required")?;
        if seeds == 0 || candidates == 0 || records == 0 {
            return Err("--seeds, --candidates and --records must be at least 1".into());
        }
        if !(sample_rate > 0.0 && sample_rate < 1.0) {
            return Err("--sample-rate must lie in (0, 1)".into());
        }
        Ok(Self {
            scorer,
            scorer_args,
            seeds,
            candidates,
            records,
            sample_rate,
            min_improvement,
            verify,
            shapes,
            out,
        })
    }
}

/// Everything one arm measured on one batch.
#[derive(Default)]
struct ArmResult {
    /// Wall ms of the first stage: the screen, or the cohort rank for hybrid.
    first_ms: f64,
    /// Wall ms of the second stage: the full score, or the verify for hybrid.
    second_ms: f64,
    /// `ScreenOutcome.screen_ms` (screen arms only).
    outcome_screen_ms: Option<u64>,
    /// `FullOutcome.full_ms` for the full score or the verify.
    outcome_full_ms: u64,
    scorer_calls: usize,
    hosted: usize,
    fallback: usize,
    fallback_reasons: BTreeSet<String>,
    /// Sampled winners (screen arms) or verified candidates (hybrid).
    winners: usize,
    /// `kind:uuid,…` of the accepted full-corpus winner, if any.
    accepted: Option<String>,
    /// Full-corpus score of the accepted winner minus the incumbent (0 if none).
    gain: f64,
    /// Sampled Δ per candidate stem (screen arms only).
    screen_deltas: BTreeMap<String, f64>,
    /// Stems the screen promoted (screen arms only).
    screen_winners: BTreeSet<String>,
}

impl ArmResult {
    /// Count the scorer calls and `--cohort` notes the given scorers recorded.
    fn absorb(mut self, scorers: &[&RecordingScorer]) -> Self {
        for scorer in scorers {
            for note in scorer.notes.borrow().iter() {
                self.scorer_calls += 1;
                match note {
                    Some(CohortNote::Hosted { .. }) => self.hosted += 1,
                    Some(CohortNote::Fallback { reason }) => {
                        self.fallback += 1;
                        self.fallback_reasons.insert(reason.clone());
                    }
                    None => {}
                }
            }
        }
        self
    }

    fn total_ms(&self) -> f64 {
        self.first_ms + self.second_ms
    }
}

/// Shared inputs for every arm on one (shape, seed).
struct Ctx<'a> {
    creature: &'a CreatureExport,
    stats: &'a ActivationStats,
    train: &'a Path,
    sample_rate: f64,
    min_improvement: f64,
    verify: usize,
}

fn ms_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

fn identity_of(candidate: &FullCandidate) -> String {
    format!("{}:{}", candidate.kind, candidate.uuids.join(","))
}

/// The accepted identity and its gain over the incumbent, if a winner exists.
fn accepted_of(full: &FullOutcome) -> (Option<String>, f64) {
    match &full.winner {
        Some(winner) => (
            Some(identity_of(&winner.candidate)),
            winner.candidate.score - full.incumbent_score,
        ),
        None => (None, 0.0),
    }
}

/// Sampled screen followed by full-corpus promotion, with one scorer throughout.
fn screen_arm(
    ctx: &Ctx,
    scorer: &RecordingScorer,
    root: &Path,
    batch: &[SweepCandidate],
    seed: u64,
) -> Result<ArmResult, String> {
    let screen_dir = root.join("screen");
    let full_dir = root.join("full");
    let best_path = root.join("best.json");
    let started = Instant::now();
    let screen = screen_batch(
        &SystemClock,
        scorer,
        ctx.train,
        ctx.creature,
        batch.to_vec(),
        ScreenConfig {
            sample_rate: ctx.sample_rate,
            sample_phase: seed,
            threshold: DEFAULT_SCREEN_THRESHOLD,
            ranked_threshold: ranked_threshold(),
            remaining_after: 0,
            dir: &screen_dir,
        },
    )?;
    let screen_ms = ms_since(started);

    // Winners and losers together cover the batch; a loser carries only its uuid.
    let stem_of: BTreeMap<&str, &str> = batch
        .iter()
        .map(|c| (c.uuid.as_str(), c.stem.as_str()))
        .collect();
    let mut screen_deltas = BTreeMap::new();
    for winner in &screen.winners {
        screen_deltas.insert(winner.candidate.stem.clone(), winner.delta);
    }
    for loser in &screen.losers {
        let stem = stem_of
            .get(loser.uuid.as_str())
            .ok_or_else(|| format!("screen loser {} is not in the batch", loser.uuid))?;
        screen_deltas.insert((*stem).to_string(), loser.delta);
    }
    let screen_winners: BTreeSet<String> = screen
        .winners
        .iter()
        .map(|w| w.candidate.stem.clone())
        .collect();

    let started = Instant::now();
    let full = evaluate_full(
        &SystemClock,
        scorer,
        ctx.train,
        ctx.creature,
        ctx.stats,
        &screen.winners,
        // Publishing is switched on so that a cohort win pays the ordinary full
        // verification that production demands before `best.json` is written.
        FullConfig::new(ctx.min_improvement, &full_dir, Some(&best_path)),
    )?;
    let full_ms = ms_since(started);
    let (accepted, gain) = accepted_of(&full);

    Ok(ArmResult {
        first_ms: screen_ms,
        second_ms: full_ms,
        outcome_screen_ms: Some(screen.screen_ms),
        outcome_full_ms: full.full_ms,
        winners: screen.winners.len(),
        accepted,
        gain,
        screen_deltas,
        screen_winners,
        ..ArmResult::default()
    }
    .absorb(&[scorer]))
}

fn write_candidate(dir: &Path, stem: &str, creature: &CreatureExport) -> Result<(), String> {
    let json = creature_to_json(creature).map_err(|e| format!("{stem}: {e}"))?;
    fs::write(dir.join(format!("{stem}.json")), json).map_err(|e| format!("{stem}: {e}"))
}

/// Exact full-corpus cohort ranking of every candidate, then ordinary paired
/// verification of the best few. Never publishes.
fn hybrid_arm(
    ctx: &Ctx,
    cohort: &RecordingScorer,
    ordinary: &RecordingScorer,
    root: &Path,
    batch: &[SweepCandidate],
) -> Result<ArmResult, String> {
    let rank_dir = root.join("rank");
    let verify_dir = root.join("verify");
    fs::create_dir_all(&rank_dir).map_err(|e| format!("{}: {e}", rank_dir.display()))?;
    write_candidate(&rank_dir, "baseline", ctx.creature)?;
    for candidate in batch {
        write_candidate(&rank_dir, &candidate.stem, &candidate.creature)?;
    }

    let started = Instant::now();
    let scored = cohort
        .score_directory(&rank_dir, ctx.train, ScorerMode::Full)
        .map_err(|e| e.to_string())?;
    let rank_ms = ms_since(started);
    let baseline_score = scored
        .get("baseline")
        .ok_or("rank: scorer returned no baseline entry")?
        .score;

    let mut ranked = Vec::new();
    for candidate in batch {
        let result = scored
            .get(&candidate.stem)
            .ok_or_else(|| format!("rank: no score for {}", candidate.stem))?;
        let delta = result.score - baseline_score;
        if delta > 0.0 {
            ranked.push(SampledWinner {
                candidate: candidate.clone(),
                score: result.score,
                baseline_score,
                delta,
            });
        }
    }
    ranked.sort_by(|a, b| {
        b.delta
            .total_cmp(&a.delta)
            .then_with(|| a.candidate.stem.cmp(&b.candidate.stem))
    });
    ranked.truncate(ctx.verify);
    let verified = ranked.len();

    let started = Instant::now();
    let full = evaluate_full(
        &SystemClock,
        ordinary,
        ctx.train,
        ctx.creature,
        ctx.stats,
        &ranked,
        FullConfig::new(ctx.min_improvement, &verify_dir, None),
    )?;
    let verify_ms = ms_since(started);
    let (accepted, gain) = accepted_of(&full);

    Ok(ArmResult {
        first_ms: rank_ms,
        second_ms: verify_ms,
        outcome_full_ms: full.full_ms,
        winners: verified,
        accepted,
        gain,
        ..ArmResult::default()
    }
    .absorb(&[cohort, ordinary]))
}

/// Candidate stems ordered by sampled delta (largest first), then stem.
fn ranking(deltas: &BTreeMap<String, f64>) -> Vec<&String> {
    let mut stems: Vec<&String> = deltas.keys().collect();
    stems.sort_by(|x, y| deltas[*y].total_cmp(&deltas[*x]).then_with(|| x.cmp(y)));
    stems
}

struct ScreenParity {
    max_abs_delta_diff: f64,
    rank: bool,
    win: bool,
    same_candidates: bool,
}

fn screen_parity(a: &ArmResult, b: &ArmResult) -> ScreenParity {
    let max_abs_delta_diff = a
        .screen_deltas
        .iter()
        .filter_map(|(stem, da)| b.screen_deltas.get(stem).map(|db| (da - db).abs()))
        .fold(0.0, f64::max);
    ScreenParity {
        max_abs_delta_diff,
        rank: ranking(&a.screen_deltas) == ranking(&b.screen_deltas),
        win: a.screen_winners == b.screen_winners,
        same_candidates: a.screen_deltas.keys().eq(b.screen_deltas.keys()),
    }
}

fn gain_per_host_hour(gain: f64, total_ms: f64) -> f64 {
    let hours = total_ms / 1000.0 / 3600.0;
    if hours > 0.0 { gain / hours } else { 0.0 }
}

fn ms3(ms: f64) -> f64 {
    (ms * 1000.0).round() / 1000.0
}

/// JSON for one arm. The hybrid arm names its stages rank and verify.
fn arm_json(arm: &ArmResult, hybrid: bool) -> Value {
    let total = arm.total_ms();
    let (first_key, second_key) = if hybrid {
        ("rankMs", "verifyMs")
    } else {
        ("screenMs", "fullMs")
    };
    let mut value = json!({
        "totalMs": ms3(total),
        "scorerCalls": arm.scorer_calls,
        "hosted": arm.hosted,
        "fallback": arm.fallback,
        "fallbackReasons": arm.fallback_reasons,
        "winners": arm.winners,
        "accepted": arm.accepted,
        "gain": arm.gain,
        "gainPerHostHour": gain_per_host_hour(arm.gain, total),
    });
    let object = value.as_object_mut().expect("json! built an object");
    object.insert(first_key.into(), json!(ms3(arm.first_ms)));
    object.insert(second_key.into(), json!(ms3(arm.second_ms)));
    if hybrid {
        object.insert("verifyOutcomeMs".into(), json!(arm.outcome_full_ms));
    } else {
        object.insert(
            "screenOutcomeMs".into(),
            json!(arm.outcome_screen_ms.unwrap_or(0)),
        );
        object.insert("fullOutcomeMs".into(), json!(arm.outcome_full_ms));
    }
    value
}

/// What one seed contributes to its shape's summary line.
struct SeedSummary {
    /// Total ms for ordinary, cohort, hybrid.
    totals: [f64; 3],
    /// Gain for ordinary, cohort, hybrid.
    gains: [f64; 3],
    screen_diff: f64,
    /// Screen rank, screen winner, screen candidate set and promote winner all match.
    parity: bool,
    hybrid_match: bool,
    hybrid_fits: bool,
}

/// Run every arm on one (shape, seed) and return its JSON row and summary.
fn run_seed(
    args: &Args,
    tmp: &Path,
    shape: Shape,
    seed: u64,
) -> Result<(Value, SeedSummary), String> {
    let creature = shape.build(seed);
    let root = tmp.join(format!("{}-{seed}", shape.name()));
    let train = root.join("train");
    write_corpus(&train, args.records, creature.input, creature.output, seed)?;
    let corpus = corpus_info(
        &train,
        &TrainingDataConfig::new(creature.input, creature.output),
    )?;
    let checksum = sha256_hex(
        creature_to_json(&creature)
            .map_err(|e| e.to_string())?
            .as_bytes(),
    );
    let stats = compute_activation_stats(
        &creature,
        &checksum,
        &train,
        &corpus,
        DEFAULT_CHUNK_RECORDS,
        &SampleSpec::full(),
    )?;
    let mut sweep = Sweep::new(&creature, seed);
    let (batch, skips) = sweep.fill_batch(&creature, &stats, args.candidates);
    eprintln!(
        "[{} seed {seed}] {} neurons, {} synapses, batch {} ({} skipped)",
        shape.name(),
        creature.neurons.len(),
        creature.synapses.len(),
        batch.len(),
        skips.len()
    );

    let ctx = Ctx {
        creature: &creature,
        stats: &stats,
        train: &train,
        sample_rate: args.sample_rate,
        min_improvement: args.min_improvement,
        verify: args.verify,
    };
    let ordinary_scorer = || ExternalScorer {
        binary: args.scorer.clone(),
        extra_args: args.scorer_args.clone(),
    };
    let cohort_scorer = || {
        let mut extra_args = args.scorer_args.clone();
        extra_args.push("--cohort".into());
        ExternalScorer {
            binary: args.scorer.clone(),
            extra_args,
        }
    };

    eprintln!("[{} seed {seed}] arm ordinary", shape.name());
    let ordinary_rec = RecordingScorer::new(ordinary_scorer());
    let ordinary = screen_arm(&ctx, &ordinary_rec, &root.join("ordinary"), &batch, seed)?;

    eprintln!("[{} seed {seed}] arm cohort", shape.name());
    let cohort_rec = RecordingScorer::new(cohort_scorer());
    let cohort = screen_arm(&ctx, &cohort_rec, &root.join("cohort"), &batch, seed)?;

    eprintln!(
        "[{} seed {seed}] arm hybrid (cohort rank + ordinary verify)",
        shape.name()
    );
    let hybrid_cohort_rec = RecordingScorer::new(cohort_scorer());
    let hybrid_ordinary_rec = RecordingScorer::new(ordinary_scorer());
    let hybrid = hybrid_arm(
        &ctx,
        &hybrid_cohort_rec,
        &hybrid_ordinary_rec,
        &root.join("hybrid"),
        &batch,
    )?;

    let screen = screen_parity(&ordinary, &cohort);
    let promote_winner = ordinary.accepted == cohort.accepted;
    let promote_gain_abs_diff = (ordinary.gain - cohort.gain).abs();
    let hybrid_total = hybrid.total_ms();
    let ordinary_total = ordinary.total_ms();
    let hybrid_match = hybrid.accepted == ordinary.accepted;
    let hybrid_fits = hybrid_total <= ordinary_total;

    let row = json!({
        "shape": shape.name(),
        "seed": seed,
        "neurons": creature.neurons.len(),
        "synapses": creature.synapses.len(),
        "candidates": batch.len(),
        "skips": skips.len(),
        "records": args.records,
        "ordinary": arm_json(&ordinary, false),
        "cohort": arm_json(&cohort, false),
        "hybrid": arm_json(&hybrid, true),
        "screenMaxAbsDeltaDiff": screen.max_abs_delta_diff,
        "screenRankParity": screen.rank,
        "screenWinParity": screen.win,
        "screenSameCandidates": screen.same_candidates,
        "promoteWinnerParity": promote_winner,
        "promoteGainAbsDiff": promote_gain_abs_diff,
        "hybridGain": hybrid.gain,
        "hybridMs": ms3(hybrid_total),
        "hybridFitsOrdinaryBudget": hybrid_fits,
        "hybridWinnerMatchesOrdinary": hybrid_match,
    });
    let summary = SeedSummary {
        totals: [ordinary_total, cohort.total_ms(), hybrid_total],
        gains: [ordinary.gain, cohort.gain, hybrid.gain],
        screen_diff: screen.max_abs_delta_diff,
        parity: screen.rank && screen.win && screen.same_candidates && promote_winner,
        hybrid_match,
        hybrid_fits,
    };
    Ok((row, summary))
}

fn median(mut xs: Vec<f64>) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    xs.sort_by(f64::total_cmp);
    let n = xs.len();
    if n % 2 == 1 {
        xs[n / 2]
    } else {
        (xs[n / 2 - 1] + xs[n / 2]) / 2.0
    }
}

/// The per-shape summary line over every seed of one shape.
fn summarise(shape: Shape, rows: &[SeedSummary]) -> Value {
    let column = |i: usize| -> Vec<f64> { rows.iter().map(|r| r.totals[i]).collect() };
    let median_ordinary = median(column(0));
    let median_cohort = median(column(1));
    let median_hybrid = median(column(2));
    let ratio = |num: f64, den: f64| if den > 0.0 { num / den } else { 0.0 };
    json!({
        "summary": shape.name(),
        "seeds": rows.len(),
        "medianTotalMs": {
            "ordinary": ms3(median_ordinary),
            "cohort": ms3(median_cohort),
            "hybrid": ms3(median_hybrid),
        },
        "cohortOrdinaryRatio": ratio(median_cohort, median_ordinary),
        "hybridOrdinaryRatio": ratio(median_hybrid, median_ordinary),
        "allParity": rows.iter().all(|r| r.parity),
        "hybridWinnerMatchesAll": rows.iter().all(|r| r.hybrid_match),
        "hybridFitsOrdinaryBudgetAll": rows.iter().all(|r| r.hybrid_fits),
        "maxScreenDeltaDiff": rows.iter().map(|r| r.screen_diff).fold(0.0, f64::max),
        "summedGain": {
            "ordinary": rows.iter().map(|r| r.gains[0]).sum::<f64>(),
            "cohort": rows.iter().map(|r| r.gains[1]).sum::<f64>(),
            "hybrid": rows.iter().map(|r| r.gains[2]).sum::<f64>(),
        },
    })
}

fn emit(out: &mut Option<BufWriter<File>>, value: &Value) {
    let line = value.to_string();
    println!("{line}");
    if let Some(writer) = out.as_mut() {
        writeln!(writer, "{line}").expect("cannot write --out file");
    }
}

fn fail(message: &str) -> ! {
    eprintln!("cohort_scoring_bench: {message}");
    exit(1)
}

fn main() {
    let args = match Args::parse(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(message) => {
            eprintln!("cohort_scoring_bench: {message}\n{USAGE}");
            exit(2);
        }
    };
    let mut out = args.out.as_ref().map(|path| {
        BufWriter::new(
            File::create(path).unwrap_or_else(|e| fail(&format!("{}: {e}", path.display()))),
        )
    });
    let tmp = tempfile::tempdir().unwrap_or_else(|e| fail(&format!("workspace: {e}")));
    let shapes = if args.shapes.is_empty() {
        Shape::ALL.to_vec()
    } else {
        args.shapes.clone()
    };

    for shape in shapes {
        let mut rows = Vec::new();
        for seed in 1..=args.seeds {
            let (row, summary) = run_seed(&args, tmp.path(), shape, seed)
                .unwrap_or_else(|e| fail(&format!("{} seed {seed}: {e}", shape.name())));
            emit(&mut out, &row);
            rows.push(summary);
        }
        emit(&mut out, &summarise(shape, &rows));
    }
    if let Some(writer) = out.as_mut() {
        writer.flush().expect("cannot flush --out file");
    }
}
