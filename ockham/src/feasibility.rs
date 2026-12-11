//! Exact full-corpus feasibility scan — slice 1: the sparse delta propagator
//! over a cached activation block (Issue #321).
//!
//! The production run screens at 1% and every promising candidate still pays
//! one full-corpus scorer pass over a 10,000-neuron creature. This module is
//! the core of the replacement: cache the incumbent's per-record activations
//! once, then propagate each candidate cut's effect **exactly** through only
//! the neurons it changes, reusing neat-core's own arithmetic wherever it is
//! public, and refusing loudly anywhere it cannot be exact.
//!
//! # Exactness contract
//!
//! * A cut is modelled the way Ockham applies it: the removed edge's
//!   contribution `w · x_i(r)` is replaced by the source neuron's corpus mean
//!   `μ_i`. On an ordinary (standard-squash) target that substitution is the
//!   bias fold `bias += w · μ_i`; on an aggregate target the edge is dropped
//!   from the reduction and the bias is untouched — matching
//!   `neat_core::prune_synapse`'s compensation rules, including the
//!   zero-edges-left fold (Ockham #196).
//! * Changed neurons are recomputed in topological order with the same scalar
//!   accumulation order the forward pass uses for small slices (the
//!   `scalar::weighted_sum` path), the same aggregate reduction rules
//!   (MIN/MAX first-wins on strict `<`/`>`, IF `condition_sum > 0.0`), the
//!   same four inline squashes, and the same `apply_limit_range` clamp.
//! * Propagation stops on an exact `0.0` delta: downstream is untouched.
//! * Anything the propagator does not implement exactly is an error, never a
//!   guess: no gradients, no epsilons, no fallback zeros.
//!
//! Slice 1 limits: the deprecated HYPOT/HYPOTv2 aggregate targets are refused
//! (the production creature carries none); the cache block is built by the
//! caller (production streaming lands with the pipeline wiring); the
//! per-record recompute uses the scalar accumulation order, which is
//! bit-identical to the forward pass for neuron slices under the SIMD
//! threshold — larger slices fall within the issue's f32-accumulation-noise
//! calibration budget and are measured, not assumed.

use neat_core::network::{CompiledNetwork, NeuronData, SynapseData};
use neat_core::range::apply_limit_range;
use neat_core::squash::{SquashType, apply_squash};
use std::collections::HashMap;

/// Why a scan refused to run. Every variant is a loud failure, per the issue:
/// the propagator never estimates, skips or substitutes zero.
#[derive(Debug)]
pub enum ScanError {
    /// The cut names a source or target neuron the creature does not have.
    UnknownNeuron(String),
    /// The cut names an edge the creature does not carry.
    UnknownEdge(String),
    /// A neuron the propagation reached uses a squash the propagator does not
    /// implement exactly (slice 1: the deprecated HYPOT variants).
    UnsupportedSquash(String),
    /// The scan requires a loaded network and a block of matching shape.
    InvalidBlock(String),
}

impl std::fmt::Display for ScanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ScanError::UnknownNeuron(uuid) => {
                write!(f, "feasibility scan: no neuron {uuid} in the creature")
            }
            ScanError::UnknownEdge(edge) => {
                write!(f, "feasibility scan: no edge {edge} in the creature")
            }
            ScanError::UnsupportedSquash(s) => {
                write!(f, "feasibility scan: squash {s} is not implemented exactly")
            }
            ScanError::InvalidBlock(why) => {
                write!(f, "feasibility scan: invalid activation block: {why}")
            }
        }
    }
}

impl std::error::Error for ScanError {}

/// One cached record block of the incumbent.
///
/// Rows are network order: input activations first, then every non-input
/// neuron in declaration order, exactly as [`CompiledNetwork::activations`]
/// returns them. `outputs` is the trailing `num_outputs` of each row, kept
/// separately so the delta need not slice per record.
pub struct ActivationBlock {
    /// Number of records in the block.
    pub records: usize,
    /// Network neuron count (inputs + non-inputs), the row width.
    pub num_neurons: usize,
    /// Output count, the trailing slice of every row.
    pub num_outputs: usize,
    /// `records × num_neurons`, row-major.
    pub activations: Vec<f32>,
    /// `records × num_outputs` baseline outputs.
    pub outputs: Vec<f32>,
    /// `records × num_outputs` targets.
    pub targets: Vec<f32>,
}

impl ActivationBlock {
    /// Build the block by running the incumbent's compiled forward pass over
    /// `records` of `(input, target)` pairs. The caller sizes the block to the
    /// host; the production path streams the corpus in blocks.
    pub fn build(
        network: &mut CompiledNetwork,
        num_outputs: usize,
        records: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<ActivationBlock, ScanError> {
        if records.is_empty() {
            return Err(ScanError::InvalidBlock("no records".into()));
        }
        let num_neurons = network.activations().len();
        let mut activations = Vec::with_capacity(records.len() * num_neurons);
        let mut outputs = Vec::with_capacity(records.len() * num_outputs);
        let mut targets = Vec::with_capacity(records.len() * num_outputs);
        for (input, target) in records {
            if target.len() != num_outputs {
                return Err(ScanError::InvalidBlock(format!(
                    "target length {} != outputs {}",
                    target.len(),
                    num_outputs
                )));
            }
            let out = network.activate(input, num_outputs);
            activations.extend_from_slice(network.activations());
            outputs.extend_from_slice(&out);
            targets.extend_from_slice(target);
        }
        Ok(ActivationBlock {
            records: records.len(),
            num_neurons,
            num_outputs,
            activations,
            outputs,
            targets,
        })
    }

    fn row(&self, record: usize) -> &[f32] {
        let start = record * self.num_neurons;
        &self.activations[start..start + self.num_neurons]
    }
}

/// One removed-edge substitution: the edge at `synapse` (global index, network
/// order) contributed `weight · x(source)` and now contributes
/// `weight · source_mean` instead.
#[derive(Debug, Clone)]
pub struct Substitution {
    /// The removed edge's global synapse index in the compiled network.
    pub synapse: usize,
    /// The removed edge's source neuron index (network order, inputs first).
    pub source: usize,
    /// The removed edge's compiled weight.
    pub weight: f32,
    /// The source neuron's sampled corpus mean, folded in the edge's place.
    pub source_mean: f32,
}

/// A candidate cut as the propagator models it: one or more edge
/// substitutions (one for a synapse cut, one per outgoing edge for a neuron
/// ablation), each naming the edge and the source mean it folds.
#[derive(Debug, Clone)]
pub struct Cut {
    /// The removed-edge substitutions this cut is modelled as.
    pub substitutions: Vec<Substitution>,
}

/// The compiled `(0..3)` synapse-type codes the forward pass uses for IF
/// roles (network.rs): 0 standard/positive, 1 condition, 2 negative,
/// 3 positive.
fn role_code(role: &str) -> u8 {
    match role {
        "condition" => 1,
        "negative" => 2,
        _ => 0,
    }
}

impl Cut {
    /// The compensated single-synapse cut: `from → to` removed with the
    /// source's sampled corpus mean folded in. Resolves the first edge with
    /// that ordered pair, the way Ockham's sweep keys name a pair without a
    /// role; use [`Cut::synapse_role`] for a typed IF edge.
    pub fn synapse(
        network: &CompiledNetwork,
        creature: &neat_core::CreatureExport,
        from_uuid: &str,
        to_uuid: &str,
        source_mean: f32,
    ) -> Result<Cut, ScanError> {
        Cut::synapse_role(network, creature, from_uuid, to_uuid, None, source_mean)
    }

    /// The compensated single-synapse cut of one typed role (`condition`,
    /// `negative`, or the positive/standard roles). The edge is resolved in
    /// the compiled network (the authoritative synapse order), so a phantom
    /// edge fails loudly rather than silently mis-targeting.
    pub fn synapse_role(
        network: &CompiledNetwork,
        creature: &neat_core::CreatureExport,
        from_uuid: &str,
        to_uuid: &str,
        role: Option<&str>,
        source_mean: f32,
    ) -> Result<Cut, ScanError> {
        let source = Cut::index_of(creature, from_uuid)?;
        let target = Cut::index_of(creature, to_uuid)?;
        let edge = Cut::find_edge(network, source, target, role)?;
        Ok(Cut {
            substitutions: vec![Substitution {
                synapse: edge.0,
                source,
                weight: edge.1,
                source_mean,
            }],
        })
    }

    /// The mean-activation neuron ablation: every outgoing edge of `uuid`
    /// substitutes the neuron's sampled mean.
    pub fn neuron(
        network: &CompiledNetwork,
        creature: &neat_core::CreatureExport,
        uuid: &str,
        source_mean: f32,
    ) -> Result<Cut, ScanError> {
        let source = Cut::index_of(creature, uuid)?;
        let mut substitutions = Vec::new();
        for neuron in network.neurons() {
            let start = neuron.start_synapse as usize;
            let end = start + neuron.num_synapses as usize;
            for (local, synapse) in network.synapses()[start..end].iter().enumerate() {
                if synapse.from_index as usize == source {
                    substitutions.push(Substitution {
                        synapse: start + local,
                        source,
                        weight: synapse.weight,
                        source_mean,
                    });
                }
            }
        }
        if substitutions.is_empty() {
            return Err(ScanError::UnknownEdge(format!(
                "neuron {uuid} has no outgoing edges"
            )));
        }
        Ok(Cut { substitutions })
    }

    /// Network-order index of a neuron uuid (`input-N` wires map to `N`).
    fn index_of(creature: &neat_core::CreatureExport, uuid: &str) -> Result<usize, ScanError> {
        let n = uuid
            .strip_prefix("input-")
            .and_then(|n| n.parse::<usize>().ok());
        if let Some(n) = n.filter(|n| *n < creature.input) {
            return Ok(n);
        }
        creature
            .neurons
            .iter()
            .position(|neuron| neuron.uuid == uuid)
            .map(|i| creature.input + i)
            .ok_or_else(|| ScanError::UnknownNeuron(uuid.into()))
    }

    /// Resolve the global synapse index and weight of the `source → target`
    /// edge (optionally of one role) in the compiled network.
    fn find_edge(
        network: &CompiledNetwork,
        source: usize,
        target: usize,
        role: Option<&str>,
    ) -> Result<(usize, f32), ScanError> {
        let first_neuron = network.activations().len() - network.neurons().len();
        let neuron_index = target
            .checked_sub(first_neuron)
            .ok_or_else(|| ScanError::UnknownNeuron(format!("index {target}")))?;
        let neuron = &network.neurons()[neuron_index];
        let start = neuron.start_synapse as usize;
        let end = start + neuron.num_synapses as usize;
        let wanted = role.map(role_code);
        for (local, synapse) in network.synapses()[start..end].iter().enumerate() {
            if synapse.from_index as usize == source
                && wanted
                    .map(|code| synapse.synapse_type == code)
                    .unwrap_or(true)
            {
                return Ok((start + local, synapse.weight));
            }
        }
        Err(ScanError::UnknownEdge(format!("{source} -> {target}")))
    }

    /// The target neuron index a global synapse index feeds.
    fn target_of(network: &CompiledNetwork, synapse: usize) -> Result<usize, ScanError> {
        let first_neuron = network.activations().len() - network.neurons().len();
        for (i, neuron) in network.neurons().iter().enumerate() {
            let start = neuron.start_synapse as usize;
            let end = start + neuron.num_synapses as usize;
            if (start..end).contains(&synapse) {
                return Ok(first_neuron + i);
            }
        }
        Err(ScanError::InvalidBlock(format!(
            "synapse {synapse} outside every neuron slice"
        )))
    }

    /// The neuron data for a network-order index.
    fn neuron_of(network: &CompiledNetwork, target: usize) -> Result<&NeuronData, ScanError> {
        let first_neuron = network.activations().len() - network.neurons().len();
        target
            .checked_sub(first_neuron)
            .and_then(|i| network.neurons().get(i))
            .ok_or_else(|| ScanError::UnknownNeuron(format!("index {target}")))
    }
}

/// The predicted full-corpus delta of one cut.
#[derive(Debug, Clone)]
pub struct CutDelta {
    /// Mean ΔMSE over the scanned records (f64, the same per-record formula
    /// as `neat_core::loss::mse_record`, the scorer's own).
    pub delta_error: f64,
    /// Number of records the delta was accumulated over.
    pub records: usize,
    /// Neuron recomputes performed across all records (diagnostic: the reach).
    pub recomputes: u64,
    /// Propagations that stopped on an exact zero delta.
    pub exact_zero_stops: u64,
}

/// The per-scan context: reverse adjacency plus the cut's per-target
/// overrides, built once and shared by every record's propagation.
struct ScanContext {
    consumers: Vec<Vec<usize>>,
    overrides: HashMap<usize, (usize, f32)>,
}

impl ScanContext {
    fn new(
        network: &CompiledNetwork,
        block: &ActivationBlock,
        cut: &Cut,
    ) -> Result<ScanContext, ScanError> {
        let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); block.num_neurons];
        for (neuron_idx, neuron) in network.neurons().iter().enumerate() {
            let target = block.num_neurons - network.neurons().len() + neuron_idx;
            let start = neuron.start_synapse as usize;
            let end = start + neuron.num_synapses as usize;
            for synapse in &network.synapses()[start..end] {
                consumers[synapse.from_index as usize].push(target);
            }
        }

        let mut overrides: HashMap<usize, (usize, f32)> = HashMap::new();
        for sub in &cut.substitutions {
            let target = Cut::target_of(network, sub.synapse)?;
            let neuron = Cut::neuron_of(network, target)?;
            let remaining = neuron.num_synapses as usize - 1;
            // Aggregate targets drop the edge without a fold unless it was
            // their last edge (Ockham #196); ordinary targets fold w·μ into
            // the bias, exactly as prune_synapse compensates.
            let aggregate = SquashType::from(neuron.squash_type).is_aggregate();
            let fold = if aggregate && remaining > 0 {
                0.0
            } else {
                sub.weight * sub.source_mean
            };
            overrides.insert(target, (sub.synapse, fold));
        }

        Ok(ScanContext {
            consumers,
            overrides,
        })
    }

    /// Sparse exact propagation of the cut through one cached record row.
    ///
    /// `act` starts as the cached row and ends as the predicted row. Returns
    /// `(recomputes, exact_zero_stops)` for diagnostics.
    fn propagate(
        &self,
        network: &CompiledNetwork,
        act: &mut [f32],
    ) -> Result<(u64, u64), ScanError> {
        let mut dirty: Vec<usize> = self.overrides.keys().copied().collect();
        let mut in_dirty = vec![false; act.len()];
        for &target in &dirty {
            in_dirty[target] = true;
        }
        let mut recomputes = 0u64;
        let mut zero_stops = 0u64;

        while let Some(target) = dirty.pop() {
            in_dirty[target] = false;
            recomputes += 1;
            let old = act[target];
            let new = recompute_neuron(
                network.neurons(),
                network.synapses(),
                act,
                target,
                act.len() - network.neurons().len(),
                self.overrides.get(&target).copied(),
            )?;
            if new == old {
                zero_stops += 1;
                continue;
            }
            act[target] = new;
            for &consumer in &self.consumers[target] {
                if !in_dirty[consumer] {
                    in_dirty[consumer] = true;
                    dirty.push(consumer);
                }
            }
        }

        Ok((recomputes, zero_stops))
    }
}

/// Run one cut through the cached block: sparse exact propagation per record,
/// accumulating the mean ΔMSE in the scorer's own error formula.
pub fn scan_cut(
    network: &CompiledNetwork,
    block: &ActivationBlock,
    cut: &Cut,
) -> Result<CutDelta, ScanError> {
    if block.num_neurons != network.activations().len() {
        return Err(ScanError::InvalidBlock(format!(
            "block neurons {} != network {}",
            block.num_neurons,
            network.activations().len()
        )));
    }
    let ctx = ScanContext::new(network, block, cut)?;

    let mut total = 0.0f64;
    let mut recomputes = 0u64;
    let mut zero_stops = 0u64;
    let mut act = vec![0.0f32; block.num_neurons];

    for record in 0..block.records {
        act.copy_from_slice(block.row(record));
        let (re, zero) = ctx.propagate(network, &mut act)?;
        recomputes += re;
        zero_stops += zero;

        let out_start = block.num_neurons - block.num_outputs;
        let baseline_out = &block.outputs[record * block.num_outputs..][..block.num_outputs];
        let new_out = &act[out_start..];
        let target = &block.targets[record * block.num_outputs..][..block.num_outputs];
        let old_mse = neat_core::loss::mse_record(target, baseline_out);
        let new_mse = neat_core::loss::mse_record(target, new_out);
        total += new_mse - old_mse;
    }

    Ok(CutDelta {
        delta_error: total / block.records as f64,
        records: block.records,
        recomputes,
        exact_zero_stops: zero_stops,
    })
}

/// Run every cut through the same cached block, in parallel (Issue #321).
///
/// Each cut reads the block immutably and owns its scratch buffers, so the
/// scans fan out with rayon inside the block; results come back in the input
/// order, one `Result` per cut — a refused cut (an unsupported squash, a
/// phantom edge) fails loudly on its own without dropping its neighbours.
pub fn scan_cuts(
    network: &CompiledNetwork,
    block: &ActivationBlock,
    cuts: &[Cut],
) -> Vec<Result<CutDelta, ScanError>> {
    use rayon::prelude::*;
    cuts.par_iter()
        .map(|cut| scan_cut(network, block, cut))
        .collect()
}

/// Recompute one neuron's activation exactly, with an optional dropped edge.
///
/// `override_edge` is `(global synapse index, folded bias)`. The accumulation
/// order matches the forward pass's scalar path synapse by synapse; the
/// dropped edge contributes nothing, and on an ordinary squash target the
/// fold enters the accumulator first, exactly as a folded bias does in the
/// pruned creature.
fn recompute_neuron(
    neurons: &[NeuronData],
    synapses: &[SynapseData],
    act: &[f32],
    target: usize,
    first_neuron: usize,
    override_edge: Option<(usize, f32)>,
) -> Result<f32, ScanError> {
    let neuron = target
        .checked_sub(first_neuron)
        .and_then(|i| neurons.get(i))
        .ok_or_else(|| ScanError::UnknownNeuron(format!("index {target}")))?;
    if neuron.is_constant {
        return Ok(apply_limit_range(SquashType::Identity, neuron.bias));
    }
    let squash = SquashType::from(neuron.squash_type);
    let start = neuron.start_synapse as usize;
    let end = start + neuron.num_synapses as usize;
    let (drop, fold) = override_edge.unwrap_or((usize::MAX, 0.0));

    // Unknown squashes refuse loudly — never estimated (Issue #321). The
    // deprecated HYPOT variants are the only aggregates this propagator does
    // not implement exactly, and they are classified via `is_aggregate`
    // rather than named.
    if squash.is_aggregate()
        && !matches!(
            squash,
            SquashType::Minimum | SquashType::Maximum | SquashType::If | SquashType::Mean
        )
    {
        return Err(ScanError::UnsupportedSquash(format!("{squash:?}")));
    }

    let activation = match squash {
        SquashType::Minimum => {
            let mut min_val = f32::INFINITY;
            for (local, synapse) in synapses[start..end].iter().enumerate() {
                if start + local == drop {
                    continue;
                }
                let val = act[synapse.from_index as usize] * synapse.weight;
                if val < min_val {
                    min_val = val;
                }
            }
            if min_val == f32::INFINITY {
                neuron.bias
            } else {
                min_val + neuron.bias
            }
        }
        SquashType::Maximum => {
            let mut max_val = f32::NEG_INFINITY;
            for (local, synapse) in synapses[start..end].iter().enumerate() {
                if start + local == drop {
                    continue;
                }
                let val = act[synapse.from_index as usize] * synapse.weight;
                if val > max_val {
                    max_val = val;
                }
            }
            if max_val == f32::NEG_INFINITY {
                neuron.bias
            } else {
                max_val + neuron.bias
            }
        }
        SquashType::If => {
            let mut condition_sum = 0.0f32;
            let mut positive_sum = 0.0f32;
            let mut negative_sum = 0.0f32;
            for (local, synapse) in synapses[start..end].iter().enumerate() {
                if start + local == drop {
                    continue;
                }
                let val = act[synapse.from_index as usize] * synapse.weight;
                // Compiled synapse_type: 0 standard/positive, 1 condition,
                // 2 negative, 3 positive — the forward pass's own mapping.
                match synapse.synapse_type {
                    1 => condition_sum += val,
                    2 => negative_sum += val,
                    _ => positive_sum += val,
                }
            }
            if condition_sum > 0.0 {
                positive_sum + neuron.bias
            } else {
                negative_sum + neuron.bias
            }
        }
        SquashType::Mean => {
            let mut n = 0usize;
            let mut sum = 0.0f32;
            for (local, synapse) in synapses[start..end].iter().enumerate() {
                if start + local == drop {
                    continue;
                }
                sum += act[synapse.from_index as usize] * synapse.weight;
                n += 1;
            }
            if n == 0 {
                neuron.bias
            } else {
                sum / n as f32 + neuron.bias
            }
        }
        _ => {
            // Ordinary squash: folded bias first, then each remaining edge in
            // slice order — the scalar path's accumulation order.
            let mut sum = neuron.bias + fold;
            for (local, synapse) in synapses[start..end].iter().enumerate() {
                if start + local == drop {
                    continue;
                }
                sum += act[synapse.from_index as usize] * synapse.weight;
            }
            inline_squash(neuron.squash_type, squash, sum)
        }
    };

    Ok(apply_limit_range(squash, activation))
}

/// The four inline squashes the forward pass special-cases, then the shared
/// `apply_squash` for everything else — byte-for-byte the same rule as
/// neat-core's `inline_squash` (which is crate-private there).
#[inline]
fn inline_squash(squash_type: u8, squash: SquashType, sum: f32) -> f32 {
    match squash_type {
        0 => sum,                        // IDENTITY
        1 => sum.max(0.0),               // ReLU
        6 => 1.0 / (1.0 + (-sum).exp()), // LOGISTIC
        7 => sum.tanh(),                 // TANH
        _ => apply_squash(squash, sum),  // Other (fallback)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures::{creature, neuron, synapse, typed_synapse};
    use neat_core::compile_creature;

    /// Compile the pruned creature (the cut edge removed — only the matching
    /// role on an IF, or the whole pair when no role is given — and the bias
    /// folded for ordinary targets) and run its forward pass: the ground
    /// truth the propagated outputs are compared against.
    fn pruned_truth(
        creature_json: &neat_core::CreatureExport,
        records: &[(Vec<f32>, Vec<f32>)],
        from_uuid: &str,
        to_uuid: &str,
        role: Option<&str>,
        fold: f64,
    ) -> Vec<Vec<f32>> {
        let mut pruned = creature_json.clone();
        pruned.synapses.retain(|s| {
            let pair = s.from_uuid == from_uuid && s.to_uuid == to_uuid;
            let role_match = role.is_none_or(|wanted| s.synapse_type.as_deref() == Some(wanted));
            !(pair && role_match)
        });
        if fold != 0.0 {
            for n in &mut pruned.neurons {
                if n.uuid == to_uuid {
                    n.bias += fold;
                }
            }
        }
        let mut network = compile_creature(&pruned).unwrap();
        records
            .iter()
            .map(|(input, _)| network.activate(input, pruned.output))
            .collect()
    }

    /// The predicted output rows: the cached row after the scan's own sparse
    /// propagation.
    fn predicted_rows(
        network: &CompiledNetwork,
        block: &ActivationBlock,
        cut: &Cut,
    ) -> Vec<Vec<f32>> {
        let ctx = ScanContext::new(network, block, cut).unwrap();
        (0..block.records)
            .map(|r| {
                let mut act = block.row(r).to_vec();
                ctx.propagate(network, &mut act).unwrap();
                let out_start = block.num_neurons - block.num_outputs;
                act[out_start..].to_vec()
            })
            .collect()
    }

    #[test]
    fn a_standard_synapse_cut_matches_the_pruned_creature_exactly() {
        let creature_json = creature(
            2,
            1,
            vec![
                neuron("hidden", "h1", 0.25, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-1", "h1", -0.5),
                synapse("h1", "output-0", 2.0),
            ],
        );
        let records = vec![
            (vec![0.1, 0.2], vec![0.4]),
            (vec![-0.3, 0.7], vec![0.9]),
            (vec![0.0, 0.0], vec![0.1]),
        ];
        let mut network = compile_creature(&creature_json).unwrap();
        let cut = Cut::synapse(&network, &creature_json, "input-1", "h1", 0.35).unwrap();
        let block = ActivationBlock::build(&mut network, creature_json.output, &records).unwrap();
        let delta = scan_cut(&network, &block, &cut).unwrap();
        let truth = pruned_truth(&creature_json, &records, "input-1", "h1", None, -0.5 * 0.35);
        let predicted = predicted_rows(&network, &block, &cut);
        assert_eq!(
            predicted, truth,
            "propagated outputs match the pruned creature"
        );
        assert!(delta.delta_error.is_finite());
        assert!(
            delta.recomputes >= block.records as u64 * 2,
            "h1 and the output both recompute"
        );
    }

    #[test]
    fn an_if_branch_cut_in_the_untaken_branch_changes_nothing_exactly() {
        let creature_json = creature(
            1,
            1,
            vec![
                neuron("hidden", "cond", 0.0, Some("IF")),
                neuron("hidden", "out", 0.0, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                typed_synapse("input-0", "cond", 1.0, "condition"),
                typed_synapse("input-0", "cond", 2.0, "positive"),
                typed_synapse("input-0", "cond", -2.0, "negative"),
                synapse("cond", "out", 1.0),
                synapse("out", "output-0", 1.0),
            ],
        );
        // x > 0 always: the positive branch is taken. Cutting the
        // negative-branch edge must produce an exact zero delta and stop
        // before downstream.
        let records = vec![(vec![0.5], vec![1.0]), (vec![1.0], vec![2.0])];
        let mut network = compile_creature(&creature_json).unwrap();
        let cut = Cut::synapse_role(
            &network,
            &creature_json,
            "input-0",
            "cond",
            Some("negative"),
            0.0,
        )
        .unwrap();
        let block = ActivationBlock::build(&mut network, creature_json.output, &records).unwrap();
        let delta = scan_cut(&network, &block, &cut).unwrap();
        assert_eq!(delta.delta_error, 0.0, "untaken branch: exact zero");
        assert_eq!(delta.exact_zero_stops, 2, "both records stop at the IF");
        assert_eq!(
            predicted_rows(&network, &block, &cut),
            (0..2)
                .map(|r| {
                    let start = r * block.num_outputs;
                    block.outputs[start..start + block.num_outputs].to_vec()
                })
                .collect::<Vec<_>>(),
            "outputs unchanged"
        );
    }

    #[test]
    fn a_condition_cut_that_flips_the_if_matches_the_pruned_creature() {
        let creature_json = creature(
            1,
            1,
            vec![
                neuron("hidden", "cond", 0.0, Some("IF")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                typed_synapse("input-0", "cond", 1.0, "condition"),
                typed_synapse("input-0", "cond", 2.0, "positive"),
                typed_synapse("input-0", "cond", -3.0, "negative"),
                synapse("cond", "output-0", 1.0),
            ],
        );
        // x = -0.5: condition -0.5 → negative branch. Cutting the condition
        // edge leaves the IF with condition sum 0 → still the negative branch
        // via the >0.0 tie rule, so the pruned creature's outputs are the
        // ground truth for the (drop, no fold) model.
        let records = vec![(vec![-0.5], vec![1.5]), (vec![0.5], vec![1.0])];
        let mut network = compile_creature(&creature_json).unwrap();
        let cut = Cut::synapse_role(
            &network,
            &creature_json,
            "input-0",
            "cond",
            Some("condition"),
            0.0,
        )
        .unwrap();
        let block = ActivationBlock::build(&mut network, creature_json.output, &records).unwrap();
        let delta = scan_cut(&network, &block, &cut).unwrap();
        let truth = pruned_truth(
            &creature_json,
            &records,
            "input-0",
            "cond",
            Some("condition"),
            0.0,
        );
        assert_eq!(
            predicted_rows(&network, &block, &cut),
            truth,
            "propagated outputs match the pruned creature"
        );
        assert!(delta.delta_error.is_finite());
    }

    #[test]
    fn a_minimum_winner_change_propagates_exactly() {
        let creature_json = creature(
            2,
            1,
            vec![
                neuron("hidden", "min", 0.0, Some("MINIMUM")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "min", 1.0),
                synapse("input-1", "min", 1.0),
                synapse("min", "output-0", 1.0),
            ],
        );
        let records = vec![(vec![0.5, -0.5], vec![-0.5]), (vec![-0.5, 0.5], vec![-0.5])];
        let mut network = compile_creature(&creature_json).unwrap();
        // Cut input-0 → min with μ = 0.1: on record 0 the winner flips from
        // -0.5 to 0.1.
        let cut = Cut::synapse(&network, &creature_json, "input-0", "min", 0.1).unwrap();
        let block = ActivationBlock::build(&mut network, creature_json.output, &records).unwrap();
        let delta = scan_cut(&network, &block, &cut).unwrap();
        let truth = pruned_truth(&creature_json, &records, "input-0", "min", None, 0.0);
        assert_eq!(
            predicted_rows(&network, &block, &cut),
            truth,
            "propagated outputs match the pruned creature"
        );
        let _ = delta;
    }

    #[test]
    fn an_unimplemented_aggregate_fails_loudly() {
        // A future core release may add an aggregate this propagator does not
        // implement; the guard refuses it rather than estimating. HYPOT (code
        // 35) can no longer be compiled at this core pin, so the guard is
        // exercised with a hand-built neuron in the propagator's own terms.
        let neurons = [NeuronData {
            bias: 0.0,
            start_synapse: 0,
            num_synapses: 1,
            squash_type: 35, // the deprecated HYPOT aggregate code
            is_constant: false,
        }];
        let synapses = [SynapseData {
            weight: 1.0,
            from_index: 0,
            synapse_type: 0,
        }];
        let act = [0.5f32, 0.0f32];
        let err = recompute_neuron(&neurons, &synapses, &act, 1, 1, None).unwrap_err();
        assert!(err.to_string().contains("not implemented exactly"), "{err}");
    }

    #[test]
    fn scan_cuts_runs_every_cut_in_parallel_with_results_in_order() {
        let creature_json = creature(
            2,
            1,
            vec![
                neuron("hidden", "h1", 0.25, Some("IDENTITY")),
                neuron("output", "output-0", 0.0, Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "h1", 1.0),
                synapse("input-1", "h1", -0.5),
                synapse("h1", "output-0", 2.0),
            ],
        );
        let records: Vec<(Vec<f32>, Vec<f32>)> = (0..40)
            .map(|i| (vec![i as f32 * 0.01, -i as f32 * 0.005], vec![0.4]))
            .collect();
        let mut network = compile_creature(&creature_json).unwrap();
        let block = ActivationBlock::build(&mut network, creature_json.output, &records).unwrap();
        let cuts = vec![
            Cut::synapse(&network, &creature_json, "input-0", "h1", 0.2).unwrap(),
            Cut::synapse(&network, &creature_json, "input-1", "h1", 0.35).unwrap(),
            Cut::neuron(&network, &creature_json, "h1", 0.0).unwrap(),
        ];
        let parallel = scan_cuts(&network, &block, &cuts);
        assert_eq!(parallel.len(), cuts.len());
        for (i, result) in parallel.iter().enumerate() {
            let sequential = scan_cut(&network, &block, &cuts[i]).unwrap();
            let delta = result.as_ref().unwrap();
            assert_eq!(
                delta.delta_error.to_bits(),
                sequential.delta_error.to_bits(),
                "parallel row {i} matches the sequential scan"
            );
            assert_eq!(delta.recomputes, sequential.recomputes, "row {i}");
        }
    }

    #[test]
    fn a_phantom_edge_fails_loudly() {
        let creature_json = creature(
            1,
            1,
            vec![neuron("output", "output-0", 0.0, Some("IDENTITY"))],
            vec![synapse("input-0", "output-0", 1.0)],
        );
        let network = compile_creature(&creature_json).unwrap();
        let err = Cut::synapse(&network, &creature_json, "input-0", "no-such", 0.0).unwrap_err();
        assert!(err.to_string().contains("no neuron"), "{err}");
    }
}
