# Sweep substitution cost after the shared cleanup migration (Issue #299)

Before/after timing of the sweep's constant-substitution visits across the
migration that replaced Ockham's local dead-source cascade with NEAT-AI-core's
whole-creature `cleanup_creature_with` (Issue #295, PR #298).

**Verdict: a material regression on substitution visits.** On this fixture a
substitution visit took 238–294 ms after the migration against 162–173 ms
before it, 38–82% slower. Ablation visits showed no difference outside the
noise. The regression is accepted, not reduced; see
[Trade-off](#trade-off).

All timings were taken on a shared, parallel host and are indicative only.
They gate nothing, and no end-to-end or authoritative-scorer speed is inferred
from them.

## Revisions

| Role | Commit | neat-core |
| --- | --- | --- |
| Pre-PR base | `a922aa8f66390070e274dfc881255f61a0bad281` (PR #297 merge) | `v0.27.2` (`d80aa363ba99e85d61b140f2f124b7e519449dfe`) |
| Merged migration | `014dc512e2846b89ba657a1d897f11fcea3514a5` (PR #298 merge) | `v0.27.2` (`d80aa363ba99e85d61b140f2f124b7e519449dfe`) |

Between the two trees only `ockham/src/{ablation,collapse,merge,stats,substitute}.rs`,
docs and the crate version (0.1.113 → 0.1.114) differ. The neat-core pin, the
rest of `Cargo.lock` and `ockham/examples/sweep_fill_bench.rs` are identical.

## Configuration

- Host: Linux 6.18.15, 7 CPUs, shared with other jobs (1-minute load average
  1.8–7.4 during the runs).
- Toolchain: rustc 1.99.1 (58cf8f9c3 2026-10-13), cargo 1.99.1.
- Build: `cargo build --release --locked`, the repository's
  `.cargo/config.toml` (`-C target-cpu=native`), one shared `CARGO_TARGET_DIR`.
  Both binaries were built first; no build ran during any measurement.
- Workload (`sweep_fill_bench.rs`): 6 inputs, 7,000 TANH hidden neurons, 40
  MEAN hubs, 1 output — 7,041 neurons, 49,040 synapses. 8 in 10 hidden neurons
  feed only a MEAN hub. 400 visits, sweep seed 42, every visited neuron given
  mean 0.25.

## Committed bench: `sweep_fill_bench`

Three rounds, alternating which revision ran first. Every round proposed 400
candidates from 400 visits.

| Round | Base ms/visit | Merged ms/visit | Base `clone()` ms | Merged `clone()` ms |
| --- | --- | --- | --- | --- |
| 1 (base first) | 201.97 | 222.28 | 2.67 | 3.19 |
| 2 (merged first) | 98.50 | 154.06 | 3.28 | 2.23 |
| 3 (merged first) | 181.24 | 190.93 | 6.60 | 3.35 |

Raw output, round 1 base:

```text
forest creature: 7041 neurons, 49040 synapses, 8/10 hidden feed an aggregate
400 visits: 400 candidates in 80.787s (201.97ms per visit)
creature.clone(): 2.67ms each (980800)
```

Round 1 merged:

```text
forest creature: 7041 neurons, 49040 synapses, 8/10 hidden feed an aggregate
400 visits: 400 candidates in 88.911s (222.28ms per visit)
creature.clone(): 3.19ms each (980800)
```

Rounds 2 and 3 were captured through `grep -E 'visits|clone'`, so only these
lines were kept (their first line was the same `forest creature:` line):

```text
== round 2 014dc51 load average: 3.44, 5.73, 5.31
400 visits: 400 candidates in 61.624s (154.06ms per visit)
creature.clone(): 2.23ms each (980800)
== round 2 a922aa8 load average: 3.27, 5.27, 5.18
400 visits: 400 candidates in 39.401s (98.50ms per visit)
creature.clone(): 3.28ms each (980800)
== round 3 014dc51 load average: 3.32, 4.98, 5.08
400 visits: 400 candidates in 76.371s (190.93ms per visit)
creature.clone(): 3.35ms each (980800)
== round 3 a922aa8 load average: 3.21, 4.60, 4.94
400 visits: 400 candidates in 72.494s (181.24ms per visit)
creature.clone(): 6.60ms each (980800)
```

The merged revision was slower in every round, but the base's own spread (98–202
ms/visit) is wider than the gap, so the mixed per-visit figure alone does not
settle the question.

## Per-kind breakdown

The committed bench reports one figure for the whole batch. To separate
substitution visits from the rest, a probe (below, not committed as an example)
reuses the bench's `forest_creature` and `stats_for` unchanged and calls
`fill_batch(&creature, &stats, 1)` once per visit, timing each visit and keying
it by the candidate's `CandidateKind`. Two rounds, alternating order:

| Round | Kind | Visits | Base ms/visit | Merged ms/visit |
| --- | --- | --- | --- | --- |
| 1 (base first) | `Constant` | 320 | 161.50 | 294.23 |
| 1 (base first) | `Ablation` | 80 | 104.90 | 120.76 |
| 2 (merged first) | `Constant` | 320 | 173.24 | 238.39 |
| 2 (merged first) | `Ablation` | 80 | 118.93 | 109.08 |

Raw probe output, with the load average printed before each run:

```text
== a922aa8 load average: 3.92, 4.38, 4.82
Constant: 320 visits, 161.50ms per visit
Ablation: 80 visits, 104.90ms per visit
== 014dc51 load average: 3.33, 4.12, 4.70
Constant: 320 visits, 294.23ms per visit
Ablation: 80 visits, 120.76ms per visit
== 014dc51 load average: 1.79, 3.25, 4.30
Constant: 320 visits, 238.39ms per visit
Ablation: 80 visits, 109.08ms per visit
== a922aa8 load average: 2.09, 3.01, 4.13
Constant: 320 visits, 173.24ms per visit
Ablation: 80 visits, 118.93ms per visit
```

All 320 hub-fed visits are constant substitutions on both revisions, and all 80
output-fed visits are ablations. Substitution visits were slower after the
migration in both rounds, by 82% and 38%: about 65–133 ms more per visit, or
roughly 21–43 s more per 400-visit batch of this shape. Ablation visits moved
in both directions, within the noise.

Probe `main` (append to a copy of `sweep_fill_bench.rs` with its `fn main`
removed):

```rust
fn main() {
    let creature = forest_creature(6, 7_000, 40);
    let stats = stats_for(&creature);
    let order: Vec<String> = creature.neurons.iter().filter(|n| n.neuron_type == "hidden")
        .map(|n| n.uuid.clone()).take(400).collect();
    let mut sweep = Sweep::new(&creature, 42);
    sweep.order.retain(|uuid| order.contains(uuid));
    let mut per: Vec<(String, usize, f64)> = Vec::new();
    let mut visits = 0;
    while visits < 400 {
        let t = Instant::now();
        let (c, s) = sweep.fill_batch(&creature, &stats, 1);
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if c.is_empty() && s.is_empty() { break; }
        visits += c.len() + s.len();
        let key = c.first().map(|c| format!("{:?}", c.kind)).unwrap_or_else(|| "skip".into());
        match per.iter_mut().find(|(k, _, _)| *k == key) {
            Some(e) => { e.1 += 1; e.2 += ms; }
            None => per.push((key, 1, ms)),
        }
    }
    for (k, n, ms) in &per {
        println!("{k}: {n} visits, {:.2}ms per visit", ms / *n as f64);
    }
}
```

## Reproduce

```sh
W=$(mktemp -d)
git fetch --depth=1 origin a922aa8f66390070e274dfc881255f61a0bad281 014dc512e2846b89ba657a1d897f11fcea3514a5
for c in a922aa8f66390070e274dfc881255f61a0bad281 014dc512e2846b89ba657a1d897f11fcea3514a5; do
  mkdir -p "$W/${c:0:7}" && git archive "$c" | tar -x -C "$W/${c:0:7}"
  (cd "$W/${c:0:7}" && CARGO_TARGET_DIR="$W/target" cargo build --release --locked --example sweep_fill_bench < /dev/null)
  cp "$W/target/release/examples/sweep_fill_bench" "$W/bench-${c:0:7}"
done
# Measure only after both builds finish; alternate the order between rounds.
"$W/bench-a922aa8" < /dev/null
"$W/bench-014dc51" < /dev/null
```

For the per-kind figures, save the probe as `ockham/examples/kinds299.rs` in
each extracted tree, build it the same way with `--example kinds299`, and run
both binaries alternately.

## Contention limits

- The host ran other jobs throughout; the base's committed-bench figure varied
  twofold between rounds. Every number here is one sample per round, not a
  distribution, and none is a quiet-machine measurement.
- The probe times each visit including the sweep's own bookkeeping, so its
  per-visit figures are not directly comparable with the committed bench's
  batch figure.
- The probe does not profile inside the visit. The extra substitution cost is
  attributed to the cleanup change by elimination: it is the only code that
  differs between the two revisions on that path.
- Owner step: repeat both benches on a quiet machine, several rounds each, to
  pin the size of the regression.

## Trade-off

The migration's purpose (Issue #295) was one cleanup implementation in the
family, owned by NEAT-AI-core. Core's `cleanup_creature_with` walks the whole
creature on every call, where Ockham's removed cascade looked only at the
substituted neuron's dead sources, so a substitution visit now pays a
whole-creature cleanup. In return the substitution gets core's exact `IF`
resolution, canonical ordering and support-constant handling, and Ockham keeps
no second copy of those rules.

That cost is accepted rather than reduced here: core keeps ownership of the
cleanup, and the screen and the full-corpus scorer still judge each candidate.
Reducing it belongs in the canonical implementation (for example a cleanup
bounded to the neurons a rewrite touched), not in a returned Ockham-local
cascade.
