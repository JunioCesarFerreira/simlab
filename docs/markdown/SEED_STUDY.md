# Seed Study

How many simulation seeds an instance needs, measured instead of assumed. A
study holds everything but the seed fixed, runs each solution of a panel once
per seed, and reports how every metric varies and how many seeds each objective
needs.

Open it from the sidebar (**Seed Study**, `/seed-study`). The analysis is in
[`pylib/seed_study.py`](../../pylib/seed_study.py), the run in
[`mo-engine/lib/strategy/seed_study.py`](../../mo-engine/lib/strategy/seed_study.py)
and the routes in
[`rest-api/api/endpoints/seed_study.py`](../../rest-api/api/endpoints/seed_study.py).
The design, and the measurements that shaped it, are in
[SEED_STUDY_PROPOSAL.md](SEED_STUDY_PROPOSAL.md).

## Two questions, two numbers

| Question | Symbol | Depends on | Use it to |
|---|---|---|---|
| How many seeds to **report** the value of one solution within ±5%? | `n*` | The noise of that solution | Publish a value |
| How many seeds to **rank** solutions with reliability 0.90? | `m*` | The noise relative to the differences between solutions. Needs a panel | Configure an optimisation |

The two can differ by orders of magnitude. On P1, with 156 individuals and 43
seeds, `latency` needed `n* = 244` but `m* = 6`; `energy` 3 and 8;
`throughput` 11 and 4.

Those numbers were measured in October 2026, with firmware v1 and the mobility
as it was before 2026-11-22 (a mote now repeats its own path). They show how
far apart the two questions are; they are not a recommendation. Neither number
is a property of the system: each holds for the instance, duration, firmware,
image and aggregator of its study, and the page states that scope next to it.

## Running a study

| Field | Default | Notes |
|---|---|---|
| Problem instance | | A saved problem. |
| MAC protocol, firmware | The newest firmware of the protocol | **One per study.** Only firmware with a valid manifest is offered, and the study's data conversion is the manifest's ([FIRMWARE_MANIFEST.md](FIRMWARE_MANIFEST.md)). A panel that mixes protocols counts the protocol as a difference between solutions; on a csma+tsch experiment it explained 82% to 95% of the variation of the objectives, which would make `m*` far too small. To optimise the MAC gene, run one study per protocol and keep the larger `m*`. |
| Duration | 180 min | Every conclusion holds for this duration only. |
| Solutions | Panel of 20 | Random, feasible, and distinct once their firmware is resolved. Below 10, `m*` swings too much between panels. A single solution answers how it varies, not how many seeds an optimisation needs. |
| Seeds | 30, generated | Or imported: `{ "seeds": [...] }` or a bare list, the format the launch wizard exports. 3 to 500. |
| Objectives | `latency`, `energy`, `throughput`, by their mean | Metrics of the firmware's conversion. Use the aggregators the optimisation will use: the study evaluates that estimator. |
| Targets | 95%, ±5%, 0.90 | Can change on the result page without simulating again. |
| Control repeats | 2 | Repeats of the first seed on every solution, 0 to 5. With 0, nothing checks the study's premise (see the control, below). |

Before starting, the form shows the exact number of simulations and a time
estimated from recent runs of the same duration. A study is limited to 100
solutions and 5,000 simulations.

A random panel stands for the start of a search. Solutions from a converged
front are more alike and can need more seeds; to study them, send them through
the API (`panel.source = "provided"`).

## Reading the result

**Alerts come first.** Above everything, the page states what would undermine
the study: a control that diverged, results that are missing, seeds that are
not independent, or more than one worker image.

**The control.** The study assumes the seed is the only source of variation, so
repeating a seed must repeat every number. If it does not, the distribution is
not the seed's. The repeats run in a generation of their own, tagged
`seed_study: {role: "control"}`, and stay out of the distributions.

**Each metric gets a status** before any statistic is taken:

| Status (API code) | Meaning |
|---|---|
| ok (`ok`) | Usable. |
| extrapolated (`extrapolated`) | `n*` is past the seeds that ran. |
| indicative (`indicative`) | `n*` is more than three times the seeds that ran, or fewer than 10 ran. Read it as an order of magnitude. |
| constant (`constant`) | Does not change with the seed. When it is always zero, it carries nothing. |
| measurement defect (`overflow_suspect`) | Values past 2⁵⁰: an unsigned subtraction wrapped around, even if a run's mean diluted it. No recommendation. |
| near zero (`near_zero_mean`) | The interval of the mean contains zero, so a relative error means nothing. Give an absolute one. |
| no precision target (`not_applicable`) | A `min` or `max` aggregator: the expected extreme moves with the number of seeds. The Precision chart shows how. |
| beyond the sample (`beyond_sample`) | Resampling did not reach the target within the seeds that ran. |
| too few (`too_few`) | Not enough seeds yet. |

Metrics with identical values are grouped under one name (in firmware v1,
`latency` and `rtt_latency` read the same column).

**What a number of seeds allows:**

| Seeds | Output |
|---:|---|
| < 10 | Values, mean, S. `n*` is indicative. |
| ≥ 10 | Intervals. |
| ≥ 30 | The shape of the distribution, and `n*` as an estimate. |
| ≥ 29, 59, 299 | Distribution-free upper limit of p90, p95, p99. |

### What the seed reaches

Read this before taking a low variation as robustness. In
`juniocesarferreira/simulation-cooja:v1.1`:

| Source | Reach of the seed |
|---|---|
| Boot delay, up to 1 s per mote | The whole seed. |
| Firmware PRNG, `srand((unsigned short)(seed + moteID))` | **Only 16 bits.** |
| Radio, UDGM with success ratio 1.0 | **None**: no random loss. |

So a study measures internal variability (boot order, backoff, jitter and the
collisions they cause), not the variability of a channel. A low CV means the
result is stable *in this radio model*. Another image can give a seed another
meaning, so a study only holds for the image it ran on.

Seeds that share their low 16 bits are still not equivalent. Cooja keeps per
mote only the `data`, `bss` and `common` sections of the mote library, so the
state of libc's `rand()` is shared between motes, and the boot order comes from
the whole seed. On P1, with one solution and 20 triples `s, s+1, s+65536`, 21
of 22 rank correlations between the pairs showed no resemblance; the exception
(`total_sent`, ρ ≈ 0.45) does not survive a correction for 22 tests. Twenty
triples only detect a strong resemblance, so generated lists still keep their
low 16 bits at least 64 apart, which costs nothing, and an imported list that
does not is accepted with a caution.

## Method

Each seed is an independent replication of a simulation with a fixed horizon,
so nothing is removed as warm-up. The analysis is a pure function of the
per-seed values: same data and `analysis_version`, same numbers. Resampling
draws from a generator derived from the seed list.

**To report a value.** For a half-width `h = γ'|ȳ|`, with `γ' = γ/(1+γ)`:

```text
n* = min { i ≥ 2 : t(i−1, 1−α/2) · S / √i ≤ h }
```

The adjustment bounds the error relative to the *true* value: if
`|ȳ−μ| ≤ γ'|ȳ|`, then `|ȳ−μ|/|μ| ≤ γ'/(1−γ') = γ`. Next to `n*` the page shows
its range from the BCa interval of S, Stein's two-stage total, and a
distribution-free second opinion: the probability that `k` resampled seeds land
within the same half-width. On a panel, the recommendation is the median across
solutions, with p90 and the maximum, because the noise varies widely between
solutions (its CV changed 47-fold in the P1 data). For `J` objectives that must
hold together, the confidence is `1 − α/J` (Bonferroni).

| Aggregator | Criterion |
|---|---|
| `mean` | `n*` |
| `median`, `trimmed_mean` | Resampling only, with the real estimator |
| `min`, `max` | None: the target moves with the number of seeds |

**To rank solutions.** A crossed random-effects model per metric,
`y = μ + aᵢ + bₛ + eᵢₛ` (solution, seed, residual), gives by generalizability
theory:

```text
Eρ²(m) = σ²ₐ / (σ²ₐ + σ²ₑ/m)          ranking solutions that share seeds
Φ(m)   = σ²ₐ / (σ²ₐ + (σ²_b + σ²ₑ)/m)  comparing against an absolute threshold
m*(ρ)  = ⌈ ρ/(1−ρ) · σ²ₑ/σ²ₐ ⌉
```

Intervals come from the pigeonhole bootstrap, which resamples solutions and
seeds. The model assumes one variance for every solution, which the data does
not have, so the page also shows the Spearman correlation between rankings from
two disjoint sets of seeds. It assumes nothing, and it is the answer for
aggregators other than the mean. The similarity of the Pareto fronts from such
sets is only a diagnostic: with many near-ties, membership keeps changing after
the ranking has settled.

## What the system refuses to do

- **Choose seeds by their results.** The page never offers "best seeds". Using
  fewer seeds means the first `m` of a list whose order was fixed before any
  result. The seed's own effect was at most 0.5% of the variation, so there is
  nothing to find, and a selection would bias the evaluation.
- **Remove outliers.** They are marked and stay in every calculation.
- **Extend a study by looking at it.** Adding seeds until an interval is narrow
  enough lowers its real coverage.
- **Treat a study as universal.** Every recommendation carries its scope.

## API

| Route | |
|---|---|
| `POST /seed-studies/` | Queue a study. Answers with the cost and the diagnosis of the seed list. |
| `GET /seed-studies/` | Every study, with its progress. |
| `GET /seed-studies/estimate?duration=` | The mean time of recent runs of that duration. |
| `GET /seed-studies/{id}?confidence=&relative_error=&reliability=&absolute=` | The study and its analysis, as of now. `absolute` is `metric:value,...`. |
| `GET /seed-studies/{id}/metrics/{metric}?chromosome=` | One metric of one solution, with what its charts need. |
| `GET /seed-studies/{id}/solutions` | The instance and the panel's solutions as they ran, to draw them. |
| `GET /seed-studies/{id}/values.csv` | Every value, as `chromosome, seed, order, metric, value, status, simulation_id`. |

```json
{
  "name": "p1 · 30 seeds",
  "problem": { "name": "problem1", "...": "as the wizard exports it" },
  "source_repository_options": { "csma": "<id>" },
  "duration": 180,
  "seeds": { "mode": "generated", "count": 30, "master_seed": 20261030 },
  "panel": { "source": "generated", "size": 20, "random_seed": 7741 },
  "objectives": [{ "metric_name": "latency", "goal": "min", "aggregator": "mean" }],
  "targets": { "confidence": 0.95, "relative_error": 0.05, "reliability": 0.9 },
  "control_replicates": 2
}
```

- **Seeds** can be imported:
  `"seeds": { "mode": "imported", "values": [...], "file_name": "..." }`.
- **A given panel** is `"panel": { "source": "provided" }`, with
  `"chromosomes": [...]`.
- **Without `data_conversion_config`**, the study uses the firmware's.
  Objectives must be metrics of the conversion, and the firmware rules of
  [FIRMWARE_MANIFEST.md](FIRMWARE_MANIFEST.md) apply.
- **A `synthetic` block**, as in an experiment, runs the study without Cooja,
  and those firmware rules are not checked.
- **Refusals** come as a 422 naming the reason: an unknown field, more than one
  firmware, or a limit exceeded.

A failed seed is repeated once with the same seed, which the simulator's
determinism makes harmless. If it fails again, the study goes on and reports
what is missing. It tells failures of the infrastructure apart from failures of
the run: a run can fail because of its seed, and then the distribution only
covers the seeds that finished.

## Validation

- **Interval coverage** and the recovery of known variance components are
  checked by Monte Carlo in
  [`pylib/tests/test_seed_study.py`](../../pylib/tests/test_seed_study.py).
- **Parity** of the vectorised aggregators with `AGGREGATOR_DISPATCH`, so the
  study evaluates what the engine computes.
- **`m*` from the P1 data.** The values 6, 8 and 4 and the variance shares were
  reproduced from the 43-seed data during development (proposal §4.3 and its
  appendix). That data lives outside this repository, so the test only fixes
  the arithmetic: shares of 0.64 and 0.36 give `m* = 6`.
- **End to end without Cooja.** A synthetic study with `noise_std = 0.02`, 20
  solutions and 30 seeds returned S ≈ 0.02, σ_e ≈ 0.02 and σ_b ≈ 0, through the
  API, the engine and the master-node.
- **Determinism beyond P1.** Studies on P2 and P3 reproduced every metric on the
  repeated seed. P4 has no saved instance yet; the control of its first study
  will answer for it.
