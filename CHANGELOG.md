# Changelog

All notable changes to this project will be documented in this file.  
This project follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased] — Objectives bound to what the firmware measures

An objective is a metric of the data conversion, and a metric reads a column the
firmware prints. Any missing link used to become NaN in every run, found only
after a generation; and a v1 and a v2 firmware mapped to the two protocols put
different quantities, under the same column names, on one Pareto front.

### Added

- **Firmware manifest** (`simlab-metrics.json`): each firmware declares its
  contract, MAC, node/time/hops columns, time unit, printed columns and the
  metrics an experiment starts from. The four shipped firmwares have one; no v1
  file was edited. See [docs/markdown/FIRMWARE_MANIFEST.md](./docs/markdown/FIRMWARE_MANIFEST.md).
- **`pylib/firmware_contract.py`** and its GUI copy `lib/firmwareContract.ts`,
  which run the same cases (`pylib/tests/fixtures/firmware_contract_cases.json`).
- `POST /sources/{id}/manifest`, and `manifest` / `manifest_error` on every
  repository, read whenever its files change.
- `util/backfill_firmware_manifest.py`, for repositories registered before.
- The firmware snapshot records each repository's `contract` and `mac`.

### Changed

- **A firmware without a valid manifest cannot be chosen**: the wizard, the seed
  study and the benchmark do not list it, and the API refuses it.
- `POST /experiments` (batch included), `/seed-studies` and `/scalability`
  refuse, naming every reason, a firmware mapped to the other MAC, a pair of
  different contracts or columns, a metric over a column the firmware does not
  print, and an objective the conversion does not produce. The engine checks
  again before a run starts (not on a resume).
- **Launch wizard**: data conversion is step 4 and objectives step 5; the
  conversion starts from the manifest, with columns chosen among the printed
  ones, and objectives are chosen among its metrics. An objective the chosen
  firmware does not give (`power_mw` on v1) is cleared in place, not removed:
  its replacement keeps the position, because the objectives' order is the
  optimiser's order.
- The node, time and hops columns come from the conversion (`hops_col` is new):
  the CSV converter and the DODAG analysis no longer assume `node`,
  `root_time_now` and `hops`.
- Seed studies and benchmarks without a conversion take the firmware's; the
  fallback they shared read v1 columns.

### Removed

- `gui/simlab/src/services/defaultDataConversion.ts`: the default is the
  firmware's manifest.

---

## [Unreleased] — Measuring how many seeds an instance needs

The number of seeds of an experiment was a guess. Measured on P1 with 156
individuals and 43 seeds, it is two different questions: reporting the latency
of one solution within ±5% takes about 244 seeds, and ranking solutions with
reliability 0.90 takes 6. With the 2 seeds of most experiments so far, the
reliability of the ranking is 0.70 to 0.83.

### Added

- **Seed Study page.** Runs a panel of solutions under a list of seeds, generated
  or imported, and shows the distribution of every metric, the seeds needed to
  report a value (`n*`) and to rank solutions (`m*`), and the scope both hold in.
  Targets can change without simulating again. See
  [docs/markdown/SEED_STUDY.md](./docs/markdown/SEED_STUDY.md).
- **`seed_study` strategy**, a batch that chooses a panel of distinct feasible
  chromosomes, records them as they run, and repeats the first seed in a
  generation of its own to test determinism.
- **`/seed-studies` routes**, with validation, an analysis computed on demand and
  cached by its results, and a long-format CSV export.
- **`pylib/seed_study.py`**: reproducible seed lists, stable by prefix and apart
  in the low 16 bits the firmware sees; intervals, Stein's two-stage form and a
  resampling curve for the real aggregator; generalizability analysis of a
  crossed panel.

### Changed

- **`scipy` is a dependency of the REST API**, for the statistics of the analysis.
- The seeds file parser is shared by the launch wizard and the seed study.
- `generation_repo.latest_per_seed` exposes the one-result-per-seed rule, keyed
  by `int(seed)` with legacy documents kept apart, so the aggregation and the
  seed study read runs the same way; batch subclasses can choose their
  chromosomes through `_input_chromosomes`.

---

## [Unreleased] — A result is its own attempt's, and a status is the services'

### Changed

- **A result that comes back after its decision is kept, never published.**
  A run whose timeout was reached while its host was silent could not be
  stopped, so its simulation was failed and its worker held; when the run
  finished anyway, its testlog kept the worker held until a person cleared
  it, and nothing collected it. The health cycle now collects it, when the
  run directory names the held attempt, by the same steps as any collection.
  It attaches it to the `Error` simulation — testlog, CSV, metrics in
  `partial_metrics` and a `late_result` record — and clears the hold. A
  follower whose publication is refused because the simulation was
  abandoned, or its attempt expired, keeps its result the same way instead of
  discarding it. A takeover by another attempt still discards. The write is
  `SimulationRepository.keep_late_result`. It is conditional on `Error`, on a
  failure that is this attempt's or was revoked, and on nothing being
  attached yet. The simulation routes return `late_result`, and the GUI shows
  it on the simulation. The collection half of `run_cooja_simulation` is now
  `_collect_result`, shared by both.
- **Running an experiment again archives the run that finished.** Put back to
  `Waiting` from `Done`, `Error` or `Cancelled`, an experiment continues from
  its last generation. Its `start_time` used to be rewritten, while the first
  run's firmware snapshot and runtime metrics were kept and read as the new
  run's. The move (`ExperimentRepository.run_again`) now appends the finished
  run to `runs`, in the same conditional write: its window, status, message,
  `resumed_at`, firmware snapshot and runtime metrics, numbered from 1. It
  also clears those fields, so the next run captures and collects its own. A
  capture or a collection still in flight completes into the run it was
  claimed for: claims carry a `claim_id`, and a collection claims a window, on
  the current run or on the archived one that has it. The delete cascade
  removes every run's artifacts. `GET /experiments/{id}` returns `runs`; the
  firmware routes, the firmware ZIP and the runtime-metrics series take
  `?run=K`; the GUI shows an **Earlier runs** card.
- **`PATCH /generations/{id}/status` is removed.** A generation's status is
  decided from its simulations, so no status is a client's to set there, and
  no client — the GUI, `pareto-analysis`, `util`, the `debug/requests`
  examples — called it.

### Fixed

- **A result is collected only from a run directory that names its attempt.**
  Every attempt on a worker shares one directory, and nothing said whose run
  was in it. A follower kept reading `run.pid`, `run.exit` and `COOJA.testlog`
  after another attempt launched there, and the reconciliation after a restart
  adopted whatever the directory held. Either way, another simulation's
  result could have been published as this one's; the same container
  registered twice is the known way in. Each launch now writes `run.attempt`
  before it starts anything. The adoption after a restart, the following, the
  resume, the copy kept aside and the download all check it — the download
  *after* the bytes arrive. Another attempt's name fails the simulation and holds the
  worker (`ForeignRun`, `termination_unknown`), with nothing collected,
  stopped or cleared. A directory from before the tag names nobody and is
  handled as before.
- **A recycled pid is no longer a live run, nor a target.** After a container
  restart the numbers in `run.pid` and `run.pgid` are handed out again — `sshd`
  can get one — and `kill -0` cannot tell. A live check could then hold a
  worker for good, and a stop could signal an unrelated process group. Each
  launch records the boot id and the start time of the group leader and of the
  command (`run.ident`). A number whose start or boot differs is read as gone,
  does not block the next launch, and is never signalled; a leader number that
  changed hands also proves its group is empty.
- **A pid read that overtook the launch.** The launch runs in the background,
  so the read of `run.pid` could find the previous run's pid and record it as
  this run's. The pid is now accepted only beside this attempt's tag, and a
  directory that never shows the tag is an unconfirmed launch (worker held,
  not released).
- **Status routes.** `PATCH /simulations/{id}/status` and
  `PATCH /generations/{id}/status` wrote any status from any status. A
  simulation now accepts only `Error` from `Running` — abandoning a run whose
  host is gone for good. That write also revokes the attempt and closes the
  generation if it can. The generation route is gone (see *Changed*). The
  rules of the remaining routes live in `rest-api/api/status_rules.py`: 400
  for an invalid id, 422 for a service's status, 409 for a move not allowed
  from the current status, and a conditional write.
  `SimulationRepository.update_status`, the unconditional `$set` behind the
  simulation route, is replaced by `abandon()`.
- **An outcome met by the collection retry escaped its handlers.** The retry
  over a new session runs inside the handler of the first collection failure,
  so what it raised — an unconfirmed stop, a lost ownership, an unrecorded
  result, and now a directory of another attempt — reached none of the
  handlers after it. The simulation was not marked, the worker was not held,
  the release in `finally` handed it back to the pool, and the exception ended
  the runner thread. `SimulationRunner._settle_control` now settles these
  outcomes in one place, for the first collection and for the retry.
- **The stale-reservation sweep could expire a published result.**
  `expire_attempt` wrote `Error` with no status guard, unlike `mark_error`. A
  reservation stays `reserved` while its run goes on if the write promoting it
  failed; a run that published `Done` just before the sweep freed the
  container would then have been turned into `Error`. It now refuses a `Done`
  simulation.
- **Creation in any status.** `POST /experiments/` and `POST /simulations/`
  stored the status they were sent, so a client could create a `Done`
  simulation, a result no run produced. Both now require `Waiting`.
- **`util/recover_result.py --original`** refuses a directory that names
  another attempt, instead of fetching a later run's testlog as this result.
- **P3 in the launch wizard** names the minimum-degree (`g`) repair that the
  adapter runs after the k-coverage and connectivity repairs.
- **Per-seed aggregation** (`GenerationRepository.get_simulations_metrics_by_individual`):
  the key was annotated with `Any`, which was not imported. Results are now
  keyed by `int(seed)`, the unit the completeness record counts in, and
  documents without a seed are kept apart, so their keys cannot collide with a
  seed's.
- **Power or connection loss** (`master-node/README.md`): the procedure said
  nothing marks a remote run failed while its host is silent. That holds for
  the reconciliation after a restart, not for a master-node that stayed up:
  its runner keeps counting `SIM_TIMEOUT_SEC` while disconnected, fails the
  run and holds the worker until its late result is kept (see *Changed*).
  A local run that left no testlog carries the recovery message, not
  the unconfirmed-result one. A host gone for good is now abandoned through
  the simulation status route.
- **Runtime metrics** (`docs/markdown/RUNTIME_METRICS.md`): the series are
  selected by time window and labels, so overlapping experiments count each
  other's load; `Cancelled` is not collected automatically. Each run now has
  its own block (see *Changed*).
- **Firmware traceability**: each run now has its own snapshot (see
  *Changed*).

### Added

- **[Status lifecycle](docs/markdown/STATUS_LIFECYCLE.md)**: diagrams of the
  statuses of experiments, generations and simulations, with who makes each
  transition and what a client may change.
- **`master-node/tests/test_detached_shell.py`**: the remote shells run under
  `/bin/sh` against real processes — a recycled pid, a recycled group leader,
  another boot, a directory of another attempt.

---

## [Unreleased] — A wait on an unreachable host says so

### Changed

- **Runs waiting on a host that does not answer are reported as a wait.** The
  master-node logged one `could not be reached` warning per container per
  cycle, which read like a failure. It now logs one summary per pass — host,
  number of runs, longest wait — saying nothing has failed and that these
  simulations are not to be marked failed by hand. The per-container line is
  `info` and carries the host and how long the run has been going.
  `ReconcileReport` gains `waiting`.

### Added

- **Operational procedure for a power or connection loss**
  (`master-node/README.md`): what happens to local and remote simulations,
  what the engine does with the replicas that were lost, and what not to
  touch.

---

## [Unreleased] — The documentation says what the code does

### Fixed

- **Docs that still described the behaviour before these fixes.** The READMEs
  no longer say the GUI labels the duration in seconds; they list `batch` and
  the scalability benchmark among the strategies, and say a batch's benchmark
  is evaluated by the master-node. RUNTIME_METRICS no longer says the sweep
  fails to collect `unavailable`/`failed` runs. FIRMWARE_METRICS says an
  uncomputable metric is named in `system_message`. SYNTHETIC_MODE says an
  invalid synthetic configuration closes its generation at once. The status
  table of the NSGA metrics audit says the CLIs read objectives by name and
  measure the set `/hv-gd` measures. The nginx README no longer says the
  scripts' API-key defaults differ.
- **Smaller gaps.** The master-node layout lists `scheduler/workload.py`;
  `pylib/README.md` lists `trajectory.py` and says which mote is the root
  when none runs `sink.c`. The problem READMEs describe P4's random
  generation and mutation as the code does. PROVENANCE_GUIDE names
  `process_experiment` instead of a line number.

---

## [Unreleased] — The request examples run

### Fixed

- **`post-nsga3-experiment-p3.json` produces the objectives it declares** and
  gives its seed under `random_seeds`; the engine read neither. A test now runs
  every `post-*` example through the engine's checks.

---

## [Unreleased] — The offline indicators equal the GUI's

### Fixed

- **The CLIs measure the set `/hv-gd` measures.** They measured each
  generation's offspring while the API and the GUI default to survivors.
  `--population` (`survivors` by default, `offspring`, `archive`) follows the
  endpoint, and the generations now publish their `survivors`.
- **Objectives are read by name.** Stored vectors were paired with
  `--objectives` by position: another order, or a subset, gave wrong numbers
  without an error. An unknown name stops the tool.
- **A synthetic experiment is measured against its analytical front by
  default**, under the endpoint's conditions, and a permuted request is measured
  in the declared order, aligned with that front.
- **`lib/stats.py` computes the 95% interval with Student's t**; the normal
  quantile understated it by 31% with five runs.

Checked on three NSGA-III runs (engine, API and disposable MongoDB): every
series of `compute_hv_gd.py` equals `/hv-gd`'s, for the full set and for a
reordered subset.

---

## [Unreleased] — Host tools work from where they are run

### Fixed

- **`firmware/upload-firmware.py` runs from any directory.** It looked for the
  repositories in the working directory and failed with `Directory ... not
  found` anywhere but `firmware/`.
- **The host-side utilities reach MongoDB by default.** Their default URI named
  the replica set (`?replicaSet=rs0`), whose member address only resolves
  inside Docker; they default to `?directConnection=true`, as `gridfs_compact.py`
  already did. The services keep theirs.
- `run_pareto_analysis.py` defaults to the API key of `docker-compose.yaml`, as
  the other scripts do.

---

## [Unreleased] — A strategy that cannot start says why

### Fixed

- **An experiment whose strategy fails to start says why.** It ended in `Error`
  with no message and no end time, so the reason was only in the engine's log
  and the telemetry skipped it. The experiment now carries the exception in
  `system_message` and an `end_time`.

---

## [Unreleased] — The API serves topologies and guards its writes

### Fixed

- **`GET /files/simulations/{id}/topology` serves the picture.** It called
  `simulation_repo.get_topology_pic_file_id`, which did not exist, and answered
  500; the tests mocked it. The repository finds the picture on the
  simulation's individual.
- **A running experiment cannot be put back to `Waiting`.** The engine started
  it a second time. A client may cancel what waits or runs and put what ended
  back to `Waiting`; `Running`, `Done` and `Error` are the engine's. The write
  is conditional on the current status.
- **Writes are limited to what a client owns.** `PUT /experiments/{id}` took any
  field, the firmware snapshot included; it renames. `PUT /simulations/{id}`
  could rewrite a result; it annotates (`system_message`). The status of a
  generation or simulation must be one of the five.
- **A benchmark's plan is returned** on reading an experiment
  (`parameters.benchmark`), and still taken only from `POST /scalability/`.

---

## [Unreleased] — Telemetry retries, and averages only numbers

### Fixed

- **The sweep retries `unavailable` and `failed` collections.** Its query did
  not project `runtime_metrics`, so it never forced past the claim, which
  refuses an existing block: those runs were picked up every pass and never
  collected.
- **A NaN sample no longer makes an average NaN.** It stays in the raw
  artifact and is left out of the summary, which counts it in
  `non_finite_samples`.

---

## [Unreleased] — A run that delivered nothing is a result

### Fixed

- **A run in which no report reached the root no longer fails at collection.**
  Its log converted to a CSV of one blank line, which reading back rejected
  (`EmptyDataError`): the run went through the collection retry, ended in
  `Error` with `unfetched_result`, and its testlog was not kept. The converter
  writes an empty file, and the run is published `Done` with its counts and
  `node_coverage` at 0, the other metrics NaN, and its testlog kept.
- **A metric that could not be computed is named.** It is still stored as NaN,
  and the simulation's `system_message` lists it.
- **A synthetic simulation with an invalid configuration closes its
  generation** at once, instead of after the health cycle's 300 s grace.

---

## [Unreleased] — P3 repairs the degree

### Fixed

- **A P3 mote short of `g` neighbours gets them.** After the k-coverage and
  connectivity repairs, the operators switch on the nearest candidates within
  reach of each such mote, until none is short or none is left. Every candidate
  switched on is next to a connected mote, so coverage and connectivity hold. A
  mote with too few candidates around it stays infeasible and is penalised, as
  before. The stored P3 runs (g = 1) are unaffected.

---

## [Unreleased] — Mobile motes move as their paths say

### Fixed

- **Each mobile mote repeats its own path for the whole simulation.** Cooja's
  Mobility plugin replays the positions file with the period of its longest
  trajectory, so a mote with a shorter path stood at its end until the longest
  one finished (in the shared scenario, a 43-s path waited ~70 s per cycle).
  The file spans the least common multiple of the periods when that is shorter
  than the simulation, and the whole simulation otherwise: about 285 KB stored
  per simulation instead of 2 KB for the stored scenarios.
- **`is_closed` is honoured.** A closed path whose segments do not end where
  they begin returns to its start in a straight line, in the coverage sampling
  and in the simulation (`pylib/trajectory.py`). Five stored P2 mobile nodes are
  closed and open; the others are ellipses, which close by themselves.

The CSC files of 622 stored simulations regenerate byte-identical, and the
first pass of every mobile mote in their positions files is unchanged.

---

## [Unreleased] — The GUI launches P4 and labels what it shows

### Fixed

- **P4 can be designed and launched in the GUI.** The export wrote none of the
  fields P4 needs. The sink is the base, the candidates are the stops and the
  targets the sensor motes; a form takes the scalars. The export writes the
  sojourns (base first, any stop reachable from any other, the motes each stop
  sees), and a P4 chromosome is exported with the base at both ends. Import does
  the reverse. `gui/simlab/src/services/__tests__/fixtures/p4-export.json` is
  checked by the GUI's tests and run by the engine's.
- **P3's `g`** has a field, exported as `g_required`.
- **Simulated duration is labelled in minutes**, which it is: launch wizard,
  comparison table and benchmark form said seconds.
- **The totals count generation 0.** *Completed generations* read 11 / 10 at the
  end of a 10-step run, and *expected* simulations was one population short.
- The *pm_tau* hint says what it is: the probability that a child's whole
  dwell-time vector gets noise.

---

## [Unreleased] — P4 runs

### Fixed

- **P4 accepts JSON.** `assert_problem` required tuples, and JSON and BSON give
  lists, so every P4 experiment created through the API failed at start.
- **The mobile sink is the RPL root.** The Cooja builder made the first fixed
  mote, a sensor, mote 1, which runs the root firmware and whose lines the log
  reader takes as the root's. The mote whose source is `sink.c` is mote 1 now,
  fixed or mobile. For P0–P3 the files are byte-identical: 622 stored
  simulations regenerated with the old and the new code. In Cooja, a P4 run's
  mobile root received reports from all 12 sensors of the example.
- **Routes stay on the mobility graph.** The repair appended the base after the
  first invalid move, even where that last move did not exist. It returns to
  the base by the shortest walk over the adjacency, within `max_route_length`.
- **Sojourn ids must equal their indices**, as the route assumed; a mismatch is
  refused instead of mapping genes to the wrong stops. `max_route_length` and
  `tau_bounds` are validated.
- **Buffer and data rate are enforced.** A route that never collects a mote, or
  lets a buffer overflow between two collections, is penalised instead of
  simulated. Energy stays a measured objective, not a constraint.
- The request example `debug/requests/post-nsga3-experiment-p4.json` is a valid
  P4 instance, with `random_seeds`.

---

## [Unreleased] — Table 3 measures what separates the methods

### Changed

- **IGD+ replaces Coverage.** Coverage was C(A, R) against the true DTLZ2
  front, 0 by construction: no feasible point dominates a Pareto-optimal one.
- **Methods are compared with an unpaired test.** `igd_p_vs_native` is the
  two-sided Mann–Whitney U and `igd_a12_vs_native` the Vargha–Delaney Â12; the
  paired Wilcoxon paired runs that share only a seed number.
- **Population and divisions depend on M**, as in Deb & Jain: the population is
  the smallest multiple of four above the number of directions. One setting
  (12 divisions, 92 individuals) gave 455 to 6188 directions for M ≥ 4.

---

## [Unreleased] — P3 enforces its constraints

### Fixed

- **An infeasible P3 individual is penalised instead of simulated.** The
  adapter had no penalty, so a mask cut off from the sink or leaving a target
  under-covered ran and competed on its objectives. It now gets
  `1e9 × (1 + deficit)`, as in P1 and P2.
- **`g_required` is read** (optional, default 1, the sink counts as a
  neighbour); a mote with fewer neighbours makes the individual infeasible.
- **The repairs no longer undo each other.** The k-coverage repair ran after the
  connectivity repair and could switch on a sensor out of reach. It runs first
  now; both only switch candidates on.
- **The random generation judges connectivity with the sink.** Two sensors
  joined only through the sink were rejected, and a group out of its reach was
  accepted.

The stored P3 runs are unaffected: all 639 distinct individuals of the two P3
experiments, and every item of their fronts, are feasible under the new rule.

---

## [Unreleased] — Table 3 compares the three NSGA-III alike

### Fixed

- **`regenerate_table3.py` runs.** It imported `deap.tools._hypervolume`,
  which DEAP 1.4.4 does not have. HV is now exact with `moocore`, as on the
  platform.
- **The three runners vary alike.** pymoo mutated 1/n² of the variables
  (`PM(prob=1/n)` is per individual) instead of 1/n, picked parents at random
  and removed duplicates; DEAP had no mating selection. All three now use a
  binary tournament on rank, SBX 0.9 per pair and 0.5 per variable, mutation
  1/n per variable, and keep duplicates.
- **The three are measured on the same set.** pymoo returned part of the
  first front of the combined population, taken before survival (127 points
  for a population of 92 at M = 5); the others, the whole population. Each
  runner returns its final population, and the indicators use its
  non-dominated set.
- **HV is comparable between methods.** Its reference point came from each
  run's own worst point; it is 1.1 × the DTLZ2 nadir for all, as `/hv-gd`.

---

## [Unreleased] — The baseline runs one simulation per container

### Fixed

- **The baseline no longer sends a simulation to a busy container.** When any
  run ended, the next simulation went to the next container in the round-robin,
  busy or not. Two JVMs then shared a directory: reproduced with real Cooja runs,
  3 of 5 logs differed from the same bundle run alone. Each container now takes
  the next simulation only once its own has ended.
- **A run that hits `SIM_TIMEOUT_SEC` is stopped.** The limit ended the local
  `ssh` only, and the JVM ran on into the next simulation and past the end of
  the script. It is applied in the container now, and a failed run is followed
  by killing what is left there.
- **A failed run no longer gets the previous run's log.** The container is
  cleaned before each run, as the master-node does, and each run writes its exit
  code to `.exit`; the console counts the simulations that exited 0 with a log.
- **`docker-compose.baseline.yaml` publishes SSH on 127.0.0.1 only.** The login
  is root/root, and it was reachable on every interface.
- `prepare_workload.py --duration` is described in minutes, which it is.

---

## [Unreleased] — A batch can be created through the API

### Fixed

- **`POST /experiments/` creates a batch.** The model dropped
  `parameters.chromosomes` and `parameters.random_seed` and required an
  `algorithm` that batch does not read, so the strategy could only be used by
  writing to MongoDB. For the other strategies `algorithm` is still required and
  the two keys are still dropped.
- **A batch can be read back.** `GET /experiments/{id}` and `/full` left both
  keys out, and answered 500 for a batch stored without `algorithm`, as did the
  campaign holding it. The answer now always has `algorithm`. Scalability
  benchmarks also show their `random_seed`.

### Added

- **Batch input is checked when created** (`pylib/batch_input.py`): a list, gene
  shapes per problem, the seed and a source for each MAC gene. The engine read a
  missing mask as no relays and a bit of 2 as not installed, and found a mask of
  the wrong length only with the generation open.

---

## [Unreleased] — An empty algorithm block runs on the defaults

### Fixed

- **`parameters.algorithm: {}` no longer fails at start** with
  `AttributeError: ... '_rng'`. `build_adapter` handed the random generator
  over only with a non-empty configuration; it always does now.

---

## [Unreleased] — Cancelled stays cancelled

### Fixed

- **Cancelling a scalability benchmark stops it.** It never read the status,
  ran every wave and wrote `Done` over `Cancelled`.
- **No strategy writes a status over `Cancelled`.** A cancellation that came
  while a generation was being processed, or while a run was resuming, was
  overwritten. The engine's status writes are now conditional
  (`update_unless_cancelled`).
- **A deleted experiment stops too**, instead of waiting for a generation that
  will never close, or creating more.

---

## [Unreleased] — The mo-engine releases what finished experiments held

### Fixed

- **A finished experiment gives back its threads and connections.** Its change
  streams never returned. They now end within about a second of the strategy
  stopping (`watch_collection(should_stop=...)`), also when a start fails. A
  strategy that finished before it began watching is no longer restarted by it.
- **Topology pictures are drawn by two threads**, not by one per individual,
  which kept every pending canvas in memory at once.
- Measured with 50 experiments in a row: 8 threads and 6 MongoDB connections
  at the end (before: 406 and 306), 308 MB (before: 1.8 GB). A burst of 80
  that reached 4 GB stays at 352 MB.

---

## [Unreleased] — An engine killed at any write resumes the same run

### Fixed

- **A generation cut while being enqueued is finished on resume.** NSGA-II/III
  and batch evaluated the fragment as if it were whole or waited on it for
  ever; a benchmark did the same with a wave; random search refused it. All
  now write what is missing and nothing twice, and end identical to a run
  that was never killed. A fragment that cannot be reproduced (the code or the
  experiment changed since) ends in `Error`, saying what differs.
- **A generation with nothing to simulate is closed on resume** in NSGA-II/III
  and batch: killed before closing it, the engine left it `Waiting` for ever.

---

## [Unreleased] — A resume keeps the evidence behind every vector

### Fixed

- **NSGA-II/III no longer turn a penalty into a measurement on resume.** The
  infeasible, analytical and reused individuals of the generation in flight
  were rewritten as `unknown` and used. They are read back with their own
  evidence, and what rests on simulations is derived from them again, so a
  refusal (a 1e12 placeholder) stays refused.
- **A resumed batch keeps its penalties.** They were not read back, and were
  replaced by the refusal placeholder.
- A resumed run now stores the same documents and the same front as one never
  interrupted. No experiment of these strategies in the reference database was
  ever resumed, so no stored result is affected.

---

## [Unreleased] — Placement compares like with like, and a benchmark runs at N

### Fixed

- **`earliest_completion` no longer starves the pool after a change of
  workload.** A worker had one mean held time for every kind of job, and kinds
  differ by up to 70x here. After long runs, the first worker to run a short job
  looked up to 100 times faster than the rest, which were then held back and
  never measured again. The estimate is now kept per workload (firmware,
  simulated duration, network size to within a factor of two), and one older
  than 24 hours is sampled again. A busy worker's remaining time is that of the
  job it runs.
- **A scalability wave runs at its N.** Its simulations are never held for a
  faster worker: only capacity and machine limits can make them wait.
- **A wave that did not run at N is not a measurement.** It is reported invalid
  with the concurrency it reached, and does not extend the tested range.
  - The benchmark of 2026-11-22 (`scalability · p1-ind1`) ran at most two
    simulations at once: 56 of its 65 waves are no longer counted.
  - The five earlier benchmarks in the reference database ran every wave at
    N, and their analysis is unchanged.

Deploy the master-node and the mo-engine together. The estimates start empty,
so each worker is sampled once per workload after the deploy.

---

## [Unreleased] — One strategy per experiment when the engine starts

### Fixed

- **An experiment `Waiting` when the mo-engine starts is no longer started
  twice.** The engine claimed it, which makes it `Running`, and then resumed
  everything `Running`, itself included: two strategies drove one experiment,
  with duplicate generations, lost objectives or a run that never ended. What a
  previous process left `Running` is now read before anything is started.
- **An experiment created while the engine starts is no longer missed.**
  `Waiting` was scanned before the change stream was listening, so what was
  created in between waited until the next restart (12 of 16 experiments in
  the reproduction). The scan now runs once the stream is open, and again when
  it reopens: `watch_collection` takes an optional `on_open` for that.

---

## [Unreleased] — Random search resumes the run it was running

### Fixed

- **A restart of the mo-engine no longer breaks a random search.** The resume
  restored neither the population nor the next index, the archive or the random
  stream: the next generation collided with the last index, and the results in
  flight never became objectives. It now continues the interrupted run exactly:
  same individuals, simulations, evidence and final front.
  - Generations record `rng_state` and `enqueue_complete`, and individuals
    record `index`. Older checkpoints remain resumable: their draws are
    repeated to position the stream.
  - A generation that closed while the engine was down, or whose enqueue had
    nothing to simulate, is processed at startup.
  - A generation cut in the middle of its enqueue is refused, with the reason in
    `system_message`, instead of finishing on fewer evaluations.
  - A run that is never interrupted is unchanged. The four random-search runs
    in the reference database were never resumed and are not affected.

---

## [Unreleased] — Problem 2 counts the sink as coverage

### Fixed

- **In P2 the sink now covers the trajectory, as in P1.** The coverage matrix
  held only the candidates, so a point within range of the sink alone counted
  as uncovered: the same geometry could be feasible in P1 and infeasible in P2.
  The sink is now an always-active column of the matrix. It is not a gene, and
  the chromosome and its hash are unchanged.
  - **Effect on a verdict:** coverage can only stay equal or rise. An instance
    whose trajectory only the sink reaches accepts a network without relays.
  - **Effect on a search:** the greedy coverage repair no longer counts as gain
    what the sink already covers, so it can activate different candidates. The
    same seed therefore does not reproduce a P2 run made before this change,
    even where no verdict changes.
  - **Stored results:** recomputed over the eight P2 experiments in the
    reference database (2,357 individuals): no coverage value and no
    feasibility verdict changes. `p2-sc nsga3 1seed` stays infeasible: four of
    its 404 samples are out of range of every candidate and of the sink.

---

## [Unreleased] — Firmware v2 runs several times faster in Cooja, same output

### Changed

- **The v2 firmware's neighbour and route tables hold 64 entries instead of the
  Cooja platform's 300** (`NBR_TABLE_CONF_MAX_NEIGHBORS`,
  `NETSTACK_MAX_ROUTE_ENTRIES` in the shared `project-conf.h` of
  `rpl-udp-csma-v2` and `rpl-udp-tsch-v2`).
  - **Why it was slow:** on every tick, Cooja copies a mote's whole RAM into the
    native library and back. A 180-minute TSCH run spent 87% of its time on that
    copy. The tables made up most of that RAM: a TSCH node's `.bss` falls from
    272 KB to 118 KB.
  - **The output does not change.** Five instances replayed with both builds
    printed the same mote lines at the same simulation times: three TSCH and two
    CSMA, 26 nodes each, 180 simulated minutes. The repository's build also
    produces the same binaries as the build that was validated.
  - **Speed:** under the load of eight production simulations, a TSCH run took
    816 to 1,167 s, against about 100 minutes for the 300-entry build. Most of the
    old build's slowness came from memory-bandwidth contention, so the gain is
    smaller on an idle machine.
  - **The output stays identical up to 63 motes, root included.** Past that, a
    full table evicts neighbours. The largest problem in the reference database
    has 53 nodes.
  - Details: `firmware/README.md`, "Simulation speed". Test:
    `test_v2_tables_hold_64_entries`.
  - The change only reaches experiments after the `-v2` repositories are
    uploaded again (from `firmware/`: `python upload-firmware.py rpl-udp-csma-v2
    rpl-udp-tsch-v2`). The upload creates new records next to the old ones, under
    the same name; the new descriptions end in "64-entry tables". v2 experiments
    that already ran keep the old `project-conf.h` in their snapshot. Their
    results are what the new build prints too.

---

## [Unreleased] — Validity guards: NaN, infeasible fronts, the MAC gene, penalty filtering

Found in the repository review of 2026-11-18. None of them affected the stored
results of the papers (no finished simulation has a non-finite metric), but each
one could silently change a future result.

### Fixed

- **A non-finite metric can no longer reach the optimiser.** `statistics` returns
  NaN for an absent or empty column and the master publishes the simulation as
  `Done`; the completeness count took the NaN as present and the aggregate
  averaged it, and the strategies rejected only `None`. A NaN vector is never
  dominated, so it entered front 0 and randomised NSGA-III niching through the
  ideal point. Now a non-finite value is *absent* for the completeness count and
  the seed aggregate (`pylib/db/repositories/generation.py`), and the four
  strategies refuse a non-finite objective (`objective_vector` in
  `mo-engine/lib/strategy/completeness.py`). A vector the strategy had to replace
  by the worst placeholder is now recorded with `refused` and
  `objective_used: false`; before, the record said the placeholder was used.
- **A front made only of penalties is no longer reported as a plain success.**
  Every Pareto item carries `evaluation` (`state`, `objective_used`, `valid`), and
  the experiment carries `pareto_front_validity` (`items`, `valid`, `infeasible`,
  `refused`). When no item is valid the system message says so ("Completed
  WITHOUT a valid solution…"). A P2 run with 100% coverage required had ended
  `Done`, "completed", with 63 front items at ~1e9.
- **The MAC gene is the one that ran.** With a single firmware source the
  strategies kept only the source id and threw away the adjusted chromosome, so
  the stored gene drifted (152 of 210 individuals recorded "TSCH" in a CSMA-only
  P2 run) and two hashes could share one phenotype. The gene is now pinned where
  chromosomes are made (`mo-engine/lib/problem/mac_gene.py`), and batch input is
  pinned on load. Chromosomes read back on a resume are not touched.
- **Penalties are filtered by their evidence, not their size.** The REST
  indicators, `pareto-analysis` and the GUI dropped any vector with an objective
  ≥ 1e8, which also drops a legitimate value (energy already reaches 1.8e7) and
  keeps a placeholder below it. They now read the `completeness` record of an
  individual and the `evaluation` of a Pareto item (`pylib/evaluation_validity.py`,
  mirrored in `pareto-analysis/lib/metrics.py` and `gui/simlab/src/types/simlab.ts`);
  the magnitude rule remains only for documents written before the evidence existed.
  Non-finite vectors are always excluded. Batch infeasible individuals now store
  their `infeasible` record too.

---

## [Unreleased] — Workers held for a simulation that was deleted

### Fixed

- **A worker no longer stays `busy` for good when its simulation is deleted.**
  The resolver of held workers (`resolve_held_workers` in
  `master-node/lib/health.py`) refused to free any worker whose container still
  had a `COOJA.testlog`, to protect an uncollected result. When the simulation
  itself had been deleted, nothing could ever collect those bytes —
  `util/recover_result.py` publishes onto the simulation — so the worker was
  re-probed every cycle and never released. Four workers (`vm1`–`vm4-cooja1`)
  sat like that for a day after their experiment was deleted. The resolver now
  clears the hold when the simulation is confirmed absent. A failed read, a hold
  without a simulation id, or a process still alive keep the worker held as
  before.

---

## [Unreleased] — Firmware v2 and how each metric is obtained

An audit of the firmware every experiment had run so far (`rpl-udp-csma`, 97.5%
of the 29,630 simulations in the reference database, and `rpl-udp-tsch`) found
that several metrics did not measure what their names say. The largest: under
CSMA the root's burst of pings overflowed the MAC's two neighbour queues and
dropped many of them without a log line (78% in the instance replayed in
Cooja); nodes that never got one reported a latency of 0, which the mean
averaged in. On 60 simulations the share of zero rows correlated −0.90 with
`latency`. The three latencies the firmware reported (`rtt_latency`, `r2n_latency`,
`n2r_latency`) could not be compared across MACs: the one-way pair subtracted clocks
that start at each mote's own boot, up to 1 s apart. The other findings, with their
measurements, are in the new document below.

Firmware v1 is not touched: the snapshot of every finished experiment holds its
digests and three papers cite its results. The fixes are a new firmware version.

### Added

- **Firmware v2**: `firmware/rpl-udp-csma-v2` and `firmware/rpl-udp-tsch-v2`. The two
  hold the same sources, byte for byte, and differ only in the MAC in the
  `Makefile`. Compared with v1:
  - The nodes report raw cumulative counters, and the root derives energy and
    per-report deltas from them. A lost report no longer takes the energy of its
    interval with it, the energy is no longer truncated to whole mJ (v1 recorded a
    quarter of the TX energy in the run measured), and it includes the supply
    voltage that v1 left out.
  - **One latency**: the one-way delay of each report, node to root. The node writes
    the Cooja simulation time (`RTIMER_NOW()`, the same on every mote and under both
    MACs) into the report; the root subtracts it from the time the report arrives and
    prints `latency`. The root sends no probes any more, so `rtt_latency`,
    `r2n_latency` and `n2r_latency` are gone, and so is the ping traffic that the
    MACs handled so differently: on one TSCH instance the same firmware with the
    probes delivered 617 reports from 21 nodes, and without them 6,416 from 20.
    The firmware refuses to build outside Cooja, where this clock is not shared.
  - `bytes_tx` and `server_bytes_rx` are cumulative, so their growth is no
    longer always 0. `throughput` counts reports only; v1 also counted the pongs
    (32% of it on average). `hops` counts links, one more than in v1. The columns
    that existed only because of the probes (`node_time`, `total_received`, `bytes_rx`,
    `server_sent`) are gone.
  - Packets carry a type byte and fixed-width fields; the root no longer dereferences
    a null pointer past 100 nodes (the limit is now 200); the report jitter is drawn
    again every period; the node prints its address once.
  - Each record carries `"fw_version":2`.
- **`docs/markdown/FIRMWARE_METRICS.md`**: how each metric is obtained, from the mote
  to the objective, with the default conversion metric by metric, what v1 and v2
  measure, the limitations that remain, what can and cannot be compared between CSMA
  and TSCH (section 8, measured on two topologies replayed under both MACs), and how
  to compare results across versions.
- **`pylib/tests/test_firmware_v2.py`** pins the digests of v1, checks that the two v2
  variants share their sources, that the root prints every column the default
  conversion reads, that there is exactly one latency and it uses the simulation
  clock on both ends, and runs real v2 log lines through the converter and the
  conversion.
- **`upload-firmware.py` takes repository names** (`python upload-firmware.py
  rpl-udp-csma-v2`) and uploads the four repositories when given none.

### Changed

- **The default data conversion has 16 metrics, and says how much of the network the
  others describe.** Out: `rtt_latency`, `r2n_latency`, `n2r_latency`, `total_received`,
  `bytes_rx` and `server_sent`, because the columns they read came from the probes
  (`server_sent` also read `server_received`, so it was a copy of `throughput`). In:
  - `latency` is the **median** one-way delay; `latency_mean` and `latency_p95` keep the
    tail in view. Under TSCH the mean was about four times the median.
  - `power_mw`: mean power of a node that reported, its energy over the node-time that
    energy covers (the root prints the new column `energy_time_ms`). Unlike `energy`, it
    does not grow with how many nodes reported or for how long.
  - `delivery_ratio` (reports received over generated) and `node_coverage` (fraction of
    the sensor nodes heard from at all). Latency, power and hops exist only for the
    reports and nodes these two count.
  - Counters (`throughput`, `total_sent`, `bytes_tx`, `server_bytes_rx`) are summed with
    the new `sum_max`, which counts every report; `sum_last_minus_first` left each node's
    first out, a larger share under TSCH, where a node may deliver a few dozen.
  The wizard's default objectives are now `latency` (median), `power_mw` and
  `throughput`. Applies to experiments created from now on; the stored conversion of
  finished experiments is not rewritten. **With the v1 firmware the latency metrics and
  `power_mw` are NaN under the default conversion** (v1 has `rtt_latency` and no
  `energy_time_ms`): repoint them in steps 4 and 5 of the launch wizard
  (FIRMWARE_METRICS.md §9).
- **New data conversion kinds** in `pylib/statistics.py`: `sum_max`, `ratio_sum`,
  `ratio_sum_max` (a second column in the new `denominator` field) and `node_coverage`.
  The master-node counts the sensor motes in the testlog and passes the number to
  `evaluate_config`, because the CSV has no row for a node that never reached the root.
  `denominator` is declared in the API's `MetricItemDto`; undeclared, validation would
  drop it and the metric would be NaN.
- **The wizard offers the kinds the evaluator knows, and nothing else**
  (`gui/simlab/src/services/metricKinds.ts`). It offered `max`, `min`, `last` and
  `percentile`, which `statistics.py` never had, so a metric using one was NaN without
  failing the run; it did not offer `median` or `quantile`, which it had. No stored
  experiment used the missing ones. A Python test compares the two lists; step 5 shows
  the fields each kind uses (`q`, `denominator`, `scale`) and validates them.
- **`rpl-udp-tsch-v2` uses one shared TSCH cell every 3 slots**
  (`TSCH_SCHEDULE_CONF_DEFAULT_LENGTH 3` in the `project-conf.h` the two v2 variants
  share; CSMA builds do not read it). Contiki-NG's default of 7 congests at this load
  (Investigated, below). A test pins the setting.
- **`firmware/README.md`** describes each firmware directory and lists what v2 changes
  from v1.
- **`SIM_TIMEOUT_SEC` defaults to 10800 s (was 3600)**, in the master-node and in
  `baseline/run_baseline.sh`; `docker-compose.yaml` passes it through, so `.env` can set
  it. With a shared cell every 3 slots, a TSCH simulation of 27 motes and 180 min took
  3,585–3,589 s with 12 running at once (TSCH v1: median 1,058 s), and the first v2
  experiment lost 10 of its first 12 TSCH simulations to the 3600 s limit.

### Investigated

- **Why TSCH nodes go silent** (FIRMWARE_METRICS.md §8.1). Under Contiki-NG's default
  minimal schedule (one shared cell every 7 slots) the queues toward the relays fill up
  while the network forms (6,690 drops for a full queue in one 180-minute run), the
  DAO-ACK misses RPL-lite's retransmission window, and the node repairs locally, drops
  its route and stops reporting; 169 of the 176 long gaps of that run contain such a
  repair. Keepalives wait in the same queues, so nodes also lose synchronisation and
  leave the network. With a shared cell every 3 slots, the value of Contiki-NG's own
  6TiSCH example, there was no full queue, and in six runs (two topologies, three seeds
  each) TSCH delivered what CSMA delivers (all 26 nodes, 886–894 reports per node, 97%
  delivery) at a fifth of the power (12.0–12.4 mW against 64.5), with a median latency of
  86–92 ms against 60–68 ms. With the default, the same runs ranged from 46 to 321
  reports per node.
  Orchestra with its default rules used the least power and delivered less (§8 has both
  tables). `rpl-udp-tsch-v2` now uses a shared cell every 3 slots (Changed, above).

### Not done

- v2 has been validated in Cooja (180-minute simulations of two topologies, three
  seeds each, under both MACs, built without warnings, every default metric finite
  through the real converter) but no experiment had used it at the time of this entry. Moving an experiment
  to v2 changes the objective values, and so may the ordering the optimiser saw;
  replay a sample of v1 individuals under v2 before comparing.

---

## [Unreleased] — Choosing the seed aggregator per objective

The engine has long accepted `parameters.simulation.aggregator` (Ψa) — how the
seeds of one individual become a single objective value — but one function
for every metric, and nothing in the GUI set or showed it, so every experiment
launched from the wizard used the mean. A pessimistic evaluation needs a
different function per metric: the maximum latency, but the minimum
throughput.

### Added

- **A seed aggregator per objective**, `parameters.objectives[i].aggregator`.
  `simulation.aggregator` stays as the default for objectives that do not name
  one, so existing experiments run as before. A metric listed in two
  objectives must use the same aggregator, since per-seed values are collected
  per metric.
- **Seed aggregation in the launch wizard.** Each row of step 4 (*Objectives*)
  picks mean, median, trimmed mean, minimum or maximum *across seeds*. The
  trimmed mean takes a trim per end and says how many seeds it drops for the
  current list — with eight seeds a trim of 0.1 drops none and equals the
  mean. Minimum and maximum say, from the objective's goal, whether the
  individual is judged by its worst seed or its best.
- **The aggregator is shown** on each objective in the experiment detail
  (`mean (default)` when the experiment records none) and in the comparison
  table.

### Changed

- **`POST /experiments/` rejects an invalid aggregator with 422**, naming the
  field. The engine applies them only once the first generation's simulations
  are done, so a typo cost a generation of runs before failing. Unknown
  parameters are rejected too: `{"kind": "trimmed_mean", "trimm": 0.1}` used
  to run as a plain mean.
- **The seed aggregator moved to `pylib/seed_aggregation.py`**, out of
  `statistics.py`, so the API can validate it without installing pandas.

### Fixed

- **Analytical problems (P0) use the configured aggregators.** They always
  averaged the per-seed benchmark values, whatever the experiment said. The
  mean is computed exactly as before.

---

## [Unreleased] — Using a mixed pool efficiently

Measured on the deployment: in the last NSGA-III run with eight VMs of one
machine and a desktop added to the local host, the pool took **121 min against
~109 min estimated for the local host alone**. Two causes, both fixed here:
the VMs' machine was overloaded (its throughput peaks at five simulations at
once and falls after), and the scheduler gave work to slow hosts at the tail
of every generation, leaving the local host idle for 9.6 min on average while
they finished.

### Added

- **`earliest_completion` placement policy**, now what `docker-compose.yaml`
  sets. It plans when the waiting work would finish — each job to whichever
  worker finishes it first, counting when busy ones free up — and places the
  head of the queue only on a worker that plan uses now; otherwise the job
  waits for the faster worker. Waiting is bounded: a run past twice its
  expected time, or with no estimate, is not waited on. New work wakes a
  waiting decision.
- **Per-machine concurrency limits.** Hosts are grouped into physical machines
  — by an explicit `machine` label, else by SSH address, which groups
  port-forwarded VMs — and a limit caps the simulations a machine runs at once
  across all its hosts, for every policy. `GET/PUT /infra/machines`, a
  *Physical machines* card on the Infrastructure page, and a *Physical
  machine* field in the host form.
- **USL per physical machine** on the scalability page. In a wave a machine
  holding `k` simulations ran `k` at once, so its throughput at `k` is `k`
  over its mean held time; each machine gets its own fit, speed relative to
  the fastest, and — when the measurements reach a peak — a recommended limit
  that can be applied from the table.

### Changed

- **The pool-wide USL curve is flagged when machines differ in speed.** It
  assumes interchangeable units; on a mixed pool the dispatcher fills the
  fastest machine first, and past its size the fit reads slower machines as
  contention or coherency. Measured: the batch curve bent at exactly the
  local host's six workers, and the fit called it a peak at 8 (R² 0.57).

---

## [Unreleased] — Reaching hosts reliably

Prompted by a deployment where SSH to every VM worked from a terminal and the
master-node saw none of them. The master-node container had kept the DNS
servers of the network its machine was on when it started; every lookup
failed, and every remote host was counted as failing and taken offline.

### Fixed

- **A name that does not resolve is told apart from a host that does not
  answer.** Hop 1 resolves the name itself, with a 5 s timeout, and raises
  `NameResolutionFailed` saying whether the master-node's resolver did not
  answer or the name does not exist.
- **The master-node's DNS failing is no longer the hosts failing.** While the
  resolver answers for none of the hosts' names, a host reached by name is
  recorded as *not measured* — status, failure count and backoff unchanged.
  One name failing while others resolve is still that host's failure.
- **The last address that worked is used while DNS is down**, for hosts with a
  pinned key only: a different machine at that address fails the pin. Kept on
  the host (`resolved_address`), so it survives a restart.
- **A worker's recent probe is no longer trusted when its host's first hop
  fails in the same turn.** After the VMs' host keys were regenerated, the pin
  refused every session and seven of eight hosts stayed online, each with a
  worker available, until the probe aged out (up to 5 min) — and an
  unreachable host stayed in the pool the same way instead of going offline
  after the failure threshold. Measuring opens no connection: the pool
  re-raises the failure it already has.

### Added

- **Self-restart to renew stale DNS servers** (`DNS_SELF_RESTART`, on by
  default in Docker): after `DNS_RESTART_AFTER_SEC` (300) of a resolver that
  answers nothing, and only with no worker reserved or busy, the master-node
  exits with status 75 and its restart policy starts a new container. At most
  once per `DNS_RESTART_MIN_INTERVAL_SEC` (3600), recorded in the database so
  the guard survives the restart it guards.
- **A master-node heartbeat** (`master_status` collection) with the resolver's
  state. The Topology page reads liveness from it — a master whose hosts are
  all disabled or backing off no longer looks dead — and flags the master in
  amber with a banner when DNS is failing.
- **Hosts sharing an SSH host key are flagged** on the Infrastructure page
  (`shared_host_keys` in `GET /infra/overview`): cloned VM images that kept
  their keys, which pinning cannot tell apart. The banner and the master-node
  README give the commands to regenerate the keys and clear the pins.

### Changed

- **Hosts are checked concurrently** (`INFRA_CHECK_PARALLEL`, 8). Serially, a
  cycle with eight hosts down took 3 min 44 s, delaying the reservation sweep
  and the reconciliation behind it.
- **A health check's handshake times out after 8 s**
  (`INFRA_CONNECT_TIMEOUT_SEC`), banner included; a simulation's connection
  keeps 20 s.
- **A remote host that keeps failing is retried less often**: once offline it
  waits one interval, then two, four, … up to `INFRA_BACKOFF_MAX_SEC` (600 s).
  An operator's check, an access edit or re-enabling the host skip the wait;
  the Topology tooltip shows when the next check is due.

---

## [Unreleased] — Infrastructure topology page

A **Topology** page draws the pool as a graph — master-node, hosts, Cooja
workers — coloured by status and refreshed every 3 s, so a run can be watched
moving through it.

### Added

- **`GET /infra/topology`**: the graph and what runs on each worker — its
  simulation, experiment, generation and seed — in a fixed number of queries
  however large the pool is. The per-worker `/resources/{id}/simulation`
  route was one request per container per refresh.
- **Master-node liveness**, which no document records: its health cycle
  writes `last_check` on every enabled host every cycle, even an unreachable
  one, so when no host has been checked for 120 s the cycle is not running.
  The page says so in a banner.
- **The page**: master on the left, one line per host, each host's workers
  beside it. Status by colour (free, running, degraded/held/withdrawing,
  failing, disabled); each running experiment gets a ring colour, stable
  while it runs, so two experiments sharing the pool are told apart. A panel
  lists the running experiments with their workers per host, including those
  still waiting for one.

Three choices in how it is drawn:

- **Fixed positions**, not a force layout: a picture refreshed every few
  seconds whose nodes move each time cannot be followed.
- **Left to right**, because the pool grows by hosts. A row of hosts across the
  top ran out of width at ten, with every box overlapping its neighbours.
- **Hidden cartesian axes** rather than a fitted view, which scaled x and y
  independently and stretched the symbols into ellipses.

Names and messages in tooltips come from operators and remote machines and
are rendered as HTML by ECharts, so they are escaped.

---

## [Unreleased] — Scalability benchmark (USL)

A new **Scalability** page measures how the simulation infrastructure scales,
by running one simulation at increasing concurrency and fitting the
[Universal Scalability Law](https://www.perfdynamics.com/Manifesto/USLscalability.html)
to the time each wave takes.

### Added

- **A benchmark strategy, `usl_benchmark`.** One chromosome and one seed, run
  in waves of `N` identical simulations for each level `N`, one generation per
  wave. Reusing the generation means the master-node places, runs, recovers
  and closes a wave exactly as it does any optimisation, so what is measured
  is the real path, not a model of it. Repetitions alternate ascending and
  descending order, so a drift in the machines lands on every level instead of
  biasing one end. A wave in which nothing produced a result stops the
  benchmark: the workload does not run, and further waves would only measure
  failures.
- **The workload comes from a saved problem.** The chromosome defined in the
  problem editor when there is one, otherwise one feasible network drawn with
  a fixed seed. It is recorded on the experiment (`benchmark_workload`) after
  its firmware is resolved, so a restart resumes with the same network and the
  recorded chromosome is the one that runs.
- **Two throughputs, both fitted.** *Batch* is `N ÷ makespan`, from the first
  placement of a wave to its last result — what a batch actually costs.
  *Per simulation* is `N ÷ mean held time` (Little's law) — insensitive to one
  straggler, so it isolates contention. The gap between them is the cost of
  the slowest container in the wave.
- **The fit** (`pylib/usl.py`) estimates `λ`, contention `σ ∈ [0, 1]` and
  coherency `κ ≥ 0` by a bounded search with a closed-form `λ`, using NumPy
  only. It reports `N* = √((1 − σ)/κ)` and the throughput there when `κ > 0`,
  the ceiling `λ/σ` when there is no peak, and whether the peak lies inside
  the tested range or is extrapolated. With two levels only, `κ` is held at
  zero and the status says so.
- **API:** `POST /scalability` (validated body; answers with the number of
  waves and simulations before anything runs), `GET /scalability`,
  `GET /scalability/{id}` (waves, both fits and the sampled curve, computed on
  demand so a running benchmark already has one).
- **GUI:** the page proposes levels from the workers that can take work
  (powers of two, then the whole pool), warns when a level exceeds the pool,
  and shows the measured waves, the model, linear scaling and the peak, with
  the extrapolated range shaded. The pool counts only hosts the dispatcher
  will place on: the overview's totals include hosts that are disabled or out
  of contact, and proposing their containers would plan waves that queue.
  The y-axis follows the data rather than the linear reference, so a peak
  stays legible instead of being squashed against the floor.
- **A benchmark's own experiment page** points to its analysis instead of
  drawing Pareto and convergence charts for an experiment with no objectives.

### Changed

- The experiment wizard's metric conversion moved to
  `services/defaultDataConversion.ts`, shared with the benchmark: the
  master-node evaluates metrics after every run, and two copies of that list
  would drift.

---

## [Unreleased] — Distributed Cooja resources

Simulations can now run on Cooja containers hosted on other machines, with the
master-node balancing work across hosts. Everything below is behind the same
`docker compose up`: a single-machine deployment behaves as it did, with its
containers seeded as before.

### Added

- **Host and worker inventory.** A *host* is a machine, a *worker* is a Cooja
  container on it. Both are stored, measured, and managed from the new
  **Infrastructure** page. A host is registered with its SSH access; its
  workers are either discovered through Docker or listed by hand, which is
  what makes a shared machine usable where the SSH user cannot reach the
  Docker daemon.
- **An optional speed-aware placement policy**, `SCHED_POLICY=fastest_then_least_loaded`.
  It restricts the candidate hosts to those within 10% of the fastest measured
  free container and then applies the default rule inside that set, so it is
  identical under saturation and on a uniform pool and differs only where a
  batch loses time: slack on a pool whose hosts differ in speed. Each
  successful run records how long its container was *held* — connection,
  upload, run, collection — as an exponentially weighted mean on the worker.
  Measured on a three-host pool, the same genome with the same seed took
  1.22–1.25x longer on the remote hosts. The trade is stated rather than
  hidden: a genuinely slower host is left idle while a faster one has room,
  which is why the default is unchanged.
- **Placement by absolute load.** Each simulation goes to the host carrying
  the fewest active simulations — a count, not a utilisation ratio, so a host
  with eight containers is not kept saturated while one with two sits idle.
  The decision is serialised in a single dispatcher thread; the executions are
  not.
- **Two-hop SSH.** A container on another machine is reached through a
  `direct-tcpip` channel on that host's own SSH session, so no container port
  has to be published on the network.
- **Credentials sealed in the browser.** A host's SSH credential is encrypted
  against the master-node's public key before it leaves the page, stored
  sealed, and opened only by the master-node. The API cannot open one, and a
  test proves it by sabotaging the crypto library in its environment.
- **Availability measured at two levels.** Docker says whether a container
  exists and runs; an SSH probe says whether it can actually run a simulation
  — it answers, it has a Cooja build, and its JVM runs. Both must agree before
  a worker takes work, and the page says *which* level failed.
- **Detached execution.** Cooja is launched in its own session, so a run
  survives a dropped connection and a master-node restart. On start-up, a run
  still going is adopted and followed; one that finished while the process was
  down has its result collected.
- **Where each simulation ran.** Host, worker, container id, attempt and pid
  are recorded at reservation time and published with the simulation, so the
  chain experiment → generation → individual → simulation now reaches the
  machine — and the distribution of work can be audited from the results.
- **Work distribution on the experiment page.** A card after *Firmware* shows
  what share of a run each host and each Cooja container carried, with the
  outcome split out — a container that took work and returned nothing is the
  case a single count cannot show. Served by
  `GET /experiments/{experiment_id}/placement`, derived from the placement
  each simulation recorded when it was reserved, so it still answers after a
  worker is renamed or removed. The shares are of the **placed** simulations
  and anything never placed is reported separately, so a queue does not
  silently shrink every container's percentage.
- **Replica completeness, from the plan to the page.** Each generation records
  the seeds it intends to run, and the completeness of an individual's
  evaluation is measured against *that* — not against the simulation documents
  that happen to exist, which cannot see a replica whose creation failed.
  Counted by seed rather than by document, so a repeated replica neither looks
  like an extra one nor contributes twice. Published on the individual
  (`completeness`) and shown in its panel, with "not recorded" kept distinct
  from "complete".
- **A policy for an incomplete evaluation**, read from the experiment's
  simulation configuration rather than assumed: `replica_policy`
  (`repeat`/`none`), `max_replica_retries` and `incomplete_objective`
  (`worst`/`accept`). A failed replica is run again with its own seed, as a
  new simulation document so the failure stays on the record.
- **The completeness record names its own hole.** `reason` gives one phrase
  for every state, `absent_seeds` lists the planned replicas that were never
  created and `thin_metrics` the metrics a finished replica came back without.
  The distinction is what the policy can act on: a failed replica has a
  document to clone, while an absent seed and a missing metric have none and
  reach the exhaustion branch on the first pass. Without it, an evaluation
  could read `partial` with `missing_seeds: []` and 2 of 2 replicas, and
  nothing in the document explained why. The engine states the same thing in
  its log, once per generation, naming the evaluations it decided without ever
  repeating them and where they went.
- **A worker that may still be running something leaves the pool, and stays
  out until a container is asked.** Disabling it and letting go of the attempt
  is one write, so a failure of the protective step cannot be followed by a
  release that undoes it — and the reason is recorded on the worker
  (`held_for`), so `release`, `force_release`, `reserve` and every status
  write refuse while it is set. Being disabled kept the *dispatcher* off the
  worker but not the reconciliation, which found a terminal simulation,
  concluded nothing was running and freed it with no probe.
- **A pass that resolves those holds**, every health cycle: it asks the
  container and clears the hold only when there is nothing alive and nothing
  left behind. Without it every lost confirmation — most of them transient —
  would need a person.
- **Every lost launch confirmation is treated the same way.** The launch is
  two round trips, and a connection that drops around either of them says
  nothing about the JVM. Only one of the three failure modes was classified
  before; the others released the worker. A stop that is *confirmed* still
  makes it an ordinary failure.
- **A lease held for the whole of the preparation.** A heartbeat renews the
  reservation while the firmware is fetched and uploaded, so the sweep cannot
  expire it underneath the thread doing the work — renewing only at the two
  ends proved ownership at two instants, and the sweep acts on what is true in
  between. A refused renewal is a definite answer that the reservation is
  gone, and nothing further is sent.
- **A run directory is never cleaned over a live process.** The reservation is
  not evidence that the previous run is over, so the container is asked.
- **An uncollected result is preserved under a name the next run will not
  delete**, and where it is — worker, directory, pid — is written on the
  simulation. When the copy cannot be made, because the second session never
  opened, the worker is **held** instead of released: the original is still
  under the name the next run deletes.
- **A repetition round is claimed before any clone exists**, with the limit in
  the condition of the write, and each clone carries its round. The counter
  used to be written after the clones, so a failure of that write let the
  limit be exceeded.
- **Interrupted retries resume their persisted work.** A `retry_plan` is stored
  atomically with the budget claim. Restarting before the first clone or during
  a partial enqueue resumes that same round, even while earlier clones run.
  Atomic upserts and a unique partial index prevent concurrent duplicates;
  existing results are preserved. All strategies replay `Error` generations
  after restart so the replica policy can finish its work.
- **Preparation deadlines interrupt SCP before releasing the worker.** Renewal
  continues until the transfer unwinds. Ownership checks that fail stop remote
  writes, and short configured TTLs now get a shorter heartbeat as well.
- **Infrastructure forms use native modal dialogs**, with keyboard isolation
  and focus restoration. The layout fits narrow screens, and status text and
  buttons use accessible contrast in light and dark themes.
- **Repeatable fault pilots** in `debug/validation`: real MongoDB process kills,
  SSH/JVM confirmation loss, SCP expiry, conflicting SSH pins and a browser
  workflow with accessibility checks.
- **HTTPS through a reverse proxy**, with GUI, API and Grafana behind one
  entry point and the auxiliary ports bound to loopback.

### Changed

- `NUMBER_OF_CONTAINERS` now **seeds** the local host's workers on first start
  instead of sizing a thread pool. The pool comes from the inventory, and
  discovery maintains it.
- Simulation state is written by one owner. The function that executes a
  simulation reports what it produced; the runner decides what that means.
- Deleting a host or a worker carries its condition in the write, so a
  container reserved between the check and the delete is refused rather than
  removed.
- Host and worker updates are partial by field: a change of port no longer
  replaces the credential, the pinned host key or the second hop's settings.
- **Timestamps are aware UTC end to end.** The collections already wrote it;
  the Mongo client now *reads* it that way (`tz_aware=True`), so an API
  response carries an offset instead of an ISO string a browser resolves in
  its own timezone — a measurement one minute old displayed as being in the
  future. A naive value already stored is read as UTC, which is correct for
  the data that exists: every process that wrote one ran with its clock on
  UTC. No data was migrated.
- **An incomplete evaluation no longer reaches the optimiser as a complete
  one.** This changes results. Before, the objective was the mean of whichever
  replicas finished, with nothing recording the difference. The default now
  repeats the missing replica once and, if it is still incomplete, gives the
  individual the worst objective — an under-replicated individual should not
  compete on equal terms with a fully evaluated one. Set
  `incomplete_objective: accept` for the previous numbers, with the
  completeness recorded alongside.
- **A generation whose replica was repeated closes as `Done`.** Its status
  used to count simulation *documents*, and once a failed replica can be
  repeated a terminal document no longer means the generation failed — the
  original stays on the record with its message, by design, and the repeat is
  a second document. So a generation whose every planned seed had a result,
  and whose every individual read `complete`, still closed in error. The rule
  now counts **seeds**, the same unit completeness uses, so the status and the
  record cannot disagree. Two consequences worth knowing: a planned seed with
  no simulation at all now closes the generation in error, where counting
  documents reported `Done` because the one that existed had finished; and a
  generation that never recorded a plan — every one created before
  `expected_seeds` existed — keeps the old rule exactly, because
  reinterpreting a historical generation is a different decision.
- **A published result is never reclassified.** `mark_error` refuses to write
  over a simulation that reached `Done`: closing its generation is separate
  bookkeeping, and a failure of that write used to mark the finished
  simulation in error.
- **A reused evaluation keeps its evidence.** The genome cache stores the
  completeness next to the objectives, so a genome that reappears in a later
  generation — where it has no simulations of its own to count — is not
  reported as "unknown, used". Measured in a 344-simulation pilot: 38 of 210
  individuals had lost a record that said *complete, 2 of 2*. An analytical
  evaluation and an individual rejected by a constraint are now named as such
  rather than sharing the same word.
- **One result per seed, in the counting and in the mean.** The aggregation
  walked every `Done` document, so two results for one seed weighed it twice
  while the completeness record still said two of two. And a seed whose
  earlier attempt failed while its repeat is in flight is *pending*, not
  failed — deriving pending by exclusion lost the repeat entirely.
- **A measurement has to be about the configuration in force.** The probe's
  version is now a condition of the reservation and of the promotion, not just
  a record: a probe that started before an access edit and published after it
  could leave a worker schedulable on evidence about a path that no longer
  existed.
- **A conflicting host key refuses the session**, instead of being logged while
  the connection that accepted it carried on.
- **A resumed run is asked what became of it before any deadline applies.**
  The time the master-node spent down is not time the simulation spent
  executing.
- **The readiness probe takes Java's own exit status.** It was reading the
  status of a `head` at the end of a pipeline, which succeeds after printing
  the error message of a runtime that is not there.
- **Removing a host is a withdrawal first.** Nothing can be created on or
  placed on a host being removed, so a registration that had already read it
  cannot leave a worker behind without one.
- **Two registrations may not point at the same worker.** Address, port and
  directory are compared across every host before one is accepted. A host is
  identified by its SSH **address and port**, as the connection plan reaches
  it: two VMs behind one gateway (`gateway:2197`, `gateway:2198`) are two
  machines, and their containers may share an internal port. Keying the host
  on its address alone refused such an edit with a 409 naming the other VM's
  worker, and blocked any edit of two workers that already matched.
- **Validation is uniform across the infrastructure routes**: unknown fields
  at the root of a body, textual and fractional ports, booleans sent as
  strings and nulls sent where text is expected are all refused with a 422.
- **Editing a worker's port removes a conflicting override** left by an older
  version of the form, which used to win silently over the port the page
  showed.
- **A worker switched back on no longer reads as disabled.** The occupancy
  bar's administrative segment was keyed on the *status* as well as on the
  `enabled` flag, and the status only leaves `disabled` when the next health
  cycle measures the container — so the bar contradicted the toggle beside it
  for up to a cycle. The bucket now follows the flag, which is the operator's
  decision; `unavailable` became the complement rather than a list of
  statuses, so a state nobody enumerated still lands in a segment instead of
  vanishing from the total; and re-enabling a worker or a host moves it off
  `disabled` to `offline` with *"back in the pool; waiting to be measured"*
  instead of leaving a stale "ready". The bar also says so when its counts
  stop adding up to the inventory, rather than drawing a bar past 100%.
- **Editing a host's access takes its workers out of the pool** until they are
  measured again, and the measurement carries the configuration version it was
  taken under — so a probe that started before the edit cannot validate it.
- **A pinned host key can be replaced administratively.**
  `PUT /infra/hosts/{id}` with `access.host_key_fingerprint: null` puts the host
  back to first contact; a string pins one known out of band. The field was
  accepted, published as nullable and then silently dropped, so the request
  answered 200 and changed nothing — which left no route at all for a
  legitimate key change, because the pin is never overwritten by a connection.
  A document or a boolean is refused with a 422, and the rest of the access
  block, including the sealed credential, survives.

### Removed

- `INFRA_MODE=legacy`, the escape hatch kept during the transition. It was a
  second execution path with its own ownership and termination semantics, and
  keeping it meant every fix had to hold in both.

### Known limitations

- **One master-node.** There is no leader election and no atomic claim of a
  simulation itself, so two dispatchers could place the same work.
  Reservations are atomic per container; that is not the same guarantee.
- **The API key is in the GUI bundle.** Anyone who loads the application can
  read it and call the administrative routes. HTTPS and credential sealing do
  not substitute for user authentication.
- **Runtime metrics cover local containers only.** cAdvisor scrapes this
  machine, so a distributed generation under-reports CPU and memory.
- A failed result collection is retried over a new session. If that also
  fails, the artifacts are copied aside and their location recorded on the
  simulation — but **nothing goes back for them automatically**. The manual
  procedure is `util/recover_result.py`, documented in `util/README.md`: it
  locates the bytes, brings them back without touching the database, publishes
  or discards them, and only then lets the worker go. The order is enforced,
  not advisory.
- **No end-to-end *exactly once*,** and the earlier wording here was itself
  too strong. The attempt guard makes a publication by *another* attempt fail;
  it does not forbid the same attempt from publishing twice. What is
  implemented: a publication by an attempt that lost its container is refused
  and its blobs removed; a repeated publish reuses the same ids; a repeated
  conversion removes the previous blobs first, and leaves one unreferenced if
  that removal fails; a crash between the GridFS upload and the state write
  leaves blobs nothing references, and nothing collects them. The aggregation
  reads one result per seed, so a duplicate `Done` document cannot enter a
  mean twice — that is a property of the query, not of the writes.
- **Removing a host is transactional.** A refusal rolls back all worker
  deletions, cancels withdrawal and reports the blocking cause with 409.
  A retained run/result blocks deletion of both worker and host even after
  quarantine clears the reservation. Repeating removal after a process dies
  during withdrawal completes it without leaving orphan workers.
- **Two registrations for one worker on one host** are refused by a unique
  index as well as by the API check. The same container reached through two
  different *host* registrations is still only caught by the check, because
  the host's address is not in that collection.
- **Repeating a replica reopens a terminal generation**, which touches the
  optimisation loop. It has now run with Cooja: a JVM killed mid-run produced
  `Error` with the run-process diagnosis, the gate claimed round 1, cloned the
  same seed, the clone finished, the generation closed `Done` and the
  individual recorded three attempts for two seeds with one result per seed.
  The completion validation also kills a gate process against real MongoDB
  immediately after claiming and after the first clone, then resumes it in a
  new process without wasting or exceeding the round.
- **A stalled local preparation can still hold its worker.** The preparation
  budget interrupts SSH/SCP and keeps renewing until that operation unwinds.
  Python cannot forcibly stop arbitrary local preparation code; a function
  stuck outside SSH needs to return or the master needs to be restarted.
- **Nothing comes back for a preserved result on its own.**
  `unfetched_result` records the host, worker, container, attempt, directory,
  file and pid. The worker is held until a person decides only when no copy
  could be made; with a copy it returns to the pool. Automating the
  collection is deliberately not done: deciding what a half-collected result
  is worth is not a decision to take quietly.
- **Two registrations for one physical worker are compared over configured
  address strings.** One machine registered twice under the *same* address is
  caught across hosts; the same machine under a DNS alias, through a tunnel,
  or behind a published port is not, and cannot be without resolving names at
  registration time — which can differ from the resolution at connection
  time. The boundary is tested rather than described, so it stays a known
  limit.

---

## [Unreleased] — Firmware traceability per experiment

### Added

- **Firmware snapshot at experiment start.** Source repositories are shared and
  mutable, so a finished experiment could reference firmware that is no longer
  the code it ran. The mo-engine now copies every referenced source file into
  GridFS — owned by that experiment alone — and records name, size and `sha256`
  in a `firmware_snapshot` block on the experiment document. The capture is
  idempotent (atomic claim) and best-effort: `partial`/`failed` states are
  persisted and shown instead of aborting the run. Experiments that reference
  no firmware (synthetic runs) are recorded as `skipped`.
- **API.** `GET /experiments/{id}/firmware` (the snapshot),
  `GET /experiments/{id}/firmware/files/{file_id}/content` (one file, scoped to
  the experiment) and `GET /files/experiments/{id}/firmware/zip` (all files as
  `{repository}/{file}` plus a `MANIFEST.json` with ids and digests). The block
  is also part of `GET /experiments/{id}`.
- **GUI.** A *Firmware* card on the experiment page lists each repository and
  its files with size and short digest, opens any file in the existing
  syntax-highlighted viewer, and downloads a single file or the whole snapshot.
- Documentation: [Firmware traceability](docs/markdown/FIRMWARE_TRACEABILITY.md).

### Changed

- `ExperimentRepository.delete` also removes the firmware copies owned by the
  experiment. The shared source repositories remain untouched.
- `MongoGridFSHandler.upload_file`/`upload_bytes` accept optional GridFS
  `metadata`, used to mark each copy with its provenance.
- `SourceFileViewer` now receives a `load` callback instead of a repository id,
  so the same viewer serves source repositories and firmware snapshots.

### Notes

- Snapshots are **not** backfilled: runs that predate the feature show
  "not recorded", since copying a repository's current state into a past run
  would fabricate provenance.
- The master-node still fetches firmware from the shared repository when
  dispatching simulations; the snapshot is the record of the state at start time.

### Tests

- `pylib`: capture contract (copies, digests, provenance metadata, repository
  deduplication), degraded paths (unreadable file, deleted repository),
  `skipped`/`failed` isolation, idempotency, and the delete cascade collecting
  only the copies — never the shared originals.
- `rest-api`: the three endpoints, including a file outside the snapshot being
  rejected, ZIP contents and manifest, name sanitization, and malformed input.
- GUI: presentation helpers and a render test of the *Firmware* card (listing,
  viewer wiring, downloads, partial/skipped/absent states).

---

## [Unreleased] — NSGA metrics: review corrections

### Fixed

- Restore benchmark axis order before analytical GD, so a ZDT1 request with
  permuted objectives has the same distance as the canonical request.
- Resolve missing survivor sets per generation. `population_sources` reports
  the set used for each generation; `population_source="mixed"` identifies a
  heterogeneous series. Charts label the fallback and each compared run.
- Serialize DEAP's global NumPy RNG context across experiments, including
  restoration on exceptions.
- Persist pymoo NSGA-III's hyperplane normalization in a versioned BSON-safe
  `selection_state` checkpoint. Legacy records remain readable with a warning
  when exact continuation cannot be guaranteed; malformed snapshots fail
  explicitly.

### Tests

- Regressions cover interior/on-front and off-front ZDT1 permutations, partial
  survivor histories with and without cumulative HV, empty survivor sets,
  concurrent RNG contexts and exceptions, and exact resume trajectories for
  all six backends across 72 seed/checkpoint/status combinations.
- Frontend tests cover mixed-population labels and legacy API responses.
- Validation and limitations are documented in
  [NSGA regression validation](mo-engine/tests/regression/README.md#validation-of-integration-fixes).

---

## [Unreleased] — NSGA metrics: endpoint robustness and launch defaults

### Fixed

- **`/hv-gd` read objectives by position while building the reference by name.**
  Individuals store their objectives as a positional list in the order the
  experiment declared them, so any request that reordered or subsetted the axes
  compared one objective against another's reference — asking for `[f2, f1]`
  turned a GD of 0 into 11.31. Requested names are now resolved against
  `parameters.objectives[].metric_name`, and an unknown name returns 422.
- **A subset request used the analytical front of a smaller benchmark.** DTLZ2
  with M=3 read on two axes is not DTLZ2 M=2; a subset now falls back to the
  empirical reference. A *permutation* keeps the analytical front, reordered to
  match — ZDT1 is not symmetric in its objectives.
- **All individuals penalised raised a 500.** `max()` over the empty set; it now
  returns the empty response shape.
- **A synthetic run with no stored `pareto_front` returned empty series** even
  though its analytical front needed none. The early return moved into the
  empirical branch, the only one that needs a stored front.
- **The launch wizard's mutation defaults left the search crossover-driven.**
  `prob_mt = 0.1` and `per_gene_prob = 0.05` compose: over 10 variables that is
  one variable mutated every twenty children. The defaults are now the textbook
  convention — every child mutated, each variable with probability `1/n`.
- **A fixed `divisions = 10` fitted no objective count.** It gives 11 reference
  directions in M=2 — a population of 50 competing for a tenth of the niches it
  could use — and 3003 in M=6. It is now derived from M and the population.

### Added

- `suggestedDivisions` and `expectedMutatedVariables` in `gui/src/lib/nsga3.ts`.
  The wizard shows the expected number of mutated variables per child, warning
  below 0.1, and both launch wizards now warn when the reference lattice is far
  *below* the population — the mirror of the existing H > population warning.
- `docs/markdown/SYNTHETIC_MODE.md`: a protocol-conventions table (HV reference,
  measured population, generation 0, evaluation budget, mutation composition,
  divisions) and a note that SimLab's default SCH1 domain is `[-5, 5]` against
  the `[-10, 10]` common in the literature — a different problem, not a harder
  or easier one in any simple sense.

### Notes

- The mutation default was chosen on measurement, not convention. Over 15 seeds
  and 40 generations the textbook rate is neutral on DTLZ2 (M=3) and large on
  ZDT1: HV 0.619 → 0.802 for NSGA-II and 0.633 → 0.806 for NSGA-III, with the
  seed-to-seed spread cut by a factor of three. **This corrects the phase-2
  reading**, which at 5 seeds and 20 generations suggested the opposite; that
  difference was noise.
- The two mutation probabilities are not redundant at equal products.
  Concentrating mutations in few children is a different search from spreading
  them thinly across all of them.
- The regression baseline is re-frozen at `phase-6`, its defaults tracking what
  the wizard sends. `nsga3-sch1` rises from 16.110 to 16.522 and its worst
  per-step HV drop among survivors falls from 0.229 to 0.041 — the case phase 0
  opened as the one where survivors also dropped sharply is now closed. It was
  the divisions.
- The audit reported `rest-api/tests/test_experiment.py` hanging on
  `TestClient`/AnyIO startup. That did not reproduce here; the suite runs.

---

## [Unreleased] — NSGA metrics: exact generational distance

### Fixed

- **GD reported discretisation error as lack of convergence.** Measured against
  a *sampled* reference front, GD cannot go below that sample's fill distance.
  Points lying exactly on the DTLZ2 front — true GD zero — scored 0.0016 at
  M=2, 0.030 at M=3 and 0.194 at M=6. Raising the sample to 200 000 points
  still left 0.051 at M=6, because the front is an (M−1)-dimensional manifold
  and fill distance shrinks only as `N^(-1/(M-1))`.
  GD now uses the **closed-form distance to the true front**
  (`pylib.benchmarks.front_distance`): the same points score 5·10⁻¹⁷ at every M.
  For DTLZ2 the front is the unit sphere, so the nearest point to any
  positive-orthant `f` is `f/‖f‖`; ZDT1 and SCH1 are plane curves solved to
  machine precision.
- **`compute_hv_gd.py` used a different hypervolume reference from everything
  else.** With `--true-front-bench` it still derived the reference point from
  the observed worst value, while `/hv-gd` and `plot_pareto_results.py` used the
  benchmark's fixed `1.1 × nadir` — so the same experiment reported one HV on
  the CLI and another in the GUI, and no two runs were comparable. It now uses
  the fixed nadir like the others.
- **Indicators were normalised by the sampled reference's extremes**, which fall
  short of the real corners and depend on how the sample was drawn. When the
  benchmark has a known range, normalisation now uses the theoretical
  ideal-nadir pair.

### Added

- `pylib.benchmarks.front_distance` and `pylib.benchmarks.ideal`;
  `moo_metrics.gd_analytical` and an explicit `bounds` argument on `gd`, `igd`
  and `igd_plus`. Mirrored into `pareto-analysis/lib/`, with the parity tests
  extended to the new surface — the CLIs must keep running with no `pylib` on
  the path, so the mirror stays a mirror.
- `/hv-gd` returns `gd_method` (`analytical` / `reference_front`), `gd_formula`
  and `normalization`; the chart caption says when GD escaped the reference
  front's discretisation error.
- `docs/markdown/SYNTHETIC_MODE.md` §7 documents the definitions, the measured
  discretisation table, and why IGD cannot take the same route.

### Notes

- **IGD and IGD+ keep the sampled reference and keep the floor.** They average
  over the reference set itself — that is what makes them measure coverage — so
  there is nothing to substitute. Read them as comparative numbers between runs
  sharing a reference, not as absolute distances.
- The regression baseline is re-frozen at `phase-4`. Hypervolume is unchanged;
  only GD moved, and the size of the move is the discretisation error that was
  being misread. It is 25× on `nsga2-sch1`, whose population gets close enough
  to the front that nearly all the reported GD came from the reference, and
  negligible on ZDT1, whose runs stop far enough away that it never mattered.
  The separate `radial_error` column added in phase 0 is gone: phase 4 promoted
  exactly that quantity to GD, so it became a duplicate.
- The plan's original exit criterion for this phase — "GD below 1e-3 for M=2, 3
  and 6, via a denser sample" — was unreachable and has been corrected in place.
  A Das–Dennis grid projected onto the sphere was also tried and rejected: at
  M=6 with 252 points it is *worse* than the random sample (0.272 vs 0.194),
  because the radial projection is not uniform on the sphere.
- `pareto-analysis` tests needed `requests`, missing from the local venv (CI
  already installed it). 76 tests now run where 24 did.

---

## [Unreleased] — NSGA metrics: determinism and resume

### Fixed

- **The DEAP and pymoo NSGA-III backends ignored the experiment seed.** Five
  identical calls produced five different selections. DEAP shuffles through the
  process-wide `numpy.random` module; pymoo builds
  `np.random.default_rng(None)` — OS entropy — whenever no `random_state` is
  passed, which `np.random.seed` cannot reach. Both are now driven from the
  experiment's `algorithm.random_seed`. The DEAP call runs inside a context that
  seeds the global numpy stream and **restores** it afterwards, so the engine
  does not disturb anything else sharing its interpreter.
  *Correction to the audit report: only the two NSGA-III adapters were affected.
  Rank-and-crowding survival has no random step, so the NSGA-II adapters were
  already deterministic; they are seeded anyway, against future library changes.*
- **Resuming a checkpoint restarted from the wrong population.**
  `_restore_population_state` loaded the previous generation's *offspring* as
  parents. Those documents are Q(t-1), not the survivors P(t-1), so every parent
  environmental selection had kept from an older generation was dropped: 4 to 7
  of 12 in the test scenario. Parents now come from that generation's
  `survivors`.
- **A resumed run drew from a fresh random stream.** Each generation document
  now carries an `rng_state` snapshot, taken at enqueue time — before any draw
  belonging to that generation. Because every library seed derives from the same
  generator, that one snapshot is the whole random state of a run.
- **Population order was lost on resume.** Individuals came back sorted by
  chromosome hash while the live population is in generation order, and the
  mating tournament draws by index — so a reordered population is a different
  search. Individuals now record their `index` within the generation, and the
  restore sorts by it.

### Added

- `mo-engine/lib/strategy/library_rng.py` — seed derivation, the numpy global
  seeding context, and BSON-safe snapshot/restore of the engine generator.
- `Generation.rng_state` and `Individual.index`.
- `IndividualRepository.find_by_experiment_and_ids` — survivor hashes cannot be
  resolved against one generation's documents.
- `mo-engine/tests/test_resume_reproducibility.py` — 4 continuous generations
  against 2 + resume + 2 must produce identical populations throughout, driving
  the real `_generation_enqueue` and `_evolution`.

### Notes

- Experiments started before this change still resume: missing `rng_state` or
  `survivors` logs a warning and falls back to the previous behaviour. A
  survivor with no matching individual document aborts the resume rather than
  continuing on a truncated population.
- `Generation.survivors` is now stored verbatim — in selection order, repeats
  included — because a resume rebuilds the population from it. De-duplicating
  would be harmless for the metrics but would shrink the restored population.

---

## [Unreleased] — NSGA metrics: genetic operators

### Fixed

- **Bounded SBX gave both children the same spread factor**, computed from the
  distance to the *lower* bound. The two children are pushed in opposite
  directions, so each needs the distance to the bound it is heading towards.
  Each child now derives its own factor from the same draw, matching DEAP's
  `cxSimulatedBinaryBounded` exactly. This affects every strategy, the `_deap`
  and `_pymoo` variants included — they replace only the survival step.
- **Native NSGA-III niching was not the canonical algorithm.** Four defects,
  all corrected: normalisation now uses ideal point, extreme points and
  hyperplane intercepts over `St = accepted ∪ truncated front` instead of the
  front's own min/range; association is by perpendicular distance to the
  reference *direction* rather than Euclidean distance to the reference
  *point*; niche occupancy is seeded from the already-accepted individuals
  instead of starting at zero; and niches with no remaining candidate leave the
  minimum-occupancy race, which removes a fallback that picked uniformly at
  random from everything left without even updating the occupancy.
  `associate_to_niches` was dead code in this module and is now the association
  the selection uses.
- **The NSGA-II mating tournament broke rank ties at random**, dropping the
  crowded-comparison operator. Ties now go to the larger crowding distance.
  NSGA-III deliberately keeps the random tie-break: Deb & Jain enforce diversity
  through reference-point niching, not through a crowded tournament.

### Notes

- **DTLZ2 results get worse with the corrected operators, and the cause is
  understood.** The old SBX clipped ~0.54% of children onto the *upper* bound
  (0% onto the lower one — the defect was asymmetric). DTLZ2's position
  variables must reach 0 or 1 to produce the front's corner solutions, which
  dominate hypervolume, so the defect manufactured half of those corners for
  free. The regression persists at 60 and 150 generations and under textbook
  mutation, so it is not a short-budget artifact. The fix stands — the old
  distribution is provably wrong — but **DTLZ2 numbers produced before this
  change depend on that artifact and need recomputing.**
- The crowded mating tournament's mean effect is within the 5-seed noise; what
  it measurably does is raise run-to-run variance on DTLZ2 (M=3), consistent
  with crowding distance being a weak diversity signal beyond two objectives.
- Intercepts follow **pymoo**, not DEAP. DEAP solves the hyperplane in the
  translated space and then divides by `intercepts - ideal`, subtracting the
  ideal point a second time; pymoo returns `ideal + 1/x`, which is what Deb &
  Jain's Eq. (4) describes. A test pins the choice.
- The selected population carries ~4% duplicate slots — a child that reproduces
  a surviving parent exactly enters the union twice. Pre-existing in both
  algorithms and untouched here.

### Added

- `mo-engine/tests/test_sbx_bounded.py`, `test_niching_selection.py` and
  `test_tournament_crowding.py` — parity against DEAP and pymoo, plus one test
  per audit defect.
- `compute_crowding_distances` in `lib.genetic_operators.selection`.
- The regression baseline is re-frozen at stage `phase-2`
  (`mo-engine/tests/regression/baseline.json`, renamed from
  `baseline_pre_fix.json`). Its
  [README](mo-engine/tests/regression/README.md) carries the per-operator
  ablation, the bound-clipping measurements and the pre-fix table.

---

## [Unreleased] — NSGA metrics: the measured population

Corrections derived from the [NSGA metrics audit](experiments/nsga-metrics-audit/README.md).

### Fixed

- **Quality indicators measured the wrong set.** HV, GD, IGD and IGD+ were
  computed over the *offspring* `Q_t` — the children evaluated in a generation —
  because those are the individuals a generation document stores. Environmental
  selection can keep an excellent parent that never reappears among the
  children, so the curves showed a regression while the search was in fact
  holding that parent. `mo-engine` now persists the surviving population `P_t`
  on each generation and `GET /experiments/{id}/hv-gd` measures it by default.
- **The last generation never got an environmental selection.** The stop
  condition in `_evolution` was tested *before* the selection, so the reported
  Pareto front was `ND(P_{t-1} ∪ Q_t)` — a union of up to `2·pop_size`
  candidates no selection had run on — instead of `ND(P_final)` of `pop_size`
  individuals. The selection now runs first for both NSGA-II and NSGA-III. The
  evaluation budget is unchanged: neither path enqueues another generation.
- **"Cumulative" only ever applied to HV.** GD and IGD stayed on the offspring
  whichever view was selected, so the two halves of the panel described
  different sets. All indicators now follow one selector.

### Added

- **`GET /experiments/{id}/hv-gd?population=`** — `survivors` (default),
  `offspring` or `archive`. The response reports `population_source`: runs
  recorded before survivor sets existed degrade to `offspring` and say so,
  rather than returning empty series. `hv_cumulative` is unchanged and stays
  independent of the selection.
- **`Generation.survivors`** — the chromosome hashes environmental selection
  kept, written by `GenerationRepository.set_survivors`. Stored on the
  generation rather than as a flag per individual: one write per generation, no
  change to the unique `(generation_id, individual_id)` index, and a survivor
  carried over from an older generation has no document in the current one to
  flag. Writes are best-effort — survivors are analysis metadata and a failed
  write must not abort a running experiment.
- **Web GUI** — the HV-only *Per generation / Cumulative* toggle is replaced, on
  both the experiment detail chart and the comparison page, by a **Measured
  set** selector (*Survivors / Offspring / Archive*) that drives HV, GD and IGD
  together. The caption states which set was measured and warns when a run fell
  back to the offspring.
- **`mo-engine/tests/regression/`** — a frozen pre-correction baseline (30 runs:
  NSGA-II and NSGA-III over DTLZ2, ZDT1 and SCH1, seeds 1/2/3/5/7) with a
  synchronous kernel harness that needs no MongoDB, so each later phase of the
  fix plan produces an inspectable, attributable diff. See its
  [README](mo-engine/tests/regression/README.md).

### Notes

- Reading survivors requires resolving chromosome hashes across the whole
  experiment, not within one generation: a survivor may have been evaluated
  several generations earlier.
- Experiments finished before this change keep their stored `pareto_front`,
  which was built from the unselected union. Re-running is the only way to get
  the `ND(P_final)` front for them.

---

## [Unreleased] — Coverage level α as an explicit problem parameter

### Added

- **Web GUI — problem editor**: new **Coverage Level α (%)** field for Problems
  P1 and P2, next to the communication radii. It edits the problem's
  `min_coverage_percentage` — the minimum share of the sampled mobile-node
  trajectory that must stay connected to the sink — and is validated to the
  closed range `[0, 100]`. The field is hidden for P3/P4, whose adapters have
  no trajectory coverage constraint.
- **Web GUI — launch wizard**: step 1 (*Problem*) summarizes the value as
  `Coverage level α  ≥ N%`, so the level in force is visible before an
  experiment is created; the value is exported in `parameters.problem` for P1/P2
  only.
- **Web GUI — visualization**: the problem topology modal on the experiment
  detail page shows an `α ≥ N%` pill, and the *Problem* parameter table lists
  `min_coverage_percentage` like any other problem field. Experiments launched
  before this change simply have no pill.
- **`pylib/config/problems`**: `parse_min_coverage_percentage()` centralizes the
  parsing for `ProblemP1`/`ProblemP2` and now **rejects** non-numeric values and
  values outside `[0, 100]` at the cast boundary, so a mis-configured experiment
  fails before any simulation is spent instead of silently penalizing the whole
  population. The field stays optional and still defaults to `100.0`.
- **mo-engine**: the P1 and P2 adapters log the α in force when the coverage
  structures are built, so a run's log records the level it was executed with.

### Notes

- α remains a **problem** parameter, not a GA knob: it defines what *feasible*
  means, while `apply_coverage_repair` / `repair_coverage_budget` control how
  hard the operators try to reach it. The serialized key is unchanged
  (`min_coverage_percentage`), so existing saved problems, stored experiments
  and request payloads keep working — α is presentation and validation on top
  of the field the engine has always read.

---

## [Unreleased] — Inverted Generational Distance (IGD / IGD+)

### Added

- **`pylib/moo_metrics`**: new canonical module for the convergence quality
  indicators — GD, IGD and IGD+ (Ishibuchi et al., 2015) — plus reference-front
  sanitation and ideal-nadir normalisation. Single source of truth shared by the
  REST API; `pareto-analysis/lib/metrics.py` mirrors it for the standalone CLIs
  (which must run with no `pylib` on the path) under a new parity test.
- **REST API**: `GET /experiments/{id}/hv-gd` now returns `igd_plus` alongside
  `igd`, plus `reference_size` and `normalized`, and accepts `?normalize=`.
- **Web GUI**: the experiment detail page shows **IGD and IGD+ side by side with
  GD** in a third chart panel, each with its own PNG export. A caption names the
  reference front and warns when it is the run's own final front, in which case
  GD and IGD are self-referential — progress towards this run's own result
  rather than convergence to the true optimum, and not comparable across runs.
- **`pareto-analysis`**: both CLIs report IGD/IGD+; the uploaded figure gained a
  third panel; `compute_hv_gd.py` now reuses `compute_convergence_metrics`
  instead of its own duplicate loop (and so gains the cumulative-HV curve).
  New `--raw-distances` flag on both.

### Fixed

- **IGD was unusable on non-synthetic experiments**: the stored Pareto front was
  used as the GD/IGD reference with no filtering, so a penalised individual
  (the engine writes 1e9+ for infeasible solutions) contaminated it. IGD
  averages *over* the reference, so one such row dragged the indicator to ~1e9.
  GD hid the same contamination because it minimises over the reference
  instead. Penalised, duplicate and dominated rows are now dropped, and a
  reference row missing an objective is skipped rather than defaulted to `0.0`
  (which read as optimal on a minimised axis and pulled the whole front towards
  the origin).
- **`docs/markdown/SYNTHETIC_MODE.md`** claimed GD was the RMS variant
  `sqrt((1/N)·Σ dᵢ²)`; the code has always used the `p = 1` arithmetic mean.
  The doc now matches the code, and a test locks the definition down.

### Changed

- **GD values move**: distances are now normalised by the reference front's
  ideal-nadir range by default, so objectives of different magnitudes weigh
  comparably. Pass `?normalize=false` (API) or `--raw-distances` (CLIs) for the
  previous raw-unit values. Hypervolume is unaffected — it keeps its own
  reference point in raw units.
- `compute_convergence_metrics` returns a named `ConvergenceMetrics` tuple
  (still positionally unpackable) rather than a bare 4-tuple.

---

## [Unreleased] — Runtime (computational) telemetry per experiment

### Added — runtime metrics collection, persistence and visualization

- **`pylib/telemetry`**: new module that, when an experiment finishes
  (Done/Error), queries Prometheus/cAdvisor over the exact
  `[start_time, end_time]` window, normalizes every time series
  (timestamp, metric, value, unit, scope, labels) and preserves them
  integrally as an **immutable GridFS artifact** — Parquet/snappy preferred,
  CSV.gz fallback when pyarrow is unavailable. The experiment document gains
  only a small `runtime_metrics` block: collection status, artifact reference
  (`file_id`, sha256, size, schema version) and a summary (duration, CPU
  average/peak %, memory average/peak bytes) computed over all aggregate
  samples of the window. Collection is idempotent (atomic claim) and new
  metric summaries can be added without breaking changes.
- **mo-engine**: starts a runtime-metrics watcher (Change Stream on finished
  experiments + startup backfill sweep bounded by `TELEMETRY_BACKFILL_HOURS`).
  Tunables: `PROMETHEUS_URL`, `TELEMETRY_ENABLED`, `TELEMETRY_QUERY_STEP`,
  `TELEMETRY_COLLECTION_DELAY_SECONDS`, `TELEMETRY_CONTAINER_FILTER`.
- **REST API**: `GET /experiments/{id}` now embeds the `runtime_metrics`
  summary; new `GET /experiments/{id}/runtime-metrics?max_points=N`
  reconstructs the full series from the GridFS artifact on demand, with
  bucket-average downsampling.
- **GUI**: new **Runtime Metrics** section on the experiment detail page —
  summary tiles (duration, CPU avg/peak, memory avg/peak) shown immediately,
  full CPU/memory time-series charts (aggregate + per-container) loaded only
  when the user clicks *Show charts*.
- **docker-compose**: `moengine` joins `monitoring-net` and receives
  `PROMETHEUS_URL` so it can reach Prometheus.
- Experiment cascade delete now also removes the telemetry artifact from
  GridFS.

---

## [Unreleased] — Phase 1 of the implementation plan

### Added — synthetic benchmark instances (GUI + per-experiment config)

- **Synthetic Instances GUI editor** (`gui/simlab/src/components/synthetic-editor/`,
  route `/synthetic`, sidebar entry): visual definition of DTLZ2 / ZDT1 / SCH1
  benchmark instances (objectives `M`, decision variables `n`, noise σ, region Ω)
  with a live theoretical Pareto-front preview — 2D SVG for `M = 2` and an
  interactive **3D quarter-sphere** (echarts-gl) for DTLZ2 `M = 3`. A dedicated
  4-step launch wizard creates the experiment directly.
- **Per-experiment synthetic config**: `parameters.simulation.synthetic =
  { enabled, bench, noise_std }` (`SyntheticConfig` in `pylib`), which takes
  precedence over the `ENABLE_DATA_SYNTHETIC` / `BENCH` / `NOISE_STD` env vars.
  Also exposed as an optional toggle in the existing Launch Wizard (step 3).
- **REST endpoint** `GET /synthetic/benchmarks` (benchmark catalogue) and
  `is_synthetic` / `synthetic_bench` fields on the experiment list response,
  driving an amber *Synthetic* badge in the experiment card and detail views.
- **mo-engine**: when `synthetic.enabled = true`, all strategies (NSGA-II/III,
  Random Search, Batch) skip CSC/firmware generation and source-repository
  lookups (no Cooja artifacts are produced).

### Fixed — synthetic evaluation correctness

- Objectives are now derived from `parameters.objectives[].metric_name` (in
  order) instead of the empty `data_conversion_config.objectives`, so results
  are stored under the exact keys the mo-engine reads back (previously the
  objectives map was written empty).
- Region normalization now reads `parameters.problem.region` (was reading a
  non-existent top-level `parameters.region`, always falling back to the default
  Ω and ignoring custom regions).
- The fixed **sink** is excluded from the genome, keeping the decision-variable
  count consistent with `n_relays` (genome length = `2 · n_relays`).
- SCH1 now maps its decision variable back to the region's x-axis scale
  consistently with DTLZ2/ZDT1; ZDT1 guards against `sqrt` of a negative value.

### Added — alignment with the SimLab paper (article reproducibility)

- **Random Search strategy** (`mo-engine/lib/strategy/random_search.py`):
  baseline algorithm-agnostic generator referenced in §3.4 / Table 2 of the
  paper, registered in `engine.py` under `parameters.strategy = "random_search"`.
  Reuses the same genome cache and penalty-objectives mechanisms as NSGA-III.
- **Example experiment payload** for the new strategy:
  `debug/requests/post-random-search-experiment-p2.json`.
- **Script-based baseline orchestrator** (`baseline/`): minimal shell + Docker
  Compose pipeline that mirrors what §5.6 / Table 6 of the paper compares
  against. Includes `run_baseline.sh` (SSH/SCP orchestration without state
  machine, persistence, or resume), `docker-compose.baseline.yaml`
  (10 standalone Cooja workers), and `prepare_workload.py` (generates the
  30 × 50-mote workload from §5.2 using the same Cooja template the mo-engine
  uses).
- **External NSGA-III benchmark** (`experiments/external-nsga3-benchmark/`):
  reproduction infrastructure for Table 3 of the paper, comparing the native
  SimLab NSGA-III against DEAP and pymoo implementations on DTLZ2. Scripts
  share a common DTLZ2 definition and HV / GD / IGD / Coverage metrics. DEAP
  and pymoo remain **off-path dependencies** (in `experiments/.../requirements.txt`)
  and are not pulled into the production Docker image.

---

## [v1.0.0] – Initial Release (2025-10-12)

### Overview
This is the **first public and functional release** of the **SimLab** project — a distributed framework for managing and executing large-scale multi-objective simulations using Dockerized environments and a REST API interface.

The current version provides a **fully operational system** capable of running and monitoring experiments end-to-end through container orchestration and MongoDB integration.

### Features
- ✅ **Functional base architecture**
  - Master-node orchestrator for simulation execution (via SSH/SCP)
  - MO-engine (multi-objective optimization loop)
  - REST API for experiment management
  - MongoDB integration for experiment and generation tracking
- 🐳 **Dockerized environment**
  - Ready-to-run Docker Compose configurations for local and distributed setups  
  - Debug environments under `debug/` for simple testing or small experiments
- ⚙️ **Synthetic data mode**
  - Built-in synthetic benchmark evaluation (`DTLZ2`, `ZDT1`, `SCH1`) for validation and algorithm testing without running Cooja simulations
- 📡 **Asynchronous orchestration**
  - Multi-threaded simulation queue, automatic enqueue of waiting experiments
- 📁 **GridFS-based file management**
  - Storage and retrieval of simulation inputs, outputs, logs, and CSV results

### Documentation and Improvements (Planned)
This initial release is functional but not yet fully documented.  
The following enhancements are planned for upcoming versions:

- Complete documentation of setup and deployment workflows
- Additional testing and CI automation  
- Extended examples of experiment submission and monitoring  
- Benchmark dataset publication and performance validation  
- Development of a graphical user interface (GUI) in Vue.js to simplify experiment configuration, execution monitoring, and result visualization  
- English and Portuguese documentation parity  
- More algorithms and analyzers

### Notes
This version establishes the operational baseline of SimLab.  
Subsequent versions will focus on documentation, reproducibility, and academic publication preparation.

---

**Author:**  
Junio Cesar Ferreira<br/>
Institute of Mathematical and Computer Sciences (ICMC), University of São Paulo (USP)
