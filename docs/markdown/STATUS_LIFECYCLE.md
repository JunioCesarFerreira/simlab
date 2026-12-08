# Status lifecycle — experiments, generations and simulations

Each of the three documents carries one of five statuses: `Waiting`,
`Running`, `Done`, `Error`, `Cancelled`. Almost every transition belongs to a
service. The engine starts and finishes experiments and creates generations
and simulations. The master-node runs simulations and closes generations.
A client changes a status only through the two `PATCH …/status` routes of
the REST API — experiments and simulations — and only for the moves drawn
here as *client*. Generations have no such route.

The client rules live in one place: `rest-api/api/status_rules.py`.

## How the API answers

The two routes answer alike:

| Code | When |
|---|---|
| **200** | The move was made. Asking for the status the document already has is also 200, and nothing is written |
| **400** | The id is not an ObjectId. This is checked before anything else |
| **404** | No such document |
| **409** | The move is a client's, but not from the current status. The detail says where it is allowed from |
| **422** | The value is not a status, or the status is one a service sets |

Every write is conditional on the status it starts from. A status that
changes between the request and the write is therefore never overwritten.

A document is also **created** `Waiting`. `POST /experiments/` and
`POST /simulations/` refuse any other status with 422.

## Experiment

```mermaid
stateDiagram-v2
    [*] --> Waiting : created
    Waiting --> Running : the engine starts it
    Running --> Done : the strategy finishes
    Running --> Error : the strategy fails
    Waiting --> Cancelled : client
    Running --> Cancelled : client
    Done --> Waiting : client, run again
    Error --> Waiting : client, run again
    Cancelled --> Waiting : client, run again
```

**The engine:**

- **Starting.** It moves `Waiting` to `Running` in one conditional write
  (`update_starting`), so an experiment seen twice is started once.
- **Restarting.** After an engine restart, an experiment left `Running` is
  claimed again: `resumed_at` is recorded, and its status does not change.
- **Never over a cancellation.** Every status the engine writes is conditional
  on the experiment not being `Cancelled` (`update_unless_cancelled`).

**Clients** have two moves:

- **Cancel.** Allowed from `Waiting` or `Running`. It takes effect at the next
  generation boundary, and simulations already queued still run.
- **Run again.** Moves back to `Waiting`, from `Done`, `Error` or `Cancelled`.
  The engine then **continues** the experiment from its last generation; every
  strategy resumes what was persisted, and nothing starts over. What belonged
  to the run that finished is **archived**, in the same write that moves the
  status (`ExperimentRepository.run_again`): an entry is appended to `runs`
  with its `start_time`, `end_time`, `resumed_at`, status, `system_message`,
  [firmware snapshot](FIRMWARE_TRACEABILITY.md#lifecycle) and
  [runtime metrics](RUNTIME_METRICS.md#one-block-per-run), numbered from 1,
  and those fields are cleared. The next run then records its own: the start
  is written when the engine starts it, and the capture and the collection act
  on a missing block. The generations, the individuals and the Pareto front
  span every run; the front is recomputed when the last one finishes.

A `Running` experiment cannot go back to `Waiting`, because the engine would
start it a second time.

## Generation

```mermaid
stateDiagram-v2
    [*] --> Waiting : inserted by the engine
    Waiting --> Done : closed, a result for every planned seed
    Waiting --> Error : closed, a planned seed has none
    Running --> Done : closed again
    Running --> Error : closed again
    Done --> Running : reopened to repeat a failed replica
    Error --> Running : reopened to repeat a failed replica
```

**Closing.** `close_if_finished` closes a generation once nothing in it is
`Waiting` or `Running`, and decides **by seed**: `Done` if every planned seed
has a result, `Error` otherwise. The method is idempotent. It is called:

- by the master-node, after each simulation it ends, from its recovery, and
  from a periodic pass over generations left open;
- by the engine, when it resumes an enqueue that was cut;
- by the API, after a simulation is abandoned (below).

The engine also marks a generation `Done` directly when it has nothing to
simulate, because every genome was cached or penalised.

**Reopening.** The engine reopens a generation (`Running`) when it repeats a
failed replica (`replica_policy: repeat`). The next close decides it again.
See the [generation state machine](../../master-node/README.md#generation-state-machine).

**Clients** may move nothing, and there is no route to try:
`PATCH /generations/{id}/status` was removed, since no client used it.

- `Done` or `Error` would make the engine evolve from whatever results exist
  at that moment.
- `Cancelled` is not a terminal state for the engine, which would then wait
  forever.

To stop an experiment, cancel the experiment. No component writes `Cancelled`
on a generation. The repeat machinery refuses to reopen one that carries it.

## Simulation

```mermaid
stateDiagram-v2
    [*] --> Waiting : enqueued by the engine
    Waiting --> Running : the master-node starts it
    Waiting --> Waiting : re-queued before it started
    Waiting --> Error : could not be prepared, or its reservation expired
    Running --> Done : result published
    Running --> Error : the run failed, or could not be confirmed
    Running --> Waiting : re-queued, the worker was taken over
    Running --> Error : client, abandoned
```

**The engine** creates every simulation `Waiting`. A repeated replica is a
**new** document for the same seed (`clone_for_retry`), and the failed one
stays on the record.

**The master-node** owns every other transition. Each write carries the
attempt (`attempt_id`), so a thread that lost its worker cannot write over the
attempt that took over.

- `Done` is **final**. No failure is ever written over a published result: the
  repository refuses `Error` on a `Done` simulation.
- **Re-queued** means back to `Waiting` with the placement cleared. It happens
  when the work is sound but not this attempt's to finish: the worker was
  handed on, or something was found alive in its run directory before
  anything was sent.
- **`Error`** covers these cases:
  - the preparation failed, or the container could not be reached;
  - the run produced nothing usable;
  - the run exceeded `SIM_TIMEOUT_SEC` (a run that could not be stopped and
    finished later keeps its result as `late_result`, below);
  - the result was produced without a confirmed completion (artifacts kept,
    metrics not published);
  - the result could not be collected twice;
  - the run directory names another attempt;
  - recovery found the run gone;
  - the stale-reservation sweep expired the attempt;
  - the simulation was left `Running` with no container holding it.

**Clients** have one move: abandoning a run (`Error`, from `Running` only).
Use it when the run's host will not come back. The reconciliation never fails
a run it cannot reach; that rule is what keeps an outage from destroying
results. Without this move, the simulation, its generation and its experiment
would wait forever. The same write does two more things:

- **It revokes the attempt** (`attempt_id` is cleared). A follower that reaches
  the host later therefore cannot publish over the decision. The result it
  brings back is kept on the simulation as a late result, below.
- **It closes the generation** if nothing else in it is active.

While the host may still answer, do not abandon its runs: the result is still
there to be collected.

**A result that comes back after its decision is kept, never published.** A
run can outlive the decision about it: it exceeded `SIM_TIMEOUT_SEC` while its
host was silent and could not be stopped, or it was abandoned, or the
stale-reservation sweep expired its attempt. When it finishes and its testlog
is brought back — by its follower, or by the health cycle from a held worker
whose run directory still names that attempt — the simulation stays `Error`.
Its testlog and CSV are attached (`log_cooja_id`, `csv_log_id`), its metrics go
to `partial_metrics`, which the objective aggregation does not read, and
`late_result` records the attempt, when it was collected, by whom, and the
exit code. The replica was repeated as a new document, or will be; publishing
the late one would count its seed twice. The write
(`SimulationRepository.keep_late_result`) is conditional: only on `Error`,
only on a failure that is this attempt's or was revoked, and only when nothing
is attached yet.

No component writes `Cancelled` on a simulation. Where one is found (an older
record), it counts like `Error`: a replica without a result.

## What clients could do before

The simulation and generation routes used to write any status from any
status. That allowed, for example:

- putting a `Running` simulation back to `Waiting`, which queues it and runs
  it a second time while its first run goes on;
- turning a `Done` simulation into `Error`, which rewrites a result the
  optimiser has already read;
- setting a generation to `Done`, which makes the engine evolve early.

The creation routes also stored whatever status they were sent.
