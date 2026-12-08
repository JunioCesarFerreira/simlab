# SimLab REST API

Read and write access to SimLab's data: experiments, generations,
individuals, simulations, files, and the host/worker inventory the
master-node schedules on.

FastAPI, served under `/api/v1`. Swagger UI is at `/docs`, ReDoc at `/redoc` and
the OpenAPI document at `/openapi.json`. Collection routes end in a slash
(`/experiments/`): without it the API answers 307.

---

## Running it

```bash
pip install -r requirements.txt
PYTHONPATH=.. MONGO_URI='mongodb://localhost:27017/?directConnection=true' \
    uvicorn main:app --reload --port 8000
```

`directConnection` is needed against the compose MongoDB, whose replica set
advertises a name that only resolves inside Docker.

`PYTHONPATH=..` is how `pylib` is imported — it is shared by path rather than
installed. In the Compose deployment the API sits behind the reverse proxy and
is not published directly; see [nginx/README.md](../nginx/README.md).

| Variable | Default | Description |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017/?replicaSet=rs0` | The deployment is a replica set: the API uses transactions and the other services change streams |
| `DB_NAME` | `simlab` | |
| `SIMLAB_API_KEY` | `api-password` (compose: `simlab-api-key42`) | Required on every `/api/v1` request, as `X-API-Key`. `/health` and the documentation pages do not ask for it |
| `PROMETHEUS_URL` | `http://localhost:9090`, or `http://prometheus:9090` with `IS_DOCKER` | Used by the manual runtime-metrics collection |
| `SIMLAB_PARETO_SCRIPT` | `../pareto-analysis/plot_pareto_results.py` | The script behind `plot-pareto` |
| `SIMLAB_PARETO_PYTHON` | the API's interpreter | Runs that script |
| `UVICORN_RELOAD` | unset | `1` enables auto-reload under `python main.py` |
| `GRIDFS_COMPRESSION` / `GRIDFS_COMPRESSION_LEVEL` | `zstd` / `12` | Compression of uploads |

> The key is **not** user authentication. It is embedded in the GUI bundle, so
> anyone who can load the application can read it and call the administrative
> routes. Exposing the installation to users who should not administer it needs
> authentication and authorisation that do not exist yet; HTTPS and credential
> sealing do not substitute for them.

---

## What the routes are grouped into

| Prefix | What it covers |
|---|---|
| `/experiments` | Experiments, with their generations and individuals (`/{id}/full`), Pareto fronts, quality indicators (`/{id}/hv-gd`), Pareto plots, analysis files, firmware snapshots, runtime metrics and the distribution of work over hosts/workers |
| `/simulations` | One simulation's record, including **where it ran** — host, worker, container, attempt — and the files it references |
| `/generations` | Generations, each with its individuals. Individuals have no routes of their own |
| `/files` | GridFS downloads: one file, and ZIPs of an experiment's analysis, topologies or firmware. Uploads go through the routes that own each file |
| `/sources` | Source-code repositories and firmware, each with its validated metrics manifest (`manifest`, or `manifest_error`), read whenever its files change; `POST /{id}/manifest` reads it again |
| `/problems` | Saved problems and their background images |
| `/campaigns` | Named groups of experiments |
| `/synthetic` | The catalogue of synthetic benchmarks |
| `/scalability` | Creating, listing and analysing USL benchmarks |
| `/infra` | Hosts, workers, machine limits, the topology, the inventory overview, and the public key credentials are sealed against |

The complete list, with schemas, is the Swagger UI.

### What `POST /experiments/` keeps

`parameters` is a typed model:

| Key | `batch` | The other strategies |
|---|---|---|
| `strategy`, `simulation`, `problem`, `objectives` | required | required |
| `algorithm` | optional, stored as `{}` when absent (batch does not read it) | required |
| `chromosomes` | required | dropped |
| `random_seed` | optional; batch draws seeds from it when `simulation.random_seeds` is absent | dropped (theirs is `algorithm.random_seed`) |
| `benchmark` | dropped | dropped: a benchmark is created by `POST /scalability/`, and its plan is returned on reading |

**Any other key in it is dropped without an error**, on the way in and on the
way out. The contents of `algorithm`, `simulation` and `problem` are stored as
sent. `simulation.duration` is in simulated minutes.

Three inputs are validated here, with a 422 that names the field: the seed
aggregators, what a [batch](../mo-engine/lib/strategy/README.md#batch)
brings (`pylib/batch_input.py`), and the firmware: every mapped repository has
a valid metrics manifest of that MAC, a csma+tsch pair follows one contract,
the conversion reads only columns the firmware prints and the objectives are
metrics of the conversion
([FIRMWARE_MANIFEST.md](../docs/markdown/FIRMWARE_MANIFEST.md); synthetic runs
are not checked). `/seed-studies/` and `/scalability/` apply the same firmware
rules and, without a conversion in the body, take the firmware's. The rest is
validated by the engine when the experiment starts, which also checks the
firmware again.

On reading, `algorithm` is always present: `{}` for an experiment stored without
one.

---

## Two conventions worth knowing before using `/infra`

**Credentials arrive sealed, never in the clear.** A host's SSH secret is
encrypted in the browser against the master-node's public key
(`GET /infra/crypto/public-key`) and sent as
`{"alg": "crypto_box_seal", "key_id": "...", "ciphertext": "..."}`. A payload
that looks like plaintext is refused with **422** — including a short string
smuggled as base64, which the envelope validation catches because a sealed box
cannot be shorter than its own overhead. The API **cannot open** one: it has no
private key and no crypto library.

**Work the API cannot do itself is recorded as a request.** Checking a host or
discovering its containers needs a route to the container network and the key
that opens a credential, and the API has neither. `POST /infra/hosts/{id}/check`
and `/discover` therefore answer **202** with a timestamp, and the
master-node's health cycle carries them out — within one cycle, not instantly.

### Status codes these routes actually use

| Code | When |
|---|---|
| **202** | A check or discovery was *recorded*. It has not happened yet |
| **409** | The request conflicts with reality: a name already taken, a worker running a simulation, a discovered worker whose name identifies its container, a host being removed, a second registration pointing at a worker another one already names |
| **422** | The input was refused before anything was written: a credential in the clear, a port that is not a number or not whole, a boolean sent as something else, text sent as `null`, an unknown field at any level, a remote host with no address |

A 409 on a delete is worth reading closely: the condition travels with the
write, so it also means "it was free when you asked and taken by the time we
deleted" — the record is intact.

**Removing a host is transactional.** A refusal preserves every worker,
including free workers examined before the one that blocked the operation.

| Response | What happened |
|---|---|
| **204** | The host and every worker were removed together |
| **409** | Active work, a retained run/result, or a concurrent registration prevented removal. Nothing was removed; resolve the reported cause and retry |
| **404** | The host no longer exists |

The operation withdraws the host first, preventing new registrations and
placements. Worker deletions and the final host deletion share one transaction;
each delete also refuses `held_for`, even after quarantine cleared the active
reservation. A conflict rolls back all deletions and cancels withdrawal. If the
API process dies after marking withdrawal, repeating DELETE resumes it safely;
to keep that host instead, an administrator can clear `withdrawn_at` after
confirming no removal is still in progress. No `200/stranded` partial-success
response exists in this implementation.

**Two registrations may not point at one worker.** Address, port and directory
are compared before a registration is accepted, and on a single host a unique
index refuses a duplicate even if two requests interleave. The same container
reached through two different *host* registrations is only caught by the
check, because a host's address is not in the workers' collection.

---

## Updating a host or a worker

Updates are **partial by field**. Three intentions, and they are
distinguishable:

| You send | It means |
|---|---|
| the field, with a value | override it |
| nothing | leave what is stored |
| the field, as `null` | remove the override and inherit again |

The third one matters: without it there is no way to undo an override, and
changing a port used to replace the whole access block — taking the
credential and the pinned host key with it.

`null` is supported where inheriting is meaningful, which is not everywhere:

| Block | Fields that accept `null` |
|---|---|
| worker `connection` | `transport`, `username`, `port`, `auth_method`, `secret` |
| host `container_access` | `secret` (and `remote_dir` as an empty string) |
| host `access` | `secret`, `host_key_fingerprint`, `key_fingerprint` — a host with no address or user is not a host |

Two other behaviours of an update are worth knowing:

* **A worker's port.** Sending `endpoint.port` without a `connection.port`
  states the *effective* port, and a conflicting override left by an older
  version of the form is removed. That override wins in the connection plan,
  so without this an edit changed the endpoint, reported the new port, and
  went on connecting to the old one. A client that means to keep an override
  sends it in the same request.
* **Replacing a pinned host key.** `access.host_key_fingerprint: null` puts
  the host back to first contact, and a string pins one known out of band.
  This is the *only* route for a legitimate key change — a rebuilt machine, a
  rotated key — because the pin is written on first contact and never
  overwritten: a connection presenting a different key has its session refused
  instead. The field was accepted and then silently dropped, so the request
  answered 200 and changed nothing. A document or a boolean is refused.
* **Editing a host's access** clears what was measured about its workers,
  bumps the host's configuration version and takes the idle ones out of the
  pool until they are measured again. Workers holding a simulation are left
  alone: the run in progress reached its container by a path that worked — and
  when it is released it lands `offline`, because its measurement is about the
  previous configuration. The version is a **condition** of the reservation
  and of the promotion, not just a record, so a probe that started before the
  edit cannot leave a worker schedulable after it.

A malformed body is refused rather than coerced. The shape of each block is
checked before its fields: `{"endpoint": 123}`, `{"access": 42}` and
`{"endpoint": {"address": {"a": 1}}}` all answer 422, where the first two
raised `TypeError` behind a 500 and the third was stored as the text
`"{'a': 1}"`.

---

## Tests

```bash
pip install -r requirements.txt -r requirements-test.txt
PYTHONPATH=.. pytest -q
```

The suite mocks the repository layer, so it needs no MongoDB. What it does not
cover is the contract against a real database; the round-trip tests in
[`tests/test_infra_update_roundtrip.py`](tests/test_infra_update_roundtrip.py)
are the exception — they drive endpoint, mapper and repository over a store
that applies `$set`, because asserting on a 200 is how a defect that erased
credentials passed review once.

---

## What a client may change

| Route | Accepts |
|---|---|
| `POST /experiments/`, `POST /simulations/` | a new document only in `Waiting` (422 otherwise) |
| `PUT /experiments/{id}` | `name` only (a non-empty string). Everything else is the engine's |
| `PATCH /experiments/{id}/status` | `Cancelled` from `Waiting` or `Running`; `Waiting` from `Done`, `Error` or `Cancelled` |
| `PUT /simulations/{id}` | `system_message` only. Status, metrics and files are the master-node's |
| `PATCH /simulations/{id}/status` | `Error` from `Running` only: abandoning a run whose host is gone for good |

Generations have no status route: their status is decided from their
simulations, and nothing a client could set on one is safe.

The two status routes answer alike:

| Code | When |
|---|---|
| **200** | The move was made. Asking for the status the document already has is a no-op |
| **400** | The id is not an id |
| **404** | No such document |
| **409** | The move is not allowed from the current status; the detail says where it is allowed from |
| **422** | The value is not a status, or the status is a service's to set |

The write is conditional on the status it starts from, so a status that
changes between the request and the write is never overwritten. The rules are
in `api/status_rules.py`. [Status lifecycle](../docs/markdown/STATUS_LIFECYCLE.md)
has the diagrams of every transition, with who makes each one.

**Experiments.** A running experiment cannot be put back to `Waiting`: the
engine would start it a second time. Put back from `Done`, `Error` or
`Cancelled`, an experiment is *continued* from its last generation, not started
over, and the run that finished is **archived** in the same write: its start
and end, its status and message, its firmware snapshot and its runtime metrics
become an entry of `runs` (numbered from 1), and the next run records its own.
`GET /experiments/{id}` returns `runs`. The firmware routes, the firmware ZIP
and the runtime-metrics series take `?run=K` to read an archived run instead
of the current one.

**Abandoning a simulation** (`Error`, from `Running`) is for a run whose host
will not come back. The reconciliation never fails a run it cannot reach, so
without this the simulation, its generation and its experiment would wait
forever. The same write does two more things:

- it revokes the attempt (`attempt_id` cleared), so a follower that reaches
  the host later cannot publish over the decision. Its result is kept on the
  simulation instead — testlog and CSV attached, metrics in
  `partial_metrics`, status still `Error` — and `late_result` says so; the
  simulation routes return it;
- it closes the generation if nothing else in it is active.

While the host may still answer, do not abandon its runs: their results are
still there to be collected.

Everything else about simulations and generations is the services'. The
routes used to write any status from any status, which let a `Running`
simulation be queued and run a second time, a published result be turned into
`Error`, and a generation be set to `Done` so that the engine evolved from
whatever results existed. The generation route was then removed: no client
used it.

`GET /files/simulations/{id}/topology` serves the topology picture, which is
stored on the simulation's individual.

## Known issues

None known.
