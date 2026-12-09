# Firmware manifest — what a firmware can be asked to measure

An experiment's objectives are metrics, and a metric is a reduction of a
column the firmware prints. Nothing along that chain used to fail when a link
was missing: a column the log lacks became a NaN metric, a NaN objective made
the engine refuse the individual, and a whole generation ran with every
individual given the worst objectives. Two firmwares mapped to the two MAC
protocols could also print the same column names with different meanings (v1
and v2 both print `server_received`), and their individuals were ranked on one
Pareto front.

So each firmware says what it prints, in a file kept with its code:
`simlab-metrics.json`. **A firmware without a valid manifest is not offered
anywhere in SimLab**, and every place that runs firmware checks the experiment
against it.

## The file

One per source repository, named `simlab-metrics.json`, next to `root.c`:

```jsonc
{
  "manifest_version": 1,
  "contract": "rpl-udp-report/2",          // what the columns mean; see below
  "mac": "csma",                           // csma | tsch
  "description": "Firmware v2: ...",       // optional
  "roles": {                               // columns SimLab itself reads
    "node": "node",                        // the reporting node
    "time": "root_time_now",               // when the root printed the record
    "hops": "hops"                         // optional: DODAG depth
  },
  "time_unit": "ms",                       // only ms is read today
  "columns": ["node", "fw_version", "...", "root_time_now"],
  "metrics": [
    {"name": "latency", "kind": "median", "column": "latency"},
    {"name": "power_mw", "kind": "ratio_sum", "column": "total_energy_mj",
     "denominator": "energy_time_ms", "scale": 1000}
  ]
}
```

| Field | Meaning |
|---|---|
| `contract` | The identity of what the columns mean. Two firmwares can share an experiment only under the same contract. Change it whenever a column keeps its name and changes its meaning, as v1 → v2 did; `name/N` with a growing `N` lets the forms prefer the newest. |
| `mac` | The MAC protocol the firmware builds for. A firmware is offered only for its own protocol. |
| `roles` | Which columns are the node, the time and (optionally) the hop count. They replace names that used to be fixed in code (`node`, `root_time_now`, `hops`): the CSV is sorted by node and time, and the DODAG analysis reads all three. |
| `time_unit` | The unit of the time column. Every reduction that reads time takes milliseconds, so anything else is refused rather than converted silently. |
| `columns` | Every JSON key the root prints, in the order it prints them. A metric may read only these. |
| `metrics` | The data conversion an experiment starts from: `{name, kind, column}`, plus `denominator`, `q` or `scale` as the kind needs ([FIRMWARE_METRICS.md §2.1](FIRMWARE_METRICS.md#21-what-a-data-conversion-does)). |

A manifest is valid when every role and every metric column (and ratio
denominator) is in `columns`, every kind is one the evaluator knows, no metric
name or column repeats, and no field is unknown. The rules are in
[`pylib/firmware_contract.py`](../../pylib/firmware_contract.py); every message
they give is fixed by
[`pylib/tests/fixtures/firmware_contract_cases.json`](../../pylib/tests/fixtures/firmware_contract_cases.json),
which the GUI's copy ([`lib/firmwareContract.ts`](../../gui/simlab/src/lib/firmwareContract.ts))
runs too.

## The rules an experiment must meet

| Rule | Why |
|---|---|
| Every mapped firmware has a valid manifest. | Otherwise nothing says which metrics it gives. |
| A key of `source_repository_options` is mapped to a firmware of that MAC. | `csma → rpl-udp-tsch-v2` ran TSCH and recorded it as CSMA. |
| A csma+tsch pair follows the same contract, prints the same columns, names the same roles, uses the same time unit and declares the same metrics. | One conversion reads both logs, and the optimiser compares their individuals: the metrics must be the same quantities. Column names alone are not enough. |
| The conversion's `node_col`, `time_col` and `hops_col` are the firmware's roles. | They are facts about the firmware, not choices. |
| Every conversion metric reads only declared columns. | The metrics can be edited, added or removed, but only over what the firmware prints. |
| Every objective is a metric of the conversion. | An objective outside it is NaN in every run. |

Synthetic experiments run no firmware and are not checked.

## Where the rules apply

| Where | What happens |
|---|---|
| `POST/DELETE /sources/...` | Creating a repository, adding a file or removing one reads its manifest and stores it, validated, on the repository (`manifest`), or why it is invalid (`manifest_error`). `POST /sources/{id}/manifest` reads it again for a repository changed some other way. Only name and description can be written by hand. |
| Launch wizard | Step 2 lists only firmware with a valid manifest of the row's MAC; rows after the first only the first row's contract. Step 4 (data conversion) starts from the manifest's metrics, shows the roles read-only and offers only printed columns. Step 5 (objectives) offers only the conversion's metrics; switching to a firmware that declares other metrics clears, with a notice, the objectives it cannot give, keeping their place for the operator to fill: the objectives' order is the optimiser's (NSGA-III's reference points and tie draws follow it), so a replacement must not move to the end. |
| Seed study and scalability forms | The same filter; the conversion sent is the chosen firmware's. |
| `POST /experiments` (batch included), `/seed-studies`, `/scalability` | 422 naming every reason. Without a conversion in the body, seed studies and benchmarks take the firmware's. |
| Engine, before a run starts | The same check against the repositories as they are now: a manifest removed or changed after creation, or a finished experiment run again much later, ends in `Error` with the reasons in `system_message`, before anything is queued. A run *resumed* after an engine restart is not checked again: it was checked when it started (or started before the manifests), and refusing it would abandon it halfway. |
| Firmware snapshot | The manifest file is captured with the other sources, and each repository's entry also records its `contract` and `mac` ([FIRMWARE_TRACEABILITY.md](FIRMWARE_TRACEABILITY.md)). |
| Master-node | Sorts the CSV and runs the DODAG analysis with the experiment's node, time and hops columns. Conversions stored before the manifests have no `hops_col` and fall back to `node`, `root_time_now` and `hops`. |

## The shipped firmware

| Directory | Contract | Metrics |
|---|---|---|
| `rpl-udp-csma`, `rpl-udp-tsch` (v1) | `rpl-udp-report/1` | The conversion the finished experiments used, with one correction: `server_sent` reads its own column (it read `server_received`, a copy of `throughput`). No `power_mw`, no `delivery_ratio`: v1 prints no `energy_time_ms`, and its `server_received` counts pongs. |
| `rpl-udp-csma-v2`, `rpl-udp-tsch-v2` (v2) | `rpl-udp-report/2` | The 16 metrics of [FIRMWARE_METRICS.md §4](FIRMWARE_METRICS.md#4-the-default-metrics-one-by-one). |
| `rpl-udp-tsch-6o` | none | Not uploaded, so not offered. |

No v1 file was edited: the manifest is a new file, and the digests pinned by
`pylib/tests/test_firmware_v2.py` still hold. v1 and v2 cannot be paired.

[`pylib/tests/test_firmware_manifests.py`](../../pylib/tests/test_firmware_manifests.py)
checks each shipped manifest against its code: `columns` is exactly the keys
`root.c` prints, in order; `mac` is what the `Makefile` builds; each pair
differs only in `mac`; `util/create_exp.py` sends the v2 metrics.

## Writing a manifest for a new firmware

1. List every key your root prints in `columns`, in order.
2. Name the node and time columns in `roles` (and the hop count, if printed).
   The time column must be in milliseconds.
3. Write the metrics an experiment should start from. Operators can change
   them in step 4, over the columns you listed.
4. Pick a `contract`. Reuse one only if every column means what it means
   under that contract; otherwise start a new one.
5. Upload it with the sources. `firmware/upload-firmware.py` refuses a
   directory without one. The repository page shows whether the API accepted
   it, and why not.

## Repositories registered before the manifests

They have none and drop out of every choice. After deploying, run
[`util/backfill_firmware_manifest.py`](../../util/README.md#backfill_firmware_manifestpy--give-old-repositories-their-manifest):
it gives each old repository the manifest of the `firmware/` directory its
files are a byte-for-byte copy of, and reports the others. Finished
experiments are not touched; their snapshots stay as they were captured.
