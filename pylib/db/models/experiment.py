from typing import TypedDict, Any, NotRequired, Optional
from datetime import datetime
from bson import ObjectId


class MetricItem(TypedDict):
    name: str
    kind: str
    column: str
    # Optional parameters (validated according to the type)
    q: Optional[float]      # required if kind == QUANTILE (0<q<=1)
    scale: Optional[float]  # required if kind == INVERSE_MEDIAN (scale>0)
    denominator: NotRequired[str]  # required if kind is ratio_sum or ratio_sum_max (a CSV column)


class ObjetiveItem(TypedDict):
    metric_name: str
    goal: str  # "min" or "max"
    # Seed aggregator (Ψa) for this objective; see pylib/seed_aggregation.py.
    # Absent → parameters.simulation.aggregator, else mean.
    aggregator: NotRequired[str | dict[str, Any]]


class DataConversionConfig(TypedDict):
    # The node, time and hops columns of the firmware's records, from its
    # manifest. hops_col is absent on experiments created before manifests,
    # and on a firmware that prints no hops.
    node_col: str
    time_col: str
    hops_col: NotRequired[str]
    metrics: list[MetricItem]


class SyntheticConfig(TypedDict, total=False):
    """Per-experiment synthetic benchmark configuration.

    When ``enabled`` is True a classical benchmark function (DTLZ2, ZDT1 or
    SCH1) replaces the Cooja simulation: evaluated by the mo-engine for P0, by
    the master-node otherwise.
    All fields are optional; on the master-node, missing values fall back to its
    environment variables (ENABLE_DATA_SYNTHETIC, BENCH, NOISE_STD).
    """
    enabled: bool
    bench: str    # "DTLZ2" | "ZDT1" | "SCH1"
    noise_std: float


class Parameters(TypedDict):
    strategy: str
    # Algorithm parameters defined in config/algorithm.py. Optional for batch
    # only, which does not read it; the API requires it of the others.
    algorithm: NotRequired[dict[str, Any]]
    simulation: dict[str, Any]
    problem: dict[str, Any]    # Problem parameters defined in config/problems.py
    objectives: list[ObjetiveItem]
    # Batch input, checked by pylib/batch_input.py when the API creates one.
    # Declared, or validation would drop them, and loose, so that reading an
    # experiment never depends on them. usl_benchmark stores random_seed too.
    chromosomes: NotRequired[Any]  # list of chromosome to_dict() forms
    random_seed: NotRequired[Any]  # int
    # usl_benchmark's plan (levels, repetitions). Declared so that reading an
    # experiment returns it; created only through POST /scalability/.
    benchmark: NotRequired[Any]


class ParetoFrontItem(TypedDict):
    chromosome: dict[str, Any]
    objectives: dict[str, float]
    #: {state, objective_used, valid} — see pylib.evaluation_validity.
    evaluation: NotRequired[dict[str, Any]]


class RuntimeMetricsArtifact(TypedDict):
    """Reference to the immutable raw-telemetry artifact stored in GridFS."""
    storage: str        # "gridfs"
    file_id: ObjectId
    filename: str
    content_type: str   # parquet or gzip (CSV fallback)
    compression: str
    size_bytes: int
    sha256: str
    schema_version: int


class RuntimeMetrics(TypedDict, total=False):
    """Summary + artifact reference for the computational telemetry of a run.

    The full time series live only in the GridFS artifact; this block stays
    small on purpose. New per-metric summaries may be added alongside ``cpu``
    and ``memory`` without breaking existing documents.
    """
    status: str  # "collecting" | "completed" | "no_data" | "unavailable" | "failed"
    started_at: datetime
    finished_at: datetime
    claimed_at: datetime
    #: The claim the block was written under. Every write of the collection
    #: follows it (``ExperimentRepository._write_claimed``), onto the current
    #: run or the archived one. Not returned by the API.
    claim_id: str
    collection_finished_at: datetime
    collection: dict[str, Any]   # source, prometheus_url, query_step, ...
    artifact: RuntimeMetricsArtifact
    summary: dict[str, Any]      # duration_seconds, cpu{...}, memory{...}
    error: str


class FirmwareFile(TypedDict, total=False):
    """One firmware source file copied into the experiment's own GridFS space."""
    file_name: str
    file_id: ObjectId        # the copy, owned exclusively by this experiment
    origin_file_id: ObjectId  # file in the shared source repository
    size_bytes: int
    sha256: str


class FirmwareRepositorySnapshot(TypedDict, total=False):
    """Frozen view of one shared source repository at experiment start."""
    option_keys: list[str]           # keys in ``source_repository_options``
    source_repository_id: ObjectId   # the shared repo, which may change later
    name: str
    description: str
    files: list[FirmwareFile]
    missing_files: list[FirmwareFile]  # referenced but absent from GridFS
    # The manifest's contract and MAC at start; absent for a repository that
    # had no valid manifest (only runs from before the manifests).
    contract: str
    mac: str


class FirmwareSnapshot(TypedDict, total=False):
    """Immutable record of the firmware an experiment was executed with.

    Source repositories are shared and mutable: editing or deleting one would
    otherwise erase the evidence of what a finished experiment actually ran.
    The snapshot copies every referenced file into GridFS under the sole
    ownership of the experiment, so the delete cascade removes them with it.
    """
    status: str  # "capturing" | "captured" | "partial" | "skipped" | "failed"
    claimed_at: datetime  # only while capturing
    #: The claim the block was written under; the capture's write follows it,
    #: like the runtime metrics'. Not returned by the API.
    claim_id: str
    captured_at: datetime
    schema_version: int
    repositories: list[FirmwareRepositorySnapshot]
    reason: str  # only on skipped
    error: str   # only on failed


class ExperimentRun(TypedDict, total=False):
    """An earlier run of the experiment, archived when it was run again.

    ``ExperimentRepository.run_again`` moves these fields (its ``RUN_FIELDS``)
    off the experiment in the same write that puts it back to ``Waiting``.
    Runs are numbered from 1; the current one is ``len(runs) + 1``.
    """
    number: int
    archived_at: datetime
    status: str
    system_message: str
    start_time: datetime
    end_time: datetime
    resumed_at: datetime
    firmware_snapshot: FirmwareSnapshot
    runtime_metrics: RuntimeMetrics


class Experiment(TypedDict):
    id: str
    name: str
    status: str
    system_message: str
    created_time: datetime
    start_time: datetime
    end_time: datetime
    parameters: Parameters
    source_repository_options: dict[str, ObjectId]
    data_conversion_config: DataConversionConfig
    pareto_front: Optional[list[ParetoFrontItem]]
    #: {items, valid, infeasible, refused}: what the stored front rests on.
    pareto_front_validity: Optional[dict[str, int]]
    analysis_files: dict[str, ObjectId]
    runtime_metrics: Optional[RuntimeMetrics]
    firmware_snapshot: Optional[FirmwareSnapshot]
    #: When an engine restart took this run over (``claim_resume``).
    resumed_at: NotRequired[datetime]
    #: Earlier runs, oldest first. Absent until the experiment is run again.
    runs: NotRequired[list[ExperimentRun]]
