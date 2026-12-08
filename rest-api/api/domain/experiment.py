from typing import Optional, NotRequired
from datetime import datetime
from typing import TypedDict, Any

from pylib.db.models import Parameters
from api.domain.generation import GenerationDto


class MetricItemDto(TypedDict):
    name: str
    kind: str
    column: str
    q: NotRequired[float]
    scale: NotRequired[float]
    # ratio_sum / ratio_sum_max divide by this CSV column. Declared so that
    # validation keeps it: an undeclared key would be dropped on the way in.
    denominator: NotRequired[str]


class DataConversionConfigDto(TypedDict):
    node_col: str
    time_col: str
    # The firmware's hops column (its manifest's roles.hops). Declared so that
    # validation keeps it: an undeclared key would be dropped on the way in.
    hops_col: NotRequired[str]
    metrics: list[MetricItemDto]


class ParetoFrontItemDto(TypedDict):
    chromosome: dict[str, Any]
    objectives: dict[str, float]
    #: {state, objective_used, valid}: whether the vector is a measurement, a
    #: constraint penalty or a placeholder. Absent on fronts written before
    #: the engine recorded it.
    evaluation: NotRequired[Optional[dict[str, Any]]]


class RuntimeMetricsArtifactDto(TypedDict, total=False):
    storage: str
    file_id: str
    filename: str
    content_type: str
    compression: str
    size_bytes: int
    sha256: str
    schema_version: int


class RuntimeMetricsDto(TypedDict, total=False):
    """Computational telemetry summary of an experiment run.

    Only the summary and the GridFS artifact reference — the full time series
    are served on demand by GET /experiments/{experiment_id}/runtime-metrics.
    """
    status: str
    started_at: Optional[datetime]
    finished_at: Optional[datetime]
    collection_finished_at: Optional[datetime]
    summary: dict[str, Any]
    artifact: RuntimeMetricsArtifactDto
    error: str


class FirmwareFileDto(TypedDict, total=False):
    file_name: str
    file_id: str          # GridFS copy owned by the experiment
    origin_file_id: str   # file in the shared source repository
    size_bytes: int
    sha256: str


class FirmwareRepositorySnapshotDto(TypedDict, total=False):
    option_keys: list[str]
    source_repository_id: str
    name: str
    description: str
    files: list[FirmwareFileDto]
    missing_files: list[FirmwareFileDto]
    contract: str
    mac: str


class FirmwareSnapshotDto(TypedDict, total=False):
    """Immutable record of the firmware an experiment was executed with."""
    status: str
    captured_at: Optional[datetime]
    schema_version: int
    repositories: list[FirmwareRepositorySnapshotDto]
    reason: str
    error: str


class PlacementWorkerDto(TypedDict, total=False):
    """One Cooja container's share of an experiment's simulations."""
    resource_id: Optional[str]
    resource_name: str
    total: int
    done: int
    failed: int
    active: int
    #: Percentage of the *placed* simulations, not of every simulation: a run
    #: that never reached a container belongs to no worker.
    share: float
    #: Mean ``end_time - start_time`` of the runs that finished Done; ``None``
    #: when none did. Failed runs stop at arbitrary points and are left out.
    mean_duration_sec: Optional[float]


class PlacementHostDto(TypedDict, total=False):
    host_id: Optional[str]
    host_name: str
    total: int
    done: int
    failed: int
    active: int
    share: float
    #: Weighted by run across the host's workers.
    mean_duration_sec: Optional[float]
    workers: list[PlacementWorkerDto]


class PlacementDistributionDto(TypedDict, total=False):
    """Where an experiment's simulations actually ran.

    Counted per simulation document, so a replica that was repeated counts on
    both containers that ran it — the question here is how much work each
    machine did, not how many distinct replicas the evaluation rests on.

    ``unplaced`` is published rather than hidden: a simulation still waiting,
    or one that failed before a reservation, has no container, and leaving it
    out would make the shares describe a smaller experiment than the real one.
    """
    total: int
    placed: int
    unplaced: int
    hosts: list[PlacementHostDto]


class ExperimentRunDto(TypedDict, total=False):
    """One earlier execution of the experiment, archived when it was run again.

    Running an experiment again continues it from its last generation; what
    belongs to one execution is kept here instead of being overwritten.
    ``number`` counts executions from 1; the current one is ``len(runs) + 1``.
    """
    number: int
    status: str
    system_message: Optional[str]
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    resumed_at: Optional[datetime]
    archived_at: Optional[datetime]
    runtime_metrics: Optional[RuntimeMetricsDto]
    firmware_snapshot: Optional[FirmwareSnapshotDto]


class ExperimentDto(TypedDict):
    id: Optional[str]
    name: str
    status: Optional[str]
    system_message: Optional[str]
    created_time: Optional[datetime]
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    parameters: Parameters
    source_repository_options: dict[str, str]
    data_conversion_config: DataConversionConfigDto
    pareto_front: Optional[list[ParetoFrontItemDto]]
    #: {items, valid, infeasible, refused} for the stored front.
    pareto_front_validity: NotRequired[Optional[dict[str, int]]]
    generations: NotRequired[list[GenerationDto]]
    analysis_files: NotRequired[dict[str, str]]
    runtime_metrics: NotRequired[Optional[RuntimeMetricsDto]]
    firmware_snapshot: NotRequired[Optional[FirmwareSnapshotDto]]
    #: Earlier executions, oldest first; set by the API, never by a client.
    runs: NotRequired[list[ExperimentRunDto]]


class ExperimentFullDto(TypedDict):
    """Experiment with all generations and individuals fully embedded."""
    id: Optional[str]
    name: str
    status: Optional[str]
    system_message: Optional[str]
    created_time: Optional[datetime]
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    parameters: Parameters
    source_repository_options: dict[str, str]
    data_conversion_config: DataConversionConfigDto
    pareto_front: Optional[list[ParetoFrontItemDto]]
    pareto_front_validity: NotRequired[Optional[dict[str, int]]]
    analysis_files: NotRequired[dict[str, str]]
    runtime_metrics: NotRequired[Optional[RuntimeMetricsDto]]
    firmware_snapshot: NotRequired[Optional[FirmwareSnapshotDto]]
    #: Earlier executions, oldest first; set by the API, never by a client.
    runs: NotRequired[list[ExperimentRunDto]]
    generations: list[GenerationDto]


class ExperimentInfoDto(TypedDict, total=False):
    id: Optional[str]
    name: str
    # Present in GET /experiments/ responses; omitted by /by-status/{status},
    # where the status is implied by the route.
    status: Optional[str]
    system_message: Optional[str]
    start_time: Optional[datetime]
    end_time: Optional[datetime]
    is_synthetic: bool
    synthetic_bench: Optional[str]
