from typing import NotRequired, Optional, TypedDict
from datetime import datetime
from bson import ObjectId

from pylib.config.simulator import SimulationConfig


class LateResult(TypedDict, total=False):
    """A result that came back after its simulation had been failed.

    Kept on the failed simulation — testlog, CSV and ``partial_metrics`` —
    and never published: the decision stood, and the replica was repeated.
    Written by ``SimulationRepository.keep_late_result``.
    """
    attempt_id: str        # the attempt whose run produced it
    collected_at: datetime
    collected_by: str      # "runner" (its follower) or "health" (a held worker)
    exit_code: Optional[int]  # what run.exit said; None when nothing was recorded
    note: str


class Simulation(TypedDict):
    id: str
    experiment_id: ObjectId
    generation_id: ObjectId      
    individual_id: str           
    status: str
    system_message: str
    random_seed: int
    start_time: datetime
    end_time: datetime
    parameters: SimulationConfig
    pos_file_id: ObjectId
    csc_file_id: ObjectId
    source_repository_id: ObjectId
    log_cooja_id: ObjectId
    runtime_log_id: ObjectId
    csv_log_id: ObjectId
    network_metrics: dict[str, float]
    dodag: Optional[dict]
    # Placement, written at reservation time by the master-node's dispatcher.
    # Host and resource names are denormalized so a finished simulation still
    # says where it ran after the registration is edited or removed.
    assigned_host_id: ObjectId
    assigned_host_name: str
    assigned_resource_id: ObjectId
    assigned_resource_name: str
    assigned_container_id: Optional[str]
    attempt_id: str
    assigned_at: datetime
    remote_pid: Optional[int]
    # One copy of a scalability wave. The scheduler never holds it for a
    # faster worker: the wave only measures N if its N run at the same time.
    benchmark: NotRequired[bool]
    # A result that came back after this simulation was failed; see LateResult.
    late_result: NotRequired[LateResult]
