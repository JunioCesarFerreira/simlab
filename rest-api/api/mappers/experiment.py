from copy import deepcopy
from typing import Any, Optional
from bson import ObjectId

from pylib.db.models import Experiment
from api.domain.experiment import (
    ExperimentDto,
    ExperimentFullDto,
    ExperimentInfoDto,
    ExperimentRunDto,
    FirmwareFileDto,
    FirmwareRepositorySnapshotDto,
    FirmwareSnapshotDto,
    ParetoFrontItemDto,
    RuntimeMetricsDto,
)
from api.domain.generation import GenerationDto
from api.mappers.helpers import oid_to_str, str_to_oid, pop_id, dict_oid_to_str, dict_str_to_oid


def _pareto_item(item: dict) -> dict:
    out = {"chromosome": item.get("chromosome", {}), "objectives": item.get("objectives", {})}
    # Carried when present: it is what tells a penalty from a measurement.
    if item.get("evaluation") is not None:
        out["evaluation"] = item["evaluation"]
    return out


def _pareto_from_mongo(pf: Optional[list[dict]]) -> Optional[list[ParetoFrontItemDto]]:
    if not pf:
        return None
    return [_pareto_item(item) for item in pf]  # type: ignore[misc]


def _pareto_to_mongo(pf: Optional[list[ParetoFrontItemDto]]) -> Optional[list[dict]]:
    if not pf:
        return None
    return [_pareto_item(dict(item)) for item in pf]


def _analysis_files_to_str(d: dict) -> dict[str, str]:
    return {k: oid_to_str(v) for k, v in (d or {}).items()}


def _analysis_files_to_oid(d: dict) -> dict[str, ObjectId]:
    return {k: str_to_oid(v) for k, v in (d or {}).items() if str_to_oid(v) is not None}


def _runtime_metrics_from_mongo(rm: Optional[dict]) -> Optional[RuntimeMetricsDto]:
    """Summary block only — the raw series stay in GridFS. The internal
    ``collection`` metadata (queries, urls) is not exposed to clients."""
    if not rm:
        return None
    dto: RuntimeMetricsDto = {
        "status": rm.get("status", ""),
        "started_at": rm.get("started_at"),
        "finished_at": rm.get("finished_at"),
        "collection_finished_at": rm.get("collection_finished_at"),
        "summary": rm.get("summary") or {},
    }
    artifact = rm.get("artifact")
    if artifact:
        dto["artifact"] = {**artifact, "file_id": oid_to_str(artifact.get("file_id"))}
    if rm.get("error"):
        dto["error"] = rm["error"]
    return dto


def _firmware_file_from_mongo(f: dict) -> FirmwareFileDto:
    dto: FirmwareFileDto = {
        "file_name": f.get("file_name", ""),
        "file_id": oid_to_str(f.get("file_id")),
        "origin_file_id": oid_to_str(f.get("origin_file_id")),
    }
    if f.get("size_bytes") is not None:
        dto["size_bytes"] = int(f["size_bytes"])
    if f.get("sha256"):
        dto["sha256"] = f["sha256"]
    return dto


def firmware_snapshot_from_mongo(fw: Optional[dict]) -> Optional[FirmwareSnapshotDto]:
    """Expose the firmware snapshot with GridFS ids as strings.

    The internal ``claimed_at`` marker is not part of the contract: it only
    exists to make the capture idempotent while it is in flight.
    """
    if not fw:
        return None
    repositories: list[FirmwareRepositorySnapshotDto] = []
    for repo in fw.get("repositories") or []:
        repositories.append({
            "option_keys": [str(k) for k in (repo.get("option_keys") or [])],
            "source_repository_id": oid_to_str(repo.get("source_repository_id")),
            "name": repo.get("name", ""),
            "description": repo.get("description", ""),
            "files": [_firmware_file_from_mongo(f) for f in (repo.get("files") or [])],
            "missing_files": [
                _firmware_file_from_mongo(f) for f in (repo.get("missing_files") or [])
            ],
            **{k: str(repo[k]) for k in ("contract", "mac") if repo.get(k)},
        })
    dto: FirmwareSnapshotDto = {
        "status": fw.get("status", ""),
        "captured_at": fw.get("captured_at"),
        "schema_version": int(fw.get("schema_version", 0) or 0),
        "repositories": repositories,
    }
    if fw.get("reason"):
        dto["reason"] = fw["reason"]
    if fw.get("error"):
        dto["error"] = fw["error"]
    return dto


def _parameters_from_mongo(parameters: dict) -> dict:
    """``algorithm`` is always present on the way out: a batch written straight
    to MongoDB has none, and readers iterate over it."""
    if not parameters:
        return parameters
    return {**parameters, "algorithm": parameters.get("algorithm") or {}}


def experiment_from_mongo(doc: dict) -> ExperimentDto:
    id_str, d = pop_id(doc)
    return {
        "id": id_str,
        "name": d.get("name", ""),
        "status": d.get("status", ""),
        "system_message": d.get("system_message", ""),
        "created_time": d.get("created_time"),
        "start_time": d.get("start_time"),
        "end_time": d.get("end_time"),
        "parameters": _parameters_from_mongo(d.get("parameters", {})),
        "source_repository_options": dict_oid_to_str(d.get("source_repository_options", {})),
        "data_conversion_config": d.get("data_conversion_config", {}),
        "pareto_front": _pareto_from_mongo(d.get("pareto_front")),
        "pareto_front_validity": d.get("pareto_front_validity"),
        "analysis_files": _analysis_files_to_str(d.get("analysis_files", {})),
        "runtime_metrics": _runtime_metrics_from_mongo(d.get("runtime_metrics")),
        "firmware_snapshot": firmware_snapshot_from_mongo(d.get("firmware_snapshot")),
        "runs": [_run_from_mongo(r) for r in (d.get("runs") or []) if isinstance(r, dict)],
    }


def _run_from_mongo(run: dict) -> ExperimentRunDto:
    """One archived execution, with its blocks exposed as the current ones are."""
    return {
        "number": int(run.get("number") or 0),
        "status": run.get("status", ""),
        "system_message": run.get("system_message", ""),
        "start_time": run.get("start_time"),
        "end_time": run.get("end_time"),
        "resumed_at": run.get("resumed_at"),
        "archived_at": run.get("archived_at"),
        "runtime_metrics": _runtime_metrics_from_mongo(run.get("runtime_metrics")),
        "firmware_snapshot": firmware_snapshot_from_mongo(run.get("firmware_snapshot")),
    }


def experiment_full_from_mongo(doc: dict, generations: list[GenerationDto]) -> ExperimentFullDto:
    base = experiment_from_mongo(doc)
    return {**base, "generations": generations}


def experiment_info_from_mongo(doc: dict) -> ExperimentInfoDto:
    id_str, d = pop_id(doc)
    syn_cfg: dict = ((d.get("parameters") or {}).get("simulation") or {}).get("synthetic") or {}
    is_synthetic: bool = bool(syn_cfg.get("enabled", False))
    info: ExperimentInfoDto = {
        "id": id_str,
        "name": d.get("name", ""),
        "system_message": d.get("system_message", ""),
        "start_time": d.get("start_time"),
        "end_time": d.get("end_time"),
        "is_synthetic": is_synthetic,
        "synthetic_bench": syn_cfg.get("bench") if is_synthetic else None,
    }
    # Only present when the query projected it (find_all_info); the by-status
    # listing omits it because the route already implies the status.
    if "status" in d:
        info["status"] = d["status"]
    return info


def experiment_to_mongo(dto: ExperimentDto) -> Experiment:
    d = deepcopy(dto)
    exp: dict[str, Any] = {}

    if d.get("id"):
        exp["_id"] = str_to_oid(d["id"])

    exp["name"] = d.get("name", "")
    exp["status"] = d.get("status", "") or ""
    exp["system_message"] = d.get("system_message", "") or ""
    exp["created_time"] = d.get("created_time")
    exp["start_time"] = d.get("start_time")
    exp["end_time"] = d.get("end_time")
    exp["parameters"] = d.get("parameters", {})
    exp["source_repository_options"] = dict_str_to_oid(d.get("source_repository_options") or {})
    exp["data_conversion_config"] = d.get("data_conversion_config") or {}
    exp["pareto_front"] = _pareto_to_mongo(d.get("pareto_front"))
    exp["analysis_files"] = _analysis_files_to_oid(d.get("analysis_files") or {})

    return exp  # type: ignore[return-value]
