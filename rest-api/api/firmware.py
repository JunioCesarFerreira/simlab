"""The firmware an experiment is created with, checked against its manifest.

Every route that creates something the engine runs on firmware goes through
here: ``POST /experiments`` (batch included), ``POST /seed-study`` and
``POST /scalability``. The rules are pylib.firmware_contract's; this module
only fetches the repositories and turns the problems into a 422.
"""
from typing import Any, Mapping, Optional

from bson import ObjectId
from bson import errors as bson_errors
from fastapi import HTTPException

from pylib import firmware_contract
from pylib.db import MongoRepository


def repositories_of(
    factory: MongoRepository, options: Optional[Mapping[str, Any]],
) -> dict[str, Optional[dict]]:
    """Each key of ``source_repository_options`` with its repository, or None."""
    out: dict[str, Optional[dict]] = {}
    for key, repository_id in (options or {}).items():
        try:
            ObjectId(str(repository_id))
        except (bson_errors.InvalidId, TypeError):
            out[str(key)] = None
            continue
        out[str(key)] = factory.source_repo.get_by_id(str(repository_id))
    return out


def declared_conversion(repositories: Mapping[str, Optional[dict]]) -> Optional[dict]:
    """The conversion the first chosen firmware declares, for a request without one."""
    for key in sorted(repositories):
        manifest, _ = firmware_contract.repository_manifest(repositories[key])
        if manifest is not None:
            return firmware_contract.manifest_conversion(manifest)
    return None


def refuse_unless_runnable(
    parameters: Mapping[str, Any],
    conversion: Optional[Mapping[str, Any]],
    repositories: Mapping[str, Optional[dict]],
) -> None:
    """422 naming every reason the firmware cannot give what the experiment asks."""
    problems = firmware_contract.experiment_problems(parameters, conversion, repositories)
    if problems:
        raise HTTPException(status_code=422, detail="; ".join(problems))
