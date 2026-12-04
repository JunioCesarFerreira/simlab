import logging
import tempfile

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from bson import ObjectId

from pylib.db import MongoRepository
from api.dependencies import get_factory
from api.domain.simulation import SimulationDto
from api.mappers.simulation import simulation_from_mongo, simulation_to_mongo
from api.status_rules import (
    SIMULATION_STATUS_FROM,
    client_move,
    explain_refusal,
    object_id,
    require_created_waiting,
)

log = logging.getLogger(__name__)

router = APIRouter()


@router.post("/", response_model=str)
def create_simulation(
    simulation: SimulationDto,
    factory: MongoRepository = Depends(get_factory)
) -> str:
    """Create a new simulation, ``Waiting``. Returns the generated simulation_id."""
    require_created_waiting(simulation.get("status"), "simulation")
    try:
        doc = simulation_to_mongo(simulation)
        return str(factory.simulation_repo.insert(doc))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/by-individual/{individual_id}", response_model=list[SimulationDto])
def get_simulations_by_individual(
    individual_id: str,
    experiment_id: str | None = None,
    factory: MongoRepository = Depends(get_factory)
) -> list[SimulationDto]:
    """Simulations of one individual (by chromosome hash), within an experiment.

    ``experiment_id`` should always be given. A chromosome hash is stable
    across experiments, so without it the answer includes every run of that
    chromosome ever made — which is what made an individual's panel show
    simulations belonging to other experiments.
    """
    try:
        scope = ObjectId(experiment_id) if experiment_id else None
    except Exception:
        raise HTTPException(status_code=422, detail="invalid experiment_id")
    try:
        docs = factory.simulation_repo.find_by_individual(individual_id, scope)
        return [simulation_from_mongo(d) for d in docs]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/by-status/{status}", response_model=list[SimulationDto])
def get_simulations_by_status(
    status: str,
    factory: MongoRepository = Depends(get_factory)
) -> list[SimulationDto]:
    """Retrieve all simulations with a given status."""
    try:
        docs = factory.simulation_repo.find_by_status(status)
        return [simulation_from_mongo(d) for d in docs]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{sim_id}", response_model=SimulationDto)
def get_simulation(
    sim_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> SimulationDto:
    """Retrieve a simulation by its ObjectId."""
    try:
        doc = factory.simulation_repo.get(sim_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Simulation not found")
        return simulation_from_mongo(doc)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.put("/{sim_id}", response_model=bool)
def update_simulation(
    sim_id: str,
    updates: dict,
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Annotate a simulation. Its status, results and files are the
    master-node's; storing any field here let a client rewrite a result."""
    other = sorted(set(updates) - {"system_message"})
    if other or not isinstance(updates.get("system_message"), str):
        raise HTTPException(
            status_code=422,
            detail=f"only system_message (a string) can be changed here, not {other}")
    try:
        return factory.simulation_repo.update(ObjectId(sim_id), {"system_message": updates["system_message"]})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{sim_id}", response_model=bool)
def delete_simulation(
    sim_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Delete a simulation by its ObjectId."""
    try:
        return factory.simulation_repo.delete_by_id(ObjectId(sim_id))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{sim_id}/file/{field_name}")
def download_simulation_file(
    sim_id: str,
    field_name: str,
    factory: MongoRepository = Depends(get_factory)
):
    """Download a GridFS file referenced by a simulation field (e.g. log_cooja_id)."""
    try:
        sim = factory.simulation_repo.get(sim_id)
        if not sim:
            raise HTTPException(status_code=404, detail="Simulation not found")
        file_id = sim.get(field_name)
        if not file_id:
            raise HTTPException(status_code=404, detail=f"Field '{field_name}' is empty")
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = tmp.name
        factory.fs_handler.download_file(ObjectId(file_id), tmp_path)
        return FileResponse(tmp_path, filename=f"{field_name}_{sim_id}", media_type="application/octet-stream")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#: Written on a simulation abandoned through the status route.
ABANDONED_MESSAGE = (
    "Abandoned by an operator through the API while Running; a result this "
    "run reports later is kept on it, not published"
)


@router.patch("/{sim_id}/status", response_model=bool)
def update_simulation_status(
    sim_id: str,
    new_status: str,
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Abandon a run whose host will not come back: ``Error``, from ``Running``.

    Every other status of a simulation is written by the master-node, which
    runs it, or by the engine, which creates it; the rules are in
    ``api/status_rules.py``. The attempt is revoked in the same write, so a
    follower that reaches the host later cannot publish over the decision —
    the result it brings back is kept on the simulation as ``late_result``,
    with its metrics unused — and the generation is closed if nothing else in
    it is active; the master-node's periodic pass would do it too, one health
    cycle later.

    Only for a host that is gone for good: while it may come back, the result
    is still there to be collected.
    """
    oid = object_id(sim_id, "sim_id")
    allowed_from = client_move(
        new_status, SIMULATION_STATUS_FROM,
        owner="the master-node (Running, Done, Error) and the engine (Waiting)")
    try:
        before = factory.simulation_repo.abandon(oid, ABANDONED_MESSAGE)
        current = None if before is not None else factory.simulation_repo.get(sim_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    if before is None:
        return explain_refusal(current, new_status, allowed_from, "Simulation")
    log.warning(
        "Simulation %s abandoned through the API (attempt %s revoked)",
        sim_id, before.get("attempt_id"))
    _close_generation(factory, before.get("generation_id"), sim_id)
    return True


def _close_generation(factory: MongoRepository, generation_id, sim_id: str) -> None:
    """Re-evaluate the generation of an abandoned simulation; never fatal.

    Every path that fails a simulation does this, and the one that did not —
    the stale-reservation sweep — left a generation open for ever. A failure
    here does not undo the abandon: the master-node's periodic pass closes any
    generation left open with nothing active in it.
    """
    if not generation_id:
        return
    try:
        factory.generation_repo.close_if_finished(generation_id)
    except Exception:
        log.exception(
            "Could not close generation %s after abandoning %s; the "
            "master-node's periodic pass will", generation_id, sim_id)
