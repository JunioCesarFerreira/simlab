from fastapi import APIRouter, Depends, HTTPException
from bson import ObjectId

from pylib.db import MongoRepository
from api.dependencies import get_factory
from api.domain.generation import GenerationDto
from api.mappers.generation import generation_from_mongo
from api.status_rules import GENERATION_STATUS_FROM, client_move, object_id

router = APIRouter()


def _build_generation(gen: dict, factory: MongoRepository) -> GenerationDto:
    individuals = factory.individual_repo.find_by_generation(gen["_id"])
    return generation_from_mongo(gen, individuals)


@router.get("/by-experiment/{experiment_id}", response_model=list[GenerationDto])
def get_generations_by_experiment(
    experiment_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> list[GenerationDto]:
    """Retrieve all generations of an experiment ordered by index, each with its individuals."""
    try:
        gens = factory.generation_repo.find_by_experiment(ObjectId(experiment_id))
        individuals = factory.individual_repo.find_grouped_by_experiment(ObjectId(experiment_id))
        return [generation_from_mongo(g, individuals.get(g["_id"], [])) for g in gens]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/by-status/{status}", response_model=list[GenerationDto])
def get_generations_by_status(
    status: str,
    factory: MongoRepository = Depends(get_factory)
) -> list[GenerationDto]:
    """Retrieve all generations with a given status."""
    try:
        gens = factory.generation_repo.find_by_status(status)
        return [_build_generation(g, factory) for g in gens]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{generation_id}", response_model=GenerationDto)
def get_generation(
    generation_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> GenerationDto:
    """Retrieve a single generation by its ObjectId, including its individuals."""
    try:
        doc = factory.generation_repo.get(generation_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Generation not found")
        return _build_generation(doc, factory)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/{generation_id}/status", response_model=bool)
def update_generation_status(generation_id: str, new_status: str) -> bool:
    """Refused for every status: a generation's status is decided from its simulations.

    The master-node closes a generation (``Done`` or ``Error``) once nothing
    in it is active, and the engine reopens one (``Running``) to repeat a
    failed replica. Nothing a client could write is safe: ``Done`` or
    ``Error`` makes the engine evolve from whatever results exist, and
    ``Cancelled`` is no terminal state for the engine, which would then wait
    for ever. To stop an experiment, cancel the experiment.

    Kept, rather than removed, so a client that tries gets the reason instead
    of a 405. An invalid id is a 400, an unknown status a 422, and any status
    a 422. See ``api/status_rules.py``.
    """
    object_id(generation_id, "generation_id")
    client_move(
        new_status, GENERATION_STATUS_FROM,
        owner="the master-node (Done, Error) and the engine (Waiting, Running)")
    # The table is empty, so `client_move` has already refused.
    raise AssertionError("GENERATION_STATUS_FROM must stay empty")
