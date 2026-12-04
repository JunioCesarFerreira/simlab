"""Which status a client may write, and from which.

The statuses of experiments, generations and simulations belong to the
services: the engine starts and finishes experiments and creates generations
and simulations, the master-node runs simulations and closes generations. A
client that writes one of those breaks a guard the services rely on. The
old, unconditional routes allowed each of these:

* a ``Running`` simulation put back to ``Waiting`` is queued and run a second
  time while its first run goes on;
* a ``Done`` simulation turned into ``Error`` rewrites a result the optimiser
  has already read — the master-node itself never writes a failure over one;
* a generation set to ``Done`` makes the engine evolve from whatever results
  exist at that moment.

So experiments and simulations each have a table of the moves a client may
make, and everything else is refused: **422** for a status that is a
service's to set, **409** for a move the table does not allow from where the
document is. The write is conditional on the status it starts from, so a
status that changes between the request and the write is never overwritten.
Asking for the status a document already has is a no-op.

Generations have no status route at all. A generation's status is decided
from its simulations, by the master-node and the engine, and there is no
status a client could safely set on one.

The diagrams of every transition, with who makes it, are in
``docs/markdown/STATUS_LIFECYCLE.md``.
"""
from typing import Optional

from bson import ObjectId, errors as bson_errors
from fastapi import HTTPException

from pylib.db.models.enums import EnumStatus

_WAITING = EnumStatus.WAITING.value
_RUNNING = EnumStatus.RUNNING.value
_DONE = EnumStatus.DONE.value
_ERROR = EnumStatus.ERROR.value
_CANCELLED = EnumStatus.CANCELLED.value

#: Cancel an experiment that waits or runs; put a finished one back to
#: ``Waiting``, which the engine then *continues* from its last generation.
#: A running experiment cannot go back to ``Waiting``: the engine would start
#: it a second time.
EXPERIMENT_STATUS_FROM: dict[str, tuple[str, ...]] = {
    _CANCELLED: (_WAITING, _RUNNING),
    _WAITING: (_DONE, _ERROR, _CANCELLED),
}

#: Abandon a run whose host will not come back. The reconciliation never
#: fails a run it cannot reach — that is what keeps a network outage from
#: destroying results — so when the host is gone for good this is the only
#: way the simulation, and its generation, can end.
SIMULATION_STATUS_FROM: dict[str, tuple[str, ...]] = {
    _ERROR: (_RUNNING,),
}

def require_created_waiting(status: Optional[str], what: str) -> None:
    """A document is created ``Waiting``, or **422**.

    The creation routes stored whatever status they were sent, so a client
    could create an experiment already ``Done`` — the record of a run that
    never happened, which the engine never starts — or a simulation already
    ``Done``, a result no run produced, read by the aggregation like any
    other. No transition table guards a status written at birth, so the birth
    is guarded here.
    """
    if status != _WAITING:
        raise HTTPException(
            status_code=422,
            detail=(f"a new {what} is created {_WAITING}, not {status!r}; "
                    "every later status is set by the services"))


def object_id(value: str, field: str) -> ObjectId:
    """The id in the path, or **400** — before anything else is decided."""
    try:
        return ObjectId(value)
    except (bson_errors.InvalidId, TypeError):
        raise HTTPException(status_code=400, detail=f"Invalid {field}") from None


def require_known_status(new_status: str) -> None:
    """**422** for a value that is not a status at all."""
    valid = {s.value for s in EnumStatus}
    if new_status not in valid:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid status {new_status!r}; expected one of {sorted(valid)}")


def client_move(
    new_status: str, table: dict[str, tuple[str, ...]], owner: str
) -> tuple[str, ...]:
    """The statuses ``new_status`` may be reached from, or **422**.

    ``owner`` names who sets the statuses a client may not, for the message.
    """
    require_known_status(new_status)
    allowed_from = table.get(new_status)
    if allowed_from is None:
        settable = sorted(table)
        raise HTTPException(
            status_code=422,
            detail=(f"{new_status} is set by {owner}; a client sets "
                    f"{settable if settable else 'no status'} here"))
    return allowed_from


def explain_refusal(
    current: Optional[dict],
    new_status: str,
    allowed_from: tuple[str, ...],
    what: str,
) -> bool:
    """Why a conditional status write matched nothing.

    Returns ``True`` when the document already has ``new_status`` (a no-op);
    raises **404** when it does not exist and **409** when the move is not
    allowed from where it is.
    """
    if not current:
        raise HTTPException(status_code=404, detail=f"{what} not found")
    if current.get("status") == new_status:
        return True
    raise HTTPException(
        status_code=409,
        detail=(f"cannot go from {current.get('status')} to {new_status}; "
                f"{new_status} is reached from {sorted(allowed_from)}"))
