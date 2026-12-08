"""The engine checks the firmware again before an experiment starts.

The API refuses an experiment whose firmware cannot give what it asks, but
source repositories stay editable after that: a manifest removed or changed,
or a finished experiment run again much later. Started anyway, every
simulation would run and every objective be NaN.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from bson import ObjectId

import pylib.db
from pylib.firmware_contract import manifest_conversion

FIRMWARE = Path(__file__).resolve().parents[2] / "firmware"
CSMA_ID, TSCH_ID = ObjectId(), ObjectId()


def _repository(directory: str) -> dict:
    return {"name": directory, "source_files": [],
            "manifest": json.loads((FIRMWARE / directory / "simlab-metrics.json").read_text())}


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(pylib.db, "create_mongo_repository_factory", lambda *_: MagicMock())
    monkeypatch.delitem(sys.modules, "engine", raising=False)
    module = importlib.import_module("engine")
    mongo = MagicMock()
    repositories = {str(CSMA_ID): _repository("rpl-udp-csma-v2"),
                    str(TSCH_ID): _repository("rpl-udp-tsch-v2")}
    mongo.source_repo.get_by_id.side_effect = lambda rid: repositories.get(str(rid))
    monkeypatch.setattr(module, "mongo", mongo)
    module.captured = []
    monkeypatch.setattr(module, "capture_firmware_snapshot",
                        lambda _m, doc: module.captured.append(doc["_id"]))
    module.strategy = MagicMock()
    monkeypatch.setattr(module, "select_strategy", lambda _doc: module.strategy)
    module.repositories = repositories
    return module


def _experiment(options=None, **over) -> dict:
    conversion = manifest_conversion(_repository("rpl-udp-csma-v2")["manifest"])
    doc = {
        "_id": ObjectId(),
        "parameters": {"objectives": [{"metric_name": "latency", "goal": "min"}]},
        "source_repository_options": options or {"csma": CSMA_ID, "tsch": TSCH_ID},
        "data_conversion_config": conversion,
    }
    doc.update(over)
    return doc


def _written(engine):
    return engine.mongo.experiment_repo.update_unless_cancelled.call_args.args


def test_an_experiment_its_firmware_can_run_starts(engine):
    doc = _experiment()
    assert engine.process_experiment(doc) is True
    engine.strategy.start.assert_called_once()
    assert engine.captured == [doc["_id"]]


def test_a_manifest_removed_after_creation_stops_the_start(engine):
    del engine.repositories[str(TSCH_ID)]["manifest"]
    doc = _experiment()

    assert engine.process_experiment(doc) is False

    engine.strategy.start.assert_not_called()
    assert engine.captured == [], "nothing runs, so there is nothing to record"
    exp_id, fields = _written(engine)
    assert exp_id == str(doc["_id"])
    assert fields["status"] == "Error" and fields["end_time"] is not None
    assert fields["system_message"].startswith("The firmware cannot run this experiment: ")
    assert "rpl-udp-tsch-v2' cannot be chosen" in fields["system_message"]


def test_a_repository_deleted_after_creation(engine):
    del engine.repositories[str(CSMA_ID)]
    assert engine.process_experiment(_experiment()) is False
    assert "the repository does not exist" in _written(engine)[1]["system_message"]


def test_a_manifest_that_no_longer_declares_an_objective(engine):
    doc = _experiment(parameters={"objectives": [{"metric_name": "latency_p99"}]})
    assert engine.process_experiment(doc) is False
    assert "no metric 'latency_p99'" in _written(engine)[1]["system_message"]


def test_a_synthetic_experiment_is_not_checked(engine):
    doc = _experiment(options={}, parameters={
        "objectives": [{"metric_name": "f1"}], "simulation": {"synthetic": {"enabled": True}}})
    assert engine.process_experiment(doc) is True


def test_a_check_that_fails_refuses_rather_than_guesses(engine):
    engine.mongo.source_repo.get_by_id.side_effect = RuntimeError("mongo down")
    assert engine.process_experiment(_experiment()) is False
    assert "could not be checked: RuntimeError: mongo down" in _written(engine)[1]["system_message"]


def test_a_resumed_run_is_not_checked_again(engine):
    """It was checked when it started, or started before the manifests;
    refusing it now would abandon it halfway."""
    del engine.repositories[str(TSCH_ID)]["manifest"]
    doc = _experiment()
    engine.mongo.experiment_repo.claim_resume.return_value = True

    engine.resume_experiment(doc)

    engine.strategy.start.assert_called_once()
