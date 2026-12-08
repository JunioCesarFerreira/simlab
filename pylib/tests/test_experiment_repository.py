"""Tests for ExperimentRepository artifact cleanup on delete.

The delete cascade must remove every GridFS artifact owned exclusively by an
experiment (topology pictures, simulation position/config/log/csv files and
analysis files) while leaving shared artifacts — source-code repositories —
untouched.  A live MongoDB / GridFS is out of scope here, so we exercise the
pure helpers and invariants that guarantee that contract.
"""
from unittest.mock import MagicMock, patch

from bson import ObjectId

from pylib.db.repositories.experiment import ExperimentRepository


class _FakeGridFS:
    """Minimal GridFS stand-in recording deletions and simulating failures."""

    def __init__(self, missing: set[ObjectId] | None = None):
        self.deleted: list[ObjectId] = []
        self._missing = missing or set()

    def delete(self, file_id: ObjectId) -> None:
        if file_id in self._missing:
            raise RuntimeError("no such file")
        self.deleted.append(file_id)


class TestDeleteFiles:
    def test_deletes_each_valid_id_once(self):
        a, b = ObjectId(), ObjectId()
        fs = _FakeGridFS()
        # b is duplicated and must only be deleted once
        deleted = ExperimentRepository._delete_files(fs, [a, b, b])
        assert deleted == 2
        assert sorted(fs.deleted, key=str) == sorted([a, b], key=str)

    def test_skips_none_and_non_objectid(self):
        valid = ObjectId()
        fs = _FakeGridFS()
        deleted = ExperimentRepository._delete_files(fs, [None, "", valid, 123])
        assert deleted == 1
        assert fs.deleted == [valid]

    def test_tolerates_missing_files(self):
        present, missing = ObjectId(), ObjectId()
        fs = _FakeGridFS(missing={missing})
        # missing raises inside fs.delete but must not abort the loop
        deleted = ExperimentRepository._delete_files(fs, [missing, present])
        assert deleted == 1
        assert fs.deleted == [present]


class TestSharedArtifactExclusion:
    def test_source_repository_not_collected(self):
        # Shared source code must never be part of the per-experiment purge.
        assert "source_repository_id" not in ExperimentRepository._SIM_FILE_FIELDS

    def test_owned_simulation_files_collected(self):
        for field in ("pos_file_id", "csc_file_id",
                      "log_cooja_id", "runtime_log_id", "csv_log_id"):
            assert field in ExperimentRepository._SIM_FILE_FIELDS


class TestFirmwareSnapshotCleanup:
    """The firmware copies belong to one experiment and die with it."""

    def _snapshot(self, copy_a, copy_b, origin):
        return {"repositories": [
            {"name": "csma-fw", "files": [
                {"file_name": "node.c", "file_id": copy_a, "origin_file_id": origin},
            ]},
            {"name": "tsch-fw", "files": [
                {"file_name": "node.c", "file_id": copy_b, "origin_file_id": origin},
            ]},
        ]}

    def test_collects_every_copy(self):
        copy_a, copy_b, origin = ObjectId(), ObjectId(), ObjectId()
        ids = ExperimentRepository._collect_firmware_file_ids(
            self._snapshot(copy_a, copy_b, origin)
        )
        assert ids == [copy_a, copy_b]

    def test_never_collects_the_shared_original(self):
        copy_a, copy_b, origin = ObjectId(), ObjectId(), ObjectId()
        ids = ExperimentRepository._collect_firmware_file_ids(
            self._snapshot(copy_a, copy_b, origin)
        )
        # Deleting origin_file_id would corrupt the shared source repository.
        assert origin not in ids

    def test_ignores_missing_files_without_a_copy(self):
        copy_a = ObjectId()
        snapshot = {"repositories": [{
            "name": "fw",
            "files": [{"file_name": "node.c", "file_id": copy_a}],
            "missing_files": [{"file_name": "root.c", "origin_file_id": ObjectId()}],
        }]}
        assert ExperimentRepository._collect_firmware_file_ids(snapshot) == [copy_a]

    def test_tolerates_absent_or_empty_snapshots(self):
        assert ExperimentRepository._collect_firmware_file_ids(None) == []
        assert ExperimentRepository._collect_firmware_file_ids({}) == []
        assert ExperimentRepository._collect_firmware_file_ids(
            {"status": "skipped", "repositories": []}
        ) == []


class TestCancellation:
    def repo(self, document=None):
        connection = MagicMock()
        db = connection.connect.return_value.__enter__.return_value
        collection = db.__getitem__.return_value
        collection.find_one.return_value = document
        collection.update_one.return_value.matched_count = 1
        return ExperimentRepository(connection), collection

    def test_a_deleted_experiment_must_stop_too(self):
        repo, _ = self.repo(None)

        assert repo.is_cancelled(str(ObjectId())) is True

    def test_a_running_one_must_not(self):
        repo, _ = self.repo({"status": "Running"})

        assert repo.is_cancelled(str(ObjectId())) is False

    def test_the_write_is_conditioned_on_not_cancelled(self):
        repo, collection = self.repo()
        exp_id = ObjectId()

        assert repo.update_unless_cancelled(str(exp_id), {"status": "Done"}) is True

        assert collection.update_one.call_args.args[0] == {
            "_id": exp_id, "status": {"$ne": "Cancelled"}}


class TestStatusFrom:
    def test_the_write_is_conditioned_on_the_current_status(self):
        connection = MagicMock()
        collection = connection.connect.return_value.__enter__.return_value.__getitem__.return_value
        collection.update_one.return_value.matched_count = 0
        exp_id = ObjectId()

        assert ExperimentRepository(connection).update_status_from(
            str(exp_id), "Waiting", ("Done", "Error")) is False

        query, change = collection.update_one.call_args.args
        assert query == {"_id": exp_id, "status": {"$in": ["Done", "Error"]}}
        assert change == {"$set": {"status": "Waiting"}}


# ── Running an experiment again ─────────────────────────────────────────────

def _repo_and_collection(matched: int = 1, modified: int = 1):
    connection = MagicMock()
    collection = connection.connect.return_value.__enter__.return_value.__getitem__.return_value
    collection.update_one.return_value.matched_count = matched
    collection.update_one.return_value.modified_count = modified
    return ExperimentRepository(connection), collection


class TestRunAgainArchivesTheRun:
    """What belongs to one execution is archived, not overwritten nor kept.

    Running an experiment again continues it from its last generation, so one
    record spans several executions. ``start_time`` used to be rewritten, and
    the first run's firmware snapshot and runtime metrics were kept and read
    as the new run's. The write that moves the status archives the run in
    ``runs`` and clears its fields, so the capture and the collection — both
    act on a missing block — record the next execution's own.
    """

    def test_the_move_is_conditioned_on_the_current_status(self):
        repo, collection = _repo_and_collection()
        exp_id = ObjectId()

        assert repo.run_again(str(exp_id), ("Done", "Error", "Cancelled")) is True

        query = collection.update_one.call_args.args[0]
        assert query == {"_id": exp_id,
                         "status": {"$in": ["Done", "Error", "Cancelled"]}}

    def test_nothing_matched_is_a_refusal(self):
        repo, _ = _repo_and_collection(matched=0)

        assert repo.run_again(str(ObjectId()), ("Done",)) is False

    def test_one_write_archives_moves_and_clears(self):
        repo, collection = _repo_and_collection()

        repo.run_again(str(ObjectId()), ("Done",))

        archive, clear = collection.update_one.call_args.args[1]
        archived = archive["$set"]["runs"]["$concatArrays"][1][0]
        for field in ("status", "system_message", "start_time", "end_time",
                      "resumed_at", "firmware_snapshot", "runtime_metrics"):
            assert archived[field] == f"${field}"
        assert archived["archived_at"] == "$$NOW"
        assert "number" in archived
        # The status moves in the stage that reads the old one.
        assert archive["$set"]["status"] == "Waiting"
        assert set(clear["$unset"]) == {
            "system_message", "start_time", "end_time", "resumed_at",
            "firmware_snapshot", "runtime_metrics"}

    def test_the_model_describes_what_is_archived(self):
        # The model is what a reader of the document goes by: a field added to
        # RUN_FIELDS (provenance is planned to be one) must appear there too.
        from pylib.db.models.experiment import Experiment, ExperimentRun

        assert set(ExperimentRun.__annotations__) == (
            set(ExperimentRepository.RUN_FIELDS) | {"number", "archived_at"})
        assert "runs" in Experiment.__annotations__


class TestTheCollectionClaimsItsWindow:
    def test_the_current_execution_is_claimed_only_for_its_own_window(self):
        repo, collection = _repo_and_collection()
        exp_id, start, end = ObjectId(), object(), object()

        claim = repo.claim_runtime_metrics_collection(str(exp_id), start, end)

        assert claim
        query, change = collection.update_one.call_args_list[0].args
        assert query == {"_id": exp_id, "runtime_metrics": {"$exists": False},
                         "start_time": start, "end_time": end}
        assert change["$set"]["runtime_metrics"]["claim_id"] == claim

    def test_a_window_already_archived_is_claimed_in_runs(self):
        """Run again between the finish and the delayed collection: the
        window is the archived run's, and so is the telemetry."""
        repo, collection = _repo_and_collection()
        first, second = MagicMock(modified_count=0), MagicMock(modified_count=1)
        collection.update_one.side_effect = [first, second]
        exp_id, start, end = ObjectId(), object(), object()

        claim = repo.claim_runtime_metrics_collection(str(exp_id), start, end)

        assert claim
        query, change = collection.update_one.call_args_list[1].args
        assert query == {"_id": exp_id, "runs": {"$elemMatch": {
            "start_time": start, "end_time": end,
            "runtime_metrics": {"$exists": False}}}}
        assert change["$set"]["runs.$.runtime_metrics"]["claim_id"] == claim

    def test_a_retry_claims_the_current_runs_retryable_block_by_window(self):
        repo, collection = _repo_and_collection()
        exp_id, start, end = ObjectId(), object(), object()

        assert repo.claim_runtime_metrics_collection(str(exp_id), start, end, retry=True)

        query = collection.update_one.call_args_list[0].args[0]
        assert query == {"_id": exp_id,
                         "runtime_metrics.status": {"$in": ["unavailable", "failed"]},
                         "start_time": start, "end_time": end}

    def test_a_retry_never_reaches_an_archived_run(self):
        repo, collection = _repo_and_collection(modified=0)

        assert repo.claim_runtime_metrics_collection(
            str(ObjectId()), object(), object(), retry=True) is None
        assert collection.update_one.call_count == 1

    def test_no_window_anywhere_is_no_claim(self):
        repo, collection = _repo_and_collection(modified=0)

        assert repo.claim_runtime_metrics_collection(
            str(ObjectId()), object(), object()) is None


class TestAWriteFollowsItsClaim:
    def test_onto_the_current_execution_while_the_claim_is_there(self):
        repo, collection = _repo_and_collection()
        exp_id = ObjectId()

        assert repo.set_runtime_metrics(
            str(exp_id), {"status": "completed"}, claim_id="c1") is True

        query, change = collection.update_one.call_args.args
        assert query == {"_id": exp_id, "runtime_metrics.claim_id": "c1"}
        assert change == {"$set": {"runtime_metrics": {
            "status": "completed", "claim_id": "c1"}}}
        assert collection.update_one.call_count == 1

    def test_onto_the_archived_run_that_carries_it_otherwise(self):
        repo, collection = _repo_and_collection()
        collection.update_one.side_effect = [
            MagicMock(matched_count=0), MagicMock(matched_count=1)]
        exp_id = ObjectId()

        assert repo.set_firmware_snapshot(
            str(exp_id), {"status": "captured"}, claim_id="c1") is True

        query, change = collection.update_one.call_args_list[1].args
        assert query == {"_id": exp_id, "runs.firmware_snapshot.claim_id": "c1"}
        assert change == {"$set": {"runs.$.firmware_snapshot": {
            "status": "captured", "claim_id": "c1"}}}

    def test_nowhere_when_the_experiment_is_gone(self):
        repo, collection = _repo_and_collection(matched=0)

        assert repo.set_runtime_metrics(
            str(ObjectId()), {"status": "failed"}, claim_id="c1") is False


class TestArchivedRunsDieWithTheExperiment:
    def test_their_firmware_and_telemetry_are_deleted(self):
        current_fw, old_fw, current_rm, old_rm = (ObjectId() for _ in range(4))
        connection = MagicMock()
        db = connection.connect.return_value.__enter__.return_value
        collections: dict[str, MagicMock] = {}
        db.__getitem__.side_effect = lambda name: collections.setdefault(name, MagicMock())
        collections["individuals"] = MagicMock(find=MagicMock(return_value=[]))
        collections["simulations"] = MagicMock(find=MagicMock(return_value=[]))
        collections["experiments"] = MagicMock(find_one=MagicMock(return_value={
            "runtime_metrics": {"artifact": {"file_id": current_rm}},
            "firmware_snapshot": {"repositories": [{"files": [{"file_id": current_fw}]}]},
            "runs": [{
                "runtime_metrics": {"artifact": {"file_id": old_rm}},
                "firmware_snapshot": {"repositories": [{"files": [{"file_id": old_fw}]}]},
            }],
        }))
        deleted: list = []
        fs = MagicMock(delete=deleted.append)

        with patch("pylib.db.repositories.experiment.gridfs.GridFS", return_value=fs):
            ExperimentRepository(connection).delete(str(ObjectId()))

        assert set(deleted) == {current_fw, old_fw, current_rm, old_rm}


def test_the_conversion_read_for_a_run_includes_the_hops_column():
    """The master-node reads the firmware's node, time and hops columns from it."""
    from contextlib import contextmanager
    db = MagicMock()
    collection = db.__getitem__.return_value
    collection.find_one.return_value = {"data_conversion_config": {
        "node_col": "node", "time_col": "root_time_now", "hops_col": "hops", "metrics": []}}
    connection = MagicMock()

    @contextmanager
    def connect():
        yield db
    connection.connect = connect
    repo = ExperimentRepository.__new__(ExperimentRepository)
    repo.connection = connection

    cfg = repo.get_metrics_data_conversion(str(ObjectId()))

    projection = collection.find_one.call_args.args[1]
    assert projection["data_conversion_config.hops_col"] == 1
    assert cfg["hops_col"] == "hops"
