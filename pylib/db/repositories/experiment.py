import logging
import uuid
from datetime import datetime
from typing import Optional, Callable, Any, Iterable
import gridfs
from bson import ObjectId, errors

from pylib.db.models.experiment import Experiment, DataConversionConfig
from pylib.db.models.enums import EnumStatus
from pylib.db.connection import MongoDBConnection
from pylib.timeutil import utc_now

log = logging.getLogger(__name__)


class ExperimentRepository:
    def __init__(self, connection: MongoDBConnection):
        self.connection = connection

    def insert(self, experiment: Experiment) -> ObjectId:
        with self.connection.connect() as db:
            return db["experiments"].insert_one(experiment).inserted_id

    def find_by_status(self, status: EnumStatus) -> list[dict[str, Any]]:
        with self.connection.connect() as db:
            return list(db["experiments"].find(
                {"status": status},
                {"_id": 1, "name": 1, "system_message": 1, "start_time": 1, "end_time": 1,
                 "parameters.simulation.synthetic": 1}
            ))

    def find_all_info(self) -> list[dict[str, Any]]:
        """Lightweight listing of every experiment, status included."""
        with self.connection.connect() as db:
            return list(db["experiments"].find(
                {},
                {"_id": 1, "name": 1, "status": 1, "system_message": 1, "start_time": 1,
                 "end_time": 1, "parameters.simulation.synthetic": 1}
            ))

    def find_by_strategy(self, strategy: str) -> list[dict[str, Any]]:
        """Every experiment run by one strategy, without its heavy fields.

        The scalability and seed study pages list experiments whose
        ``parameters.strategy`` says so; the generic listing does not carry the
        strategy, and widening it would change a contract every page reads.
        """
        with self.connection.connect() as db:
            return list(db["experiments"].find(
                {"parameters.strategy": strategy},
                {"_id": 1, "name": 1, "status": 1, "system_message": 1,
                 "created_time": 1, "start_time": 1, "end_time": 1,
                 "parameters.benchmark": 1, "parameters.seed_study": 1,
                 "parameters.simulation.duration": 1,
                 "parameters.simulation.random_seeds": 1,
                 "parameters.objectives": 1,
                 "parameters.problem.name": 1, "benchmark_workload": 1,
                 "seed_study_panel.size": 1, "seed_study_panel.source": 1},
                sort=[("_id", -1)],
            ))

    def find_startable_by_status(self, status: EnumStatus) -> list[dict[str, Any]]:
        with self.connection.connect() as db:
            return list(db["experiments"].find({"status": status}))

    def find_analysis_files(self, experiment_id: str) -> dict[str, Any]:
        try:
            oid = ObjectId(experiment_id)
        except errors.InvalidId:
            log.error("Invalid ID: %s", experiment_id)
            return None
        with self.connection.connect() as db:
            result = db["experiments"].find_one(
                {"_id": oid},
                {"analysis_files": 1})
            return result["analysis_files"]

    def update(self, experiment_id: str, updates: dict) -> bool:
        updates["id"] = experiment_id
        with self.connection.connect() as db:
            result = db["experiments"].update_one({"_id": ObjectId(experiment_id)}, {"$set": updates})
            return result.modified_count > 0

    def update_unless_cancelled(self, experiment_id: str, updates: dict) -> bool:
        """``update``, unless somebody cancelled the experiment meanwhile.

        For the engine's status writes. One conditional write: reading and
        then writing would let a cancellation in between be overwritten.
        """
        updates["id"] = experiment_id
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id), "status": {"$ne": EnumStatus.CANCELLED}},
                {"$set": updates})
            return result.matched_count > 0

    def update_status(self, experiment_id: str, status: str) -> bool:
        return self.update(experiment_id, {"status": status})

    def update_status_from(self, experiment_id: str, status: str, allowed_from) -> bool:
        """Set ``status`` only while the current one is in ``allowed_from``.

        One conditional write, so a status that changes in between is not
        overwritten: the API moving a running experiment back to Waiting let
        the engine start it a second time.
        """
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id), "status": {"$in": list(allowed_from)}},
                {"$set": {"status": status}},
            )
            return result.matched_count > 0

    #: What belongs to one execution of an experiment rather than to the
    #: experiment. Archived as an entry of ``runs`` when it is run again.
    RUN_FIELDS = (
        "status", "system_message", "start_time", "end_time", "resumed_at",
        "firmware_snapshot", "runtime_metrics",
    )

    def run_again(self, experiment_id: str, allowed_from) -> bool:
        """Put a finished experiment back to ``Waiting``, archiving the run it finished.

        Running an experiment again *continues* it from its last generation,
        so the experiment is one record across several executions. What
        belongs to one execution does not carry over: its start and end, the
        status and message it ended with, the firmware it ran and the
        telemetry measured over its window. Overwritten or kept, each of those
        misdescribed the next execution — ``start_time`` was rewritten, while
        the firmware snapshot and the runtime metrics of the first run were
        kept and read as the new run's.

        So the run that finished is appended to ``runs`` and its fields are
        cleared, in the same conditional write that moves the status. The
        capture and the collection act on a *missing* block, so the next
        execution records its own. Each entry carries its ``number`` (1, 2,
        …; the current execution is ``len(runs) + 1``) and ``archived_at``.

        A capture or a collection still in flight completes into the entry it
        was claimed for (``claim_id``), not into the next execution.

        Returns whether the move was made; ``False`` when the experiment does
        not exist or is not in ``allowed_from``.
        """
        archived = {field: f"${field}" for field in self.RUN_FIELDS}
        archived["number"] = {"$add": [{"$size": {"$ifNull": ["$runs", []]}}, 1]}
        archived["archived_at"] = "$$NOW"
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id), "status": {"$in": list(allowed_from)}},
                [
                    # Read before it is overwritten: one stage, evaluated
                    # against the document as it was.
                    {"$set": {
                        "runs": {"$concatArrays": [
                            {"$ifNull": ["$runs", []]}, [archived]]},
                        "status": EnumStatus.WAITING.value,
                    }},
                    {"$unset": [f for f in self.RUN_FIELDS if f != "status"]},
                ],
            )
            return result.matched_count > 0

    def is_cancelled(self, experiment_id: str) -> bool:
        """True when the experiment was marked CANCELLED (e.g. from the GUI) or deleted.

        Used by the engine strategies to cooperatively stop a running experiment
        at the next generation boundary instead of driving it to completion.
        """
        try:
            oid = ObjectId(experiment_id)
        except errors.InvalidId:
            log.error("Invalid ID: %s", experiment_id)
            return False
        with self.connection.connect() as db:
            doc = db["experiments"].find_one({"_id": oid}, {"status": 1})
            return doc is None or doc.get("status") == EnumStatus.CANCELLED

    def update_starting(self, experiment_id: str) -> bool:
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id), "status": EnumStatus.WAITING},
                {"$set": {
                    "id": experiment_id,
                    "status": EnumStatus.RUNNING,
                    "start_time": utc_now()
                }}
            )
            return result.modified_count > 0

    def claim_resume(self, experiment_id: str) -> bool:
        """Take over an experiment left ``Running`` by a process that stopped.

        ``update_starting`` cannot do this: it claims ``Waiting`` and moves to
        ``Running``, which is the right guard for a *new* experiment and
        matches nothing for one already under way. So an engine restart picked
        up nothing, and an experiment interrupted mid-generation stayed
        ``Running`` for ever — its strategy state died with the process, and
        nothing came back for it. Observed while validating this feature: an
        engine restart left a finished generation with no evolution after it.

        Records when the takeover happened, so the history shows that this
        run was resumed rather than started.
        """
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id), "status": EnumStatus.RUNNING},
                {"$set": {"id": experiment_id, "resumed_at": utc_now()}},
            )
            return result.modified_count > 0

    # ------------------------------
    # Firmware traceability
    # ------------------------------
    def claim_firmware_snapshot(
        self, experiment_id: str, claimed_at: datetime
    ) -> Optional[str]:
        """Atomically claim the firmware capture for an experiment.

        Only succeeds when no ``firmware_snapshot`` block exists yet, so a
        restarted engine (or a concurrent trigger) never copies the same
        firmware twice into GridFS.

        Returns the claim's id, or ``None`` when the block already exists.
        The id travels into :meth:`set_firmware_snapshot`, which writes the
        capture wherever the claim now is (see :meth:`_write_claimed`).
        """
        claim_id = uuid.uuid4().hex
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id), "firmware_snapshot": {"$exists": False}},
                {"$set": {"firmware_snapshot": {
                    "status": "capturing",
                    "claimed_at": claimed_at,
                    "claim_id": claim_id,
                }}}
            )
            return claim_id if result.modified_count > 0 else None

    def set_firmware_snapshot(
        self, experiment_id: str, block: dict, *, claim_id: Optional[str] = None
    ) -> bool:
        """Record a capture. With ``claim_id``, where its claim is — see
        :meth:`_write_claimed`; without one, on the current execution."""
        if claim_id is not None:
            return self._write_claimed(
                experiment_id, "firmware_snapshot", block, claim_id)
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id)},
                {"$set": {"firmware_snapshot": block}}
            )
            return result.modified_count > 0

    def _write_claimed(
        self, experiment_id: str, field: str, block: dict, claim_id: str
    ) -> bool:
        """Write ``block`` into the ``field`` that holds ``claim_id``.

        A capture or a collection is claimed on the current execution and
        written when it ends — seconds or minutes later. Running the
        experiment again in between archives the claimed block into ``runs``,
        and an unconditional write would then land in the *next* execution,
        which would also never record its own (the claim refuses an existing
        block). So the write follows the claim: onto the current execution
        while the claim is still there, onto the archived entry that carries
        it otherwise. ``False`` when it is in neither — the experiment was
        deleted.
        """
        written = {**block, "claim_id": claim_id}
        oid = ObjectId(experiment_id)
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": oid, f"{field}.claim_id": claim_id},
                {"$set": {field: written}})
            if result.matched_count:
                return True
            result = db["experiments"].update_one(
                {"_id": oid, f"runs.{field}.claim_id": claim_id},
                {"$set": {f"runs.$.{field}": written}})
            return result.matched_count > 0

    def get_firmware_snapshot(
        self, experiment_id: str, run: Optional[int] = None
    ) -> Optional[dict]:
        """The firmware snapshot of one execution.

        ``run`` is an execution's number: an archived one (``runs[run - 1]``)
        or the current one (``len(runs) + 1``); ``None`` is the current one.
        ``None`` when the experiment, or that execution, does not exist; an
        empty dict when the execution has no snapshot.
        """
        try:
            oid = ObjectId(experiment_id)
        except errors.InvalidId:
            log.error("Invalid ID: %s", experiment_id)
            return None
        projection = {"firmware_snapshot": 1}
        if run is not None:
            projection["runs.firmware_snapshot"] = 1
        with self.connection.connect() as db:
            doc = db["experiments"].find_one({"_id": oid}, projection)
            if doc is None:
                return None
            execution = self.execution(doc, run)
            if execution is None:
                return None
            return execution.get("firmware_snapshot") or {}

    @staticmethod
    def execution(doc: dict, run: Optional[int]) -> Optional[dict]:
        """The fields of one execution of ``doc``, by number; ``None`` if there is none.

        The current execution is the document itself and its number is
        ``len(runs) + 1``; ``None`` also names it. The archived ones are
        ``runs[number - 1]``.
        """
        runs = doc.get("runs") or []
        if run is None or run == len(runs) + 1:
            return doc
        if 1 <= run <= len(runs):
            return runs[run - 1] or {}
        return None

    # ------------------------------
    # Runtime (computational) telemetry
    # ------------------------------
    def claim_runtime_metrics_collection(
        self, experiment_id: str, started_at: datetime, finished_at: datetime,
        *, retry: bool = False,
    ) -> Optional[str]:
        """Atomically claim telemetry collection for one execution's window.

        Only succeeds when no ``runtime_metrics`` block exists yet, so exactly
        one collector processes each execution even with concurrent triggers.

        The window has to be the execution's: ``start_time`` and ``end_time``
        equal to ``started_at`` and ``finished_at``. A collection is scheduled
        when an execution finishes and runs after a delay; if the experiment
        was run again meanwhile, its window belongs to the archived entry in
        ``runs``, and the claim is made there — never on the execution that
        started since, which would then never collect its own.

        ``retry`` claims the current execution's block when it is in a
        retryable state (``unavailable``, ``failed``) instead of missing — the
        sweep's second pass at a window whose first collection could not
        reach Prometheus. Still by window, so the retry cannot land on an
        execution that started since; and never on an archived run, whose
        record is closed.

        Returns the claim's id, or ``None`` when the window's block already
        exists (or no execution has that window). The id travels into
        :meth:`set_runtime_metrics`.
        """
        claim_id = uuid.uuid4().hex
        block = {
            "status": "collecting",
            "started_at": started_at,
            "finished_at": finished_at,
            "claimed_at": utc_now(),
            "claim_id": claim_id,
        }
        oid = ObjectId(experiment_id)
        claimable = (
            {"runtime_metrics.status": {"$in": list(self._RETRYABLE_RUNTIME_METRICS_STATUS)}}
            if retry else {"runtime_metrics": {"$exists": False}})
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": oid, **claimable,
                 "start_time": started_at, "end_time": finished_at},
                {"$set": {"runtime_metrics": block}}
            )
            if result.modified_count > 0:
                return claim_id
            if retry:
                return None
            result = db["experiments"].update_one(
                {"_id": oid, "runs": {"$elemMatch": {
                    "start_time": started_at, "end_time": finished_at,
                    "runtime_metrics": {"$exists": False}}}},
                {"$set": {"runs.$.runtime_metrics": block}}
            )
            return claim_id if result.modified_count > 0 else None

    def force_runtime_metrics_claim(
        self, experiment_id: str, started_at: datetime, finished_at: datetime
    ) -> str:
        """Take the current execution's collection over, whatever its block holds.

        For a manual (re)collection: it overwrites the block instead of
        claiming a missing one. Returns the claim's id, like
        :meth:`claim_runtime_metrics_collection`.
        """
        claim_id = uuid.uuid4().hex
        with self.connection.connect() as db:
            db["experiments"].update_one(
                {"_id": ObjectId(experiment_id)},
                {"$set": {"runtime_metrics": {
                    "status": "collecting",
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "claimed_at": utc_now(),
                    "claim_id": claim_id,
                }}}
            )
        return claim_id

    def set_runtime_metrics(
        self, experiment_id: str, block: dict, *, claim_id: Optional[str] = None
    ) -> bool:
        """Record a collection. With ``claim_id``, where its claim is — see
        :meth:`_write_claimed`; without one, on the current execution."""
        if claim_id is not None:
            return self._write_claimed(
                experiment_id, "runtime_metrics", block, claim_id)
        with self.connection.connect() as db:
            result = db["experiments"].update_one(
                {"_id": ObjectId(experiment_id)},
                {"$set": {"runtime_metrics": block}}
            )
            return result.modified_count > 0

    def get_runtime_metrics(self, experiment_id: str) -> Optional[dict]:
        try:
            oid = ObjectId(experiment_id)
        except errors.InvalidId:
            log.error("Invalid ID: %s", experiment_id)
            return None
        with self.connection.connect() as db:
            doc = db["experiments"].find_one({"_id": oid}, {"runtime_metrics": 1})
            if doc is None:
                return None
            return doc.get("runtime_metrics") or {}

    def release_stale_runtime_metrics_claims(self, claimed_before: datetime) -> int:
        """Drop 'collecting' blocks left behind by a crashed collector.

        Only claims older than ``claimed_before`` are released, so this is safe
        to call from the periodic sweep without racing a collection that is
        legitimately in flight. Releasing a stale claim lets the sweep retry the
        experiment. Legacy claims without a ``claimed_at`` are treated as stale.
        """
        with self.connection.connect() as db:
            result = db["experiments"].update_many(
                {
                    "runtime_metrics.status": "collecting",
                    "$or": [
                        {"runtime_metrics.claimed_at": {"$lt": claimed_before}},
                        {"runtime_metrics.claimed_at": {"$exists": False}},
                    ],
                },
                {"$unset": {"runtime_metrics": ""}}
            )
            return result.modified_count

    # Terminal states that must never be reprocessed automatically: a completed
    # collection is done, and 'no_data' means Prometheus answered but the window
    # held no matching series (a configuration issue a blind retry won't fix —
    # use the manual endpoint after correcting the filter/interval).
    _RETRYABLE_RUNTIME_METRICS_STATUS = ("unavailable", "failed")

    def find_finished_runtime_metrics_to_collect(self, finished_after: datetime) -> list[dict[str, Any]]:
        """Finished experiments (Done/Error) whose telemetry still needs a pass.

        Used by the backfill sweep, bounded to recent runs. Picks experiments
        with no ``runtime_metrics`` block yet, plus those left in a transient
        ``unavailable``/``failed`` state (e.g. Prometheus was down at finish
        time and has since come back)."""
        with self.connection.connect() as db:
            return list(db["experiments"].find(
                {
                    "status": {"$in": [EnumStatus.DONE, EnumStatus.ERROR]},
                    "start_time": {"$ne": None},
                    "end_time": {"$gte": finished_after},
                    "$or": [
                        {"runtime_metrics": {"$exists": False}},
                        {"runtime_metrics.status":
                            {"$in": list(self._RETRYABLE_RUNTIME_METRICS_STATUS)}},
                    ],
                },
                # The status tells the sweep a block exists: a retry has to
                # force past the claim, which refuses an existing block. Left
                # out, unavailable and failed were picked up and never retried.
                {"_id": 1, "start_time": 1, "end_time": 1, "runtime_metrics.status": 1}
            ))

    def watch_status_finished(self, on_change: Callable[[dict], None]):
        log.info("[ExperimentRepository] Watching finished experiments...")
        pipeline = [
            {
                "$match": {
                    "operationType": {"$in": ["update", "replace"]},
                    "fullDocument.status": {"$in": [EnumStatus.DONE, EnumStatus.ERROR]},
                    "fullDocument.runtime_metrics": {"$exists": False},
                }
            }
        ]
        self.connection.watch_collection(
            "experiments",
            pipeline,
            on_change,
            full_document="updateLookup"
        )

    def get(self, experiment_id: str) -> Experiment:
        try:
            oid = ObjectId(experiment_id)
        except errors.InvalidId:
            log.error("Invalid ID: %s", experiment_id)
            return None
        with self.connection.connect() as db:
            return db["experiments"].find_one({"_id": oid})

    def get_metrics_data_conversion(self, experiment_id: str) -> DataConversionConfig:
        try:
            oid = ObjectId(experiment_id)
        except errors.InvalidId:
            raise ValueError(f"Invalid experiment_id: {experiment_id!r}")

        with self.connection.connect() as db:
            doc = db["experiments"].find_one(
                {"_id": oid},
                {
                    "_id": 0,
                    "data_conversion_config.node_col": 1,
                    "data_conversion_config.time_col": 1,
                    "data_conversion_config.hops_col": 1,
                    "data_conversion_config.metrics": 1,
                }
            )

        if not doc:
            return {}

        return doc.get("data_conversion_config") or {}

    # GridFS artifacts owned exclusively by a single experiment. Source-code
    # repositories (``source_repository_id`` / ``source_repository_options``)
    # are shared across experiments and are intentionally excluded here.
    _SIM_FILE_FIELDS = (
        "pos_file_id", "csc_file_id",
        "log_cooja_id", "runtime_log_id", "csv_log_id",
    )

    def delete(self, experiment_id: str) -> dict[str, int]:
        """
        Delete an experiment by _id and cascade-delete all related documents
        and the GridFS artifacts they own (topology pictures, simulation
        position/config/log/csv files, analysis files and the runtime
        telemetry artifact).

        Shared artifacts such as source-code repositories are NOT touched.
        Returns counters for each collection / artifact type affected.
        """
        try:
            exp_oid = ObjectId(experiment_id)
        except errors.InvalidId:
            log.error("Invalid ID")
            return {"deleted_experiments": 0, "deleted_generations": 0,
                    "deleted_individuals": 0, "deleted_simulations": 0,
                    "deleted_genome_cache": 0, "deleted_files": 0}

        with self.connection.connect() as db:
            fs = gridfs.GridFS(db)

            # Collect owned GridFS file ids before removing their documents.
            file_ids: list[ObjectId] = []

            for ind in db["individuals"].find(
                {"experiment_id": exp_oid}, {"topology_picture_id": 1}
            ):
                file_ids.append(ind.get("topology_picture_id"))

            sim_projection = {field: 1 for field in self._SIM_FILE_FIELDS}
            for sim in db["simulations"].find({"experiment_id": exp_oid}, sim_projection):
                for field in self._SIM_FILE_FIELDS:
                    file_ids.append(sim.get(field))

            exp_doc = db["experiments"].find_one(
                {"_id": exp_oid},
                {"analysis_files": 1, "runtime_metrics.artifact.file_id": 1,
                 "firmware_snapshot": 1, "runs.runtime_metrics.artifact.file_id": 1,
                 "runs.firmware_snapshot": 1},
            )
            if exp_doc:
                file_ids.extend((exp_doc.get("analysis_files") or {}).values())
                # The current execution and every archived one own theirs.
                for run in [exp_doc, *(exp_doc.get("runs") or [])]:
                    file_ids.append(
                        ((run.get("runtime_metrics") or {}).get("artifact") or {})
                        .get("file_id"))
                    file_ids.extend(
                        self._collect_firmware_file_ids(run.get("firmware_snapshot")))

            files_deleted = self._delete_files(fs, file_ids)

            sims_deleted = db["simulations"].delete_many({"experiment_id": exp_oid}).deleted_count
            inds_deleted = db["individuals"].delete_many({"experiment_id": exp_oid}).deleted_count
            gens_deleted = db["generations"].delete_many({"experiment_id": exp_oid}).deleted_count
            cache_deleted = db["genome_cache"].delete_many({"experiment_id": exp_oid}).deleted_count
            exp_deleted = db["experiments"].delete_one({"_id": exp_oid}).deleted_count

            # Drop the now dangling reference from every campaign that held it,
            # otherwise the campaign listing keeps counting a deleted experiment.
            db["campaigns"].update_many(
                {"experiment_ids": exp_oid},
                {"$pull": {"experiment_ids": exp_oid}},
            )

            return {
                "deleted_experiments": int(exp_deleted),
                "deleted_generations": int(gens_deleted),
                "deleted_individuals": int(inds_deleted),
                "deleted_simulations": int(sims_deleted),
                "deleted_genome_cache": int(cache_deleted),
                "deleted_files": files_deleted,
            }

    @staticmethod
    def _collect_firmware_file_ids(snapshot: Optional[dict]) -> list[ObjectId]:
        """GridFS ids of the firmware copies owned by a single experiment.

        Only the copies (``file_id``) are returned: ``origin_file_id`` points
        into a shared source repository and must survive the experiment.
        """
        ids: list[ObjectId] = []
        for repo in (snapshot or {}).get("repositories") or []:
            for entry in (repo or {}).get("files") or []:
                fid = (entry or {}).get("file_id")
                if fid is not None:
                    ids.append(fid)
        return ids

    @staticmethod
    def _delete_files(fs: gridfs.GridFS, file_ids: Iterable[Optional[ObjectId]]) -> int:
        """Delete each valid, unique GridFS id, tolerating missing files."""
        deleted = 0
        seen: set[ObjectId] = set()
        for fid in file_ids:
            if not isinstance(fid, ObjectId) or fid in seen:
                continue
            seen.add(fid)
            try:
                fs.delete(fid)
                deleted += 1
            except Exception as e:  # pragma: no cover - defensive, missing file
                log.warning("Failed to delete GridFS file %s: %s", fid, e)
        return deleted

    def add_analysis_file_to_experiment(self,
            experiment_id: str,
            description: str,
            path: str,
            name: str
    ) -> Optional[ObjectId]:
        from pylib.db.gridfs import MongoGridFSHandler
        with self.connection.connect() as db:
            grid = MongoGridFSHandler(self.connection)
            file_id = grid.upload_file(path, name)

            result = db.experiments.update_one(
                {"_id": ObjectId(experiment_id)},
                {"$set": {f"analysis_files.{description}": file_id}}
            )
            if result.matched_count == 0:
                raise ValueError("Experiment not found")

            return file_id

    def watch_status_waiting(
        self,
        on_change: Callable[[dict], None],
        on_open: Optional[Callable[[], None]] = None,
    ):
        log.info("[ExperimentRepository] Waiting new experiments...")
        pipeline = [
            {
                "$match": {
                    "operationType": {"$in": ["insert", "update", "replace"]},
                    "fullDocument.status": EnumStatus.WAITING
                }
            }
        ]
        self.connection.watch_collection(
            "experiments",
            pipeline,
            on_change,
            full_document="updateLookup",
            on_open=on_open,
        )
