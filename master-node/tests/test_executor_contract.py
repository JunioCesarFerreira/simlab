"""The contract between the executor and the runner, with both functions real.

This file exists because of a defect the previous stage shipped. The runner
gained a quarantine for a run that could not be stopped and a re-queue for an
attempt that lost its container — and neither was ever reached, because
``run_cooja_simulation`` caught both control exceptions in its own blanket
``except Exception``, marked the simulation in error and returned normally.

The tests that were supposed to cover it replaced the executor with a lambda
that raised the exception straight at the runner. They passed without touching
the real path.

So here the executor is **not** substituted: ``SimulationRunner`` is wired to
the real ``run_cooja_simulation``, and only the edges — the transport, the
detached process and the database — are stand-ins. What is asserted is which
database calls the pair makes between them.
"""
import dataclasses
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from bson import ObjectId

from lib.detached import STATUS_PREFIX, RunOutcome
from lib.scheduler.runner import SimulationRunner
from lib.transport.base import ExecResult

SIM_OID = ObjectId("507f1f77bcf86cd799430003")
RES_ID = ObjectId("507f1f77bcf86cd799430021")
GEN_OID = ObjectId("507f1f77bcf86cd799430031")
SIM = {"_id": SIM_OID, "status": "Waiting", "generation_id": GEN_OID,
       "experiment_id": ObjectId("507f1f77bcf86cd799430041")}
HOST = {"_id": ObjectId("507f1f77bcf86cd799430011"), "name": "host-a", "type": "local"}
RESOURCE = {"_id": RES_ID, "name": "cooja1"}
ATTEMPT = "attempt-A"


@pytest.fixture(scope="module")
def entry():
    """The entrypoint module, loaded by path — `master-node.py` is not a name."""
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "master_node_entry", root / "master-node.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["master_node_entry"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def wired(entry, monkeypatch, tmp_path):
    """A runner driving the real executor, with the edges replaced.

    What counts as an edge: the transport, the detached process, the database,
    and the pure file/metric helpers — each tested on its own elsewhere, and
    none of them able to run here because no Cooja produced a testlog. The
    executor's own control flow, which is what the defect lived in, is real.
    """
    monkeypatch.setattr(
        entry, "SET", dataclasses.replace(entry.SET, local_log_dir=str(tmp_path)))
    monkeypatch.setattr(
        entry.cooja_files, "convert_cooja_log_to_csv",
        lambda log_path, csv_path, **_: Path(csv_path).write_text("node,time\n1,0\n"))
    monkeypatch.setattr(
        entry.statistics, "evaluate_config", lambda df, cfg, log, **_: {"latency": 1.0})
    monkeypatch.setattr(
        entry.rpl_dodag, "analyze_dodag_full", lambda path, **_: None)

    def build(*, outcome=None, mark_busy=True, held=True):
        mongo = MagicMock()
        mongo.simulation_repo.mark_running.return_value = True
        mongo.simulation_repo.mark_done.return_value = True
        mongo.simulation_repo.mark_error.return_value = True
        mongo.simulation_repo.requeue.return_value = True
        # Refused unless a test says otherwise: a refused publication is a
        # takeover, and a taken-over simulation takes no late result.
        mongo.simulation_repo.keep_late_result.return_value = False
        mongo.resource_repo.mark_busy.return_value = mark_busy
        mongo.resource_repo.is_held_by.return_value = held
        mongo.resource_repo.release.return_value = {
            "_id": RES_ID, "status": "available"}

        detached = MagicMock()
        detached.launch.return_value = MagicMock(pid=4242)
        detached.wait.return_value = outcome or RunOutcome(
            completed=True, exit_code=0)
        detached.terminate.return_value = False
        # A MagicMock answers anything, and a truthy mock here would read as
        # "the run directory belongs to another attempt". The quiet answer is
        # the real object's for a directory that is this attempt's.
        detached.attempt_id = ATTEMPT
        detached.is_foreign.return_value = False
        monkeypatch.setattr(entry, "DetachedRun", lambda *a, **k: detached)

        transport = MagicMock()
        transport.__enter__ = lambda s: s
        transport.__exit__ = lambda s, *a: None
        transport.plan.describe.return_value = "host-a/cooja1"
        transport.plan.remote_dir = "/opt/cooja"
        # A parseable status line, because the executor now *asks* the
        # container things a MagicMock cannot invent: whether anything is
        # alive in the run directory before cleaning it, and what became of a
        # run being resumed. "finished, exit 0, nothing alive, no testlog
        # left" is the quiet answer — a leftover result is opted into per
        # test, since finding one changes the decision.
        transport.exec_command.return_value = ExecResult(
            0, f"{STATUS_PREFIX} 0 0 0", "")
        transport.get_file.side_effect = (
            lambda remote, local: Path(local).write_text("testlog\n"))
        opened = MagicMock(return_value=transport)
        monkeypatch.setattr("lib.scheduler.runner.build_transport", opened)
        transport.opened = opened

        runner = SimulationRunner(
            mongo,
            execute=entry.run_cooja_simulation,
            prepare=lambda sim, repo: (True, [], []),
        )
        return runner, mongo, transport, detached

    return build


class TestTerminationUnconfirmed:
    """A run that could not be stopped must take its worker out of the pool."""

    def _unstoppable(self, wired):
        return wired(outcome=RunOutcome(
            completed=False, timed_out=True, stopped=False,
            message="exceeded SIM_TIMEOUT_SEC and could not be stopped"))

    def test_the_worker_is_disabled(self, wired):
        runner, mongo, _, _ = self._unstoppable(wired)

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        # One write that disables *and* releases, and no ordinary release
        # after it: two writes meant a failure of the first was followed by
        # the second putting the worker back in the pool.
        mongo.resource_repo.quarantine.assert_called_once()
        assert mongo.resource_repo.quarantine.call_args.args[0] == RES_ID
        mongo.resource_repo.release.assert_not_called()

    def test_the_simulation_is_marked_once(self, wired):
        runner, mongo, _, _ = self._unstoppable(wired)

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        # Once, by the runner. Both layers used to mark it.
        assert mongo.simulation_repo.mark_error.call_count == 1

    def test_the_run_artifacts_are_left_in_place(self, wired):
        """`run.pgid` is the only handle on a process that may be alive.

        The executor used to clear them in a `finally`, which ran on exactly
        this path.
        """
        runner, _, transport, _ = self._unstoppable(wired)

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        cleared = [c.args[0] for c in transport.cleanup.call_args_list if c.args]
        assert not any("run.pgid" in names for names in cleared)


class TestLostOwnership:
    """An attempt that lost its container returns the work to the queue."""

    def test_a_refused_promotion_re_queues(self, wired):
        runner, mongo, _, _ = wired(mark_busy=False)

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        mongo.simulation_repo.requeue.assert_called_once()
        mongo.simulation_repo.mark_error.assert_not_called()

    def test_a_refused_publication_re_queues(self, wired):
        runner, mongo, _, _ = wired()
        mongo.simulation_repo.mark_done.return_value = False

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        mongo.simulation_repo.requeue.assert_called_once()
        mongo.simulation_repo.mark_error.assert_not_called()

    def test_a_container_already_handed_on_is_not_written_to(self, wired):
        """Checked before the upload, so nothing lands in someone else's run."""
        runner, mongo, transport, _ = wired(held=False)

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        transport.put_files.assert_not_called()
        mongo.simulation_repo.requeue.assert_called_once()


class TestOrdinaryOutcomes:
    def test_a_completed_run_is_published_by_the_runner(self, wired):
        runner, mongo, _, _ = wired()

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        mongo.simulation_repo.mark_done.assert_called_once()
        assert mongo.simulation_repo.mark_done.call_args.kwargs[
            "attempt_id"] == ATTEMPT
        mongo.generation_repo.close_if_finished.assert_called_once_with(GEN_OID)
        mongo.resource_repo.release.assert_called_once()

    def test_the_executor_writes_no_simulation_state(self, wired):
        """One owner. The executor reports; the runner decides."""
        runner, mongo, _, _ = wired()

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        # mark_running and mark_done, both from the runner — never twice.
        assert mongo.simulation_repo.mark_running.call_count == 1
        assert mongo.simulation_repo.mark_done.call_count == 1

    def test_an_incomplete_run_is_a_plain_failure(self, wired):
        runner, mongo, _, _ = wired(outcome=RunOutcome(
            completed=False, message="the simulation did not complete"))

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        mongo.simulation_repo.mark_error.assert_called_once()
        mongo.resource_repo.set_enabled.assert_not_called()
        mongo.simulation_repo.requeue.assert_not_called()


class TestStartupRecoveryOrder:
    """What the clock may decide, and what it may not.

    `recover_stuck_simulations` used to run *before* the reconciliation and
    purely by elapsed time. The reconciliation then found a simulation already
    terminal and freed its container without probing — so a JVM that had
    survived the master-node, which is the whole point of detached execution,
    could keep running on a container handed to the next simulation.
    """

    def _mongo(self, *, holder):
        mongo = MagicMock()
        mongo.simulation_repo.find_running_before.return_value = [
            {"_id": SIM_OID, "generation_id": GEN_OID, "start_time": None}]
        mongo.resource_repo.find_by_simulation.return_value = holder
        return mongo

    def test_a_simulation_a_container_still_holds_is_left_alone(self, entry):
        mongo = self._mongo(holder={"_id": RES_ID, "name": "cooja1"})

        entry.recover_abandoned_simulations(mongo)

        # The reconciliation owns it: it has a container to ask.
        mongo.simulation_repo.mark_error.assert_not_called()

    def test_a_simulation_nothing_holds_is_failed(self, entry):
        mongo = self._mongo(holder=None)

        entry.recover_abandoned_simulations(mongo)

        mongo.simulation_repo.mark_error.assert_called_once()
        assert "no container holding it" in \
            mongo.simulation_repo.mark_error.call_args.args[1]

    def test_an_unanswerable_check_leaves_the_simulation_alone(self, entry):
        # Cannot tell whether anything holds it: failing it would be the same
        # guess that caused the defect.
        mongo = self._mongo(holder=None)
        mongo.resource_repo.find_by_simulation.side_effect = RuntimeError("mongo")

        entry.recover_abandoned_simulations(mongo)

        mongo.simulation_repo.mark_error.assert_not_called()

    def test_the_timeout_can_disable_it(self, entry, monkeypatch):
        monkeypatch.setattr(
            entry, "SET", dataclasses.replace(entry.SET, sim_timeout_sec=0))
        mongo = self._mongo(holder=None)

        entry.recover_abandoned_simulations(mongo)

        mongo.simulation_repo.find_running_before.assert_not_called()


class TestCollectionIsRetryable:
    """A dropped session during the download must not cost the run.

    The SCP retries inside the transport reopen the *channel*; a session that
    fell takes all three with it. And the artifacts were cleared by the next
    job, so nothing could be recovered afterwards. So a failure from the fetch
    onwards is reported apart from "the run did not complete", and tried again
    over a connection of its own — the same work the resume path does after a
    restart.
    """

    def test_a_dropped_fetch_is_tried_again_and_published(self, wired, entry):
        runner, mongo, transport, _ = wired()
        attempts = {"n": 0}

        def flaky(remote, local):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise OSError("session dropped")
            Path(local).write_text("testlog\n")

        transport.get_file.side_effect = flaky

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        assert attempts["n"] == 2
        mongo.simulation_repo.mark_done.assert_called_once()
        mongo.simulation_repo.mark_error.assert_not_called()

    def test_the_second_attempt_opens_its_own_connection(self, wired):
        runner, _, transport, _ = wired()
        transport.get_file.side_effect = OSError("session dropped")

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        # A transport is built twice: once for the run, once for the retry.
        # Reusing the first would hit the same dead session, which is what
        # makes the transport's own retries useless here.
        assert transport.opened.call_count == 2
        assert transport.get_file.call_count == 2

    def test_a_retry_that_also_fails_marks_the_error_once(self, wired):
        runner, mongo, transport, _ = wired()
        transport.get_file.side_effect = OSError("session dropped")

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        assert mongo.simulation_repo.mark_error.call_count == 1
        assert "retry" in mongo.simulation_repo.mark_error.call_args.args[1]

    def test_a_run_that_never_finished_is_not_retried(self, wired):
        # Nothing to fetch: retrying would only delay the failure.
        runner, mongo, transport, _ = wired(outcome=RunOutcome(
            completed=False, message="the simulation did not complete"))

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        transport.get_file.assert_not_called()
        assert mongo.simulation_repo.mark_error.call_count == 1


class TestTheFirmwareColumns:
    """The node, time and hops columns come from the experiment's conversion,
    which takes them from the firmware's manifest: a firmware that names its
    time column otherwise is sorted and analysed by its own names."""

    def _spy(self, entry, monkeypatch):
        seen = {}

        def convert(log_path, csv_path, **kw):
            seen["csv"] = kw
            Path(csv_path).write_text("id,clock\n1,0\n")

        def dodag(path, **kw):
            seen["dodag"] = kw
            return None

        monkeypatch.setattr(entry.cooja_files, "convert_cooja_log_to_csv", convert)
        monkeypatch.setattr(entry.rpl_dodag, "analyze_dodag_full", dodag)
        return seen

    def test_the_conversion_names_them(self, wired, entry, monkeypatch):
        seen = self._spy(entry, monkeypatch)
        runner, mongo, _, _ = wired()
        mongo.experiment_repo.get_metrics_data_conversion.return_value = {
            "node_col": "id", "time_col": "clock", "hops_col": "depth", "metrics": []}

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        assert seen["csv"] == {"node_col": "id", "time_col": "clock"}
        assert seen["dodag"] == {"columns": ("id", "clock", "depth")}
        mongo.simulation_repo.mark_done.assert_called_once()
        # Read once, before the CSV is written, and used for the evaluation too.
        assert mongo.experiment_repo.get_metrics_data_conversion.call_count == 1

    def test_an_experiment_from_before_the_manifests(self, wired, entry, monkeypatch):
        seen = self._spy(entry, monkeypatch)
        runner, mongo, _, _ = wired()
        mongo.experiment_repo.get_metrics_data_conversion.return_value = {
            "node_col": "node", "time_col": "root_time_now", "metrics": []}

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        assert seen["dodag"] == {"columns": ("node", "root_time_now", "hops")}

    def test_a_conversion_that_cannot_be_read_fails_the_evaluation_as_before(
            self, wired, entry, monkeypatch):
        self._spy(entry, monkeypatch)
        runner, mongo, _, _ = wired()
        mongo.experiment_repo.get_metrics_data_conversion.side_effect = RuntimeError("mongo")

        runner.run(SIM, HOST, RESOURCE, ATTEMPT)

        mongo.simulation_repo.mark_done.assert_not_called()
        assert "could not be evaluated" in str(mongo.simulation_repo.mark_error.call_args)
