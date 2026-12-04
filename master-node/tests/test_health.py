"""Tests for the health cycle.

This is where the pool is decided, so the rules it must not break are pinned
here rather than left to reading:

  * a container holding a simulation is never touched;
  * a host leaves the pool only after repeated failure, and returns on the
    first success;
  * Docker being unavailable does not take a working host out of the pool;
  * a container enters the pool only when *both* levels pass;
  * a container already in the pool is not re-probed every cycle, and nothing
    but good news earns that silence.

The deadlock this phase removed is guarded by
``TestFirstCycle.test_an_unmeasured_pool_becomes_usable``: the protection used
to be an optimistic default, and is now a measurement.
"""
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from bson import ObjectId

from lib.credentials import CredentialUnavailable
from pylib.timeutil import elapsed_since, utc_now
from lib.detached import RunState
from lib.health import (
    DEFAULT_PROBE_TTL_SEC,
    STALE_RESERVATION_MESSAGE,
    HealthMonitor,
    HostHealth,
    probe_is_fresh,
)
from lib.transport.base import ProbeResult, TransportError, TransportUnreachable
from lib.transport.hostkey import HostKeyMismatch
from pylib.db.models.infra import EnumHostStatus, EnumResourceStatus

HOST_ID = ObjectId("507f1f77bcf86cd799430011")
RES_ID = ObjectId("507f1f77bcf86cd799430021")
SIM_ID = ObjectId("507f1f77bcf86cd799430003")
ATTEMPT = "8f14e45fceea167a5a36dedd4bea2543"

HOST = {"_id": HOST_ID, "name": "local", "type": "local",
        "status": "offline", "consecutive_failures": 0,
        "container_access": {"username": "root", "port": 22}}

READY = ProbeResult(reachable=True, cooja_present=True, java_ok=True,
                    java_version="21", cooja_jar_sha256="a" * 64,
                    message="ready")
NO_COOJA = ProbeResult(reachable=True, cooja_present=False,
                       message="cooja.jar not found")
#: A jar and a runtime that will not start. Ready asks for all three.
NO_JAVA = ProbeResult(reachable=True, cooja_present=True, java_ok=False,
                      cooja_jar_sha256="a" * 64,
                      message="cooja.jar is there but the JVM did not run")


def resource(name="cooja1", status="offline", enabled=True,
             container_state="running", checked=True, _id=RES_ID,
             connection=None, origin="discovered", probe=None) -> dict:
    return {
        "_id": _id, "name": name, "status": status, "enabled": enabled,
        "origin": origin,
        "connection": connection or {},
        "probe": probe or {},
        "container": {
            "state": container_state,
            "checked_at": utc_now() if checked else None,
        },
    }


def ready_probe(age_sec: float = 0.0) -> dict:
    """A stored probe that found the worker ready, ``age_sec`` ago.

    All three requirements, because that is what *ready* means: it answered,
    the jar is there, and the JVM ran.
    """
    return {
        "ssh_ok": True,
        "cooja_jar_sha256": "a" * 64,
        "java_version": "21",
        "java_ok": True,
        "message": "ready",
        # Aware UTC, as the infra collections now store it. A naive
        # `datetime.now()` here would be *local*, and reading it as UTC is off
        # by the offset on any machine that is not — which is the ambiguity
        # the migration removes.
        "checked_at": utc_now() - timedelta(seconds=age_sec),
    }


def in_pool(probe=None, **kwargs) -> dict:
    """A worker the last cycle left in the pool."""
    return resource(status=EnumResourceStatus.AVAILABLE.value,
                    probe=probe if probe is not None else ready_probe(), **kwargs)


def build_monitor(mongo, *, probe=None, discover=None, **kwargs) -> HealthMonitor:
    return HealthMonitor(
        mongo,
        discover=discover if discover is not None else (lambda m, h: None),
        probe=probe or (lambda host, res: READY),
        **kwargs,
    )


def fake_mongo(hosts=None, resources=None) -> MagicMock:
    mongo = MagicMock()
    mongo.host_repo.find_enabled.return_value = list(hosts or [HOST])
    mongo.host_repo.find_all.return_value = list(hosts or [HOST])
    mongo.host_repo.get.side_effect = lambda _id: HOST
    mongo.resource_repo.find_by_host.return_value = list(
        resources if resources is not None else [resource()])
    mongo.resource_repo.find_stale_reservations.return_value = []
    mongo.resource_repo.force_release.return_value = True
    return mongo


# ── The first cycle: what replaced the optimistic defaults ───────────────────

class TestFirstCycle:
    def test_an_unmeasured_pool_becomes_usable(self):
        """Regression guard, relocated.

        A bootstrapped host and its containers start ``offline`` because
        nothing has measured them. What makes them usable is this cycle, run
        synchronously before the dispatcher places anything — not an
        optimistic default. Two earlier versions got this wrong in opposite
        directions and both deadlocked the pool in deployment.
        """
        mongo = fake_mongo(resources=[resource(status="offline")])

        result = build_monitor(mongo).check_host(HOST)

        assert result.status == EnumHostStatus.ONLINE
        assert result.ready == ["cooja1"]
        mongo.resource_repo.mark_available.assert_called_once()
        assert mongo.host_repo.mark_check_result.call_args.kwargs["status"] \
            == EnumHostStatus.ONLINE

    def test_a_worker_whose_java_does_not_run_stays_out(self):
        """A jar is a file; running it needs a runtime.

        The version was collected and ignored, so a container with a jar and a
        broken JVM entered the pool and the failure surfaced at launch — a
        simulation marked in error for what was a configuration problem.
        """
        mongo = fake_mongo(resources=[resource()])

        result = build_monitor(mongo, probe=lambda h, r: NO_JAVA).check_host(HOST)

        assert result.ready == [] and result.unhealthy == ["cooja1"]
        mongo.resource_repo.mark_available.assert_not_called()
        # The message names the requirement that failed, so it is fixable.
        assert "JVM" in mongo.resource_repo.mark_offline.call_args.args[1]

    def test_the_probe_still_records_what_it_found(self):
        # Both facts are written down even when the verdict is negative: the
        # page says *which* requirement failed, not only that one did.
        mongo = fake_mongo(resources=[resource()])

        build_monitor(mongo, probe=lambda h, r: NO_JAVA).check_host(HOST)

        probe = mongo.resource_repo.update_probe.call_args.args[1]
        assert probe["ssh_ok"] is True
        assert probe["cooja_jar_sha256"] == "a" * 64

    def test_both_levels_must_pass(self):
        # Docker says it runs, but there is no Cooja build in it.
        mongo = fake_mongo(resources=[resource()])
        result = build_monitor(mongo, probe=lambda h, r: NO_COOJA).check_host(HOST)
        assert result.unhealthy == ["cooja1"]
        mongo.resource_repo.mark_available.assert_not_called()
        mongo.resource_repo.mark_offline.assert_called_once()

    def test_the_probe_result_is_recorded_even_when_it_fails(self):
        # "Up but no Cooja" and "not running" need different fixes, so the GUI
        # has to be able to tell them apart.
        mongo = fake_mongo(resources=[resource()])
        build_monitor(mongo, probe=lambda h, r: NO_COOJA).check_host(HOST)
        probe = mongo.resource_repo.update_probe.call_args.args[1]
        assert probe["ssh_ok"] is True
        assert "cooja.jar" in probe["message"]

    def test_a_ready_probe_records_what_it_found(self):
        mongo = fake_mongo(resources=[resource()])
        build_monitor(mongo).check_host(HOST)
        probe = mongo.resource_repo.update_probe.call_args.args[1]
        assert probe["java_version"] == "21"
        assert probe["cooja_jar_sha256"] == "a" * 64


# ── A simulation in progress is untouchable ──────────────────────────────────

class TestOccupiedIsUntouched:
    @pytest.mark.parametrize("status", ["reserved", "busy"])
    def test_a_container_holding_a_simulation_is_not_even_probed(self, status):
        probed: list = []
        mongo = fake_mongo(resources=[resource(status=status)])

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        # Probing would be harmless; acting on the answer would not.
        assert probed == []
        assert result.skipped == ["cooja1"]
        mongo.resource_repo.mark_offline.assert_not_called()
        mongo.resource_repo.mark_available.assert_not_called()

    def test_a_host_whose_containers_are_all_busy_stays_usable(self):
        # Nothing was measured, so the host's standing should not drop.
        mongo = fake_mongo(resources=[resource(status="busy")])
        result = build_monitor(mongo).check_host(HOST)
        assert result.status == EnumHostStatus.ONLINE
        assert "all containers in use" in result.message

    def test_a_disabled_container_is_skipped(self):
        mongo = fake_mongo(resources=[resource(enabled=False)])
        result = build_monitor(mongo).check_host(HOST)
        assert result.skipped == ["cooja1"]


# ── Level 1 short-circuits level 2 ───────────────────────────────────────────

class TestContainerState:
    def test_a_stopped_container_is_not_connected_to(self):
        probed: list = []
        mongo = fake_mongo(resources=[resource(container_state="exited")])

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        # Docker already answered; opening SSH to it would be pointless.
        assert probed == []
        assert result.unhealthy == ["cooja1"]
        assert "exited" in mongo.resource_repo.mark_offline.call_args.args[1]

    def test_an_unobserved_container_is_probed_anyway(self):
        # Nothing has looked at Docker yet — for instance with no socket
        # mounted — so the SSH probe is the only evidence available, and it is
        # enough. This is what the master-node always relied on.
        probed: list = []
        mongo = fake_mongo(resources=[resource(checked=False, container_state="missing")])

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert len(probed) == 1
        assert result.ready == ["cooja1"]


class TestOperatorConfiguredWorkers:
    """Regression: Docker's silence overruled an address a person typed.

    Observed in deployment. Two workers were configured by hand with their
    own addresses (`localhost:2222`, `localhost:2223`) and their own sealed
    credentials, on a host left in `docker` mode whose SSH user cannot reach
    the daemon. Discovery found nothing and marked both `missing`, and the
    level-1 short-circuit then skipped the SSH probe entirely — so two
    perfectly reachable workers sat `offline` with "container is missing" and
    never got a single connection attempt.

    Where the operator stated the address, the probe is the whole of the
    evidence.
    """

    def test_a_worker_with_its_own_connection_is_probed_anyway(self):
        probed: list = []
        mongo = fake_mongo(resources=[resource(
            container_state="missing",
            connection={"transport": "ssh", "port": 2222, "username": "root"},
        )])

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert len(probed) == 1
        assert result.ready == ["cooja1"]
        mongo.resource_repo.mark_available.assert_called_once()

    def test_a_manually_registered_worker_is_probed_anyway(self):
        probed: list = []
        mongo = fake_mongo(resources=[resource(
            container_state="missing", origin="manual")])

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY) \
            .check_host(HOST)

        assert len(probed) == 1

    def test_a_host_listing_workers_manually_probes_all_of_them(self):
        probed: list = []
        host = {**HOST, "discovery": {"mode": "manual"}}
        mongo = fake_mongo(resources=[resource(container_state="missing")])

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY) \
            .check_host(host)

        assert len(probed) == 1

    def test_an_explicit_address_mode_probes_all_of_them(self):
        probed: list = []
        host = {**HOST, "container_access": {"username": "root", "port": 22,
                                             "address_mode": "explicit"}}
        mongo = fake_mongo(resources=[resource(container_state="missing")])

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY) \
            .check_host(host)

        assert len(probed) == 1

    def test_a_purely_discovered_worker_still_short_circuits(self):
        # The optimization is kept where it is sound: Docker saw the container
        # and it is down, and nobody claimed otherwise. Probing every stopped
        # container would cost one connection timeout each, per cycle.
        probed: list = []
        mongo = fake_mongo(resources=[resource(
            container_state="exited", origin="discovered")])

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert probed == []
        assert result.unhealthy == ["cooja1"]

    def test_transport_alone_does_not_count_as_configured(self):
        # The mapper always writes `transport`, so it is not evidence that a
        # person set anything.
        probed: list = []
        mongo = fake_mongo(resources=[resource(
            container_state="exited", connection={"transport": "ssh"})])

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY) \
            .check_host(HOST)

        assert probed == []


# ── Thresholds and hysteresis ────────────────────────────────────────────────

class TestThreshold:
    def test_one_failure_does_not_take_a_host_offline(self):
        # A dropped packet must not cost a host's whole capacity.
        mongo = fake_mongo(resources=[resource()])
        host = {**HOST, "status": "online", "consecutive_failures": 0}

        build_monitor(
            mongo,
            probe=lambda h, r: (_ for _ in ()).throw(TransportUnreachable("no route")),
            failure_threshold=3,
        ).check_host(host)

        kwargs = mongo.host_repo.mark_check_result.call_args.kwargs
        assert kwargs["status"] == EnumHostStatus.DEGRADED
        assert "failure 1 of 3" in kwargs["message"]

    def test_the_last_failure_takes_it_offline(self):
        mongo = fake_mongo(resources=[resource()])
        host = {**HOST, "status": "online", "consecutive_failures": 2}

        build_monitor(
            mongo,
            probe=lambda h, r: (_ for _ in ()).throw(TransportUnreachable("no route")),
            failure_threshold=3,
        ).check_host(host)

        assert mongo.host_repo.mark_check_result.call_args.kwargs["status"] \
            == EnumHostStatus.OFFLINE

    def test_a_success_resets_the_count_at_once(self):
        # Capacity should be slow to lose and quick to regain.
        mongo = fake_mongo(resources=[resource()])
        host = {**HOST, "status": "offline", "consecutive_failures": 9}

        build_monitor(mongo).check_host(host)

        kwargs = mongo.host_repo.mark_check_result.call_args.kwargs
        assert kwargs["status"] == EnumHostStatus.ONLINE
        assert kwargs["reset_failures"] is True

    def test_a_host_already_offline_stays_offline(self):
        mongo = fake_mongo(resources=[resource()])
        host = {**HOST, "status": "offline", "consecutive_failures": 0}
        build_monitor(
            mongo,
            probe=lambda h, r: (_ for _ in ()).throw(TransportUnreachable("x")),
        ).check_host(host)
        assert mongo.host_repo.mark_check_result.call_args.kwargs["status"] \
            == EnumHostStatus.OFFLINE


class TestPartialHealth:
    def test_one_sick_container_degrades_rather_than_disables(self):
        states = {"cooja1": READY, "cooja2": NO_COOJA}
        mongo = fake_mongo(resources=[
            resource("cooja1"), resource("cooja2", _id=ObjectId())])

        result = build_monitor(
            mongo, probe=lambda h, r: states[r["name"]]).check_host(HOST)

        # The host keeps placing work on its healthy containers.
        assert result.status == EnumHostStatus.DEGRADED
        assert result.ready == ["cooja1"] and result.unhealthy == ["cooja2"]

    def test_a_host_with_no_containers_is_misconfigured_not_down(self):
        # Down and "nothing to run on" need different fixes.
        mongo = fake_mongo(resources=[])
        result = build_monitor(mongo).check_host(HOST)
        assert result.status == EnumHostStatus.MISCONFIGURED

    def test_a_credential_problem_is_an_error_not_an_outage(self):
        mongo = fake_mongo(resources=[resource()])
        build_monitor(
            mongo,
            probe=lambda h, r: (_ for _ in ()).throw(
                CredentialUnavailable("no host credential is stored")),
        ).check_host(HOST)
        mongo.resource_repo.mark_error.assert_called_once()
        mongo.resource_repo.mark_offline.assert_not_called()


# ── Docker unavailable ───────────────────────────────────────────────────────

class TestDockerUnavailable:
    def test_a_host_with_resources_is_still_checked_over_ssh(self):
        class Report:
            available = False
            unavailable_reason = "socket not mounted"

        mongo = fake_mongo(resources=[resource(checked=False)])
        result = build_monitor(
            mongo, discover=lambda m, h: Report()).check_host(HOST)

        # Losing the Docker socket must not take a working host out of the
        # pool: SSH is all the master-node ever needed.
        assert result.status == EnumHostStatus.ONLINE
        assert "socket not mounted" in result.message

    def test_a_host_with_no_resources_says_why(self):
        class Report:
            available = False
            unavailable_reason = "permission denied"

        mongo = fake_mongo(resources=[])
        result = build_monitor(
            mongo, discover=lambda m, h: Report()).check_host(HOST)
        assert result.status == EnumHostStatus.MISCONFIGURED
        assert "permission denied" in result.message


# ── Requests from the API ────────────────────────────────────────────────────

class TestServingRequests:
    def test_a_discovery_request_is_carried_out_and_cleared(self):
        stamp = datetime.now()
        host = {**HOST, "discovery_requested_at": stamp}
        mongo = fake_mongo(hosts=[host])
        discovered: list = []

        build_monitor(mongo, discover=lambda m, h: discovered.append(h)).cycle()

        assert len(discovered) >= 1
        mongo.host_repo.clear_request.assert_any_call(
            HOST_ID, "discovery_requested_at", stamp)

    def test_a_check_request_is_carried_out_and_cleared(self):
        stamp = datetime.now()
        host = {**HOST, "check_requested_at": stamp}
        mongo = fake_mongo(hosts=[host])

        build_monitor(mongo).cycle()

        mongo.host_repo.clear_request.assert_any_call(
            HOST_ID, "check_requested_at", stamp)

    def test_the_request_is_cleared_even_if_serving_it_fails(self):
        stamp = datetime.now()
        host = {**HOST, "discovery_requested_at": stamp}
        mongo = fake_mongo(hosts=[host])

        def exploding(m, h):
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            build_monitor(mongo, discover=exploding)._serve_requests()

        # Otherwise it would be retried forever on every cycle.
        mongo.host_repo.clear_request.assert_called_once()

    def test_no_request_means_no_work(self):
        mongo = fake_mongo()
        build_monitor(mongo).cycle()
        mongo.host_repo.clear_request.assert_not_called()


# ── Stale reservations ───────────────────────────────────────────────────────

class TestStaleReservations:
    def _stale(self, mongo, **extra):
        mongo.resource_repo.find_stale_reservations.return_value = [{
            "_id": RES_ID, "name": "cooja1",
            "current_simulation_id": SIM_ID,
            "attempt_id": ATTEMPT,
            "reserved_at": utc_now() - timedelta(hours=1),
            **extra,
        }]
        return mongo

    def test_a_reservation_that_never_started_is_freed(self):
        mongo = self._stale(fake_mongo())

        swept = build_monitor(mongo).sweep_stale_reservations()

        assert swept == ["cooja1"]
        mongo.resource_repo.force_release.assert_called_once()
        # Expired *and revoked*: clearing the attempt is what stops a thread
        # that still believes in it from following this with a result.
        mongo.simulation_repo.expire_attempt.assert_called_once_with(
            SIM_ID, ATTEMPT, STALE_RESERVATION_MESSAGE)

    def test_the_container_is_released_before_the_simulation_is_touched(self):
        """The order is the guard.

        The two live in different documents, so one goes first. Touching the
        simulation first failed a *live* run for a reservation that the
        release then refused to free — reproduced in review.
        """
        mongo = self._stale(fake_mongo())
        mongo.resource_repo.force_release.return_value = False

        swept = build_monitor(mongo).sweep_stale_reservations()

        assert swept == []
        mongo.simulation_repo.expire_attempt.assert_not_called()
        mongo.simulation_repo.mark_error.assert_not_called()
        mongo.generation_repo.close_if_finished.assert_not_called()

    def test_a_reservation_without_an_attempt_is_still_freed(self):
        # Seeded or hand-edited records may have none; the container still
        # has to come back.
        mongo = fake_mongo()
        mongo.resource_repo.find_stale_reservations.return_value = [{
            "_id": RES_ID, "name": "cooja1", "current_simulation_id": SIM_ID,
            "reserved_at": utc_now() - timedelta(hours=1),
        }]

        assert build_monitor(mongo).sweep_stale_reservations() == ["cooja1"]
        mongo.simulation_repo.expire_attempt.assert_not_called()

    def test_the_cutoff_follows_the_configured_ttl(self):
        mongo = fake_mongo()
        build_monitor(mongo, reservation_ttl_sec=120).sweep_stale_reservations()
        cutoff = mongo.resource_repo.find_stale_reservations.call_args.args[0]
        # Aware, so it compares with what the collections store without the
        # reader having to guess which zone produced it.
        assert cutoff.tzinfo is not None
        elapsed = elapsed_since(cutoff)
        assert elapsed is not None and 110 < elapsed < 130

    def test_a_zero_ttl_disables_the_sweep(self):
        mongo = fake_mongo()
        assert build_monitor(mongo, reservation_ttl_sec=0).sweep_stale_reservations() == []
        mongo.resource_repo.find_stale_reservations.assert_not_called()

    def test_a_manual_worker_is_freed_without_dockers_veto(self):
        """The sweep reads the host so the release applies the same rule.

        Without it a hand-configured worker would be freed straight back to
        `offline` on a stale `missing`, which is the defect the release path
        carried on the live installation.
        """
        host = {**HOST, "discovery": {"mode": "manual"}}
        mongo = fake_mongo(hosts=[host])
        mongo.host_repo.get.side_effect = lambda _id: host
        mongo.resource_repo.find_stale_reservations.return_value = [
            {"_id": RES_ID, "name": "cooja1", "host_id": HOST_ID,
             "current_simulation_id": None, "reserved_at": utc_now()}]

        build_monitor(mongo).sweep_stale_reservations()

        kwargs = mongo.resource_repo.force_release.call_args.kwargs
        assert kwargs["container_state_counts"] is False

    def test_a_discovered_worker_keeps_dockers_veto(self):
        mongo = fake_mongo()
        mongo.resource_repo.find_stale_reservations.return_value = [
            {"_id": RES_ID, "name": "cooja1", "host_id": HOST_ID,
             "origin": "discovered", "current_simulation_id": None,
             "reserved_at": utc_now()}]

        build_monitor(mongo).sweep_stale_reservations()

        assert mongo.resource_repo.force_release.call_args.kwargs[
            "container_state_counts"] is True

    def test_freeing_capacity_wakes_the_dispatcher(self):
        mongo = fake_mongo()
        mongo.resource_repo.find_stale_reservations.return_value = [
            {"_id": RES_ID, "name": "cooja1", "current_simulation_id": None,
             "reserved_at": utc_now()}]
        woken: list[int] = []

        build_monitor(mongo, on_capacity=lambda: woken.append(1)) \
            .sweep_stale_reservations()

        assert woken == [1]


# ── Not asking a question already answered ───────────────────────────────────

class TestProbeFreshness:
    """A probe is a two-hop SSH connection; repeating it is not free.

    A pilot measured 3078 transport opens for 344 simulations and 41 opens in
    three minutes while idle, until the host's sshd began refusing them. What
    makes it safe to skip is the asymmetry: only a worker *in the pool* whose
    last probe found it *ready* is taken at its word — and only while its host
    still answers.
    """

    def test_a_worker_that_just_answered_is_not_asked_again(self):
        mongo = fake_mongo(resources=[in_pool()])
        probed: list[dict] = []

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert probed == []
        assert result.ready == ["cooja1"] and result.fresh == ["cooja1"]
        assert result.status == EnumHostStatus.ONLINE

    def test_skipping_writes_nothing(self):
        """Rewriting the probe would make its timestamp fresh forever."""
        mongo = fake_mongo(resources=[in_pool()])

        build_monitor(mongo, probe=lambda h, r: READY).check_host(HOST)

        mongo.resource_repo.update_probe.assert_not_called()
        mongo.resource_repo.mark_available.assert_not_called()

    def test_an_old_answer_is_measured_again(self):
        mongo = fake_mongo(
            resources=[in_pool(probe=ready_probe(DEFAULT_PROBE_TTL_SEC + 1))])
        probed: list[dict] = []

        build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert [r["name"] for r in probed] == ["cooja1"]

    def test_a_failed_answer_is_never_inherited(self):
        # Recovery must keep happening at the cycle interval.
        failed = {"ssh_ok": False, "message": "no route", "checked_at": datetime.now()}
        mongo = fake_mongo(resources=[in_pool(probe=failed)])
        probed: list[dict] = []

        build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert [r["name"] for r in probed] == ["cooja1"]

    def test_a_worker_outside_the_pool_is_measured(self):
        # Offline with a recent good probe: something took it out, and only a
        # measurement may put it back.
        mongo = fake_mongo(resources=[resource(status="offline", probe=ready_probe())])
        probed: list[dict] = []

        build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert [r["name"] for r in probed] == ["cooja1"]

    def _remote_turn(self, error):
        """A remote host whose first hop fails with ``error`` in this turn,
        and a worker it left in the pool with a fresh, good probe."""
        mongo = fake_mongo(hosts=[REMOTE], resources=[in_pool()])
        monitor = HealthMonitor(mongo, jumps=FakePool(error=error),
                                discover=lambda m, h: None)
        # The real probe: it borrows hop 1 from the pool, which re-raises.
        monitor._probe = monitor._default_probe
        return monitor, mongo

    def test_a_host_refusing_its_session_is_not_taken_at_its_word(self):
        """Seen in deployment after the VMs' host keys were regenerated: the
        pin refused every session and seven of eight hosts stayed online, with
        a worker available, until the probe aged out."""
        monitor, mongo = self._remote_turn(
            HostKeyMismatch("lab-01", "SHA256:old", "SHA256:new"))

        result = monitor.check_host({**REMOTE, "status": "online"})

        assert result.ready == [] and result.fresh == []
        mongo.resource_repo.mark_error.assert_called_once()
        mongo.resource_repo.mark_available.assert_not_called()

    def test_an_unreachable_host_is_not_taken_at_its_word(self):
        # Out of the pool at once, and the host's failure is counted, instead
        # of the host looking healthy for up to the probe TTL.
        monitor, mongo = self._remote_turn(TransportUnreachable("no route to host"))

        result = monitor.check_host({**REMOTE, "status": "online"})

        assert result.unhealthy == ["cooja1"]
        mongo.resource_repo.mark_offline.assert_called_once()
        assert mongo.host_repo.mark_check_result.call_args.kwargs["reset_failures"] is False

    def test_a_reachable_remote_host_still_skips_the_probe(self):
        mongo = fake_mongo(hosts=[REMOTE], resources=[in_pool()])
        probed: list[dict] = []

        result = HealthMonitor(
            mongo, jumps=FakePool(), discover=lambda m, h: None,
            probe=lambda h, r: probed.append(r) or READY).check_host(REMOTE)

        assert probed == []
        assert result.fresh == ["cooja1"]

    def test_a_stopped_container_still_leaves_the_pool(self):
        """Level 1 is read before freshness, so a negative observation wins."""
        mongo = fake_mongo(resources=[in_pool(container_state="exited")])
        probed: list[dict] = []

        result = build_monitor(
            mongo, probe=lambda h, r: probed.append(r) or READY).check_host(HOST)

        assert probed == []
        assert result.unhealthy == ["cooja1"] and result.fresh == []
        mongo.resource_repo.mark_offline.assert_called_once()

    def test_an_operator_asking_for_a_check_gets_a_real_one(self):
        mongo = fake_mongo(resources=[in_pool()])
        probed: list[dict] = []

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY) \
            .check_host(HOST, force=True)

        assert [r["name"] for r in probed] == ["cooja1"]

    def test_the_check_button_forces(self):
        host = {**HOST, "check_requested_at": datetime.now()}
        mongo = fake_mongo(hosts=[host], resources=[in_pool()])
        mongo.host_repo.get.side_effect = lambda _id: host
        probed: list[dict] = []

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY).cycle()

        assert [r["name"] for r in probed] == ["cooja1"]

    def test_the_first_cycle_of_a_process_measures(self):
        """A predecessor's probe describes a pool this process has not seen."""
        mongo = fake_mongo(resources=[in_pool()])
        probed: list[dict] = []

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY) \
            .cycle(force=True)

        assert [r["name"] for r in probed] == ["cooja1"]

    def test_later_cycles_do_not(self):
        mongo = fake_mongo(resources=[in_pool()])
        probed: list[dict] = []

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY).cycle()

        assert probed == []

    def test_a_zero_ttl_restores_probing_every_cycle(self):
        mongo = fake_mongo(resources=[in_pool()])
        probed: list[dict] = []

        build_monitor(mongo, probe=lambda h, r: probed.append(r) or READY,
                      probe_ttl_sec=0).check_host(HOST)

        assert [r["name"] for r in probed] == ["cooja1"]

    def test_the_log_line_says_what_was_measured(self):
        mongo = fake_mongo(resources=[in_pool(), resource(name="cooja2", _id=ObjectId())])

        result = build_monitor(mongo).check_host(HOST)

        assert result.ready == ["cooja1", "cooja2"]
        assert "1 unchanged" in result.describe()

    def test_an_all_fresh_host_still_signals_capacity(self):
        # Nothing was measured, but the capacity is real and the dispatcher
        # must not be left waiting for a probe that will not happen.
        mongo = fake_mongo(resources=[in_pool()])
        woken: list[int] = []

        build_monitor(mongo, on_capacity=lambda: woken.append(1)).cycle()

        assert woken == [1]


class TestProbeIsFresh:
    """The predicate on its own, where the asymmetry is easiest to read."""

    def test_ready_and_recent(self):
        assert probe_is_fresh(in_pool(probe=ready_probe(10)), 300) is True

    def test_too_old(self):
        assert probe_is_fresh(in_pool(probe=ready_probe(301)), 300) is False

    def test_reachable_without_a_cooja_build_is_not_ready(self):
        probe = {**ready_probe(), "cooja_jar_sha256": None}
        assert probe_is_fresh(in_pool(probe=probe), 300) is False

    def test_a_jar_without_a_working_jvm_is_not_ready(self):
        probe = {**ready_probe(), "java_ok": False}
        assert probe_is_fresh(in_pool(probe=probe), 300) is False

    def test_a_probe_from_before_the_jvm_mattered_is_measured_again(self):
        """It has no `java_ok`, so it no longer means what it used to."""
        probe = {k: v for k, v in ready_probe().items() if k != "java_ok"}
        assert probe_is_fresh(in_pool(probe=probe), 300) is False

    def test_never_probed(self):
        assert probe_is_fresh(in_pool(probe={}), 300) is False

    def test_a_cleared_probe_is_not_fresh(self):
        """What reconfiguring a worker leaves behind, so it gets measured."""
        assert probe_is_fresh(in_pool(probe={"checked_at": None}), 300) is False

    def test_a_timestamp_in_the_future_is_not_trusted(self):
        # A clock that moved would otherwise grant indefinite silence.
        assert probe_is_fresh(in_pool(probe=ready_probe(-600)), 300) is False

    def test_busy_is_not_the_same_as_available(self):
        busy = in_pool()
        busy["status"] = EnumResourceStatus.BUSY.value
        assert probe_is_fresh(busy, 300) is False


# ── One handshake per host per turn ──────────────────────────────────────────

class FakePool:
    """Stands in for ``JumpPool``, recording who asked for what."""

    def __init__(self, error=None):
        self.asked: list[str] = []
        self.closed: list[str] = []
        self.closed_all = 0
        self._error = error
        self.session_obj = MagicMock()

    def session(self, host):
        self.asked.append(str(host.get("name")))
        if self._error is not None:
            raise self._error
        return self.session_obj

    def failure(self, host):
        return self._error

    def resolution(self, host):
        return None

    def close_host(self, host):
        self.closed.append(str(host.get("name")))

    def close(self):
        self.closed_all += 1


REMOTE = {**HOST, "_id": ObjectId("507f1f77bcf86cd799430012"), "name": "lab-01",
          "type": "remote",
          "access": {"address": "192.168.0.42", "port": 2222, "username": "simlab"}}


class TestSharedHostSession:
    def test_every_probe_on_a_host_rides_one_session(self):
        workers = [resource(name=f"cooja{i}", _id=ObjectId()) for i in range(1, 5)]
        mongo = fake_mongo(hosts=[REMOTE], resources=workers)
        pool = FakePool()
        opened: list[Any] = []

        monitor = HealthMonitor(
            mongo, jumps=pool, discover=lambda m, h: None,
            probe=lambda h, r: READY)
        with patch("lib.health.build_transport") as build:
            build.return_value.__enter__.return_value.probe.return_value = READY
            monitor._probe = monitor._default_probe
            monitor.check_host(REMOTE)
            opened = [c.kwargs["jump_client"] for c in build.call_args_list]

        assert len(opened) == 4
        assert all(client is pool.session_obj.client for client in opened)

    def test_the_session_is_closed_when_the_hosts_turn_ends(self):
        mongo = fake_mongo(hosts=[REMOTE], resources=[resource()])
        pool = FakePool()

        HealthMonitor(mongo, jumps=pool, discover=lambda m, h: None,
                      probe=lambda h, r: READY).check_host(REMOTE)

        assert pool.closed == ["lab-01"]

    def test_the_session_is_closed_even_when_the_check_blows_up(self):
        mongo = fake_mongo(hosts=[REMOTE], resources=[resource()])
        mongo.resource_repo.find_by_host.side_effect = RuntimeError("db gone")
        pool = FakePool()

        with pytest.raises(RuntimeError):
            HealthMonitor(mongo, jumps=pool, discover=lambda m, h: None,
                          probe=lambda h, r: READY).check_host(REMOTE)

        assert pool.closed == ["lab-01"]

    def test_discovery_uses_the_same_session(self):
        mongo = fake_mongo(hosts=[REMOTE], resources=[resource()])
        pool = FakePool()
        monitor = HealthMonitor(mongo, jumps=pool, probe=lambda h, r: READY)

        with patch("lib.health.discover_host") as discover:
            discover.return_value = None
            monitor.check_host(REMOTE)

        assert discover.call_args.kwargs["session"] is pool.session_obj

    def test_an_unreachable_host_is_not_attempted_once_per_worker(self):
        """The pool caches the failure; the cycle must not work around it."""
        workers = [resource(name=f"cooja{i}", _id=ObjectId()) for i in range(1, 4)]
        mongo = fake_mongo(hosts=[REMOTE], resources=workers)
        pool = FakePool(error=TransportUnreachable("no route to host"))
        monitor = HealthMonitor(mongo, jumps=pool)
        monitor._probe = monitor._default_probe

        result = monitor.check_host(REMOTE)

        # Docker's record says why it could not look, and each worker reports
        # the same error — all from one cached failure.
        assert result.unhealthy == ["cooja1", "cooja2", "cooja3"]
        assert mongo.host_repo.record_discovery.call_args.kwargs["count"] == 0
        assert "no route to host" in \
            mongo.host_repo.record_discovery.call_args.kwargs["message"]

    def test_a_local_host_needs_no_session(self):
        mongo = fake_mongo(resources=[resource()])
        pool = FakePool()
        pool.session_obj = None
        monitor = HealthMonitor(mongo, jumps=pool, discover=lambda m, h: None)
        monitor._probe = monitor._default_probe

        with patch("lib.health.build_transport") as build:
            build.return_value.__enter__.return_value.probe.return_value = READY
            monitor.check_host(HOST)

        assert build.call_args.kwargs["jump_client"] is None

    def test_an_on_demand_discovery_closes_what_it_opened(self):
        """The one path that opens a session outside ``check_host``."""
        host = {**REMOTE, "discovery_requested_at": datetime.now()}
        mongo = fake_mongo(hosts=[host], resources=[resource()])
        pool = FakePool()

        HealthMonitor(mongo, jumps=pool, probe=lambda h, r: READY,
                      discover=lambda m, h: None)._serve_requests()

        assert pool.closed == ["lab-01"]

    def test_stopping_releases_everything(self):
        pool = FakePool()
        HealthMonitor(fake_mongo(), jumps=pool).stop()
        assert pool.closed_all == 1


# ── One bad host must not stop the others ────────────────────────────────────

class TestFailureIsolation:
    """The pool is decided here, so a single host cannot be allowed to end it.

    `HostKeyMismatch` used to derive from `Exception` alone and nothing on
    this path expected it. Raised while checking the first host, it escaped
    the comprehension that checks them all: the remaining hosts were never
    measured, the reservation sweep never ran, and the failing host's own
    diagnosis was never written down. On the synchronous first pass it could
    stop the master-node before the dispatcher started — one rebuilt remote
    host would have taken the local pool with it.
    """

    def test_a_mismatch_is_a_configuration_fault_not_unreachability(self):
        # Waiting does not fix it, and the container is not offline: an
        # operator has to decide the host was legitimately rebuilt.
        mongo = fake_mongo(resources=[resource()])
        mismatch = HostKeyMismatch("192.168.0.42", "SHA256:old", "SHA256:new")

        result = build_monitor(
            mongo, probe=lambda h, r: (_ for _ in ()).throw(mismatch),
        ).check_host(HOST)

        assert result.unhealthy == ["cooja1"]
        mongo.resource_repo.mark_error.assert_called_once()
        mongo.resource_repo.mark_offline.assert_not_called()
        assert "pinned" in mongo.resource_repo.mark_error.call_args.args[1]

    def test_it_is_catchable_as_a_transport_error(self):
        """So no caller outside this module can leak it by accident."""
        assert issubclass(HostKeyMismatch, TransportError)

    def test_the_hosts_after_a_failing_one_are_still_checked(self):
        other = {**HOST, "_id": ObjectId(), "name": "lab-02"}
        mongo = fake_mongo(hosts=[HOST, other], resources=[resource()])
        monitor = build_monitor(mongo)
        calls: list[str] = []

        def check(host, *, discover=True, force=False):
            calls.append(str(host.get("name")))
            if host["name"] == "local":
                raise RuntimeError("something nobody expected")
            return HostHealth(host_name="lab-02", status=EnumHostStatus.ONLINE,
                              message="", ready=["cooja1"])

        monitor.check_host = check
        results = monitor.cycle()

        assert calls == ["local", "lab-02"]
        assert [r.host_name for r in results] == ["local", "lab-02"]

    def test_the_failure_is_recorded_against_its_host(self):
        mongo = fake_mongo(resources=[resource()])
        monitor = build_monitor(mongo)
        monitor.check_host = lambda host, **k: (_ for _ in ()).throw(
            RuntimeError("boom"))

        results = monitor.cycle()

        assert results[0].status == EnumHostStatus.OFFLINE
        assert "RuntimeError: boom" in results[0].message
        # An unexplained host is worse than an offline one.
        assert mongo.host_repo.mark_check_result.called

    def test_housekeeping_still_runs_after_a_host_fails(self):
        mongo = fake_mongo(resources=[resource()])
        monitor = build_monitor(mongo)
        monitor.check_host = lambda host, **k: (_ for _ in ()).throw(
            RuntimeError("boom"))

        monitor.cycle()

        # The sweep is what frees containers claimed by a dead attempt; it
        # must not be skipped because an unrelated host misbehaved.
        mongo.resource_repo.find_stale_reservations.assert_called_once()

    def test_a_failing_request_does_not_stop_the_pass(self):
        mongo = fake_mongo(resources=[resource()])
        mongo.host_repo.find_all.side_effect = RuntimeError("mongo blinked")

        results = build_monitor(mongo).cycle()

        assert [r.host_name for r in results] == ["local"]

    def test_the_cycle_reconciles_unwatched_runs(self):
        """Every cycle, not just at startup — that is what fixed `busy` forever."""
        mongo = fake_mongo(resources=[resource()])
        passes: list[int] = []

        build_monitor(mongo, reconcile=lambda: passes.append(1)).cycle()

        assert passes == [1]

    def test_a_failing_reconciliation_does_not_stop_the_cycle(self):
        mongo = fake_mongo(resources=[resource()])

        results = build_monitor(
            mongo,
            reconcile=lambda: (_ for _ in ()).throw(RuntimeError("mongo gone")),
        ).cycle()

        assert results[0].ready == ["cooja1"]

    def test_without_a_hook_the_cycle_is_unchanged(self):
        mongo = fake_mongo(resources=[resource()])
        assert build_monitor(mongo).cycle()[0].ready == ["cooja1"]

    def test_a_failing_sweep_does_not_hide_the_results(self):
        mongo = fake_mongo(resources=[resource()])
        mongo.resource_repo.find_stale_reservations.side_effect = \
            RuntimeError("mongo blinked")

        results = build_monitor(mongo).cycle()

        assert results[0].ready == ["cooja1"]

    def test_even_a_failed_recording_returns_a_result(self):
        """The first cycle runs before the dispatcher; it must return."""
        mongo = fake_mongo(resources=[resource()])
        monitor = build_monitor(mongo)
        monitor.check_host = lambda host, **k: (_ for _ in ()).throw(
            RuntimeError("boom"))
        mongo.host_repo.mark_check_result.side_effect = RuntimeError("mongo gone")

        results = monitor.cycle(force=True)

        assert results[0].status == EnumHostStatus.OFFLINE
        assert results[0].ready == []


# ── The cycle as a whole ─────────────────────────────────────────────────────

class TestCycle:
    def test_capacity_is_signalled_when_something_becomes_ready(self):
        mongo = fake_mongo(resources=[resource()])
        woken: list[int] = []
        build_monitor(mongo, on_capacity=lambda: woken.append(1)).cycle()
        assert woken == [1]

    def test_nothing_ready_does_not_wake_the_dispatcher(self):
        mongo = fake_mongo(resources=[resource(container_state="exited")])
        woken: list[int] = []
        build_monitor(mongo, on_capacity=lambda: woken.append(1)).cycle()
        assert woken == []

    def test_every_enabled_host_is_checked(self):
        other = {**HOST, "_id": ObjectId(), "name": "lab-01", "type": "remote"}
        mongo = fake_mongo(hosts=[HOST, other], resources=[resource()])
        results = build_monitor(mongo).cycle()
        assert [r.host_name for r in results] == ["local", "lab-01"]

    def test_a_failing_host_does_not_stop_the_loop(self):
        monitor = build_monitor(fake_mongo())
        monitor._stop.set()
        monitor.run()                      # returns immediately, no exception


# ── Letting a held worker back in, once the container says so ────────────

class TestResolvingHeldWorkers:
    """The counterpart of the quarantine, and the reason it can be strict.

    A worker leaves the pool whenever something about it is unaccounted for —
    a run whose stop was never confirmed, a launch whose confirmation was
    lost, a result that could neither be stored nor copied aside. Most of
    those are transient. Without a pass that *asks the container*, each one
    would need a person, which is a bad trade for a network blip.

    One rule, deliberately conservative: cleared only when the container
    answers, has nothing alive, and has left nothing behind.
    """

    def _held(self, **over) -> dict:
        doc = resource(name="cooja1", status="disabled", enabled=False)
        doc["held_for"] = {
            "kind": "termination_unknown", "attempt_id": "A",
            "remote_pid": 4242, "remote_dir": "/opt/cooja",
        }
        doc.update(over)
        return doc

    def _monitor(self, state, held=None):
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [held or self._held()]
        mongo.resource_repo.clear_held_for.return_value = True
        asked: list = []

        def inspect(host, res, pid):
            asked.append(pid)
            return state

        return build_monitor(mongo, inspect_run=inspect), mongo, asked

    def test_nothing_alive_and_nothing_left_comes_back(self):
        monitor, mongo, asked = self._monitor(
            RunState(alive=False, finished=True, exit_code=0, testlog_bytes=0))

        assert monitor.resolve_held_workers() == ["cooja1"]
        assert asked == [4242]
        mongo.resource_repo.clear_held_for.assert_called_once()

    def test_a_live_process_stays_held(self):
        monitor, mongo, _ = self._monitor(RunState(alive=True, finished=False))

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_leftover_bytes_stay_held(self):
        """A testlog sitting there is an uncollected result. Letting the
        worker take the next simulation is what deletes it."""
        monitor, mongo, _ = self._monitor(
            RunState(alive=False, finished=True, exit_code=0,
                     testlog_bytes=11_456_431))

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def _leftover_for(self, simulation_id, get):
        """A worker with bytes left behind, for a simulation read by ``get``."""
        held = self._held()
        held["held_for"]["simulation_id"] = simulation_id
        monitor, mongo, _ = self._monitor(
            RunState(alive=False, finished=True, exit_code=0,
                     testlog_bytes=10_679_963), held=held)
        if isinstance(get, Exception):
            mongo.simulation_repo.get.side_effect = get
        else:
            mongo.simulation_repo.get.return_value = get
        return monitor, mongo

    def test_leftover_bytes_of_a_deleted_simulation_do_not_hold_it(self):
        """Nothing can collect them: the recovery tool publishes onto the
        simulation, and it is gone. The incident this covers: four workers
        sat ``busy`` for a day after their experiment was deleted, each with
        ~10 MB of testlog, re-probed every cycle and never released."""
        monitor, mongo = self._leftover_for(SIM_ID, None)

        assert monitor.resolve_held_workers() == ["cooja1"]
        mongo.simulation_repo.get.assert_called_with(str(SIM_ID))
        mongo.resource_repo.clear_held_for.assert_called_once()

    def test_leftover_bytes_of_an_existing_simulation_stay_held(self):
        monitor, mongo = self._leftover_for(
            SIM_ID, {"_id": SIM_ID, "status": "Error"})

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_failed_read_is_not_taken_for_a_deletion(self):
        monitor, mongo = self._leftover_for(SIM_ID, RuntimeError("db down"))

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_no_recorded_simulation_is_not_taken_for_a_deletion(self):
        monitor, mongo = self._leftover_for(None, None)

        assert monitor.resolve_held_workers() == []
        mongo.simulation_repo.get.assert_not_called()
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_live_process_of_a_deleted_simulation_stays_held(self):
        """Deletion explains the bytes, not a JVM still running."""
        held = self._held()
        held["held_for"]["simulation_id"] = SIM_ID
        monitor, mongo, _ = self._monitor(
            RunState(alive=True, finished=False, testlog_bytes=4096),
            held=held)
        mongo.simulation_repo.get.return_value = None

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_an_unreachable_container_stays_held(self):
        """Unreachable is the absence of an answer, not an answer."""
        monitor, mongo, _ = self._monitor(None)

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_probe_that_raises_leaves_it_alone(self):
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [self._held()]

        def inspect(host, res, pid):
            raise RuntimeError("tunnel closed")

        monitor = build_monitor(mongo, inspect_run=inspect)

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_the_resource_pid_is_used_when_the_hold_has_none(self):
        held = self._held()
        held["held_for"]["remote_pid"] = None
        held["remote_pid"] = 9001
        monitor, mongo, asked = self._monitor(
            RunState(alive=False, finished=True, exit_code=0), held=held)

        monitor.resolve_held_workers()

        assert asked == [9001]

    def test_capacity_is_signalled_when_one_comes_back(self):
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [self._held()]
        mongo.resource_repo.clear_held_for.return_value = True
        woken: list = []
        monitor = build_monitor(
            mongo,
            inspect_run=lambda h, r, p: RunState(
                alive=False, finished=True, exit_code=0),
            on_capacity=lambda: woken.append(1),
        )

        monitor.resolve_held_workers()

        assert woken == [1]

    def test_without_a_probe_nothing_is_resolved(self):
        """A monitor with no way to ask must not guess."""
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [self._held()]

        assert build_monitor(mongo).resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def _pending_collection(self, simulation=None):
        doc = resource(name="cooja1", status="disabled", enabled=False)
        doc["held_for"] = {
            "kind": "collection_pending", "attempt_id": "A",
            "simulation_id": SIM_ID, "remote_pid": 4242,
            "remote_dir": "/opt/cooja",
            "remote_file": "simlab-unfetched-A.testlog",
        }
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [doc]
        mongo.resource_repo.clear_held_for.return_value = True
        mongo.simulation_repo.get.return_value = simulation
        monitor = build_monitor(
            mongo,
            inspect_run=lambda h, r, p: RunState(
                alive=False, finished=True, exit_code=0, testlog_bytes=0),
        )
        return monitor, mongo

    def test_a_preserved_result_nobody_decided_about_keeps_the_hold(self):
        """The container cannot answer this one.

        The checks above look at `COOJA.testlog`, and a preserved result has
        been copied to a name the cleanup does not know — which is the point
        of copying it. So the container says "nothing alive, nothing left
        behind" and the worker would come back into the pool before anything
        had looked at the result it was holding.

        Found by running the recovery procedure, not by reading the code.
        """
        monitor, mongo = self._pending_collection(simulation={
            "_id": SIM_ID, "status": "Error",
            "unfetched_result": {"remote_file": "simlab-unfetched-A.testlog"},
        })

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_published_recovery_lets_it_go(self):
        monitor, mongo = self._pending_collection(simulation={
            "_id": SIM_ID, "status": "Error",
            "unfetched_result": {"remote_file": "simlab-unfetched-A.testlog"},
            "recovered_result": {"by": "util/recover_result.py"},
        })

        assert monitor.resolve_held_workers() == ["cooja1"]

    def test_an_explicit_discard_lets_it_go_too(self):
        monitor, mongo = self._pending_collection(simulation={
            "_id": SIM_ID, "status": "Error",
            "unfetched_result": {
                "remote_file": "simlab-unfetched-A.testlog",
                "discarded": {"reason": "the testlog was truncated"},
            },
        })

        assert monitor.resolve_held_workers() == ["cooja1"]

    def test_a_deleted_simulation_does_not_hold_it_for_ever(self):
        monitor, mongo = self._pending_collection(simulation=None)

        assert monitor.resolve_held_workers() == ["cooja1"]

    def test_a_termination_hold_is_not_affected(self):
        """Only a pending *collection* waits on a decision. An unconfirmed
        termination is answered by the container."""
        monitor, mongo, _ = self._monitor(
            RunState(alive=False, finished=True, exit_code=0, testlog_bytes=0))

        assert monitor.resolve_held_workers() == ["cooja1"]


class TestALateResultOnAHeldWorker:
    """The bytes a held worker kept may be its own attempt's late result.

    A ``termination_unknown`` hold is made when a run had to be stopped and the
    stop was not confirmed — its timeout, reached while the host was silent,
    is the usual one — and the simulation is failed with it. The run, being
    detached, may finish anyway. Its testlog used to keep the worker held until
    a person decided about it; now, when the run directory still names the
    held attempt, it is collected, kept on the failed simulation, and the hold
    goes.
    """

    def _monitor(self, state, *, kind="termination_unknown", kept=True,
                 simulation_exists=True):
        doc = resource(name="cooja1", status="disabled", enabled=False)
        doc["held_for"] = {
            "kind": kind, "attempt_id": "A", "simulation_id": SIM_ID,
            "remote_pid": 4242, "remote_dir": "/opt/cooja",
        }
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [doc]
        mongo.resource_repo.clear_held_for.return_value = True
        mongo.simulation_repo.get.return_value = (
            {"_id": SIM_ID, "status": "Error"} if simulation_exists else None)
        calls: list = []

        def collect(host, res, record, seen):
            calls.append((res["name"], record["attempt_id"], seen))
            if isinstance(kept, Exception):
                raise kept
            return kept

        monitor = build_monitor(
            mongo, inspect_run=lambda h, r, p: state, collect_late=collect)
        return monitor, mongo, calls

    @staticmethod
    def _left(**over) -> RunState:
        base = dict(alive=False, finished=True, exit_code=0,
                    testlog_bytes=10_679_963, attempt="A")
        base.update(over)
        return RunState(**base)

    def test_its_late_result_is_kept_and_the_hold_goes(self):
        state = self._left()
        monitor, mongo, calls = self._monitor(state)

        assert monitor.resolve_held_workers() == ["cooja1"]

        assert calls == [("cooja1", "A", state)]
        mongo.resource_repo.clear_held_for.assert_called_once()
        assert mongo.resource_repo.clear_held_for.call_args.kwargs == {
            "expect_attempt_id": "A"}

    def test_a_result_that_was_not_kept_keeps_the_hold(self):
        monitor, mongo, calls = self._monitor(self._left(), kept=False)

        assert monitor.resolve_held_workers() == []
        assert len(calls) == 1
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_collector_that_raises_keeps_the_hold(self):
        monitor, mongo, _ = self._monitor(
            self._left(), kept=RuntimeError("tunnel closed"))

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_directory_that_names_nobody_is_not_collected(self):
        """Written before the tag existed: whose testlog it is cannot be said."""
        monitor, mongo, calls = self._monitor(self._left(attempt=None))

        assert monitor.resolve_held_workers() == []
        assert calls == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_another_attempts_testlog_is_not_collected(self):
        monitor, mongo, calls = self._monitor(self._left(attempt="B"))

        assert monitor.resolve_held_workers() == []
        assert calls == []
        mongo.resource_repo.clear_held_for.assert_not_called()

    def test_a_pending_collection_is_left_to_a_person(self):
        """Its result was never decided against; what it is worth is a
        person's call (``util/recover_result.py``)."""
        monitor, mongo, calls = self._monitor(
            self._left(), kind="collection_pending")

        assert monitor.resolve_held_workers() == []
        assert calls == []

    def test_a_live_run_is_left_to_finish(self):
        monitor, mongo, calls = self._monitor(self._left(alive=True))

        assert monitor.resolve_held_workers() == []
        assert calls == []

    def test_a_deleted_simulation_needs_no_collection(self):
        monitor, mongo, calls = self._monitor(
            self._left(), simulation_exists=False)

        assert monitor.resolve_held_workers() == ["cooja1"]
        assert calls == []

    def test_without_a_collector_the_bytes_still_hold_it(self):
        doc = resource(name="cooja1", status="disabled", enabled=False)
        doc["held_for"] = {"kind": "termination_unknown", "attempt_id": "A",
                           "simulation_id": SIM_ID, "remote_pid": 4242}
        mongo = fake_mongo()
        mongo.resource_repo.find_held.return_value = [doc]
        mongo.simulation_repo.get.return_value = {"_id": SIM_ID, "status": "Error"}
        monitor = build_monitor(mongo, inspect_run=lambda h, r, p: self._left())

        assert monitor.resolve_held_workers() == []
        mongo.resource_repo.clear_held_for.assert_not_called()


# ── The master-node's own DNS ────────────────────────────────────────────────

import socket  # noqa: E402 - grouped with the tests that need it
import threading  # noqa: E402

from lib.dns_watch import ResolverWatch  # noqa: E402
from lib.transport.resolve import (  # noqa: E402
    HostResolver,
    NameResolutionFailed,
    Resolution,
)

NAMED = {**REMOTE, "_id": ObjectId("507f1f77bcf86cd799430013"), "name": "vm1",
         "status": "online", "consecutive_failures": 0,
         "access": {"address": "andromeda.example", "port": 2201,
                    "username": "simlab", "host_key_fingerprint": "SHA256:pin"}}
LAB = {**NAMED, "_id": ObjectId("507f1f77bcf86cd799430014"), "name": "lab",
       "access": {**NAMED["access"], "address": "lab.example", "port": 22}}

DNS_DOWN = NameResolutionFailed(
    "andromeda.example", resolver_fault=True,
    reason="Temporary failure in name resolution")


def resolver_where(down=(), missing=()) -> HostResolver:
    """A resolver over a fake ``getaddrinfo``: no network in these tests."""
    def getaddrinfo(host, port, *_args):
        if host in down or "*" in down:
            raise socket.gaierror(socket.EAI_AGAIN, "Temporary failure in name resolution")
        if host in missing:
            raise socket.gaierror(socket.EAI_NONAME, "Name or service not known")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", port))]
    return HostResolver(getaddrinfo=getaddrinfo)


def raising(error):
    return lambda host, res: (_ for _ in ()).throw(error)


def dns_monitor(mongo, resolver, *, pool=None, probe=None, **kwargs) -> HealthMonitor:
    return HealthMonitor(
        mongo, jumps=pool or FakePool(), discover=lambda m, h: None,
        probe=probe or (lambda h, r: READY), resolver=resolver,
        resolver_watch=kwargs.pop("resolver_watch", None) or ResolverWatch(resolver),
        **kwargs)


class TestMasterSideDns:
    def test_a_dead_resolver_is_not_counted_against_the_host(self):
        """The deployment failure: every host reached by name went offline
        at once, for a fault on the master-node."""
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])
        monitor = dns_monitor(mongo, resolver_where(down=("*",)),
                              pool=FakePool(error=DNS_DOWN), probe=raising(DNS_DOWN))

        [result] = monitor.cycle()

        mongo.host_repo.mark_check_result.assert_not_called()
        host_id, message = mongo.host_repo.mark_check_inconclusive.call_args.args
        assert host_id == NAMED["_id"]
        assert message.startswith("not measured") and "master-node" in message
        assert result.status == EnumHostStatus.ONLINE

    def test_its_workers_still_leave_the_pool(self):
        # True — this master-node cannot use them now — and it keeps a
        # placement off a worker nothing can connect to.
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])
        monitor = dns_monitor(mongo, resolver_where(down=("*",)),
                              pool=FakePool(error=DNS_DOWN), probe=raising(DNS_DOWN))

        monitor.cycle()

        mongo.resource_repo.mark_offline.assert_called_once()

    def test_one_name_failing_while_others_resolve_is_counted(self):
        resolver = resolver_where(down=("andromeda.example",))
        watch = ResolverWatch(resolver)
        watch.observe([NAMED, LAB])
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])
        monitor = dns_monitor(mongo, resolver, resolver_watch=watch,
                              pool=FakePool(error=DNS_DOWN), probe=raising(DNS_DOWN))

        monitor.check_host(NAMED)

        mongo.host_repo.mark_check_inconclusive.assert_not_called()
        assert mongo.host_repo.mark_check_result.call_args.kwargs["reset_failures"] is False

    def test_a_name_that_does_not_exist_is_the_hosts_problem(self):
        missing = NameResolutionFailed(
            "andromeda.example", resolver_fault=False, reason="Name or service not known")
        resolver = resolver_where(missing=("andromeda.example",))
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])
        monitor = dns_monitor(mongo, resolver, pool=FakePool(error=missing),
                              probe=raising(missing))

        monitor.cycle()

        mongo.host_repo.mark_check_inconclusive.assert_not_called()
        mongo.host_repo.mark_check_result.assert_called_once()

    def test_a_host_reached_on_its_last_address_says_so(self):
        class CachedPool(FakePool):
            def resolution(self, host):
                return Resolution("andromeda.example", ("10.0.0.7",), "cache",
                                  dns_error=DNS_DOWN)

        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])
        monitor = dns_monitor(mongo, resolver_where(down=("*",)), pool=CachedPool())

        monitor.cycle()

        kwargs = mongo.host_repo.mark_check_result.call_args.kwargs
        assert kwargs["status"] == EnumHostStatus.ONLINE
        assert "last known address 10.0.0.7" in kwargs["message"]


class TestLastKnownAddress:
    def test_a_stored_address_is_taught_to_the_resolver(self):
        """What lets the restart that repairs DNS still reach pinned hosts."""
        stored = {**NAMED, "resolved_address": {"name": "andromeda.example",
                                                "ip": "10.0.0.9"}}
        resolver = resolver_where(down=("*",))
        mongo = fake_mongo(hosts=[stored], resources=[resource()])

        dns_monitor(mongo, resolver).cycle()

        assert resolver.known("andromeda.example") == "10.0.0.9"

    def test_an_address_stored_for_a_previous_name_is_ignored(self):
        stored = {**NAMED, "resolved_address": {"name": "old.example", "ip": "10.0.0.9"}}
        resolver = resolver_where(down=("*",))
        mongo = fake_mongo(hosts=[stored], resources=[resource()])

        dns_monitor(mongo, resolver).cycle()

        assert resolver.known("andromeda.example") is None

    def test_a_fresh_answer_is_stored_on_the_host(self):
        mongo = fake_mongo(hosts=[NAMED])
        monitor = dns_monitor(mongo, resolver_where())

        monitor._remember_address(
            NAMED, Resolution("andromeda.example", ("10.0.0.3",), "dns"), "10.0.0.3")

        mongo.host_repo.record_resolved_address.assert_called_once_with(
            NAMED["_id"], "andromeda.example", "10.0.0.3")

    def test_the_fallback_itself_is_not_stored_again(self):
        mongo = fake_mongo(hosts=[NAMED])
        monitor = dns_monitor(mongo, resolver_where())

        monitor._remember_address(
            NAMED, Resolution("andromeda.example", ("10.0.0.3",), "cache"), "10.0.0.3")

        mongo.host_repo.record_resolved_address.assert_not_called()


class TestHeartbeat:
    def test_every_cycle_writes_one_with_the_resolvers_state(self):
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])

        dns_monitor(mongo, resolver_where(down=("*",))).cycle()

        kwargs = mongo.master_repo.heartbeat.call_args.kwargs
        assert kwargs["resolver"]["ok"] is False
        assert kwargs["resolver"]["names"] == ["andromeda.example"]
        assert kwargs["cycle_sec"] >= 0

    def test_a_working_resolver_is_reported_as_such(self):
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])

        dns_monitor(mongo, resolver_where()).cycle()

        assert mongo.master_repo.heartbeat.call_args.kwargs["resolver"]["ok"] is True


class TestSelfRestart:
    def _monitor(self, *, occupied=(), record_fails=False):
        resolver = resolver_where(down=("*",))
        watch = ResolverWatch(resolver, self_restart=True, restart_after_sec=0)
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])
        mongo.master_repo.get.return_value = {}
        mongo.resource_repo.find_occupied.return_value = list(occupied)
        if record_fails:
            mongo.master_repo.record_restart.side_effect = RuntimeError("db down")
        request = MagicMock()
        monitor = dns_monitor(mongo, resolver, resolver_watch=watch,
                              pool=FakePool(error=DNS_DOWN), probe=raising(DNS_DOWN),
                              request_restart=request)
        return monitor, mongo, request

    def test_a_dead_resolver_on_an_idle_pool_asks_for_a_restart(self):
        monitor, mongo, request = self._monitor()

        monitor.cycle()

        mongo.master_repo.record_restart.assert_called_once()
        request.assert_called_once()
        assert "DNS" in request.call_args.args[0]

    def test_not_while_a_simulation_is_placed(self):
        monitor, mongo, request = self._monitor(occupied=[resource(status="busy")])

        monitor.cycle()

        request.assert_not_called()
        waiting = mongo.master_repo.heartbeat.call_args.kwargs["resolver"]["restart_waiting"]
        assert "no simulation is placed" in waiting

    def test_not_when_the_restart_cannot_be_recorded(self):
        # The record is the loop guard; restarting without it could loop.
        monitor, mongo, request = self._monitor(record_fails=True)

        monitor.cycle()

        request.assert_not_called()

    def test_not_without_a_way_to_restart(self):
        resolver = resolver_where(down=("*",))
        watch = ResolverWatch(resolver, self_restart=True, restart_after_sec=0)
        mongo = fake_mongo(hosts=[NAMED], resources=[resource()])

        dns_monitor(mongo, resolver, resolver_watch=watch).cycle()

        mongo.master_repo.record_restart.assert_not_called()


# ── Backoff ──────────────────────────────────────────────────────────────────

class TestBackoff:
    def _failing(self, host, **kwargs):
        mongo = fake_mongo(hosts=[host], resources=[resource()])
        build_monitor(mongo, probe=raising(TransportUnreachable("no route")),
                      interval_sec=30, failure_threshold=3, **kwargs).check_host(host)
        return mongo.host_repo.mark_check_result.call_args.kwargs

    @staticmethod
    def _delay(kwargs) -> float:
        return (kwargs["backoff_until"] - utc_now()).total_seconds()

    def test_none_before_the_host_is_offline(self):
        # The hysteresis that takes a host offline is not slowed down.
        kwargs = self._failing({**REMOTE, "status": "online", "consecutive_failures": 0})

        assert kwargs["backoff_until"] is None

    def test_the_normal_pace_when_it_goes_offline(self):
        kwargs = self._failing({**REMOTE, "consecutive_failures": 2})

        assert 25 < self._delay(kwargs) <= 30
        assert "next check in" not in kwargs["message"]

    def test_it_doubles_with_each_failure_after_that(self):
        kwargs = self._failing({**REMOTE, "consecutive_failures": 4})

        assert 115 < self._delay(kwargs) <= 120
        assert "next check in 120 s" in kwargs["message"]

    def test_it_is_capped(self):
        kwargs = self._failing({**REMOTE, "consecutive_failures": 40}, backoff_cap_sec=600)

        assert 595 < self._delay(kwargs) <= 600

    def test_a_local_host_never_backs_off(self):
        # No connect timeout to save, and its containers coming up should be
        # noticed at once.
        kwargs = self._failing({**HOST, "consecutive_failures": 10})

        assert kwargs["backoff_until"] is None

    def test_a_success_clears_it(self):
        mongo = fake_mongo(hosts=[REMOTE], resources=[resource()])
        host = {**REMOTE, "consecutive_failures": 9,
                "backoff_until": utc_now() - timedelta(seconds=1)}

        build_monitor(mongo).check_host(host)

        kwargs = mongo.host_repo.mark_check_result.call_args.kwargs
        assert kwargs["reset_failures"] is True and kwargs["backoff_until"] is None

    def test_a_host_backing_off_is_skipped_and_nothing_is_written(self):
        waiting = {**REMOTE, "consecutive_failures": 6,
                   "backoff_until": utc_now() + timedelta(minutes=5)}
        mongo = fake_mongo(hosts=[waiting], resources=[resource()])
        probe = MagicMock(return_value=READY)

        [result] = build_monitor(mongo, probe=probe).cycle()

        probe.assert_not_called()
        mongo.host_repo.mark_check_result.assert_not_called()
        assert "not checked" in result.message

    def test_its_time_come_it_is_checked(self):
        due = {**REMOTE, "consecutive_failures": 6,
               "backoff_until": utc_now() - timedelta(seconds=1)}
        mongo = fake_mongo(hosts=[due], resources=[resource()])
        probe = MagicMock(return_value=READY)

        build_monitor(mongo, probe=probe).cycle()

        probe.assert_called_once()

    def test_a_forced_cycle_ignores_it(self):
        # The first cycle of a process measures everything.
        waiting = {**REMOTE, "consecutive_failures": 6,
                   "backoff_until": utc_now() + timedelta(minutes=5)}
        mongo = fake_mongo(hosts=[waiting], resources=[resource()])
        probe = MagicMock(return_value=READY)

        build_monitor(mongo, probe=probe).cycle(force=True)

        probe.assert_called_once()

    def test_an_operators_check_ignores_it(self):
        waiting = {**REMOTE, "consecutive_failures": 6,
                   "backoff_until": utc_now() + timedelta(minutes=5),
                   "check_requested_at": utc_now()}
        mongo = fake_mongo(hosts=[waiting], resources=[resource()])
        mongo.host_repo.get.side_effect = lambda _id: waiting
        probe = MagicMock(return_value=READY)

        build_monitor(mongo, probe=probe).cycle()

        # Served from the request, then skipped by the cycle: once, not zero.
        probe.assert_called_once()


# ── Hosts in parallel ────────────────────────────────────────────────────────

class TestConcurrentHosts:
    HOSTS = [{**REMOTE, "_id": ObjectId(), "name": f"vm{i}"} for i in range(1, 4)]

    def test_hosts_are_checked_at_the_same_time(self):
        """Serially, each slow host delayed every host after it and all the
        housekeeping: a cycle with eight hosts down took almost four minutes."""
        barrier = threading.Barrier(len(self.HOSTS), timeout=5)

        def probe(host, res):
            barrier.wait()          # only passes if every host is in flight
            return READY

        mongo = fake_mongo(hosts=self.HOSTS, resources=[resource()])

        results = build_monitor(mongo, probe=probe).cycle()

        assert [r.host_name for r in results] == ["vm1", "vm2", "vm3"]
        assert all(r.status == EnumHostStatus.ONLINE for r in results)

    def test_the_parallelism_is_bounded(self):
        lock = threading.Lock()
        active = {"now": 0, "max": 0}

        def probe(host, res):
            with lock:
                active["now"] += 1
                active["max"] = max(active["max"], active["now"])
            threading.Event().wait(0.05)
            with lock:
                active["now"] -= 1
            return READY

        mongo = fake_mongo(hosts=self.HOSTS, resources=[resource()])

        build_monitor(mongo, probe=probe, max_parallel_hosts=1).cycle()

        assert active["max"] == 1

    def test_one_host_blowing_up_does_not_stop_the_others(self):
        def probe(host, res):
            if host["name"] == "vm2":
                raise RuntimeError("unexpected")
            return READY

        mongo = fake_mongo(hosts=self.HOSTS, resources=[resource()])

        results = build_monitor(mongo, probe=probe).cycle()

        assert [r.status for r in results] == [
            EnumHostStatus.ONLINE, EnumHostStatus.OFFLINE, EnumHostStatus.ONLINE]
