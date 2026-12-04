"""Tests for the runtime-metrics endpoints (summary embedding + series)."""
from datetime import datetime

from bson import ObjectId

from pylib.telemetry.artifact import serialize_samples
from tests.conftest import EXP_ID, FILE_ID, sample_experiment

BASE = "/api/v1/experiments"

_STARTED = datetime(2026, 7, 1, 12, 0, 0)
_FINISHED = datetime(2026, 7, 1, 12, 30, 0)


def _samples(n_per_series: int = 4) -> list[dict]:
    out = []
    for i in range(n_per_series):
        ts = _STARTED.timestamp() + 15 * i
        out.append({"timestamp": ts, "metric": "cpu_percent", "value": 10.0 + i,
                    "unit": "percent", "scope": "aggregate", "labels": {}})
        out.append({"timestamp": ts, "metric": "memory_bytes", "value": 1000.0 * (i + 1),
                    "unit": "bytes", "scope": "container", "labels": {"name": "cooja1"}})
    return out


def _artifact_bytes(n_per_series: int = 4) -> tuple[bytes, str]:
    payload = serialize_samples(_samples(n_per_series), prefer_parquet=False)
    return payload.data, payload.content_type


def _experiment_with_metrics(n_per_series: int = 4) -> tuple[dict, bytes]:
    data, content_type = _artifact_bytes(n_per_series)
    doc = sample_experiment()
    doc["runtime_metrics"] = {
        "status": "completed",
        "started_at": _STARTED,
        "finished_at": _FINISHED,
        "collection_finished_at": _FINISHED,
        "collection": {"source": "prometheus", "query_step": "15s"},
        "artifact": {
            "storage": "gridfs",
            "file_id": ObjectId(FILE_ID),
            "filename": "runtime-metrics.csv.gz",
            "content_type": content_type,
            "compression": "gzip",
            "size_bytes": len(data),
            "sha256": "deadbeef",
            "schema_version": 1,
        },
        "summary": {
            "duration_seconds": 1800.0,
            "cpu": {"average_percent": 11.5, "maximum_percent": 13.0},
            "memory": {"average_bytes": 2500.0, "maximum_bytes": 4000.0},
        },
    }
    return doc, data


# ── summary embedded in GET /experiments/{id} ─────────────────────────────────
class TestExperimentSummaryEmbedding:
    def test_returns_summary_and_stringified_file_id(self, client, mock_factory):
        doc, _ = _experiment_with_metrics()
        mock_factory.experiment_repo.get.return_value = doc

        resp = client.get(f"{BASE}/{EXP_ID}")

        assert resp.status_code == 200
        rm = resp.json()["runtime_metrics"]
        assert rm["status"] == "completed"
        assert rm["summary"]["cpu"]["maximum_percent"] == 13.0
        assert rm["summary"]["memory"]["average_bytes"] == 2500.0
        assert rm["summary"]["duration_seconds"] == 1800.0
        assert rm["artifact"]["file_id"] == FILE_ID
        # heavy internals must never be embedded
        assert "collection" not in rm

    def test_absent_block_maps_to_null(self, client, mock_factory):
        mock_factory.experiment_repo.get.return_value = sample_experiment()

        resp = client.get(f"{BASE}/{EXP_ID}")

        assert resp.status_code == 200
        assert resp.json()["runtime_metrics"] is None


# ── GET /experiments/{id}/runtime-metrics ─────────────────────────────────────
class TestRuntimeMetricsSeries:
    def test_reconstructs_series_from_artifact(self, client, mock_factory):
        doc, data = _experiment_with_metrics()
        mock_factory.experiment_repo.get.return_value = doc
        mock_factory.fs_handler.read_file_content.return_value = data

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["downsampled"] is False
        assert body["total_samples"] == 8
        assert len(body["series"]) == 2

        by_metric = {s["metric"]: s for s in body["series"]}
        cpu = by_metric["cpu_percent"]
        assert cpu["scope"] == "aggregate"
        assert cpu["unit"] == "percent"
        assert cpu["name"] == "aggregate"
        assert [p[1] for p in cpu["points"]] == [10.0, 11.0, 12.0, 13.0]

        mem = by_metric["memory_bytes"]
        assert mem["name"] == "cooja1"
        assert mem["labels"] == {"name": "cooja1"}

        mock_factory.fs_handler.read_file_content.assert_called_once_with(FILE_ID)

    def test_downsamples_to_max_points(self, client, mock_factory):
        doc, data = _experiment_with_metrics(n_per_series=50)
        mock_factory.experiment_repo.get.return_value = doc
        mock_factory.fs_handler.read_file_content.return_value = data

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics?max_points=10")

        assert resp.status_code == 200
        body = resp.json()
        assert body["downsampled"] is True
        for s in body["series"]:
            assert len(s["points"]) <= 10
        # bucket averaging preserves the overall mean of the series
        cpu = next(s for s in body["series"] if s["metric"] == "cpu_percent")
        avg = sum(p[1] for p in cpu["points"]) / len(cpu["points"])
        assert abs(avg - (10.0 + 59.0) / 2) < 1.0

    def test_non_completed_status_returns_empty_series(self, client, mock_factory):
        doc = sample_experiment()
        doc["runtime_metrics"] = {"status": "collecting",
                                  "started_at": _STARTED, "finished_at": None}
        mock_factory.experiment_repo.get.return_value = doc

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "collecting"
        assert body["series"] == []
        mock_factory.fs_handler.read_file_content.assert_not_called()

    def test_missing_block_returns_404(self, client, mock_factory):
        mock_factory.experiment_repo.get.return_value = sample_experiment()

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics")

        assert resp.status_code == 404

    def test_missing_experiment_returns_404(self, client, mock_factory):
        mock_factory.experiment_repo.get.return_value = None

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics")

        assert resp.status_code == 404

    def test_unreadable_artifact_returns_500(self, client, mock_factory):
        doc, _ = _experiment_with_metrics()
        mock_factory.experiment_repo.get.return_value = doc
        mock_factory.fs_handler.read_file_content.side_effect = RuntimeError("gridfs down")

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics")

        assert resp.status_code == 500
        assert "telemetry artifact" in resp.json()["detail"]


# ── POST /experiments/{id}/runtime-metrics/collect (manual retry) ──────────────
class TestManualCollect:
    def _patch_collect(self, monkeypatch, status="completed"):
        """Stub the real Prometheus collection; capture the call arguments."""
        calls: dict = {}

        def fake(factory, experiment_id, started_at, finished_at, force=False):
            calls["args"] = (experiment_id, started_at, finished_at, force)
            return status

        import pylib.telemetry.collector as coll
        monkeypatch.setattr(coll, "collect_and_store", fake)
        return calls

    def _finished_doc(self) -> dict:
        doc = sample_experiment()
        doc["status"] = "Done"
        doc["start_time"] = _STARTED
        doc["end_time"] = _FINISHED
        return doc

    def test_defaults_to_experiment_window_and_forces(self, client, mock_factory, monkeypatch):
        mock_factory.experiment_repo.get.return_value = self._finished_doc()
        mock_factory.experiment_repo.get_runtime_metrics.return_value = {
            "status": "completed", "summary": {"duration_seconds": 1800.0},
        }
        calls = self._patch_collect(monkeypatch, status="completed")

        resp = client.post(f"{BASE}/{EXP_ID}/runtime-metrics/collect")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert body["runtime_metrics"]["status"] == "completed"
        exp_id_arg, start_arg, end_arg, force = calls["args"]
        assert exp_id_arg == EXP_ID
        assert start_arg == _STARTED and end_arg == _FINISHED
        assert force is True

    def test_override_interval_is_passed_through(self, client, mock_factory, monkeypatch):
        mock_factory.experiment_repo.get.return_value = self._finished_doc()
        mock_factory.experiment_repo.get_runtime_metrics.return_value = {
            "status": "no_data", "summary": {},
        }
        calls = self._patch_collect(monkeypatch, status="no_data")

        resp = client.post(
            f"{BASE}/{EXP_ID}/runtime-metrics/collect",
            json={"start": "2026-07-01T10:00:00", "end": "2026-07-01T11:00:00"},
        )

        assert resp.status_code == 200
        _, start_arg, end_arg, _ = calls["args"]
        assert start_arg == datetime(2026, 7, 1, 10, 0, 0)
        assert end_arg == datetime(2026, 7, 1, 11, 0, 0)

    def test_conflict_while_collecting(self, client, mock_factory, monkeypatch):
        doc = self._finished_doc()
        doc["runtime_metrics"] = {"status": "collecting"}
        mock_factory.experiment_repo.get.return_value = doc
        self._patch_collect(monkeypatch)

        resp = client.post(f"{BASE}/{EXP_ID}/runtime-metrics/collect")

        assert resp.status_code == 409

    def test_missing_experiment_returns_404(self, client, mock_factory, monkeypatch):
        mock_factory.experiment_repo.get.return_value = None
        self._patch_collect(monkeypatch)

        resp = client.post(f"{BASE}/{EXP_ID}/runtime-metrics/collect")

        assert resp.status_code == 404

    def test_without_start_time_returns_400(self, client, mock_factory, monkeypatch):
        mock_factory.experiment_repo.get.return_value = sample_experiment()  # start_time None
        self._patch_collect(monkeypatch)

        resp = client.post(f"{BASE}/{EXP_ID}/runtime-metrics/collect")

        assert resp.status_code == 400

    def test_end_before_start_returns_400(self, client, mock_factory, monkeypatch):
        mock_factory.experiment_repo.get.return_value = self._finished_doc()
        self._patch_collect(monkeypatch)

        resp = client.post(
            f"{BASE}/{EXP_ID}/runtime-metrics/collect",
            json={"start": "2026-07-01T12:00:00", "end": "2026-07-01T11:00:00"},
        )

        assert resp.status_code == 400


# ── earlier runs (`runs`) ───────────────────────────────────────────────────
class TestEarlierRuns:
    """Running an experiment again archives the run that finished in ``runs``.

    Its telemetry is the archived run's own, read by number: 1 is the first
    run, and the current one is ``len(runs) + 1``.
    """

    def _rerun_doc(self):
        doc, data = _experiment_with_metrics()
        archived = {
            "number": 1, "status": "Done", "system_message": "first",
            "start_time": _STARTED, "end_time": _FINISHED,
            "archived_at": _FINISHED,
            "runtime_metrics": {**doc.pop("runtime_metrics"), "claim_id": "c1"},
        }
        doc["runs"] = [archived]
        doc["status"] = "Running"
        return doc, data

    def test_the_experiment_carries_its_earlier_runs(self, client, mock_factory):
        doc, _ = self._rerun_doc()
        mock_factory.experiment_repo.get.return_value = doc

        body = client.get(f"{BASE}/{EXP_ID}").json()

        assert body["runtime_metrics"] is None, "the current run has its own"
        (run,) = body["runs"]
        assert run["number"] == 1
        assert run["status"] == "Done"
        assert run["system_message"] == "first"
        assert run["runtime_metrics"]["artifact"]["file_id"] == FILE_ID
        # exposed like the current block: no internals
        assert "claim_id" not in run["runtime_metrics"]
        assert "collection" not in run["runtime_metrics"]

    def test_an_experiment_never_run_again_has_none(self, client, mock_factory):
        mock_factory.experiment_repo.get.return_value = sample_experiment()

        assert client.get(f"{BASE}/{EXP_ID}").json()["runs"] == []

    def test_an_earlier_runs_series_is_read_by_number(self, client, mock_factory):
        doc, data = self._rerun_doc()
        mock_factory.experiment_repo.get.return_value = doc
        mock_factory.fs_handler.read_file_content.return_value = data

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics", params={"run": 1})

        assert resp.status_code == 200
        assert resp.json()["total_samples"] == 8

    def test_the_current_run_by_number_is_the_current_block(self, client, mock_factory):
        doc, _ = self._rerun_doc()
        mock_factory.experiment_repo.get.return_value = doc

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics", params={"run": 2})

        assert resp.status_code == 404
        assert "not available" in resp.json()["detail"]

    def test_a_run_that_does_not_exist_is_404(self, client, mock_factory):
        doc, _ = self._rerun_doc()
        mock_factory.experiment_repo.get.return_value = doc

        resp = client.get(f"{BASE}/{EXP_ID}/runtime-metrics", params={"run": 3})

        assert resp.status_code == 404
        assert "no run 3" in resp.json()["detail"]
