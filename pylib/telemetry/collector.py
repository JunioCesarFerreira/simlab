"""Collection pipeline: Prometheus → normalized samples → summary + artifact.

``collect_and_store`` is the single entry point used by the watcher. It is
idempotent per run: the first caller claims the ``runtime_metrics`` block of
the run whose window it collects (status "collecting"); concurrent or repeated
invocations are no-ops. Every write goes where that claim is — the current
run, or the archived one in ``runs`` if the experiment was run again meanwhile.
"""
import hashlib
import logging
import math
import os
from dataclasses import dataclass, asdict
from datetime import datetime

from pylib.service_settings import env_to_bool
from pylib.telemetry.artifact import ARTIFACT_SCHEMA_VERSION, serialize_samples
from pylib.telemetry.prometheus import PrometheusClient
from pylib.timeutil import utc_now

logger = logging.getLogger(__name__)

# cAdvisor series for the SimLab stack. ``name!=""`` drops the synthetic
# cgroup-hierarchy rows cAdvisor also exports; the simlab.group docker label
# keeps the scope to the containers doing experiment work.
DEFAULT_CONTAINER_FILTER = (
    'container_label_simlab_group=~"simulation|backend",name!=""'
)

STATUS_COLLECTING = "collecting"
STATUS_COMPLETED = "completed"
STATUS_NO_DATA = "no_data"
STATUS_FAILED = "failed"
STATUS_UNAVAILABLE = "unavailable"


def default_prometheus_url() -> str:
    """Resolve the Prometheus base URL for this process.

    PROMETHEUS_URL always wins; otherwise the compose service name only makes
    sense inside the Docker network (IS_DOCKER), and a local run (mo-engine
    started on the host) must target the port published by the monitoring
    stack on localhost.
    """
    url = os.getenv("PROMETHEUS_URL")
    if url:
        return url
    if env_to_bool(os.getenv("IS_DOCKER"), False):
        return "http://prometheus:9090"
    return "http://localhost:9090"


@dataclass(frozen=True)
class MetricSpec:
    metric: str   # SimLab metric name stored in the artifact
    query: str    # PromQL query (range)
    unit: str     # unit of the resulting values
    scope: str    # "aggregate" | "container"


def default_metric_specs(container_filter: str = DEFAULT_CONTAINER_FILTER) -> list[MetricSpec]:
    cpu = f"container_cpu_usage_seconds_total{{{container_filter}}}"
    mem = f"container_memory_usage_bytes{{{container_filter}}}"
    return [
        # Whole-stack aggregates: these feed the summary statistics.
        MetricSpec("cpu_percent", f"sum(rate({cpu}[1m])) * 100", "percent", "aggregate"),
        MetricSpec("memory_bytes", f"sum({mem})", "bytes", "aggregate"),
        # Per-container series: preserved for detailed charts / later analysis.
        MetricSpec("cpu_percent", f"sum by (name) (rate({cpu}[1m])) * 100", "percent", "container"),
        MetricSpec("memory_bytes", f"sum by (name) ({mem})", "bytes", "container"),
    ]


def collect_samples(
    client: PrometheusClient,
    specs: list[MetricSpec],
    start: datetime,
    end: datetime,
    step: str = "15s",
) -> list[dict]:
    """Query every spec over [start, end] and normalize to flat sample rows."""
    samples: list[dict] = []
    for spec in specs:
        for series in client.query_range(spec.query, start, end, step):
            labels = dict(series.get("metric") or {})
            for ts, raw in series.get("values") or []:
                try:
                    value = float(raw)
                except (TypeError, ValueError):
                    continue  # unparsable samples are skipped; "NaN" parses and is kept
                samples.append({
                    "timestamp": float(ts),
                    "metric": spec.metric,
                    "value": value,
                    "unit": spec.unit,
                    "scope": spec.scope,
                    "labels": labels,
                })
    samples.sort(key=lambda s: (s["metric"], s["scope"], s["timestamp"]))
    return samples


def _stats(values: list[float]) -> tuple[float, float]:
    return sum(values) / len(values), max(values)


def _finite(values: list[float]) -> tuple[list[float], int]:
    """The finite values, and how many were not. Prometheus answers "NaN" for
    a window with no data; it stays in the raw artifact, not in an average."""
    kept = [v for v in values if math.isfinite(v)]
    return kept, len(values) - len(kept)


def summarize_samples(
    samples: list[dict],
    started_at: datetime,
    finished_at: datetime,
) -> dict:
    """Aggregate statistics over ALL samples of the aggregate-scope series.

    New metrics can be summarized later by adding keys next to ``cpu`` and
    ``memory`` without breaking existing documents.
    """
    summary: dict = {
        "duration_seconds": max((finished_at - started_at).total_seconds(), 0.0),
    }
    cpu, cpu_dropped = _finite([s["value"] for s in samples
                                if s["metric"] == "cpu_percent" and s["scope"] == "aggregate"])
    mem, mem_dropped = _finite([s["value"] for s in samples
                                if s["metric"] == "memory_bytes" and s["scope"] == "aggregate"])
    if cpu_dropped or mem_dropped:
        summary["non_finite_samples"] = cpu_dropped + mem_dropped
    if cpu:
        avg, peak = _stats(cpu)
        summary["cpu"] = {"average_percent": avg, "maximum_percent": peak}
    if mem:
        avg, peak = _stats(mem)
        summary["memory"] = {"average_bytes": avg, "maximum_bytes": peak}
    return summary


def collect_and_store(
    mongo,
    experiment_id: str,
    started_at: datetime,
    finished_at: datetime,
    prometheus_url: str | None = None,
    step: str | None = None,
    specs: list[MetricSpec] | None = None,
    container_filter: str | None = None,
    force: bool = False,
    retry: bool = False,
) -> str:
    """Collect telemetry for one finished experiment and persist it.

    Returns the final ``runtime_metrics.status`` ("completed", "no_data",
    "failed", "unavailable"), or "skipped" when another collector already owns
    the block.

    Unlike earlier versions, an ``unavailable`` result (Prometheus unreachable)
    is now *persisted* on the experiment so the front-end can surface the
    situation and offer a manual retry; the block stays eligible for the
    backfill sweep, which reprocesses ``unavailable``/``failed`` states.

    ``force=True`` performs a manual (re)collection: it overwrites any existing
    block instead of claiming it, so an operator can retry a failed/empty run —
    optionally over a corrected ``[started_at, finished_at]`` window.

    ``retry=True`` is the sweep's second pass at an ``unavailable`` or
    ``failed`` block: claimed like a first collection — by window, so it can
    only land on the run that window belongs to — but over a retryable block
    instead of a missing one.
    """
    prometheus_url = prometheus_url or default_prometheus_url()
    step = step or os.getenv("TELEMETRY_QUERY_STEP", "15s")
    container_filter = container_filter or os.getenv(
        "TELEMETRY_CONTAINER_FILTER", DEFAULT_CONTAINER_FILTER
    )
    specs = specs or default_metric_specs(container_filter)

    client = PrometheusClient(prometheus_url)

    if force:
        # Manual retry: take ownership by overwriting whatever block exists.
        claim_id = mongo.experiment_repo.force_runtime_metrics_claim(
            experiment_id, started_at, finished_at)
    else:
        claim_id = mongo.experiment_repo.claim_runtime_metrics_collection(
            experiment_id, started_at, finished_at, retry=retry)
        if not claim_id:
            logger.info("[telemetry] runtime metrics already handled for %s", experiment_id)
            return "skipped"

    def store(block: dict) -> None:
        # Where the claim is: if the experiment was run again while this
        # collected, the window — and this block — belong to the archived run.
        mongo.experiment_repo.set_runtime_metrics(
            experiment_id, block, claim_id=claim_id)

    base = {
        "status": STATUS_COLLECTING,
        "started_at": started_at,
        "finished_at": finished_at,
        "collection": {
            "source": "prometheus",
            "prometheus_url": prometheus_url,
            "query_step": step,
            "container_filter": container_filter,
            "metrics": [asdict(s) for s in specs],
        },
    }

    if not client.is_available():
        # Persist the unreachable state (instead of silently dropping it) so the
        # experiment page shows an explicit warning and a manual-retry shortcut.
        # The block remains eligible for the periodic backfill sweep.
        block = {**base, "status": STATUS_UNAVAILABLE,
                 "collection_finished_at": utc_now(),
                 "error": f"Prometheus unreachable at {prometheus_url}"}
        store(block)
        logger.warning(
            "[telemetry] Prometheus unreachable at %s — marked runtime metrics "
            "'unavailable' for experiment %s (start the monitoring stack, set "
            "PROMETHEUS_URL, or retry manually from the experiment page)",
            prometheus_url, experiment_id,
        )
        return STATUS_UNAVAILABLE

    try:
        samples = collect_samples(client, specs, started_at, finished_at, step)
        summary = summarize_samples(samples, started_at, finished_at)
        base["collection"]["sample_count"] = len(samples)

        if not samples:
            block = {**base, "status": STATUS_NO_DATA,
                     "collection_finished_at": utc_now(), "summary": summary}
            store(block)
            logger.warning(
                "[telemetry] no Prometheus samples for experiment %s over [%s, %s] "
                "with filter {%s} — check that cAdvisor is up and the SimLab "
                "containers carry the simlab.group label",
                experiment_id, started_at, finished_at, container_filter,
            )
            return STATUS_NO_DATA

        payload = serialize_samples(samples)
        file_id = mongo.fs_handler.upload_bytes(
            payload.data, f"runtime-metrics-{experiment_id}-{payload.filename}"
        )
        block = {
            **base,
            "status": STATUS_COMPLETED,
            "collection_finished_at": utc_now(),
            "artifact": {
                "storage": "gridfs",
                "file_id": file_id,
                "filename": payload.filename,
                "content_type": payload.content_type,
                "compression": payload.compression,
                "size_bytes": len(payload.data),
                "sha256": hashlib.sha256(payload.data).hexdigest(),
                "schema_version": ARTIFACT_SCHEMA_VERSION,
            },
            "summary": summary,
        }
        store(block)
        logger.info(
            "[telemetry] stored %d samples (%d bytes, %s) for experiment %s",
            len(samples), len(payload.data), payload.filename, experiment_id,
        )
        return STATUS_COMPLETED
    except Exception as e:
        logger.exception("[telemetry] collection failed for experiment %s", experiment_id)
        store({
            **base,
            "status": STATUS_FAILED,
            "collection_finished_at": utc_now(),
            "error": str(e),
        })
        return STATUS_FAILED
