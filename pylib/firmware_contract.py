"""What an experiment may optimise, given the firmware it runs.

An objective is a metric of the experiment's data conversion, and a metric is
a reduction of a column the firmware prints. Nothing in that chain fails when a
link is missing: a column the log lacks becomes a NaN metric, a NaN objective
makes the engine refuse the individual, and the generation runs to the end with
every individual given the worst objectives. These checks refuse such an
experiment before it is created, and again before it starts.

The firmware says what it prints in a manifest, ``simlab-metrics.json``, kept
with its code (docs/markdown/FIRMWARE_MANIFEST.md). A firmware without a valid
manifest cannot be chosen: nothing would say which metrics it can give.

Kept free of the mo-engine and of the REST API, so both can use it. The GUI
mirrors these rules in ``gui/simlab/src/lib/firmwareContract.ts``; both run
the cases in ``pylib/tests/fixtures/firmware_contract_cases.json``.
"""
from __future__ import annotations

import copy
import json
from typing import Any, Mapping, Optional, Sequence

from pylib.metric_kinds import KINDS, RATIO_KINDS

#: The file, in a firmware's source repository, that declares what it prints.
MANIFEST_FILE = "simlab-metrics.json"
MANIFEST_VERSION = 1
#: Keys of ``source_repository_options``, and the values of a manifest's ``mac``.
MAC_PROTOCOLS = ("csma", "tsch")
#: Units of the time column SimLab can read. Every reduction that reads time
#: (``sum_rate``, the DODAG analysis) takes milliseconds.
TIME_UNITS = ("ms",)
#: Columns SimLab itself reads, beyond the metrics. ``hops`` is optional: a
#: firmware without it gets no approximate DODAG depth.
REQUIRED_ROLES = ("node", "time")
OPTIONAL_ROLES = ("hops",)

_MANIFEST_KEYS = {"manifest_version", "contract", "mac", "description", "roles",
                  "time_unit", "columns", "metrics"}
_METRIC_KEYS = {"name", "kind", "column", "denominator", "q", "scale"}


class ManifestError(ValueError):
    """A manifest that does not say, or does not say coherently, what the firmware prints."""


#: The columns of experiments created before the manifests: every firmware
#: SimLab shipped then named them so.
LEGACY_ROOT_COLUMNS = ("node", "root_time_now", "hops")


def root_columns(conversion: Optional[Mapping[str, Any]]) -> tuple[str, str, str]:
    """The node, time and hops columns an experiment's conversion names.

    They come from the firmware's manifest when the experiment is created; a
    conversion stored before that falls back to the names every firmware used.
    """
    conversion = conversion or {}
    node, time, hops = LEGACY_ROOT_COLUMNS
    return (conversion.get("node_col") or node,
            conversion.get("time_col") or time,
            conversion.get("hops_col") or hops)


def _metrics_of(conversion: Optional[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    items = (conversion or {}).get("metrics") or []
    return [m for m in items if isinstance(m, Mapping)]


def is_synthetic(parameters: Optional[Mapping[str, Any]]) -> bool:
    """A synthetic run writes its objectives by name and reads no log."""
    synthetic = ((parameters or {}).get("simulation") or {}).get("synthetic")
    return isinstance(synthetic, Mapping) and bool(synthetic.get("enabled"))


def objective_problems(
    objectives: Sequence[Any],
    conversion: Optional[Mapping[str, Any]],
    field: str = "parameters.objectives",
) -> list[str]:
    """Objectives that name no metric of the data conversion.

    Such an objective is NaN in every simulation, so it is refused rather than
    discovered after a generation.
    """
    produced = {m.get("name") for m in _metrics_of(conversion)}
    problems: list[str] = []
    for index, objective in enumerate(objectives or []):
        name = objective.get("metric_name") if isinstance(objective, Mapping) else None
        if not isinstance(name, str) or not name:
            problems.append(f"{field}[{index}].metric_name is required")
        elif name not in produced:
            problems.append(
                f"{field}[{index}]: no metric '{name}' in data_conversion_config")
    return problems


# ── The manifest ─────────────────────────────────────────────────────────────

def _is_name(value: Any) -> bool:
    return isinstance(value, str) and value.strip() == value and bool(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def metric_columns(item: Mapping[str, Any]) -> list[str]:
    """The columns a metric reads: its column and, for a ratio, the denominator."""
    columns = [item.get("column")]
    if item.get("kind") in RATIO_KINDS:
        columns.append(item.get("denominator"))
    return [c for c in columns if c]


def _metric_problems(item: Any, columns: Optional[set[str]], at: str) -> list[str]:
    # ``columns`` is None when the manifest's own list is unusable: membership
    # is then not checked, which would only repeat that one problem.
    if not isinstance(item, Mapping):
        return [f"{at} must be an object"]
    problems = [f"{at}: unknown key '{k}'" for k in sorted(set(item) - _METRIC_KEYS)]
    if not _is_name(item.get("name")):
        problems.append(f"{at}.name must be a non-empty name")
    kind = item.get("kind")
    if kind not in KINDS:
        problems.append(f"{at}.kind '{kind}' is not a kind the evaluator knows")
    if not _is_name(item.get("column")):
        problems.append(f"{at}.column must be a non-empty name")
    elif columns is not None and item["column"] not in columns:
        problems.append(f"{at}.column '{item['column']}' is not in columns")
    if kind in RATIO_KINDS:
        denominator = item.get("denominator")
        if not _is_name(denominator):
            problems.append(f"{at}: a {kind} needs a denominator column")
        elif columns is not None and denominator not in columns:
            problems.append(f"{at}.denominator '{denominator}' is not in columns")
    if "q" in item and not (_is_number(item["q"]) and 0 < item["q"] <= 1):
        problems.append(f"{at}.q must be a number in (0, 1]")
    if "scale" in item and not _is_number(item["scale"]):
        problems.append(f"{at}.scale must be a number")
    return problems


def manifest_problems(manifest: Any) -> list[str]:
    """Everything wrong with a manifest, each naming its field; empty when valid."""
    if not isinstance(manifest, Mapping):
        return ["the manifest must be a JSON object"]
    problems = [f"unknown key '{k}'" for k in sorted(set(manifest) - _MANIFEST_KEYS)]
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        problems.append(f"manifest_version must be {MANIFEST_VERSION}")
    if not _is_name(manifest.get("contract")):
        problems.append("contract must be a non-empty name")
    if manifest.get("mac") not in MAC_PROTOCOLS:
        problems.append(f"mac must be one of {', '.join(MAC_PROTOCOLS)}")
    if "description" in manifest and not isinstance(manifest["description"], str):
        problems.append("description must be text")
    if manifest.get("time_unit") not in TIME_UNITS:
        problems.append(f"time_unit must be one of {', '.join(TIME_UNITS)}")

    raw_columns = manifest.get("columns")
    if not isinstance(raw_columns, list) or not raw_columns or not all(map(_is_name, raw_columns)):
        problems.append("columns must be a non-empty list of names")
        columns: Optional[set[str]] = None
    else:
        columns = set(raw_columns)
        if len(columns) != len(raw_columns):
            problems.append("columns names a column twice")

    roles = manifest.get("roles")
    if not isinstance(roles, Mapping):
        problems.append("roles must be an object")
    else:
        for key in sorted(set(roles) - set(REQUIRED_ROLES) - set(OPTIONAL_ROLES)):
            problems.append(f"roles: unknown role '{key}'")
        for key in REQUIRED_ROLES + OPTIONAL_ROLES:
            if key not in roles and key in OPTIONAL_ROLES:
                continue
            if not _is_name(roles.get(key)):
                problems.append(f"roles.{key} must name a column")
            elif columns is not None and roles[key] not in columns:
                problems.append(f"roles.{key} '{roles[key]}' is not in columns")

    metrics = manifest.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        problems.append("metrics must be a non-empty list")
    else:
        names = [m.get("name") for m in metrics if isinstance(m, Mapping)]
        for name in sorted({n for n in names if isinstance(n, str) and names.count(n) > 1}):
            problems.append(f"metrics: '{name}' is defined twice")
        for index, item in enumerate(metrics):
            problems.extend(_metric_problems(item, columns, f"metrics[{index}]"))
    return problems


def validate_manifest(manifest: Any) -> dict:
    """The manifest, copied, or :class:`ManifestError` listing every problem."""
    problems = manifest_problems(manifest)
    if problems:
        raise ManifestError("; ".join(problems))
    return copy.deepcopy(dict(manifest))


def parse_manifest(raw: bytes | str) -> dict:
    """Read a manifest file's content and validate it."""
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        manifest = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManifestError(f"{MANIFEST_FILE} is not valid JSON: {error}") from None
    return validate_manifest(manifest)


def manifest_conversion(manifest: Mapping[str, Any]) -> dict:
    """The data conversion a manifest declares: what an experiment starts from."""
    roles = manifest["roles"]
    conversion = {"node_col": roles["node"], "time_col": roles["time"]}
    if roles.get("hops"):
        conversion["hops_col"] = roles["hops"]
    conversion["metrics"] = copy.deepcopy(list(manifest["metrics"]))
    return conversion


def repository_manifest(repository: Optional[Mapping[str, Any]]) -> tuple[Optional[dict], Optional[str]]:
    """A source repository's manifest, as the API cached it, or why it has none."""
    if not repository:
        return None, "the repository does not exist"
    if repository.get("manifest"):
        return dict(repository["manifest"]), None
    if repository.get("manifest_error"):
        return None, str(repository["manifest_error"])
    return None, f"it has no {MANIFEST_FILE}"


# ── Firmware pairs and experiments ───────────────────────────────────────────

def pair_problems(manifests: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Why firmwares mapped to different MAC protocols cannot share a Pareto front.

    One data conversion reads the logs of both, and the optimiser compares
    their individuals. Column names alone are not enough: v1 and v2 share
    ``server_received`` and ``total_energy_mj`` and mean different things by
    them, which the contract tells apart.
    """
    if len(manifests) < 2:
        return []
    (first_key, first), *others = sorted(manifests.items())
    problems: list[str] = []
    for key, other in others:
        pair = f"source_repository_options.{first_key} and .{key}"
        if other.get("contract") != first.get("contract"):
            problems.append(
                f"{pair} follow different contracts ('{first.get('contract')}' and "
                f"'{other.get('contract')}'): their metrics are not the same quantities")
            continue
        if set(other.get("columns") or []) != set(first.get("columns") or []):
            missing = sorted(set(first["columns"]) ^ set(other["columns"]))
            problems.append(f"{pair} print different columns: {', '.join(missing)}")
        if dict(other.get("roles") or {}) != dict(first.get("roles") or {}):
            problems.append(f"{pair} name their node, time or hops columns differently")
        if other.get("time_unit") != first.get("time_unit"):
            problems.append(f"{pair} use different time units")
        if _metric_map(other) != _metric_map(first):
            problems.append(f"{pair} declare different metrics")
    return problems


def _metric_map(manifest: Mapping[str, Any]) -> dict[str, dict]:
    return {m["name"]: dict(m) for m in manifest.get("metrics") or []}


def conversion_problems(
    conversion: Optional[Mapping[str, Any]],
    manifests: Mapping[str, Mapping[str, Any]],
    field: str = "data_conversion_config",
) -> list[str]:
    """What in a data conversion the firmware cannot give.

    Every metric may be rewritten, but only over columns the firmware prints;
    the node and time columns are facts about the firmware, not choices.
    """
    if not isinstance(conversion, Mapping):
        return [f"{field} is required"]
    problems: list[str] = []
    items = conversion.get("metrics")
    if not isinstance(items, list):
        return [f"{field}.metrics must be a list"]
    names = [m.get("name") for m in items if isinstance(m, Mapping)]
    for name in sorted({n for n in names if isinstance(n, str) and names.count(n) > 1}):
        problems.append(f"{field}.metrics: '{name}' is defined twice")
    for key, manifest in sorted(manifests.items()):
        where = f"source_repository_options.{key}"
        roles = manifest["roles"]
        columns = set(manifest["columns"])
        for conv_key, role in (("node_col", "node"), ("time_col", "time")):
            if conversion.get(conv_key) != roles[role]:
                problems.append(
                    f"{field}.{conv_key} is '{conversion.get(conv_key)}', but the "
                    f"firmware of {where} names it '{roles[role]}'")
        hops = conversion.get("hops_col")
        if hops is not None and hops != roles.get("hops"):
            problems.append(
                f"{field}.hops_col is '{hops}', but the firmware of {where} "
                + (f"names it '{roles['hops']}'" if roles.get("hops") else "prints no hops"))
        for index, item in enumerate(items):
            at = f"{field}.metrics[{index}]"
            if not isinstance(item, Mapping):
                problems.append(f"{at} must be an object")
                continue
            if item.get("kind") not in KINDS:
                problems.append(f"{at}.kind '{item.get('kind')}' is not a kind the evaluator knows")
            if item.get("kind") in RATIO_KINDS and not item.get("denominator"):
                problems.append(f"{at}: a {item.get('kind')} needs a denominator column")
            for column in metric_columns(item):
                if column not in columns:
                    problems.append(
                        f"{at} ('{item.get('name')}') reads '{column}', which the "
                        f"firmware of {where} does not print")
    return _unique(problems)


def _unique(problems: list[str]) -> list[str]:
    return list(dict.fromkeys(problems))


def firmware_problems(
    repositories: Mapping[str, Optional[Mapping[str, Any]]],
) -> tuple[list[str], dict[str, dict]]:
    """Problems with the chosen firmwares, and the manifests of those that have one.

    ``repositories`` maps each key of ``source_repository_options`` to the
    repository document (``None`` when it does not exist).
    """
    problems: list[str] = []
    manifests: dict[str, dict] = {}
    if not repositories:
        return ["source_repository_options must map a MAC protocol to a firmware"], manifests
    for key, repository in sorted(repositories.items()):
        where = f"source_repository_options.{key}"
        if key not in MAC_PROTOCOLS:
            problems.append(f"{where}: '{key}' is not a MAC protocol ({', '.join(MAC_PROTOCOLS)})")
        if repository is None:
            problems.append(f"{where}: the repository does not exist")
            continue
        manifest, reason = repository_manifest(repository)
        if manifest is None:
            problems.append(
                f"{where}: firmware '{repository.get('name')}' cannot be chosen, {reason}")
            continue
        if key in MAC_PROTOCOLS and manifest["mac"] != key:
            problems.append(
                f"{where}: firmware '{repository.get('name')}' is a "
                f"{manifest['mac']} firmware")
        manifests[key] = manifest
    problems.extend(pair_problems(manifests))
    return problems, manifests


def experiment_problems(
    parameters: Optional[Mapping[str, Any]],
    conversion: Optional[Mapping[str, Any]],
    repositories: Mapping[str, Optional[Mapping[str, Any]]],
) -> list[str]:
    """Every reason the experiment cannot run on its firmware; empty when it can.

    A synthetic experiment runs no firmware, and is not checked.
    """
    if is_synthetic(parameters):
        return []
    problems, manifests = firmware_problems(repositories)
    # Against one firmware: the conversion is only checked once every firmware
    # has a manifest and the pair agrees, and then they print the same columns.
    if manifests and not problems:
        key = sorted(manifests)[0]
        problems.extend(conversion_problems(conversion, {key: manifests[key]}))
    problems.extend(objective_problems((parameters or {}).get("objectives") or [], conversion))
    return _unique(problems)
