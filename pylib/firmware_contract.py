"""What an experiment may optimise, given the firmware it runs.

An objective is a metric of the experiment's data conversion, and a metric is
a reduction of a column the firmware prints. Nothing in that chain fails when a
link is missing: a column the log lacks becomes a NaN metric, a NaN objective
makes the engine refuse the individual, and the generation runs to the end with
every individual given the worst objectives. These checks refuse such an
experiment before it is created, and again before it starts.

Kept free of the mo-engine and of the REST API, so both can use it.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence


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
