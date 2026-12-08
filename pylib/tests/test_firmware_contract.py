"""pylib.firmware_contract: what an experiment may optimise, given its firmware."""
from pylib import firmware_contract as fc

CONVERSION = {
    "node_col": "node",
    "time_col": "root_time_now",
    "metrics": [
        {"name": "latency", "kind": "median", "column": "latency"},
        {"name": "throughput", "kind": "sum_max", "column": "server_received"},
    ],
}


class TestObjectiveProblems:
    def test_objectives_the_conversion_produces_pass(self):
        objectives = [{"metric_name": "latency", "goal": "min"},
                      {"metric_name": "throughput", "goal": "max"}]
        assert fc.objective_problems(objectives, CONVERSION) == []

    def test_an_objective_outside_the_conversion_is_named(self):
        problems = fc.objective_problems(
            [{"metric_name": "latency"}, {"metric_name": "lifetime"}], CONVERSION)
        assert problems == [
            "parameters.objectives[1]: no metric 'lifetime' in data_conversion_config"]

    def test_a_missing_name_is_reported(self):
        assert fc.objective_problems([{"goal": "min"}], CONVERSION, "objectives") == [
            "objectives[0].metric_name is required"]

    def test_no_conversion_produces_nothing(self):
        assert fc.objective_problems([{"metric_name": "latency"}], None) == [
            "parameters.objectives[0]: no metric 'latency' in data_conversion_config"]


def test_synthetic_is_read_from_the_simulation_block():
    assert fc.is_synthetic({"simulation": {"synthetic": {"enabled": True}}})
    assert not fc.is_synthetic({"simulation": {"synthetic": {"enabled": False}}})
    assert not fc.is_synthetic({"simulation": {}})
    assert not fc.is_synthetic(None)


# ── Shared cases: the GUI runs the same file ──────────────────────────────────

import json
from pathlib import Path

import pytest

CASES = json.loads(
    (Path(__file__).parent / "fixtures" / "firmware_contract_cases.json").read_text())


@pytest.mark.parametrize("case", CASES["manifest_cases"], ids=lambda c: c["name"])
def test_manifest_case(case):
    assert fc.manifest_problems(case["manifest"]) == case["problems"]


@pytest.mark.parametrize("case", CASES["experiment_cases"], ids=lambda c: c["name"])
def test_experiment_case(case):
    assert fc.experiment_problems(
        case["parameters"], case["conversion"], case["repositories"]) == case["problems"]


def test_the_cases_cover_both_outcomes():
    for group in ("manifest_cases", "experiment_cases"):
        outcomes = {bool(c["problems"]) for c in CASES[group]}
        assert outcomes == {True, False}, group


# ── The manifest ─────────────────────────────────────────────────────────────

VALID = CASES["manifest_cases"][0]["manifest"]


class TestParseManifest:
    def test_a_valid_manifest_is_returned_as_a_copy(self):
        parsed = fc.parse_manifest(json.dumps(VALID).encode())
        assert parsed == VALID
        parsed["metrics"].clear()
        assert VALID["metrics"]

    def test_invalid_json_is_a_manifest_error(self):
        with pytest.raises(fc.ManifestError, match="not valid JSON"):
            fc.parse_manifest(b"{ not json")

    def test_text_that_is_not_utf8_is_a_manifest_error(self):
        with pytest.raises(fc.ManifestError, match="not valid JSON"):
            fc.parse_manifest(b"\xff\xfe")

    def test_every_problem_is_in_the_message(self):
        with pytest.raises(fc.ManifestError) as raised:
            fc.validate_manifest({**VALID, "mac": "ble", "time_unit": "s"})
        assert "mac must be one of csma, tsch" in str(raised.value)
        assert "time_unit must be one of ms" in str(raised.value)


def test_the_conversion_of_a_manifest_names_its_roles():
    conversion = fc.manifest_conversion(VALID)
    assert conversion["node_col"] == "node"
    assert conversion["time_col"] == "t"
    assert conversion["hops_col"] == "hops"
    assert conversion["metrics"] == VALID["metrics"]
    conversion["metrics"].clear()
    assert VALID["metrics"], "the conversion must not share the manifest's lists"


def test_a_manifest_without_hops_gives_a_conversion_without_hops_col():
    manifest = {**VALID, "roles": {"node": "node", "time": "t"}}
    assert "hops_col" not in fc.manifest_conversion(manifest)


class TestRepositoryManifest:
    def test_cached_manifest(self):
        assert fc.repository_manifest({"manifest": VALID}) == (VALID, None)

    def test_cached_error(self):
        assert fc.repository_manifest({"manifest_error": "bad"}) == (None, "bad")

    def test_nothing_cached(self):
        assert fc.repository_manifest({"name": "x"}) == (
            None, "it has no simlab-metrics.json")

    def test_no_repository(self):
        assert fc.repository_manifest(None)[0] is None


def test_metric_columns_include_the_denominator_of_a_ratio_only():
    assert fc.metric_columns({"kind": "ratio_sum", "column": "e", "denominator": "t"}) == ["e", "t"]
    assert fc.metric_columns({"kind": "mean", "column": "e", "denominator": "t"}) == ["e"]


def test_column_names_alone_do_not_make_a_pair():
    """v1 and v2 share server_received and total_energy_mj and mean different
    things by them: only the contract tells them apart."""
    tsch = {**VALID, "mac": "tsch", "contract": "demo/2"}
    problems = fc.pair_problems({"csma": VALID, "tsch": tsch})
    assert len(problems) == 1 and "different contracts" in problems[0]


class TestRootColumns:
    def test_from_the_conversion(self):
        assert fc.root_columns({"node_col": "id", "time_col": "clock", "hops_col": "depth"}) == (
            "id", "clock", "depth")

    def test_a_conversion_from_before_the_manifests(self):
        assert fc.root_columns({"node_col": "node", "time_col": "root_time_now"}) == (
            "node", "root_time_now", "hops")

    def test_no_conversion(self):
        assert fc.root_columns(None) == fc.LEGACY_ROOT_COLUMNS
