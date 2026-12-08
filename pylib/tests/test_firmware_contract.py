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
