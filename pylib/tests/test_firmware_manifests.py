"""Guards for the manifests of the firmware shipped in firmware/.

A firmware is offered to an experiment only through its simlab-metrics.json,
and the manifest is believed: the GUI lets an objective use any metric it
declares, and the API accepts any conversion over the columns it lists. A
manifest that names a column the root does not print would bring back the
quiet NaN objectives it exists to prevent. Here, each manifest is checked
against the code it describes.
"""
import ast
import json
import re
from pathlib import Path

import pytest

from pylib import firmware_contract as fc

REPO = Path(__file__).resolve().parents[2]
FIRMWARE = REPO / "firmware"

#: Every firmware upload-firmware.py registers, and its pair.
SHIPPED = {
    "rpl-udp-csma": ("rpl-udp-report/1", "csma"),
    "rpl-udp-tsch": ("rpl-udp-report/1", "tsch"),
    "rpl-udp-csma-v2": ("rpl-udp-report/2", "csma"),
    "rpl-udp-tsch-v2": ("rpl-udp-report/2", "tsch"),
}
PAIRS = [("rpl-udp-csma", "rpl-udp-tsch"), ("rpl-udp-csma-v2", "rpl-udp-tsch-v2")]


def _manifest(directory: str) -> dict:
    return fc.parse_manifest((FIRMWARE / directory / fc.MANIFEST_FILE).read_bytes())


def _printed_keys(directory: str) -> list[str]:
    """The JSON keys root.c writes, in the order it writes them."""
    text = (FIRMWARE / directory / "root.c").read_text()
    return list(dict.fromkeys(re.findall(r'\\"(\w+)\\"\s*:', text)))


def test_the_upload_script_ships_exactly_these_firmwares():
    tree = ast.parse((FIRMWARE / "upload-firmware.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
                getattr(t, "id", None) == "REPOSITORIES" for t in node.targets):
            assert set(ast.literal_eval(node.value)) == set(SHIPPED)
            return
    raise AssertionError("REPOSITORIES not found in upload-firmware.py")


@pytest.mark.parametrize("directory", sorted(SHIPPED))
def test_every_shipped_firmware_has_a_valid_manifest(directory):
    manifest = _manifest(directory)
    assert (manifest["contract"], manifest["mac"]) == SHIPPED[directory]


@pytest.mark.parametrize("directory", sorted(SHIPPED))
def test_the_manifest_lists_exactly_the_columns_the_root_prints(directory):
    printed = _printed_keys(directory)
    assert printed, f"could not read the keys of {directory}/root.c"
    assert _manifest(directory)["columns"] == printed


@pytest.mark.parametrize("directory", sorted(SHIPPED))
def test_the_mac_of_the_manifest_is_the_mac_the_makefile_builds(directory):
    lines = [l.strip() for l in (FIRMWARE / directory / "Makefile").read_text().splitlines()
             if not l.strip().startswith("#")]
    tsch = "MAKE_MAC = MAKE_MAC_TSCH" in lines
    assert _manifest(directory)["mac"] == ("tsch" if tsch else "csma")


@pytest.mark.parametrize("csma, tsch", PAIRS)
def test_a_pair_differs_only_in_the_mac(csma, tsch):
    a, b = _manifest(csma), _manifest(tsch)
    assert {**a, "mac": None} == {**b, "mac": None}
    assert fc.pair_problems({"csma": a, "tsch": b}) == []


def test_v1_and_v2_cannot_be_paired():
    """The same column names with different meanings (FIRMWARE_METRICS.md, section 9)."""
    problems = fc.pair_problems(
        {"csma": _manifest("rpl-udp-csma"), "tsch": _manifest("rpl-udp-tsch-v2")})
    assert any("different contracts" in p for p in problems)


def test_the_unused_legacy_firmware_has_no_manifest():
    """rpl-udp-tsch-6o is not uploaded; without a manifest it could not be chosen anyway."""
    assert not (FIRMWARE / "rpl-udp-tsch-6o" / fc.MANIFEST_FILE).exists()


def _create_exp_conversion() -> dict:
    tree = ast.parse((REPO / "util" / "create_exp.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "data_conversion_config":
                    return ast.literal_eval(value)
    raise AssertionError("could not find data_conversion_config in util/create_exp.py")


def test_create_exp_sends_the_conversion_of_the_v2_manifest():
    sent = _create_exp_conversion()
    declared = fc.manifest_conversion(_manifest("rpl-udp-csma-v2"))
    assert (sent["node_col"], sent["time_col"]) == (declared["node_col"], declared["time_col"])
    by_name = lambda items: {m["name"]: m for m in items}  # noqa: E731
    assert by_name(sent["metrics"]) == by_name(declared["metrics"])


def test_v1_keeps_the_conversion_the_finished_experiments_used():
    """Except server_sent, which read server_received and was a copy of throughput."""
    metrics = {m["name"]: m for m in _manifest("rpl-udp-csma")["metrics"]}
    assert metrics["latency"] == {"name": "latency", "kind": "mean", "column": "rtt_latency"}
    assert metrics["throughput"]["kind"] == "sum_last_minus_first"
    assert metrics["server_sent"]["column"] == "server_sent"
    assert "power_mw" not in metrics, "v1 prints no energy_time_ms"


def test_the_manifests_are_formatted_as_written():
    """Two-space JSON with a final newline, so a diff shows only what changed."""
    for directory in SHIPPED:
        path = FIRMWARE / directory / fc.MANIFEST_FILE
        text = path.read_text()
        assert text == json.dumps(json.loads(text), indent=2) + "\n", directory


def test_the_upload_script_and_the_contract_name_the_same_file():
    text = (FIRMWARE / "upload-firmware.py").read_text()
    assert f'MANIFEST_FILE = "{fc.MANIFEST_FILE}"' in text
