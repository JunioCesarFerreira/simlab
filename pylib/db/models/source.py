from typing import Any, NotRequired, TypedDict


class SourceFile(TypedDict):
    id: str
    file_name: str


class SourceRepository(TypedDict):
    id: str
    name: str
    description: str
    source_files: list[SourceFile]
    #: The repository's simlab-metrics.json, validated, as the API read it
    #: whenever its files changed (pylib/firmware_contract.py). Absent with
    #: ``manifest_error`` when the file is invalid, and both absent when there
    #: is none: either way the firmware cannot be chosen.
    manifest: NotRequired[dict[str, Any]]
    manifest_error: NotRequired[str]
