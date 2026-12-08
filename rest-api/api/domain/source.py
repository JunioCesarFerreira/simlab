from typing import Any, Optional, TypedDict


class SourceFileDto(TypedDict):
    id: str
    file_name: str


class SourceRepositoryDto(TypedDict):
    id: str
    name: str
    description: str
    source_files: list[SourceFileDto]
    #: The validated simlab-metrics.json; None when the firmware has none or
    #: it is invalid, and then the firmware cannot be chosen.
    manifest: Optional[dict[str, Any]]
    #: Why the manifest is invalid; None when it is valid or absent.
    manifest_error: Optional[str]
