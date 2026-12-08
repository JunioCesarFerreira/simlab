import os
from tempfile import NamedTemporaryFile
from typing import Any, Callable
from zipfile import ZipFile

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Form
from fastapi.responses import FileResponse, PlainTextResponse

from pylib.db import MongoRepository
from pylib.db.models import SourceFile
from pylib.firmware_contract import MANIFEST_FILE, ManifestError, parse_manifest
from api.dependencies import get_factory
from api.domain.source import SourceRepositoryDto
from api.mappers.source import source_repository_from_mongo

router = APIRouter()


def manifest_fields(source_files: list[Any], read: Callable[[str], bytes]) -> dict[str, Any]:
    """What a repository's files say about its metrics, as stored on it.

    ``{"manifest": ...}`` when the repository has one valid manifest,
    ``{"manifest_error": ...}`` when it is unreadable, invalid or doubled,
    ``{}`` when it has none. Read whenever the files change, so choosing a
    firmware never has to open GridFS.
    """
    named = [f for f in source_files or [] if f.get("file_name") == MANIFEST_FILE]
    if not named:
        return {}
    if len(named) > 1:
        return {"manifest_error": f"{len(named)} files are named {MANIFEST_FILE}; keep one"}
    try:
        raw = read(str(named[0].get("id")))
    except Exception as error:
        return {"manifest_error": f"{MANIFEST_FILE} could not be read: {error}"}
    try:
        return {"manifest": parse_manifest(raw)}
    except ManifestError as error:
        return {"manifest_error": f"{MANIFEST_FILE}: {error}"}


def _refresh_manifest(factory: MongoRepository, repository_id: str) -> None:
    doc = factory.source_repo.get_by_id(repository_id)
    if doc:
        factory.source_repo.set_manifest(repository_id, manifest_fields(
            doc.get("source_files") or [], factory.fs_handler.read_file_content))


@router.get("/", response_model=list[SourceRepositoryDto])
def list_sources(factory: MongoRepository = Depends(get_factory)) -> list[SourceRepositoryDto]:
    """List all registered source repositories."""
    try:
        return [source_repository_from_mongo(d) for d in factory.source_repo.get_all()]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{repository_id}", response_model=SourceRepositoryDto)
def get_source_repository(
    repository_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> SourceRepositoryDto:
    """Retrieve a single source repository by its ObjectId."""
    try:
        doc = factory.source_repo.get_by_id(repository_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Source repository not found")
        return source_repository_from_mongo(doc)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/", response_model=str)
async def create_source_repository(
    name: str = Form(...),
    description: str = Form(""),
    files: list[UploadFile] = File(...),
    factory: MongoRepository = Depends(get_factory)
) -> str:
    """Create a source repository and upload its files to GridFS. Returns the repository_id."""
    source_files: list[SourceFile] = []
    contents: dict[str, bytes] = {}
    try:
        for upload in files:
            data = await upload.read()
            with NamedTemporaryFile(delete=False) as tmp:
                tmp.write(data)
                tmp.flush()
                tmp_path = tmp.name
            file_id = factory.fs_handler.upload_file(tmp_path, name=upload.filename)
            source_files.append({"id": str(file_id), "file_name": upload.filename or ""})
            contents[str(file_id)] = data
            os.remove(tmp_path)

        inserted_id = factory.source_repo.insert({
            "id": "",
            "name": name,
            "description": description,
            "source_files": source_files,
            # Read from the upload itself: nothing has to come back from GridFS.
            **manifest_fields(source_files, contents.__getitem__),
        })
        return str(inserted_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.patch("/{repository_id}", response_model=bool)
def update_source_metadata(
    repository_id: str,
    updates: dict,
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Update name and/or description of a source repository."""
    try:
        result = factory.source_repo.update_metadata(repository_id, updates)
        if not result:
            raise HTTPException(status_code=404, detail="Source repository not found or no changes")
        return True
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{repository_id}/files", response_model=bool)
async def add_files_to_repository(
    repository_id: str,
    files: list[UploadFile] = File(...),
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Upload additional files and append them to an existing source repository."""
    try:
        doc = factory.source_repo.get_by_id(repository_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Source repository not found")

        for upload in files:
            with NamedTemporaryFile(delete=False) as tmp:
                tmp.write(await upload.read())
                tmp.flush()
                tmp_path = tmp.name
            file_id = factory.fs_handler.upload_file(tmp_path, name=upload.filename)
            factory.source_repo.append_source_file(
                repository_id,
                {"id": str(file_id), "file_name": upload.filename or ""}
            )
            os.remove(tmp_path)

        _refresh_manifest(factory, repository_id)
        return True
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/{repository_id}/manifest", response_model=SourceRepositoryDto)
def refresh_manifest(
    repository_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> SourceRepositoryDto:
    """Read the repository's manifest again, and return the repository.

    The manifest is read whenever files are added or removed through this
    API; this is for a repository whose files changed some other way.
    """
    try:
        if not factory.source_repo.get_by_id(repository_id):
            raise HTTPException(status_code=404, detail="Source repository not found")
        _refresh_manifest(factory, repository_id)
        return source_repository_from_mongo(factory.source_repo.get_by_id(repository_id))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{repository_id}/files/{file_id}/content")
def get_file_content(
    repository_id: str,
    file_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> PlainTextResponse:
    """Return the raw text content of a single file from GridFS."""
    try:
        doc = factory.source_repo.get_by_id(repository_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Source repository not found")

        file_ids = [str(f.get("id", "")) for f in (doc.get("source_files") or [])]
        if file_id not in file_ids:
            raise HTTPException(status_code=404, detail="File not found in this repository")

        raw = factory.fs_handler.read_file_content(file_id)
        return PlainTextResponse(raw.decode("utf-8", errors="replace"))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{repository_id}/files/{file_id}", response_model=bool)
def remove_file_from_repository(
    repository_id: str,
    file_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Remove a single file from a source repository and delete it from GridFS."""
    try:
        doc = factory.source_repo.get_by_id(repository_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Source repository not found")

        # Verify file belongs to this repository before deleting
        file_ids = [str(f.get("id", "")) for f in (doc.get("source_files") or [])]
        if file_id not in file_ids:
            raise HTTPException(status_code=404, detail="File not found in this repository")

        factory.source_repo.remove_source_file(repository_id, file_id)
        try:
            factory.fs_handler.delete_file(file_id)
        except Exception:
            pass  # GridFS cleanup failure is non-fatal; doc reference already removed

        _refresh_manifest(factory, repository_id)
        return True
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/{repository_id}", response_model=bool)
def delete_source_repository(
    repository_id: str,
    factory: MongoRepository = Depends(get_factory)
) -> bool:
    """Delete a source repository and all its files from GridFS."""
    try:
        doc = factory.source_repo.get_by_id(repository_id)
        if not doc:
            raise HTTPException(status_code=404, detail="Source repository not found")

        # Clean up GridFS files first
        for file_info in (doc.get("source_files") or []):
            fid = file_info.get("id")
            if fid:
                try:
                    factory.fs_handler.delete_file(fid)
                except Exception:
                    pass  # best-effort cleanup

        result = factory.source_repo.delete(repository_id)
        if not result:
            raise HTTPException(status_code=404, detail="Source repository not found")
        return True
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/{repository_id}/download")
def download_source_repository(
    repository_id: str,
    factory: MongoRepository = Depends(get_factory)
):
    """Download all files of a source repository as a ZIP archive."""
    try:
        repo = factory.source_repo.get_by_id(repository_id)
        if not repo:
            raise HTTPException(status_code=404, detail="Source repository not found")

        with NamedTemporaryFile(delete=False, suffix=".zip") as tmp_zip:
            with ZipFile(tmp_zip.name, "w") as zipf:
                for file_info in (repo.get("source_files") or []):
                    file_id = file_info.get("id")
                    file_name = file_info.get("file_name", str(file_id))
                    with NamedTemporaryFile(delete=False) as tmp:
                        factory.fs_handler.download_file(file_id, tmp.name)
                        zipf.write(tmp.name, arcname=file_name)
                        tmp.close()
                        os.remove(tmp.name)
            zip_path = tmp_zip.name

        return FileResponse(zip_path, filename=f"repository_{repository_id}.zip", media_type="application/zip")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
