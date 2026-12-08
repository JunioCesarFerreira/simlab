import io
from pathlib import Path
from bson import ObjectId

from tests.conftest import SRC_ID, FILE_ID, sample_source

BASE = "/api/v1/sources"


# ── GET / ─────────────────────────────────────────────────────────────────────
class TestListSources:
    def test_returns_list(self, client, mock_factory):
        mock_factory.source_repo.get_all.return_value = [sample_source()]
        resp = client.get(f"{BASE}/")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["name"] == "Test Source"
        assert data[0]["id"] == SRC_ID

    def test_empty_list(self, client, mock_factory):
        mock_factory.source_repo.get_all.return_value = []
        resp = client.get(f"{BASE}/")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_repo_error_returns_500(self, client, mock_factory):
        mock_factory.source_repo.get_all.side_effect = RuntimeError("db error")
        resp = client.get(f"{BASE}/")
        assert resp.status_code == 500


# ── GET /{repository_id} ──────────────────────────────────────────────────────
class TestGetSourceRepository:
    def test_found(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = sample_source()
        resp = client.get(f"{BASE}/{SRC_ID}")
        assert resp.status_code == 200
        assert resp.json()["id"] == SRC_ID
        assert resp.json()["description"] == "A test source repository"

    def test_not_found_returns_404(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = None
        resp = client.get(f"{BASE}/{SRC_ID}")
        assert resp.status_code == 404

    def test_repo_error_returns_500(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.side_effect = RuntimeError("db error")
        resp = client.get(f"{BASE}/{SRC_ID}")
        assert resp.status_code == 500


# ── POST / ────────────────────────────────────────────────────────────────────
class TestCreateSourceRepository:
    def test_success(self, client, mock_factory):
        mock_factory.fs_handler.upload_file.return_value = ObjectId(FILE_ID)
        mock_factory.source_repo.insert.return_value = ObjectId(SRC_ID)

        resp = client.post(
            f"{BASE}/",
            data={"name": "My Source", "description": "desc"},
            files={"files": ("main.c", io.BytesIO(b"int main(){}"), "text/plain")},
        )

        assert resp.status_code == 200
        assert resp.json() == SRC_ID
        mock_factory.fs_handler.upload_file.assert_called_once()
        mock_factory.source_repo.insert.assert_called_once()

    def test_multiple_files(self, client, mock_factory):
        mock_factory.fs_handler.upload_file.side_effect = [ObjectId(FILE_ID), ObjectId(FILE_ID)]
        mock_factory.source_repo.insert.return_value = ObjectId(SRC_ID)

        resp = client.post(
            f"{BASE}/",
            data={"name": "Multi Source"},
            files=[
                ("files", ("a.c", io.BytesIO(b"void a(){}"), "text/plain")),
                ("files", ("b.c", io.BytesIO(b"void b(){}"), "text/plain")),
            ],
        )

        assert resp.status_code == 200
        assert mock_factory.fs_handler.upload_file.call_count == 2

    def test_repo_error_returns_500(self, client, mock_factory):
        mock_factory.fs_handler.upload_file.side_effect = RuntimeError("gridfs error")
        resp = client.post(
            f"{BASE}/",
            data={"name": "Source"},
            files={"files": ("main.c", io.BytesIO(b"code"), "text/plain")},
        )
        assert resp.status_code == 500


# ── GET /{repository_id}/download ─────────────────────────────────────────────
class TestDownloadSourceRepository:
    def test_success(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = sample_source()

        def fake_download(oid, path):
            Path(path).write_bytes(b"C SOURCE CODE")

        mock_factory.fs_handler.download_file.side_effect = fake_download

        resp = client.get(f"{BASE}/{SRC_ID}/download")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/zip"

    def test_not_found_returns_404(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = None
        resp = client.get(f"{BASE}/{SRC_ID}/download")
        assert resp.status_code == 404

    def test_repo_error_returns_500(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.side_effect = RuntimeError("db error")
        resp = client.get(f"{BASE}/{SRC_ID}/download")
        assert resp.status_code == 500


# ── The manifest ──────────────────────────────────────────────────────────────
import json

from api.endpoints.source import manifest_fields

_MANIFEST = json.loads(
    (Path(__file__).resolve().parents[2] / "firmware" / "rpl-udp-csma-v2"
     / "simlab-metrics.json").read_text())
MANIFEST_ID = "507f1f77bcf86cd799439099"


def _with_manifest(**extra):
    doc = sample_source()
    doc["source_files"].append({"id": MANIFEST_ID, "file_name": "simlab-metrics.json"})
    doc.update(extra)
    return doc


class TestManifestFields:
    FILES = [{"id": "a", "file_name": "root.c"}, {"id": "m", "file_name": "simlab-metrics.json"}]

    def test_a_valid_manifest_is_stored(self):
        fields = manifest_fields(self.FILES, lambda fid: json.dumps(_MANIFEST).encode())
        assert fields == {"manifest": _MANIFEST}

    def test_no_manifest_stores_nothing(self):
        assert manifest_fields(self.FILES[:1], lambda fid: b"") == {}

    def test_an_invalid_manifest_stores_why(self):
        fields = manifest_fields(self.FILES, lambda fid: b'{"mac": "ble"}')
        assert set(fields) == {"manifest_error"}
        assert "mac must be one of csma, tsch" in fields["manifest_error"]

    def test_json_that_does_not_parse(self):
        fields = manifest_fields(self.FILES, lambda fid: b"{")
        assert "not valid JSON" in fields["manifest_error"]

    def test_two_manifests_are_an_error(self):
        fields = manifest_fields(self.FILES + self.FILES[1:], lambda fid: b"{}")
        assert fields == {"manifest_error": "2 files are named simlab-metrics.json; keep one"}

    def test_a_manifest_that_cannot_be_read(self):
        def boom(fid):
            raise OSError("gone")
        assert manifest_fields(self.FILES, boom) == {
            "manifest_error": "simlab-metrics.json could not be read: gone"}


class TestManifestThroughTheRoutes:
    def test_listed_with_its_manifest(self, client, mock_factory):
        mock_factory.source_repo.get_all.return_value = [_with_manifest(manifest=_MANIFEST)]
        data = client.get(f"{BASE}/").json()
        assert data[0]["manifest"] == _MANIFEST
        assert data[0]["manifest_error"] is None

    def test_listed_without_one(self, client, mock_factory):
        mock_factory.source_repo.get_all.return_value = [sample_source()]
        data = client.get(f"{BASE}/").json()
        assert data[0]["manifest"] is None and data[0]["manifest_error"] is None

    def test_an_error_is_returned(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = _with_manifest(manifest_error="bad")
        assert client.get(f"{BASE}/{SRC_ID}").json()["manifest_error"] == "bad"

    def test_created_with_the_manifest_read_from_the_upload(self, client, mock_factory):
        mock_factory.fs_handler.upload_file.side_effect = [ObjectId(FILE_ID), ObjectId(MANIFEST_ID)]
        mock_factory.source_repo.insert.return_value = ObjectId(SRC_ID)
        resp = client.post(f"{BASE}/", data={"name": "fw"}, files=[
            ("files", ("root.c", io.BytesIO(b"int main(){}"), "text/plain")),
            ("files", ("simlab-metrics.json", io.BytesIO(json.dumps(_MANIFEST).encode()),
                       "application/json")),
        ])
        assert resp.status_code == 200
        doc = mock_factory.source_repo.insert.call_args.args[0]
        assert doc["manifest"] == _MANIFEST
        mock_factory.fs_handler.read_file_content.assert_not_called()

    def test_created_without_one(self, client, mock_factory):
        mock_factory.fs_handler.upload_file.return_value = ObjectId(FILE_ID)
        mock_factory.source_repo.insert.return_value = ObjectId(SRC_ID)
        client.post(f"{BASE}/", data={"name": "fw"},
                    files={"files": ("root.c", io.BytesIO(b"x"), "text/plain")})
        doc = mock_factory.source_repo.insert.call_args.args[0]
        assert "manifest" not in doc and "manifest_error" not in doc

    def test_adding_a_file_reads_the_manifest_again(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = _with_manifest()
        mock_factory.fs_handler.upload_file.return_value = ObjectId(MANIFEST_ID)
        mock_factory.fs_handler.read_file_content.return_value = json.dumps(_MANIFEST).encode()
        resp = client.post(f"{BASE}/{SRC_ID}/files", files={
            "files": ("simlab-metrics.json", io.BytesIO(b"{}"), "application/json")})
        assert resp.status_code == 200
        mock_factory.source_repo.set_manifest.assert_called_once_with(
            SRC_ID, {"manifest": _MANIFEST})

    def test_removing_the_manifest_clears_it(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.side_effect = [
            _with_manifest(manifest=_MANIFEST), sample_source()]
        resp = client.delete(f"{BASE}/{SRC_ID}/files/{MANIFEST_ID}")
        assert resp.status_code == 200
        mock_factory.source_repo.set_manifest.assert_called_once_with(SRC_ID, {})

    def test_refresh_reads_it_again(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = _with_manifest()
        mock_factory.fs_handler.read_file_content.return_value = b"{"
        resp = client.post(f"{BASE}/{SRC_ID}/manifest")
        assert resp.status_code == 200
        (repo_id, fields), _ = mock_factory.source_repo.set_manifest.call_args
        assert repo_id == SRC_ID and "not valid JSON" in fields["manifest_error"]

    def test_refresh_of_a_missing_repository(self, client, mock_factory):
        mock_factory.source_repo.get_by_id.return_value = None
        assert client.post(f"{BASE}/{SRC_ID}/manifest").status_code == 404

    def test_metadata_cannot_write_the_manifest(self, client, mock_factory):
        """Only the file says what the firmware prints."""
        from pylib.db.repositories.source import SourceRepositoryAccess
        import inspect
        assert '{"name", "description"}' in inspect.getsource(SourceRepositoryAccess.update_metadata)
