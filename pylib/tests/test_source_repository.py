"""SourceRepositoryAccess.set_manifest: one of manifest / manifest_error, never both."""
from contextlib import contextmanager
from unittest.mock import MagicMock

from bson import ObjectId

from pylib.db.repositories.source import SourceRepositoryAccess

REPO_ID = "507f1f77bcf86cd799439011"


def _access():
    db = MagicMock()
    collection = db.__getitem__.return_value
    collection.update_one.return_value.matched_count = 1
    connection = MagicMock()

    @contextmanager
    def connect():
        yield db
    connection.connect = connect
    return SourceRepositoryAccess(connection), collection


def test_a_manifest_replaces_an_earlier_error():
    access, collection = _access()
    assert access.set_manifest(REPO_ID, {"manifest": {"mac": "csma"}})
    collection.update_one.assert_called_once_with(
        {"_id": ObjectId(REPO_ID)},
        {"$set": {"manifest": {"mac": "csma"}}, "$unset": {"manifest_error": ""}})


def test_an_error_replaces_an_earlier_manifest():
    access, collection = _access()
    access.set_manifest(REPO_ID, {"manifest_error": "bad"})
    collection.update_one.assert_called_once_with(
        {"_id": ObjectId(REPO_ID)},
        {"$set": {"manifest_error": "bad"}, "$unset": {"manifest": ""}})


def test_no_manifest_removes_both():
    access, collection = _access()
    access.set_manifest(REPO_ID, {})
    collection.update_one.assert_called_once_with(
        {"_id": ObjectId(REPO_ID)}, {"$unset": {"manifest": "", "manifest_error": ""}})
