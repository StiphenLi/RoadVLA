from __future__ import annotations

import io
import tarfile
import zipfile

import pytest

from dataset.download_nuscenes_maps import safe_extract_zip, verify_map_expansion
from dataset.download_nuscenes_mini import safe_extract_tar, sha256_file


def _archive(path, member_name: str, payload: bytes = b"roadvla"):
    with tarfile.open(path, "w:gz") as archive:
        info = tarfile.TarInfo(member_name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))


def test_safe_extract_accepts_regular_file(tmp_path):
    archive = tmp_path / "safe.tgz"
    _archive(archive, "v1.0-mini/example.json")
    destination = tmp_path / "output"
    safe_extract_tar(archive, destination)
    assert (destination / "v1.0-mini" / "example.json").read_bytes() == b"roadvla"
    assert len(sha256_file(archive)) == 64


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.tgz"
    _archive(archive, "../../outside.txt")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        safe_extract_tar(archive, tmp_path / "output")
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extract_zip_accepts_regular_file(tmp_path):
    archive = tmp_path / "maps.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("expansion/boston-seaport.json", "{}")
    destination = tmp_path / "maps"
    safe_extract_zip(archive, destination)
    assert (destination / "expansion" / "boston-seaport.json").read_text() == "{}"


def test_safe_extract_zip_rejects_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../../outside.txt", "unsafe")
    with pytest.raises(RuntimeError, match="Unsafe path"):
        safe_extract_zip(archive, tmp_path / "maps")
    assert not (tmp_path / "outside.txt").exists()


def test_verify_map_expansion_reports_missing_locations(tmp_path):
    errors = verify_map_expansion(tmp_path)
    assert len(errors) == 4

