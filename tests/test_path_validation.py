"""Tests that user-provided patterns and folder names only select files inside the uploaded data."""

import zipfile

import pytest

from datalab_app_plugin_insitu.apps.nmr.nmr_insitu import process_local_data
from datalab_app_plugin_insitu.apps.uvvis.utils import process_local_uvvis_data
from datalab_app_plugin_insitu.apps.xrd.utils import process_local_xrd_data, process_xrd_data
from datalab_app_plugin_insitu.utils import _find_folder_path, validate_glob

PATTERN = "\n".join(f"{10 + i * 0.1:.1f} {i}" for i in range(300))


@pytest.fixture
def data_dir(tmp_path):
    """An XRD and log folder, next to a folder that should not be reachable from them."""
    base = tmp_path / "data"
    (base / "xrd" / "nested").mkdir(parents=True)
    (base / "log").mkdir()
    (base / "xrd" / "scan_1.xy").write_text(PATTERN)
    (base / "xrd" / "nested" / "scan_2.xy").write_text(PATTERN)
    (base / "log" / "log.csv").write_text("scan_number,Temp\n1,20\n")

    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "scan_1.xy").write_text(PATTERN)
    return base


@pytest.fixture
def data_zip(data_dir, tmp_path):
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for f in data_dir.rglob("*"):
            z.write(f, f.relative_to(tmp_path))
    return zip_path


@pytest.mark.parametrize("pattern", ["../*", "../../other/*.xy", "nested/../../*", "/tmp/*", ".."])
def test_invalid_globs(pattern, data_dir, data_zip):
    with pytest.raises(ValueError, match="Invalid file pattern"):
        validate_glob(pattern)
    with pytest.raises(ValueError, match="Invalid file pattern"):
        process_xrd_data(data_dir / "xrd", glob_str=pattern)
    with pytest.raises(ValueError, match="Invalid file pattern"):
        process_local_xrd_data(data_zip, "xrd", "log", glob_str=pattern)


def test_invalid_glob_rejected_before_reading_zip(tmp_path):
    with pytest.raises(ValueError, match="Invalid file pattern"):
        process_local_xrd_data(tmp_path / "missing.zip", "xrd", "log", glob_str="../*")


@pytest.mark.parametrize(
    "pattern,scans",
    [("*.xy", [1]), ("scan_1*", [1]), ("**/*.xy", [1, 2]), ("nested/*", [2]), ("*..*", None)],
)
def test_valid_globs(pattern, scans, data_dir):
    if scans is None:
        # Consecutive dots within a filename are allowed
        (data_dir / "xrd" / "scan..3.xy").write_text(PATTERN)
        scans = [3]
    data = process_xrd_data(data_dir / "xrd", glob_str=pattern)
    assert list(data["2D_data"].index) == scans


def test_glob_does_not_follow_links_outside_folder(data_dir, tmp_path):
    (data_dir / "xrd" / "link").symlink_to(tmp_path / "other")
    with pytest.raises(FileNotFoundError, match="No XRD files found"):
        process_xrd_data(data_dir / "xrd", glob_str="link/*.xy")


@pytest.mark.parametrize("name", ["..", "../..", "xrd/..", "...x"])
def test_invalid_folder_names(name, data_dir, data_zip):
    with pytest.raises(ValueError, match="Invalid folder name"):
        _find_folder_path(data_dir, name)
    with pytest.raises(RuntimeError, match="Invalid folder name"):
        process_local_xrd_data(data_zip, name, "log")
    with pytest.raises(RuntimeError, match="Invalid folder name"):
        process_local_data(str(data_zip), name, "log")
    with pytest.raises(RuntimeError, match="Invalid folder name"):
        process_local_uvvis_data(data_zip, name, "log", "log")
