from pathlib import Path

import pytest


def test_block(show_plot):
    from datalab_app_plugin_insitu.apps.uvvis.blocks import UVVisInsituBlock

    test_data_zip = (
        Path(__file__).parent.parent / "example_data" / "uvvis" / "Example_in_situ_uvvis.zip"
    )
    block = UVVisInsituBlock(item_id="test-uvvis-insitu")
    block.data["uvvis_folder_name"] = "Reduced sample scans"
    block.data["echem_folder_name"] = "Echem"
    block.data["uvvis_reference_folder_name"] = "Reference scan"
    block.data["scan_time"] = 1.0  # seconds
    block.generate_insitu_uvvis_plot(file_path=test_data_zip, link_plots=True)

    assert block.data["bokeh_plot_data"] is not None

    # The shared y-axis must be in hours, like the data plotted against it
    refs = block.data["bokeh_plot_data"]["doc"]["roots"]["references"]
    ranges = [r["attributes"] for r in refs if r["type"] == "Range1d"]
    assert any(r.get("end") == pytest.approx(11810 / 3600) for r in ranges)
    assert all(r.get("end", 0) < 2000 for r in ranges)

    show_plot(block.data["bokeh_plot_data"])


def test_block_missing_scan_time():
    """The block should warn and return without a plot until a scan time is given,
    while still listing the available folders in the zip."""
    from datalab_app_plugin_insitu.apps.uvvis.blocks import UVVisInsituBlock

    test_data_zip = (
        Path(__file__).parent.parent / "example_data" / "uvvis" / "Example_in_situ_uvvis.zip"
    )
    block = UVVisInsituBlock(item_id="test-uvvis-insitu-no-scan-time")
    block.data["uvvis_folder_name"] = "Reduced sample scans"
    block.data["echem_folder_name"] = "Echem"
    block.data["uvvis_reference_folder_name"] = "Reference scan"

    with pytest.warns(UserWarning, match="scan time"):
        assert block.generate_insitu_uvvis_plot(file_path=test_data_zip) is None

    assert "bokeh_plot_data" not in block.data
    assert "Echem" in block.data["available_folders"]


def test_block_sample_granularity():
    """The heatmap can show a subset of the patterns, with all of them in the waterfall."""
    from datalab_app_plugin_insitu.apps.uvvis.blocks import UVVisInsituBlock

    test_data_zip = (
        Path(__file__).parent.parent / "example_data" / "uvvis" / "Example_in_situ_uvvis.zip"
    )
    block = UVVisInsituBlock(item_id="test-uvvis-insitu-granularity")
    block.data["uvvis_folder_name"] = "Reduced sample scans"
    block.data["echem_folder_name"] = "Echem"
    block.data["uvvis_reference_folder_name"] = "Reference scan"
    block.data["scan_time"] = 1.0
    block.data["sample_granularity"] = 2
    block.data["data_granularity"] = 8
    block.generate_insitu_uvvis_plot(file_path=test_data_zip, link_plots=True)

    refs = block.data["bokeh_plot_data"]["doc"]["roots"]["references"]
    data = [r["attributes"]["data"] for r in refs if r["type"] == "ColumnDataSource"]
    assert len(next(d for d in data if "image" in d)["image"]) == 110
    assert len(next(d for d in data if "ys" in d)["ys"]) == 220
