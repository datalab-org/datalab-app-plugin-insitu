from pathlib import Path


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

    show_plot(block.data["bokeh_plot_data"])


def test_block_missing_scan_time():
    """The block should warn and return without a plot until a scan time is given,
    while still listing the available folders in the zip."""
    import pytest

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
