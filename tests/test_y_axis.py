# This file was edited with the assistance of an AI model and requires human review from the contributor.
"""Plotting against time or experiment number, with unevenly spaced patterns."""

import zipfile

import numpy as np
import pandas as pd
import pytest


def test_heatmap_rows_follow_positions_and_leave_gaps():
    from datalab_app_plugin_insitu.plotting import _heatmap_rows

    # evenly spaced, then a long pause before the last two patterns
    y = [0.0, 1.0, 2.0, 3.0, 50.0, 51.0]
    centres, heights = _heatmap_rows(y, len(y))
    bottoms, tops = centres - heights / 2, centres + heights / 2
    # each pattern lies inside its own row
    assert all(b <= v <= t for b, v, t in zip(bottoms, y, tops))
    # neighbouring rows meet where patterns are evenly spaced
    assert np.allclose(tops[:3], bottoms[1:4])
    # the pause is left blank: rows either side reach at most 1.5 typical spacings
    assert tops[3] <= 3.0 + 1.5 and bottoms[4] >= 50.0 - 1.5
    assert bottoms[4] - tops[3] > 40


def test_heatmap_rows_pool_patterns():
    from datalab_app_plugin_insitu.plotting import _heatmap_rows

    centres, heights = _heatmap_rows(np.arange(1, 7), 3, granularity=2)
    assert np.allclose(centres, [1.5, 3.5, 5.5]) and np.allclose(heights, 2)


def test_log_scan_times_use_mid_scan():
    from datalab_app_plugin_insitu.apps.xrd.utils import _log_scan_times

    log = pd.DataFrame(
        {
            "scan_number": [1, 2],
            "Temp": [20.0, 30.0],
            "start_time": ["2026-12-03 10:00:00", "2026-12-03 11:00:00"],
            "end_time": ["2026-12-03 10:00:20", "2026-12-03 11:00:20"],
        }
    )
    times = _log_scan_times(log)
    assert np.allclose(times, [10 / 3600, 1 + 10 / 3600])
    assert _log_scan_times(log[["scan_number", "Temp"]]) is None


def _log_plot_data(times_h, y_axis):
    from datalab_app_plugin_insitu.plotting import prepare_xrd_plot_data

    scans = [101, 102, 103, 104]
    x = np.linspace(5, 50, 10)
    spectra = pd.DataFrame(np.random.default_rng(0).random((4, 10)), index=scans, columns=x)
    temperatures = np.array([20.0, 40.0, 60.0, 80.0])
    index_df = pd.DataFrame(
        {"file_num": scans, "exp_num": [1, 2, 3, 4], "Temperature": temperatures}
    )
    if times_h is not None:
        index_df["time"] = times_h
    return prepare_xrd_plot_data(
        intensity_matrix=spectra,
        spectra_intensities=spectra,
        heatmap_x_values=x,
        time_series_data={"x": temperatures, "y": np.array(scans)},
        metadata={"num_experiments": 4},
        file_num_index=np.array(scans).reshape(-1, 1),
        sample_granularity=1,
        index_df=index_df,
        time_series_source="log",
        y_axis=y_axis,
    )


def test_temperature_log_against_time():
    times = [0.0, 0.1, 0.2, 5.0]
    plot_data = _log_plot_data(times, "time")
    assert plot_data["y_axis"] == "time"
    assert np.allclose(plot_data["heatmap y_values"], times)
    assert np.allclose(plot_data["time_series_data"]["y"], times)
    assert list(plot_data["time_series_data"]["exp_num"]) == [1, 2, 3, 4]


def test_temperature_log_falls_back_to_experiment_number():
    for times, y_axis in [(None, "time"), ([0.0, 0.1, 0.2, 5.0], "exp_num")]:
        plot_data = _log_plot_data(times, y_axis)
        assert plot_data["y_axis"] == "exp_num"
        assert list(plot_data["heatmap y_values"]) == [1, 2, 3, 4]


def test_echem_against_experiment_number_interpolates_between_patterns():
    from datalab_app_plugin_insitu.plotting import prepare_xrd_plot_data

    scans = [101, 102, 103]
    x = np.linspace(5, 50, 10)
    spectra = pd.DataFrame(np.random.default_rng(0).random((3, 10)), index=scans, columns=x)
    # patterns at 0 h, 1 h and (months later) 2000 h; echem throughout
    pattern_s = np.array([0.0, 3600.0, 2000 * 3600.0])
    echem_s = np.array([0.0, 1800.0, 3600.0, 1000 * 3600.0, 2000 * 3600.0, 2001 * 3600.0])
    index_df = pd.DataFrame(
        {"file_num": scans, "exp_num": [1, 2, 3], "Time": pattern_s, "voltage": [3.0, 3.5, 4.0]}
    )
    plot_data = prepare_xrd_plot_data(
        intensity_matrix=spectra,
        spectra_intensities=spectra,
        heatmap_x_values=x,
        time_series_data={
            "time": pd.Series(echem_s),
            "Voltage": pd.Series(np.linspace(3, 4, 6)),
            "scan_number": np.array([101, 101, 102, 102, 103, 103]),
            "exp_num": np.array([1, 1, 2, 2, 3, 3]),
        },
        metadata={"num_experiments": 3},
        file_num_index=np.array(scans).reshape(-1, 1),
        sample_granularity=1,
        index_df=index_df,
        time_series_source="echem",
        y_axis="exp_num",
    )
    assert plot_data["y_axis"] == "exp_num"
    assert list(plot_data["heatmap y_values"]) == [1, 2, 3]
    # 1000 h lies halfway (in time) between the 2nd and 3rd patterns
    # after the last pattern, scaled by the last spacing (1999 h) and capped at half
    expected = [1.0, 1.5, 2.0, 2 + 999 / 1999, 3.0, 3 + 1 / 1999]
    assert np.allclose(plot_data["time_series_data"]["y"], expected)
    # times themselves are kept, in hours, for the hover
    assert np.allclose(plot_data["time_series_data"]["time"], echem_s / 3600)


@pytest.mark.parametrize(
    "times,warning",
    [
        ([0, 3600, 7200], "numbers rather than date-times"),
        ([1790000000.0, 1790003600.0, 1790007200.0], "numbers rather than date-times"),
        (["2026-12-01 22:00", "2026-12-01 23:00", "2026-12-01 00:00"], "do not increase"),
        (["2026-12-01", "2026-12-01", "2026-12-01"], "do not increase"),
    ],
)
def test_unusable_log_times_are_ignored(times, warning):
    from datalab_app_plugin_insitu.apps.xrd.utils import _log_scan_times

    log = pd.DataFrame({"scan_number": [1, 2, 3], "Temp": [20.0, 30.0, 40.0], "start_time": times})
    with pytest.warns(UserWarning, match=warning):
        assert _log_scan_times(log) is None


def test_log_scan_times_with_changing_utc_offset():
    from datalab_app_plugin_insitu.apps.xrd.utils import _log_scan_times

    times = ["2026-10-25 00:30:00+01:00", "2026-10-25 01:30:00+01:00", "2026-10-25 01:30:00+00:00"]
    log = pd.DataFrame({"scan_number": [1, 2, 3], "start_time": times})
    assert np.allclose(_log_scan_times(log), [0, 1, 2])
    # The rows of the log don't need to be in scan order
    assert np.allclose(_log_scan_times(log.iloc[::-1]), [2, 1, 0])


@pytest.mark.parametrize("with_times", [True, False])
def test_clicked_pattern_labels_have_their_data(tmp_path, with_times):
    """Every field used in a clicked pattern's label must exist in the clicked plot's data."""
    from datalab_app_plugin_insitu.apps.xrd.blocks import XRDInsituBlock

    x = np.arange(10, 20, 0.1)
    log = pd.DataFrame({"scan_number": [101, 102, 103], "Temp": [20.0, 30.0, 40.0]})
    if with_times:
        log["start_time"] = [f"2026-12-01 1{i}:00:00" for i in range(3)]
    zip_path = tmp_path / "data.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        for scan in log["scan_number"]:
            z.writestr(f"data/xrd/{scan}.xy", "\n".join(f"{v:.1f} {scan + v:.1f}" for v in x))
        z.writestr("data/log/log.csv", log.to_csv(index=False))

    block = XRDInsituBlock(item_id="test")
    block.data.update(
        time_series_source="log", xrd_folder_name="xrd", time_series_folder_name="log"
    )
    block.generate_insitu_xrd_plot(file_path=zip_path, link_plots=True)

    refs = {r["id"]: r for r in block.data["bokeh_plot_data"]["doc"]["roots"]["references"]}
    callbacks = [
        r["attributes"]["args"]
        for r in refs.values()
        if r["type"] == "CustomJS" and "label_fields" in r["attributes"].get("args", {})
    ]
    assert len(callbacks) == 2
    for args in callbacks:
        assert ("hours" in args["label_fields"]) == with_times
        source = refs[(args.get("echem_source") or args.get("heatmap_source"))["id"]]
        assert set(args["label_fields"].values()) <= set(source["attributes"]["data"])
