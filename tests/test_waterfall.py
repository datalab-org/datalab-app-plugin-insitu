# This file was edited with the assistance of an AI model and requires human review from the contributor.
import numpy as np
import pandas as pd

LOG_LABELS = {
    "x_axis_label": "2θ (°)",
    "time_series_y_axis_label": "Experiment number",
    "line_y_axis_label": "Intensity",
    "time_series_x_axis_label": "Temperature (°C)",
    "label_source": {
        "label_template": "File # {file_num}, Exp. # {exp_num}, @ {temperature} °C",
        "label_field_map": {
            "exp_num": "exp_num",
            "temperature": "Temperature",
            "file_num": "file_num",
        },
    },
}


def _log_mode_plot_data(scan_numbers):
    from datalab_app_plugin_insitu.plotting import prepare_xrd_plot_data

    two_theta = np.linspace(5, 50, 20)
    rng = np.random.default_rng(0)
    spectra = pd.DataFrame(
        rng.random((len(scan_numbers), len(two_theta))), index=scan_numbers, columns=two_theta
    )
    temperatures = np.linspace(25.0, 200.0, len(scan_numbers))
    return prepare_xrd_plot_data(
        intensity_matrix=spectra,
        spectra_intensities=spectra,
        heatmap_x_values=two_theta,
        time_series_data={"x": temperatures, "y": np.array(scan_numbers)},
        metadata={"num_experiments": len(scan_numbers)},
        file_num_index=np.array(scan_numbers).reshape(-1, 1),
        sample_granularity=1,
        index_df=pd.DataFrame(
            {
                "file_num": scan_numbers,
                "exp_num": np.arange(1, len(scan_numbers) + 1),
                "Temperature": temperatures,
            }
        ),
        time_series_source="log",
    )


def test_log_mode_waterfall_matches_heatmap_axis():
    """In temperature (log) mode the heatmap y-axis is the experiment number, so the
    waterfall lines must be placed there too, not at the (large) scan numbers."""
    scan_numbers = [1491781, 1491782, 1491783, 1491785]
    plot_data = _log_mode_plot_data(scan_numbers)

    y_values = np.asarray(plot_data["heatmap y_values"])
    assert list(y_values) == [1, 2, 3, 4]
    assert plot_data["heatmap_y_range"]["min_y"] <= y_values.min()
    assert y_values.max() <= plot_data["heatmap_y_range"]["max_y"]
    assert plot_data.get("enable_waterfall", True)


def test_log_mode_plot_has_waterfall_toggle():
    import bokeh.embed

    from datalab_app_plugin_insitu.plotting import create_linked_insitu_plots

    plot_data = _log_mode_plot_data([1491781, 1491782, 1491783, 1491785])
    layout = create_linked_insitu_plots(
        plot_data,
        time_series_time_range=plot_data["y_range"],
        heatmap_time_range=plot_data["heatmap_y_range"],
        plotting_label_dict={
            "x_axis_label": "2θ (°)",
            "time_series_y_axis_label": "Experiment number",
            "line_y_axis_label": "Intensity",
            "time_series_x_axis_label": "Temperature (°C)",
            "label_source": {
                "label_template": "File # {file_num}, Exp. # {exp_num}, @ {temperature} °C",
                "label_field_map": {
                    "exp_num": "exp_num",
                    "temperature": "Temperature",
                    "file_num": "file_num",
                },
            },
        },
        link_plots=True,
    )
    assert "Show waterfall" in str(bokeh.embed.json_item(layout))


def _plot_references(plot_data):
    import bokeh.embed

    from datalab_app_plugin_insitu.plotting import create_linked_insitu_plots

    layout = create_linked_insitu_plots(
        plot_data,
        time_series_time_range=plot_data["y_range"],
        heatmap_time_range=plot_data["heatmap_y_range"],
        plotting_label_dict=LOG_LABELS,
        link_plots=True,
    )
    refs = bokeh.embed.json_item(layout)["doc"]["roots"]["references"]
    by_type = {}
    for ref in refs:
        by_type.setdefault(ref["type"], []).append(ref)
    return {r["id"]: r for r in refs}, by_type


def test_waterfall_and_trace_coloured_by_temperature():
    plot_data = _log_mode_plot_data([1491781, 1491782, 1491783, 1491785])
    assert list(plot_data["colour_values"]) == list(np.linspace(25.0, 200.0, 4))
    _, by_type = _plot_references(plot_data)

    coloured = [
        m for m in by_type["MultiLine"] if "transform" in m["attributes"].get("line_color", {})
    ]
    assert coloured, "waterfall lines should be coloured through a colour mapper"
    assert by_type.get("Segment"), "the time-series trace should be drawn as coloured segments"
    titles = {c["attributes"].get("title") for c in by_type["ColorBar"]}
    assert "Temperature (°C)" in titles


def test_heatmap_y_axis_hidden_and_merged_toolbar():
    _, by_type = _plot_references(_log_mode_plot_data([1491781, 1491782, 1491783]))
    assert any(a["attributes"].get("visible") is False for a in by_type["LinearAxis"])
    assert "ProxyToolbar" in by_type


def test_waterfall_extends_y_range_and_bounds_ticks():
    plot_data = _log_mode_plot_data([1491781, 1491782, 1491783, 1491785])
    by_id, by_type = _plot_references(plot_data)

    toggle_js = [c for c in by_type["CustomJS"] if "waterfall_end" in c["attributes"]["args"]]
    assert len(toggle_js) == 1
    args = toggle_js[0]["attributes"]["args"]
    assert args["heatmap_end"] == 4
    # the top of the last pattern lies above the last experiment's position
    assert args["waterfall_end"] > 4

    bounds = [
        a["attributes"]["bounds"] for a in by_type["LinearAxis"] if "bounds" in a["attributes"]
    ]
    assert [1, 4] in bounds


def test_small_two_theta_shifts_are_not_warned(tmp_path):
    import warnings

    from datalab_app_plugin_insitu.apps.xrd.utils import process_xrd_data

    grid = np.round(np.arange(10.0, 20.0, 0.004), 6)
    intensity = np.random.default_rng(1).random(len(grid))
    np.savetxt(tmp_path / "1000001_scan.xy", np.c_[grid, intensity])
    np.savetxt(tmp_path / "1000002_scan.xy", np.c_[grid + 0.0004, intensity])  # 10% of a step
    np.savetxt(tmp_path / "1000003_scan.xy", np.c_[np.delete(grid, 100), np.delete(intensity, 100)])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data = process_xrd_data(tmp_path)
    grid_warnings = [str(w.message) for w in caught if "2θ grid" in str(w.message)]
    assert len(grid_warnings) == 1
    assert grid_warnings[0].startswith("1 of 3 patterns")
    assert "1000003_scan.xy" in grid_warnings[0]
    assert data["2D_data"].shape == (3, len(grid))


def test_waterfall_draws_earliest_pattern_last():
    plot_data = _log_mode_plot_data([1491781, 1491782, 1491783, 1491785])
    _, by_type = _plot_references(plot_data)
    sources = [
        s
        for s in by_type["ColumnDataSource"]
        if "ys" in s["attributes"]["data"] and "value" in s["attributes"]["data"]
    ]
    assert len(sources) == 1
    # colour values follow temperature, which rises with experiment number
    values = sources[0]["attributes"]["data"]["value"]
    assert list(values) == sorted(values, reverse=True)


def test_line_plot_and_waterfall_use_finer_patterns():
    from datalab_app_plugin_insitu.plotting import prepare_xrd_plot_data

    scan_numbers = [1491781, 1491782, 1491783]
    coarse_x, fine_x = np.linspace(5, 50, 20), np.linspace(5, 50, 80)
    rng = np.random.default_rng(0)
    coarse = pd.DataFrame(rng.random((3, 20)), index=scan_numbers, columns=coarse_x)
    temperatures = np.array([25.0, 50.0, 75.0])
    plot_data = prepare_xrd_plot_data(
        intensity_matrix=coarse,
        spectra_intensities=coarse,
        heatmap_x_values=coarse_x,
        time_series_data={"x": temperatures, "y": np.array(scan_numbers)},
        metadata={"num_experiments": 3},
        file_num_index=np.array(scan_numbers).reshape(-1, 1),
        sample_granularity=1,
        index_df=pd.DataFrame(
            {"file_num": scan_numbers, "exp_num": [1, 2, 3], "Temperature": temperatures}
        ),
        time_series_source="log",
        line_intensities=rng.random((3, 80)),
        line_x_values=fine_x,
    )
    assert plot_data["intensity_matrix"].shape == (3, 20)
    _, by_type = _plot_references(plot_data)
    data = [s["attributes"]["data"] for s in by_type["ColumnDataSource"]]
    line = next(d for d in data if set(d) == {"x", "intensity"})
    assert line["x"]["shape"] == [80]
    patterns = next(d for d in data if set(d) == {"intensity"})
    assert len(patterns["intensity"]) == 3 and patterns["intensity"][0]["shape"] == [80]
    waterfall = next(d for d in data if "ys" in d and "value" in d)
    assert waterfall["xs"][0]["shape"] == [80]
