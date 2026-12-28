import numpy as np
import pandas as pd
from bokeh.models import Slider, Span, Toggle
from bokeh.plotting import figure

from datalab_app_plugin_insitu.plotting import _add_animation_mode


def _plot_data(n_frames=5, n_points=20, explicit_y=True):
    spectra = np.random.default_rng(0).random((n_frames, n_points))
    plot_data = {
        "spectra_intensities": spectra.tolist(),
        "heatmap x_values": np.linspace(10, 80, n_points),
        "heatmap_y_range": {"min_y": 0.0, "max_y": 4.0},
        "index_df": pd.DataFrame(
            {"exp_num": np.arange(1, n_frames + 1), "voltage": np.linspace(3, 4, n_frames)}
        ),
    }
    if explicit_y:
        plot_data["pattern y_values"] = np.array([0.0, 0.5, 1.5, 3.0, 4.0])
    return plot_data


def test_animation_mode_adds_controls_and_markers():
    plot_data = _plot_data()
    signal, heatmap, echem = figure(), figure(), figure()

    controls = _add_animation_mode(plot_data, signal, heatmap, echem, frame_axis_label="Time (h)")

    assert controls is not None
    assert isinstance(plot_data["_animation_toggle"], Toggle)
    slider = next(c for c in controls.children if isinstance(c, Slider) and c.title == "Pattern")
    assert (slider.start, slider.end, slider.value) == (1, 5, 1)

    overlay = plot_data["animation_overlay_source"]
    assert len(overlay.data["ys"]) == 5
    assert len(set(overlay.data["color"])) == 5

    for fig in (heatmap, echem):
        spans = [r for r in fig.center if isinstance(r, Span)]
        assert len(spans) == 1
        assert spans[0].location == 0.0
        assert not spans[0].visible


def test_animation_mode_frame_positions_fall_back_to_even_spacing():
    plot_data = _plot_data(explicit_y=False)
    controls = _add_animation_mode(plot_data, figure(), figure(), figure())
    slider = next(c for c in controls.children if isinstance(c, Slider) and c.title == "Pattern")
    (slider_cb,) = slider.js_property_callbacks["change:value"]
    np.testing.assert_allclose(slider_cb.args["frame_y"], [0.0, 1.0, 2.0, 3.0, 4.0])
    assert slider_cb.args["labels"][1].startswith("Pattern 2 / 5 · Exp. # 2")


def test_animation_mode_skipped_for_single_spectrum():
    plot_data = _plot_data(n_frames=1, explicit_y=False)
    assert _add_animation_mode(plot_data, figure(), figure(), figure()) is None
    assert "_animation_toggle" not in plot_data


def test_animation_uses_line_plot_resolution_and_time_axis():
    """The patterns can be finer than the heatmap, and unevenly spaced in time."""
    from datalab_app_plugin_insitu.plotting import prepare_xrd_plot_data

    scans, times = [101, 102, 103], [0.0, 0.1, 5.0]
    coarse_x, fine_x = np.linspace(5, 50, 20), np.linspace(5, 50, 80)
    coarse = pd.DataFrame(np.ones((3, 20)), index=scans, columns=coarse_x)
    temperatures = np.array([20.0, 40.0, 60.0])
    plot_data = prepare_xrd_plot_data(
        intensity_matrix=coarse,
        spectra_intensities=coarse,
        heatmap_x_values=coarse_x,
        time_series_data={"x": temperatures, "y": np.array(scans)},
        metadata={"num_experiments": 3},
        file_num_index=np.array(scans).reshape(-1, 1),
        sample_granularity=1,
        index_df=pd.DataFrame(
            {"file_num": scans, "exp_num": [1, 2, 3], "Temperature": temperatures, "time": times}
        ),
        time_series_source="log",
        line_intensities=np.ones((3, 80)),
        line_x_values=fine_x,
    )
    controls = _add_animation_mode(plot_data, figure(), figure(), figure())

    current = plot_data["animation_current_source"].data
    assert len(current["x"]) == len(current["intensity"]) == 80
    assert all(len(ys) == 80 for ys in plot_data["animation_overlay_source"].data["ys"])
    slider = next(c for c in controls.children if isinstance(c, Slider) and c.title == "Pattern")
    (slider_cb,) = slider.js_property_callbacks["change:value"]
    np.testing.assert_allclose(slider_cb.args["frame_y"], times)
