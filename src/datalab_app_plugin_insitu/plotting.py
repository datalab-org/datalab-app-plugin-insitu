# Plotting UV-Vis module
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from bokeh.events import DoubleTap
from bokeh.layouts import column, gridplot, row
from bokeh.models import (
    Button,
    ColorBar,
    ColumnDataSource,
    CrosshairTool,
    CustomJS,
    Div,
    HoverTool,
    LinearColorMapper,
    Range1d,
    Slider,
    Span,
    TapTool,
    Toggle,
)
from bokeh.palettes import Plasma256, Viridis256
from bokeh.plotting import figure

try:
    from pydatalab.bokeh_plotting import COLORS
except ImportError:
    from bokeh.palettes import Dark2

    COLORS = Dark2[8]

# Shared colour scale for the time-series variable (temperature or voltage) across the
# waterfall lines and the time-series trace. Plasma from dark purple to orange: its
# yellows (the last quarter) are hard to see as thin lines on a white background.
TIME_SERIES_PALETTE = Plasma256[:192]
TOOLS = "pan,wheel_zoom,box_zoom,reset,save"


def _figure(**kwargs) -> figure:
    """A figure with the shared tools.

    The figures share one merged toolbar (see `create_linked_insitu_plots`), which in
    Bokeh 2.4 activates pan for dragging and leaves wheel zoom off, whatever the
    figures ask for.

    """
    return figure(tools=TOOLS, **kwargs)


def _heatmap_rows(y_values, n_rows: int, granularity: int = 1, max_gap_factor: float = 3.0):
    """Centres and heights of the heatmap's rows (as drawn), from each pattern's y position.

    The rows are placed at their patterns' actual positions (e.g. times), not
    spread evenly. With `granularity` > 1, each row pools that many consecutive
    patterns and sits at their mean position. A row extends halfway to each of its
    neighbours, but no further than `max_gap_factor` / 2 typical spacings, so gaps
    in the measurements (e.g. a pause) are left blank rather than stretched over.

    """
    y = np.asarray(y_values, dtype=float)
    groups = [y[i : i + granularity] for i in range(0, len(y), max(1, granularity))][:n_rows]
    centres = np.array([g.mean() for g in groups])
    if len(centres) < 2:
        return centres, np.ones_like(centres)
    spacing = np.abs(np.diff(centres))
    typical = float(np.median(spacing)) or 1.0
    half = np.minimum(spacing, max_gap_factor * typical) / 2
    # Positions increase with experiment number (time or experiment number)
    below = np.concatenate([[half[0]], half])
    above = np.concatenate([half, [half[-1]]])
    # The returned centre is the middle of the row's extent, which is off the
    # pattern's position when its neighbours are unevenly spaced
    return centres + (above - below) / 2, below + above


def _pattern_values(index_df: pd.DataFrame, file_nums, column: str) -> Optional[np.ndarray]:
    """The `column` value for each pattern, in pattern order (matched on file number)."""
    if index_df is None or column not in index_df or "file_num" not in index_df:
        return None
    lookup = index_df.drop_duplicates("file_num").set_index("file_num")[column]
    return lookup.reindex(list(file_nums)).to_numpy(dtype=float)


def _time_series_colour_mapper(plot_data: Dict[str, Any]) -> Optional[LinearColorMapper]:
    """A colour mapper spanning the time-series quantity, if the plot data defines one."""
    values = [
        np.asarray(v, dtype=float)
        for v in (plot_data.get("colour_values"), plot_data.get("colour_trace_values"))
        if v is not None and len(v)
    ]
    if not values:
        return None
    all_values = np.concatenate(values)
    all_values = all_values[np.isfinite(all_values)]
    if not len(all_values):
        return None
    low, high = float(all_values.min()), float(all_values.max())
    if low == high:
        high = low + 1
    return LinearColorMapper(palette=TIME_SERIES_PALETTE, low=low, high=high, nan_color="grey")


def create_linked_insitu_plots(
    plot_data,
    time_series_time_range: Dict[str, float],
    heatmap_time_range: Dict[str, float],
    plotting_label_dict: dict,
    link_plots: bool = False,
):
    shared_ranges = _create_shared_ranges(plot_data, time_series_time_range, heatmap_time_range)
    plot_data["colour_mapper"] = _time_series_colour_mapper(plot_data)
    heatmap_figure = _create_heatmap_figure(
        plot_data,
        shared_ranges,
        x_axis_label=plotting_label_dict.get("x_axis_label", "Wavelength (nm)"),
        time_series_y_axis_label=plotting_label_dict.get("time_series_y_axis_label", "Time (h)"),
    )
    signal_figure = _create_top_line_figure(
        plot_data,
        shared_ranges,
        line_y_axis_label=plotting_label_dict.get("line_y_axis_label", "Intensity (a.u.)"),
    )
    echemplot_figure = _create_echem_figure(
        plot_data,
        shared_ranges,
        time_series_x_axis_label=plotting_label_dict.get("time_series_x_axis_label", "Voltage (V)"),
        time_series_y_axis_label=plotting_label_dict.get("time_series_y_axis_label", "Time (h)"),
    )

    heatmap_figure.js_on_event(
        DoubleTap, CustomJS(args=dict(p=heatmap_figure), code="p.reset.emit()")
    )
    signal_figure.js_on_event(
        DoubleTap, CustomJS(args=dict(p=signal_figure), code="p.reset.emit()")
    )
    echemplot_figure.js_on_event(
        DoubleTap, CustomJS(args=dict(p=echemplot_figure), code="p.reset.emit()")
    )

    if link_plots:
        _link_plots(heatmap_figure, signal_figure, echemplot_figure, plot_data, plotting_label_dict)

    animation_controls = _add_animation_mode(
        plot_data,
        signal_figure,
        heatmap_figure,
        echemplot_figure,
        frame_axis_label=plotting_label_dict.get("time_series_y_axis_label", "Time (h)"),
    )

    grid = [[None, signal_figure], [echemplot_figure, heatmap_figure]]
    gp = gridplot(grid, merge_tools=True)

    toggles = [
        widget
        for widget in (plot_data.get("_waterfall_toggle"), plot_data.get("_animation_toggle"))
        if widget is not None
    ]
    header = []
    if toggles:
        header.append(row(*toggles))
    if animation_controls is not None:
        header.append(animation_controls)
    if header:
        return column(*header, gp)

    return gp


def prepare_uvvis_plot_data(
    intensity_matrix: pd.DataFrame,
    spectra_intensities: pd.DataFrame,
    wavelength: pd.Series,
    echem_data,
    metadata,
    file_num_index,
    index_df: pd.DataFrame,
    scan_time: float,
) -> Optional[Dict[str, Any]]:
    """
    Need heatmap data in two forms:
    1. Two-dimensional array for numpy.
    2. List of lists for JSON.
    """
    twoD_matrix = intensity_matrix.values

    # Grab the times and voltages for each scan from the echem data
    times = spectra_intensities.index.to_numpy()
    voltage_interp = np.interp(times, echem_data["time"], echem_data["Voltage"])
    index_df["voltage"] = voltage_interp
    first_spectrum_intensities = twoD_matrix[0, :]

    spectra_intensities = spectra_intensities.values.tolist()

    intensity_min = np.min(twoD_matrix)
    intensity_max = np.max(twoD_matrix)

    # Assume echem_data["time"] is a numpy array
    time = echem_data["time"].values
    exp_count = metadata["num_experiments"]

    # Calculate experiment numbers based on scan_time intervals
    # Increment exp_num each time we pass a scan_time interval
    exp_numbers = np.floor(time / scan_time).astype(int) + 1

    # Clip to valid experiment numbers (1 to exp_count)
    exp_numbers = np.clip(exp_numbers, 1, exp_count)

    # Convert time from seconds to hours
    time_h = time / 3600.0

    echem_data = {
        "Voltage": echem_data["Voltage"].values,
        "time": time_h,
        "exp_num": exp_numbers,
    }

    time_range_h = {
        "min_y": metadata["time_range"]["min_y"] / 3600.0,
        "max_y": metadata["time_range"]["max_y"] / 3600.0,
    }

    # Convert heatmap y_values (spectra times) to hours
    heatmap_y_values_h = intensity_matrix.index / 3600.0

    return {
        "heatmap x_values": wavelength,  # ppm_values
        "heatmap y_values": heatmap_y_values_h,
        # Every pattern's position, where the heatmap may only show some of them
        "pattern y_values": times / 3600.0,
        "num_experiments": metadata["num_experiments"],
        "spectra_intensities": spectra_intensities,
        "intensity_matrix": twoD_matrix,
        "y_range": time_range_h,
        "heatmap_y_range": time_range_h,  # For UVVis, heatmap uses same range as data
        "first_spectrum_intensities": first_spectrum_intensities,
        "intensity_min": intensity_min,
        "intensity_max": intensity_max,
        "time_series_data": echem_data,
        "file_num_index": file_num_index,
        "index_df": index_df,  # DataFrame with index and exp_num columns
        "colour_values": np.asarray(voltage_interp, dtype=float),
        "colour_trace_values": np.asarray(echem_data["Voltage"], dtype=float),
        "colour_label": "Voltage (V)",
    }


def prepare_xrd_plot_data(
    intensity_matrix: pd.DataFrame,
    spectra_intensities: pd.DataFrame,
    heatmap_x_values: pd.Series,
    time_series_data,
    metadata,
    file_num_index,
    sample_granularity,
    index_df: pd.DataFrame,
    time_series_source="log",
    line_intensities=None,
    line_x_values=None,
    y_axis: str = "time",
) -> Dict[str, Any]:
    """Collect the data for `create_linked_insitu_plots`.

    `line_intensities` and `line_x_values` optionally give the individual patterns
    (line plot and waterfall) a finer x-axis than the heatmap's; one row per pattern,
    in the same order as `spectra_intensities`.

    `y_axis` is "time" (hours) or "exp_num" (experiment number). Temperature logs
    can only use time if `index_df` has a "time" column (hours); otherwise they fall
    back to experiment numbers. Against experiment number, electrochemistry between
    two patterns is drawn between their rows (time is interpolated piecewise), so
    sparse diffraction (e.g. a burst every few months) isn't lost in long gaps.

    """
    if line_intensities is not None and line_x_values is not None:
        line_intensities = pd.DataFrame(
            np.asarray(line_intensities), index=spectra_intensities.index
        )
        spectra_intensities = line_intensities
    else:
        line_x_values = heatmap_x_values
    intensity_matrix = intensity_matrix.values
    first_spectrum_intensities = spectra_intensities.values[0, :]

    intensity_min = np.min(intensity_matrix)
    intensity_max = np.max(intensity_matrix)
    if time_series_source == "log":
        exp_numbers = np.arange(1, len(time_series_data["x"]) + 1)
        pattern_times = (
            _pattern_values(index_df, spectra_intensities.index, "time")
            if y_axis == "time"
            else None
        )
        if pattern_times is not None and not np.isnan(pattern_times).any():
            # Against time (h): the log's rows and the patterns are the same scans
            log_times = _pattern_values(index_df, time_series_data["y"], "time")
            time_series_data = {
                "x": time_series_data["x"],
                "y": log_times,
                "exp_num": exp_numbers,
                "filenum": time_series_data["y"],
            }
            y_range = {"min_y": float(np.min(log_times)), "max_y": float(np.max(log_times))}
            heatmap_y_values = pattern_times
        else:
            time_series_data = {
                "x": time_series_data["x"],
                "y": exp_numbers,
                "exp_num": exp_numbers,
                # We aren't actually plotting by filenum for xrd data
                "filenum": time_series_data["y"],
            }
            y_range = {"min_y": 1, "max_y": int(exp_numbers.max())}
            # Experiment numbers, matching the heatmap's y-axis (the index holds scan numbers)
            heatmap_y_values = np.arange(1, len(spectra_intensities) + 1)
        heatmap_y_range = {
            "min_y": float(np.min(heatmap_y_values)),
            "max_y": float(np.max(heatmap_y_values)),
        }
        colour_values = _pattern_values(index_df, spectra_intensities.index, "Temperature")
        colour_trace_values = np.asarray(time_series_data["x"], dtype=float)
        colour_label = "Temperature (°C)"

    elif time_series_source == "echem":
        # Convert time from seconds to hours
        time_h = time_series_data["time"].values / 3600.0
        time_series_data = {
            "Voltage": time_series_data["Voltage"].values,
            "time": time_h,
            "scan_number": time_series_data["scan_number"],
            "exp_num": time_series_data["exp_num"],
        }

        pattern_times = _pattern_values(index_df, spectra_intensities.index, "Time")
        if pattern_times is None or np.isnan(pattern_times).any():
            pattern_times = index_df["Time"].values
        pattern_times = np.asarray(pattern_times, dtype=float) / 3600.0

        if y_axis == "exp_num" and len(pattern_times) > 1:
            exp_numbers = np.arange(1, len(pattern_times) + 1, dtype=float)
            # Each echem point sits between the experiments measured either side of it;
            # beyond the first and last pattern it is kept within half an experiment
            positions = np.interp(time_h, pattern_times, exp_numbers)
            before, after = time_h < pattern_times[0], time_h > pattern_times[-1]
            first_span = pattern_times[1] - pattern_times[0] or 1.0
            last_span = pattern_times[-1] - pattern_times[-2] or 1.0
            positions[before] = 1 - np.minimum(
                (pattern_times[0] - time_h[before]) / first_span, 0.5
            )
            positions[after] = len(pattern_times) + np.minimum(
                (time_h[after] - pattern_times[-1]) / last_span, 0.5
            )
            time_series_data["y"] = positions
            heatmap_y_values = exp_numbers
            y_range = {"min_y": float(positions.min()), "max_y": float(positions.max())}
        else:
            heatmap_y_values = pattern_times
            y_range = {"min_y": time_h.min(), "max_y": time_h.max()}

        heatmap_y_range = {
            "min_y": float(np.min(heatmap_y_values)),
            "max_y": float(np.max(heatmap_y_values)),
        }
        colour_values = _pattern_values(index_df, spectra_intensities.index, "voltage")
        colour_trace_values = np.asarray(time_series_data["Voltage"], dtype=float)
        colour_label = "Voltage (V)"

    if time_series_source == "log":
        y_axis = (
            "time"
            if "exp_num" in time_series_data
            and not np.array_equal(time_series_data["y"], time_series_data["exp_num"])
            else "exp_num"
        )
    else:
        y_axis = "exp_num" if "y" in time_series_data else "time"

    return {
        "y_axis": y_axis,  # what the shared y-axis shows: "time" (h) or "exp_num"
        "heatmap x_values": heatmap_x_values,  # ppm_values
        "heatmap y_values": heatmap_y_values,  # times for echem, exp numbers for log
        "num_experiments": metadata["num_experiments"],
        # The individual patterns, for the line plot and waterfall
        "spectra_intensities": spectra_intensities.values,
        "line x_values": np.asarray(line_x_values),
        "intensity_matrix": intensity_matrix,
        "y_range": y_range,
        "heatmap_y_range": heatmap_y_range,
        "first_spectrum_intensities": first_spectrum_intensities,
        "intensity_min": intensity_min,
        "intensity_max": intensity_max,
        "time_series_data": time_series_data,
        "file_num_index": file_num_index,
        "index_df": index_df,
        "sample_granularity": sample_granularity,
        "colour_values": colour_values,
        "colour_trace_values": colour_trace_values,
        "colour_label": colour_label,
    }


def _create_shared_ranges(
    plot_data: Dict[str, Any],
    time_series_time_range: Dict[str, float],
    heatmap_time_range: Dict[str, float],
) -> Dict[str, Range1d]:
    """
    Create shared range objects for linking multiple plots.

    Args:
        plot_data: Dictionary containing prepared plot data

    Returns:
        Dict[str, Range1d]: Dictionary of shared range objects
    """
    # Different range behaviour for if we are plotting by time or by experiment number (xrd is by exp number, uv-vis and nmr are by time)

    overall_min_time = min(time_series_time_range["min_y"], heatmap_time_range["min_y"])
    overall_max_time = max(time_series_time_range["max_y"], heatmap_time_range["max_y"])
    y_range = {"min_y": overall_min_time, "max_y": overall_max_time}
    intensity_min = np.min(plot_data["intensity_matrix"])
    intensity_max = np.max(plot_data["intensity_matrix"])
    shared_y_range = Range1d(start=y_range["min_y"], end=y_range["max_y"])

    shared_x_range = Range1d(
        start=min(plot_data["heatmap x_values"]), end=max(plot_data["heatmap x_values"])
    )

    intensity_range = Range1d(start=intensity_min, end=intensity_max)

    return {
        "shared_y_range": shared_y_range,
        "shared_x_range": shared_x_range,
        "intensity_range": intensity_range,
    }


def _create_heatmap_figure(
    plot_data: Dict[str, Any], ranges: Dict[str, Range1d], x_axis_label, time_series_y_axis_label
) -> figure:
    """
    Create the heatmap figure component.

    Args:
        plot_data: Dictionary containing prepared plot data
        ranges: Dictionary of shared range objects

    Returns:
        figure: Configured Bokeh heatmap figure
    """
    heatmap_x_values = plot_data["heatmap x_values"]
    intensity_matrix = plot_data["intensity_matrix"]
    heatmap_y_range = plot_data["heatmap_y_range"]
    intensity_min = plot_data["intensity_min"]
    intensity_max = plot_data["intensity_max"]

    heatmap_figure = _figure(
        x_axis_label=x_axis_label,
        x_range=ranges["shared_x_range"],
        y_range=ranges["shared_y_range"],
        height=400,
        min_border_left=5,
    )
    # The time-series plot to the left shares (and labels) this y-axis
    heatmap_figure.yaxis.visible = False

    color_mapper = LinearColorMapper(palette="Viridis256", low=intensity_min, high=intensity_max)
    # Looked up by _link_plots (the figure may hold other colour mappers too)
    plot_data["heatmap_color_mapper"] = color_mapper

    # One single-row image per (pooled) pattern, each at its own position and
    # height, so the heatmap lines up with the waterfall and the time series even
    # when the patterns aren't evenly spaced (e.g. against time)
    time_points = len(intensity_matrix)
    row_centres, row_heights = _heatmap_rows(
        plot_data["heatmap y_values"],
        time_points,
        granularity=plot_data.get("sample_granularity", 1) or 1,
    )
    x_min = float(min(heatmap_x_values))
    x_width = float(abs(max(heatmap_x_values) - min(heatmap_x_values)))
    image_source = ColumnDataSource(
        data={
            "image": [np.asarray(row, dtype=np.float32).reshape(1, -1) for row in intensity_matrix],
            "x": [x_min] * time_points,
            "y": (row_centres - row_heights / 2).tolist(),
            "dw": [x_width] * time_points,
            "dh": row_heights.tolist(),
        }
    )
    heatmap_renderer = heatmap_figure.image(
        image="image",
        x="x",
        y="y",
        dw="dw",
        dh="dh",
        source=image_source,
        color_mapper=color_mapper,
        level="image",
    )

    if time_points > 0:
        times = row_centres
        # experiment_numbers = np.arange(1, time_points + 1)
        experiment_numbers = plot_data["file_num_index"].flatten().tolist()
        heatmap_index_df = (
            plot_data["index_df"].reset_index().set_index("file_num").loc[experiment_numbers]
        )
        data = {
            "x": [(max(heatmap_x_values) + min(heatmap_x_values)) / 2] * time_points,
            "y": times,
            "width": [abs(max(heatmap_x_values) - min(heatmap_x_values))] * time_points,
            "height": row_heights,
            "file_num": experiment_numbers,
            "scan_number": plot_data["file_num_index"][:, 0],
        }

        for col in heatmap_index_df.columns:
            data[col] = heatmap_index_df[col].values
        source = ColumnDataSource(data=data)

        rects = heatmap_figure.rect(
            x="x",
            y="y",
            width="width",
            height="height",
            source=source,
            fill_alpha=0,
            line_alpha=0,
        )

        hover_tool = HoverTool(
            renderers=[rects],
            tooltips=[("Exp. #", "@exp_num")],
            mode="mouse",
            point_policy="follow_mouse",
        )

        heatmap_figure.add_tools(hover_tool)

        plot_data["heatmap_source"] = source

    heatmap_color_bar = ColorBar(color_mapper=color_mapper, label_standoff=12)
    heatmap_figure.add_layout(heatmap_color_bar, "right")

    # Add waterfall overlay of actual pattern lines at their true y-positions
    heatmap_y_values = plot_data.get("pattern y_values", plot_data["heatmap y_values"])
    spectra = plot_data["spectra_intensities"]  # the individual patterns
    waterfall_x = plot_data.get("line x_values", heatmap_x_values)
    sample_granularity = plot_data.get("sample_granularity", 1) or 1
    n_patterns = len(spectra)
    enable_waterfall = plot_data.get("enable_waterfall", True)
    if enable_waterfall and n_patterns > 0:
        y_span = heatmap_y_range["max_y"] - heatmap_y_range["min_y"]
        # Scale each normalized pattern to a fraction of the average y-spacing
        scale = 100 * y_span / n_patterns

        # Compute global min/max across all raw spectra for normalisation
        all_spectra = np.array(spectra)
        spec_max = np.max(all_spectra)

        # float32 numpy arrays are sent to the browser as binary, not JSON lists
        x_array = np.asarray(waterfall_x, dtype=np.float32)

        colour_mapper = plot_data.get("colour_mapper")
        colour_values = plot_data.get("colour_values")
        if colour_values is None or len(colour_values) != n_patterns:
            colour_mapper = None

        xs = []
        ys = []
        values = []
        # Bokeh draws the lines in order, so go from the last pattern to the first:
        # each line then sits in front of the (higher) ones after it, as in a
        # conventional waterfall
        for i in reversed(range(0, n_patterns, sample_granularity)):
            row = np.array(spectra[i])
            if spec_max > 0:
                normalized = row / spec_max
            else:
                normalized = np.zeros_like(row)

            y_base = float(
                heatmap_y_values.iloc[i]
                if hasattr(heatmap_y_values, "iloc")
                else heatmap_y_values[i]
            )
            y_line = y_base + normalized * scale
            xs.append(x_array)
            ys.append(y_line.astype(np.float32))
            if colour_mapper is not None and colour_values is not None:
                values.append(float(colour_values[i]))

        # The lines rise above their experiment's position, so in waterfall mode the
        # y-range is extended to show the top of the highest one (e.g. the last)
        waterfall_top = max((float(np.max(y)) for y in ys), default=heatmap_y_range["max_y"])
        waterfall_data = {"xs": xs, "ys": ys}
        line_color: Any = "black"
        if colour_mapper is not None:
            waterfall_data["value"] = values
            line_color = {"field": "value", "transform": colour_mapper}
        waterfall_source = ColumnDataSource(data=waterfall_data)
        waterfall_renderer = heatmap_figure.multi_line(
            xs="xs",
            ys="ys",
            source=waterfall_source,
            line_color=line_color,
            line_width=1,
            line_alpha=0.8,
            level="glyph",
            visible=False,
        )
        waterfall_color_bar = None
        if colour_mapper is not None:
            waterfall_color_bar = ColorBar(
                color_mapper=colour_mapper,
                label_standoff=12,
                title=plot_data.get("colour_label", ""),
                visible=False,
            )
            heatmap_figure.add_layout(waterfall_color_bar, "right")

        # Toggle to switch between heatmap and waterfall views
        toggle = Toggle(label="Show waterfall", active=False, width=150)
        toggle.js_on_change(
            "active",
            CustomJS(
                args=dict(
                    heatmap=heatmap_renderer,
                    waterfall=waterfall_renderer,
                    toggle=toggle,
                    heatmap_bar=heatmap_color_bar,
                    waterfall_bar=waterfall_color_bar,
                    y_range=ranges["shared_y_range"],
                    heatmap_end=ranges["shared_y_range"].end,
                    waterfall_end=max(waterfall_top, ranges["shared_y_range"].end),
                ),
                code="""
                    const end = toggle.active ? waterfall_end : heatmap_end;
                    y_range.end = end;
                    y_range.reset_end = end;
                    heatmap.visible = !toggle.active;
                    waterfall.visible = toggle.active;
                    heatmap_bar.visible = !toggle.active;
                    if (waterfall_bar) { waterfall_bar.visible = toggle.active; }
                    toggle.label = toggle.active ? "Show heatmap" : "Show waterfall";
                """,
            ),
        )
        plot_data["_waterfall_toggle"] = toggle

    heatmap_figure.grid.grid_line_width = 0

    return heatmap_figure


def _create_top_line_figure(
    plot_data: Dict[str, Any], ranges: Dict[str, Range1d], line_y_axis_label
) -> figure:
    """
    Create the UV-Vis line plot figure component.

    Args:
        plot_data: Dictionary containing prepared plot data
        ranges: Dictionary of shared range objects

    Returns:
        figure: Configured Bokeh line figure with data source
    """
    line_x_values = plot_data.get("line x_values", plot_data["heatmap x_values"])
    first_spectrum_intensities = np.asarray(plot_data["spectra_intensities"][0])

    line_source = ColumnDataSource(
        data={
            "x": np.asarray(line_x_values, dtype=np.float32),
            "intensity": first_spectrum_intensities.astype(np.float32),
        }
    )

    clicked_spectra_source = ColumnDataSource(
        data={"x": [], "intensity": [], "label": [], "color": []}
    )

    plot_figure = _figure(
        y_axis_label=line_y_axis_label,
        aspect_ratio=2,
        x_range=ranges["shared_x_range"],
        y_range=ranges["intensity_range"],
    )

    plot_figure.line(
        x="x",
        y="intensity",
        source=line_source,
        line_width=1,
        color="grey",
    )

    plot_figure.multi_line(
        xs="x",
        ys="intensity",
        source=clicked_spectra_source,
        line_color="color",
        line_width=1,
        legend_field="label",
    )

    plot_figure.legend.click_policy = "hide"
    plot_figure.legend.location = "top_right"

    plot_data["line_source"] = line_source
    plot_data["clicked_spectra_source"] = clicked_spectra_source
    return plot_figure


def _create_echem_figure(
    plot_data: Dict[str, Any],
    ranges: Dict[str, Range1d],
    time_series_x_axis_label,
    time_series_y_axis_label,
) -> figure:
    """
    Create the electrochemical data figure component.

    Args:
        plot_data: Dictionary containing prepared plot data
        ranges: Dictionary of shared range objects

    Returns:
        figure: Configured Bokeh electrochemical figure
    """
    echem_data = plot_data["time_series_data"]

    echemplot_figure = _figure(
        x_axis_label=time_series_x_axis_label,
        y_axis_label=time_series_y_axis_label,
        y_range=ranges["shared_y_range"],
        height=400,
        width=250,
    )
    colour_mapper = plot_data.get("colour_mapper")

    echemplot_figure.xaxis.ticker.desired_num_ticks = 4
    # Ticks stop at the last experiment, even when the waterfall extends the range
    echemplot_figure.yaxis.bounds = (ranges["shared_y_range"].start, ranges["shared_y_range"].end)

    if echem_data and "Voltage" in echem_data and "time" in echem_data:
        times = np.array(echem_data["time"])
        # Against experiment number, "y" holds each point's position between patterns
        positions = np.array(echem_data["y"]) if "y" in echem_data else times
        voltages = np.array(echem_data["Voltage"])

        time_range = plot_data["y_range"]
        time_span = time_range["max_y"] - time_range["min_y"]

        exp_numbers = echem_data["exp_num"]

        # The xrd route where you have scan numbers
        if "scan_number" in echem_data:
            echem_source = ColumnDataSource(
                data={
                    "y": positions,
                    "x": voltages,
                    "exp_num": exp_numbers,
                    "time": times,
                    "voltage": voltages,
                    "scan_number": np.array(echem_data["scan_number"]),
                }
            )
            hover_tool = HoverTool(
                tooltips=[
                    ("Exp. #", "@exp_num{0}"),
                    ("Time (h)", "@time{0.00}"),
                    ("Voltage (V)", "@x{0.000}"),
                    ("Scan #", "@scan_number{0}"),
                ],
                mode="hline",
                point_policy="snap_to_data",
            )
        # The UV-Vis route where there is no scan number
        # TODO (ben smith) add the filenumber to uvvis
        else:
            echem_source = ColumnDataSource(
                data={
                    "y": times,
                    "x": voltages,
                    "exp_num": exp_numbers,
                    "time": times,
                    "voltage": voltages,
                }
            )
            hover_tool = HoverTool(
                tooltips=[
                    ("Exp. #", "@exp_num{0}"),
                    ("Time (h)", "@y{0.00}"),
                    ("Voltage (V)", "@x{0.000}"),
                ],
                mode="hline",
                point_policy="snap_to_data",
            )

        trace = echemplot_figure.line(
            x="x",
            y="y",
            source=echem_source,
            color="lightgrey" if colour_mapper else COLORS[1],
        )
        if colour_mapper is not None:
            _add_coloured_segments(echemplot_figure, voltages, positions, colour_mapper)
        hover_tool.renderers = [trace]
        echemplot_figure.add_tools(hover_tool)

    elif echem_data and "x" in echem_data and "y" in echem_data:
        # Handle alternate pathway for echem data
        times = np.array(echem_data["y"])
        voltages = np.array(echem_data["x"])

        if "exp_num" in echem_data:
            exp_numbers = np.asarray(echem_data["exp_num"])
        else:
            time_range = plot_data["y_range"]
            time_span = time_range["max_y"] - time_range["min_y"]
            exp_count = plot_data["num_experiments"]
            exp_numbers = np.floor(((times - time_range["min_y"]) / time_span) * exp_count) + 1
            exp_numbers = np.clip(exp_numbers, 1, exp_count)
        echem_source = ColumnDataSource(
            data={
                "y": times,
                "exp_num": exp_numbers,
                "file_num": echem_data["filenum"],
                "Temperature": voltages,
                # Used by the labels of clicked patterns when plotting against time
                **({"time": times} if plot_data.get("y_axis") == "time" else {}),
            }
        )

        trace = echemplot_figure.line(
            x="Temperature",
            y="y",
            source=echem_source,
            color="lightgrey" if colour_mapper else COLORS[0],
        )
        if colour_mapper is not None:
            _add_coloured_segments(echemplot_figure, voltages, times, colour_mapper)

        against_time = not np.array_equal(times, exp_numbers)
        hover_tool = HoverTool(
            tooltips=[
                ("Exp. #", "@exp_num{0}"),
                *([("Time (h)", "@y{0.00}")] if against_time else []),
                ("File #", "@file_num{0}"),
                ("Temperature (°C)", "@Temperature{0.000}"),
            ],
            mode="hline",
            point_policy="snap_to_data",
            renderers=[trace],
        )
        echemplot_figure.add_tools(hover_tool)
    else:
        raise ValueError(
            "Time series data must contain either ('Voltage' and 'time') or ('x' and 'y') keys."
        )

    plot_data["echem_source"] = echem_source
    return echemplot_figure


def _add_coloured_segments(
    fig: figure, x, y, colour_mapper: LinearColorMapper, max_segments: int = 5000
) -> None:
    """Draw the trace (x, y) as segments coloured by their x value.

    Bokeh lines are a single colour, so the colour is drawn as segments over the
    plain line (which keeps the hover tool). Long traces (e.g. dense
    electrochemistry) are thinned to `max_segments` for display.

    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return
    step = max(1, (len(x) - 1) // max_segments)
    idx = np.arange(0, len(x), step)
    if idx[-1] != len(x) - 1:
        idx = np.append(idx, len(x) - 1)
    x0, x1, y0, y1 = x[idx[:-1]], x[idx[1:]], y[idx[:-1]], y[idx[1:]]
    source = ColumnDataSource(data={"x0": x0, "x1": x1, "y0": y0, "y1": y1, "value": (x0 + x1) / 2})
    fig.segment(
        x0="x0",
        y0="y0",
        x1="x1",
        y1="y1",
        source=source,
        line_width=2,
        line_color={"field": "value", "transform": colour_mapper},
    )


def _frame_y_values(plot_data: Dict[str, Any], n_frames: int) -> np.ndarray:
    """Return the position of each spectrum on the shared y-axis.

    Falls back to evenly spacing the spectra over the heatmap range when the
    caller has not provided explicit positions.
    """
    y_values = plot_data.get("pattern y_values", plot_data.get("heatmap y_values"))
    if y_values is not None and len(y_values) == n_frames:
        return np.asarray(y_values, dtype=float)
    heatmap_y_range = plot_data["heatmap_y_range"]
    return np.linspace(heatmap_y_range["min_y"], heatmap_y_range["max_y"], n_frames)


def _frame_labels(
    plot_data: Dict[str, Any], frame_y: np.ndarray, frame_axis_label: str
) -> list[str]:
    """Build a short human-readable description of each animation frame."""
    n_frames = len(frame_y)
    index_df = plot_data.get("index_df")
    if index_df is not None and len(index_df) == n_frames:
        index_df = index_df.reset_index(drop=True)
    else:
        index_df = None

    labels = []
    for i, y in enumerate(frame_y):
        parts = [f"Pattern {i + 1} / {n_frames}"]
        if index_df is not None and "exp_num" in index_df:
            parts.append(f"Exp. # {index_df['exp_num'].iloc[i]}")
        parts.append(f"{frame_axis_label}: {y:.3g}")
        if index_df is not None:
            if "Temperature" in index_df:
                parts.append(f"{index_df['Temperature'].iloc[i]:.1f} °C")
            if "voltage" in index_df:
                parts.append(f"{index_df['voltage'].iloc[i]:.3f} V")
        labels.append(" · ".join(parts))
    return labels


def _add_animation_mode(
    plot_data: Dict[str, Any],
    signal_figure: figure,
    heatmap_figure: figure,
    echemplot_figure: figure,
    frame_axis_label: str = "Time (h)",
):
    """Add an "animate experiment" mode to the linked plots.

    When the mode is enabled, every spectrum is drawn semi-transparently in the
    top line plot (coloured by acquisition order), and the current spectrum is
    drawn on top in bold. Play/pause, a frame slider and a speed control step
    through the experiment, with a horizontal marker tracking the current
    frame on the heatmap and time series plots.

    The animation runs entirely in the browser, so it works in standalone
    Bokeh output as well as inside *datalab*.

    Returns:
        The row of animation controls (hidden until the mode is enabled),
        or `None` if there are too few spectra to animate. The mode toggle is
        stored in `plot_data["_animation_toggle"]`.
    """
    spectra = plot_data["spectra_intensities"]
    n_frames = len(spectra)
    if n_frames < 2:
        return None

    # The individual patterns can be finer than the heatmap
    x_values = np.asarray(
        plot_data.get("line x_values", plot_data["heatmap x_values"]), dtype=np.float32
    )
    frame_y = _frame_y_values(plot_data, n_frames)
    frame_labels = _frame_labels(plot_data, frame_y, frame_axis_label)

    palette_idx = np.linspace(0, len(Viridis256) - 1, n_frames).astype(int)
    overlay_source = ColumnDataSource(
        data={
            # The x-values are shared by every spectrum, so they are only sent
            # once and expanded in the browser when the mode is first enabled
            "xs": [[] for _ in range(n_frames)],
            "ys": [np.asarray(s, dtype=np.float32) for s in spectra],
            "color": [Viridis256[i] for i in palette_idx],
        }
    )
    overlay_renderer = signal_figure.multi_line(
        xs="xs",
        ys="ys",
        line_color="color",
        line_alpha=0.15,
        line_width=1,
        source=overlay_source,
        visible=False,
    )

    current_source = ColumnDataSource(
        data={"x": x_values, "intensity": np.asarray(spectra[0], dtype=np.float32)}
    )
    current_renderer = signal_figure.line(
        x="x",
        y="intensity",
        source=current_source,
        line_color="black",
        line_width=2,
        visible=False,
    )

    spans = []
    for fig in (heatmap_figure, echemplot_figure):
        span = Span(
            location=float(frame_y[0]),
            dimension="width",
            line_color="red",
            line_width=2,
            line_dash="dashed",
            visible=False,
        )
        fig.add_layout(span)
        spans.append(span)

    frame_slider = Slider(
        start=1, end=n_frames, value=1, step=1, title="Pattern", width=300, visible=False
    )
    speed_slider = Slider(
        start=1, end=30, value=10, step=1, title="Speed (patterns/s)", width=180, visible=False
    )
    play_button = Button(label="▶ Play", width=90, visible=False)
    frame_div = Div(text=frame_labels[0], visible=False, style={"white-space": "nowrap"})
    mode_toggle = Toggle(label="Animate experiment", active=False, width=150)

    update_frame = CustomJS(
        args=dict(
            slider=frame_slider,
            overlay=overlay_source,
            current=current_source,
            spans=spans,
            frame_y=frame_y.tolist(),
            labels=frame_labels,
            div=frame_div,
        ),
        code="""
            const i = Math.round(slider.value) - 1;
            current.data = {x: current.data.x, intensity: overlay.data.ys[i]};
            for (const span of spans) {
                span.location = frame_y[i];
            }
            div.text = labels[i];
        """,
    )
    frame_slider.js_on_change("value", update_frame)

    # Timer state lives on `window`, keyed by the button's model id so that
    # several in situ blocks on one page animate independently.
    stop_js = """
        const store = (window._insituAnimation = window._insituAnimation || {});
        const state = store[play.id];
        if (state) {
            clearTimeout(state.timer);
            delete store[play.id];
        }
        play.label = "▶ Play";
    """

    play_button.js_on_click(
        CustomJS(
            args=dict(play=play_button, slider=frame_slider, speed=speed_slider),
            code="""
                const store = (window._insituAnimation = window._insituAnimation || {});
                if (store[play.id]) {
                    clearTimeout(store[play.id].timer);
                    delete store[play.id];
                    play.label = "▶ Play";
                    return;
                }
                if (slider.value >= slider.end) {
                    slider.value = slider.start;
                }
                const state = {timer: null};
                store[play.id] = state;
                play.label = "❚❚ Pause";
                const tick = () => {
                    if (store[play.id] !== state) return;
                    if (slider.value >= slider.end) {
                        delete store[play.id];
                        play.label = "▶ Play";
                        return;
                    }
                    slider.value = slider.value + 1;
                    state.timer = setTimeout(tick, 1000 / speed.value);
                };
                state.timer = setTimeout(tick, 1000 / speed.value);
            """,
        )
    )

    mode_toggle.js_on_change(
        "active",
        CustomJS(
            args=dict(
                toggle=mode_toggle,
                play=play_button,
                overlay=overlay_source,
                current=current_source,
                renderers=[overlay_renderer, current_renderer],
                spans=spans,
                controls=[play_button, frame_slider, speed_slider, frame_div],
            ),
            code=f"""
                const on = toggle.active;
                if (on && overlay.data.xs.length && overlay.data.xs[0].length === 0) {{
                    overlay.data = {{...overlay.data, xs: overlay.data.ys.map(() => current.data.x)}};
                }}
                for (const r of renderers) r.visible = on;
                for (const s of spans) s.visible = on;
                for (const c of controls) c.visible = on;
                if (!on) {{
                    {stop_js}
                }}
            """,
        ),
    )

    plot_data["_animation_toggle"] = mode_toggle
    plot_data["animation_overlay_source"] = overlay_source
    plot_data["animation_current_source"] = current_source

    return row(play_button, frame_slider, speed_slider, frame_div)


def _link_plots(
    heatmap_figure: figure,
    uvvisplot_figure: figure,
    echemplot_figure: figure,
    plot_data: Dict[str, Any],
    plotting_label_dict: dict,
) -> None:
    """
    Link the plots together with interactive tools and callbacks.

    Args:
        heatmap_figure: The heatmap figure component
        uvvisplot_figure: The UV-Vis line plot figure component
        echemplot_figure: The electrochemical figure component
        plot_data: Dictionary containing prepared plot data
    """
    line_source = plot_data["line_source"]
    clicked_spectra_source = plot_data["clicked_spectra_source"]
    ppm_values = plot_data["heatmap x_values"]
    # The individual patterns and their x-axis, stored once (as binary arrays) and
    # shared by every callback, rather than copied into each as JSON
    patterns = ColumnDataSource(
        data={
            "intensity": [
                np.asarray(row, dtype=np.float32) for row in plot_data["spectra_intensities"]
            ]
        }
    )
    line_x = ColumnDataSource(
        data={
            "x": np.asarray(
                plot_data.get("line x_values", plot_data["heatmap x_values"]), dtype=np.float32
            )
        }
    )
    intensity_matrix = plot_data["intensity_matrix"]
    heatmap_source = plot_data.get("heatmap_source")

    crosshair = CrosshairTool(dimensions="width", line_color="grey")
    heatmap_figure.add_tools(crosshair)
    echemplot_figure.add_tools(crosshair)
    hover = next((tool for tool in heatmap_figure.tools if isinstance(tool, HoverTool)), None)
    if hover:
        index_df_source = ColumnDataSource(plot_data["index_df"].reset_index(drop=True))
        hover.callback = CustomJS(
            args=dict(
                line_source=line_source,
                patterns=patterns,
                line_x=line_x,
                heatmap_source=heatmap_source,
                index_df_source=index_df_source,
            ),
            code="""
                    const geometry = cb_data['geometry'];

                    let closestIndex = 0;
                    let minDistance = Infinity;
                    for (let i = 0; i < heatmap_source.data.y.length; i++) {
                        const distance = Math.abs(heatmap_source.data.y[i] - geometry.y);
                        if (distance < minDistance) {
                            minDistance = distance;
                            closestIndex = i;
                        }
                    }

                    const fileNum = heatmap_source.data.file_num[closestIndex];

                    const df_data = index_df_source.data;

                    // Find index in index_df_source where file_num matches
                    let dfIndex = -1;
                    for (let i = 0; i < df_data.file_num.length; i++) {
                        if (df_data.file_num[i] === fileNum) {
                            dfIndex = i;
                            break;
                        }
                    }

                    const data = line_source.data;
                    data['intensity'] = patterns.data.intensity[dfIndex];
                    line_source.change.emit();
                """,
        )

        leave_callback = CustomJS(
            args=dict(line_source=line_source),
            code="""
                var data = line_source.data;
                data['intensity'] = [];  // Clear the intensity data
                line_source.change.emit();
            """,
        )

        heatmap_figure.js_on_event("mouseleave", leave_callback)

    if heatmap_source:
        tap_tool = TapTool()
        heatmap_figure.add_tools(tap_tool)
        tap_callback = CustomJS(
            args=dict(
                heatmap_source=heatmap_source,
                clicked_spectra_source=clicked_spectra_source,
                patterns=patterns,
                line_x=line_x,
                colors=COLORS,
                label_template=plotting_label_dict["label_source"]["label_template"],
                label_fields=plotting_label_dict["label_source"]["label_field_map"],
            ),
            code="""
                    const indices = cb_obj.indices;
                    if (indices.length === 0) return;

                    const index = indices[0];
                    const exp_num = heatmap_source.data.exp_num[index];
                    const exp_index = heatmap_source.data.index[index];
                    const values = { exp_num: exp_num };
                    for (const key in label_fields) {
                        if (key !== "exp_num") {
                            const field = label_fields[key];
                            const val = heatmap_source.data[field][index];
                            // Optional formatting
                            if (key === "hours") {
                                values[key] = val.toFixed(2);
                            } else if (key === "time") {
                                values[key] = val.toFixed(0);
                            } else if (key === "voltage" || key === "temperature") {
                                values[key] = val.toFixed(3);
                            } else {
                                values[key] = val;
                            }
                        }
                    }

                    // Format the label string using the template
                    let label = label_template;
                    for (const key in values) {
                        label = label.replace(`{${key}}`, values[key]);
                    }

                    const existing_labels = clicked_spectra_source.data.label;
                    if (existing_labels.includes(label)) return;

                    const color_index = existing_labels.length % colors.length;

                    const new_xs = [...clicked_spectra_source.data['x']];
                    const new_ys = [...clicked_spectra_source.data.intensity];
                    const new_labels = [...clicked_spectra_source.data.label];
                    const new_colors = [...clicked_spectra_source.data.color];

                    new_xs.push(line_x.data.x);
                    new_ys.push(patterns.data.intensity[exp_index]);
                    new_labels.push(label);
                    new_colors.push(colors[color_index]);

                    clicked_spectra_source.data = {
                        'x': new_xs,
                        'intensity': new_ys,
                        'label': new_labels,
                        'color': new_colors
                    };

                    clicked_spectra_source.change.emit();
                """,
        )

        heatmap_source.selected.js_on_change("indices", tap_callback)

    heatmap_figure.x_range.js_on_change(
        "start",
        CustomJS(
            args=dict(
                color_mapper=plot_data["heatmap_color_mapper"],
                intensity_matrix=intensity_matrix.tolist(),
                ppm_array=ppm_values.tolist(),
                global_min=np.min(intensity_matrix),
                global_max=np.max(intensity_matrix),
            ),
            code="""
                    const start_index = ppm_array.findIndex(ppm => ppm <= cb_obj.end);
                    const end_index = ppm_array.findIndex(ppm => ppm <= cb_obj.start);

                    if (start_index < 0 || end_index < 0 || start_index >= ppm_array.length || end_index >= ppm_array.length) {
                        color_mapper.low = global_min;
                        color_mapper.high = global_max;
                        return;
                    }

                    if (Math.abs(end_index - start_index) < 5) {
                        return;
                    }

                    let min_intensity = Infinity;
                    let max_intensity = -Infinity;

                    for (let i = 0; i < intensity_matrix.length; i++) {
                        for (let j = Math.min(start_index, end_index); j <= Math.max(start_index, end_index); j++) {
                            if (j >= 0 && j < intensity_matrix[i].length) {
                                const value = intensity_matrix[i][j];
                                min_intensity = Math.min(min_intensity, value);
                                max_intensity = Math.max(max_intensity, value);
                            }
                        }
                    }

                    if (Math.abs(max_intensity - min_intensity) < 0.1 * Math.abs(global_max - global_min)) {
                        const padding = 0.1 * Math.abs(global_max - global_min);
                        min_intensity = Math.max(min_intensity - padding, global_min);
                        max_intensity = Math.min(max_intensity + padding, global_max);
                    }

                    color_mapper.low = min_intensity;
                    color_mapper.high = max_intensity;
                """,
        ),
    )

    heatmap_figure.x_range.tags = [ppm_values.tolist(), intensity_matrix.tolist()]

    line_y_range = uvvisplot_figure.y_range
    line_y_range.js_link("start", plot_data["heatmap_color_mapper"], "low")
    line_y_range.js_link("end", plot_data["heatmap_color_mapper"], "high")

    tap_tool = TapTool()

    uvvisplot_figure.add_tools(tap_tool)

    remove_line_callback = CustomJS(
        args=dict(clicked_spectra_source=clicked_spectra_source),
        code="""
        const indices = clicked_spectra_source.selected.indices;
        if (indices.length === 0) return;

        let data = clicked_spectra_source.data;

        // Sort indices in descending order to avoid index shifting issues
        const sortedIndices = indices.sort((a, b) => b - a);

        for (let i = 0; i < sortedIndices.length; i++) {
            let index = sortedIndices[i];
            data['x'].splice(index, 1);
            data['intensity'].splice(index, 1);
            data['label'].splice(index, 1);
            data['color'].splice(index, 1);
        }

        // Clear selection and emit change
        clicked_spectra_source.selected.indices = [];
        clicked_spectra_source.change.emit();
        """,
    )

    clicked_spectra_source.selected.js_on_change("indices", remove_line_callback)

    # Adding logic for the echem plot to link with the heatmap
    echem_hover = next(
        (tool for tool in echemplot_figure.tools if isinstance(tool, HoverTool)), None
    )
    echem_source = plot_data.get("echem_source")

    if echem_hover:
        echem_hover.callback = CustomJS(
            args=dict(
                line_source=line_source,
                patterns=patterns,
                echem_source=echem_source,
                line_x=line_x,
            ),
            code="""
                const geometry = cb_data['geometry'];

                    let closestIndex = 0;
                    let minDistance = Infinity;
                    for (let i = 0; i < echem_source.data.y.length; i++) {
                        const distance = Math.abs(echem_source.data.y[i] - geometry.y);
                        if (distance < minDistance) {
                            minDistance = distance;
                            closestIndex = i;
                        }
                    }
                    const exp_num = echem_source.data.exp_num[closestIndex];
                    const exp_index = exp_num - 1;

                    if (exp_index !== undefined && exp_index < patterns.data.intensity.length) {
                        const data = line_source.data;
                        data['intensity'] = patterns.data.intensity[exp_index];
                        line_source.change.emit();
                    } else {
                        console.warn("Index out of range or undefined:", exp_index);
                    }
                """,
        )

        leave_callback_echem = CustomJS(
            args=dict(line_source=line_source),
            code="""
                var data = line_source.data;
                data['intensity'] = [];  // Clear the intensity data
                line_source.change.emit();
            """,
        )

        echemplot_figure.js_on_event("mouseleave", leave_callback_echem)
    else:
        print("No HoverTool found in echemplot_figure. Cannot link hover callback.")
    if echem_source:
        clickcallback_echem = CustomJS(
            args=dict(
                echem_source=echem_source,
                clicked_spectra_source=clicked_spectra_source,
                patterns=patterns,
                line_x=line_x,
                colors=COLORS,
                label_template=plotting_label_dict["label_source"]["label_template"],
                label_fields=plotting_label_dict["label_source"]["label_field_map"],
            ),
            code="""
                    const x = cb_obj.x;
                    const y = cb_obj.y;
                    if (x === undefined || y === undefined) {
                        console.warn("No x/y data available in tap event");
                        return;
                    }

                    let closestIndex = 0;
                    let minDistance = Infinity;
                    for (let i = 0; i < echem_source.data.y.length; i++) {
                        const distance = Math.abs(echem_source.data.y[i] - y);
                        if (distance < minDistance) {
                            minDistance = distance;
                            closestIndex = i;
                        }
                    }
                    const exp_num = echem_source.data.exp_num[closestIndex];
                    const exp_index = exp_num - 1;
                    const values = { exp_num: exp_num };

                    for (const key in label_fields) {
                        if (key !== "exp_num") {
                            const field = label_fields[key];
                            const val = echem_source.data[field][closestIndex];
                            // Optional formatting
                            if (key === "hours") {
                                values[key] = val.toFixed(2);
                            } else if (key === "time") {
                                values[key] = val.toFixed(0);
                            } else if (key === "voltage" || key === "temperature") {
                                values[key] = val.toFixed(3);
                            } else {
                                values[key] = val;
                            }
                        }
                    }

                    // Format the label string using the template
                    let label = label_template;
                    for (const key in values) {
                        label = label.replace(`{${key}}`, values[key]);
                    }

                    const existing_labels = clicked_spectra_source.data.label;
                    if (existing_labels.includes(label)) return;

                    const color_index = existing_labels.length % colors.length;

                    const new_xs = [...clicked_spectra_source.data['x']];
                    const new_ys = [...clicked_spectra_source.data.intensity];
                    const new_labels = [...clicked_spectra_source.data.label];
                    const new_colors = [...clicked_spectra_source.data.color];

                    new_xs.push(line_x.data.x);
                    new_ys.push(patterns.data.intensity[exp_index]);
                    new_labels.push(label);
                    new_colors.push(colors[color_index]);

                    clicked_spectra_source.data = {
                        'x': new_xs,
                        'intensity': new_ys,
                        'label': new_labels,
                        'color': new_colors
                    };

                    clicked_spectra_source.change.emit();
        """,
        )

        # Attach the callback to tap events on the plot
        echemplot_figure.js_on_event("tap", clickcallback_echem)
