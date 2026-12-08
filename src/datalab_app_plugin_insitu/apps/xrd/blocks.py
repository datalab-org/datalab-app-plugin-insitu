import warnings
from pathlib import Path
from typing import List

import bokeh.embed
import numpy as np
from pydatalab.bokeh_plots import DATALAB_BOKEH_THEME

from datalab_app_plugin_insitu.apps.xrd.utils import process_local_xrd_data
from datalab_app_plugin_insitu.blocks import GenericInSituBlock
from datalab_app_plugin_insitu.plotting import (
    create_linked_insitu_plots,
    prepare_xrd_plot_data,
)


class XRDInsituBlock(GenericInSituBlock):
    """This datablock processes in-situ XRD data from an input .zip file containing two or three specific directories:

    - XRD data directory: Contains multiple XRD patterns (.xy, or otherwise based on datalab XRDBlock) measured at different times,
    - Time series directory: Contains the log data (.csv) with temperature or other time of measurement metadata,
    - (Optional) Electrochemical data directory: Contains electrochemical data with voltage vs time data.

    """

    blocktype = "insitu-xrd"
    name = "XRD insitu"
    _prefers_async = True
    description = __doc__
    accepted_file_extensions = (".zip",)
    available_folders: List[str] = []
    xrd_folder_name = None
    time_series_folder_name = None
    echem_folder_name = None
    folder_name = None

    @property
    def plotting_label_dict(self):
        if self.data["time_series_source"] == "log":
            return {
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
        elif self.data["time_series_source"] == "echem":
            return {
                "x_axis_label": "2θ (°)",
                "time_series_y_axis_label": "Time (h)",
                "line_y_axis_label": "Intensity",
                "time_series_x_axis_label": "Voltage (V)",
                "label_source": {
                    "label_template": "File # {scan_number}, Exp. # {exp_num}, t = {time} h, V = {voltage} V",
                    "label_field_map": {
                        "exp_num": "exp_num",
                        "time": "time",
                        "voltage": "voltage",
                        "scan_number": "scan_number",
                    },
                },
            }
        else:
            raise ValueError(f"Unknown time_series_source: {self.data['time_series_source']}")

    defaults = {
        "start_exp": 1,
        "exclude_exp": None,
        "metadata": None,
        "target_sample_number": 1000,
        "target_data_number": 1000,
        # Shared y-axis: "time" (h) or "exp_num" (experiment number). Temperature logs
        # without scan times always use experiment number
        "y_axis": "time",
        # Points per individual pattern (line plot and waterfall): enough to resolve
        # sharp peaks, where the heatmap only needs a coarser overview
        "target_pattern_data_number": 6000,
        "data_granularity": None,
        "sample_granularity": None,
    }

    def _plot_function(self, file_path=None, link_plots=True):
        return self.generate_insitu_xrd_plot(file_path=file_path, link_plots=link_plots)

    def process_and_store_data(self, file_path: str | Path):
        """
        Process all in situ XRD, log and (optional) electrochemical data and store results.
        This method is a wrapper for processing both XRD and electrochemical data and the log data.
        """
        xrd_folder_name = self.data.get("xrd_folder_name")
        if not xrd_folder_name:
            warnings.warn("XRD folder name is required")
            return None
        else:
            xrd_folder_name = Path(xrd_folder_name)

        time_series_folder_name = self.data.get("time_series_folder_name")
        if not time_series_folder_name:
            warnings.warn("Log or echem folder name is required")
            return None
        else:
            time_series_folder_name = Path(time_series_folder_name)

        start_exp = int(self.data.get("start_exp", self.defaults["start_exp"]))
        exclude_exp = self.data.get("exclude_exp", self.defaults["exclude_exp"])
        glob_str = self.data.get("glob_str")  # Optional: if None, all files are used

        # Auto-add wildcards if user doesn't include them
        if glob_str and "*" not in glob_str:
            glob_str = f"*{glob_str}*"

        # Optional: regex to extract scan numbers from filenames; if None, detected automatically
        scan_number_pattern = self.data.get("scan_number_pattern") or None

        try:
            data = process_local_xrd_data(
                file_path=file_path,
                xrd_folder_name=xrd_folder_name,
                log_folder_name=time_series_folder_name,
                start_exp=start_exp,
                exclude_exp=exclude_exp,
                time_series_source=self.data["time_series_source"],
                echem_folder_name=self.data.get("echem_folder_name"),
                glob_str=glob_str,
                scan_number_pattern=scan_number_pattern,
            )

            num_samples, data_length = data["2D_data"].shape

            sample_granularity = self.data.get(
                "sample_granularity", self.defaults["sample_granularity"]
            )
            data_granularity = self.data.get("data_granularity", self.defaults["data_granularity"])
            if not sample_granularity:
                if num_samples > self.data.get("target_sample_number"):
                    sample_granularity = num_samples // self.data.get("target_sample_number")
                else:
                    sample_granularity = 1
            if not data_granularity:
                if data_length > self.data.get("target_data_number"):
                    data_granularity = data_length // self.data.get("target_data_number")
                else:
                    data_granularity = 1

            self.data["sample_granularity"] = sample_granularity
            self.data["data_granularity"] = data_granularity
            # Subsample the 2D data and wavelength data to a maximum of 1000 samples

            # Heatmap is subsampled in both axis
            data["intensity_matrix"] = self.subsample_data(
                data["2D_data"],
                sample_granularity=sample_granularity,
                data_granularity=data_granularity,
                method="max_pooling",
            )

            # Spectra intensities is what the line plot uses - therefore keep every sample but reduce data length
            data["spectra_intensities"] = self.subsample_data(
                data["2D_data"],
                sample_granularity=1,
                data_granularity=data_granularity,
                method="max_pooling",
            )

            # The individual patterns (line plot and waterfall) are kept finer than the
            # heatmap, so peak shapes survive (e.g. i11 Mythen3: 18,789 points -> every 4th)
            pattern_target = self.data.get(
                "target_pattern_data_number", self.defaults["target_pattern_data_number"]
            )
            pattern_granularity = min(
                data_granularity, max(1, int(np.ceil(data_length / pattern_target)))
            )
            data["pattern_intensities"] = self.subsample_data(
                data["2D_data"],
                sample_granularity=1,
                data_granularity=pattern_granularity,
                method="max_pooling",
            )
            data["pattern_two_theta"] = self.subsample_data(
                np.asarray(data["Two theta"]),
                data_granularity=pattern_granularity,
                sample_granularity=1,
                method="linear",
            )

            # X values for the heatmap and the line plot
            # Linear as these are coordinates not intensities
            data["Two theta"] = self.subsample_data(
                data["Two theta"],
                data_granularity=data_granularity,
                sample_granularity=1,
                method="linear",
            )
            # Linear as these are coordinates not intensities
            data["file_num_index"] = self.subsample_data(
                data["file_num_index"],
                sample_granularity=sample_granularity,
                data_granularity=1,
                method="linear",
            )

        except FileNotFoundError as e:
            raise FileNotFoundError(f"Folder not found: {str(e)}")

        return data

    def generate_insitu_xrd_plot(self, file_path: Path | None = None, link_plots: bool = False):
        """Generate combined XRD and electrochemical or Temperature plots using the operando-style layout.

        This method coordinates the creation of various plot components and combines
        them into a unified visualization.

        Parameters:
            file_path: Path to the zip file containing XRD and electrochemical data,
                rather than looking up in the database for attached files.
            link_plots: Boolean to indicate if the plots should be linked using bokeh js scripts.

        """
        if self.data.get("time_series_source") not in ("log", "echem"):
            warnings.warn(
                "time_series_source must be set to either 'log' or 'echem' in the datablock data"
            )
            return None
        if not file_path:
            if "file_id" not in self.data:
                return
            try:
                from pydatalab.file_utils import get_file_info_by_id
            except ImportError:
                raise RuntimeError(
                    "The `datalab-server[server]` extra must be installed to use this block with a database."
                )

            file_info = get_file_info_by_id(self.data["file_id"], update_if_live=True)
            file_path = Path(file_info["location"])

        if Path(file_path).suffix.lower() not in self.accepted_file_extensions:
            raise ValueError(
                f"Unsupported file extension (must be one of {self.accepted_file_extensions})"
            )

        folders = self.get_available_folders(file_path)
        self.data["available_folders"] = folders

        if self.data.get("time_series_source") == "log":
            required_folders = ["xrd_folder_name", "time_series_folder_name"]
            # If there is an incorrect number of folders, raise an error
            if len(folders) < len(required_folders):
                raise RuntimeError(
                    f"Incorrect zip format detected: found {len(folders)} folders in the provided zip file. Expected a zip file with {len(required_folders)} folders: an xrd folder and a log folder. For more information see https://datalab-app-plugin-insitu.readthedocs.io/en/latest/"
                )
        elif self.data.get("time_series_source") == "echem":
            required_folders = ["xrd_folder_name", "time_series_folder_name", "echem_folder_name"]
            # If there is an incorrect number of folders, raise an error
            if len(folders) < len(required_folders):
                raise RuntimeError(
                    f"Incorrect zip format detected: found {len(folders)} folders in the provided zip file. Expected a zip file with {len(required_folders)} folders: an xrd folder, an echem folder, and a log folder. For more information see https://datalab-app-plugin-insitu.readthedocs.io/en/latest/"
                )
        else:
            raise ValueError(
                "time_series_source must be set to either 'log' or 'echem' in the datablock data"
            )

        for folder in required_folders:
            if not self.data.get(folder):
                return

        data = self.process_and_store_data(file_path)
        if not data:
            return None

        self.data["processed"] = data

        plot_data = prepare_xrd_plot_data(
            intensity_matrix=data["intensity_matrix"],
            spectra_intensities=data["spectra_intensities"],
            heatmap_x_values=data["Two theta"],
            time_series_data=data["Time_series_data"],
            metadata=data["metadata"],
            file_num_index=data["file_num_index"],
            sample_granularity=self.data.get(
                "sample_granularity", self.defaults["sample_granularity"]
            ),
            index_df=data["index_df"],
            time_series_source=self.data["time_series_source"],
            line_intensities=data.get("pattern_intensities"),
            line_x_values=data.get("pattern_two_theta"),
            y_axis=self.data.get("y_axis", self.defaults["y_axis"]),
        )

        labels = self.plotting_label_dict
        if self.data["time_series_source"] == "echem" and plot_data["y_axis"] == "exp_num":
            labels = {**labels, "time_series_y_axis_label": "Experiment number"}
        if self.data["time_series_source"] == "log" and plot_data["y_axis"] == "time":
            labels = {
                **labels,
                "time_series_y_axis_label": "Time (h)",
                "label_source": {
                    "label_template": "File # {file_num}, Exp. # {exp_num}, t = {hours} h, @ {temperature} °C",
                    "label_field_map": {
                        **labels["label_source"]["label_field_map"],
                        "hours": "time",
                    },
                },
            }

        gp = create_linked_insitu_plots(
            plot_data,
            time_series_time_range=plot_data["y_range"],
            heatmap_time_range=plot_data["heatmap_y_range"],
            plotting_label_dict=labels,
            link_plots=link_plots,
        )
        self.data["bokeh_plot_data"] = bokeh.embed.json_item(gp, theme=DATALAB_BOKEH_THEME)
