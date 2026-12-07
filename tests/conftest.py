import json
import tempfile
import webbrowser

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--show-plots", action="store_true", default=False, help="Show plots made during tests"
    )


@pytest.fixture
def show_plot(pytestconfig):
    """Return a function that opens a block's `bokeh_plot_data` in the browser
    when running with `--show-plots`.

    The JSON item is embedded directly with BokehJS (as in the datalab webapp),
    rather than being round-tripped through a Python `bokeh.Document`, which drops
    models that are only referenced by `CustomJS` callbacks (see #80).

    """

    def _show_plot(bokeh_plot_data: dict) -> None:
        if not pytestconfig.getoption("show_plots"):
            return

        from bokeh.resources import CDN

        html = f"""<!DOCTYPE html>
<html>
  <head>
    <meta charset="utf-8">
    {CDN.render()}
  </head>
  <body>
    <div id="plot"></div>
    <script>Bokeh.embed.embed_item({json.dumps(bokeh_plot_data)}, "plot");</script>
  </body>
</html>
"""
        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as f:
            f.write(html)
        webbrowser.open(f"file://{f.name}")

    return _show_plot
