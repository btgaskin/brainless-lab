import numpy as np
import pytest
from brainlesslab.report_style import COLOURS, chart_style, plot_interval, style_axis

matplotlib = pytest.importorskip("matplotlib")


def test_chart_style_is_scoped_and_preserves_signed_points_and_intervals():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Backend selection is lazy and belongs to the renderer rather than visual styling.
    previous = {key: value for key, value in matplotlib.rcParams.items() if key != "backend"}
    with chart_style():
        figure = Figure()
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        values = [(-0.2, -0.4, -0.1), (0.3, 0.1, 0.6)]
        plot_interval(axis, [0, 1], values, colour=COLOURS[0])
        style_axis(axis)
        np.testing.assert_array_equal(axis.lines[0].get_ydata(), [-0.2, 0.3])
        segments = axis.collections[1].get_segments()
        np.testing.assert_array_equal(segments, [[[0, -0.4], [0, -0.1]], [[1, 0.1], [1, 0.6]]])
        assert not axis.spines["top"].get_visible()
        assert axis.get_axisbelow()
    restored = {key: value for key, value in matplotlib.rcParams.items() if key != "backend"}
    assert restored == previous
