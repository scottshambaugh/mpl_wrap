import subprocess
import sys
from itertools import pairwise
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.collections import FillBetweenPolyCollection, LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.container import ErrorbarContainer
from matplotlib.patches import Rectangle, StepPatch
from matplotlib.path import Path
from matplotlib.ticker import MultipleLocator

import mpl_wrap
from mpl_wrap import (
    axhspan_wrapped,
    axvspan_wrapped,
    errorbar_wrapped,
    fill_around,
    fill_between_wrapped,
    fill_betweenx_wrapped,
    fill_wrapped,
    hlines_wrapped,
    plot_wrapped,
    scatter_wrapped,
    set_wrap,
    stairs_wrapped,
    step_wrapped,
    vlines_wrapped,
)
from mpl_wrap.plot import _PiFormatter, _WindowEdgeLocator

WRAP360 = (0.0, 360.0)


def _closed_subpaths(verts: np.ndarray, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """End every subpath with a CLOSEPOLY, as hit tests need and filling implies."""
    if len(verts) == 0:
        return verts, codes
    starts = np.nonzero(codes == Path.MOVETO)[0]
    ends = np.append(starts[1:], len(codes))
    return np.insert(verts, ends, verts[starts], axis=0), np.insert(codes, ends, Path.CLOSEPOLY)


def _arr(values: Any) -> np.ndarray:
    """Coerce loosely-typed artist data (get_xydata, path attributes) for numpy ops."""
    return np.asarray(values, dtype=float)


def test_public_api() -> None:
    for name in (
        "set_wrap",
        "plot_wrapped",
        "scatter_wrapped",
        "fill_between_wrapped",
        "fill_betweenx_wrapped",
        "fill_wrapped",
        "hlines_wrapped",
        "vlines_wrapped",
        "axhspan_wrapped",
        "axvspan_wrapped",
        "step_wrapped",
        "stairs_wrapped",
        "errorbar_wrapped",
    ):
        assert callable(getattr(mpl_wrap, name))


# plot_wrapped


def test_plot_wrapped_stays_in_window() -> None:
    _, ax = plt.subplots()
    x = np.linspace(0.0, 10.0, 200)
    (ln,) = plot_wrapped(ax, x, 100.0 * x, wrapy=WRAP360)
    ydata = _arr(ln.get_ydata())
    assert np.nanmin(ydata) >= 0.0 and np.nanmax(ydata) <= 360.0
    assert np.isnan(ydata).sum() > 0


def test_plot_wrapped_no_window_matches_plot() -> None:
    _, ax = plt.subplots()
    x = np.linspace(0.0, 10.0, 50)
    y = 100.0 * x
    (ln,) = plot_wrapped(ax, x, y)
    assert np.array_equal(_arr(ln.get_xdata()), x)
    assert np.array_equal(_arr(ln.get_ydata()), y)


def test_plot_wrapped_passes_style_args() -> None:
    _, ax = plt.subplots()
    (ln,) = plot_wrapped(ax, [0.0, 1.0], [0.0, 400.0], "r--", wrapy=WRAP360, label="a")
    assert ln.get_color() == "r"
    assert ln.get_label() == "a"


# scatter_wrapped


def test_scatter_wrapped_folds_points() -> None:
    _, ax = plt.subplots()
    pc = scatter_wrapped(ax, [0.5, 0.5, 0.5], [10.0, 370.0, 360.0], wrapy=WRAP360)
    offsets = _arr(pc.get_offsets())
    # 370 folds to 10, and a point exactly at the window max maps to the min
    assert np.allclose(offsets[:, 1], [10.0, 10.0, 0.0])
    assert np.allclose(offsets[:, 0], 0.5)


def test_scatter_wrapped_nan_passthrough() -> None:
    _, ax = plt.subplots()
    pc = scatter_wrapped(ax, [0.0, 1.0], [np.nan, 370.0], wrapy=WRAP360)
    offsets = _arr(pc.get_offsets())
    assert np.isnan(offsets[0, 1]) and np.allclose(offsets[1, 1], 10.0)


# fill_between_wrapped


def _moveto_count(codes: Any) -> int:
    return int((np.asarray(codes) == Path.MOVETO).sum())


def _path(artist: Any) -> Path:
    """The single compound path a wrapped band or staircase artist draws."""
    paths = artist.get_paths() if hasattr(artist, "get_paths") else [artist.get_path()]
    assert len(paths) == 1
    return paths[0]


def _drop_collinear(points: np.ndarray) -> np.ndarray:
    """Drop vertices that lie on the segment between their neighbours."""
    keep = [0]
    for i in range(1, len(points) - 1):
        back, fwd = points[i] - points[keep[-1]], points[i + 1] - points[i]
        if abs(back[0] * fwd[1] - back[1] * fwd[0]) > 1e-9:
            keep.append(i)
    return points[[*keep, len(points) - 1]]


def _covers(artist: Any, x: float, y: float) -> bool:
    """Whether the artist's band covers a data point.

    Subpaths are closed first, as filling closes them: a hit test on an open
    subpath joins it to the next one and reports coverage in between.
    """
    path = _path(artist)
    closed = Path(*_closed_subpaths(_arr(path.vertices), np.asarray(path.codes, dtype=np.uint8)))
    return bool(closed.contains_point((x, y)))


def _pieces(artist: Any) -> list[np.ndarray]:
    """The artist's compound path, split into its subpaths' vertices."""
    path = _path(artist)
    verts, codes = _arr(path.vertices), np.asarray(path.codes)
    starts = [*np.nonzero(codes == Path.MOVETO)[0], len(verts)]
    return [verts[a:b] for a, b in pairwise(starts)]


def test_fill_between_artist_matches_fill_between() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(ax, [0.0, 1.0], [0.0, 0.0], [10.0, 10.0], wrapy=WRAP360)
    # Same artist type and container as ax.fill_between, from the same colour cycle
    assert isinstance(band, FillBetweenPolyCollection)
    assert band in ax.collections
    _, ax2 = plt.subplots()
    assert np.allclose(band.get_facecolor(), ax2.fill_between([0.0, 1.0], 0.0, 1.0).get_facecolor())


def test_fill_between_wraps_band_across_seam() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(ax, [0.0, 1.0], [350.0, 350.0], [370.0, 370.0], wrapy=WRAP360)
    # The 350..370 band shows at both edges of the window, and nowhere between
    assert _covers(band, 0.5, 355.0) and _covers(band, 0.5, 5.0)
    assert not _covers(band, 0.5, 180.0)
    assert len(_pieces(band)) > 1


def test_fill_between_saturated_band_fills_window() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(ax, [0.0, 1.0], [0.0, 0.0], [400.0, 400.0], wrapy=WRAP360)
    # Band wider than the period fills the window with a single rectangle, which
    # runs past the window so that a stroked edge is clipped away
    (piece,) = _pieces(band)
    assert set(np.unique(piece[:, 0])) == {0.0, 1.0}
    assert piece[:, 1].min() < 0.0 and piece[:, 1].max() > 360.0
    assert _covers(band, 0.5, 1.0) and _covers(band, 0.5, 359.0)


def test_fill_between_mixed_saturation_bridges_runs() -> None:
    _, ax = plt.subplots()
    x = np.array([0.0, 1.0, 2.0])
    hi = np.array([400.0, 100.0, 400.0])
    band = fill_between_wrapped(ax, x, np.zeros(3), hi, wrapy=WRAP360)
    # The saturated ends fill the window, the narrow middle only its own band
    assert _covers(band, 0.0, 350.0) and _covers(band, 2.0, 350.0)
    assert _covers(band, 1.0, 50.0) and not _covers(band, 1.0, 200.0)


def test_fill_between_clipped_to_window_on_both_axes() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(
        ax, [0.0, 400.0], [0.0, 0.0], [10.0, 10.0], wrapx=WRAP360, wrapy=WRAP360
    )
    # The tiles overshoot the window, so the artist is clipped back to it, and
    # the data limits report the window rather than the tiling
    assert band.get_clip_path() is not None
    assert np.allclose(band.get_datalim(ax.transData).extents, [0.0, 0.0, 360.0, 360.0])
    assert len(_pieces(band)) > 1


def test_fill_between_x_only_wrap() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(ax, [350.0, 370.0], [0.0, 0.0], [1.0, 1.0], wrapx=WRAP360)
    # x is folded into the window (the 350..370 band shows at both edges), y is left alone
    assert _covers(band, 355.0, 0.5) and _covers(band, 5.0, 0.5)
    assert not _covers(band, 180.0, 0.5)
    assert np.allclose(band.get_datalim(ax.transData).extents, [0.0, 0.0, 360.0, 1.0])


def test_fill_between_empty_data() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(ax, [], [], [], wrapy=WRAP360)
    assert len(_arr(_path(band).vertices)) == 0


def test_fill_between_set_data_rewraps() -> None:
    _, ax = plt.subplots()
    band = fill_between_wrapped(ax, [0.0, 1.0], [0.0, 0.0], [10.0, 10.0], wrapy=WRAP360)
    assert not _covers(band, 0.5, 355.0)
    band.set_data([0.0, 1.0], [350.0, 350.0], [370.0, 370.0])
    # The new data is wrapped too, rather than drawn straight
    assert _covers(band, 0.5, 355.0) and _covers(band, 0.5, 5.0)
    assert not _covers(band, 0.5, 180.0)


def test_fill_between_where_and_interpolate_match_mpl() -> None:
    """Each run is built exactly as ax.fill_between builds its polygons."""
    _, ax = plt.subplots()
    x = np.linspace(0.0, 10.0, 21)
    y1, y2 = np.sin(x), np.cos(x)
    cases: tuple[tuple[Any, bool, Any], ...] = (
        (None, False, None),
        (y1 > y2, False, None),
        (y1 > y2, True, None),
        (None, False, "post"),
        (y1 > y2, True, "mid"),
    )
    for where, interpolate, step in cases:
        ref = ax.fill_between(x, y1, y2, where=where, interpolate=interpolate, step=step)
        patch = fill_between_wrapped(ax, x, y1, y2, where=where, interpolate=interpolate, step=step)
        ref_polys = [_arr(p.vertices) for p in ref.get_paths()]
        assert len(_pieces(patch)) == len(ref_polys)
        # Same point set per run (the band is traced in a different vertex order)
        got = _arr(_path(patch).vertices)
        assert np.allclose(
            np.unique(np.round(got, 9), axis=0),
            np.unique(np.round(np.concatenate(ref_polys), 9), axis=0),
        )


def test_fill_between_runs_break_at_where_and_nonfinite() -> None:
    _, ax = plt.subplots()
    x = np.arange(6.0)
    hi = np.array([0.0, 400.0, 0.0, 0.0, 400.0, 0.0])
    # A False sample and a non-finite sample both end the run they fall in
    for lo, where in (
        (np.zeros(6), np.array([True, True, False, True, True, True])),
        (np.array([0.0, 0.0, np.nan, 0.0, 0.0, 0.0]), None),
    ):
        patch = fill_between_wrapped(ax, x, lo, hi, where=where, wrapy=WRAP360)
        verts = _arr(_path(patch).vertices)
        assert np.isfinite(verts).all()
        assert verts[:, 0].min() == 0.0 and verts[:, 0].max() == 5.0
        assert len(_pieces(patch)) > 2  # a saturated run each side
        assert not np.any((verts[:, 0] > 1.0) & (verts[:, 0] < 3.0))  # the gap at x=2


def test_fill_between_no_window_single_tile() -> None:
    _, ax = plt.subplots()
    x = np.linspace(0.0, 1.0, 5)
    patch = fill_between_wrapped(ax, x, np.zeros(5), np.ones(5))
    assert len(_pieces(patch)) == 1
    assert len(_arr(_path(patch).vertices)) == 2 * len(x) + 1  # + the CLOSEPOLY vertex


def test_fill_between_edge_strokes_band_boundary_not_seams() -> None:
    fig, ax = plt.subplots()
    # Saturated only in the middle: that stretch collapses to a rectangle with
    # tiled runs on both sides, so the rectangle's sides are interior seams.
    x = np.arange(5.0)
    hi = np.array([100.0, 400.0, 400.0, 400.0, 100.0])
    fill_between_wrapped(
        ax, x, np.zeros(5), hi, wrapy=WRAP360, facecolor="none", edgecolor="red", linewidth=3
    )
    ax.set(xlim=(-0.5, 4.5), ylim=(-10.0, 370.0))
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())  # type: ignore[attr-defined]

    def pixels(xd: float, yd: float) -> np.ndarray:
        xp, yp = ax.transData.transform((xd, yd))
        row, col = rgba.shape[0] - 1 - round(float(yp)), round(float(xp))
        return rgba[row - 2 : row + 3, col - 2 : col + 3]

    white = np.array([255, 255, 255, 255], dtype=np.uint8)
    # The junctions at x=1 and x=3 are inside the band, so no seam is stroked there
    assert (pixels(1.0, 180.0) == white).all()
    assert (pixels(3.0, 180.0) == white).all()
    # The band boundary is stroked: the rising upper edge (clamped, as the
    # fill's tiles are, so the stroke lies on the drawn boundary) and the end cap
    assert not (pixels(0.5, 230.0) == white).all()
    assert not (pixels(4.0, 50.0) == white).all()


# hlines_wrapped / vlines_wrapped


def test_hlines_wrapped_matches_mpl_and_expands_styles() -> None:
    _, ax = plt.subplots()
    kw = {"colors": "C1", "linestyles": "dashed", "label": "a"}
    ref = ax.hlines([1.0, 2.0], [0.0, 1.0], [3.0, 4.0], **kw)  # type: ignore[arg-type]
    got = hlines_wrapped(ax, [1.0, 2.0], [0.0, 1.0], [3.0, 4.0], **kw)  # type: ignore[arg-type]
    assert isinstance(got, LineCollection)
    assert got in ax.collections
    assert np.allclose(_arr(ref.get_segments()), _arr(got.get_segments()))
    assert got.get_label() == "a" and np.allclose(ref.get_color(), got.get_color())
    # The first line splits in two, the second does not: colours follow their line
    styled = hlines_wrapped(
        ax, [1.0, 2.0], [350.0, 0.0], [370.0, 1.0], colors=["C0", "C3"], wrapx=WRAP360
    )
    first, second, third = _arr(styled.get_color())
    assert len(styled.get_segments()) == 3
    assert np.allclose(first, second) and not np.allclose(first, third)


def test_hlines_wrapped_splits_and_sweeps_spans() -> None:
    _, ax = plt.subplots()
    # A span across the seam shows at both edges
    split = hlines_wrapped(ax, [1.0], [350.0], [370.0], wrapx=WRAP360)
    spans = sorted((s[:, 0].min(), s[:, 0].max()) for s in split.get_segments())
    assert np.allclose(spans, [(0.0, 10.0), (350.0, 360.0)])
    # One longer than the period sweeps the window
    swept = hlines_wrapped(ax, [1.0], [0.0], [800.0], wrapx=WRAP360)
    assert len(swept.get_segments()) == 3
    # The height is folded into the y window
    folded = hlines_wrapped(ax, [370.0], [0.0], [1.0], wrapy=WRAP360)
    assert folded.get_segments()[0][0, 1] == 10.0
    # vlines is the mirror, splitting on y with x fixed
    mirror = vlines_wrapped(ax, [1.0], [350.0], [370.0], wrapy=WRAP360)
    assert sorted((s[:, 1].min(), s[:, 1].max()) for s in mirror.get_segments()) == [
        (0.0, 10.0),
        (350.0, 360.0),
    ]
    assert np.allclose([s[0, 0] for s in mirror.get_segments()], 1.0)


# axhspan_wrapped / axvspan_wrapped


def test_axhspan_wrapped_matches_mpl_unwrapped() -> None:
    _, ax = plt.subplots()
    ref = ax.axhspan(1.0, 2.0, 0.1, 0.9, color="C2", alpha=0.3)
    (got,) = axhspan_wrapped(ax, 1.0, 2.0, 0.1, 0.9, color="C2", alpha=0.3)
    assert isinstance(got, Rectangle)
    assert got in ax.patches
    assert np.allclose(_arr(ref.get_bbox().extents), _arr(got.get_bbox().extents))
    assert got.get_transform() == ref.get_transform()


def test_axhspan_wrapped_folds_into_the_window() -> None:
    _, ax = plt.subplots()
    # Straddling the seam gives one rectangle per side
    straddle = axhspan_wrapped(ax, 350.0, 370.0, wrapy=WRAP360, label="sector")
    assert [(p.get_bbox().y0, p.get_bbox().y1) for p in straddle] == [(350.0, 360.0), (0.0, 10.0)]
    # Only the first piece is labelled, so the legend shows one entry
    assert [p.get_label() for p in straddle] == ["sector", "_nolegend_"]
    # A span of a period or more fills the window, and one that fits is folded whole
    assert [
        (p.get_bbox().y0, p.get_bbox().y1) for p in axhspan_wrapped(ax, 100.0, 900.0, wrapy=WRAP360)
    ] == [(0.0, 360.0)]
    assert [
        (p.get_bbox().y0, p.get_bbox().y1) for p in axhspan_wrapped(ax, 370.0, 380.0, wrapy=WRAP360)
    ] == [(10.0, 20.0)]
    # axvspan is the mirror, folding on x
    mirror = axvspan_wrapped(ax, 350.0, 370.0, wrapx=WRAP360)
    assert [(p.get_bbox().x0, p.get_bbox().x1) for p in mirror] == [(350.0, 360.0), (0.0, 10.0)]


# fill_betweenx_wrapped


def test_fill_betweenx_wrapped_is_the_transpose_of_fill_between() -> None:
    _, ax = plt.subplots()
    t = np.array([0.0, 1.0])
    band = fill_betweenx_wrapped(ax, t, [350.0, 350.0], [370.0, 370.0], wrapx=WRAP360)
    assert isinstance(band, FillBetweenPolyCollection)
    assert band in ax.collections
    # The band runs along y and wraps on x: it shows at both edges, not between
    assert _covers(band, 355.0, 0.5) and _covers(band, 5.0, 0.5)
    assert not _covers(band, 180.0, 0.5)
    # Same geometry as fill_between_wrapped with the axes swapped
    _, ax2 = plt.subplots()
    ref = fill_between_wrapped(ax2, t, [350.0, 350.0], [370.0, 370.0], wrapy=WRAP360)
    assert np.allclose(
        np.sort(_arr(_path(band).vertices)[:, ::-1], axis=0),
        np.sort(_arr(_path(ref).vertices), axis=0),
    )
    # The stroked edge path is transposed with it
    assert band._edge_path is not None and ref._edge_path is not None
    assert np.allclose(_arr(band._edge_path.vertices)[:, ::-1], _arr(ref._edge_path.vertices))


def test_fill_betweenx_wrapped_matches_mpl_unwrapped() -> None:
    _, ax = plt.subplots()
    y = np.linspace(0.0, 10.0, 21)
    x1, x2 = np.sin(y), np.cos(y)
    cases: tuple[tuple[Any, bool, Any], ...] = (
        (None, False, None),
        (x1 > x2, True, None),
        (None, False, "post"),
    )
    for where, interpolate, step in cases:
        ref = ax.fill_betweenx(y, x1, x2, where=where, interpolate=interpolate, step=step)
        band = fill_betweenx_wrapped(ax, y, x1, x2, where=where, interpolate=interpolate, step=step)
        ref_polys = [_arr(p.vertices) for p in ref.get_paths()]
        assert len(_pieces(band)) == len(ref_polys)
        assert np.allclose(
            np.unique(np.round(_arr(_path(band).vertices), 9), axis=0),
            np.unique(np.round(np.concatenate(ref_polys), 9), axis=0),
        )


# step_wrapped


def test_step_wrapped_matches_mpl_and_wraps() -> None:
    _, ax = plt.subplots()
    x = np.array([0.0, 1.0, 2.0, 4.0])
    y = np.array([340.0, 380.0, 20.0, 30.0])
    for where in ("pre", "post", "mid"):
        # Unwrapped, the polyline is the one ax.step draws with drawstyle="steps-*"
        (ln,) = step_wrapped(ax, x, y, where=where)
        (ref,) = ax.step(x, y, where=where)
        # Same drawn line. "mid" carries extra vertices on the treads so markers
        # can sit on the data points, as ax.step draws them
        assert np.allclose(
            _drop_collinear(_arr(ln.get_xydata())), _drop_collinear(_arr(ref.get_path().vertices))
        )
        # Wrapped, risers crossing the seam are routed to the window edges
        (wrapped,) = step_wrapped(ax, x, y, where=where, wrapy=WRAP360)
        ydata = _arr(wrapped.get_ydata())
        assert np.nanmin(ydata) >= 0.0 and np.nanmax(ydata) <= 360.0
        assert np.isnan(ydata).sum() == 2  # up through 360, then back down
    (styled,) = step_wrapped(ax, x, y, "r--", wrapy=WRAP360, label="a")
    assert styled.get_color() == "r" and styled.get_label() == "a"


# stairs_wrapped


def test_stairs_wrapped_artist_matches_stairs() -> None:
    _, ax = plt.subplots()
    patch = stairs_wrapped(ax, [10.0, 20.0, 30.0], wrapy=WRAP360)
    # Same artist type and container as ax.stairs, and the data round-trips
    assert isinstance(patch, StepPatch)
    assert patch in ax.patches
    values, edges, baseline = patch.get_data()
    assert np.allclose(_arr(values), [10.0, 20.0, 30.0])
    assert np.allclose(_arr(edges), [0.0, 1.0, 2.0, 3.0])  # default edges
    assert _arr(baseline) == 0.0


def test_stairs_wrapped_routes_riser_at_seam() -> None:
    _, ax = plt.subplots()
    patch = stairs_wrapped(ax, [350.0, 370.0], [0.0, 1.0, 2.0], baseline=None, wrapy=WRAP360)
    verts = _arr(_path(patch).vertices)
    assert verts[:, 1].min() >= 0.0 and verts[:, 1].max() <= 360.0
    # The staircase breaks into two pieces, and the riser at x=1 reaches both edges
    assert len(_pieces(patch)) == 2
    seam = verts[verts[:, 0] == 1.0][:, 1]
    assert set(seam) >= {0.0, 360.0}


def test_stairs_wrapped_baselines() -> None:
    _, ax = plt.subplots()
    values, edges = [10.0, 20.0], [0.0, 1.0, 2.0]
    # As in ax.stairs, the default baseline=0 drops both ends down to it
    drops = _arr(_path(stairs_wrapped(ax, values, edges)).vertices)
    assert drops[[0, -1], 1].tolist() == [0.0, 0.0]
    bare = _arr(_path(stairs_wrapped(ax, values, edges, baseline=None)).vertices)
    assert bare[[0, -1], 1].tolist() == [10.0, 20.0]
    # An array baseline closes the outline back along its own staircase
    closed = _arr(_path(stairs_wrapped(ax, values, edges, baseline=[1.0, 2.0])).vertices)
    assert np.allclose(closed[0], closed[-1])
    # A baseline drop that crosses the seam is routed to the edges like any riser
    wrapped = stairs_wrapped(ax, [350.0], [0.0, 1.0], baseline=-20.0, wrapy=WRAP360)
    wverts = _arr(_path(wrapped).vertices)
    assert wverts[:, 1].min() >= 0.0 and wverts[:, 1].max() <= 360.0
    assert len(_pieces(wrapped)) == 3  # one break per end drop


def test_stairs_wrapped_horizontal_swaps_axes() -> None:
    _, ax = plt.subplots()
    patch = stairs_wrapped(
        ax, [350.0, 370.0], [0.0, 1.0, 2.0], orientation="horizontal", wrapx=WRAP360
    )
    verts = _arr(_path(patch).vertices)
    assert verts[:, 0].min() >= 0.0 and verts[:, 0].max() <= 360.0  # values wrap on x now
    assert verts[:, 1].max() == 2.0  # edges run along y


def test_stairs_wrapped_fill_tiles_like_fill_between() -> None:
    _, ax = plt.subplots()
    values, edges = [100.0, 400.0], [0.0, 1.0, 2.0]
    patch = stairs_wrapped(ax, values, edges, fill=True, wrapy=WRAP360, alpha=0.3)
    assert isinstance(patch, StepPatch) and patch.get_fill()
    # Tiled over the window, clipped back to it, and covering both wrapped bins
    assert patch.get_clip_path() is not None
    assert _covers(patch, 0.5, 50.0) and _covers(patch, 1.5, 350.0)
    assert not _covers(patch, 0.5, 200.0)
    # A horizontal fill tiles along x instead
    horiz = stairs_wrapped(ax, values, edges, orientation="horizontal", fill=True, wrapx=WRAP360)
    assert _covers(horiz, 50.0, 0.5) and _covers(horiz, 350.0, 1.5)


def test_stairs_wrapped_set_data_rewraps() -> None:
    _, ax = plt.subplots()
    patch = stairs_wrapped(ax, [10.0, 20.0], [0.0, 1.0, 2.0], baseline=None, wrapy=WRAP360)
    assert len(_pieces(patch)) == 1
    patch.set_data([350.0, 370.0])
    assert len(_pieces(patch)) == 2  # the new values cross the seam
    assert _arr(_path(patch).vertices)[:, 1].max() <= 360.0


def test_wrapped_helpers_reject_bad_arguments() -> None:
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match=r"step_wrapped\(\) where='bogus'"):
        step_wrapped(ax, [0.0, 1.0], [0.0, 1.0], where="bogus")
    with pytest.raises(ValueError, match=r"fill_between_wrapped\(\) step='bogus'"):
        fill_between_wrapped(ax, [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], step="bogus")
    with pytest.raises(ValueError, match="where size"):
        fill_between_wrapped(ax, [0.0, 1.0], [0.0, 0.0], [1.0, 1.0], where=[True])
    with pytest.raises(ValueError, match="cannot fill with baseline=None"):
        stairs_wrapped(ax, [10.0], [0.0, 1.0], baseline=None, fill=True)
    with pytest.raises(ValueError, match="orientation='sideways'"):
        stairs_wrapped(ax, [10.0], [0.0, 1.0], orientation="sideways")


# errorbar_wrapped


def test_errorbar_wrapped_container_structure() -> None:
    _, ax = plt.subplots()
    container = errorbar_wrapped(
        ax, [1.0], [355.0], yerr=[10.0], fmt="o", capsize=3, wrapy=WRAP360, label="pts"
    )
    assert isinstance(container, ErrorbarContainer)
    data_line, caplines, barlinecols = container.lines
    assert data_line is not None and np.allclose(_arr(data_line.get_ydata()), [355.0])
    assert len(caplines) == 2  # lo and hi caps
    assert len(barlinecols) == 1
    assert container.get_label() == "pts"
    assert container in ax.containers
    # Only the container is labeled, so the legend shows one entry (as in ax.errorbar)
    _, labels = ax.get_legend_handles_labels()
    assert labels == ["pts"]


def test_errorbar_wrapped_bar_splits_at_seam() -> None:
    _, ax = plt.subplots()
    container = errorbar_wrapped(ax, [1.0], [355.0], yerr=[10.0], fmt="o", wrapy=WRAP360)
    segments = container.lines[2][0].get_segments()
    # The 345..365 bar splits into 345..360 and 0..5
    assert len(segments) == 2
    seg_ys = sorted(tuple(sorted(seg[:, 1])) for seg in segments)
    assert np.allclose(seg_ys[0], (0.0, 5.0))
    assert np.allclose(seg_ys[1], (345.0, 360.0))


def test_errorbar_wrapped_fmt_none_has_no_data_line() -> None:
    _, ax = plt.subplots()
    container = errorbar_wrapped(ax, [1.0], [355.0], yerr=[10.0], fmt="none", wrapy=WRAP360)
    assert container.lines[0] is None


def test_errorbar_wrapped_asymmetric_and_xerr() -> None:
    _, ax = plt.subplots()
    container = errorbar_wrapped(
        ax,
        [355.0],
        [5.0],
        xerr=np.array([[10.0], [7.0]]),
        fmt="o",
        wrapx=WRAP360,
    )
    assert container.has_xerr and not container.has_yerr
    segments = container.lines[2][0].get_segments()
    # The asymmetric 345..362 bar splits at the seam into 345..360 and 0..2
    assert len(segments) == 2
    seg_xs = sorted(tuple(sorted(seg[:, 0])) for seg in segments)
    assert np.allclose(seg_xs[0], (0.0, 2.0))
    assert np.allclose(seg_xs[1], (345.0, 360.0))


def test_errorbar_wrapped_all_nan_makes_no_segments() -> None:
    _, ax = plt.subplots()
    container = errorbar_wrapped(ax, [1.0], [np.nan], yerr=[1.0], fmt="o", wrapy=WRAP360)
    assert container.lines[2][0].get_segments() == []


# set_wrap


def test_set_wrap_stores_window_and_sets_lims() -> None:
    _, ax = plt.subplots()
    assert set_wrap(ax, wrapy=WRAP360) is ax  # returns the axes for chaining
    assert list(ax.lines) == []  # seam lines are opt-in
    assert ax.get_ylim() == (0.0, 360.0)  # limits set to the window

    (ln,) = plot_wrapped(ax, [0.0, 1.0], [350.0, 370.0])
    assert np.nanmax(_arr(ln.get_ydata())) <= 360.0


def test_set_wrap_no_lims() -> None:
    _, ax = plt.subplots()
    ylim = ax.get_ylim()
    set_wrap(ax, wrapy=WRAP360, set_lims=False)
    assert ax.get_ylim() == ylim


def test_set_wrap_seam_lines() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360, seam_lines=True, seam_kwargs={"color": "C3"})
    lines = list(ax.lines)
    assert len(lines) == 2
    assert sorted(_arr(ln.get_ydata())[0] for ln in lines) == [0.0, 360.0]
    assert all(ln.get_color() == "C3" for ln in lines)


def test_set_wrap_edge_ticks() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360)
    ticks = _arr(ax.yaxis.get_major_locator()())
    # Evenly spaced round steps landing exactly on the window edges
    assert ticks[0] == 0.0 and ticks[-1] == 360.0
    step = ticks[1] - ticks[0]
    assert len(ticks) > 3 and np.allclose(np.diff(ticks), step)
    assert 360.0 % step == 0.0

    # A locator chosen beforehand sets the tick density (rounded to a step
    # dividing the window), wrapped once no matter how often set_wrap is repeated
    ax.yaxis.set_major_locator(MultipleLocator(100.0))
    set_wrap(ax, wrapy=WRAP360)
    set_wrap(ax, wrapy=WRAP360)
    locator = ax.yaxis.get_major_locator()
    assert isinstance(locator, _WindowEdgeLocator)
    assert isinstance(locator._base, MultipleLocator)
    assert list(_arr(locator())) == [0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 360.0]

    # A datetime window ticks its edges in date units (1 day = 1.0), keeping
    # the date locator's step where it divides the window
    t0 = np.datetime64("2026-01-01T00:00")
    set_wrap(ax, wrapx=(t0, t0 + np.timedelta64(1, "D")))
    x0 = float(ax.xaxis.convert_units(t0))
    xticks = _arr(ax.xaxis.get_major_locator()())
    assert xticks[0] == x0 and xticks[-1] == x0 + 1.0
    assert np.allclose(np.diff(xticks), xticks[1] - xticks[0])

    # edge_ticks=False leaves the locator alone, and clearing a window restores it
    _, ax2 = plt.subplots()
    before = ax2.yaxis.get_major_locator()
    set_wrap(ax2, wrapy=WRAP360, edge_ticks=False)
    assert ax2.yaxis.get_major_locator() is before
    set_wrap(ax2, wrapy=WRAP360)
    set_wrap(ax2, wrapy=False)
    assert ax2.yaxis.get_major_locator() is before


def test_set_wrap_pi_window_ticks() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapx=(0.0, 2.0 * np.pi), wrapy=(-np.pi, np.pi))
    # Windows with edges at half multiples of pi tick in steps of pi/2,
    # labelled as fractions of pi
    xticks = _arr(ax.xaxis.get_major_locator()())
    yticks = _arr(ax.yaxis.get_major_locator()())
    assert np.allclose(xticks, np.pi / 2.0 * np.arange(5))
    assert np.allclose(yticks, np.pi / 2.0 * np.arange(-2, 3))
    xfmt = ax.xaxis.get_major_formatter()
    yfmt = ax.yaxis.get_major_formatter()
    assert [xfmt(t) for t in xticks] == ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
    assert [yfmt(t) for t in yticks] == [r"$-\pi$", r"$-\pi/2$", "0", r"$\pi/2$", r"$\pi$"]
    # Clearing the window restores the formatter along with the locator
    set_wrap(ax, wrapx=False)
    assert not isinstance(ax.xaxis.get_major_formatter(), _PiFormatter)


def test_wrap_true_requires_stored_window() -> None:
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="wrapy=True"):
        plot_wrapped(ax, [0.0, 1.0], [350.0, 370.0], wrapy=True)
    set_wrap(ax, wrapy=WRAP360)
    (ln,) = plot_wrapped(ax, [0.0, 1.0], [350.0, 370.0], wrapy=True)
    assert np.nanmax(_arr(ln.get_ydata())) <= 360.0


def test_set_wrap_rejects_true() -> None:
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="not valid in set_wrap"):
        set_wrap(ax, wrapy=True)


def test_set_wrap_explicit_kwarg_overrides_stored() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360)
    (ln,) = plot_wrapped(ax, [0.0, 1.0], [350.0, 370.0], wrapy=(0.0, 720.0))
    ydata = _arr(ln.get_ydata())
    assert np.nanmax(ydata) == 370.0
    assert not np.isnan(ydata).any()


def test_set_wrap_false_disables_for_one_call() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360)
    (ln,) = plot_wrapped(ax, [0.0, 1.0], [350.0, 370.0], wrapy=False)
    assert np.nanmax(_arr(ln.get_ydata())) == 370.0


def test_set_wrap_false_clears_stored_window() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360)
    set_wrap(ax, wrapy=False)
    (ln,) = plot_wrapped(ax, [0.0, 1.0], [350.0, 370.0])
    assert np.nanmax(_arr(ln.get_ydata())) == 370.0


def test_set_wrap_updates_are_merged_per_axis() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360)
    set_wrap(ax, wrapx=(0.0, 1.0))  # must not clear the stored y window
    (ln,) = plot_wrapped(ax, [0.0, 0.5], [350.0, 370.0])
    assert np.nanmax(_arr(ln.get_ydata())) <= 360.0


# datetimes


def test_datetime_data_and_window() -> None:
    _, ax = plt.subplots()
    t0 = np.datetime64("2026-01-01T00:00")
    times = t0 + np.arange(48) * np.timedelta64(1, "h")
    (ln,) = plot_wrapped(ax, times, np.arange(48.0), wrapx=(t0, t0 + np.timedelta64(1, "D")))
    x0 = float(ax.xaxis.convert_units(t0))
    xdata = _arr(ln.get_xdata())
    assert np.nanmin(xdata) >= x0 and np.nanmax(xdata) <= x0 + 1.0
    # The axis learned the date converter, so ticks format as dates
    assert ax.xaxis.get_converter() is not None


def test_datetime_window_in_set_wrap() -> None:
    _, ax = plt.subplots()
    t0 = np.datetime64("2026-01-01T00:00")
    set_wrap(ax, wrapx=(t0, t0 + np.timedelta64(1, "D")))
    times = t0 + np.arange(48) * np.timedelta64(1, "h")
    (ln,) = plot_wrapped(ax, times, np.arange(48.0))
    x0 = float(ax.xaxis.convert_units(t0))
    assert np.nanmax(_arr(ln.get_xdata())) <= x0 + 1.0


def test_datetime_wrap_y_of_numeric_angle() -> None:
    _, ax = plt.subplots()
    t0 = np.datetime64("2026-01-01T00:00")
    times = t0 + np.arange(100) * np.timedelta64(1, "h")
    (ln,) = plot_wrapped(ax, times, 30.0 * np.arange(100.0), wrapy=WRAP360)
    ydata = _arr(ln.get_ydata())
    assert np.nanmax(ydata) <= 360.0 and np.isnan(ydata).sum() > 0


# smoke tests


def test_smoke_render_all_helpers() -> None:
    fig, ax = plt.subplots()
    set_wrap(ax, wrapy=WRAP360)
    x = np.linspace(0.0, 10.0, 100)
    plot_wrapped(ax, x, 100.0 * x, label="line")
    scatter_wrapped(ax, x[::10], 100.0 * x[::10], label="points")
    fill_between_wrapped(ax, x, 90.0 * x, 110.0 * x, alpha=0.3, label="band")
    step_wrapped(ax, x, 100.0 * x, where="post")
    stairs_wrapped(ax, 100.0 * x[:-1], x)
    stairs_wrapped(ax, 100.0 * x[:-1], x, fill=True, alpha=0.3)
    errorbar_wrapped(ax, x[::20], 100.0 * x[::20], yerr=20.0 + x[::20], fmt="o", capsize=2)
    ax.legend(loc="upper left")
    fig.canvas.draw()


def test_smoke_render_wrap_both_axes() -> None:
    fig, ax = plt.subplots()
    theta = np.linspace(0.0, 2.0 * np.pi, 100)
    window = (-1.0, 1.0)
    plot_wrapped(ax, 1.2 * np.cos(theta), 1.2 * np.sin(theta), wrapx=window, wrapy=window)
    x_fill = np.linspace(-1.2, 1.2, 100)
    semi = np.sqrt(1.2**2 - x_fill**2)
    fill_between_wrapped(ax, x_fill, -semi, semi, wrapx=window, wrapy=window, alpha=0.3)
    fig.canvas.draw()


def test_import_does_not_pull_in_cartopy() -> None:
    """cartopy is a test-only dependency: importing mpl_wrap must never load it."""
    code = (
        "import mpl_wrap, mpl_wrap.geo, sys; "
        "assert not [m for m in sys.modules if m.startswith('cartopy')], "
        "'mpl_wrap imported cartopy'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_geographic_pole_folding_on_a_plain_axes() -> None:
    """The geographic flag works off a GeoAxes too, with no cartopy involved."""
    _, ax = plt.subplots()
    set_wrap(ax, wrapx=(-180.0, 180.0), geographic=True)
    (line,) = plot_wrapped(ax, [10.0, 10.0], [80.0, 100.0])
    x, y = line.get_xydata().T
    assert np.allclose(x[[0, 1]], 10.0) and np.allclose(y[[0, 1]], [80.0, 90.0])
    assert np.isnan(x[2])
    assert np.allclose(x[[3, 4]], -170.0) and np.allclose(y[[3, 4]], [90.0, 80.0])


def test_geographic_plain_axes_limits_span_the_globe() -> None:
    _, ax = plt.subplots()
    set_wrap(ax, geographic=True)  # the longitude window defaults to the globe
    assert ax.get_xlim() == (-180.0, 180.0)
    assert ax.get_ylim() == (-90.0, 90.0)
    assert np.array_equal(ax.get_yticks(), [-90.0, -45.0, 0.0, 45.0, 90.0])
    # An explicit y window wins, and set_lims=False leaves the limits alone.
    _, ax = plt.subplots()
    set_wrap(ax, wrapx=(-180.0, 180.0), wrapy=(-60.0, 60.0), geographic=True)
    assert ax.get_ylim() == (-60.0, 60.0)
    _, ax = plt.subplots()
    set_wrap(ax, wrapx=(-180.0, 180.0), geographic=True, set_lims=False)
    assert ax.get_ylim() == (0.0, 1.0)


# fill_around on a plain axes


def _corridor_verts(artist) -> np.ndarray:
    return np.vstack([p.vertices for p in artist.get_paths()])


def test_fill_around_plain_axes_is_a_corridor_in_data_units() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    artist = fill_around(ax, [0.0, 5.0, 10.0], [0.0, 0.0, 0.0], 1.0)
    verts = _corridor_verts(artist)
    assert np.allclose(verts[:, 0].min(), 0.0) and np.allclose(verts[:, 0].max(), 10.0)
    assert np.allclose(verts[:, 1].min(), -1.0) and np.allclose(verts[:, 1].max(), 1.0)
    assert artist in ax.collections
    assert ax.get_ylim()[0] <= -1.0 and ax.get_ylim()[1] >= 1.0  # autoscaled to the band


def test_fill_around_plain_axes_takes_per_point_widths() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    artist = fill_around(ax, [0.0, 10.0], [0.0, 0.0], [1.0, 3.0])
    verts = _corridor_verts(artist)
    assert np.allclose(verts[:, 1].max(), 3.0)
    assert np.allclose(verts[verts[:, 0] < 1e-9][:, 1].max(), 1.0)


def test_fill_around_plain_axes_wraps_into_the_window() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    set_wrap(ax, wrapy=(0.0, 360.0))
    artist = fill_around(ax, [0.0, 10.0], [359.0, 359.0], 2.0)
    verts = _corridor_verts(artist)
    assert verts[:, 1].min() >= 0.0 and verts[:, 1].max() <= 360.0
    assert (verts[:, 1] > 356.0).any() and (verts[:, 1] < 2.0).any()  # both sides of the seam


# fill_wrapped


def test_fill_wrapped_folds_a_ring_into_the_window_once() -> None:
    """A square across the seam fills [8, 10] and [0, 2], each once."""
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    artist = fill_wrapped(ax, [8.0, 12.0, 12.0, 8.0], [0.0, 0.0, 1.0, 1.0], wrapx=(0.0, 10.0))
    path = artist.get_paths()[0]
    for x, want in [(9.0, True), (1.0, True), (5.0, False), (11.0, False)]:
        assert path.contains_point((x, 0.5)) is want
    spans = sorted((v[:, 0].min(), v[:, 0].max()) for v in path.to_polygons())
    assert np.allclose(spans, [(0.0, 2.0), (8.0, 10.0)])  # two pieces, no overlap
    assert artist in ax.collections


def test_fill_wrapped_plain_axes_ignores_orientation_and_closure() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    x, y = [8.0, 12.0, 12.0, 8.0], [0.0, 0.0, 1.0, 1.0]
    a = fill_wrapped(ax, x, y, wrapx=(0.0, 10.0)).get_paths()[0]
    b = fill_wrapped(ax, x[::-1] + x[-1:], y[::-1] + y[-1:], wrapx=(0.0, 10.0)).get_paths()[0]
    assert np.allclose(a.get_extents().bounds, b.get_extents().bounds)


def test_fill_wrapped_plain_axes_splits_rings_at_nans() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    x = [0.0, 1.0, 1.0, np.nan, 3.0, 4.0, 4.0]
    y = [0.0, 0.0, 1.0, np.nan, 0.0, 0.0, 1.0]
    path = fill_wrapped(ax, x, y).get_paths()[0]
    assert path.contains_point((0.9, 0.2)) and path.contains_point((3.9, 0.2))
    assert not path.contains_point((2.0, 0.2))


def test_fill_wrapped_plain_axes_fills_both_lobes_of_a_figure_eight() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    for order in (1, -1):
        x, y = [0.0, 2.0, 2.0, 0.0][::order], [0.0, 1.0, 0.0, 1.0][::order]
        path = fill_wrapped(ax, x, y).get_paths()[0]
        assert path.contains_point((0.2, 0.5)) and path.contains_point((1.8, 0.5))


def test_fill_wrapped_plain_axes_edge_breaks_at_the_seam() -> None:
    pytest.importorskip("shapely")
    _, ax = plt.subplots()
    x, y = [8.0, 12.0, 12.0, 8.0], [0.0, 0.0, 1.0, 1.0]
    edge = fill_wrapped(ax, x, y, wrapx=(0.0, 10.0), edgecolor="k")._edge_path
    starts = edge.codes == Path.MOVETO
    v = edge.vertices
    assert v[:, 0].min() == 0.0 and v[:, 0].max() == 10.0  # both sides of the seam
    along_seam = (v[:-1, 0] == v[1:, 0]) & np.isin(v[1:, 0], [0.0, 10.0]) & ~starts[1:]
    assert not along_seam.any()


def test_fill_wrapped_rejects_an_unknown_pole() -> None:
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match=r"fill_wrapped\(\) pole='east'"):
        fill_wrapped(ax, [0.0, 1.0, 1.0], [0.0, 0.0, 1.0], pole="east")


def test_fill_wrapped_keeps_lobes_wound_opposite_ways() -> None:
    # Two squares wound opposite ways, joined along an edge they share.
    shapely = pytest.importorskip("shapely")
    from mpl_wrap import geo

    ring = shapely.Polygon(np.c_[[0, 1, 1, 4, 4, 2, 2, 0], [0, 0, 1, 1, 0, 0, 1, 1]])
    assert np.isclose(geo._polygons([ring]).area, 3.0)
    star = shapely.Polygon([(np.cos(a), np.sin(a)) for a in np.radians(90 + 144 * np.arange(5))])
    # The pentagram fills its centre too, by nonzero winding as matplotlib does.
    assert geo._polygons([star]).area > shapely.make_valid(star).area + 0.2


def test_fill_around_at_a_tiny_scale() -> None:
    pytest.importorskip("shapely")
    fig, ax = plt.subplots()
    region = fill_around(
        ax, np.linspace(0.0, 2.0, 20) * 1e-10, np.zeros(20), width=1e-11, wrapx=(0, 1e-10)
    )
    assert len(region.get_paths()[0].vertices) > 4
    plt.close(fig)


def test_fill_between_drifting_through_many_periods_stays_small() -> None:
    # Each stretch is tiled over only the periods it reaches, not every one.
    t = np.linspace(0.0, 100.0, 10_000)
    fig, ax = plt.subplots()
    band = fill_between_wrapped(ax, t, 720.0 * t - 20.0, 720.0 * t + 20.0, wrapy=WRAP360)
    assert len(_path(band).vertices) < 20 * len(t)
    plt.close(fig)


def test_fill_between_mapped_colours_stroke_only_the_band_edge() -> None:
    t = np.linspace(0.0, 10.0, 200)
    images = []
    for mapped in (False, True):
        fig, ax = plt.subplots(figsize=(3, 2), dpi=60)
        band = fill_between_wrapped(
            ax, t, 80.0 * t - 20.0, 80.0 * t + 20.0, wrapy=WRAP360, edgecolor="k", linewidth=2
        )
        if mapped:
            band.set_array(np.array([0.5]))
            band.set_cmap(ListedColormap(["C0"]))
        fig.canvas.draw()
        images.append(np.asarray(fig.canvas.buffer_rgba(), dtype=float))
        plt.close(fig)
    assert np.abs(images[0] - images[1]).max() < 1.0
