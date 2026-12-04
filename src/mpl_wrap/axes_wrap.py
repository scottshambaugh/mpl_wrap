"""The mpl_wrap helpers as Axes methods: the ``AxesWrap`` class.

``AxesWrap`` is a regular ``matplotlib.axes.Axes`` subclass that exposes the
mpl_wrap helpers as methods (``ax.plot_wrapped(...)``). Create one with the
``"wrap"`` projection, or upgrade an existing axes of any projection in place
with `wrap_axes`. The inherited plotting methods are untouched, so wrapped and
unwrapped artists mix freely on one axes.
"""

from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.projections import register_projection

from mpl_wrap import data as _data
from mpl_wrap import geo as _geo
from mpl_wrap import plot as _plot
from mpl_wrap.artists import WrapFillBetween, WrapStepPatch
from mpl_wrap.plot import WrapSpec

__all__ = [
    "AxesWrap",
    "AxesWrapBase",
    "wrap_axes",
]


class AxesWrapBase(Axes):
    """Base class of every wrap-enabled axes, adding the mpl_wrap helper methods.

    Not used directly: `AxesWrap` is its rectilinear form, and `wrap_axes`
    derives a variant from it for the class of an existing axes of any
    projection. Useful as the ``isinstance`` check for "has the wrap methods".
    """

    # The original (importable) class the variant was derived from, for pickling.
    _axes_wrap_base: type[Axes] = Axes

    def set_wrap(self, *args: Any, **kwargs: Any) -> "AxesWrapBase":
        """Store wrap window(s) on this axes. See `mpl_wrap.set_wrap`. Returns self."""
        _plot.set_wrap(self, *args, **kwargs)
        return self

    def plot_wrapped(self, *args: Any, **kwargs: Any) -> list[Line2D]:
        """Plot a line wrapped into the window. See `mpl_wrap.plot_wrapped`."""
        return _plot.plot_wrapped(self, *args, **kwargs)

    def scatter_wrapped(self, *args: Any, **kwargs: Any) -> PathCollection:
        """Scatter points folded into the window. See `mpl_wrap.scatter_wrapped`."""
        return _plot.scatter_wrapped(self, *args, **kwargs)

    def hlines_wrapped(self, *args: Any, **kwargs: Any) -> LineCollection:
        """Horizontal lines split at the seam. See `mpl_wrap.hlines_wrapped`."""
        return _plot.hlines_wrapped(self, *args, **kwargs)

    def vlines_wrapped(self, *args: Any, **kwargs: Any) -> LineCollection:
        """Vertical lines split at the seam. See `mpl_wrap.vlines_wrapped`."""
        return _plot.vlines_wrapped(self, *args, **kwargs)

    def axhspan_wrapped(self, *args: Any, **kwargs: Any) -> list[Rectangle]:
        """Horizontal band folded into the window. See `mpl_wrap.axhspan_wrapped`."""
        return _plot.axhspan_wrapped(self, *args, **kwargs)

    def axvspan_wrapped(self, *args: Any, **kwargs: Any) -> list[Rectangle]:
        """Vertical band folded into the window. See `mpl_wrap.axvspan_wrapped`."""
        return _plot.axvspan_wrapped(self, *args, **kwargs)

    def fill_between_wrapped(self, *args: Any, **kwargs: Any) -> WrapFillBetween:
        """Fill a band wrapped into the window. See `mpl_wrap.fill_between_wrapped`."""
        return _plot.fill_between_wrapped(self, *args, **kwargs)

    def fill_betweenx_wrapped(self, *args: Any, **kwargs: Any) -> WrapFillBetween:
        """Fill a band along y, wrapped into the window. See `mpl_wrap.fill_betweenx_wrapped`."""
        return _plot.fill_betweenx_wrapped(self, *args, **kwargs)

    def fill_wrapped(self, *args: Any, **kwargs: Any) -> WrapFillBetween:
        """Fill a closed ring wrapped into the window. See `mpl_wrap.fill_wrapped`."""
        return _plot.fill_wrapped(self, *args, **kwargs)

    def step_wrapped(self, *args: Any, **kwargs: Any) -> list[Line2D]:
        """Step plot wrapped into the window. See `mpl_wrap.step_wrapped`."""
        return _plot.step_wrapped(self, *args, **kwargs)

    def stairs_wrapped(self, *args: Any, **kwargs: Any) -> WrapStepPatch:
        """Staircase wrapped into the window. See `mpl_wrap.stairs_wrapped`."""
        return _plot.stairs_wrapped(self, *args, **kwargs)

    def errorbar_wrapped(self, *args: Any, **kwargs: Any) -> ErrorbarContainer:
        """Errorbars wrapped into the window. See `mpl_wrap.errorbar_wrapped`."""
        return _plot.errorbar_wrapped(self, *args, **kwargs)

    def wrap_line(
        self,
        x: Any,
        y: Any,
        *,
        wrapx: WrapSpec = None,
        wrapy: WrapSpec = None,
        return_samples: bool = False,
    ) -> tuple[np.ndarray, ...]:
        """Return a polyline's wrapped data without plotting it.

        The axes-aware form of `mpl_wrap.wrap_line`: windows default to those
        stored by ``set_wrap``, and datetime data and windows are converted
        through the axis units.
        """
        g = _geo.resolve(self)
        x, y, wx, wy = _plot._prepare_xy(self, x, y, wrapx, wrapy)
        wx, wy = _plot._geo_windows(g, wx, wy)
        return _data.wrap_line(
            x, y, wrapx=wx, wrapy=wy, geographic=g.on, return_samples=return_samples
        )

    def wrap_points(
        self, x: Any, y: Any, *, wrapx: WrapSpec = None, wrapy: WrapSpec = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return points folded into the window without plotting them.

        The axes-aware form of `mpl_wrap.wrap_points`: windows default to those
        stored by ``set_wrap``, and datetime data and windows are converted
        through the axis units.
        """
        g = _geo.resolve(self)
        x, y, wx, wy = _plot._prepare_xy(self, x, y, wrapx, wrapy)
        wx, wy = _plot._geo_windows(g, wx, wy)
        return _data.wrap_points(x, y, wrapx=wx, wrapy=wy, geographic=g.on)

    def __reduce__(self) -> tuple[Any, ...]:
        # Wrap classes made by _axes_wrap_class cannot be pickled by reference,
        # so pickle the importable base class and re-derive the class on load.
        return (_rebuild_axes_wrap, (self._axes_wrap_base,), self.__getstate__())


class AxesWrap(AxesWrapBase):
    """A rectilinear ``Axes`` with the mpl_wrap helpers available as methods.

    Create one with the ``"wrap"`` projection::

        fig, ax = plt.subplots(subplot_kw={"projection": "wrap"})
        ax.set_wrap(wrapy=(0, 360))
        ax.plot_wrapped(x, y)

    or upgrade an existing axes with `wrap_axes`.
    """

    name = "wrap"


register_projection(AxesWrap)


# One wrap-enabled class per base class, so repeated upgrades and unpickling
# reuse the same type.
_wrap_classes: dict[type[Axes], type[AxesWrapBase]] = {}


def _axes_wrap_class(base: type[Axes]) -> type[AxesWrapBase]:
    """Return the wrap-enabled class for a given ``Axes`` (sub)class."""
    if issubclass(base, AxesWrapBase):
        return base
    if base is Axes:
        return AxesWrap
    if base not in _wrap_classes:
        cls = type(f"AxesWrap{base.__name__}", (AxesWrapBase, base), {"_axes_wrap_base": base})
        _wrap_classes[base] = cls
    return _wrap_classes[base]


def _rebuild_axes_wrap(base: type[Axes]) -> AxesWrapBase:
    """Recreate an empty wrapped axes for unpickling (state is applied after)."""
    cls = _axes_wrap_class(base)
    return cls.__new__(cls)


def wrap_axes(
    ax: Axes,
    wrapx: WrapSpec = None,
    wrapy: WrapSpec = None,
    *,
    set_lims: bool = True,
    edge_ticks: bool = True,
    seam_lines: bool = False,
    seam_kwargs: dict[str, Any] | None = None,
    geographic: bool | None = None,
) -> AxesWrapBase:
    """Upgrade an existing axes in place to an `AxesWrap`.

    The axes' class is swapped for a wrap-enabled variant of its current class,
    adding the ``*_wrapped`` methods while keeping its projection (rectilinear,
    polar, ...) and all existing state. Window arguments are forwarded to
    `set_wrap`. Upgraded axes remain picklable.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to upgrade, modified in place.
    wrapx, wrapy, set_lims, edge_ticks, seam_lines, seam_kwargs, geographic
        Forwarded to `set_wrap`.

    Returns
    -------
    AxesWrapBase
        The same axes instance, now with the wrap methods.
    """
    ax.__class__ = _axes_wrap_class(type(ax))
    assert isinstance(ax, AxesWrapBase)
    ax.set_wrap(
        wrapx,
        wrapy,
        set_lims=set_lims,
        edge_ticks=edge_ticks,
        seam_lines=seam_lines,
        seam_kwargs=seam_kwargs,
        geographic=geographic,
    )
    return ax
