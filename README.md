# mpl_wrap

[![PyPI](https://img.shields.io/pypi/v/mpl_wrap)](https://pypi.org/project/mpl-wrap/)
[![Python versions](https://img.shields.io/pypi/pyversions/mpl_wrap)](https://pypi.org/project/mpl-wrap/)
[![Builds](https://github.com/scottshambaugh/mpl_wrap/actions/workflows/builds.yml/badge.svg?branch=main)](https://github.com/scottshambaugh/mpl_wrap/actions/workflows/builds.yml)
[![Tests](https://github.com/scottshambaugh/mpl_wrap/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/scottshambaugh/mpl_wrap/actions/workflows/tests.yml)

Matplotlib helper functions for plotting **wrapped, angular, or periodic data**: angles,
phases, times of day, longitudes, and anything else that repeats or rotates.

Manually plotting this data can be tricky. Using a modulus such as `y % 360` is simple,
but introduces a few problems:
* Line jumps at the crossing points, and lines that stop short of the wrap boundaries at the crossing points
* Aliasing when data spans multiple crossings, obscuring the real underlying behavior
* Completely broken rendering for fill_between

`mpl_wrap` solves these issues, and provides simple functions to make plotting wrapped
data easy.

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/wrapy_demo.png" alt="Unwrapped vs modulus vs mpl_wrap" width="600">
</p>

## Installation

```
pip install mpl_wrap
```

Or install from source:

```
git clone https://github.com/scottshambaugh/mpl_wrap.git
cd mpl_wrap
uv sync --group dev
```

## Basic Usage

```python
import numpy as np
import matplotlib.pyplot as plt
from mpl_wrap import set_wrap, plot_wrapped, fill_between_wrapped, errorbar_wrapped

t = np.linspace(0, 10, 500)
angle = 80.0 * t  # degrees
width = 5.0 + 4.0 * t  # degrees

fig, ax = plt.subplots()
set_wrap(ax, wrapy=(0, 360))  # helpers on ax now wrap y into (0, 360)
fill_between_wrapped(ax, t, angle - width, angle + width, alpha=0.3, label='uncertainty')
plot_wrapped(ax, t, angle, label='angle')
ax.set(xlabel="time (s)", ylabel="angle (deg)")
ax.legend()
```

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/basic_usage.png" alt="Basic usage: wrapped angle with uncertainty band and error bars" width="600">
</p>

The helpers mirror their matplotlib counterparts, taking the target `Axes` as
the first argument plus optional `wrapx` / `wrapy` `(min, max)` windows:

| mpl_wrap                                 | mirrors           |
| ---------------------------------------- | ----------------- |
| `plot_wrapped(ax, x, y, ...)`            | `ax.plot`         |
| `scatter_wrapped(ax, x, y, ...)`         | `ax.scatter`      |
| `hlines_wrapped(ax, y, xmin, xmax)`      | `ax.hlines`       |
| `vlines_wrapped(ax, x, ymin, ymax)`      | `ax.vlines`       |
| `axhspan_wrapped(ax, ymin, ymax)`        | `ax.axhspan`      |
| `axvspan_wrapped(ax, xmin, xmax)`        | `ax.axvspan`      |
| `fill_between_wrapped(ax, x, y1, y2)`    | `ax.fill_between` |
| `fill_betweenx_wrapped(ax, y, x1, x2)`   | `ax.fill_betweenx`|
| `step_wrapped(ax, x, y, where=...)`      | `ax.step`         |
| `stairs_wrapped(ax, values, edges)`      | `ax.stairs`       |
| `errorbar_wrapped(ax, x, y, yerr, xerr)` | `ax.errorbar`     |

Plus `fill_around(ax, x, y, width)`, a fill of constant `width` around a line,
and `fill_wrapped(ax, x, y)`, the inside of a closed ring, mirroring `ax.fill`.
They need *shapely* (`pip install mpl_wrap[geo]`).

Each returns the same artist type as the method it mirrors, in the same `Axes`
container. The two span helpers return a *list* of `Rectangle`, since a band
across the wrap edge is two rectangles.

Passing `wrapx=False` / `wrapy=False` disables wrapping for a single call (or
clears the stored window when passed to `set_wrap`), and `wrapx=True` /
`wrapy=True` requires the stored window.
`set_wrap` also sets the axis limits to the window by default, and ticks the
window evenly so that ticks land exactly on the window edges, at about the
automatic tick density. Opt out with `set_lims=False` / `edge_ticks=False`,
or pass `seam_lines=True` to mark the window edges with lines.

You must pass the original unwrapped data for these to work.
If your data is already wrapped, [`np.unwrap`](https://numpy.org/doc/stable/reference/generated/numpy.unwrap.html) may be able to recover that if it's sampled at a high enough rate.

### API

The helpers are free functions, and are also available as methods on an
`AxesWrap` axes. These three are equivalent:

```python
from mpl_wrap import set_wrap, plot_wrapped, wrap_axes

# 1. Free functions, on any existing axes
fig, ax = plt.subplots()
set_wrap(ax, wrapy=(0, 360))
plot_wrapped(ax, t, angle)

# 2. Methods on an AxesWrap axes, created with the "wrap" projection
fig, ax = plt.subplots(subplot_kw={"projection": "wrap"})
ax.set_wrap(wrapy=(0, 360))
ax.plot_wrapped(t, angle)

# 3. Methods on an existing axes, upgraded in place from Axes to AxesWrap
fig, ax = plt.subplots()
wrap_axes(ax, wrapy=(0, 360))
ax.plot_wrapped(t, angle)
```

The data processing is also exposed on its own: `wrap_line` and `wrap_points`
take data plus windows and return the wrapped arrays without plotting anything
(also available as `AxesWrap` methods). `wrap_line(..., return_samples=True)`
also returns where each input sample landed in the output, for putting markers
or colours back on the data points after the edge wrapping inserts vertices.

### Wrapping x, y, or both

Both axes can be wrapped independently or together:

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/circle_demo.png" alt="Circle wrapped in x, y, and both" width="500">
</p>

### Datetime data

Datetime data and windows work on either axis. Here a five-day series is wrapped
to show a time-of-day view:

```python
set_wrap(ax, wrapx=(t0, t0 + np.timedelta64(1, "D")))
plot_wrapped(ax, times, signal)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/datetime_demo.png" alt="Datetime wrapping" width="600">
</p>

### Geographic data (longitude and latitude)

When wrapping around a globe, latitude is not periodic. A track that runs past the north pole comes back down the opposite side of the Earth, 180 deg away in longitude.
With `geographic=True`, `mpl_wrap` folds latitude at the poles and wraps longitude
at the antimeridian. The helper functions `fold_poles` and `unfold_poles` can be used to do this operation on the data directly. On a cartopy `GeoAxes` this is on by default, but it works with
normal axes as well.

```python
import cartopy.crs as ccrs
from mpl_wrap import fill_around, plot_wrapped, scatter_wrapped

x = np.linspace(0, 720, 400)
lon = -160 + 0.3 * x
lat = x

fig, ax = plt.subplots(subplot_kw={"projection": ccrs.Robinson()})
ax.set_global()
ax.coastlines()

fill_around(ax, lon, lat, 5, alpha=0.3)  # 5 deg either side
plot_wrapped(ax, lon, lat)
scatter_wrapped(ax, lon[::40], lat[::40])
```

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/geo_demo.png" alt="A ground track crossing the poles and the dateline on a Robinson projection" width="600">
</p>

On a geographic axes `fill_around`'s `width` is in degrees of arc on the
sphere. `fill_wrapped` fills a closed shape. Which side of the area's boundary
to shade is ambiguous, so it automatically fills the smaller region, or the one
holding the pole you pass as `pole="north"` or `pole="south"`. The filled
helpers need shapely, which cartopy already installs.

```python
from cartopy.geodesic import Geodesic
from mpl_wrap import fill_wrapped

# A circle of radius 5000 km
lon, lat = Geodesic().circle(-75, -55, 5_000_000, n_samples=360).T

fill_wrapped(ax, lon, lat, facecolor=("C0", 0.3), edgecolor="C0")  # the smaller area (default)
fill_wrapped(ax, lon, lat, pole="north", facecolor=("C0", 0.3), edgecolor="C0")  # the side with the north pole
```

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/fill_demo.png" alt="Demonstration of fill_wrapped on a world map" width="700">
</p>

Geodetic routines keep latitude within the poles, so a track from one arrives
with a 180° jump in longitude wherever it passed over a pole. `unfold_poles`
undoes that, making the track continuous past the poles as the helpers expect:

```python
lon, lat = unfold_poles(lon, lat)  # then plot_wrapped(ax, lon, lat) as above
```

cartopy's path transform emits a shapely `RuntimeWarning` for every NaN-broken
line on a `GeoAxes`, which is every seam crossing. `mpl_wrap` silences that one
message when it draws on a `GeoAxes`. A plain `ax.plot` with a NaN in it does
the same thing and is not affected.

### Radians

Windows that are multiples of π/2 are automatically detected and labeled with ticks that are fractions of π.

```python
set_wrap(ax, wrapy=(-np.pi, np.pi))
plot_wrapped(ax, t, angle)
```

<p align="center">
  <img src="https://raw.githubusercontent.com/scottshambaugh/mpl_wrap/main/docs/pi_demo.png" alt="pi demo" width="600">
</p>
