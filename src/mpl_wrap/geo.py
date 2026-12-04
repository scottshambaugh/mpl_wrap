"""Geographic coordinates: longitude/latitude in degrees, and cartopy axes.

Three layers, all internal to mpl_wrap.

Pole folding. Latitude is not periodic: a track running past the north pole
comes back down the antipodal meridian, 180 degrees away in longitude.
`fold_poles` folds points and `pole_polyline` folds a polyline, routing the
line to the pole and breaking it there. Longitude is periodic and is wrapped by
`mpl_wrap.data` as usual.

Regions. A filled band on the globe is built as a closed shape in the
(longitude, unwrapped latitude) plane and mapped onto the sphere by
`to_sphere`, so it covers the same ground in every projection. This needs
shapely.

Axes. A cartopy ``GeoAxes`` has ``transData`` in projected units (metres, for
most projections) while the data is in degrees, carried by a ``transform=``
CRS, so limits, clip paths and seam lines go through that CRS. cartopy is
optional: it is imported lazily and only for an axes that is already a
``GeoAxes``, so importing this module never loads it.
"""

import sys
import warnings
from typing import Any, NamedTuple

import numpy as np
from matplotlib.axes import Axes

__all__ = [
    "unfold_poles",
]

# Latitude is bounded by the poles and is not periodic: a track running past a
# pole comes back down the far side, at the antipodal longitude.
LAT_MIN, LAT_MAX = -90.0, 90.0
LON_MIN, LON_MAX = -180.0, 180.0
_LAT_PERIOD = LAT_MAX - LAT_MIN  # 180: the latitude span from pole to pole
_ANTIPODE = 180.0  # the longitude shift applied on crossing a pole

# Regions are densified so that no edge is longer than this, in degrees. A
# projection bends each straight lon/lat edge into a curve, and given only the
# endpoints of a long edge it can put the inside of the polygon on the wrong
# side. Near a pole a few degrees of longitude is most of the way round the map.
_MAX_EDGE = 1.0

# Regions are unioned on a grid this fine relative to their coordinates, well
# above rounding error and far below anything drawn.
_GRID = 1e-12
# Regions stop this far short of the poles, in degrees, far below anything drawn.
_POLE_GAP = 1e-9


def _shapely() -> Any:
    """The shapely package, which builds the regions, with a clear error if missing."""
    try:
        import shapely  # type: ignore[import-untyped]
        import shapely.affinity  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Filled regions on a geographic axes need shapely. Install it with "
            "'pip install mpl_wrap[geo]' (cartopy already includes it)."
        ) from exc
    return shapely


def _ccrs() -> Any:
    """The ``cartopy.crs`` module, with a clear error if cartopy is missing.

    Only reached for an axes that is already a ``GeoAxes``, so in practice
    cartopy is already imported by the time this runs.
    """
    try:
        import cartopy.crs as ccrs  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "A GeoAxes needs cartopy. Install it with 'pip install cartopy'."
        ) from exc
    return ccrs


def _cached(cache: dict[Any, Any], key: Any, compute: Any) -> Any:
    """``compute()``, kept in ``cache`` under ``key``, or run afresh if it is unhashable."""
    try:
        if key in cache:
            return cache[key]
    except TypeError:
        return compute()
    cache[key] = value = compute()
    return value


def _short_way(dlon: Any) -> Any:
    """A longitude step taken the short way round, in [-180, 180)."""
    return (dlon + _ANTIPODE) % (2 * _ANTIPODE) - _ANTIPODE


def pole_bands(lat: np.ndarray) -> np.ndarray:
    """The pole-to-pole band each latitude falls in.

    Band ``m`` spans ``[-90 + 180m, 90 + 180m)``, so band 0 is the real
    latitude range and an out-of-range latitude sits in a band either side.
    """
    return np.floor((lat - LAT_MIN) / _LAT_PERIOD)


def fold_poles(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold out-of-range latitudes back over the pole, pointwise.

    A latitude past a pole is reflected back over it and its longitude moved to
    the antipodal meridian, which is where that point is on the globe:
    ``lat=100`` is 80 degrees north at ``lon+180``. Odd bands are the reflected
    ones. In-range and non-finite latitudes pass through with their longitude
    untouched.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    finite = np.isfinite(lat)
    m = pole_bands(np.where(finite, lat, 0.0))
    resid = np.where(finite, lat - _LAT_PERIOD * m, lat)
    reflected = finite & ((m % 2) != 0)
    return (
        np.where(reflected, lon + _ANTIPODE, lon),
        np.where(reflected, -resid, resid),
    )


def unfold_poles(lon: Any, lat: Any) -> tuple[np.ndarray, np.ndarray]:
    """Make a folded longitude/latitude track continuous past the poles.

    Geodetic routines keep latitude within the poles, so a track passing over
    a pole arrives as a jump of 180 degrees in longitude at the pole. This is
    the inverse of `fold_poles`: at each such pass the latitude continues past
    the pole and the longitude is shifted back to the meridian the track was
    on, so the result can be passed straight to `plot_wrapped` on a geographic
    axes. Longitude is also unwrapped across the antimeridian.

    A pass is a step of more than 90 degrees in longitude between consecutive
    samples, at the pole given by the sign of the latitude there. That takes
    the track to be sampled finely enough that consecutive samples are within
    a quarter turn of each other in longitude, as a ground track is. Passes
    over alternating poles carry the track on past each one, and two passes
    over the same pole turn it back.

    Parameters
    ----------
    lon, lat : array-like
        Longitude and latitude in degrees, latitude within +/-90.

    Returns
    -------
    (np.ndarray, np.ndarray)
        The continuous longitude and latitude. Non-finite samples pass through
        and do not count as a pass.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if len(lon) == 0:
        return lon.copy(), lat.copy()
    finite = np.isfinite(lon) & np.isfinite(lat)
    lon_ok, lat_ok = np.where(finite, lon, 0.0), np.where(finite, lat, 0.0)
    step = _short_way(np.diff(lon_ok))
    passes = (np.abs(step) > 0.5 * _ANTIPODE) & finite[:-1] & finite[1:]
    # From an even band the north pole leads up and the south pole down, and
    # from an odd band the reverse, so alternating poles carry the track on
    # past each one and the same pole twice turns it back.
    at = np.nonzero(passes)[0]
    north = lat_ok[at] + lat_ok[at + 1] > 0
    even = np.arange(len(at)) % 2 == 0
    steps = np.zeros(len(lon) - 1)
    steps[at] = np.where(north == even, 1.0, -1.0)
    band = np.concatenate([[0.0], np.cumsum(steps)])
    odd = band % 2 != 0
    out_lat = np.where(odd, _LAT_PERIOD * band - lat, lat + _LAT_PERIOD * band)
    out_lon = np.where(odd, lon - _ANTIPODE, lon)
    # With the passes undone, what is left is ordinary antimeridian wrapping.
    step = _short_way(np.diff(np.where(finite, out_lon, 0.0)))
    unwrapped = out_lon[0] + np.concatenate([[0.0], np.cumsum(step)])
    return np.where(finite, unwrapped, lon), np.where(finite, out_lat, lat)


def pole_polyline(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fold a polyline's latitude over the poles as one NaN-broken polyline.

    Vectorized like `_wrap_polyline`. Each band boundary a segment crosses is a
    pole, so the line is routed up to the pole, broken with a NaN, and resumed
    from the same pole at the antipodal longitude. Longitude is left unwrapped
    for `_wrap_polyline` to fold into the longitude window afterwards.

    Returns the folded coordinates plus the output index of each input sample,
    since the routing inserts vertices in between.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    n = len(lat)
    if n == 0:
        return lon.copy(), lat.copy(), np.empty(0, dtype=np.intp)

    finite = np.isfinite(lon) & np.isfinite(lat)
    m = np.where(finite, pole_bands(np.where(finite, lat, 0.0)), 0.0)
    fold_lon, fold_lat = fold_poles(lon, lat)

    dm = np.where(finite[:-1] & finite[1:], m[1:] - m[:-1], 0.0).astype(np.int64)
    ncross = np.abs(dm)
    total = int(ncross.sum())
    if total == 0:
        return fold_lon, fold_lat, np.arange(n)

    before = np.concatenate([[0], np.cumsum(ncross)])  # crossings before each sample
    sample_idx = np.arange(n) + 3 * before
    out_lon = np.empty(n + 3 * total)
    out_lat = np.empty_like(out_lon)
    out_lon[sample_idx] = fold_lon
    out_lat[sample_idx] = fold_lat

    seg = np.repeat(np.arange(n - 1), ncross)  # segment each crossing belongs to
    rank = np.arange(total) - np.repeat(before[:-1], ncross)  # rank within segment
    asc = dm[seg] > 0
    level = np.where(asc, m[:-1][seg] + 1 + rank, m[:-1][seg] - rank)
    lat_c = LAT_MIN + level * _LAT_PERIOD  # the unfolded latitude of the boundary
    lat_i, lat_j = lat[:-1][seg], lat[1:][seg]
    lon_i, lon_j = lon[:-1][seg], lon[1:][seg]
    lon_c = lon_i + (lat_c - lat_i) / (lat_j - lat_i) * (lon_j - lon_i)

    # Odd boundaries are the north pole, even ones the south. The bands either
    # side of it decide whether each end of the route is on the antipodal meridian.
    pole = np.where(level % 2 != 0, LAT_MAX, LAT_MIN)
    exit_band = np.where(asc, level - 1, level)
    enter_band = np.where(asc, level, level - 1)

    start = sample_idx[:-1][seg] + 1 + 3 * rank  # first of the crossing's 3 vertices
    out_lat[start] = out_lat[start + 2] = pole
    out_lat[start + 1] = np.nan
    out_lon[start] = lon_c + _ANTIPODE * (exit_band % 2)
    out_lon[start + 1] = np.nan
    out_lon[start + 2] = lon_c + _ANTIPODE * (enter_band % 2)
    return out_lon, out_lat, sample_idx


def _nonzero(ring: Any) -> np.ndarray:
    """The faces of a self-crossing polygon that matplotlib fills, by nonzero winding.

    The ring is cut at its crossings into faces, and each face is kept if the
    ring winds round it, either way and any number of times. Holes are cut
    out after.
    """
    shapely = _shapely()
    xy = np.asarray(ring.exterior.coords)[:, :2]
    faces = shapely.get_parts(
        shapely.polygonize(shapely.get_parts(shapely.unary_union(shapely.LineString(xy))))
    )
    if not len(faces):
        return faces
    points = shapely.get_coordinates(shapely.point_on_surface(faces))
    a = xy[None, :-1] - points[:, None]
    b = xy[None, 1:] - points[:, None]
    turns = np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], (a * b).sum(-1))
    winding = np.round(turns.sum(axis=1) / (2 * np.pi))
    shape = shapely.unary_union(faces[winding != 0])
    for hole in ring.interiors:
        shape = shape.difference(shapely.Polygon(hole))
    return shapely.get_parts(shape)


def _polygons(rings: Any) -> Any:
    """Union rings into one valid area, dropping anything that is not a polygon.

    A self-crossing ring fills as matplotlib fills it. Cutting and unioning can
    leave stray points and lines behind, such as a band edge that just touches
    a pole, and only areas are kept. The union snaps to a grid fine relative to
    the coordinates, so pieces moved a whole period apart meet without a gap.
    """
    shapely = _shapely()
    rings = np.asarray(rings, dtype=object)
    valid = shapely.is_valid(rings)
    parts = shapely.get_parts(rings[valid])
    broken = shapely.get_parts(rings[~valid])
    areas = np.concatenate([parts, *map(_nonzero, broken[shapely.get_type_id(broken) == 3])])
    areas = areas[(shapely.get_type_id(areas) == 3) & ~shapely.is_empty(areas)]  # polygons
    if not len(areas):
        return shapely.Polygon()
    if len(areas) == 1:
        return areas[0]
    grid = _GRID * float(np.abs(shapely.total_bounds(areas)).max())
    return shapely.union_all(areas, grid_size=grid or None)


def _runs(good: np.ndarray, min_len: int = 2) -> Any:
    """The index runs of consecutive usable samples, each at least ``min_len`` long."""
    for run in np.split(np.arange(len(good)), np.nonzero(~good)[0]):
        run = run[good[run]]
        if len(run) >= min_len:
            yield run


def band_region(
    t: np.ndarray,
    f1: np.ndarray,
    f2: np.ndarray,
    along_lon: bool,
    limits: tuple[float, float],
    lon_min: float = LON_MIN,
) -> Any:
    """The closed region a band covers on the globe, as a shapely geometry.

    The ring runs out along one edge and back along the other in the
    (longitude, unwrapped latitude) plane, where it is an ordinary polygon, and
    `to_sphere` maps it onto the globe. ``limits`` and ``lon_min`` are passed
    through to it.
    """
    shapely = _shapely()
    t, f1, f2 = (np.asarray(v, dtype=float) for v in (t, f1, f2))
    good = np.isfinite(t) & np.isfinite(f1) & np.isfinite(f2)

    rings = []
    for run in _runs(good):
        # Out along one edge and back along the other. For fill_betweenx the two
        # edges are longitudes and ``t`` is the latitude they share.
        if along_lon:
            ring = np.vstack([np.c_[t[run], f1[run]], np.c_[t[run][::-1], f2[run][::-1]]])
        else:
            ring = np.vstack([np.c_[f1[run], t[run]], np.c_[f2[run][::-1], t[run][::-1]]])
        rings.append(shapely.Polygon(ring))
    if not rings:
        return shapely.Polygon()
    return to_sphere(_polygons(rings), limits, lon_min)


def _sphere_area(shape: Any) -> float:
    """The area of a lon/lat region on the unit sphere, in steradians.

    Exact in the cylindrical equal-area plane ``(lon, sin(lat))`` for a region
    whose edges are short, as `to_sphere` leaves them.
    """
    return float(
        _shapely()
        .transform(shape, lambda xy: np.c_[np.radians(xy[:, 0]), np.sin(np.radians(xy[:, 1]))])
        .area
    )


def _ring_path(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, set[float], int]:
    """A ring, read as `fill_wrapped` describes, as a path in the unwrapped lon/lat plane.

    The ring is closed, and runs along the pole line wherever it reaches a
    pole. A ring that winds round in longitude is closed along a pole
    line too, after rolling it to start at its vertex nearest that pole so the
    closing edges never cross it. Returns the closed path, the poles it
    touches, and its winding, the number of turns it makes in longitude.
    """

    def step(dlon: np.ndarray) -> np.ndarray:  # more than half a turn wraps the short way
        return np.where(np.abs(dlon) > _ANTIPODE, _short_way(dlon), dlon)

    def on_pole(lat: np.ndarray) -> np.ndarray:
        return np.isclose(np.abs(lat), LAT_MAX, rtol=0.0, atol=1e-9)

    # Closed by a straight edge back to the first vertex, as ax.fill closes,
    # unless it already ends there on the globe.
    ends_lon, ends_lat = fold_poles(lon[[0, -1]], lat[[0, -1]])
    closed = np.isclose(ends_lat[0], ends_lat[1], rtol=0.0, atol=1e-9) and (
        on_pole(ends_lat[0]) or abs(_short_way(ends_lon[1] - ends_lon[0])) < 1e-9
    )
    if not closed:
        lon = np.r_[lon, lon[-1] + step(lon[:1] - lon[-1])]
        lat = np.r_[lat, lat[:1]]
    # pole_bands puts the north pole itself in the band beyond it.
    lat = np.where(np.isclose(lat, LAT_MAX, rtol=0.0, atol=1e-10), LAT_MAX - 1e-10, lat)
    lon, lat, samples = pole_polyline(lon, lat)  # NaN-broken where an edge crosses a pole
    given = np.zeros(len(lon), dtype=bool)
    given[samples] = True
    keep = np.isfinite(lat)
    if not closed:
        keep[samples[-1]] = False  # the copy of the first vertex
    lon, lat, given = lon[keep], lat[keep], given[keep]
    pole = on_pole(lat)
    lat = np.where(pole, np.sign(lat) * LAT_MAX, lat)
    # A pole has no longitude, so the edges into and out of a vertex given on
    # one follow its neighbours' meridians, or its own toward the other pole.
    # Where an edge crosses a pole, the crossing keeps the edge's longitude.
    before, after = np.roll(np.arange(len(lon)), 1), np.roll(np.arange(len(lon)), -1)
    own = given & pole
    lon_in = np.where(own & ~pole[before], lon[before], lon)
    lon_out = np.where(own & ~pole[after], lon[after], lon)
    used = np.c_[np.ones(len(lon), dtype=bool), own]
    lon, lat = np.c_[lon_in, lon_out][used], np.c_[lat, lat][used]

    turn = step(np.roll(lon, -1) - lon)
    # A step along a pole line is a point on the globe, so may go either way
    # round: as few as can are turned to leave the fewest turns in longitude.
    free = (lat == np.roll(lat, -1)) & (np.abs(lat) == LAT_MAX)
    winding = int(np.round(turn.sum() / (2 * _ANTIPODE)))
    for sign in (1, -1):
        options = np.nonzero(free & (sign * turn > 0))[0]
        flip = options[np.argsort(-sign * turn[options])][: max(sign * winding, 0)]
        turn[flip] -= sign * 2 * _ANTIPODE
        winding -= sign * len(flip)
    poles = set(lat[np.abs(lat) == LAT_MAX].tolist())
    # Closed across the north pole, or the south if it touches the north alone.
    close = LAT_MIN if poles == {LAT_MAX} else LAT_MAX
    if winding:
        first = int(np.argmax(lat) if close == LAT_MAX else np.argmin(lat))
        lon, lat, turn = (np.roll(v, -first) for v in (lon, lat, turn))

    along = lon[0] + np.concatenate([[0.0], np.cumsum(turn)])
    path = np.c_[along, np.r_[lat, lat[:1]]]
    if winding:
        path = np.vstack([path, [[along[-1], close], [lon[0], close]]])
    return path, poles, winding


def _rings(x: Any, y: Any) -> Any:
    """Each ring's vertices, split at non-finite samples, as (x, y) pairs."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    for run in _runs(np.isfinite(x) & np.isfinite(y), min_len=3):
        yield x[run], y[run]


def ring_outline(x: Any, y: Any, geographic: bool) -> tuple[np.ndarray, np.ndarray]:
    """Each ring closed on itself, as a NaN-broken polyline for `wrap_line`.

    On the globe the ring is read as for its fill, and broken at each pass
    over a pole instead of running along the pole line.
    """
    pieces = []
    for ring_x, ring_y in _rings(x, y):
        if not geographic:
            pieces.append(np.c_[np.r_[ring_x, ring_x[0]], np.r_[ring_y, ring_y[0]]])
            continue
        path, _, winding = _ring_path(ring_x, ring_y)
        if winding:
            path = path[:-2]  # the closing edges along a pole line
        on_pole = np.abs(path[:, 1]) == LAT_MAX
        along_pole = np.nonzero(on_pole[:-1] & on_pole[1:])[0] + 1
        pieces.append(np.insert(path, along_pole, np.nan, axis=0))
    if not pieces:
        return np.empty(0), np.empty(0)
    line = np.vstack([np.vstack([p, [[np.nan, np.nan]]]) for p in pieces])[:-1]
    return line[:, 0], line[:, 1]


def ring_region(
    lon: np.ndarray,
    lat: np.ndarray,
    limits: tuple[float, float] = (LAT_MIN, LAT_MAX),
    lon_min: float = LON_MIN,
    pole: str | None = None,
) -> Any:
    """The region a closed ring bounds on the globe, as a shapely geometry.

    The side is chosen as `fill_wrapped` describes. Each NaN-separated run is
    its own ring, and the regions are unioned. ``limits`` and ``lon_min`` are
    as for `to_sphere`.
    """
    shapely = _shapely()
    target = {None: None, "north": LAT_MAX, "south": LAT_MIN}[pole]
    regions = []
    for ring_lon, ring_lat in _rings(lon, lat):
        path, poles, winding = _ring_path(ring_lon, ring_lat)
        if abs(winding) > 1:
            raise ValueError(
                f"fill_wrapped() ring winds {abs(winding)} times round the poles; "
                "a ring that bounds a region winds at most once."
            )
        # The path's polygon holds no pole, or a winding ring's closing pole.
        inside = to_sphere(_polygons([shapely.Polygon(path)]), lon_min=lon_min)
        if target is not None and target not in poles:
            keep = bool(winding) and target == path[-1, 1]
        elif not (winding or poles):
            keep = True
        else:
            # The smaller side, or on an exact hemisphere the path's own.
            keep = _sphere_area(inside) <= 2 * np.pi * (1 + 1e-6)
        regions.append(inside if keep else _complement(inside, lon_min))
    return _trim(_polygons(regions), limits, lon_min)


def to_sphere(
    shape: Any,
    limits: tuple[float, float] = (LAT_MIN, LAT_MAX),
    lon_min: float = LON_MIN,
) -> Any:
    """Map a polygon drawn in the unwrapped lon/lat plane onto the sphere.

    That plane covers the sphere many times over. The shape is cut along every
    pole line and every antimeridian, each piece is moved to where it lies on
    the globe (reflected over the pole and onto the antipodal meridian for an
    odd band of latitude, translated a whole turn in longitude), and the pieces
    are unioned back together. ``limits`` trims the result to the latitudes the
    target projection can place a vertex at, and ``lon_min`` is the west edge
    of the longitude window the result lands in.

    The result is densified to edges of at most `_MAX_EDGE` degrees, which
    leaves the region and its area unchanged.
    """
    shapely = _shapely()
    affine_transform = shapely.affinity.affine_transform
    if shape.is_empty:
        return shapely.Polygon()

    def unfold_pole(piece: Any, m: int) -> Any:
        # An odd band is reflected over the pole and onto the antipodal meridian.
        if m % 2:
            return affine_transform(piece, [1, 0, 0, -1, _ANTIPODE, _LAT_PERIOD * m])
        return affine_transform(piece, [1, 0, 0, 1, 0, -_LAT_PERIOD * m])

    def unturn(piece: Any, k: int) -> Any:
        return affine_transform(piece, [1, 0, 0, 1, -2 * _ANTIPODE * k, 0])

    sphere = _tiles(shape, True, LAT_MIN, _LAT_PERIOD, unfold_pole)
    if sphere.is_empty:
        return shapely.Polygon()
    world = _tiles(sphere, False, lon_min, 2 * _ANTIPODE, unturn)
    if world.is_empty:
        return shapely.Polygon()
    return _trim(world, limits, lon_min)


def _lon_band(lon_min: float, lat_lo: float, lat_hi: float) -> Any:
    """The box spanning the longitude window, between two latitudes."""
    return _shapely().box(lon_min, lat_lo, lon_min + 2 * _ANTIPODE, lat_hi)


def _complement(shape: Any, lon_min: float) -> Any:
    """The rest of the globe, outside a region."""
    return _lon_band(lon_min, LAT_MIN, LAT_MAX).difference(shape)


def _trim(shape: Any, limits: tuple[float, float], lon_min: float) -> Any:
    """Trim a region on the globe to the latitude limits, densified for projecting.

    It stops a hair short of each pole: an edge along a pole line is only a
    point on the globe, and cartopy 0.26 fails to project one that crosses an
    interrupted projection's gap.
    """
    lat_lo, lat_hi = max(limits[0], LAT_MIN + _POLE_GAP), min(limits[1], LAT_MAX - _POLE_GAP)
    return shape.intersection(_lon_band(lon_min, lat_lo, lat_hi)).segmentize(_MAX_EDGE)


def _tiles(shape: Any, vertical: bool, origin: float, period: float, move: Any) -> Any:
    """Cut a shape into period-wide strips along one axis and move each into range.

    ``move(piece, k)`` returns strip ``k`` placed in the base period, where
    strip 0 starts at ``origin``.
    """
    box = _shapely().box
    west, south, east, north = shape.bounds
    low, high = (south, north) if vertical else (west, east)
    pieces = []
    first, last = (int(np.floor((v - origin) / period)) for v in (low, high))
    for k in range(first, last + 1):
        lo, hi = origin + period * k, origin + period * (k + 1)
        strip = box(west, lo, east, hi) if vertical else box(lo, south, hi, north)
        piece = shape.intersection(strip)
        if not piece.is_empty:
            pieces.append(move(piece, k))
    return _polygons(pieces)


def to_window(shape: Any, wrapx: Any, wrapy: Any) -> Any:
    """Fold a polygon drawn in the unwrapped plane into the wrap window(s).

    Along each wrapped axis the shape is cut at every period boundary and the
    pieces are translated into the window and unioned. An unwrapped axis
    (window None) is left alone.
    """
    translate = _shapely().affinity.translate
    for vertical, window in ((False, wrapx), (True, wrapy)):
        if window is None or shape.is_empty:
            continue
        lo, hi = (float(v) for v in window)
        period = hi - lo

        def move(piece: Any, k: int, vertical: bool = vertical, period: float = period) -> Any:
            return (
                translate(piece, yoff=-period * k)
                if vertical
                else translate(piece, xoff=-period * k)
            )

        shape = _tiles(shape, vertical, lo, period, move)
    return shape


def plane_corridor_region(
    x: np.ndarray, y: np.ndarray, width: Any, wrapx: Any = None, wrapy: Any = None
) -> Any:
    """The closed region a corridor of constant width covers in the data plane.

    ``width`` is the half-width in data units, offset perpendicular to the
    track, which takes x and y to share a unit. Each leg contributes a
    rectangle and each interior vertex a round join, the ends are flat, and the
    corridor is broken at non-finite samples. The result is folded into the
    wrap window(s) by `to_window`.
    """
    shapely = _shapely()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:  # no pair of points, so no direction to offset from
        return shapely.Polygon()
    half = np.broadcast_to(np.asarray(width, dtype=float), x.shape)
    finite = np.isfinite(x) & np.isfinite(y)

    dx, dy = np.diff(np.where(finite, x, 0.0)), np.diff(np.where(finite, y, 0.0))
    length = np.hypot(dx, dy)
    leg = finite[:-1] & finite[1:] & (length > 0)
    length = np.where(leg, length, 1.0)
    at = np.column_stack([x, y])
    joins = np.nonzero(leg[:-1] & leg[1:])[0] + 1
    if (half == half[0]).all():
        # One width throughout: GEOS buffers each run of legs whole. Its flat
        # end cap cuts into the round join of a vertex close behind it, so only
        # those joins are added back.
        runs = list(_runs(np.append(leg, False) | np.append(False, leg)))
        body = shapely.buffer(
            np.array([shapely.LineString(at[run]) for run in runs], dtype=object),
            half[0],
            quad_segs=16,
            cap_style="flat",
            join_style="round",
        )
        ends = np.concatenate([np.empty(0, dtype=int), *(run[[0, -1]] for run in runs)])
        reach = shapely.dwithin(
            shapely.points(at[joins])[:, None], shapely.points(at[ends]), 2 * half[0]
        )
        joins = joins[reach.any(axis=1)]
    else:
        i = np.nonzero(leg)[0]
        normal = np.column_stack([-dy[i], dx[i]]) / length[i, None]
        start, end = half[i, None] * normal, half[i + 1, None] * normal
        body = shapely.polygons(
            np.stack([at[i] + start, at[i + 1] + end, at[i + 1] - end, at[i] - start], axis=1)
        )
    pieces = np.concatenate(
        [body, shapely.buffer(shapely.points(at[joins]), half[joins], quad_segs=16)]
    )
    return to_window(_polygons(pieces), wrapx, wrapy)


def plane_ring_region(x: np.ndarray, y: np.ndarray, wrapx: Any = None, wrapy: Any = None) -> Any:
    """The region a closed ring bounds in the data plane, folded into the window(s).

    Each NaN-separated run is its own ring, and the regions are unioned.
    """
    rings = [_shapely().Polygon(np.c_[ring_x, ring_y]) for ring_x, ring_y in _rings(x, y)]
    return to_window(_polygons(rings), wrapx, wrapy)


# One entry per projection and window: the visible part of the globe.
_views: dict[Any, Any] = {}


def _view(projection: Any, lon_min: float) -> Any:
    """The part of the globe a projection shows, or None if it shows all of it.

    A view whose centre's antipode it cannot project, or projects far off, such
    as an orthographic, geostationary or polar stereographic one, is bounded by
    its rim, drawn a hair inside the edge and inverse projected. The view is
    the side of that ring holding its centre.
    """
    return _cached(_views, (projection, lon_min), lambda: _measure_view(projection, lon_min))


def _measure_view(projection: Any, lon_min: float) -> Any:
    """The visible part of the globe `_view` returns."""
    plate_carree = _ccrs().PlateCarree()
    domain = projection.domain
    centre = domain.centroid
    lon, lat = plate_carree.transform_point(centre.x, centre.y, projection)
    antipode = projection.transform_point(lon + _ANTIPODE, -lat, plate_carree)
    # An antipode near the domain, as on its edge or past a conic's cutoff, is
    # one cartopy handles. Only one off at infinity bounds the view.
    near = np.sqrt(domain.area)
    if np.isfinite(antipode).all() and domain.distance(_shapely().Point(antipode)) <= near:
        return None
    rim = projection.boundary.segmentize(projection.boundary.length / 720.0)
    middle = np.asarray([centre.x, centre.y])
    rim = middle + (np.asarray(rim.coords)[:-1, :2] - middle) * (1.0 - 1e-4)
    rim_lon, rim_lat = plate_carree.transform_points(projection, rim[:, 0], rim[:, 1])[:, :2].T
    view = ring_region(rim_lon, rim_lat, lon_min=lon_min)
    held = view.covers(_shapely().Point(lon_min + (lon - lon_min) % (2 * _ANTIPODE), lat))
    return view if held else _complement(view, lon_min)


def fit_to_view(shape: Any, ax: Axes, lon_min: float = LON_MIN) -> Any:
    """Clip a region on a GeoAxes to the part of the globe its view shows.

    cartopy draws nothing, or the wrong side, for a region that reaches past
    what a view can show, such as one covering a whole orthographic view or
    holding the south pole on a north polar stereographic one. Clipped, its
    edge lies within the view. Clipping hides nothing that would have shown.
    """
    if shape.is_empty or not is_geoaxes(ax):
        return shape
    view = _view(ax.projection, lon_min)  # type: ignore[attr-defined]
    return shape if view is None else shape.intersection(view)


def region_path(geometry: Any) -> tuple[np.ndarray, np.ndarray]:
    """A shapely region as matplotlib vertices and codes, one closed ring each."""
    from matplotlib.path import Path

    verts: list[np.ndarray] = []
    codes: list[np.ndarray] = []
    for polygon in _shapely().get_parts(geometry):
        if polygon.is_empty or polygon.geom_type != "Polygon":
            continue
        for ring in [polygon.exterior, *polygon.interiors]:
            xy = np.asarray(ring.coords, dtype=float)
            if len(xy) < 3:
                continue
            verts.append(xy)
            codes.append(np.array([Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]))
    if not verts:
        return np.empty((0, 2)), np.empty(0, dtype=np.uint8)
    return np.vstack(verts), np.concatenate(codes).astype(np.uint8)


def corridor_region(
    lon: np.ndarray,
    lat: np.ndarray,
    width: Any,
    limits: tuple[float, float],
    lon_min: float = LON_MIN,
) -> Any:
    """The closed region a corridor around a track covers on the globe.

    ``width`` is the half-width in degrees of arc, offset perpendicular to the
    track on a sphere, and may vary per sample. The track is split into legs of
    at most ``_MAX_EDGE`` along its drawn path, and each point is offset square
    to the bearing of the leg leaving it. Each end of the corridor is an arc of
    the great circle square to the track through its end point. Latitudes past
    a pole are folded over it first, so a continuous ground track goes straight
    in. Where the track runs over a pole the corridor includes the polar cap
    within ``width`` of it.
    """
    shapely = _shapely()
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    if len(lon) < 2:  # no pair of points, so no direction to offset from
        return shapely.Polygon()
    half = np.broadcast_to(np.asarray(width, dtype=float), lon.shape)

    # Long legs are split along the track as drawn, straight in longitude and
    # unfolded latitude, so the offset edges follow it closely.
    step = np.maximum(np.abs(np.diff(lon)), np.abs(np.diff(lat)))
    pieces = np.ceil(np.nan_to_num(step, nan=0.0, posinf=0.0) / _MAX_EDGE).clip(1).astype(np.int64)
    leg = np.repeat(np.arange(len(lon) - 1), pieces)
    frac = (np.arange(len(leg)) - np.repeat(np.cumsum(pieces) - pieces, pieces)) / pieces[leg]
    split = frac > 0  # only finite legs are split

    def resample(a: np.ndarray) -> np.ndarray:
        out = a[leg]
        out[split] += frac[split] * (a[leg[split] + 1] - out[split])
        return np.append(out, a[-1])

    lon, lat, half = resample(lon), resample(lat), resample(half)

    # A leg that straddles a pole has no single direction, since its two ends
    # sit on opposite meridians once folded, so the corridor is broken across
    # it. A sample is inserted either side of the pole, which keeps that break
    # to a hair's width of track. Split legs each cross one pole at most.
    bands = pole_bands(lat)
    finite = np.isfinite(lon) & np.isfinite(lat)
    i = np.nonzero((np.diff(bands) != 0) & finite[:-1] & finite[1:])[0]
    pole = LAT_MIN + _LAT_PERIOD * np.maximum(bands[i], bands[i + 1])
    rising = lat[i + 1] > lat[i]
    gap = np.where(rising, 1e-9, -1e-9)  # invisible, but lands in its band
    crossing = lon[i] + (pole - lat[i]) / (lat[i + 1] - lat[i]) * (lon[i + 1] - lon[i])
    at = np.repeat(i + 1, 2)
    lon = np.insert(lon, at, np.repeat(crossing, 2))
    lat = np.insert(lat, at, np.column_stack([pole - gap, pole + gap]).ravel())
    half = np.insert(half, at, np.repeat(half[i], 2))
    bands = pole_bands(lat)  # from the unfolded latitude: folding erases the crossings
    fold_lon, fold_lat = fold_poles(lon, lat)
    points = np.column_stack([fold_lon, fold_lat])
    # The corridor is also broken at non-finite samples.
    finite = np.isfinite(points).all(axis=1)
    joined = np.append(np.diff(bands) == 0, False) & finite & np.append(finite[1:], False)

    # Spherical trigonometry, in radians: the bearing of each leg, carried to
    # the final point. Broken samples are kept out of the trig with
    # placeholder coordinates.
    lon_r = np.radians(np.where(finite, fold_lon, 0.0))
    lat_r = np.radians(np.where(finite, fold_lat, 0.0))
    dlon = np.diff(lon_r)
    east = np.sin(dlon) * np.cos(lat_r[1:])
    north = np.cos(lat_r[:-1]) * np.sin(lat_r[1:]) - np.sin(lat_r[:-1]) * np.cos(
        lat_r[1:]
    ) * np.cos(dlon)
    bearing = np.arctan2(east, north)
    bearing = np.append(bearing, bearing[-1])

    def across(i: Any, arc: Any) -> np.ndarray:
        """Points ``arc`` degrees from sample ``i``, square to its bearing: left negative."""
        dist, az = np.radians(arc), bearing[i] + 0.5 * np.pi
        lat2 = np.arcsin(
            np.clip(
                np.sin(lat_r[i]) * np.cos(dist) + np.cos(lat_r[i]) * np.sin(dist) * np.cos(az),
                -1,
                1,
            )
        )
        lon2 = lon_r[i] + np.arctan2(
            np.sin(az) * np.sin(dist) * np.cos(lat_r[i]),
            np.cos(dist) - np.sin(lat_r[i]) * np.sin(lat2),
        )
        # Hung off the sample's own longitude, so edges unwrap with the track.
        offset = _short_way(np.degrees(lon2) - points[i, 0])
        return np.column_stack([offset, np.degrees(lat2)])

    rings = []
    for run in _runs(joined | np.append(False, joined[:-1])):
        # Out along the left edge, round the far end, back along the right
        # edge and round the near end. Each end is an arc of the great circle
        # square to the track, through its end point.
        n = len(run)
        far, near = (
            np.linspace(-half[i], half[i], int(np.ceil(2 * half[i] / _MAX_EDGE)) + 1)
            for i in (run[-1], run[0])
        )
        at = np.concatenate(
            [
                np.arange(n),
                np.full(len(far), n - 1),
                np.arange(n)[::-1],
                np.zeros(len(near), dtype=int),
            ]
        )
        arc = np.concatenate([-half[run], far, half[run[::-1]], near[::-1]])
        ring = across(run[at], arc)
        ring[:, 0] += np.unwrap(points[run][:, 0], period=360.0)[at]
        rings.append(shapely.Polygon(ring))

    # The track passes exactly through each pole it runs over, so every point
    # within ``width`` of the pole is within ``width`` of the track: the polar
    # cap fills the gap between the runs either side. In the unwrapped plane
    # the cap is a rectangle spanning every longitude.
    crossings = np.diff(bands) != 0
    for crossing in np.nonzero(crossings & finite[:-1] & finite[1:])[0]:
        pole = LAT_MAX if bands[crossing + 1] > bands[crossing] else LAT_MIN
        if bands[crossing] % 2:  # a reflected band runs the other way
            pole = -pole
        cap = float(np.max(half[crossing : crossing + 2]))
        edge = pole - np.sign(pole) * cap
        rings.append(shapely.box(-_ANTIPODE, min(pole, edge), _ANTIPODE, max(pole, edge)))

    if not rings:
        return shapely.Polygon()
    return to_sphere(_polygons(rings), limits, lon_min)


# --- cartopy axes -----------------------------------------------------------

# Set on an axes by set_wrap. Absent means "decide from the axes type".
GEO_ATTR = "_mpl_wrap_geographic"


def is_geoaxes(ax: Axes) -> bool:
    """Whether an axes is a cartopy ``GeoAxes``, without importing cartopy.

    If cartopy has not been imported then nothing can be a ``GeoAxes``, so the
    check is a lookup in the module table. An axes upgraded by `wrap_axes`
    keeps ``GeoAxes`` in its MRO and is recognised here.
    """
    mod = sys.modules.get("cartopy.mpl.geoaxes")
    return mod is not None and isinstance(ax, mod.GeoAxes)


def geographic(ax: Axes) -> bool:
    """Whether to treat this axes' data as longitude/latitude in degrees.

    A cartopy ``GeoAxes`` is geographic by default, and any axes can be forced
    either way with ``set_wrap(ax, geographic=...)``.
    """
    stored = getattr(ax, GEO_ATTR, None)
    return is_geoaxes(ax) if stored is None else bool(stored)


class Geo(NamedTuple):
    """How a plotting call treats geographic coordinates.

    ``on`` is whether to fold latitude at the poles. ``crs`` is the source
    coordinate reference system the data is in, or None on a plain axes, which
    can be geographic (degrees on a rectilinear plot) with no CRS to project
    through.
    """

    on: bool
    crs: Any | None


def resolve(ax: Axes) -> Geo:
    """Geographic mode for a call with no artist, such as the pure-data helpers."""
    return Geo(geographic(ax), crs_for(ax))


def setup(ax: Axes, kwargs: dict[str, Any]) -> Geo:
    """Resolve geographic mode, defaulting the artist transform to the source CRS.

    ``kwargs`` is modified in place: on a ``GeoAxes`` a missing ``transform``
    is filled in with plain lon/lat, which is what cartopy needs to place data
    in degrees. A ``transform`` that is a projected CRS (metres) means the data
    is not in degrees, and pole folding is off for that call.
    """
    if not geographic(ax):
        return Geo(False, None)
    if not is_geoaxes(ax):
        return Geo(True, None)
    # cartopy's path transform runs every NaN-broken line through shapely,
    # which warns about the NaN on each seam crossing. The warning carries
    # nothing the user can act on, so it is filtered by its exact message.
    # filterwarnings drops an identical filter before adding, so this is
    # idempotent.
    warnings.filterwarnings(
        "ignore",
        message="invalid value encountered in linestrings",
        category=RuntimeWarning,
        module="shapely",
    )
    crs = kwargs.get("transform")
    if crs is None:
        crs = _ccrs().PlateCarree()
        kwargs["transform"] = crs
    try:  # a projected CRS (metres) has limits well beyond the poles
        degrees = tuple(crs.y_limits) == (LAT_MIN, LAT_MAX)
    except (AttributeError, TypeError):
        degrees = False
    return Geo(degrees, crs)


# One entry per projection: the search costs a few hundred transforms.
_pole_limits: dict[Any, tuple[float, float]] = {}


def pole_limits(ax: Axes) -> tuple[float, float]:
    """How close to each pole this axes' projection can put a vertex.

    Most projections return a non-finite coordinate at a pole and for some way
    around it, and one such vertex makes a whole polygon project inside out.
    The distance varies, and some projections never reach a pole: a
    geostationary view ends near 81 degrees, an orthographic one at its own
    horizon. The limit is found by bisection and cached per projection.

    Returns the southern and northern latitude limits, in degrees.
    """
    if not is_geoaxes(ax):
        return LAT_MIN, LAT_MAX
    projection = ax.projection  # type: ignore[attr-defined]
    return _cached(_pole_limits, projection, lambda: _measure_pole_limits(projection))


def _measure_pole_limits(projection: Any) -> tuple[float, float]:
    """The latitude limits `pole_limits` returns, found by bisection."""
    plate_carree = _ccrs().PlateCarree()
    # An off-centre projection reaches furthest along its own central meridian,
    # so that meridian is sampled as well as the round-number ones.
    centre = float(projection.proj4_params.get("lon_0", 0.0))
    meridians = [*np.linspace(-_ANTIPODE, _ANTIPODE, 5), centre, centre + _ANTIPODE]

    def reaches(lat: float) -> bool:
        """Whether this latitude projects finitely anywhere along it."""
        return any(
            np.isfinite(projection.transform_point(lon, lat, plate_carree)).all()
            for lon in meridians
        )

    limits = []
    for pole in (LAT_MIN, LAT_MAX):
        if reaches(pole):
            limits.append(pole)
            continue
        near, far = 0.0, pole  # near the equator is always fine, the pole is not
        for _ in range(20):  # to well under a kilometre
            middle = 0.5 * (near + far)
            near, far = (middle, far) if reaches(middle) else (near, middle)
        limits.append(near)

    return limits[0], limits[1]


def crs_for(ax: Axes) -> Any | None:
    """The CRS to express this axes' windows in, or None if it takes plain data.

    Only a geographic ``GeoAxes`` has one. Everywhere else the wrap windows are
    in data coordinates, which is what the axis methods take.
    """
    if not (geographic(ax) and is_geoaxes(ax)):
        return None
    return _ccrs().PlateCarree()


def set_lims(ax: Axes, crs: Any, wrapx: Any, wrapy: Any) -> None:
    """Set a GeoAxes' extent from the wrap window(s), in the window's own CRS.

    The window goes through ``set_extent``, since ``set_xlim`` and ``set_ylim``
    take projected units. An extent covering the whole globe is degenerate in
    most projections, which cartopy may reject or mis-fit, so ``set_global`` is
    used there.
    """
    x0, x1 = wrapx if wrapx is not None else crs.x_limits
    y0, y1 = wrapy if wrapy is not None else crs.y_limits
    (cx0, cx1), (cy0, cy1) = crs.x_limits, crs.y_limits
    if x1 - x0 >= cx1 - cx0 and y0 <= cy0 and y1 >= cy1:
        ax.set_global()  # type: ignore[attr-defined]
        return
    try:
        ax.set_extent([x0, x1, y0, y1], crs=crs)  # type: ignore[attr-defined]
    except ValueError:
        ax.set_global()  # type: ignore[attr-defined]


def seam_line(
    ax: Axes, crs: Any, value: float, vertical: bool, window: Any, style: dict[str, Any]
) -> None:
    """Draw one window-edge line on a GeoAxes, in the source CRS.

    The line is plotted through the CRS from two endpoints. cartopy densifies
    the path when it projects it, so the line follows the projection's curve.
    """
    lo, hi = window if window is not None else (crs.y_limits if vertical else crs.x_limits)
    across = [lo, hi]
    along = [value, value]
    x, y = (along, across) if vertical else (across, along)
    ax.plot(x, y, transform=crs, **style)
