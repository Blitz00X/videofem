"""Metric scaling of photogrammetric building scans with OpenStreetMap footprints.

The module is deliberately standalone: NumPy plus the Python standard library.
It supports the usual "unscaled photogrammetry" workflow:

1. read a PLY point cloud (ASCII or binary little-endian),
2. fit a top-down minimum-area oriented bounding box (OBB) to the wall band,
3. compare that OBB with a metric footprint (for example an OSM building), and
4. optionally fetch nearby OSM footprints in a local east/north/up (ENU) frame.

Unit conventions
----------------
* ``read_ply_xyz`` returns coordinates exactly as stored.  Integer PLY
  coordinates are commonly millimetres (the compact ``int16 mm`` convention)
  while floating-point coordinates are often metres or an arbitrary model
  unit.  No hidden rescaling is applied.
* ``extract_topdown_obb`` returns dimensions in the units of its input.
* ``scale_from_footprint`` returns metres per stored model unit, so it absorbs
  the millimetre/metre or arbitrary-unit difference in one place.
* :func:`fetch_osm_footprints` always returns metres and a local ENU frame
  whose origin is the query latitude/longitude.
* The vertical axis is normally +Z.  A conservative detector also recognises a
  Y-up cloud whose ground plane starts at ``y = 0`` while X and Z straddle zero
  (the common Three.js/OpenGL export); otherwise +Z is assumed.

Accuracy notes
--------------
The OSM footprint is an outdoor map outline, not a survey.  Roof overhangs,
balconies, attached garages and courtyards can make the OSM outline differ from
the photogrammetric wall band.  The returned ``aspect_mismatch_pct`` and
``uncertainty_pct`` expose that disagreement instead of hiding it.
"""

from __future__ import annotations

import json
import math
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping

import numpy as np

__all__ = [
    "read_ply_xyz",
    "extract_topdown_obb",
    "scale_from_footprint",
    "fetch_osm_footprints",
]


# PLY scalar type -> (NumPy dtype code, byte size).
_PLY_TYPES = {
    "char": ("i1", 1),
    "int8": ("i1", 1),
    "uchar": ("u1", 1),
    "uint8": ("u1", 1),
    "short": ("i2", 2),
    "int16": ("i2", 2),
    "ushort": ("u2", 2),
    "uint16": ("u2", 2),
    "int": ("i4", 4),
    "int32": ("i4", 4),
    "uint": ("u4", 4),
    "uint32": ("u4", 4),
    "float": ("f4", 4),
    "float32": ("f4", 4),
    "double": ("f8", 8),
    "float64": ("f8", 8),
}

# NumPy dtype code -> struct format character (for PLY list counts).
_STRUCT_CODES = {
    "i1": "b",
    "u1": "B",
    "i2": "h",
    "u2": "H",
    "i4": "i",
    "u4": "I",
    "f4": "f",
    "f8": "d",
}

_OVERPASS_URL = "https://overpass-api.de/api/interpreter"
_USER_AGENT = "videofem-osm-footprint/1.0 (photogrammetric scale estimation)"
_EARTH_RADIUS_M = 6_371_008.8
_NUMBER_RE = re.compile(r"[-+]?\d+(?:[.,]\d+)?")


# ---------------------------------------------------------------------------
# PLY reading
# ---------------------------------------------------------------------------


def _ply_type_info(type_name):
    """Return ``(numpy_code, byte_size)`` for a PLY scalar type name."""

    key = str(type_name).strip().lower()
    try:
        return _PLY_TYPES[key]
    except KeyError as exc:
        raise ValueError(f"unsupported PLY property type {type_name!r}") from exc


def _parse_ply_header(stream):
    """Parse a PLY header from a binary file object.

    Returns ``(format_name, elements)`` where each element is a dict with
    ``name``, ``count`` and ``properties``.  A property is a dict with ``name``,
    ``type`` (the scalar/item type) and, for lists, ``is_list`` and
    ``count_type``.
    """

    first = stream.readline()
    if not first:
        raise ValueError("empty PLY file")
    if first.strip() != b"ply":
        raise ValueError("not a PLY file: missing 'ply' magic line")

    format_name = None
    elements = []
    current = None

    while True:
        line = stream.readline()
        if not line:
            raise ValueError("unexpected end of file inside the PLY header")
        try:
            text = line.decode("ascii").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("PLY header is not ASCII") from exc
        if not text:
            continue

        parts = text.split()
        keyword = parts[0].lower()

        if keyword == "end_header":
            break
        if keyword in ("comment", "obj_info"):
            continue

        if keyword == "format":
            if len(parts) < 3:
                raise ValueError(f"malformed PLY format line: {text!r}")
            format_name = parts[1].lower()
            if format_name not in (
                "ascii",
                "binary_little_endian",
                "binary_big_endian",
            ):
                raise ValueError(f"unsupported PLY format {parts[1]!r}")
            continue

        if keyword == "element":
            if len(parts) != 3:
                raise ValueError(f"malformed PLY element line: {text!r}")
            try:
                count = int(parts[2])
            except ValueError as exc:
                raise ValueError(f"invalid PLY element count: {parts[2]!r}") from exc
            if count < 0:
                raise ValueError("PLY element count cannot be negative")
            current = {"name": parts[1], "count": count, "properties": []}
            elements.append(current)
            continue

        if keyword == "property":
            if current is None:
                raise ValueError("PLY property found before any element")
            if len(parts) >= 2 and parts[1].lower() == "list":
                if len(parts) != 5:
                    raise ValueError(f"malformed PLY list property: {text!r}")
                prop = {
                    "name": parts[4],
                    "type": parts[3],
                    "is_list": True,
                    "count_type": parts[2],
                }
                _ply_type_info(parts[2])
                _ply_type_info(parts[3])
            else:
                if len(parts) != 3:
                    raise ValueError(f"malformed PLY property: {text!r}")
                prop = {
                    "name": parts[2],
                    "type": parts[1],
                    "is_list": False,
                    "count_type": None,
                }
                _ply_type_info(parts[1])
            current["properties"].append(prop)
            continue

        # Unknown header records are tolerated for vendor extensions.
        continue

    if format_name is None:
        raise ValueError("PLY header has no 'format' line")
    if not elements:
        raise ValueError("PLY header has no elements")
    return format_name, elements


def _vertex_element(elements):
    for element in elements:
        if str(element["name"]).lower() == "vertex":
            return element
    raise ValueError("PLY file has no 'vertex' element")


def _scalar_properties(element):
    properties = element["properties"]
    if any(prop["is_list"] for prop in properties):
        raise ValueError(
            "list properties on the PLY vertex element are not supported"
        )
    return properties


def _coordinate_columns(properties):
    """Return ``[(output_axis, property_name), ...]`` in x, y, z order."""

    by_name = {}
    for prop in properties:
        by_name[str(prop["name"]).lower()] = prop

    result = []
    for axis in ("x", "y", "z"):
        prop = by_name.get(axis)
        if prop is None:
            found = ", ".join(str(p["name"]) for p in properties) or "(none)"
            raise ValueError(
                f"PLY vertex element is missing the {axis!r} property; "
                f"found: {found}"
            )
        result.append((axis, prop["name"]))
    return result


def _parse_ascii_vertices(lines, offset, element):
    properties = _scalar_properties(element)
    count = int(element["count"])
    width = len(properties)

    block = lines[offset : offset + count]
    if len(block) != count:
        raise ValueError(
            f"PLY ASCII body ended early for the vertex element "
            f"(expected {count} rows, found {len(block)})"
        )

    if count == 0:
        return np.empty((0, 3), dtype=np.float64)

    tokens = []
    for line in block:
        tokens.extend(line.split())
    expected = count * width
    if len(tokens) != expected:
        raise ValueError(
            f"PLY ASCII vertex block has {len(tokens)} values, expected {expected}"
        )

    try:
        data = np.asarray(tokens, dtype=np.float64).reshape(count, width)
    except (TypeError, ValueError) as exc:
        raise ValueError("PLY ASCII vertex block contains a non-numeric value") from exc

    columns = _coordinate_columns(properties)
    by_name = {str(prop["name"]): index for index, prop in enumerate(properties)}
    xyz = np.empty((count, 3), dtype=np.float64)
    for axis_index, (_, name) in enumerate(columns):
        xyz[:, axis_index] = data[:, by_name[name]]
    return xyz


def _skip_binary_element(raw, offset, element, endian):
    """Advance past one non-vertex element in a binary PLY body."""

    specs = []
    for prop in element["properties"]:
        if prop["is_list"]:
            count_code, count_size = _ply_type_info(prop["count_type"])
            if count_code[0] not in ("i", "u"):
                raise ValueError("PLY list count type must be an integer type")
            _, item_size = _ply_type_info(prop["type"])
            specs.append((True, count_code, count_size, item_size))
        else:
            _, size = _ply_type_info(prop["type"])
            specs.append((False, None, size, 0))

    count = int(element["count"])
    if all(not spec[0] for spec in specs):
        offset += count * sum(spec[2] for spec in specs)
        if offset > len(raw):
            raise ValueError("PLY binary body is truncated")
        return offset

    for _ in range(count):
        for is_list, count_code, count_size, item_size in specs:
            if not is_list:
                offset += count_size
                if offset > len(raw):
                    raise ValueError("PLY binary body is truncated")
                continue

            if offset + count_size > len(raw):
                raise ValueError("PLY binary body is truncated")
            fmt = endian + _STRUCT_CODES[count_code]
            item_count = struct.unpack_from(fmt, raw, offset)[0]
            offset += count_size
            if item_count < 0:
                raise ValueError("PLY list property has a negative item count")
            offset += int(item_count) * item_size
            if offset > len(raw):
                raise ValueError("PLY binary body is truncated")
    return offset


def _parse_binary_vertices(raw, offset, element, endian):
    properties = _scalar_properties(element)
    count = int(element["count"])

    if count == 0:
        return np.empty((0, 3), dtype=np.float64)

    fields = []
    for prop in properties:
        code, _ = _ply_type_info(prop["type"])
        fields.append((prop["name"], np.dtype(endian + code)))
    try:
        dtype = np.dtype(fields)
    except (TypeError, ValueError) as exc:
        raise ValueError("PLY vertex properties cannot form a record dtype") from exc

    need = offset + count * dtype.itemsize
    if need > len(raw):
        raise ValueError(
            f"PLY binary body is truncated: need {need} bytes, have {len(raw)}"
        )

    records = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
    columns = _coordinate_columns(properties)
    xyz = np.empty((count, 3), dtype=np.float64)
    for axis_index, (_, name) in enumerate(columns):
        xyz[:, axis_index] = np.asarray(records[name], dtype=np.float64)
    return xyz


def read_ply_xyz(ply_path):
    """Read vertex coordinates from an ASCII or binary PLY file.

    Parameters
    ----------
    ply_path : str or path-like
        PLY file to read.

    Returns
    -------
    numpy.ndarray
        ``(N, 3)`` float64 array in the file's stored coordinates.  No unit
        conversion is applied: integer coordinates are commonly millimetres
        and floating-point coordinates are often metres.  Call
        :func:`scale_from_footprint` to obtain the metre-per-unit factor.

    Raises
    ------
    ValueError
        If the file is not a supported PLY or lacks usable ``x``, ``y``, ``z``
        vertex properties.
    """

    with open(ply_path, "rb") as stream:
        format_name, elements = _parse_ply_header(stream)
        body = stream.read()

    vertex = _vertex_element(elements)

    if format_name == "ascii":
        try:
            text = body.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError("PLY ASCII body is not ASCII") from exc
        lines = [line for line in text.splitlines() if line.strip()]

        offset = 0
        for element in elements:
            if element is vertex:
                return _parse_ascii_vertices(lines, offset, element)
            offset += int(element["count"])
        raise ValueError("PLY vertex element was not found in the body")

    endian = "<" if format_name == "binary_little_endian" else ">"
    offset = 0
    for element in elements:
        if element is vertex:
            return _parse_binary_vertices(body, offset, element, endian)
        offset = _skip_binary_element(body, offset, element, endian)
    raise ValueError("PLY vertex element was not found in the body")


# ---------------------------------------------------------------------------
# 2D geometry: convex hull and minimum-area rectangle
# ---------------------------------------------------------------------------


def _convex_hull_2d(points):
    """Andrew's monotone chain convex hull.

    Returns the hull vertices in counter-clockwise order without repeating the
    first point.  Collinear points on hull edges are omitted.
    """

    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("convex hull input must be an (N, 2) array")
    if not np.isfinite(pts).all():
        raise ValueError("convex hull input contains non-finite values")
    if len(pts) < 3:
        raise ValueError("at least three 2D points are required for a footprint")

    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    keep = np.ones(len(pts), dtype=bool)
    if len(pts) > 1:
        keep[1:] = np.any(pts[1:] != pts[:-1], axis=1)
    pts = pts[keep]
    if len(pts) < 3:
        raise ValueError("degenerate footprint: fewer than three unique points")

    plist = pts.tolist()

    def cross(origin, a, b):
        return (
            (a[0] - origin[0]) * (b[1] - origin[1])
            - (a[1] - origin[1]) * (b[0] - origin[0])
        )

    lower = []
    for point in plist:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0.0:
            lower.pop()
        lower.append(point)

    upper = []
    for point in reversed(plist):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0.0:
            upper.pop()
        upper.append(point)

    hull = lower[:-1] + upper[:-1]
    if len(hull) < 3:
        raise ValueError("degenerate footprint: all points are collinear")
    return np.asarray(hull, dtype=np.float64)


def _minimum_area_rectangle(hull):
    """Exact minimum-area enclosing rectangle of a convex hull.

    The rectangle is found by rotating calipers: a minimum-area rectangle has
    one side collinear with a hull edge, and the supporting vertices for the
    four caliper directions move monotonically around the hull as that edge
    direction rotates.
    """

    hull = np.asarray(hull, dtype=np.float64)
    if hull.ndim != 2 or hull.shape[1] != 2 or len(hull) < 3:
        raise ValueError("minimum-area rectangle needs a (H, 2) convex hull")

    # Work with a counter-clockwise hull so support points advance monotonically.
    # Center the shoelace sum on a hull vertex: georeferenced clouds can have
    # coordinates around 1e6-1e9, where an uncentered sum loses the small area
    # to catastrophic cancellation.
    centered = hull - hull[0]
    twice_area = float(
        np.dot(centered[:, 0], np.roll(centered[:, 1], -1))
        - np.dot(centered[:, 1], np.roll(centered[:, 0], -1))
    )
    if twice_area < 0.0:
        hull = hull[::-1].copy()
    elif twice_area == 0.0:
        raise ValueError("degenerate footprint: zero-area convex hull")

    n = len(hull)

    def edge_axes(index):
        edge = hull[(index + 1) % n] - hull[index]
        length = float(np.hypot(edge[0], edge[1]))
        if length <= 0.0:
            raise ValueError("degenerate footprint: zero-length hull edge")
        u = edge / length
        normal = np.array([-u[1], u[0]], dtype=np.float64)
        return u, normal

    def advance_max(index, direction):
        # Support points move counter-clockwise as the direction rotates
        # counter-clockwise.  The cap protects against round-off plateaus.
        for _ in range(n):
            nxt = (index + 1) % n
            if float(hull[nxt] @ direction) > float(hull[index] @ direction):
                index = nxt
            else:
                break
        return index

    def advance_min(index, direction):
        for _ in range(n):
            nxt = (index + 1) % n
            if float(hull[nxt] @ direction) < float(hull[index] @ direction):
                index = nxt
            else:
                break
        return index

    u, normal = edge_axes(0)
    projections_u = hull @ u
    projections_n = hull @ normal
    i_max_u = int(np.argmax(projections_u))
    i_min_u = int(np.argmin(projections_u))
    i_max_n = int(np.argmax(projections_n))
    i_min_n = int(np.argmin(projections_n))

    best_area = math.inf
    best = None

    for index in range(n):
        if index:
            u, normal = edge_axes(index)
            i_max_u = advance_max(i_max_u, u)
            i_min_u = advance_min(i_min_u, u)
            i_max_n = advance_max(i_max_n, normal)
            i_min_n = advance_min(i_min_n, normal)

        max_u = float(hull[i_max_u] @ u)
        min_u = float(hull[i_min_u] @ u)
        max_n = float(hull[i_max_n] @ normal)
        min_n = float(hull[i_min_n] @ normal)
        width = max_u - min_u
        depth = max_n - min_n
        area = width * depth

        if area < best_area:
            best_area = area
            best = {
                "u": u.copy(),
                "n": normal.copy(),
                "min_u": min_u,
                "max_u": max_u,
                "min_n": min_n,
                "max_n": max_n,
                "width": max(0.0, width),
                "depth": max(0.0, depth),
                "area": max(0.0, area),
            }

    if best is None:
        raise ValueError("could not fit an oriented bounding box")

    u = best["u"]
    normal = best["n"]
    width = best["width"]
    depth = best["depth"]

    corners = np.array(
        [
            u * best["min_u"] + normal * best["min_n"],
            u * best["max_u"] + normal * best["min_n"],
            u * best["max_u"] + normal * best["max_n"],
            u * best["min_u"] + normal * best["max_n"],
        ],
        dtype=np.float64,
    )

    if width >= depth:
        long_side = width
        short_side = depth
        long_direction = u
    else:
        long_side = depth
        short_side = width
        long_direction = normal

    if short_side <= 1e-12 * max(1.0, long_side):
        raise ValueError("degenerate footprint: oriented box has zero short side")

    angle = math.atan2(float(long_direction[1]), float(long_direction[0]))
    # A rectangle has pi rotational symmetry; report the long axis in
    # [-pi/2, pi/2).
    angle = (angle + math.pi / 2.0) % math.pi - math.pi / 2.0

    return {
        "short_side": float(short_side),
        "long_side": float(long_side),
        "width": float(width),
        "depth": float(depth),
        "angle_rad": float(angle),
        "corners_2d": corners,
        "center_2d": corners.mean(axis=0),
        "area": float(best["area"]),
        "u": u,
        "n": normal,
        "min_u": float(best["min_u"]),
        "max_u": float(best["max_u"]),
        "min_n": float(best["min_n"]),
        "max_n": float(best["max_n"]),
    }


# ---------------------------------------------------------------------------
# Top-down OBB from a point cloud
# ---------------------------------------------------------------------------


def _detect_vertical_axis(points):
    """Choose the vertical axis, preferring +Z unless the cloud is clearly Y-up.

    A centred Z-up photogrammetry cloud straddles zero on all three axes.  A
    graphics-style Y-up cloud often has its ground plane at ``y = 0`` while X
    and Z straddle zero.  Only that unambiguous pattern overrides +Z.
    """

    lower, upper = np.percentile(points, [1.0, 99.0], axis=0)
    spans = upper - lower
    candidates = []

    for axis in range(3):
        span = float(spans[axis])
        tolerance = 0.01 * span if span > 0.0 else 0.0
        if lower[axis] < -tolerance:
            continue
        others = [index for index in range(3) if index != axis]
        if all(
            lower[index] < -0.01 * spans[index]
            and upper[index] > 0.01 * spans[index]
            for index in others
        ):
            candidates.append(axis)

    if candidates == [1]:
        return 1, "ground-plane-at-zero"
    return 2, "default-z"


def extract_topdown_obb(xyz, z_low_pct=10.0, z_high_pct=90.0):
    """Fit a top-down oriented box to the vertical wall band of a point cloud.

    Parameters
    ----------
    xyz : array-like
        ``(N, 3)`` point cloud in any linear unit.  +Z is vertical by default;
        an unambiguous Y-up cloud (ground at ``y = 0``, X and Z straddling
        zero) is detected automatically so common Three.js/OpenGL exports work.
    z_low_pct, z_high_pct : float
        Percentile limits used to discard the ground and roof bands before the
        footprint is fitted.  They apply to the detected vertical axis and must
        satisfy ``0 <= low < high <= 100``.

    Returns
    -------
    dict
        ``short_side``, ``long_side``, ``height``, ``angle_rad``,
        ``corners_2d``, ``aspect_ratio`` plus a few diagnostic fields.
        Sides and height use the input unit.  ``corners_2d`` lie in the
        horizontal plane and ``angle_rad`` is the long-axis orientation in
        ``[-pi/2, pi/2)``.

    Notes
    -----
    Two percent of the wall band is trimmed independently from each horizontal
    tail (the 2nd and 98th percentiles) before the convex hull is built.  The
    returned height is the robust 1st-to-99th percentile vertical extent of
    points that fall inside the fitted footprint, so it reflects the building
    rather than only the narrower wall band used for the horizontal fit.
    """

    points = np.asarray(xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("xyz must be an (N, 3) array")
    points = points[:, :3]

    finite = np.isfinite(points).all(axis=1)
    points = points[finite]
    if len(points) < 3:
        raise ValueError("at least three finite 3D points are required")

    try:
        z_low_pct = float(z_low_pct)
        z_high_pct = float(z_high_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError("z percentiles must be numeric") from exc
    if not (0.0 <= z_low_pct < z_high_pct <= 100.0):
        raise ValueError("z percentiles must satisfy 0 <= low < high <= 100")

    vertical, axis_source = _detect_vertical_axis(points)
    horizontal = tuple(index for index in range(3) if index != vertical)

    vertical_values = points[:, vertical]
    z_low, z_high = np.percentile(vertical_values, [z_low_pct, z_high_pct])
    band = points[(vertical_values >= z_low) & (vertical_values <= z_high)]
    if len(band) < 3:
        # Tiny clouds (common in tests) can lose too much to percentile
        # clipping; fall back to the full cloud rather than failing.
        band = points

    horizontal_xy = band[:, horizontal]
    xy_low = np.percentile(horizontal_xy, 2.0, axis=0)
    xy_high = np.percentile(horizontal_xy, 98.0, axis=0)
    keep = np.all(
        (horizontal_xy >= xy_low) & (horizontal_xy <= xy_high), axis=1
    )
    trimmed = band[keep]
    if len(trimmed) < 3:
        # Very small or extremely narrow clouds may not survive percentile
        # clipping; use the untrimmed band rather than failing.
        trimmed = band

    hull = _convex_hull_2d(trimmed[:, horizontal])
    rectangle = _minimum_area_rectangle(hull)

    # Height from every point inside the footprint, not just the wall band.
    u = rectangle["u"]
    normal = rectangle["n"]
    proj_u = points[:, horizontal] @ u
    proj_n = points[:, horizontal] @ normal
    tolerance = 1e-9 * max(1.0, rectangle["long_side"])
    inside = (
        (proj_u >= rectangle["min_u"] - tolerance)
        & (proj_u <= rectangle["max_u"] + tolerance)
        & (proj_n >= rectangle["min_n"] - tolerance)
        & (proj_n <= rectangle["max_n"] + tolerance)
    )
    inside_vertical = points[inside, vertical]
    if inside_vertical.size >= 5:
        z_1, z_99 = np.percentile(inside_vertical, [1.0, 99.0])
        height = max(0.0, float(z_99 - z_1))
    elif inside_vertical.size >= 2:
        height = max(0.0, float(inside_vertical.max() - inside_vertical.min()))
    else:
        z_1, z_99 = np.percentile(vertical_values, [1.0, 99.0])
        height = max(0.0, float(z_99 - z_1))

    return {
        "short_side": float(rectangle["short_side"]),
        "long_side": float(rectangle["long_side"]),
        "height": float(height),
        "angle_rad": float(rectangle["angle_rad"]),
        "corners_2d": rectangle["corners_2d"].tolist(),
        "aspect_ratio": float(
            rectangle["long_side"] / rectangle["short_side"]
        ),
        # Diagnostics; harmless additions for callers that need them.
        "center_2d": rectangle["center_2d"].tolist(),
        "area": float(rectangle["area"]),
        "n_points": int(len(trimmed)),
        "n_hull": int(len(hull)),
        "up_axis": "xyz"[vertical],
        "axis_source": axis_source,
    }


# ---------------------------------------------------------------------------
# Footprint-based scale estimation
# ---------------------------------------------------------------------------


def _positive_float(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


def _first_present(mapping, keys):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return None


def _footprint_sides(footprint):
    """Extract ``(short, long)`` from a mapping or a two-element sequence."""

    if isinstance(footprint, Mapping):
        short = _first_present(
            footprint,
            ("short_m", "width_m", "short_side_m", "short_side", "short", "width"),
        )
        long = _first_present(
            footprint,
            ("long_m", "length_m", "long_side_m", "long_side", "long", "length"),
        )
        if short is None or long is None:
            raise ValueError(
                "footprint mapping must provide a short/width side and a "
                "long/length side (for example {'width_m': 6, 'length_m': 10})"
            )
        return short, long

    if isinstance(footprint, (list, tuple, np.ndarray)) and not isinstance(
        footprint, (str, bytes)
    ):
        values = list(footprint)
        if len(values) == 2:
            return values[0], values[1]

    raise ValueError(
        "footprint_short_m must be a metric side, or a mapping/2-sequence "
        "with both footprint sides"
    )


def scale_from_footprint(obb, footprint_short_m, footprint_long_m=None):
    """Estimate an isotropic model scale from a footprint comparison.

    The scale ``s`` (metres per model unit) minimises the squared error on both
    footprint sides::

        s = (a * short_m + b * long_m) / (a^2 + b^2)

    where ``a`` and ``b`` are the model-side lengths.  The two sides are sorted
    internally, so passing them in the opposite order is harmless.

    Parameters
    ----------
    obb : mapping
        Result of :func:`extract_topdown_obb` (or any mapping with
        ``short_side``, ``long_side`` and ``height`` keys).
    footprint_short_m : float or mapping or sequence
        Metric short side in metres.  For convenience this may also be a
        mapping such as ``{"width_m": 6, "length_m": 10}`` (OSM-style) or a
        ``(short, long)`` sequence, in which case ``footprint_long_m`` is
        omitted.
    footprint_long_m : float, optional
        Metric long side in metres.

    Returns
    -------
    dict
        ``s`` / ``scale_m_per_unit``, ``aspect_mismatch_pct``,
        ``predicted_m`` (``short``, ``long``, ``height``), and
        ``uncertainty_pct``.  Per-side residuals are included for inspection.
    """

    try:
        model_short = _positive_float(obb["short_side"], "obb['short_side']")
        model_long = _positive_float(obb["long_side"], "obb['long_side']")
        model_height = float(obb["height"])
    except (KeyError, TypeError) as exc:
        raise ValueError(
            "obb must provide short_side, long_side and height"
        ) from exc
    if not math.isfinite(model_height) or model_height < 0.0:
        raise ValueError("obb['height'] must be a non-negative finite number")

    if footprint_long_m is None:
        real_short, real_long = _footprint_sides(footprint_short_m)
        real_short = _positive_float(real_short, "footprint short side")
        real_long = _positive_float(real_long, "footprint long side")
    else:
        real_short = _positive_float(footprint_short_m, "footprint_short_m")
        real_long = _positive_float(footprint_long_m, "footprint_long_m")

    # Sorting makes the comparison invariant to which side the caller calls
    # "short" or "long".
    model_short, model_long = sorted((model_short, model_long))
    real_short, real_long = sorted((real_short, real_long))

    denominator = model_short * model_short + model_long * model_long
    scale = (
        model_short * real_short + model_long * real_long
    ) / denominator

    predicted_short = scale * model_short
    predicted_long = scale * model_long
    predicted_height = scale * model_height

    residual_short = predicted_short - real_short
    residual_long = predicted_long - real_long
    residual_pct_short = 100.0 * residual_short / real_short
    residual_pct_long = 100.0 * residual_long / real_long
    uncertainty_pct = 100.0 * math.sqrt(
        0.5
        * (
            (residual_short / real_short) ** 2
            + (residual_long / real_long) ** 2
        )
    )

    model_aspect = model_long / model_short
    real_aspect = real_long / real_short
    aspect_mismatch_pct = 100.0 * abs(model_aspect / real_aspect - 1.0)

    return {
        "s": float(scale),
        "scale_m_per_unit": float(scale),
        "aspect_mismatch_pct": float(aspect_mismatch_pct),
        "predicted_m": {
            "short": float(predicted_short),
            "long": float(predicted_long),
            "height": float(predicted_height),
        },
        "uncertainty_pct": float(uncertainty_pct),
        "residual_m": {
            "short": float(residual_short),
            "long": float(residual_long),
        },
        "residual_pct": {
            "short": float(residual_pct_short),
            "long": float(residual_pct_long),
        },
    }


# ---------------------------------------------------------------------------
# OpenStreetMap / Overpass footprints
# ---------------------------------------------------------------------------


def _parse_length_m(value):
    """Parse a simple OSM length such as ``8``, ``8.5 m`` or ``28'``."""

    if value is None:
        return None
    text = str(value).strip().lower().replace(",", ".")
    match = _NUMBER_RE.search(text)
    if match is None:
        return None
    try:
        number = float(match.group(0))
    except ValueError:
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    if "'" in text or "ft" in text or "feet" in text:
        number *= 0.3048
    return float(number)


def _osm_height_m(tags):
    """Best-effort building height from OSM tags, in metres.

    An explicit ``height``/``building:height`` tag wins; otherwise
    ``building:levels`` is converted at 3 m per level.
    """

    for key in ("height", "building:height"):
        height = _parse_length_m(tags.get(key))
        if height is not None:
            return height

    levels = _parse_length_m(tags.get("building:levels"))
    if levels is not None:
        return float(levels * 3.0)
    return None


def _ring_from_geometry(geometry):
    """Convert an Overpass ``geometry`` array to a clean (lat, lon) ring."""

    points = []
    if not isinstance(geometry, list):
        return []
    for item in geometry:
        if isinstance(item, dict):
            try:
                latitude = float(item["lat"])
                longitude = float(item["lon"])
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            # Tolerate compact [lat, lon] geometry used by some exporters.
            try:
                latitude = float(item[0])
                longitude = float(item[1])
            except (TypeError, ValueError):
                continue
        else:
            continue
        if not (math.isfinite(latitude) and math.isfinite(longitude)):
            continue
        pair = (latitude, longitude)
        if not points or pair != points[-1]:
            points.append(pair)

    if len(points) > 1 and points[0] == points[-1]:
        points.pop()
    return points if len(points) >= 3 else []


def _outer_rings(element):
    """Return outer rings for an Overpass way or multipolygon relation."""

    if element.get("type") == "way":
        ring = _ring_from_geometry(element.get("geometry"))
        return [ring] if ring else []

    if element.get("type") != "relation":
        return []

    outer = []
    fallback = []
    for member in element.get("members", []) or []:
        if member.get("type") != "way":
            continue
        ring = _ring_from_geometry(member.get("geometry"))
        if not ring:
            continue
        role = str(member.get("role", "")).strip().lower()
        if role == "inner":
            continue
        if role in ("", "outer"):
            outer.append(ring)
        else:
            fallback.append(ring)
    return outer or fallback


def _latlon_to_local_enu(ring, latitude0, longitude0):
    """Equirectangular lat/lon -> local east/north metres around an origin."""

    coordinates = np.asarray(ring, dtype=np.float64)
    lat_rad = np.radians(coordinates[:, 0])
    lon_rad = np.radians(coordinates[:, 1])
    origin_lat = math.radians(latitude0)
    origin_lon = math.radians(longitude0)

    east = (lon_rad - origin_lon) * _EARTH_RADIUS_M * math.cos(origin_lat)
    north = (lat_rad - origin_lat) * _EARTH_RADIUS_M
    return np.column_stack((east, north))


def _overpass_query(latitude, longitude, radius_m, timeout):
    query = (
        "[out:json][timeout:%d];\n"
        "(\n"
        '  way["building"](around:%.2f,%.8f,%.8f);\n'
        '  relation["building"](around:%.2f,%.8f,%.8f);\n'
        ");\n"
        "out geom;\n"
    ) % (
        max(1, int(round(timeout))),
        radius_m,
        latitude,
        longitude,
        radius_m,
        latitude,
        longitude,
    )

    request = urllib.request.Request(
        _OVERPASS_URL,
        data=urllib.parse.urlencode({"data": query}).encode("utf-8"),
        headers={
            "User-Agent": _USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded; charset=utf-8",
        },
        method="POST",
    )
    try:
        response = urllib.request.urlopen(request, timeout=timeout)
        try:
            raw = response.read()
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        message = f"Overpass HTTP {exc.code}"
        if detail:
            message += f": {detail}"
        raise RuntimeError(message) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise RuntimeError(f"Overpass request failed: {reason}") from exc

    try:
        payload = json.loads(raw)
    except (TypeError, ValueError, UnicodeDecodeError) as exc:
        raise RuntimeError("Overpass returned a non-JSON response") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Overpass returned an unexpected JSON document")

    elements = payload.get("elements")
    if not isinstance(elements, list):
        remark = payload.get("remark")
        if remark:
            raise RuntimeError(f"Overpass error: {remark}")
        raise RuntimeError("Overpass response has no 'elements' list")

    if not elements and payload.get("remark"):
        raise RuntimeError(f"Overpass error: {payload['remark']}")
    return elements


def fetch_osm_footprints(lat, lon, radius_m=50, timeout=10):
    """Fetch OSM building footprints and fit metric OBBs in a local ENU frame.

    Parameters
    ----------
    lat, lon : float
        Query point in WGS84 degrees.  It is also the origin of the local ENU
        frame, so ``east = +X`` and ``north = +Y``.
    radius_m : float
        Overpass ``around`` radius in metres.
    timeout : float
        Client timeout in seconds.  The server-side Overpass timeout is rounded
        to the nearest second.

    Returns
    -------
    list of dict
        One entry per building, sorted by distance from the query point.  Each
        entry contains ``osm_type``, ``osm_id``, ``tags``, ``name``,
        ``short_side_m``, ``long_side_m``, ``height_m``, ``angle_rad``,
        ``aspect_ratio``, ``center_local``, ``corners_2d``, ``rings_local``,
        ``obb_area_m2`` and ``distance_m``.  Inner rings (courtyards) are
        ignored for the OBB; all outer rings are combined, so a multipolygon is
        treated as one building envelope.
    """

    try:
        latitude = float(lat)
        longitude = float(lon)
        radius_m = float(radius_m)
        timeout = float(timeout)
    except (TypeError, ValueError) as exc:
        raise ValueError("lat, lon, radius_m and timeout must be numeric") from exc

    if not math.isfinite(latitude) or not -90.0 <= latitude <= 90.0:
        raise ValueError("lat must be a finite WGS84 latitude in [-90, 90]")
    if not math.isfinite(longitude) or not -180.0 <= longitude <= 180.0:
        raise ValueError("lon must be a finite WGS84 longitude in [-180, 180]")
    if not math.isfinite(radius_m) or radius_m <= 0.0:
        raise ValueError("radius_m must be a positive finite number")
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout must be a positive finite number")

    elements = _overpass_query(latitude, longitude, radius_m, timeout)
    buildings = []

    for element in elements:
        if not isinstance(element, dict):
            continue
        osm_type = element.get("type")
        if osm_type not in ("way", "relation"):
            continue
        tags = element.get("tags") or {}
        if not isinstance(tags, dict):
            tags = {}
        if tags.get("building") in (None, "no"):
            continue

        outer_latlon = _outer_rings(element)
        if not outer_latlon:
            continue

        outer_local = [
            _latlon_to_local_enu(ring, latitude, longitude)
            for ring in outer_latlon
        ]
        all_points = np.vstack(outer_local)
        if len(all_points) < 3:
            continue

        try:
            hull = _convex_hull_2d(all_points)
            rectangle = _minimum_area_rectangle(hull)
        except ValueError:
            # Degenerate OSM geometry (collinear or duplicate nodes) is skipped
            # rather than poisoning the whole result.
            continue

        center = rectangle["center_2d"]
        center_x = float(center[0])
        center_y = float(center[1])
        distance = math.hypot(center_x, center_y)

        try:
            osm_id = int(element.get("id"))
        except (TypeError, ValueError):
            osm_id = element.get("id")

        height_m = _osm_height_m(tags)
        name = tags.get("name") or tags.get("ref")

        buildings.append(
            {
                "osm_type": osm_type,
                "osm_id": osm_id,
                "tags": dict(tags),
                "name": name,
                "short_side_m": float(rectangle["short_side"]),
                "long_side_m": float(rectangle["long_side"]),
                "height_m": height_m,
                "angle_rad": float(rectangle["angle_rad"]),
                "aspect_ratio": float(
                    rectangle["long_side"] / rectangle["short_side"]
                ),
                "center_local": [center_x, center_y],
                "corners_2d": rectangle["corners_2d"].tolist(),
                "rings_local": [ring.tolist() for ring in outer_local],
                "obb_area_m2": float(rectangle["area"]),
                "distance_m": float(distance),
            }
        )

    buildings.sort(
        key=lambda item: (
            item["distance_m"],
            str(item["osm_type"]),
            str(item["osm_id"]),
        )
    )
    return buildings
