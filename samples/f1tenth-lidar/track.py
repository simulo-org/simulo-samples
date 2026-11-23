"""Procedural closed race tracks for the F1TENTH lidar app, in meters.

Every track is a rounded rectangle with its own four corner radii, straight lengths and lane
width. Some straights carry a chicane, an outward S-bend and back. About half the tracks run
clockwise. Each environment copy holds a library of tracks side by side on a grid, ``CELL`` meters
apart. Training builds the ``TRAINING_SEEDS`` library; evaluation builds the ``HELD_OUT_SEEDS``
library, which training never builds.

This module is plain Python, so the client can import it at submit time without torch.
"""

# Keep the code stable statement for statement: zip() without strict= is deliberate.
# ruff: noqa: B905

from __future__ import annotations

import math
import random
from dataclasses import dataclass

Point = tuple[float, float]

POINTS = 256  # centerline samples per track, evenly spaced along it
EDGE_POINTS = 64  # samples per drawn edge line
WALL_THICKNESS = 0.12  # [m]
WALL_TOLERANCE = 0.02  # [m] how far a straight wall box may stray from the curved lane edge
WALL_MAX_LENGTH = 4.0  # [m]
CELL = 11.0  # [m] between track centers in a library; the largest track is about 10.2 m across

TRAINING_SEEDS = range(0, 16)
HELD_OUT_SEEDS = range(1_000_000, 1_000_016)

HALF_WIDTH = (0.6, 0.8)  # [m] half the lane width
CORNER_RADIUS = (1.1, 2.2)  # [m] centerline radius of each corner
STRAIGHT_EXTRA = (0.3, 3.5)  # [m] the shortest straight on each side of the rectangle
CHICANE_CHANCE = 0.5  # chance that a long enough straight carries a chicane
CHICANE_MIN_STRAIGHT = 2.5  # [m]
CHICANE_OFFSET = (0.25, 0.6)  # [m] how far the chicane moves the line outward
CHICANE_MIN_RADIUS = 1.1  # [m] the tightest bend a chicane may make
_SAMPLE_STEP = 0.02  # [m] dense sampling before even resampling


@dataclass(frozen=True)
class Track:
    """One closed track: its centerline, in driving order, and its lane half-width."""

    seed: int
    centerline: tuple[Point, ...]
    half_width: float
    clockwise: bool

    @property
    def length(self) -> float:
        return _loop_length(self.centerline)

    def edge(self, side: float, offset: float = 0.0) -> list[Point]:
        """The line ``half_width + offset`` to the left (``side=1``) or right (``side=-1``)."""
        distance = side * (self.half_width + offset)
        return [
            (x - ty * distance, y + tx * distance)
            for (x, y), (tx, ty) in zip(self.centerline, _tangents(self))
        ]

    def edge_lines(self) -> tuple[list[Point], list[Point]]:
        """Both lane edges, each closed (its first point repeated) with ``EDGE_POINTS`` segments."""
        lines = []
        for side in (1.0, -1.0):
            points = resample(self.edge(side), EDGE_POINTS)
            lines.append([*points, points[0]])
        return lines[0], lines[1]

    def wall_boxes(self) -> list[tuple[float, float, float, float]]:
        """Wall boxes as (x, y, yaw, length), their inner faces on the lane edges.

        Each box follows the edge as far as it stays within ``WALL_TOLERANCE`` of it, so straights
        take one long box and bends take several short ones. Boxes overlap by one wall thickness.
        """
        boxes = []
        for side in (1.0, -1.0):
            points = self.edge(side, WALL_THICKNESS / 2)
            for start, end in _straight_runs(points):
                (x0, y0), (x1, y1) = points[start], points[end % len(points)]
                length = math.hypot(x1 - x0, y1 - y0)
                boxes.append(
                    (
                        (x0 + x1) / 2,
                        (y0 + y1) / 2,
                        math.atan2(y1 - y0, x1 - x0),
                        length + WALL_THICKNESS,
                    )
                )
        return boxes


def _straight_runs(points: list[Point]) -> list[tuple[int, int]]:
    """Split a closed polyline into runs whose chord stays within ``WALL_TOLERANCE``."""
    runs, start = [], 0
    while start < len(points):
        end = start + 1
        while end < len(points) and _fits(points, start, end + 1):
            end += 1
        runs.append((start, end))
        start = end
    return runs


def _fits(points: list[Point], start: int, end: int) -> bool:
    (x0, y0), (x1, y1) = points[start], points[end % len(points)]
    length = math.hypot(x1 - x0, y1 - y0)
    if length > WALL_MAX_LENGTH:
        return False
    return all(
        abs((x1 - x0) * (y - y0) - (y1 - y0) * (x - x0)) <= WALL_TOLERANCE * length
        for x, y in points[start + 1 : end]
    )


def library_offsets(count: int) -> list[Point]:
    """Track centers of ``count`` tracks, on a square grid centered on the copy origin."""
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count / columns)
    return [
        (
            (index % columns - (columns - 1) / 2) * CELL,
            (index // columns - (rows - 1) / 2) * CELL,
        )
        for index in range(count)
    ]


def training_tracks() -> list[Track]:
    return [make_track(seed) for seed in TRAINING_SEEDS]


def held_out_tracks() -> list[Track]:
    return [make_track(seed) for seed in HELD_OUT_SEEDS]


def make_track(seed: int) -> Track:
    """Draw one track from the family; the seed alone fixes it."""
    rng = random.Random(seed)
    half_width = rng.uniform(*HALF_WIDTH)
    radii = [
        rng.uniform(*CORNER_RADIUS) for _ in range(4)
    ]  # right-bottom, right-top, left-top, left-bottom
    half_x = (max(radii[1] + radii[2], radii[0] + radii[3]) + rng.uniform(*STRAIGHT_EXTRA)) / 2
    half_y = (max(radii[0] + radii[1], radii[2] + radii[3]) + rng.uniform(*STRAIGHT_EXTRA)) / 2
    dense: list[Point] = []
    for piece in _rounded_rectangle(half_x, half_y, radii):
        dense.extend(_sample(piece, rng))
    clockwise = rng.random() < 0.5
    if clockwise:
        dense.reverse()
    return Track(
        seed=seed,
        centerline=tuple(resample(dense, POINTS)),
        half_width=half_width,
        clockwise=clockwise,
    )


def _rounded_rectangle(half_x: float, half_y: float, radii: list[float]) -> list[tuple]:
    """Counter-clockwise straights and quarter arcs, starting at the bottom of the right side."""
    r0, r1, r2, r3 = radii
    return [
        ("line", (half_x, -half_y + r0), (half_x, half_y - r1)),
        ("arc", (half_x - r1, half_y - r1), r1, 0.0),
        ("line", (half_x - r1, half_y), (-half_x + r2, half_y)),
        ("arc", (-half_x + r2, half_y - r2), r2, math.pi / 2),
        ("line", (-half_x, half_y - r2), (-half_x, -half_y + r3)),
        ("arc", (-half_x + r3, -half_y + r3), r3, math.pi),
        ("line", (-half_x + r3, -half_y), (half_x - r0, -half_y)),
        ("arc", (half_x - r0, -half_y + r0), r0, 3 * math.pi / 2),
    ]


def _sample(piece: tuple, rng: random.Random) -> list[Point]:
    """Points along one piece, excluding its end; a long straight may get a chicane."""
    if piece[0] == "arc":
        _, (cx, cy), radius, start = piece
        count = max(2, math.ceil(radius * math.pi / 2 / _SAMPLE_STEP))
        return [
            (cx + radius * math.cos(angle), cy + radius * math.sin(angle))
            for angle in (start + math.pi / 2 * index / count for index in range(count))
        ]
    _, (x0, y0), (x1, y1) = piece
    length = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    offset = _chicane_offset(length, rng)
    window = 0.8 * length
    points = []
    count = max(2, math.ceil(length / _SAMPLE_STEP))
    for index in range(count):
        along = length * index / count
        u = (along - 0.1 * length) / window
        shift = offset * (1 - math.cos(2 * math.pi * u)) / 2 if 0 <= u <= 1 else 0.0
        # The outward normal of a counter-clockwise loop is to the right of travel.
        points.append((x0 + ux * along + uy * shift, y0 + uy * along - ux * shift))
    return points


def _chicane_offset(length: float, rng: random.Random) -> float:
    """How far a chicane on this straight moves outward; 0 for none.

    A cosine bump of offset ``d`` over a window ``w`` bends at most ``2 * pi**2 * d / w**2``, so the
    offset is capped to keep that bend no tighter than ``CHICANE_MIN_RADIUS``.
    """
    if length < CHICANE_MIN_STRAIGHT or rng.random() >= CHICANE_CHANCE:
        return 0.0
    window = 0.8 * length
    return min(rng.uniform(*CHICANE_OFFSET), window**2 / (2 * math.pi**2 * CHICANE_MIN_RADIUS))


def resample(loop: list[Point] | tuple[Point, ...], count: int) -> list[Point]:
    """``count`` points evenly spaced along a closed polyline, starting at its first point."""
    closed = [*loop, loop[0]]
    lengths = [0.0]
    for (x0, y0), (x1, y1) in zip(closed, closed[1:]):
        lengths.append(lengths[-1] + math.hypot(x1 - x0, y1 - y0))
    points, segment = [], 0
    for index in range(count):
        target = lengths[-1] * index / count
        while lengths[segment + 1] < target:
            segment += 1
        span = lengths[segment + 1] - lengths[segment]
        t = (target - lengths[segment]) / span if span > 0 else 0.0
        (x0, y0), (x1, y1) = closed[segment], closed[segment + 1]
        points.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return points


def _loop_length(loop: tuple[Point, ...] | list[Point]) -> float:
    return sum(math.dist(a, b) for a, b in zip(loop, [*loop[1:], loop[0]]))


def _tangents(track: Track) -> list[Point]:
    """Unit driving direction at each centerline point, from its two neighbors."""
    points = track.centerline
    tangents = []
    for index in range(len(points)):
        (x0, y0), (x1, y1) = points[index - 1], points[(index + 1) % len(points)]
        norm = math.hypot(x1 - x0, y1 - y0)
        tangents.append(((x1 - x0) / norm, (y1 - y0) / norm))
    return tangents


def walls_mjcf(tracks: list[Track], height: float, rgba: tuple[float, float, float, float]) -> str:
    """One fixed MJCF body holding every wall box of a library, with no collision.

    One body keeps the whole library a single scene entity, however many boxes it has.
    """
    geoms = []
    for (dx, dy), track in zip(library_offsets(len(tracks)), tracks):
        for x, y, yaw, length in track.wall_boxes():
            geoms.append(
                f'<geom type="box" size="{length / 2:.4f} {WALL_THICKNESS / 2:.4f} {height / 2:.4f}" '  # noqa: E501
                f'pos="{x + dx:.4f} {y + dy:.4f} {height / 2:.4f}" '
                f'quat="{math.cos(yaw / 2):.6f} 0 0 {math.sin(yaw / 2):.6f}"/>'
            )
    color = " ".join(f"{value:g}" for value in rgba)
    return (
        '<mujoco model="track_library">'
        f'<default><geom contype="0" conaffinity="0" mass="1" rgba="{color}"/></default>'
        f'<worldbody><body name="walls">{"".join(geoms)}</body></worldbody></mujoco>'
    )
