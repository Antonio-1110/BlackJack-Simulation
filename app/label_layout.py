"""Place text labels next to scatter points without overlaps.

Vega-Lite has no label placement, so the frontend works the positions out
here. No Streamlit import, so it can be tested on its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

CHAR_WIDTH = 7.0  # generous for the 11px chart font
LINE_HEIGHT = 15.0
POINT_RADIUS = 8.0
GAP = 11.0  # between a point's centre and its label
LEADER_FROM = 12.0  # a label moved further than this gets a line to its point
MAX_STRETCH = 3.0  # the widest plot, as a multiple of the narrowest

# Something drawn beside a point: the point's x, then left, top, right, bottom,
# with left and right measured from that x. They keep their distance to the
# point when the plot gets wider, while the points themselves move apart.
Box = tuple[float, float, float, float, float]


@dataclass(frozen=True)
class Label:
    side: str
    """``"right"`` or ``"left"`` of the point."""
    offset: float
    """Pixels to move the label up (negative) or down from the point."""


def place_labels(
    xs: Sequence[float], ys: Sequence[float], texts: Sequence[str], width: float, height: float
) -> list[Label]:
    """A spot for each label, given point positions in pixels (y grows down).

    Every label tries the closest spot first, right side before left, and
    moves up or down until it is inside the plot and clear of all points,
    earlier labels and, where there is room, their leader lines.

    ``width`` is the narrowest plot expected. The labels stay clear on any
    plot up to ``MAX_STRETCH`` times as wide.
    """
    points = [(x, -POINT_RADIUS, y - POINT_RADIUS, POINT_RADIUS, y + POINT_RADIUS) for x, y in zip(xs, ys)]
    labels: list[Box] = []
    leaders: list[Box] = []
    offsets = [0.0]
    for i in range(1, int(height / 4) + 1):
        offsets += [-4.0 * i, 4.0 * i]
    out = [Label("right", 0.0)] * len(texts)
    for i in sorted(range(len(texts)), key=lambda i: (ys[i], xs[i])):
        x, y, w = xs[i], ys[i], len(texts[i]) * CHAR_WIDTH
        # A label too long for either side goes where there is more room.
        sides = [s for s, fits in (("right", x + GAP + w <= width), ("left", x - GAP - w >= 0)) if fits]
        sides = sides or ["right" if x < width / 2 else "left"]
        clear = []
        for spot in (Label(side, offset) for offset in offsets for side in sides):
            box, leader = _label_box(spot, x, y, w), _leader_box(spot, x, y)
            if box[2] >= 0 and box[4] <= height and not _hits(box, points + labels):
                clear.append(spot)
                if not _hits(box, leaders) and not (leader and _hits(leader, labels)):
                    out[i] = spot
                    break
        else:  # too crowded: cross a line, or as a last resort overlap
            out[i] = clear[0] if clear else Label(sides[0], 0.0)
        labels.append(_label_box(out[i], x, y, w))
        if leader := _leader_box(out[i], x, y):
            leaders.append(leader)
    return out


def _label_box(spot: Label, x: float, y: float, w: float) -> Box:
    left = GAP if spot.side == "right" else -GAP - w
    middle = y + spot.offset
    return (x, left, middle - LINE_HEIGHT / 2, left + w, middle + LINE_HEIGHT / 2)


def _leader_box(spot: Label, x: float, y: float) -> Box | None:
    if abs(spot.offset) <= LEADER_FROM:
        return None
    return (x, -1.0, min(y, y + spot.offset), 1.0, max(y, y + spot.offset))


def _hits(box: Box, others: Sequence[Box]) -> bool:
    """Whether ``box`` overlaps any of ``others`` at some plot width."""
    for o in others:
        near, far = sorted((o[0] - box[0], (o[0] - box[0]) * MAX_STRETCH))
        if o[1] + near < box[3] and box[1] < o[3] + far and o[2] < box[4] and box[2] < o[4]:
            return True
    return False
