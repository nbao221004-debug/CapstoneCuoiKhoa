"""Put an oriented box into reading order for cropping.

YOLO OBB corners carry no reading direction. The recognizer needs the top-left corner first,
so the top edge is taken as the edge nearest horizontal that lies above the box centre.
Steep or vertical text can still be read sideways, since a box alone cannot tell.
"""

from __future__ import annotations

import math


def reading_start(points) -> int:
    """Index of the top-left corner of a quadrilateral."""
    centre_y = sum(y for _, y in points) / len(points)
    best_index = 0
    best_angle = math.inf
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        rightward = x2 > x1
        above_centre = (y1 + y2) / 2 <= centre_y
        angle = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
        if rightward and above_centre and angle < best_angle:
            best_index = index
            best_angle = angle
    return best_index


def clockwise(points) -> list:
    """Corners clockwise on screen, where y grows downward."""
    doubled_area = sum(
        x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
    )
    return list(points) if doubled_area >= 0 else list(reversed(points))


def order_points(points) -> list:
    ordered = clockwise([tuple(point) for point in points])
    start = reading_start(ordered)
    return ordered[start:] + ordered[:start]
