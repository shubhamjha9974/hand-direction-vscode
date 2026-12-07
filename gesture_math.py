"""
Pure geometry helpers for 8-directional index-finger classification.

Kept free of OpenCV / MediaPipe imports so the logic can be unit-tested
without a webcam or the heavy ML dependencies.

Coordinate convention
---------------------
Image coordinates: x grows to the right, y grows DOWN (OpenCV convention).
Compass angles:    0 deg = Right, 90 deg = Up (counter-clockwise, standard math).
"""

import math
from collections import deque
from typing import Optional, Tuple

Vector = Tuple[float, float]

# Index 0 covers 0 deg (Right); each sector spans 45 deg, centred on its angle.
DIRECTIONS = (
    "Right",       # 0
    "Up-Right",    # 45
    "Up",          # 90
    "Up-Left",     # 135
    "Left",        # 180
    "Down-Left",   # 225
    "Down",        # 270
    "Down-Right",  # 315
)

SECTOR_WIDTH = 360.0 / len(DIRECTIONS)  # 45 degrees


def is_index_extended(
    wrist: Tuple[float, float],
    index_mcp: Tuple[float, float],
    index_tip: Tuple[float, float],
    ratio: float = 1.5,
) -> bool:
    """
    Return True when the index fingertip (landmark 8) is at least `ratio`
    times farther from the wrist (landmark 0) than the index knuckle
    (landmark 5). A clenched fist keeps the tip close to the palm, so
    this rejects it.
    """
    base_dist = math.dist(wrist, index_mcp)
    if base_dist == 0:
        return False
    return math.dist(wrist, index_tip) >= ratio * base_dist


def vector_angle_degrees(dx: float, dy: float) -> float:
    """
    Compass angle of an image-space vector, in [0, 360).
    The y-axis is flipped so that 'up on screen' means 90 degrees.
    """
    return math.degrees(math.atan2(-dy, dx)) % 360.0


def angle_to_direction(angle_deg: float) -> str:
    """
    Map an angle to one of 8 sectors. Each sector is centred on its
    direction, so Right covers [-22.5, 22.5) and Up covers [67.5, 112.5).
    """
    index = int((angle_deg % 360.0 + SECTOR_WIDTH / 2) // SECTOR_WIDTH) % len(DIRECTIONS)
    return DIRECTIONS[index]


def classify_vector(dx: float, dy: float) -> Tuple[float, str]:
    """Convenience wrapper: (angle_deg, direction_name) for an image-space vector."""
    angle = vector_angle_degrees(dx, dy)
    return angle, angle_to_direction(angle)


class DirectionSmoother:
    """
    Moving average over the last `window` frames, used to stop the output
    flickering at sector boundaries.

    Angles cannot be averaged directly (the mean of 359 and 1 degrees is 180,
    not 0), so each frame's direction is normalised to a unit vector, the
    unit vectors are averaged, and the resulting angle is taken from that
    mean vector.
    """

    def __init__(self, window: int = 5):
        if window < 1:
            raise ValueError("window must be >= 1")
        self._buffer: deque = deque(maxlen=window)

    def update(self, dx: float, dy: float) -> Optional[Vector]:
        length = math.hypot(dx, dy)
        if length > 0:
            self._buffer.append((dx / length, dy / length))
        return self.average()

    def average(self) -> Optional[Vector]:
        if not self._buffer:
            return None
        n = len(self._buffer)
        sx = sum(v[0] for v in self._buffer) / n
        sy = sum(v[1] for v in self._buffer) / n
        if math.hypot(sx, sy) < 1e-9:
            # Opposing vectors cancelled out; no reliable direction.
            return None
        return sx, sy

    def reset(self) -> None:
        self._buffer.clear()
