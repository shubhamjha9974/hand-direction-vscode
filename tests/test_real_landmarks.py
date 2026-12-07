"""
Checks the classifier against REAL MediaPipe hand detections.

The fixtures are landmark outputs MediaPipe produced from real hand photos,
not hand-made coordinates. Expected directions come from the file names
(pointing_up, fist, thumb_up, and the rotated variants).
"""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gesture_math import classify_vector, is_index_extended  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
FRAME_W, FRAME_H = 640, 480  # same assumption as a standard webcam frame


def load_first_hand(name):
    text = open(os.path.join(FIXTURES, name)).read()
    coords = re.findall(r"landmark \{\s*x: ([\d.e+-]+)\s*y: ([\d.e+-]+)", text)
    pts = [(float(x) * FRAME_W, float(y) * FRAME_H) for x, y in coords[:21]]
    assert len(pts) == 21
    return pts


def detect(name):
    """Return (extended, direction) exactly as hand_direction.run() computes them."""
    p = load_first_hand(name)
    wrist, mcp, tip = p[0], p[5], p[8]
    if not is_index_extended(wrist, mcp, tip):
        return False, None
    _, direction = classify_vector(tip[0] - mcp[0], tip[1] - mcp[1])
    return True, direction


@pytest.mark.parametrize("name, expected", [
    ("pointing_up_landmarks.pbtxt", "Up"),
    ("victory_landmarks.pbtxt", "Up"),
    ("expected_left_up_hand_landmarks.prototxt", "Up"),
    ("expected_right_down_hand_landmarks.prototxt", "Down"),
    ("pointing_up_rotated_landmarks.pbtxt", "Right"),        # same pose rotated 90 deg
    ("expected_right_down_hand_rotated_landmarks.prototxt", "Left"),
])
def test_real_pointing_hands_classified(name, expected):
    extended, direction = detect(name)
    assert extended
    assert direction == expected


@pytest.mark.parametrize("name", [
    "fist_landmarks.pbtxt",
    "thumb_up_landmarks.pbtxt",   # thumb up, index curled
])
def test_real_curled_index_rejected(name):
    extended, direction = detect(name)
    assert not extended
    assert direction is None
