import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gesture_math import (
    DirectionSmoother,
    angle_to_direction,
    classify_vector,
    is_index_extended,
    vector_angle_degrees,
)


# --- finger extension -------------------------------------------------------

def test_extended_finger_is_detected():
    wrist, mcp, tip = (0, 0), (0, -50), (0, -120)   # tip 120 px away vs base 50 px
    assert is_index_extended(wrist, mcp, tip, ratio=1.5)


def test_clenched_fist_is_rejected():
    wrist, mcp, tip = (0, 0), (0, -50), (5, -55)    # tip curled back near palm
    assert not is_index_extended(wrist, mcp, tip, ratio=1.5)


def test_degenerate_base_returns_false():
    assert not is_index_extended((0, 0), (0, 0), (10, 10))


# --- angle and sector mapping ----------------------------------------------

@pytest.mark.parametrize(
    "dx, dy, expected",
    [
        (1, 0, "Right"),
        (1, -1, "Up-Right"),     # image y is negative when going up
        (0, -1, "Up"),
        (-1, -1, "Up-Left"),
        (-1, 0, "Left"),
        (-1, 1, "Down-Left"),
        (0, 1, "Down"),
        (1, 1, "Down-Right"),
    ],
)
def test_eight_cardinal_and_diagonal_directions(dx, dy, expected):
    _, direction = classify_vector(dx, dy)
    assert direction == expected


def test_angle_values_match_compass_convention():
    assert vector_angle_degrees(1, 0) == pytest.approx(0)
    assert vector_angle_degrees(0, -1) == pytest.approx(90)   # up on screen
    assert vector_angle_degrees(-1, 0) == pytest.approx(180)
    assert vector_angle_degrees(0, 1) == pytest.approx(270)   # down on screen


@pytest.mark.parametrize("angle, expected", [
    (22.4, "Right"), (22.6, "Up-Right"),       # boundary at 22.5
    (67.4, "Up-Right"), (67.6, "Up"),          # boundary at 67.5
    (359.9, "Right"), (0.0, "Right"),          # wrap-around
])
def test_sector_boundaries(angle, expected):
    assert angle_to_direction(angle) == expected


def test_angle_is_wrapped_into_0_360():
    assert angle_to_direction(-10) == "Right"
    assert angle_to_direction(730) == angle_to_direction(10)


# --- smoothing --------------------------------------------------------------

def test_smoother_returns_none_when_empty():
    assert DirectionSmoother(3).average() is None


def test_smoother_averages_across_wraparound():
    # Naive angle averaging of ~359 and ~1 degrees would give ~180 (Left).
    # Vector averaging must give ~0 (Right).
    s = DirectionSmoother(window=2)
    s.update(math.cos(math.radians(359)), -math.sin(math.radians(359)))
    vx, vy = s.update(math.cos(math.radians(1)), -math.sin(math.radians(1)))
    _, direction = classify_vector(vx, vy)
    assert direction == "Right"


def test_smoother_window_drops_old_frames():
    s = DirectionSmoother(window=2)
    s.update(1, 0)      # Right
    s.update(0, -1)     # Up
    vx, vy = s.update(0, -1)  # Right has now fallen out of the window
    _, direction = classify_vector(vx, vy)
    assert direction == "Up"


def test_smoother_reset_clears_state():
    s = DirectionSmoother(window=3)
    s.update(1, 0)
    s.reset()
    assert s.average() is None


def test_smoother_ignores_zero_length_vectors():
    s = DirectionSmoother(window=3)
    assert s.update(0, 0) is None


def test_smoother_rejects_bad_window():
    with pytest.raises(ValueError):
        DirectionSmoother(window=0)
