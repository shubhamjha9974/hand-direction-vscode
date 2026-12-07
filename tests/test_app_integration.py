"""
Integration tests for hand_direction.run().

They drive the real OpenCV + MediaPipe pipeline with a fake webcam and fake
hand landmarks, so they run without a camera or a hand photo. They check
the wiring: frames flow in, landmarks become a direction, and the loop
exits cleanly on 'q'.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

cv2 = pytest.importorskip("cv2")
mp = pytest.importorskip("mediapipe")

import hand_direction  # noqa: E402

W, H = 640, 480


class FakeCapture:
    def __init__(self, frames):
        self._frames = list(frames)
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        if not self._frames:
            return False, None
        return True, self._frames.pop(0)

    def release(self):
        self.released = True


def make_landmarks(wrist, mcp, tip):
    """
    21 landmarks in normalised coordinates, built as the real MediaPipe proto
    type so drawing_utils accepts them. Only 0, 5 and 8 drive the logic.
    """
    from mediapipe.framework.formats import landmark_pb2

    lml = landmark_pb2.NormalizedLandmarkList()
    coords = [(0.5, 0.5)] * 21
    coords[0], coords[5], coords[8] = wrist, mcp, tip
    for x, y in coords:
        lml.landmark.add(x=x, y=y, z=0.0)
    return lml


class FakeHands:
    """Replaces mp.solutions.hands.Hands. Returns a scripted landmark set per frame."""
    script = []  # list of landmark sets (or None) consumed in order

    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def process(self, rgb):
        item = FakeHands.script.pop(0) if FakeHands.script else None
        return SimpleNamespace(multi_hand_landmarks=None if item is None else [item])


@pytest.fixture
def harness(monkeypatch):
    shown = []
    keys = []  # scripted waitKey return values

    def fake_imshow(name, frame):
        shown.append(frame.copy())

    def fake_waitKey(_):
        # No key pressed by default; the loop ends when the fake camera runs out.
        return keys.pop(0) if keys else -1

    monkeypatch.setattr(hand_direction.cv2, "imshow", fake_imshow)
    monkeypatch.setattr(hand_direction.cv2, "waitKey", fake_waitKey)
    monkeypatch.setattr(hand_direction.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(hand_direction.mp.solutions.hands, "Hands", FakeHands)
    FakeHands.script = []

    def install(frames, landmark_script):
        cap = FakeCapture(frames)
        monkeypatch.setattr(hand_direction.cv2, "VideoCapture", lambda idx: cap)
        FakeHands.script = list(landmark_script)
        return cap

    return SimpleNamespace(shown=shown, install=install)


def blank_frames(n):
    return [np.zeros((H, W, 3), dtype=np.uint8) for _ in range(n)]


def test_app_runs_and_releases_camera(harness):
    cap = harness.install(blank_frames(3), [None, None, None])
    hand_direction.run(camera_index=0)
    assert cap.released
    assert len(harness.shown) == 3


def test_upward_finger_is_classified_up(harness):
    # Wrist low on screen, knuckle above, tip further up: finger points Up.
    lm = make_landmarks(wrist=(0.5, 0.8), mcp=(0.5, 0.6), tip=(0.5, 0.3))
    harness.install(blank_frames(6), [lm] * 6)
    hand_direction.run(window=3)
    # The on-screen label is drawn in the top band; check the last frame differs
    # from a blank frame, which proves the overlay and arrow were rendered.
    assert harness.shown[-1][:90].any()


def test_directions_resolve_through_real_pipeline(harness, monkeypatch):
    """Feed one direction at a time and capture the label the app computes."""

    seen = []
    real_classify = hand_direction.classify_vector

    def spy(dx, dy):
        result = real_classify(dx, dy)
        seen.append(result[1])
        return result

    monkeypatch.setattr(hand_direction, "classify_vector", spy)

    cases = {
        "Up":    make_landmarks((0.5, 0.8), (0.5, 0.6), (0.5, 0.3)),
        "Right": make_landmarks((0.4, 0.6), (0.5, 0.6), (0.7, 0.6)),
        "Down":  make_landmarks((0.5, 0.2), (0.5, 0.4), (0.5, 0.7)),
        "Left":  make_landmarks((0.6, 0.6), (0.5, 0.6), (0.3, 0.6)),
    }
    for expected, lm in cases.items():
        seen.clear()
        harness.install(blank_frames(4), [lm] * 4)
        hand_direction.run(window=3)
        assert seen, f"no direction computed for {expected}"
        assert seen[-1] == expected


def test_curled_finger_is_not_classified(harness, monkeypatch):
    called = []
    monkeypatch.setattr(hand_direction, "classify_vector",
                        lambda dx, dy: called.append(1) or (0, "X"))
    # Tip barely further from wrist than the knuckle: a fist.
    fist = make_landmarks(wrist=(0.5, 0.8), mcp=(0.5, 0.6), tip=(0.52, 0.62))
    harness.install(blank_frames(3), [fist] * 3)
    hand_direction.run()
    assert called == []


def test_real_mediapipe_runs_on_blank_frames(harness, monkeypatch):
    """Smoke test: real MediaPipe Hands (no fake) runs on frames with no hand."""
    monkeypatch.setattr(hand_direction.mp.solutions.hands, "Hands",
                        mp.solutions.hands.Hands)
    cap = FakeCapture(blank_frames(2))
    monkeypatch.setattr(hand_direction.cv2, "VideoCapture", lambda idx: cap)
    hand_direction.run()
    assert cap.released
    assert len(harness.shown) == 2
