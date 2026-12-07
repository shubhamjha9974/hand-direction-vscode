"""
Offline demo: shows the detector's decisions on REAL recorded hand landmarks,
so you can demonstrate the logic without a webcam.

    python demo_offline.py
"""
import os

from tests.test_real_landmarks import FIXTURES, detect

CASES = [
    ("pointing_up_landmarks.pbtxt", "Index finger pointing up"),
    ("victory_landmarks.pbtxt", "Victory sign (index up)"),
    ("expected_right_down_hand_landmarks.prototxt", "Hand pointing down"),
    ("pointing_up_rotated_landmarks.pbtxt", "Pointing up, rotated 90 deg"),
    ("expected_right_down_hand_rotated_landmarks.prototxt", "Hand down, rotated 90 deg"),
    ("fist_landmarks.pbtxt", "Closed fist"),
    ("thumb_up_landmarks.pbtxt", "Thumb up, index curled"),
]


def main():
    print(f"{'Pose':32s} {'Result':22s} Source file")
    print("-" * 90)
    for fname, label in CASES:
        assert os.path.exists(os.path.join(FIXTURES, fname))
        extended, direction = detect(fname)
        result = direction if extended else "Finger not extended"
        print(f"{label:32s} {result:22s} {fname}")


if __name__ == "__main__":
    main()
