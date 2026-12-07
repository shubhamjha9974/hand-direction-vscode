# 8-Directional Hand Gesture Detection

Real-time webcam app that tracks the index finger with MediaPipe Hands,
computes its angle, and classifies it into one of 8 compass directions
(Up, Down, Left, Right, Up-Right, Up-Left, Down-Right, Down-Left). The
result is drawn on the live video with an arrow and an angle readout.

## Project layout

```
hand-direction/
├── gesture_math.py          # pure geometry: extension check, angle, sectors, smoothing
├── hand_direction.py        # OpenCV + MediaPipe app (webcam loop and OSD)
├── requirements.txt
├── tests/
│   └── test_gesture_math.py # unit tests; no webcam or MediaPipe needed
└── README.md
```

## How it works

1. **Capture and mirror.** Each webcam frame is flipped horizontally so the
   on-screen movement matches the user's hand. The flip happens before
   detection, so landmark coordinates match the displayed image.
2. **Landmarks.** MediaPipe returns 21 hand keypoints. The app uses
   landmark 0 (wrist), 5 (index knuckle) and 8 (index tip).
3. **Extension validation.** The index is counted as extended only if
   `dist(wrist, tip) >= 1.5 * dist(wrist, knuckle)`. This rejects clenched fists.
4. **Vector and angle.** The vector `knuckle -> tip` is measured in pixel
   space, so the non-square frame does not skew the angle. The image y-axis is
   flipped, so 90° means up on screen.
5. **Sector mapping.** The angle is divided into eight 45° sectors, each
   centred on its direction (Right covers -22.5° to 22.5°).
6. **Smoothing.** Unit vectors from the last N frames (default 5) are averaged
   and the direction is read from the mean vector. Averaging vectors instead of
   raw angles avoids the 359°/1° wrap-around bug.

## Setup

Tested with Python 3.12 and `mediapipe==0.10.21`. Newer MediaPipe releases (0.10.30+) removed the `solutions` API this code uses, so keep the pin.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python hand_direction.py                  # default camera
python hand_direction.py --camera 1       # second camera
python hand_direction.py --window 3 --ratio 1.6
```

Press `q` in the video window to quit.

## Test

```bash
pip install pytest
pytest -v
```

Two test files:

- `test_gesture_math.py`: pure-math unit tests (finger extension, all eight
  directions, sector boundaries, angle wrap-around, smoothing). No camera needed.
- `test_real_landmarks.py`: checks the classifier against real MediaPipe hand
  detections saved in `tests/fixtures/` (pointing up, victory, fist, thumb up,
  and rotated variants). This is the closest offline check to real hands.
- `test_app_integration.py`: runs the real OpenCV and MediaPipe loop with a fake
  webcam and scripted hand landmarks, and checks that directions come out correctly.
  It also runs real MediaPipe on blank frames as a smoke test.

These tests check the software wiring. They do not prove detection accuracy on
real hands; that needs a manual run with a webcam (see the checklist below).

## Manual check with a webcam

1. Run `python hand_direction.py`.
2. Point your index finger up, then down, left, right and diagonally. The label should match.
3. Make a fist. The label should read "Finger not extended".
4. Move your hand out of frame. The label should read "No hand".

## Publishing to GitHub

```bash
git init
git add .
git commit -m "Add 8-directional hand gesture detection"
git branch -M main
git remote add origin https://github.com/<your-username>/hand-direction.git
git push -u origin main
```

Create the empty repository on GitHub first, then run the commands above.

## Quick start (one command)

```bash
python run_tests.py
```

Runs all tests and the offline demo, then prints PASS/FAIL for each.
GitHub Actions runs the same command on every push (see `.github/workflows/tests.yml`).

## Demo guide (for viva / presentation)

**Without a webcam:** `python demo_offline.py` prints the classifier's decision
for real recorded hand poses (pointing up, down, rotated, fist, thumb-up).

**With a webcam:** `python hand_direction.py`, then show the eight directions,
a fist ("Finger not extended") and an empty frame ("No hand").

**Full test run:** `pytest -v` (38 tests).

**Key points to explain:**
1. Landmarks 0, 5, 8 = wrist, index knuckle, index tip. The index vector is knuckle to tip.
2. Extension check: tip must be at least 1.5× as far from wrist as the knuckle. This rejects fists.
3. Angle via `atan2`, with the image y-axis flipped so 90° is up.
4. Eight 45° sectors, each centred on its direction.
5. Smoothing averages unit vectors over 5 frames, not raw angles, so 359° and 1° average to 0° (Right), not 180°.
6. The frame is mirrored before detection so left and right match the user's view.

**Limitations to mention honestly:** the real-hand tests use recorded MediaPipe
outputs at an assumed 640×480 frame, so diagonal directions are tested with
synthetic vectors only. Accuracy depends on lighting and camera distance.
