"""
Real-time 8-direction index-finger pointing detector.

Usage:
    python hand_direction.py                # default webcam
    python hand_direction.py --camera 1     # another camera
    python hand_direction.py --window 4 --ratio 1.6

Press 'q' in the video window to quit.

Requires: opencv-python, mediapipe (see requirements.txt).
"""

import argparse
import time

import cv2
import mediapipe as mp

from gesture_math import classify_vector, is_index_extended, DirectionSmoother

WRIST = 0
INDEX_MCP = 5   # knuckle at the base of the index finger
INDEX_TIP = 8

ARROW_LENGTH_PX = 150
COLOR_OK = (0, 255, 0)
COLOR_WAIT = (0, 165, 255)
COLOR_TEXT = (255, 255, 255)


def _to_pixels(landmark, width, height):
    return (landmark.x * width, landmark.y * height)


def run(camera_index: int = 0, window: int = 5, extension_ratio: float = 1.5) -> None:
    mp_hands = mp.solutions.hands
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {camera_index}")

    smoother = DirectionSmoother(window=window)
    prev_time = time.time()
    fps = 0.0

    with mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not received, exiting.")
                break

            # Mirror the frame so left/right on screen match the user's own hand.
            # Flip BEFORE detection so landmark coordinates match the displayed image.
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            direction_text = "No hand"
            angle_text = "--"
            color = COLOR_WAIT

            if results.multi_hand_landmarks:
                hand = results.multi_hand_landmarks[0]
                mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
                lm = hand.landmark

                wrist = _to_pixels(lm[WRIST], width, height)
                mcp = _to_pixels(lm[INDEX_MCP], width, height)
                tip = _to_pixels(lm[INDEX_TIP], width, height)

                if is_index_extended(wrist, mcp, tip, ratio=extension_ratio):
                    # Vector computed in pixel space, so aspect ratio does not skew angles.
                    averaged = smoother.update(tip[0] - mcp[0], tip[1] - mcp[1])
                    if averaged is not None:
                        ax, ay = averaged
                        angle, direction = classify_vector(ax, ay)
                        direction_text = direction
                        angle_text = f"{angle:6.1f} deg"
                        color = COLOR_OK

                        end = (
                            int(tip[0] + ax * ARROW_LENGTH_PX),
                            int(tip[1] + ay * ARROW_LENGTH_PX),
                        )
                        cv2.arrowedLine(frame, (int(tip[0]), int(tip[1])), end, color, 4, tipLength=0.3)
                else:
                    smoother.reset()
                    direction_text = "Finger not extended"
            else:
                smoother.reset()

            # On-screen display
            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev_time, 1e-6))
            prev_time = now

            cv2.rectangle(frame, (0, 0), (width, 90), (0, 0, 0), -1)
            cv2.putText(frame, f"Direction: {direction_text}", (15, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
            cv2.putText(frame, f"Angle: {angle_text}", (15, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLOR_TEXT, 2)
            cv2.putText(frame, f"FPS: {fps:4.1f}", (width - 150, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEXT, 2)

            cv2.imshow("8-Direction Hand Gesture", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="8-direction hand pointing detector")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--window", type=int, default=5, help="smoothing window in frames (3-5 recommended)")
    parser.add_argument("--ratio", type=float, default=1.5, help="finger extension ratio threshold")
    args = parser.parse_args()
    run(camera_index=args.camera, window=args.window, extension_ratio=args.ratio)


if __name__ == "__main__":
    main()
