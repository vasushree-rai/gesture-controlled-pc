"""
utils/camera_check.py
Run this standalone to list available cameras and test capture.

Usage:
    python utils/camera_check.py
"""

import cv2
import sys


def list_cameras(max_index: int = 5) -> list:
    """Return list of working camera indices."""
    working = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            working.append(i)
            cap.release()
    return working


def show_camera(index: int = 0):
    """Open a camera and display its feed for testing."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {index}.")
        return

    print(f"Camera {index} opened. Press Q to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        cv2.putText(
            frame,
            f"Camera {index}  {w}x{h}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )
        cv2.imshow(f"Camera Test — index {index}", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    cameras = list_cameras()
    if not cameras:
        print("[ERROR] No cameras detected.")
        sys.exit(1)

    print(f"Detected cameras: {cameras}")
    idx = cameras[0]
    if len(sys.argv) > 1:
        try:
            idx = int(sys.argv[1])
        except ValueError:
            pass

    show_camera(idx)
