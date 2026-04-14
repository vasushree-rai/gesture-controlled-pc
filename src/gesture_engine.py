"""
src/gesture_engine.py
Core engine — webcam capture, MediaPipe processing, gesture dispatch.
"""

import cv2
import mediapipe as mp
import time
import logging
from collections import deque

from src.hand_tracker import HandTracker
from src.gesture_recognizer import GestureRecognizer
from src.action_dispatcher import ActionDispatcher
from src.ui_overlay import UIOverlay
from config.settings import Settings

logger = logging.getLogger(__name__)


class GestureEngine:
    """
    Main pipeline:
        capture → process → detect → recognize → dispatch → display
    """

    def __init__(self, settings: Settings):
        self.settings = settings
        self.cap = None
        self.running = False

        # Pipeline components
        self.tracker = HandTracker(settings)
        self.recognizer = GestureRecognizer(settings)
        self.dispatcher = ActionDispatcher(settings)
        self.overlay = UIOverlay(settings)

        # Performance tracking
        self._frame_times: deque = deque(maxlen=30)
        self._last_gesture = None
        self._gesture_start = 0.0

    # ── LIFECYCLE ────────────────────────────────────────────────────────

    def run(self):
        """Start the main capture-process loop."""
        self._open_camera()
        self.running = True
        logger.info("Capture loop started.")

        while self.running:
            t_start = time.perf_counter()

            ok, frame = self.cap.read()
            if not ok:
                logger.warning("Failed to read frame — retrying…")
                time.sleep(0.05)
                continue

            # Mirror the frame so movements feel natural
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            # Detect landmarks
            result = self.tracker.process(frame)

            # Recognise gesture
            gesture = None
            if result.landmarks:
                gesture = self.recognizer.recognize(result.landmarks, w, h)

                # Dispatch action (debounced inside dispatcher)
                self.dispatcher.dispatch(gesture, result.landmarks, w, h)

            # Draw overlay
            if self.settings.show_ui:
                fps = self._compute_fps(t_start)
                display = self.overlay.draw(
                    frame,
                    result,
                    gesture,
                    fps,
                    self.dispatcher.get_status(),
                )
                cv2.imshow("Gesture Control — press Q to quit", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Q pressed — exiting.")
                    self.running = False
                elif key == ord("d"):
                    self.settings.debug = not self.settings.debug
                    logger.info(f"Debug toggled: {self.settings.debug}")
                elif key == ord("m"):
                    self._cycle_mode()

    def cleanup(self):
        """Release all resources."""
        self.running = False
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.tracker.close()
        logger.info("Resources released.")

    # ── PRIVATE ──────────────────────────────────────────────────────────

    def _open_camera(self):
        idx = self.settings.camera_index
        self.cap = cv2.VideoCapture(idx)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera index {idx}.")

        # Preferred capture settings
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.settings.target_fps)
        logger.info(
            f"Camera {idx} opened at "
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))}×"
            f"{int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}"
        )

    def _compute_fps(self, t_start: float) -> float:
        elapsed = time.perf_counter() - t_start
        self._frame_times.append(elapsed)
        avg = sum(self._frame_times) / len(self._frame_times)
        return round(1.0 / avg) if avg > 0 else 0

    def _cycle_mode(self):
        modes = ["full", "mouse", "media", "presentation"]
        idx = modes.index(self.settings.mode)
        self.settings.mode = modes[(idx + 1) % len(modes)]
        self.dispatcher.set_mode(self.settings.mode)
        logger.info(f"Mode switched to: {self.settings.mode}")
