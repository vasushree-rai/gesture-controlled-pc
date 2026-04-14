"""
src/ui_overlay.py
OpenCV-based on-screen HUD — FPS, gesture name, mode badge, landmarks.
"""

import cv2
import time
import logging
from typing import Optional

from src.hand_tracker import HandTracker
from src.gesture_recognizer import Gesture, RecognitionResult

logger = logging.getLogger(__name__)

# Colour palette (BGR)
CLR_WHITE   = (255, 255, 255)
CLR_BLACK   = (0,   0,   0)
CLR_GREEN   = (50,  205,  50)
CLR_AMBER   = (0,  159, 239)   # orange in BGR
CLR_PURPLE  = (221, 119, 127)  # soft purple in BGR
CLR_RED     = (50,   50, 220)
CLR_GRAY    = (150, 150, 150)
CLR_TEAL    = (166, 158,  29)

GESTURE_COLOURS = {
    Gesture.TWO_FINGER  : CLR_GREEN,
    Gesture.PINCH       : CLR_TEAL,
    Gesture.OPEN_PALM   : CLR_AMBER,
    Gesture.THUMB_UP    : CLR_PURPLE,
    Gesture.THUMB_DOWN  : CLR_PURPLE,
    Gesture.INDEX_POINT : CLR_AMBER,
    Gesture.FIST        : CLR_RED,
    Gesture.SWIPE_LEFT  : CLR_TEAL,
    Gesture.SWIPE_RIGHT : CLR_TEAL,
    Gesture.SCROLL_UP   : CLR_GREEN,
    Gesture.SCROLL_DOWN : CLR_GREEN,
    Gesture.CROSS_FINGERS: CLR_AMBER,
    Gesture.ROCK        : CLR_PURPLE,
    Gesture.NONE        : CLR_GRAY,
}

GESTURE_LABELS = {
    Gesture.TWO_FINGER  : "Cursor Move",
    Gesture.PINCH       : "Click",
    Gesture.OPEN_PALM   : "Pause / Stop",
    Gesture.THUMB_UP    : "Volume Up",
    Gesture.THUMB_DOWN  : "Volume Down",
    Gesture.INDEX_POINT : "Brightness",
    Gesture.FIST        : "Hold",
    Gesture.SWIPE_LEFT  : "Prev Track",
    Gesture.SWIPE_RIGHT : "Next Track",
    Gesture.SCROLL_UP   : "Scroll Up",
    Gesture.SCROLL_DOWN : "Scroll Down",
    Gesture.CROSS_FINGERS: "Screenshot",
    Gesture.ROCK        : "Switch Mode",
    Gesture.NONE        : "—",
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


class UIOverlay:
    """Renders the HUD on top of the webcam frame."""

    def __init__(self, settings):
        self.settings = settings

    def draw(
        self,
        frame,
        result,
        gesture_result: Optional[RecognitionResult],
        fps: float,
        status: str,
    ):
        """Return a new frame with HUD elements drawn."""
        out = frame.copy()

        if self.settings.debug and result.landmarks:
            #HandTracker().draw_landmarks  # (handed by tracker — skip here)
            self._draw_finger_states(out, result.landmarks, frame.shape)

        gesture = gesture_result.gesture if gesture_result else Gesture.NONE
        colour  = GESTURE_COLOURS.get(gesture, CLR_GRAY)
        label   = GESTURE_LABELS.get(gesture, "—")

        self._draw_top_bar(out, fps, self.settings.mode)
        self._draw_gesture_badge(out, label, colour)
        if status:
            self._draw_status(out, status)

        # Dot at index tip when tracking
        if result.landmarks:
            h, w = frame.shape[:2]
            ix = int(result.landmarks[8].x * w)
            iy = int(result.landmarks[8].y * h)
            cv2.circle(out, (ix, iy), 8, colour, -1)
            cv2.circle(out, (ix, iy), 10, CLR_WHITE, 1)

        return out

    # ── PRIVATE ───────────────────────────────────────────────────────────

    def _draw_top_bar(self, frame, fps: float, mode: str):
        h, w = frame.shape[:2]

        # Semi-transparent bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 38), CLR_BLACK, -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        # FPS
        cv2.putText(frame, f"FPS {fps:02.0f}", (10, 26),
                    FONT, 0.55, CLR_GREEN, 1, cv2.LINE_AA)

        # Mode badge
        mode_text = f"MODE: {mode.upper()}"
        tw, _ = cv2.getTextSize(mode_text, FONT, 0.48, 1)[0]
        cv2.putText(frame, mode_text, (w // 2 - tw // 2, 26),
                    FONT, 0.48, CLR_AMBER, 1, cv2.LINE_AA)

        # Controls hint
        hint = "Q:quit  D:debug  M:mode"
        hw, _ = cv2.getTextSize(hint, FONT, 0.38, 1)[0]
        cv2.putText(frame, hint, (w - hw - 10, 26),
                    FONT, 0.38, CLR_GRAY, 1, cv2.LINE_AA)

    def _draw_gesture_badge(self, frame, label: str, colour):
        h, w = frame.shape[:2]
        pad = 10
        text = f"  {label}  "
        (tw, th), _ = cv2.getTextSize(text, FONT, 0.7, 2)
        x1, y1 = 10, h - 50
        x2, y2 = x1 + tw + pad, y1 + th + pad + 4

        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), CLR_BLACK, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        cv2.putText(frame, label, (x1 + pad // 2, y2 - pad // 2),
                    FONT, 0.7, colour, 2, cv2.LINE_AA)

    def _draw_status(self, frame, status: str):
        h, w = frame.shape[:2]
        (tw, th), _ = cv2.getTextSize(status, FONT, 0.55, 1)
        x = w - tw - 12
        y = h - 20
        cv2.putText(frame, status, (x, y),
                    FONT, 0.55, CLR_WHITE, 1, cv2.LINE_AA)

    def _draw_finger_states(self, frame, landmarks, shape):
        """Debug: show which fingers are up/down."""
        h, w = shape[:2]
        fingers = HandTracker.fingers_up(landmarks)
        names = ["Thumb", "Index", "Middle", "Ring", "Pinky"]
        for i, (name, up) in enumerate(zip(names, fingers)):
            colour = CLR_GREEN if up else CLR_GRAY
            cv2.putText(frame, f"{name[0]}", (w - 28, 55 + i * 22),
                        FONT, 0.55, colour, 2, cv2.LINE_AA)
