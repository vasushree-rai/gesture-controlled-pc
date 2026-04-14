"""
src/gesture_recognizer.py
Pure recognition layer — converts landmark data into named gestures.
No system actions here; that lives in action_dispatcher.py.
"""

import math
import logging
from collections import deque
from dataclasses import dataclass
from typing import Optional, List

from src.hand_tracker import (
    HandTracker,
    INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP,
    THUMB_TIP, THUMB_IP,
    INDEX_MCP, WRIST,
)

logger = logging.getLogger(__name__)


# ── GESTURE CONSTANTS ────────────────────────────────────────────────────────

class Gesture:
    NONE          = "none"
    TWO_FINGER    = "two_finger_cursor"   # index + middle up  → cursor move
    PINCH         = "pinch"               # thumb + index close → click
    OPEN_PALM     = "open_palm"           # all 5 up           → pause/stop
    THUMB_UP      = "thumb_up"            # thumb only up      → vol up
    THUMB_DOWN    = "thumb_down"          # thumb down, fist   → vol down
    INDEX_POINT   = "index_point"         # index only up      → brightness
    FIST          = "fist"                # all down           → drag / hold
    SWIPE_LEFT    = "swipe_left"          # rapid wrist left   → prev track
    SWIPE_RIGHT   = "swipe_right"         # rapid wrist right  → next track
    SCROLL_UP     = "scroll_up"           # circle CW
    SCROLL_DOWN   = "scroll_down"         # circle CCW
    CROSS_FINGERS = "cross_fingers"       # index+middle close → screenshot
    ROCK          = "rock"                # index+pinky up     → mode switch


@dataclass
class RecognitionResult:
    gesture: str = Gesture.NONE
    confidence: float = 0.0
    extra: dict = None                    # gesture-specific metadata


class GestureRecognizer:
    """
    Stateful recogniser (needs frame history for swipe & circle detection).
    """

    # ── Tuning knobs ────────────────────────────────────────────────────
    PINCH_THRESH_PX      = 35      # thumb-index distance for click
    CROSS_FINGER_THRESH  = 40      # index-middle distance for screenshot
    SWIPE_VELOCITY       = 0.025   # normalised units/frame for swipe
    SWIPE_WINDOW         = 10      # frames to measure swipe velocity over
    CIRCLE_MIN_FRAMES    = 20      # min frames to complete a circle
    CIRCLE_ANGLE_THRESH  = 300     # degrees accumulated to count as circle

    def __init__(self, settings):
        self.settings = settings
        self._sensitivity = settings.sensitivity

        # History buffers
        self._wrist_history: deque = deque(maxlen=self.SWIPE_WINDOW)
        self._tip_history: deque   = deque(maxlen=60)  # for circle
        self._angle_accum: float   = 0.0
        self._prev_angle: Optional[float] = None

    def recognize(self, landmarks, w: int, h: int) -> RecognitionResult:
        """Main entry point — call once per frame."""
        fingers = HandTracker.fingers_up(landmarks)

        # Update wrist history for swipe detection
        wx, wy = HandTracker.landmark_px(landmarks[WRIST], w, h)
        self._wrist_history.append((wx, wy))

        # Update tip history for circle detection (use index tip)
        ix, iy = HandTracker.landmark_px(landmarks[INDEX_TIP], w, h)
        self._tip_history.append((ix, iy))

        # Priority-ordered checks
        result = (
            self._check_pinch(landmarks, fingers, w, h)
            or self._check_open_palm(fingers)
            or self._check_fist(fingers)
            or self._check_thumb(landmarks, fingers, w, h)
            or self._check_two_finger(fingers)
            or self._check_index_point(fingers)
            or self._check_cross_fingers(landmarks, fingers, w, h)
            or self._check_rock(fingers)
            or self._check_swipe()
            or RecognitionResult(Gesture.NONE)
        )

        # Circle detection runs in parallel (state machine)
        circle = self._check_circle(ix, iy, fingers)
        if circle:
            return circle

        return result

    # ── GESTURE CHECKS ──────────────────────────────────────────────────

    def _check_pinch(self, landmarks, fingers, w, h) -> Optional[RecognitionResult]:
        d = HandTracker.distance_px(landmarks[THUMB_TIP], landmarks[INDEX_TIP], w, h)
        thresh = self.PINCH_THRESH_PX / self._sensitivity
        if d < thresh:
            return RecognitionResult(
                gesture=Gesture.PINCH,
                confidence=1.0 - (d / thresh),
                extra={"distance_px": round(d)},
            )
        return None

    def _check_open_palm(self, fingers) -> Optional[RecognitionResult]:
        if all(fingers):
            return RecognitionResult(Gesture.OPEN_PALM, 0.95)
        return None

    def _check_fist(self, fingers) -> Optional[RecognitionResult]:
        if not any(fingers):
            return RecognitionResult(Gesture.FIST, 0.9)
        return None

    def _check_thumb(self, landmarks, fingers, w, h) -> Optional[RecognitionResult]:
        # Thumb up: only thumb extended
        if fingers == [True, False, False, False, False]:
            # Determine up/down by thumb tip y vs wrist y
            if landmarks[THUMB_TIP].y < landmarks[WRIST].y:
                return RecognitionResult(Gesture.THUMB_UP, 0.9)
            else:
                return RecognitionResult(Gesture.THUMB_DOWN, 0.9)
        return None

    def _check_two_finger(self, fingers) -> Optional[RecognitionResult]:
        if fingers == [False, True, True, False, False]:
            return RecognitionResult(Gesture.TWO_FINGER, 0.95)
        return None

    def _check_index_point(self, fingers) -> Optional[RecognitionResult]:
        if fingers == [False, True, False, False, False]:
            return RecognitionResult(Gesture.INDEX_POINT, 0.9)
        return None

    def _check_cross_fingers(self, landmarks, fingers, w, h) -> Optional[RecognitionResult]:
        if fingers[1] and fingers[2] and not fingers[3] and not fingers[4]:
            d = HandTracker.distance_px(
                landmarks[INDEX_TIP], landmarks[MIDDLE_TIP], w, h
            )
            if d < self.CROSS_FINGER_THRESH / self._sensitivity:
                return RecognitionResult(Gesture.CROSS_FINGERS, 0.85)
        return None

    def _check_rock(self, fingers) -> Optional[RecognitionResult]:
        # Index + pinky up, others down (🤘)
        if fingers == [False, True, False, False, True]:
            return RecognitionResult(Gesture.ROCK, 0.85)
        return None

    def _check_swipe(self) -> Optional[RecognitionResult]:
        if len(self._wrist_history) < self.SWIPE_WINDOW:
            return None
        xs = [p[0] for p in self._wrist_history]
        delta = xs[-1] - xs[0]
        # Convert to normalised velocity (rough)
        velocity = abs(delta) / max(1, self.SWIPE_WINDOW)
        if velocity > self.SWIPE_VELOCITY * 1000 * self._sensitivity:
            if delta < 0:
                return RecognitionResult(Gesture.SWIPE_LEFT, 0.8)
            else:
                return RecognitionResult(Gesture.SWIPE_RIGHT, 0.8)
        return None

    def _check_circle(self, ix, iy, fingers) -> Optional[RecognitionResult]:
        """
        Accumulate angle swept by index tip relative to its centroid.
        When threshold reached, emit scroll gesture and reset.
        Only active when only index finger is extended (INDEX_POINT) — avoids
        false positives during cursor movement.
        """
        if not (fingers[1] and not fingers[2] and not fingers[3]):
            self._reset_circle()
            return None

        if len(self._tip_history) < 3:
            return None

        pts = list(self._tip_history)
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)

        # Current angle from centroid
        angle = math.degrees(math.atan2(iy - cy, ix - cx))

        if self._prev_angle is not None:
            delta = angle - self._prev_angle
            # Wrap delta to [-180, 180]
            if delta > 180:
                delta -= 360
            elif delta < -180:
                delta += 360
            self._angle_accum += delta

        self._prev_angle = angle

        if abs(self._angle_accum) >= self.CIRCLE_ANGLE_THRESH:
            direction = Gesture.SCROLL_UP if self._angle_accum > 0 else Gesture.SCROLL_DOWN
            self._reset_circle()
            return RecognitionResult(direction, 0.85)

        return None

    def _reset_circle(self):
        self._angle_accum = 0.0
        self._prev_angle = None
