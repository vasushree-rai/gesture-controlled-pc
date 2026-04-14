"""
src/hand_tracker.py
MediaPipe Hands wrapper — landmark detection & normalisation.
"""

import cv2
import mediapipe as mp
import logging
from dataclasses import dataclass, field
from typing import Optional, List

logger = logging.getLogger(__name__)

# MediaPipe landmark indices (named for readability)
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGER_TIPS = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP]
FINGER_MCP  = [THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP]


@dataclass
class TrackingResult:
    landmarks: Optional[List] = None          # raw mediapipe landmark list
    handedness: Optional[str] = None          # "Left" | "Right"
    raw_results: object = None                # full mediapipe result


class HandTracker:
    """
    Thin wrapper around MediaPipe Hands.
    Returns a TrackingResult for each frame.
    """

    def __init__(self, settings):
        self.settings = settings
        self._mp_hands = mp.solutions.hands
        self._mp_draw  = mp.solutions.drawing_utils
        self._mp_styles = mp.solutions.drawing_styles

        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=1,
            min_detection_confidence=settings.min_detection_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
        )
        logger.info("MediaPipe Hands initialised.")

    def process(self, bgr_frame) -> TrackingResult:
        """Convert frame, run detection, return result."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        raw = self._hands.process(rgb)
        rgb.flags.writeable = True

        if not raw.multi_hand_landmarks:
            return TrackingResult()

        landmarks = raw.multi_hand_landmarks[0].landmark

        handedness = None
        if raw.multi_handedness:
            handedness = raw.multi_handedness[0].classification[0].label

        return TrackingResult(
            landmarks=landmarks,
            handedness=handedness,
            raw_results=raw,
        )

    def draw_landmarks(self, frame, result: TrackingResult):
        """Draw skeleton overlay directly onto frame (in-place)."""
        if result.raw_results and result.raw_results.multi_hand_landmarks:
            for lm in result.raw_results.multi_hand_landmarks:
                self._mp_draw.draw_landmarks(
                    frame,
                    lm,
                    self._mp_hands.HAND_CONNECTIONS,
                    self._mp_styles.get_default_hand_landmarks_style(),
                    self._mp_styles.get_default_hand_connections_style(),
                )
        return frame

    def close(self):
        self._hands.close()

    # ── STATIC HELPERS ───────────────────────────────────────────────────

    @staticmethod
    def fingers_up(landmarks) -> List[bool]:
        """
        Return [thumb_up, index_up, middle_up, ring_up, pinky_up].
        Thumb uses x-axis comparison; others use y-axis.
        """
        if landmarks is None:
            return [False] * 5

        up = []

        # Thumb: tip x < ip x  (right hand mirrored)
        up.append(landmarks[THUMB_TIP].x < landmarks[THUMB_IP].x)

        # Other four: tip y < mcp y  (up = smaller y in image coords)
        for tip, mcp in [
            (INDEX_TIP,  INDEX_MCP),
            (MIDDLE_TIP, MIDDLE_MCP),
            (RING_TIP,   RING_MCP),
            (PINKY_TIP,  PINKY_MCP),
        ]:
            up.append(landmarks[tip].y < landmarks[mcp].y)

        return up

    @staticmethod
    def landmark_px(lm, w: int, h: int) -> tuple:
        """Convert normalised landmark to pixel coords."""
        return int(lm.x * w), int(lm.y * h)

    @staticmethod
    def distance_px(a, b, w: int, h: int) -> float:
        """Euclidean distance between two landmarks in pixels."""
        import math
        return math.hypot((a.x - b.x) * w, (a.y - b.y) * h)
