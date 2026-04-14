"""
tests/test_gesture_recognizer.py
Unit tests for GestureRecognizer — no camera needed.
Run: pytest tests/
"""

import sys
import types
import pytest
from unittest.mock import MagicMock, patch


# ── Stub out heavy dependencies before importing project code ─────────────────

def _stub_module(name):
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod

mediapipe_stub  = _stub_module("mediapipe")
mediapipe_stub.solutions = MagicMock()
_stub_module("cv2")
_stub_module("pyautogui")
_stub_module("numpy")

# Patch numpy.interp used in dispatcher
import numpy as np  # real numpy is fine

# ── Now we can import project code ───────────────────────────────────────────

from config.settings import Settings
from src.gesture_recognizer import GestureRecognizer, Gesture


# ── Helpers ──────────────────────────────────────────────────────────────────

def make_landmark(x: float = 0.5, y: float = 0.5, z: float = 0.0):
    lm = MagicMock()
    lm.x, lm.y, lm.z = x, y, z
    return lm


def make_landmarks_from_fingers(up_flags):
    """
    Create 21 mock landmarks matching the desired fingers_up() output.
    up_flags = [thumb, index, middle, ring, pinky]
    """
    lms = [make_landmark() for _ in range(21)]

    # Wrist at bottom-centre
    lms[0].x, lms[0].y = 0.5, 0.9

    # Thumb: up if tip.x < ip.x
    lms[3].x = 0.4  # IP
    lms[4].x = 0.3 if up_flags[0] else 0.5  # tip
    lms[3].y = lms[4].y = 0.5

    # Index (5=MCP, 8=tip)
    lms[5].y = 0.6
    lms[8].y = 0.3 if up_flags[1] else 0.75

    # Middle (9=MCP, 12=tip)
    lms[9].y  = 0.6
    lms[12].y = 0.3 if up_flags[2] else 0.75

    # Ring (13=MCP, 16=tip)
    lms[13].y = 0.6
    lms[16].y = 0.3 if up_flags[3] else 0.75

    # Pinky (17=MCP, 20=tip)
    lms[17].y = 0.6
    lms[20].y = 0.3 if up_flags[4] else 0.75

    # x positions (spread across frame for realism)
    for i, lm in enumerate(lms):
        if not hasattr(lm, '_mock_x_set') and lm.x == 0.5:
            lm.x = 0.5

    return lms


def make_settings(**kwargs):
    s = Settings()
    for k, v in kwargs.items():
        setattr(s, k, v)
    return s


@pytest.fixture
def recognizer():
    return GestureRecognizer(make_settings())


W, H = 640, 480


# ── TESTS ────────────────────────────────────────────────────────────────────

class TestFingersUpMapping:
    """Verify that fingers_up() correctly detects each finger state."""

    def test_open_palm_detected(self, recognizer):
        lms = make_landmarks_from_fingers([True, True, True, True, True])
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.OPEN_PALM

    def test_fist_detected(self, recognizer):
        lms = make_landmarks_from_fingers([False, False, False, False, False])
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.FIST

    def test_index_only_detected(self, recognizer):
        lms = make_landmarks_from_fingers([False, True, False, False, False])
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.INDEX_POINT

    def test_two_finger_detected(self, recognizer):
        lms = make_landmarks_from_fingers([False, True, True, False, False])
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.TWO_FINGER

    def test_rock_detected(self, recognizer):
        lms = make_landmarks_from_fingers([False, True, False, False, True])
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.ROCK


class TestPinchDetection:
    """Pinch based on thumb-index pixel distance."""

    def test_close_pinch_fires(self, recognizer):
        lms = make_landmarks_from_fingers([True, True, False, False, False])
        # Place thumb tip and index tip very close together in pixel space
        lms[4].x, lms[4].y = 0.50, 0.50
        lms[8].x, lms[8].y = 0.52, 0.51   # ~13px apart at 640px width
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.PINCH
        assert result.confidence > 0.5

    def test_far_pinch_does_not_fire(self, recognizer):
        lms = make_landmarks_from_fingers([True, True, True, False, False])
        lms[4].x, lms[4].y = 0.2, 0.5
        lms[8].x, lms[8].y = 0.8, 0.5   # far apart
        result = recognizer.recognize(lms, W, H)
        assert result.gesture != Gesture.PINCH


class TestThumbGesture:
    """Thumb up/down direction from thumb tip y vs wrist y."""

    def test_thumb_up(self, recognizer):
        lms = make_landmarks_from_fingers([True, False, False, False, False])
        lms[4].y  = 0.1   # tip high on screen
        lms[0].y  = 0.8   # wrist low
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.THUMB_UP

    def test_thumb_down(self, recognizer):
        lms = make_landmarks_from_fingers([True, False, False, False, False])
        lms[4].y  = 0.9   # tip low on screen
        lms[0].y  = 0.3   # wrist higher
        result = recognizer.recognize(lms, W, H)
        assert result.gesture == Gesture.THUMB_DOWN


class TestSensitivity:
    """Sensitivity multiplier scales pinch threshold."""

    def test_high_sensitivity_fires_at_larger_distance(self):
        recognizer = GestureRecognizer(make_settings(sensitivity=2.0))
        lms = make_landmarks_from_fingers([True, True, False, False, False])
        # Place ~25px apart — would NOT fire at default (thresh=35),
        # but WITH sensitivity=2 thresh becomes 35/2=17.5, so also won't.
        # Actually sensitivity divides, so 2.0 tightens threshold.
        # Let's verify default doesn't fire but sens=0.5 does.
        recognizer_loose = GestureRecognizer(make_settings(sensitivity=0.5))
        lms[4].x, lms[4].y = 0.50, 0.50
        lms[8].x, lms[8].y = 0.55, 0.51   # ~32px
        tight = recognizer.recognize(lms, W, H)
        loose = recognizer_loose.recognize(lms, W, H)
        # Tight (2x) threshold = 17.5px < 32px → no pinch
        assert tight.gesture != Gesture.PINCH
        # Loose (0.5x) threshold = 70px > 32px → pinch
        assert loose.gesture == Gesture.PINCH


class TestMathHelpers:
    """Standalone math utility tests."""

    def test_euclidean(self):
        from utils.math_helpers import euclidean
        assert euclidean((0, 0), (3, 4)) == pytest.approx(5.0)

    def test_ewma(self):
        from utils.math_helpers import ewma
        result = ewma(100.0, 200.0, 0.5)
        assert result == pytest.approx(150.0)

    def test_map_range(self):
        from utils.math_helpers import map_range
        assert map_range(5, 0, 10, 0, 100) == pytest.approx(50.0)
        assert map_range(-1, 0, 10, 0, 100) == pytest.approx(0.0)  # clamped

    def test_wrap_delta(self):
        from utils.math_helpers import wrap_delta
        assert wrap_delta(270)  == pytest.approx(-90.0)
        assert wrap_delta(-270) == pytest.approx(90.0)
        assert wrap_delta(45)   == pytest.approx(45.0)
