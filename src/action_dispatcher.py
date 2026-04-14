"""
src/action_dispatcher.py
Maps recognised gestures → OS-level system actions.
All pyautogui / system calls live here.
"""

import time
import logging
import platform
import numpy as np
import pyautogui
from collections import deque
from typing import Optional

from src.gesture_recognizer import Gesture, RecognitionResult
from src.hand_tracker import HandTracker, INDEX_TIP, WRIST
from config.settings import Settings

logger = logging.getLogger(__name__)

# Disable pyautogui fail-safe for smoother control (re-enable if needed)
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0  # remove inter-call delay

SYSTEM = platform.system()  # "Windows" | "Darwin" | "Linux"


class ActionDispatcher:
    """
    Stateful dispatcher with debouncing, smoothing, and mode gating.
    """

    DEBOUNCE_FRAMES = 5       # gesture must persist N frames before firing
    CURSOR_SMOOTH   = 0.15    # EWMA weight for cursor smoothing (0=frozen, 1=raw)
    SCROLL_AMOUNT   = 5       # lines per scroll gesture
    VOLUME_STEP     = 5       # % per thumb gesture
    BRIGHTNESS_STEP = 5       # % per brightness gesture
    CLICK_COOLDOWN  = 0.5     # seconds between clicks

    def __init__(self, settings: Settings):
        self.settings = settings
        self._mode = settings.mode

        # Debounce buffer
        self._gesture_buf: deque = deque(maxlen=self.DEBOUNCE_FRAMES)

        # Cursor smoothing state
        self._smooth_x: float = 0.0
        self._smooth_y: float = 0.0

        # Cooldowns
        self._last_click  = 0.0
        self._last_action = 0.0
        self._last_scroll = 0.0
        self._last_volume = 0.0
        self._last_swipe  = 0.0

        # Status display
        self._status_text = "Ready"
        self._status_time = time.time()

        self._screen_w, self._screen_h = pyautogui.size()
        logger.info(f"Screen: {self._screen_w}×{self._screen_h}")
        logger.info(f"Dispatcher ready. Mode: {self._mode}")

    # ── PUBLIC API ───────────────────────────────────────────────────────

    def dispatch(self, result: RecognitionResult, landmarks, w: int, h: int):
        """Call once per frame with the recognised gesture result."""
        if result is None:
            self._gesture_buf.clear()
            return

        # Debounce: only act once gesture is stable for N frames
        self._gesture_buf.append(result.gesture)
        if len(self._gesture_buf) < self.DEBOUNCE_FRAMES:
            return
        if not all(g == result.gesture for g in self._gesture_buf):
            return

        gesture = result.gesture

        # Mode gating
        if self._mode == "mouse" and gesture not in (
            Gesture.TWO_FINGER, Gesture.PINCH, Gesture.FIST, Gesture.NONE
        ):
            return
        if self._mode == "media" and gesture not in (
            Gesture.THUMB_UP, Gesture.THUMB_DOWN, Gesture.SWIPE_LEFT,
            Gesture.SWIPE_RIGHT, Gesture.OPEN_PALM, Gesture.NONE
        ):
            return

        # Route to handler
        match gesture:
            case Gesture.TWO_FINGER:
                self._handle_cursor(landmarks, w, h)
            case Gesture.PINCH:
                self._handle_click()
            case Gesture.OPEN_PALM:
                self._handle_pause()
            case Gesture.THUMB_UP:
                self._handle_volume(+self.VOLUME_STEP)
            case Gesture.THUMB_DOWN:
                self._handle_volume(-self.VOLUME_STEP)
            case Gesture.INDEX_POINT:
                self._handle_brightness(landmarks, h)
            case Gesture.FIST:
                pass  # drag handled externally if needed
            case Gesture.SWIPE_LEFT:
                self._handle_swipe("prev")
            case Gesture.SWIPE_RIGHT:
                self._handle_swipe("next")
            case Gesture.SCROLL_UP:
                self._handle_scroll(+self.SCROLL_AMOUNT)
            case Gesture.SCROLL_DOWN:
                self._handle_scroll(-self.SCROLL_AMOUNT)
            case Gesture.CROSS_FINGERS:
                self._handle_screenshot()
            case Gesture.ROCK:
                self._cycle_mode()

    def get_status(self) -> str:
        """Return latest action status string for UI overlay."""
        age = time.time() - self._status_time
        if age > 3.0:
            return ""
        return self._status_text

    def set_mode(self, mode: str):
        self._mode = mode
        logger.info(f"Mode → {mode}")

    # ── ACTION HANDLERS ──────────────────────────────────────────────────

    def _handle_cursor(self, landmarks, w: int, h: int):
        ix, iy = HandTracker.landmark_px(landmarks[INDEX_TIP], w, h)

        # Map finger position (inner 80% of frame) to full screen
        sx = np.interp(ix, [int(w * 0.1), int(w * 0.9)], [0, self._screen_w])
        sy = np.interp(iy, [int(h * 0.1), int(h * 0.9)], [0, self._screen_h])

        # EWMA smoothing
        self._smooth_x += self.CURSOR_SMOOTH * (sx - self._smooth_x)
        self._smooth_y += self.CURSOR_SMOOTH * (sy - self._smooth_y)

        pyautogui.moveTo(
            int(self._smooth_x),
            int(self._smooth_y),
            duration=0,
            _pause=False,
        )

    def _handle_click(self):
        now = time.time()
        if now - self._last_click < self.CLICK_COOLDOWN:
            return
        self._last_click = now
        pyautogui.click(_pause=False)
        self._set_status("Left click")
        logger.debug("Click fired.")

    def _handle_pause(self):
        now = time.time()
        if now - self._last_action < 1.0:
            return
        self._last_action = now
        pyautogui.press("space")
        self._set_status("Play / Pause")
        logger.debug("Space (pause) fired.")

    def _handle_volume(self, delta: int):
        now = time.time()
        if now - self._last_volume < 0.3:
            return
        self._last_volume = now

        if SYSTEM == "Windows":
            self._volume_windows(delta)
        elif SYSTEM == "Darwin":
            self._volume_mac(delta)
        else:
            self._volume_linux(delta)

        direction = "up" if delta > 0 else "down"
        self._set_status(f"Volume {direction}")
        logger.debug(f"Volume {direction} ({delta}%)")

    def _volume_windows(self, delta: int):
        try:
            from ctypes import cast, POINTER
            from comtypes import CLSCTX_ALL
            from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

            devices = AudioUtilities.GetSpeakers()
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = cast(interface, POINTER(IAudioEndpointVolume))
            current = volume.GetMasterVolumeLevelScalar()
            new_vol = max(0.0, min(1.0, current + delta / 100.0))
            volume.SetMasterVolumeLevelScalar(new_vol, None)
        except ImportError:
            # Fallback: use keyboard
            key = "volumeup" if delta > 0 else "volumedown"
            for _ in range(abs(delta) // 2):
                pyautogui.press(key)

    def _volume_mac(self, delta: int):
        import subprocess
        cmd = "output volume" if delta > 0 else "output volume"
        # Get current volume then adjust
        result = subprocess.run(
            ["osascript", "-e", "output volume of (get volume settings)"],
            capture_output=True, text=True
        )
        try:
            current = int(result.stdout.strip())
            new_vol = max(0, min(100, current + delta))
            subprocess.run(["osascript", "-e", f"set volume output volume {new_vol}"])
        except ValueError:
            pass

    def _volume_linux(self, delta: int):
        import subprocess
        direction = "+" if delta > 0 else "-"
        subprocess.run(
            ["amixer", "-q", "sset", "Master", f"{abs(delta)}%{direction}"],
            capture_output=True,
        )

    def _handle_brightness(self, landmarks, h: int):
        now = time.time()
        if now - self._last_action < 0.2:
            return
        self._last_action = now

        try:
            import screen_brightness_control as sbc
            # Map index tip y to brightness (top=100%, bottom=0%)
            tip_y = landmarks[INDEX_TIP].y
            brightness = int(np.interp(tip_y, [0.1, 0.9], [100, 0]))
            sbc.set_brightness(brightness)
            self._set_status(f"Brightness {brightness}%")
        except Exception as e:
            logger.warning(f"Brightness control unavailable: {e}")

    def _handle_swipe(self, direction: str):
        now = time.time()
        if now - self._last_swipe < 1.0:
            return
        self._last_swipe = now

        if direction == "prev":
            pyautogui.press("prevtrack")
            self._set_status("Previous track")
        else:
            pyautogui.press("nexttrack")
            self._set_status("Next track")
        logger.debug(f"Media: {direction}")

    def _handle_scroll(self, amount: int):
        now = time.time()
        if now - self._last_scroll < 0.3:
            return
        self._last_scroll = now
        pyautogui.scroll(amount, _pause=False)
        direction = "up" if amount > 0 else "down"
        self._set_status(f"Scroll {direction}")

    def _handle_screenshot(self):
        now = time.time()
        if now - self._last_action < 2.0:
            return
        self._last_action = now

        from pathlib import Path
        import datetime
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = Path("screenshots") / f"gesture_capture_{ts}.png"
        path.parent.mkdir(exist_ok=True)
        img = pyautogui.screenshot()
        img.save(str(path))
        self._set_status(f"Screenshot saved")
        logger.info(f"Screenshot → {path}")

    def _cycle_mode(self):
        modes = ["full", "mouse", "media", "presentation"]
        idx = (modes.index(self._mode) + 1) % len(modes)
        self._mode = modes[idx]
        self._set_status(f"Mode: {self._mode}")
        logger.info(f"Mode cycled to {self._mode}")

    def _set_status(self, text: str):
        self._status_text = text
        self._status_time = time.time()
