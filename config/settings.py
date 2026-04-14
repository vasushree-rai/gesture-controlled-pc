"""
config/settings.py
Central configuration — modify here or pass values from CLI args.
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class Settings:
    # ── Camera ────────────────────────────────────────────────────────────
    camera_index: int   = 0
    frame_width:  int   = 640
    frame_height: int   = 480
    target_fps:   int   = 30

    # ── MediaPipe ─────────────────────────────────────────────────────────
    min_detection_confidence: float = 0.75
    min_tracking_confidence:  float = 0.70

    # ── System behaviour ──────────────────────────────────────────────────
    mode:        str   = "full"     # full | mouse | media | presentation
    sensitivity: float = 1.0        # scales gesture thresholds
    show_ui:     bool  = True        # show OpenCV window
    debug:       bool  = False       # extra landmark/debug overlay

    # ── Gesture thresholds (override here if needed) ──────────────────────
    pinch_threshold_px:    int   = 35
    debounce_frames:       int   = 5
    cursor_smooth_factor:  float = 0.15   # EWMA weight (0=frozen, 1=raw)
    click_cooldown_sec:    float = 0.5
    scroll_amount:         int   = 5      # lines per scroll event
    volume_step_pct:       int   = 5
    brightness_step_pct:   int   = 5
    swipe_cooldown_sec:    float = 1.0

    # ── UI colours (BGR tuples) ───────────────────────────────────────────
    colour_primary:   Tuple = (221, 119, 127)   # soft purple
    colour_accent:    Tuple = (50,  205,  50)   # green
    colour_warning:   Tuple = (0,  159, 239)    # amber

    # ── Paths ─────────────────────────────────────────────────────────────
    log_dir:        str = "logs"
    screenshot_dir: str = "~/Desktop"
