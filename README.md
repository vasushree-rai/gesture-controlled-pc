# AI Gesture-Controlled PC System

Real-time, touchless PC control via hand gestures — powered by **OpenCV** and **MediaPipe**.

---

## Quick Start

```bash
# 1. Clone / unzip the project
cd gesture_pc

# 2. Install dependencies
pip install -r requirements.txt

# 3. Test your camera
python utils/camera_check.py

# 4. Run the system
python main.py
```

Press **Q** in the camera window to quit.

---

## Gesture Reference

| Gesture | Action | How to do it |
|---|---|---|
| ✌️ Two fingers | Move cursor | Index + middle up, others down |
| 🤏 Pinch | Left click | Bring thumb tip close to index tip |
| ✋ Open palm | Play / Pause | All 5 fingers extended |
| 👍 Thumb up | Volume up | Only thumb extended, tip pointing up |
| 👎 Thumb down | Volume down | Only thumb extended, tip pointing down |
| ☝️ Index point | Brightness | Only index finger up; height = brightness % |
| ✊ Fist | Hold / Drag | All fingers curled |
| 🤞 Cross fingers | Screenshot | Index + middle up, tips close together |
| 🤘 Rock | Switch mode | Index + pinky up |
| 👌 Circle CW | Scroll up | Draw clockwise circle with index tip |
| 👌 Circle CCW | Scroll down | Draw counter-clockwise circle |
| ← Swipe left | Previous track | Open palm, swipe left |
| → Swipe right | Next track | Open palm, swipe right |

---

## CLI Options

```
python main.py [OPTIONS]

  --mode {full,mouse,media,presentation}   Operating mode (default: full)
  --camera INT                             Camera index (default: 0)
  --debug                                  Show landmark overlay
  --no-ui                                  Headless mode (no window)
  --sensitivity FLOAT                      Gesture sensitivity (default: 1.0)
```

### Modes

| Mode | Active gestures |
|---|---|
| `full` | All gestures |
| `mouse` | Cursor + click + drag only |
| `media` | Volume, swipe, pause only |
| `presentation` | Swipe (slide nav), pointer, pause |

### Hot-keys (in camera window)

| Key | Action |
|---|---|
| `Q` | Quit |
| `D` | Toggle debug overlay |
| `M` | Cycle operating mode |

---

## Project Structure

```
gesture_pc/
├── main.py                     Entry point
├── requirements.txt
├── README.md
│
├── src/
│   ├── gesture_engine.py       Main capture-process loop
│   ├── hand_tracker.py         MediaPipe wrapper + landmark helpers
│   ├── gesture_recognizer.py   Pure recognition — returns Gesture names
│   ├── action_dispatcher.py    Maps gestures → OS actions (pyautogui etc.)
│   └── ui_overlay.py           OpenCV HUD renderer
│
├── config/
│   └── settings.py             All tuning parameters in one place
│
├── utils/
│   ├── logger.py               Console + rotating file logging
│   ├── math_helpers.py         Geometry / interpolation utilities
│   └── camera_check.py         Standalone camera diagnostic tool
│
├── tests/
│   └── test_gesture_recognizer.py   pytest suite (no camera required)
│
├── assets/                     Icons, demo images
├── logs/                       Auto-created; gesture_system.log written here
└── docs/                       Extra documentation
```

---

## Tuning Guide

All thresholds live in `config/settings.py`:

| Setting | Default | Effect |
|---|---|---|
| `pinch_threshold_px` | 35 | Lower = needs tighter pinch to click |
| `debounce_frames` | 5 | Higher = less false triggers, more latency |
| `cursor_smooth_factor` | 0.15 | Lower = smoother but more laggy cursor |
| `sensitivity` | 1.0 | Multiplier applied to all distance thresholds |
| `click_cooldown_sec` | 0.5 | Prevents double-clicks |

---

## OS-Specific Notes

### Windows
Install `pycaw` for precise volume control:
```
pip install pycaw comtypes
```
Uncomment `pycaw` lines in `requirements.txt`.

### macOS
Volume uses `osascript` (built-in, no extras needed).
Brightness control may require accessibility permissions.

### Linux
Volume uses `amixer` (`sudo apt install alsa-utils`).
Brightness uses `screen-brightness-control` (may need `ddcutil`).

---

## Running Tests

```bash
pytest tests/ -v
```

Tests mock all heavy dependencies (OpenCV, MediaPipe, PyAutoGUI) so they run without a camera or display.

---

## Performance Tips

- Run at 640×480 (default) — higher resolutions add latency without gesture accuracy benefit.
- Use a plain, uncluttered background.
- Ensure good, even lighting on your hand.
- If FPS drops below ~20, reduce `min_detection_confidence` to 0.6 in `settings.py`.

---

## Future Roadmap

- [ ] Custom gesture trainer (record your own)
- [ ] Multi-hand support (two-hand gestures)
- [ ] Web dashboard (Flask + Socket.IO)
- [ ] IoT/MQTT bridge for smart home
- [ ] Voice + gesture hybrid mode
- [ ] Deep learning gesture model (LSTM on landmark sequences)
