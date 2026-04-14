"""
AI Gesture-Controlled PC System
Entry point — run this file to start the system.

Usage:
    python main.py                  # Default mode
    python main.py --mode mouse     # Mouse-only mode
    python main.py --mode media     # Media-control mode
    python main.py --debug          # Show landmark overlay
    python main.py --no-ui          # Headless (no OpenCV window)
"""

import argparse
import sys
import logging
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from src.gesture_engine import GestureEngine
from config.settings import Settings
from utils.logger import setup_logger


def parse_args():
    parser = argparse.ArgumentParser(
        description="AI Gesture-Controlled PC System"
    )
    parser.add_argument(
        "--mode",
        choices=["mouse", "media", "presentation", "full"],
        default="full",
        help="Operating mode (default: full)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera index (default: 0)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show landmark overlay and debug info",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Run headless (no OpenCV display window)",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        default=1.0,
        help="Gesture sensitivity multiplier (default: 1.0)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    logger = setup_logger(log_level)
    logger.info("=" * 50)
    logger.info("  AI Gesture-Controlled PC System  ")
    logger.info("=" * 50)
    logger.info(f"Mode       : {args.mode}")
    logger.info(f"Camera     : {args.camera}")
    logger.info(f"Debug      : {args.debug}")
    logger.info(f"Sensitivity: {args.sensitivity}")
    logger.info("Press  Q  in the camera window to quit.")
    logger.info("=" * 50)

    # Load settings
    settings = Settings(
        camera_index=args.camera,
        mode=args.mode,
        debug=args.debug,
        show_ui=not args.no_ui,
        sensitivity=args.sensitivity,
    )

    # Boot the engine
    engine = GestureEngine(settings)
    try:
        engine.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user — shutting down.")
    finally:
        engine.cleanup()
        logger.info("Goodbye.")


if __name__ == "__main__":
    main()
