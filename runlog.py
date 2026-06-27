"""Shared debug log for diagnosing failed runs after the fact.

Every run APPENDS to logs/robot_debug.log with a NEW SESSION marker, so the
full history of what the mic heard, what the brain planned (or why it failed,
with traceback), and what the robot executed is always on disk. print() is for
the user; this log is for debugging.
"""

import logging
import os

LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "logs", "robot_debug.log")


def get_log(name="robot"):
    root = logging.getLogger("robot")
    if not root.handlers:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"))
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        root.propagate = False
        root.info("=" * 64)
        root.info("NEW SESSION (pid %d)", os.getpid())
    return logging.getLogger(name)
