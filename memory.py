"""Persistent memory — lessons the robot learns across runs (survives restarts).

Distilled, reusable knowledge keyed by object name (e.g. "yellow banana"): what
handling worked, what failed and why. Recalled before planning so the brain
applies past experience; updated after each action's verified outcome. Stored as
JSON in memory/lessons.json so it persists between sessions.
"""

import os
import json
import time
import threading

from runlog import get_log

log = get_log("robot.memory")

MEM_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "memory", "lessons.json")


class Memory:
    def __init__(self, path=MEM_PATH):
        self.path = path
        self._lock = threading.Lock()
        self.data = {}          # {object_name: entry}
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                self.data = json.load(f)
            log.info("MEMORY loaded lessons for %d object(s)", len(self.data))
        except FileNotFoundError:
            self.data = {}
        except Exception as e:
            log.warning("MEMORY load failed (%s) — starting empty", e)
            self.data = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning("MEMORY save failed: %s", e)

    def _entry(self, name):
        return self.data.setdefault(name, {
            "object": name, "lessons": [], "best_how": None,
            "successes": 0, "failures": 0, "updated": None})

    @staticmethod
    def _now():
        return time.strftime("%Y-%m-%dT%H:%M:%S")

    def recall(self, object_names):
        """Return human-readable lesson lines for the given objects (most recent
        lesson per object, with how often it has worked/failed)."""
        out = []
        with self._lock:
            for name in object_names:
                e = self.data.get(name)
                if not e or not e.get("lessons"):
                    continue
                tip = e["lessons"][-1]
                stats = []
                if e.get("successes"):
                    stats.append(f"worked {e['successes']}x")
                if e.get("failures"):
                    stats.append(f"failed {e['failures']}x")
                suffix = f" ({', '.join(stats)})" if stats else ""
                out.append(f"{name}: {tip}{suffix}")
        return out

    def record_success(self, name, how=None):
        with self._lock:
            e = self._entry(name)
            e["successes"] += 1
            if how:
                e["best_how"] = how
            e["updated"] = self._now()
            self._save()

    def record_failure(self, name):
        with self._lock:
            e = self._entry(name)
            e["failures"] += 1
            e["updated"] = self._now()
            self._save()

    def add_lesson(self, name, lesson, how=None):
        if not lesson:
            return
        with self._lock:
            e = self._entry(name)
            if lesson not in e["lessons"]:
                e["lessons"].append(lesson)
                e["lessons"] = e["lessons"][-5:]    # keep the 5 most recent
            if how:
                e["best_how"] = how
            e["updated"] = self._now()
            self._save()
        log.info("MEMORY lesson for %s: %s", name, lesson)
