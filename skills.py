"""Skill library + competence model (Phase 5 — procedural memory).

Tracks, per (action, object), how good the robot is at it: attempts, successes,
and the handling ("how") that worked. This is what lets the robot reason about
ITSELF — trust a mastered skill and spend less effort checking it, watch a shaky
or brand-new one closely, and re-apply handling it has learned works. Persisted
to memory/skills.json so competence accumulates across runs.

Distinct from memory.py: Memory stores WHAT objects are like and lessons from
failures (semantic/episodic); this stores WHAT THE ROBOT CAN DO and how well
(procedural).
"""

import os
import json
import time
import threading

from runlog import get_log

log = get_log("robot.skills")

SKILLS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "memory", "skills.json")

MASTERED_RATE = 0.8     # success rate to count a skill as mastered
MASTERED_MIN = 3        # ...over at least this many attempts
TRUST_RATE = 0.7        # rate at which we re-apply the learned "how"
TRUST_MIN = 2


class SkillLibrary:
    def __init__(self, path=SKILLS_PATH):
        self.path = path
        self._lock = threading.Lock()
        self.data = {}          # "action:object" -> entry
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                self.data = json.load(f)
            log.info("SKILLS loaded %d skill(s)", len(self.data))
        except FileNotFoundError:
            self.data = {}
        except Exception as e:
            log.warning("SKILLS load failed (%s) — starting empty", e)
            self.data = {}

    def _save(self):
        try:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning("SKILLS save failed: %s", e)

    @staticmethod
    def _key(action, obj):
        return f"{action}:{obj}"

    def _entry(self, action, obj):
        return self.data.setdefault(self._key(action, obj), {
            "action": action, "object": obj, "attempts": 0,
            "successes": 0, "best_how": None, "updated": None})

    def competence(self, action, obj):
        """Return (success_rate, attempts) for this skill (0.0, 0 if untried)."""
        with self._lock:
            e = self.data.get(self._key(action, obj))
            if not e or not e["attempts"]:
                return 0.0, 0
            return e["successes"] / e["attempts"], e["attempts"]

    def recommend_how(self, action, obj):
        """The handling that has reliably worked, if the skill is trusted."""
        with self._lock:
            e = self.data.get(self._key(action, obj))
            if not e or not e.get("best_how"):
                return None
            rate = e["successes"] / e["attempts"] if e["attempts"] else 0.0
            if e["successes"] >= TRUST_MIN and rate >= TRUST_RATE:
                return dict(e["best_how"])
        return None

    def record(self, action, obj, how, success):
        with self._lock:
            e = self._entry(action, obj)
            e["attempts"] += 1
            if success:
                e["successes"] += 1
                if how:
                    e["best_how"] = how
            e["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            self._save()

    def label(self, action, obj):
        rate, n = self.competence(action, obj)
        if n == 0:
            return "new"
        if rate >= MASTERED_RATE and n >= MASTERED_MIN:
            return "mastered"
        return "learning"

    def summary(self):
        """Human-readable competence report, most-practised first."""
        lines = []
        with self._lock:
            for e in sorted(self.data.values(), key=lambda x: -x["attempts"]):
                rate = e["successes"] / e["attempts"] if e["attempts"] else 0.0
                if rate >= MASTERED_RATE and e["attempts"] >= MASTERED_MIN:
                    tag = "mastered"
                elif e["attempts"]:
                    tag = "learning"
                else:
                    tag = "new"
                lines.append(f"{e['action']} {e['object']} — {tag} "
                             f"({e['successes']}/{e['attempts']})")
        return lines
