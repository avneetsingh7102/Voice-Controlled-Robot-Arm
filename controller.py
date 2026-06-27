"""
Control interface for the robot arm.

The LLM (GroqBrain) returns HIGH-LEVEL actions (pick / place_on / place_at).
GroqController expands each action into precise, reachable waypoint motions IN
CODE using live object positions + sizes. The LLM thinks; code moves.
"""

import os
import math
import time
import logging
import threading
import collections
import pybullet as p
from groq_brain import GroqBrain
from memory import Memory
from skills import SkillLibrary
from runlog import get_log

log = get_log("robot.controller")

CLEARANCE = 0.012        # gap so a placed object rests just on top
APPROACH_GAP = 0.08      # how far above an object/target the arm hovers


class BaseController:
    def start(self, scene=None, robot=None, perception=None):
        self.scene = scene
        self.robot = robot
        self.perception = perception
        self.scene_objects = scene.objects if scene is not None else None
        self.surface_z = getattr(scene, 'surface_z', 0.0) if scene else 0.0
        self.zones = getattr(scene, 'zones', []) if scene else []

    def get_command(self, current_pos=None):
        return None, None

    def stop(self):
        pass


class NeutralController(BaseController):
    def get_command(self, current_pos=None):
        return None, None


class GroqController(BaseController):
    def __init__(self, api_key=None):
        self.brain = GroqBrain(api_key=api_key)
        self.action_queue = collections.deque()
        self.queue = collections.deque()
        self.current_step = None
        self.arrival_threshold = 0.06
        self.careful_arrival = 0.025   # tighter when placing softly
        self.step_timeout = 4.0
        self.careful_timeout = 10.0    # slow descents legitimately take longer
        self._step_start = None
        self._settle_left = 0
        self.last_careful = False
        self.last_grip_force = 100     # squeeze strength for the current step
        self.actions = []
        self.scene = None
        self.robot = None
        self.perception = None
        self.surface_z = 0.0
        self.zones = []
        self.memory = {}   # original layout {id: [x, y]} for "put it back"
        # ---- closed loop (Phase 1) ----
        # After each high-level action's motions finish, the robot OBSERVES the
        # real result, VERIFIES success, and RETRIES (re-observing first) instead
        # of blindly continuing. A hard failure is recorded so the brain sees it
        # next time it plans.
        self.current_action = None      # action currently being executed
        self.max_attempts = 3           # default retry budget (meta-cognition tunes it)
        self._budget = 3                # retry budget for the CURRENT action
        self.place_tolerance = 0.13     # how far a placed object may end up (m)
        self._last_release = None       # {'object', 'offset'} from last release
        # Footprint measured while an object RESTS (axis-aligned). A held object is
        # tilted in the gripper, so its live AABB reads too wide — caching the
        # at-rest value keeps the stack-stability check honest for equal-size items.
        self._fp_cache = {}
        # ---- persistent memory (Phase 3) ----
        # Lessons learned across runs: recalled before planning, updated after
        # each verified outcome, reflected-on after a give-up. (Distinct from
        # self.memory above, which is just the original layout for "put it back".)
        self.knowledge = Memory()
        # ---- skill library + meta-cognition (Phase 5) ----
        # Per-(action,object) competence: lets the robot decide how much
        # attention/retry effort to spend, and re-apply handling it knows works.
        self.skills = SkillLibrary()
        # Optional Painter (set by the painter scenario) — enables 'paint' actions.
        self.painter = None
        # ---- TASK vs JOB (goal-oriented loop) ----
        # The brain classifies each command:
        #   • TASK = a finite, direct order — planned once, executed, DONE (no
        #     re-checking the world; "drop the hammer" is complete when it falls).
        #   • JOB  = an open-ended objective — after each batch the robot OBSERVES,
        #     JUDGES whether the result holds, and if not RE-PLANS and tries again,
        #     fixing its own mistakes, until the job is finished.
        # Only JOBS run the loop. Hard guards stop a job cheaply so it never spins
        # and burns tokens:
        #   • goal_max_rounds   : never plan more than this many times for one job
        #   • goal_max_stall    : stop if nothing improves for this many rounds
        #   • goal_max_seconds  : wall-clock cap for one job
        self.goal = None                # active JOB text (None = no job running)
        self.goal_round = 0             # planning rounds spent on this job
        self.goal_max_rounds = 8        # HARD cap on plan calls per job (token guard)
        self.goal_max_stall = 2         # stop after this many no-progress rounds
        self.goal_max_seconds = 600     # HARD wall-clock cap per job (time only — tokens
                                        # stay bounded by goal_max_rounds regardless)
        self._goal_stall = 0            # consecutive rounds with no progress
        self._goal_best = -1.0          # best progress score seen so far
        self._goal_sig = None           # world signature from the previous round
        self._goal_deadline = None      # time.time() limit for the active job
        self._busy = False              # a plan/judge thread is currently working
        # Set GOAL_LOOP=0 to disable jobs entirely (everything becomes one-shot).
        self._goal_enabled = os.environ.get("GOAL_LOOP", "1") != "0"

    def start(self, scene=None, robot=None, perception=None):
        super().start(scene, robot, perception)
        # Remember the ORIGINAL layout so we can put things back later.
        self.memory = {o['id']: [o['position'][0], o['position'][1]]
                       for o in (scene.objects if scene else [])}
        print("\n🤖 Groq Controller Ready.")
        print("Type a command (e.g., 'sort the objects into their zones'), "
              "'skills', or 'exit'.")
        self.report_skills()

    def report_skills(self):
        """Show what the robot has learned to do (accumulated across runs)."""
        lines = self.skills.summary()
        if lines:
            print("🧭 Skills so far:")
            for l in lines:
                print(f"      • {l}")
        else:
            print("🧭 No skills yet — I'll learn as I go.")

    # ---- helpers ----
    def _all_ids(self):
        return [o['id'] for o in self.scene.objects] if self.scene else []

    def _obj(self, oid):
        if self.scene:
            for o in self.scene.objects:
                if o['id'] == oid:
                    return o
        return None

    def _name(self, oid):
        o = self._obj(oid)
        return f"{o['color']} {o['shape']}" if o else f"object {oid}"

    def _held_description(self):
        if self.robot is not None and self.robot.grasped_object is not None:
            oid = self.robot.grasped_object
            return f"id {oid} ({self._name(oid)})"
        return None

    def _nearest_object(self, x, y, exclude=None, max_xy=0.12):
        base, best = None, 1e9
        for o in self.scene.objects:
            if o['id'] == exclude:
                continue
            d = ((o['position'][0] - x) ** 2 + (o['position'][1] - y) ** 2) ** 0.5
            if d < best:
                best, base = d, o
        return base if (base is not None and best <= max_xy) else None

    def _nearest_zone(self, x, y, max_d=0.18):
        best, bz = 1e9, None
        for z in self.zones:
            d = ((z['position'][0] - x) ** 2 + (z['position'][1] - y) ** 2) ** 0.5
            if d < best:
                best, bz = d, z
        return bz if (bz is not None and best <= max_d) else None

    def _count_in_zone(self, zx, zy, exclude=None, radius=0.11):
        return sum(1 for o in self.scene.objects
                   if o['id'] != exclude
                   and ((o['position'][0] - zx) ** 2 + (o['position'][1] - zy) ** 2) ** 0.5 < radius)

    def _footprint(self, oid):
        """Half the object's xy width (its real footprint) from the live AABB."""
        try:
            lo, hi = p.getAABB(oid)
            return max(hi[0] - lo[0], hi[1] - lo[1]) / 2.0
        except Exception:
            o = self._obj(oid)
            return o['size'] if o else 0.03

    def _rest_footprint(self, oid):
        """Footprint measured while the object is at REST (axis-aligned). For an
        object held in the gripper the live AABB is tilted and reads too wide, so
        we return its last at-rest measurement instead — this is what makes the
        stack-stability check fair between two equal-size blocks."""
        held = self.robot.grasped_object if self.robot else None
        if oid != held:
            fp = self._footprint(oid)        # at rest now → reliable; cache it
            self._fp_cache[oid] = fp
            return fp
        if oid in self._fp_cache:            # held → use the resting value
            return self._fp_cache[oid]
        o = self._obj(oid)                   # never measured at rest → best guess
        return o['size'] if o else self._footprint(oid)

    def _find_clear_spot(self, cx, cy, held_id):
        """Awareness: pick a spot near (cx, cy) that is CLEAR of the objects already
        there, spaced by real footprints — so the arm never drops onto or collides
        with an existing object. Searches outward in rings until it finds room."""
        held_r = self._footprint(held_id)
        others = [(o['id'], o['position'][0], o['position'][1])
                  for o in self.scene.objects if o['id'] != held_id]

        def clear(px, py):
            for oid, ox, oy in others:
                gap = held_r + self._footprint(oid) + 0.02
                if ((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < gap:
                    return False
            return True

        if clear(cx, cy):
            return cx, cy
        for radius in (0.08, 0.12, 0.16, 0.20):
            for k in range(8):
                a = k * math.pi / 4.0
                px = min(max(cx + radius * math.cos(a), 0.26), 0.69)
                py = min(max(cy + radius * math.sin(a), -0.39), 0.39)
                if clear(px, py):
                    return round(px, 3), round(py, 3)
        return cx, cy   # nowhere clear — fall back to the target

    def _zone_slot(self, zone, held_id):
        """Next free slot for laying a block SIDE BY SIDE inside a bucket — a tidy
        grid within the bucket's footprint, so many blocks sort cleanly without
        stacking. If the bucket is full, fall back to a clear spot beside it."""
        zx, zy = zone['position'][0], zone['position'][1]
        zh = zone.get('half', 0.085)
        r = self._rest_footprint(held_id)
        step = max(2 * r + 0.006, 0.05)                 # centre-to-centre spacing
        # how many slots fit per side inside the usable area (leave the block's
        # own radius as margin so it lands fully inside the bucket)
        usable = max(zh - r, 0.0)
        n = int(usable / (step / 2)) if step else 0     # slots span -n..+n in halves
        coords = []
        c = -usable
        while c <= usable + 1e-9:
            coords.append(round(c, 3))
            c += step
        if not coords:
            coords = [0.0]
        occupied = [(o['position'][0], o['position'][1])
                    for o in self.scene.objects if o['id'] != held_id]

        def free(px, py):
            for ox, oy in occupied:
                if ((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < step - 0.005:
                    return False
            return True

        # Fill row by row (nearest-to-robot first looks natural).
        for dx in coords:
            for dy in coords:
                px, py = round(zx + dx, 3), round(zy + dy, 3)
                if free(px, py):
                    return px, py
        # Bucket full — set it down clear of everything near the bucket.
        return self._find_clear_spot(zx, zy, held_id)

    @staticmethod
    def _clamp(p):
        return [min(max(p[0], 0.25), 0.70),
                min(max(p[1], -0.40), 0.40),
                min(max(p[2], 0.02), 0.78)]

    def _transit_z(self, carried_size=0.0):
        """A safe height for LATERAL travel: clears the tallest object on the
        table plus whatever the arm is carrying (which hangs below the gripper),
        with margin. The arm rises to this height before moving sideways and only
        descends straight down onto a target — so it never sweeps through things."""
        tallest = 0.20
        for o in (self.scene.objects if self.scene else []):
            tallest = max(tallest, o['position'][2] + o.get('size', 0.03))
        return round(min(0.74, max(0.42, tallest + carried_size + 0.12)), 3)

    @staticmethod
    def _mk(pos, grip, oid, desc, careful=False, settle=0, grip_force=100,
            until_contact=False, hold_here=False, paint_from=None, paint_color=None):
        # until_contact: descend only until the carried object touches down.
        # hold_here:     freeze at the position actually reached (set at runtime).
        # paint_from/_color: lay a brush stroke from paint_from to this pos on arrival.
        return {'pos': pos, 'grip': grip, 'object_id': oid, 'description': desc,
                'careful': careful, 'settle': settle, 'grip_force': grip_force,
                'until_contact': until_contact, 'hold_here': hold_here,
                'paint_from': paint_from, 'paint_color': paint_color}

    # ---- constraints ("how" the LLM decided to handle this) ----
    _GRIP_FORCE = {'gentle': 40, 'normal': 100, 'firm': 200}

    def _grip_force(self, grip):
        return self._GRIP_FORCE.get((grip or 'normal').lower(), 100)

    @staticmethod
    def _announce_how(how):
        """Surface the LLM's handling decision + its reasoning, so the dynamic
        'how' is visible instead of buried in hard-coded rules."""
        if not how:
            return
        bits = []
        if how.get('grip'):
            bits.append(f"{how['grip']} grip")
        if how.get('careful') is True:
            bits.append("careful")
        elif how.get('careful') is False:
            bits.append("normal speed")
        if how.get('can_stack') is False:
            bits.append("don't stack")
        summary = ", ".join(bits) if bits else "default handling"
        reason = how.get('reason')
        line = f"   🧠 how: {summary}" + (f' — "{reason}"' if reason else "")
        print(line)
        log.info("HOW %s", {k: how[k] for k in how if k != 'reason'})

    # ---- planning ----
    def _adopt_identities(self, seen):
        """Let what the robot SAW define what each object IS for the rest of the
        pipeline (names, the 'rolls' safety net). Position/size stay from physics
        so grasping is unaffected; only the learned identity is adopted."""
        if not self.scene:
            return
        by_id = {o['id']: o for o in seen}
        for obj in self.scene.objects:
            v = by_id.get(obj['id'])
            if v and v.get('seen_by') == 'vision':
                obj['color'] = v['color']
                obj['shape'] = v['shape']
                obj['flat_top'] = v['flat_top']
                obj['rolls'] = v['rolls']

    def submit_command(self, text):
        # Reset job bookkeeping; whether this becomes a JOB is decided AFTER the
        # brain classifies the command (intent) in the plan thread below.
        self.goal = None
        self.goal_round = 1
        self._goal_stall = 0
        self._goal_best = -1.0
        self._goal_sig = None
        self._goal_deadline = None

        held = self._held_description()
        suffix = f"  (holding {held})" if held else ""
        print(f"🧠 Planning: {text}...{suffix}")
        log.info("SUBMIT: %r (holding=%s)", text, held)

        # Capture the camera HERE (main thread — pybullet is single-threaded).
        # The slow parts (VLM identification + LLM planning) run in the thread
        # below so the GUI never freezes.
        captured = None
        if self.perception is not None:
            try:
                captured = self.perception.capture()
            except Exception as e:
                print(f"   (camera capture error: {e}; using ground truth)")
        ground = self.scene.sync_positions() if self.scene else (self.scene_objects or [])

        self._busy = True

        def _plan_thread():
            try:
                objs = ground
                if captured is not None:
                    try:
                        seen = self.perception.identify(*captured)
                        if seen:
                            by_vision = sum(1 for o in seen if o.get('seen_by') == 'vision')
                            desc = ", ".join(f"{o['color']} {o['shape']}" for o in seen)
                            tag = f" ({by_vision} by sight)" if by_vision else ""
                            print(f"👁️  Camera sees {len(seen)} object(s){tag}: {desc}")
                            self._adopt_identities(seen)
                            objs = seen
                    except Exception as e:
                        print(f"   (perception error: {e}; using ground truth)")
                self._plan_and_queue(text, objs, held)
                # TASK vs JOB: only a JOB keeps working until the result holds.
                intent = getattr(self.brain, 'last_intent', 'task')
                if self._goal_enabled and intent == 'job':
                    self.goal = text
                    self._goal_deadline = time.time() + self.goal_max_seconds
                    print(f"🧩 JOB accepted: \"{text}\" — I'll keep at it until it's "
                          f"done (max {self.goal_max_rounds} rounds / "
                          f"{self.goal_max_seconds}s).")
                    log.info("JOB START: %r", text)
                else:
                    print("⚡ Task — doing it once, like a direct order.")
                    log.info("TASK: %r", text)
            finally:
                self._busy = False

        threading.Thread(target=_plan_thread, daemon=True).start()

    def _plan_and_queue(self, goal_text, objs, held):
        """Recall lessons, ask the brain for a plan, and queue it. Shared by the
        first command and every goal-loop re-plan. Returns True if a plan queued."""
        names = sorted({f"{o['color']} {o['shape']}" for o in objs})
        lessons = self.knowledge.recall(names)
        if lessons:
            print("   📚 Recalling lessons:")
            for l in lessons:
                print(f"      • {l}")
        actions = self.brain.plan_task(goal_text, objs, held=held,
                                       recent_actions=self.actions,
                                       zones=self.zones, lessons=lessons)
        if actions:
            print(f"✅ Plan: {len(actions)} action(s) -> {[a.get('type') for a in actions]}")
            self.action_queue.extend(actions)   # deque.extend is thread-safe
            return True
        print("❌ Brain failed to generate a plan.")
        log.warning("NO PLAN for %r — see robot.brain entries above for why", goal_text)
        return False

    # ---- goal-oriented loop ----
    def _world_signature(self, objs, held):
        """A cheap fingerprint of the physical world (rounded positions + what's
        held). If it doesn't change between rounds, the robot achieved nothing —
        our signal to STOP rather than burn tokens re-planning the same thing."""
        sig = tuple(sorted((o['id'], round(o['position'][0], 2),
                            round(o['position'][1], 2), round(o['position'][2], 2))
                           for o in objs))
        return (sig, held or "")

    def _end_goal(self):
        self.goal = None
        self.goal_round = 0
        self._goal_stall = 0
        self._goal_best = -1.0
        self._goal_sig = None
        self._goal_deadline = None

    def _goal_tick(self, objs, held):
        """Runs after a plan finishes executing. OBSERVE → JUDGE the goal → if not
        met, RE-PLAN and try again. Hard guards (round cap + stall detection) make
        sure it always stops cheaply instead of spinning forever."""
        try:
            verdict = self.brain.judge_goal(self.goal, objs, held=held,
                                            recent_actions=self.actions,
                                            zones=self.zones)
            done = verdict["done"]
            progress = verdict["progress"]
            remaining = verdict["remaining"]
            pct = int(progress * 100)

            if done:
                print(f"🏁 Job done: {self.goal}")
                log.info("JOB DONE: %r", self.goal)
                self._end_goal()
                return

            # Wall-clock guard: never let one job run away with your tokens/time.
            if self._goal_deadline is not None and time.time() > self._goal_deadline:
                print(f"🛑 Stopping: hit the {self.goal_max_seconds}s time limit "
                      f"(~{pct}% done). Say it again to continue.")
                log.warning("JOB TIME CAP: %r at %d%%", self.goal, pct)
                self._end_goal()
                return

            # Progress / stall accounting — the deterministic token guard.
            sig = self._world_signature(objs, held)
            improved = progress > self._goal_best + 0.02
            moved = (sig != self._goal_sig)
            if improved or moved:
                self._goal_stall = 0
                self._goal_best = max(self._goal_best, progress)
            else:
                self._goal_stall += 1
            self._goal_sig = sig
            print(f"🔄 Not done yet (~{pct}%). Still to do: {remaining or 'unclear'}")

            # Hard stops so it NEVER loops endlessly and burns tokens.
            if self._goal_stall >= self.goal_max_stall:
                print(f"🛑 Stopping: no progress for {self._goal_stall} rounds "
                      f"(stuck at ~{pct}%). Not going to keep trying blindly.")
                log.warning("GOAL STALLED: %r at %d%%", self.goal, pct)
                self._end_goal()
                return
            if self.goal_round >= self.goal_max_rounds:
                print(f"🛑 Stopping: hit the {self.goal_max_rounds}-round limit "
                      f"(~{pct}% done). Say it again if you want me to keep going.")
                log.warning("GOAL ROUND CAP: %r at %d%%", self.goal, pct)
                self._end_goal()
                return

            # Try again — re-plan against the CURRENT world, told what's left.
            self.goal_round += 1
            print(f"   ↻ Round {self.goal_round}/{self.goal_max_rounds} — "
                  f"fixing what's left to finish the goal.")
            focus = (f"{self.goal}  (already partly done — still to do: {remaining})"
                     if remaining else self.goal)
            self._plan_and_queue(focus, objs, held)
        finally:
            self._busy = False

    # ---- motion expansion ----
    def _grasp_offset(self, held):
        ee = self.robot.get_end_effector_pos()
        hp = held['position']
        return ee[0] - hp[0], ee[1] - hp[1], ee[2] - hp[2]

    def _expand_action(self, action):
        t = action.get('type')
        # "how" = the LLM's reasoned handling for THIS action. The motion below
        # is parameterized by it instead of by hard-coded object rules. If the
        # LLM gives nothing, sensible defaults keep the old behavior.
        how = action.get('how') or {}
        if how:
            self._announce_how(how)
        grip_force = self._grip_force(how.get('grip'))

        if t == 'pick':
            o = self._obj(action.get('object_id'))
            if o is None:
                return []
            x, y, z = o['position']
            gz = max(z, 0.04)
            above = max(0.30, z + o['size'] + APPROACH_GAP)
            transit = self._transit_z(o['size'])
            n = f"{o['color']} {o['shape']}"
            # Delicate/unstable objects → slow, soft approach (LLM decides).
            careful = bool(how.get('careful', False))
            ee = self.robot.get_end_effector_pos()
            # UP -> OVER -> DOWN: rise to a safe height, travel sideways there,
            # then descend STRAIGHT down onto the object — never sweep across the
            # table at object height (that knocks neighbours over).
            return [
                self._mk(self._clamp([ee[0], ee[1], transit]), 0.0, None,
                         "Raise to safe height"),
                self._mk(self._clamp([x, y, transit]), 0.0, None, f"Move over {n}"),
                self._mk(self._clamp([x, y, above]), 0.0, None, f"Descend above {n}"),
                self._mk(self._clamp([x, y, gz]), 0.0, None, f"Lower onto {n}",
                         careful=careful),
                self._mk(self._clamp([x, y, gz]), 1.0, o['id'], f"Close grip on {n}",
                         careful=careful, grip_force=grip_force),
                self._mk(self._clamp([x, y, transit]), 1.0, None, f"Lift {n}",
                         grip_force=grip_force),
            ]

        if t in ('place_on', 'place_at'):
            held = self._obj(self.robot.grasped_object)
            if held is None:
                print("   ⚠️ place requested but not holding anything — skipping.")
                return []
            ox, oy, oz = self._grasp_offset(held)
            if t == 'place_on':
                base = self._obj(action.get('object_id'))
                if base is None or base['id'] == held['id']:
                    return []
                can_stack = self._can_stack_on(base, held, how)
                if not can_stack:
                    # Set it down BESIDE the base — but pick a spot that's clear of
                    # the base AND every other object, so we don't drop onto one.
                    bx, by = self._find_clear_spot(
                        base['position'][0] + 0.12, base['position'][1], held['id'])
                    obj_z = self.surface_z + held['size'] + CLEARANCE
                    tgt = f"beside {base['color']} {base['shape']}"
                else:
                    bx, by = base['position'][0], base['position'][1]
                    obj_z = base['position'][2] + base['size'] + held['size'] + CLEARANCE
                    tgt = f"{base['color']} {base['shape']}"
            else:
                bx, by = action.get('x', 0.45), action.get('y', 0.0)
                zone = None if action.get('exact') else self._nearest_zone(bx, by)
                if zone is not None:
                    tgt = f"{zone['color']} bucket"
                    # SORTING: lay the block SIDE BY SIDE in a neat grid INSIDE the
                    # bucket — no stacking, so a big pile sorts cleanly and nothing
                    # topples. Falls back to a clear spot if the bucket is full.
                    bx, by = self._zone_slot(zone, held['id'])
                elif not action.get('exact'):
                    tgt = f"({bx:.2f}, {by:.2f})"
                    # AWARENESS: look at what's already there and set the object down
                    # in a CLEAR, spaced spot — never drop it onto/into another object.
                    nx, ny = self._find_clear_spot(bx, by, held['id'])
                    if (nx - bx) ** 2 + (ny - by) ** 2 > 0.0009:
                        print(f"   🧠 {tgt} already has something — setting "
                              f"{held['color']} {held['shape']} down clear of it")
                    bx, by = nx, ny
                else:
                    tgt = f"({bx:.2f}, {by:.2f})"
                obj_z = self.surface_z + held['size'] + CLEARANCE
            ex, ey, ez = bx + ox, by + oy, obj_z + oz
            above = max(0.30, ez + held['size'] + APPROACH_GAP)
            transit = self._transit_z(held['size'])
            hn = f"{held['color']} {held['shape']}"
            # Default to a careful, soft set-down; the LLM may say a sturdy item
            # can go down at normal speed. Rolly/unstable things settle longer.
            careful = bool(how.get('careful', True))
            settle = int(how.get('settle', 120 if (careful or held.get('rolls')) else 50))
            lower_desc = (f"Gently lower {hn} onto {tgt}" if careful
                          else f"Lower {hn} onto {tgt}")
            ee = self.robot.get_end_effector_pos()
            # Lower PAST the estimated height so it keeps descending, but stop the
            # instant the object actually touches down (until_contact). Then open
            # the gripper exactly there (hold_here) — no drop, so precision no
            # longer depends on a correct size estimate.
            contact_z = max(self.surface_z + 0.01, ez - 0.06)
            # UP -> OVER -> DOWN, carrying high enough to clear everything.
            return [
                self._mk(self._clamp([ee[0], ee[1], transit]), 1.0, None,
                         "Raise to safe height", grip_force=grip_force),
                self._mk(self._clamp([ex, ey, transit]), 1.0, None,
                         f"Carry over {tgt}", grip_force=grip_force),
                self._mk(self._clamp([ex, ey, above]), 1.0, None,
                         f"Descend over {tgt}", grip_force=grip_force),
                self._mk(self._clamp([ex, ey, contact_z]), 1.0, None, lower_desc,
                         careful=True, grip_force=grip_force, until_contact=True),
                self._mk(self._clamp([ex, ey, contact_z]), 0.0, None,
                         f"Release {hn}", careful=True, settle=settle,
                         hold_here=True),
                self._mk(self._clamp([ex, ey, transit]), 0.0, None, "Move up"),
            ]

        if t == 'drop':
            # Deliberately LET IT FALL: raise high, hold over the spot, then open
            # the gripper IN THE AIR (no until_contact / hold_here) so gravity does
            # the rest. This is the one place we don't set the object down gently.
            held = self._obj(self.robot.grasped_object)
            if held is None:
                print("   ⚠️ drop requested but not holding anything — skipping.")
                return []
            ox, oy, oz = self._grasp_offset(held)
            bx, by = action.get('x'), action.get('y')
            if bx is None or by is None:
                ee = self.robot.get_end_effector_pos()
                bx, by = ee[0], ee[1]
            bx, by = self._find_clear_spot(bx, by, held['id'])
            ex, ey = bx + ox, by + oy
            drop_z = round(min(0.70, max(0.45, self.surface_z + 0.45)), 3)
            hn = f"{held['color']} {held['shape']}"
            ee = self.robot.get_end_effector_pos()
            return [
                self._mk(self._clamp([ee[0], ee[1], drop_z]), 1.0, None,
                         f"Raise {hn} up high", grip_force=grip_force),
                self._mk(self._clamp([ex, ey, drop_z]), 1.0, None,
                         f"Hold {hn} over the drop spot", grip_force=grip_force),
                self._mk(self._clamp([ex, ey, drop_z]), 0.0, None,
                         f"Open the hand — drop {hn} from height", settle=150),
                self._mk(self._clamp([ex, ey, drop_z]), 0.0, None, "Pull away"),
            ]

        if t == 'paint':
            if self.painter is None:
                print("   ⚠️ no canvas to paint on — skipping.")
                return []
            shape = action.get('shape', 'star')
            color = action.get('color', 'red')
            strokes = self.painter.world_strokes(shape)
            if not strokes:
                print(f"   🖌️ I don't know how to paint a '{shape}'.")
                return []
            rgba = self.painter.color_rgba(color)
            pen_z, safe_z = self.painter.pen_z, self.painter.safe_z
            n_seg = sum(len(s) - 1 for s in strokes)
            print(f"🖌️  Painting a {color} {shape} ({n_seg} strokes)…")
            steps = []
            for stroke in strokes:
                x0, y0 = stroke[0]
                steps.append(self._mk(self._clamp([x0, y0, safe_z]), None, None,
                                      f"Move over the {shape}"))
                steps.append(self._mk(self._clamp([x0, y0, pen_z]), None, None,
                                      "Pen down", careful=True))
                prev = (x0, y0)
                for (x, y) in stroke[1:]:
                    steps.append(self._mk(self._clamp([x, y, pen_z]), None, None,
                                          f"Trace {shape}", paint_from=prev,
                                          paint_color=rgba))
                    prev = (x, y)
                steps.append(self._mk(self._clamp([stroke[-1][0], stroke[-1][1],
                                                   safe_z]), None, None, "Pen up"))
            # Step back so the finished artwork is fully visible.
            steps.append(self._mk(self._clamp([self.painter.cx,
                                               self.painter.cy - 0.36, safe_z]),
                                  None, None, "Step back"))
            return steps
        return []

    def _can_stack_on(self, base, held, how):
        """Decide whether the held object may be stacked ON the base.

        The LLM's reasoned judgment (`how.can_stack`) is PRIMARY. Then two
        physics safety nets the LLM can't override: never stack on something that
        ROLLS, and never stack an object whose FOOTPRINT is wider than the base's
        top (it would overhang and tip — the real reason a box won't sit on a
        can). The footprint check uses live geometry, so it adapts to any object."""
        bn = f"{base['color']} {base['shape']}"
        decided = how.get('can_stack')
        if decided is None:
            decided = base.get('flat_top', True) and not base.get('rolls', False)
        if not decided:
            print(f"   🧠 not stacking on {bn} — placing beside it")
            return False
        if base.get('rolls', False):
            print(f"   🛟 safety: won't stack on the {bn} — it rolls. Placing beside it.")
            log.warning("SAFETY override: refused stack on rolling object %s", bn)
            return False
        # Footprint / support check: the base's top must be wide enough to hold
        # the object, or it tips off after release.
        held_fp = self._rest_footprint(held['id'])
        base_fp = self._rest_footprint(base['id'])
        if held_fp > base_fp * 1.15:
            hn = f"{held['color']} {held['shape']}"
            print(f"   🛟 geometry: {hn} (~{held_fp * 200:.0f}cm wide) is wider than "
                  f"{bn}'s top (~{base_fp * 200:.0f}cm) — it would tip. Placing beside.")
            log.warning("STABILITY override: %s footprint %.3f > base %s %.3f",
                        hn, held_fp, bn, base_fp)
            return False
        return True

    def _inject_restore(self):
        """Use scene memory to put every displaced object back to its original
        spot — a pick + exact place_at(home) for each object that has moved."""
        if self.scene:
            self.scene.sync_positions()
        restore = []
        for o in self.scene.objects:
            home = self.memory.get(o['id'])
            if home is None:
                continue
            dx, dy = o['position'][0] - home[0], o['position'][1] - home[1]
            if (dx * dx + dy * dy) ** 0.5 > 0.05:   # actually moved
                nm = f"{o['color']} {o['shape']}"
                restore.append({'type': 'pick', 'object_id': o['id'],
                                'description': f"pick {nm} to put back"})
                restore.append({'type': 'place_at', 'x': home[0], 'y': home[1],
                                'exact': True, 'description': f"return {nm} home"})
        if restore:
            print(f"🧠 Remembering the original layout — putting "
                  f"{len(restore) // 2} object(s) back where they were.")
            self.action_queue.extendleft(reversed(restore))
        else:
            print("🧠 Everything is already where it started — nothing to put back.")

    def _expand_next_action(self):
        while self.current_step is None and not self.queue and self.action_queue:
            action = self.action_queue.popleft()
            if action.get('type') == 'restore':
                self._inject_restore()
                continue
            action.setdefault('_attempt', 1)
            self._last_release = None             # fresh outcome per action
            self._plan_attention(action)          # meta-cognition: how much to watch
            print(f"▶ Action: {action.get('description') or action.get('type')}")
            steps = self._expand_action(action)
            log.info("ACTION %s -> %d step(s)", action, len(steps))
            if steps:
                self.current_action = action     # we'll verify it once it's done
                self.queue.extend(steps)
            else:
                # Nothing to do (e.g. place with nothing held) — don't verify.
                self.current_action = None
                log.warning("ACTION expanded to NO steps (missing object? "
                            "not holding anything?): %s", action)

    # ---- meta-cognition (Phase 5): decide how much attention to spend ----
    def _is_risky(self, name):
        for o in (self.scene.objects if self.scene else []):
            if f"{o['color']} {o['shape']}" == name:
                return bool(o.get('rolls'))
        return False

    @staticmethod
    def _how_text(how):
        bits = []
        if how.get('grip'):
            bits.append(f"{how['grip']} grip")
        if how.get('careful'):
            bits.append("careful")
        return ", ".join(bits) or "default handling"

    def _plan_attention(self, action):
        """Look at our own competence at this (action, object) and decide the
        retry budget + whether to re-apply a known-good skill. A mastered skill
        gets a light touch; a new or shaky one gets watched closely."""
        atype = action.get('type')
        if atype not in ('pick', 'place_on', 'place_at', 'paint', 'drop'):
            self._budget = self.max_attempts
            return
        name = self._memory_name(action)
        rate, n = self.skills.competence(atype, name)
        first = action.get('_attempt', 1) == 1

        # Re-apply handling we know works, if the brain didn't specify any.
        if first and not action.get('how'):
            rec = self.skills.recommend_how(atype, name)
            if rec:
                action['how'] = rec
                print(f"   🧭 Applying a learned skill for {name}: {self._how_text(rec)}")

        risky = bool((action.get('how') or {}).get('careful')) or self._is_risky(name)
        if n >= 3 and rate >= 0.8 and not risky:
            self._budget = 2
            note = f"confident ({int(rate * 100)}% over {n}) — light touch"
        elif n == 0:
            self._budget = 3
            note = "first time — observing carefully"
        else:
            self._budget = 4 if (rate < 0.5 or risky) else 3
            note = f"still learning ({int(rate * 100)}% over {n}) — watching closely"
        if first:
            print(f"   🧭 {atype} {name}: {note}.")
            log.info("ATTENTION %s %s: rate=%.2f n=%d budget=%d risky=%s",
                     atype, name, rate, n, self._budget, risky)

    # ---- closed loop: observe -> verify -> retry (Phase 1) ----
    def _observe(self):
        """Look at the world again. Ground truth via the physics state is the
        reliable 'sensor' here (camera/VLM perception is a later phase); this is
        what lets a retry aim at where the object ACTUALLY is now, e.g. after a
        banana rolled away from the grasp."""
        if self.scene is not None:
            self.scene.sync_positions()
            # Refresh resting footprints (objects not in hand are axis-aligned),
            # so the stack-stability check always has a clean at-rest measurement.
            held = self.robot.grasped_object if self.robot else None
            for o in self.scene.objects:
                if o['id'] != held:
                    try:
                        self._fp_cache[o['id']] = self._footprint(o['id'])
                    except Exception:
                        pass

    def _verify_action(self, action):
        """Return (ok, reason) for a just-finished action by looking at the real
        result, not at what we intended to happen."""
        t = action.get('type')
        if t == 'pick':
            oid = action.get('object_id')
            got = self.robot.grasped_object
            if oid is not None:
                ok = (got == oid)
            else:
                ok = (got is not None)
            return ok, ("" if ok else "gripper closed but the object isn't held "
                                      "(missed grasp or it rolled away)")
        if t in ('place_on', 'place_at'):
            rel = self._last_release
            if rel is None:
                return False, "nothing was placed (wasn't holding the object)"
            still_held = self.robot.grasped_object is not None
            off = rel.get('offset', 1e9)
            ok = (not still_held) and (off < self.place_tolerance)
            return ok, ("" if ok else
                        f"object ended ~{off * 100:.0f}cm from the target")
        if t == 'drop':
            # Success = we actually let go (the object fell). No precision target.
            ok = self.robot.grasped_object is None
            return ok, ("" if ok else "gripper never released — nothing dropped")
        return True, ""

    def _verify_and_maybe_retry(self):
        """Called once an action's motions are all done. Observe, judge, and
        either accept it, retry it, or give up and record the failure."""
        action = self.current_action
        if action is None:
            return
        self._observe()
        ok, reason = self._verify_action(action)
        what = action.get('description') or action.get('type')

        if ok:
            print(f"   👁️  Verified: {what} ✓")
            log.info("VERIFY OK: %s", what)
            self._remember_success(action)
            self.current_action = None
            return

        attempt = action.get('_attempt', 1)
        print(f"   👁️  Verified: {what} ✗ — {reason}")
        log.warning("VERIFY FAIL (attempt %d/%d): %s — %s",
                    attempt, self._budget, what, reason)

        if attempt < self._budget:
            action['_attempt'] = attempt + 1
            print(f"   🔁 Re-observing and retrying ({attempt + 1}/{self._budget})…")
            self._retry_action(action)
        else:
            self._give_up(action, reason)

    def _retry_action(self, action):
        """Re-do the failed action against the freshly observed world. A pick
        simply re-approaches the object's new position. A place must first
        re-acquire the object (we already let go), so it is re-run as a re-pick
        followed by the place — sequenced as ACTIONS so the place is expanded
        only once the object is back in hand."""
        t = action.get('type')
        if t in ('place_on', 'place_at') and self.robot.grasped_object is None:
            placed = (self._last_release or {}).get('object')
            if placed is None or self._obj(placed) is None:
                self._give_up(action, "lost track of the object to re-pick")
                return
            repick = {'type': 'pick', 'object_id': placed,
                      'description': f"re-pick {self._name(placed)}", '_attempt': 1}
            # Run re-pick, then the place, ahead of any remaining plan.
            self.action_queue.appendleft(action)
            self.action_queue.appendleft(repick)
            self.current_action = None        # the re-queued actions run fresh
            return

        steps = self._expand_action(action)   # pick (or place while still held)
        if steps:
            self.queue.extend(steps)          # current_action stays set
        else:
            self._give_up(action, "could not set up a retry")

    def _give_up(self, action, reason):
        """Stop retrying this action: record what happened (so the brain sees it
        next time it plans), reflect on WHY for next time, and drop work that
        depended on it."""
        t = action.get('type')
        mem_name = self._memory_name(action)
        if t == 'pick':
            note = f"FAILED to pick {mem_name} after {self._budget} tries ({reason})"
            # A place queued right after a failed pick has nothing to place — skip it.
            if (self.action_queue and
                    self.action_queue[0].get('type') in ('place_on', 'place_at')):
                skipped = self.action_queue.popleft()
                print(f"   ⏭️  Skipping dependent step: "
                      f"{skipped.get('description') or skipped.get('type')}")
        elif t in ('place_on', 'place_at'):
            note = f"FAILED to place {mem_name} ({reason})"
        else:
            note = f"FAILED action {t} ({reason})"

        print(f"   ❌ Giving up: {note}")
        log.error("GIVE UP: %s", note)
        self.actions.append(note)            # feeds the brain's next plan
        # Persistent learning: count the failure (memory + skill competence) and
        # reflect on it for next time.
        if mem_name != "the object":
            self.knowledge.record_failure(mem_name)
            if t in ('pick', 'place_on', 'place_at', 'paint', 'drop'):
                self.skills.record(t, mem_name, action.get('how'), False)
            self._reflect_async(mem_name, t, action.get('how'), reason)
        self.current_action = None

    # ---- persistent learning helpers (Phase 3) ----
    def _memory_name(self, action):
        """The object a lesson should be filed under: the picked object for a
        pick, the object being placed (the held one) for a place."""
        t = action.get('type')
        if t == 'pick' and action.get('object_id') is not None:
            return self._name(action.get('object_id'))
        if t in ('place_on', 'place_at', 'drop'):
            placed = (self._last_release or {}).get('object')
            if placed is not None:
                return self._name(placed)
            if self.robot.grasped_object is not None:
                return self._name(self.robot.grasped_object)
        if t == 'paint':
            return action.get('shape', 'drawing')
        return "the object"

    def _remember_success(self, action):
        name = self._memory_name(action)
        if name != "the object":
            self.knowledge.record_success(name, action.get('how'))
            t = action.get('type')
            if t in ('pick', 'place_on', 'place_at', 'paint', 'drop'):
                self.skills.record(t, name, action.get('how'), True)
            # Leave evidence the goal-judge can read for non-placement actions.
            if t == 'paint':
                self.actions.append(
                    f"painted a {action.get('color', '')} "
                    f"{action.get('shape', '')}".strip())

    def _reflect_async(self, name, action_type, how_tried, reason):
        """Ask the brain (off the sim thread) what to do differently next time,
        and store the distilled lesson persistently."""
        def work():
            lesson, how = self.brain.reflect(name, action_type, how_tried, reason)
            if lesson:
                self.knowledge.add_lesson(name, lesson, how)
                print(f"   📝 Learned: {name} — {lesson}")
        threading.Thread(target=work, daemon=True).start()

    # ---- execution ----
    def _complete_step(self, reached):
        step = self.current_step
        print(f"{'🏁 Reached' if reached else '⏱️  Skipped (no reach)'}: "
              f"{step.get('description', 'step')}")
        log.log(logging.INFO if reached else logging.WARNING,
                "STEP %s: %s (target %s)",
                "reached" if reached else "TIMED OUT",
                step.get('description', 'step'), step.get('pos'))

        grip = step.get('grip')
        if grip is not None and grip >= 0.5 and self.robot.grasped_object is None:
            oid = step.get('object_id')
            if oid is not None and self._obj(oid) is not None:
                self.robot.grasp_object(oid)
            else:
                self.robot.grasp_nearest(self._all_ids())
            got = self.robot.grasped_object
            if got is not None:
                print(f"   ✅ holding {self._name(got)}")
                log.info("GRASP OK: %s", self._name(got))
                self.actions.append(f"picked up {self._name(got)}")
            else:
                want = self._name(oid) if oid is not None else "an object"
                print(f"   ⚠️ could NOT grab {want}")
                log.warning("GRASP FAILED: wanted %s, ee at %s", want,
                            self.robot.get_end_effector_pos())
        elif grip is not None and grip < 0.5 and self.robot.grasped_object is not None:
            placed = self.robot.grasped_object
            tx, ty = step['pos'][0], step['pos'][1]
            self.robot.release()
            if self.scene:
                self.scene.sync_positions()
            o = self._obj(placed)
            off = None
            if o:
                off = ((o['position'][0] - tx) ** 2 + (o['position'][1] - ty) ** 2) ** 0.5
                mark = "✅" if off < 0.10 else "⚠️"
                print(f"   {mark} placed {self._name(placed)} (~{off * 100:.0f}cm from target)")
                log.log(logging.INFO if off < 0.10 else logging.WARNING,
                        "PLACED %s %.0fcm from target (%.2f, %.2f)",
                        self._name(placed), off * 100, tx, ty)
            # Remember the release outcome so the action-level verify can judge it.
            self._last_release = {'object': placed,
                                  'offset': off if off is not None else 1e9}
            self.actions.append(f"placed {self._name(placed)}")

        # Painting: lay the brush stroke from the previous point to here. We use
        # the IDEAL points (not the wobbly arm position) so the drawing is clean
        # while the arm visibly traces it.
        if step.get('paint_from') is not None and self.painter is not None:
            self.painter.segment(step['paint_from'],
                                 (step['pos'][0], step['pos'][1]),
                                 step['paint_color'])

        # Brief hold so a just-placed object can settle before we move away.
        if step.get('settle'):
            self._settle_left = step['settle']
        self.current_step = None
        self._step_start = None
        if self.scene is not None:
            self.scene.sync_positions()

    def get_command(self, current_pos=None):
        fully_idle = (self.current_step is None and not self.queue
                      and not self.action_queue and self.current_action is None)
        if fully_idle:
            if self._busy:
                return None, None        # a plan/judge thread is working — wait
            if self.goal is not None:
                # The plan finished. Observe on THIS (main) thread, then judge +
                # maybe re-plan off-thread so the GUI never freezes.
                self._observe()
                snapshot = [dict(o) for o in
                            (self.scene.objects if self.scene else [])]
                held = self._held_description()
                self._busy = True
                threading.Thread(target=self._goal_tick,
                                 args=(snapshot, held), daemon=True).start()
                return None, None
            return None, None

        if self.current_step is not None:
            careful = self.current_step.get('careful', False)
            arrive = self.careful_arrival if careful else self.arrival_threshold
            timeout = self.careful_timeout if careful else self.step_timeout
            actual = self.robot.get_end_effector_pos() if self.robot else current_pos
            reached = False
            if actual is not None:
                tx, ty, tz = self.current_step['pos']
                dist = ((actual[0] - tx) ** 2 +
                        (actual[1] - ty) ** 2 +
                        (actual[2] - tz) ** 2) ** 0.5
                reached = dist < arrive
            # Lower-until-contact: stop the descent the moment the carried object
            # rests on the base/table, not at a guessed height.
            if (self.current_step.get('until_contact')
                    and self.robot is not None
                    and self.robot.held_has_support()):
                reached = True
            timed_out = (self._step_start is not None
                         and time.time() - self._step_start > timeout)
            if reached or timed_out:
                self._complete_step(reached)

        # After a careful release we briefly hold position so the object settles
        # before the arm moves on (no slamming the next move on top of a rocking
        # object).
        if self._settle_left > 0:
            self._settle_left -= 1
            ee = self.robot.get_end_effector_pos() if self.robot else None
            return ee, None

        if self.current_step is None:
            # An action's motions just finished (queue drained) — observe and
            # verify it before moving on. A retry refills the queue here.
            if not self.queue and self.current_action is not None:
                self._verify_and_maybe_retry()
            if not self.queue:
                self._expand_next_action()
            if self.queue:
                self.current_step = self.queue.popleft()
                # Release exactly where the object actually came to rest (set when
                # the lower-until-contact step stopped), so we don't lift or shove
                # it before letting go.
                if self.current_step.get('hold_here') and self.robot is not None:
                    self.current_step['pos'] = self.robot.get_end_effector_pos()
                self._step_start = time.time()
                self.last_careful = bool(self.current_step.get('careful'))
                tag = " (careful)" if self.last_careful else ""
                print(f"🚀 Executing: {self.current_step.get('description', 'step')}{tag}")

        if self.current_step is not None:
            self.last_careful = bool(self.current_step.get('careful'))
            self.last_grip_force = self.current_step.get('grip_force', 100)
            return self.current_step['pos'], self.current_step.get('grip')
        return None, None
