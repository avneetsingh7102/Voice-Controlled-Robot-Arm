import os
import json
import re
from groq import Groq
from runlog import get_log

log = get_log("robot.brain")

SYSTEM_PROMPT = """
You are the brain of a robot arm doing pick & place / sorting in a factory.
You decide WHAT to do; the robot's software handles the precise motion + physics.
Reason with common sense. Always use the CURRENT WORLD STATE in the latest message.

WORKSPACE (stay inside): X 0.25 to 0.70, Y -0.40 to 0.40, Z 0.02 to 0.75.

You output a short list of high-level ACTIONS (NOT coordinates). Available:
  {"type":"pick",     "object_id": <id>}        # pick up that object
  {"type":"place_on", "object_id": <id>}        # put the held object ON TOP of that object
  {"type":"place_at", "x": <num>, "y": <num>}   # put the held object down GENTLY at a spot
  {"type":"drop",     "x": <num>, "y": <num>}   # DELIBERATELY drop the held object FROM HEIGHT
                                                # (let it fall; x,y optional — omit to drop where it is)
  {"type":"restore"}                            # put EVERY object back to its original layout
  {"type":"paint", "shape": "<name>", "color": "<colour>"}  # draw a shape on the canvas
Each action may include a short "description".
DROPPING: if the user says "drop", "let it fall", "drop it from height/the air", use a
drop action (NOT place_at). place_at sets the object down gently; drop releases it in mid-air.
To drop a specific object you must pick it first, then drop.
PAINTING: if the user asks to draw or paint, emit a paint action. Shapes you can
draw: star, heart, square, triangle. Colours: red, blue, green, yellow, purple, black.

DECIDING HOW (you choose the handling — the robot no longer hard-codes it):
Every pick/place action MAY include a "how" object describing how to handle THIS
object, based on its shape/contents/stability. Recognized keys:
  "grip":      "gentle" | "normal" | "firm"   (squeeze force — gentle for soft/light/fragile)
  "careful":   true | false                   (slow, soft motion — true for fragile, tall,
                                               top-heavy, easily-tipped, or rolling items;
                                               false lets sturdy items move at normal speed)
  "can_stack": true | false                   (ONLY for place_on: can the held object rest
                                               stably ON the target? false → it'll be set beside)
  "reason":    "<a few words>"                 (WHY you chose this handling)
Reason from the world state: a banana or bottle on its side rolls → careful + don't stack on it.
A light box → gentle grip. A heavy steel can → firm grip, normal speed, fine as a stack base.

TASK vs JOB — also classify the command and set "intent":
  • "task": a DIRECT, FINITE instruction — do it ONCE; it is COMPLETE the moment the
    actions are performed, and is NOT re-checked against the world afterwards.
    E.g. "pick up the hammer and drop it from height", "put the red block in the green
    zone", "stack A on B". (Dropping the hammer and it landing on the floor is SUCCESS,
    not a mistake to redo — that is the whole point of a task.)
  • "job": an OPEN-ENDED objective to pursue until a RESULT HOLDS, however many steps it
    takes; the robot repeats and re-checks until the end-state is reached.
    E.g. "your job is to sort everything", "sort all of these into the right buckets",
    "clear the table", "keep sorting until none are left", "make sure every red item is
    in the red bin".
  Signals for "job": "your job", "keep", "until", "all"/"everything", "make sure",
  "sort/clear/tidy/organize" applied to many items, or any maintained end-condition.
  Signals for "task": "your task", "just", a single named object + one action.
  If unsure: a single finite action → "task"; a goal over many items / an end-state → "job".
  Either way, plan the BEST next batch of actions you can right now; for a job the robot
  will ask you again with the updated world until the result is achieved.

Return ONLY JSON: {"intent": "task"|"job", "actions": [ ... ]}.

READING THE COMMAND — separate THREE things before planning:
  (1) WHICH objects? "everything"/"all" = EVERY object listed; "the red ones" = red objects;
      "the cans" = the cans; a named object = just that one. A drop ZONE's colour is a
      DESTINATION, NOT a filter — do NOT restrict to that colour unless the user names the
      OBJECT's colour. ("stack everything in the yellow zone" acts on ALL objects.)
  (2) WHICH action? "stack" = build ONE vertical tower (a place_on chain). "sort" = send each
      object to its OWN matching-colour zone. "put"/"move" = place at the destination.
  (3) WHERE? a drop zone, a free spot, or onto another object.

COMMON-SENSE RULES:
0. LEARNED LESSONS: if the world state lists learned lessons for an object, APPLY them in
   that object's "how" — they come from real past attempts and beat your generic priors.
1. You can hold only ONE object at a time. To move A onto/into B: pick A, then place it.
2. "it"/"that" = the object in CURRENTLY HOLDING. If you already hold what the user
   wants, don't pick it again.
3. If you hold an object but the user wants a DIFFERENT one, place the held one first.
4. STACKING (reason about the GEOMETRY + PHYSICS): set "can_stack": true ONLY if the held object
   will actually BALANCE on the base. Check two things from the world state:
   (a) does the base have a flat, stable top? (cans/boxes yes; banana/bottle-on-side no), and
   (b) is the base's top WIDE ENOUGH for the object's footprint? Use the sizes: an object only
   sits stably if it is NOT wider than the base (a wide box on a narrow can top tips off).
   So put the LARGEST/WIDEST object on the bottom and stack smaller-on-larger. If the held object
   is wider than the base, or the base is round/rolling, set "can_stack": false → it gets placed
   BESIDE instead. Never move the base. The [flat-top]/[ROLLS] tags and size= values are your data.
5. DROP ZONES: the scene may list coloured drop zones with x,y. To SORT objects by colour,
   pick each object and place_at the x,y of the zone whose colour matches the object's colour.
   Do every object that needs sorting, one at a time.
6. Be sensible about feasibility: only do what the shapes allow.
7. object_id only on the close-grip... (handled internally) — just give pick/place_on/place_at.
8. Every coordinate must be ONE final decimal number. NEVER write math like "0.3 + 0.05".
9. MEMORY / PUT BACK: if the user asks to put things back, restore the original layout, undo the
   rearrangement, or "the way it was", emit a single {"type":"restore"} action — the robot
   remembers where everything started.

EXAMPLES (study how WORLD STATE + COMMAND map to OUTPUT):

# Pick one object and drop it in its colour zone (with handling)
WORLD STATE: id 2: red soup can, pos=[0.48,-0.22,0.17], size=0.055 [flat-top]
DROP ZONES: red zone at (0.34, -0.26)
COMMAND: "put the soup can in its zone"
OUTPUT: {"intent":"task","actions":[{"type":"pick","object_id":2,"how":{"grip":"firm","careful":false,"reason":"sturdy steel can"},"description":"pick red soup can"},{"type":"place_at","x":0.34,"y":-0.26,"how":{"careful":false,"reason":"won't tip"},"description":"drop in red zone"}]}

# A direct one-off TASK: drop from height — done once it falls, NOT re-checked
WORLD STATE: id 3: red power drill, pos=[0.48,0.0,0.22], size=0.09 [no-flat-top]
COMMAND: "pick up the drill and drop it from height"
OUTPUT: {"intent":"task","actions":[{"type":"pick","object_id":3,"how":{"grip":"firm","careful":false,"reason":"sturdy tool"},"description":"pick power drill"},{"type":"drop","description":"drop it from height"}]}

# Painting a shape on the canvas (a finite task)
WORLD STATE: (no graspable objects — a blank canvas)
COMMAND: "paint a red star"
OUTPUT: {"intent":"task","actions":[{"type":"paint","shape":"star","color":"red","description":"paint a red star"}]}

# A banana rolls — handle it gently and never stack on it
WORLD STATE: id 4: yellow banana, pos=[0.48,0.22,0.14], size=0.024 [no-flat-top, ROLLS]; id 2: red soup can [flat-top]
COMMAND: "put the banana on the soup can"
OUTPUT: {"intent":"task","actions":[{"type":"pick","object_id":4,"how":{"grip":"gentle","careful":true,"reason":"soft and rolls"},"description":"pick yellow banana"},{"type":"place_on","object_id":2,"how":{"careful":true,"can_stack":true,"reason":"can has a flat top"},"description":"rest banana on the soup can"}]}

# Stack one object on another (a finite task)
WORLD STATE: id 3: green box, pos=[0.45,0.0,0.03], size=0.025; id 4: blue box, pos=[0.45,0.2,0.035], size=0.035
COMMAND: "stack the green box on the blue box"
OUTPUT: {"intent":"task","actions":[{"type":"pick","object_id":3,"description":"pick green box"},{"type":"place_on","object_id":4,"description":"place on blue box"}]}

# A JOB: "your job is to sort everything" — keep going until none are left to sort.
# Plan the best batch you can now; you'll be re-asked with the updated world until done.
WORLD STATE: id 2: red can; id 5: blue can
DROP ZONES: red zone at (0.34,-0.26); blue zone at (0.34,0.26)
COMMAND: "your job is to sort these into their coloured zones"
OUTPUT: {"intent":"job","actions":[{"type":"pick","object_id":2},{"type":"place_at","x":0.34,"y":-0.26},{"type":"pick","object_id":5},{"type":"place_at","x":0.34,"y":0.26}]}

# Compositional: "stack everything in the yellow zone" = ALL objects, built as ONE tower AT the
# yellow zone (NOT just the yellow objects). Flat-top objects stack (first at the zone, rest on
# top largest->smallest); objects that can't be stacked on (banana/bottle) go in the zone flat.
WORLD STATE: id 2: red soup can size 0.055 [flat-top]; id 3: red gelatin box size 0.048 [flat-top]; id 4: yellow banana [no-flat-top, ROLLS]; id 6: blue coffee can size 0.053 [flat-top]
DROP ZONES: yellow zone at (0.34, 0.00)
COMMAND: "stack everything in the yellow zone"
OUTPUT: {"intent":"job","actions":[{"type":"pick","object_id":2},{"type":"place_at","x":0.34,"y":0.0},{"type":"pick","object_id":3},{"type":"place_on","object_id":2},{"type":"pick","object_id":6},{"type":"place_on","object_id":3},{"type":"pick","object_id":4},{"type":"place_at","x":0.34,"y":0.0}]}
"""


class GroqBrain:
    def __init__(self, api_key=None):
        self.client = Groq(api_key=api_key or os.environ.get("GROQ_API_KEY"))
        self.model = "llama-3.3-70b-versatile"
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.max_history = 6
        # Set by plan_task: was the LAST command a one-off "task" or an ongoing
        # "job"? The controller reads this to decide whether to run the goal loop.
        self.last_intent = "task"

    @staticmethod
    def _read_intent(response):
        if isinstance(response, dict):
            val = str(response.get("intent", "")).strip().lower()
            if val in ("task", "job"):
                return val
        return None

    def plan_task(self, user_command, scene_objects, held=None,
                  recent_actions=None, zones=None, lessons=None):
        world = self._world_text(scene_objects, held, recent_actions, zones, lessons)
        user_content = (f"{world}\n\nUSER COMMAND: \"{user_command}\"\n"
                        "Return ONLY the JSON: intent (\"task\" or \"job\") + actions.")
        log.info("PLAN REQUEST: %r", user_command)
        log.debug("WORLD STATE:\n%s", world)
        self.messages.append({"role": "user", "content": user_content})
        self._trim()

        try:
            chat = self.client.chat.completions.create(
                messages=self.messages,
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"},
            )
            raw = chat.choices[0].message.content
            log.debug("LLM RAW RESPONSE: %s", raw)
            self.messages.append({"role": "assistant", "content": raw})
            response = json.loads(self._sanitize_numeric_expressions(raw))
            actions = self._extract_actions(response)
            self.last_intent = self._read_intent(response) or "task"
            log.info("PLAN OK (intent=%s): %d action(s): %s",
                     self.last_intent, len(actions), json.dumps(actions))
            return actions
        except Exception as e:
            failed = None
            body = getattr(e, "body", None)
            if isinstance(body, dict):
                failed = body.get("error", {}).get("failed_generation")
            if failed:
                try:
                    response = json.loads(self._sanitize_numeric_expressions(failed))
                    acts = self._extract_actions(response)
                    if acts:
                        self.last_intent = self._read_intent(response) or "task"
                        self.messages.append({"role": "assistant", "content": failed})
                        print(f"✅ Recovered plan ({len(acts)} actions) after JSON fix.")
                        log.info("PLAN RECOVERED after JSON fix: %s", json.dumps(acts))
                        return acts
                except Exception:
                    log.exception("JSON recovery also failed; failed_generation=%r", failed)
            print(f"❌ Groq Brain Error: {e}")
            log.exception("PLAN FAILED for command %r", user_command)
            return []

    # ---- world context ----
    @staticmethod
    def _in_matching_zone(o, zones):
        """True if the object already sits inside the bucket whose colour matches
        it — i.e. it is ALREADY sorted and should not be moved again."""
        if not zones:
            return False
        for z in zones:
            if z.get('color') != o.get('color'):
                continue
            zx, zy = z['position'][0], z['position'][1]
            zh = z.get('half', 0.10) + 0.02
            if abs(o['position'][0] - zx) <= zh and abs(o['position'][1] - zy) <= zh:
                return True
        return False

    def _world_text(self, objs, held, recent_actions, zones=None, lessons=None):
        lines = ["CURRENT WORLD STATE (authoritative):"]
        for o in objs:
            x, y, z = o['position']
            base = self._on_top_of(o, objs)
            rel = (f", stacked on id {base['id']} ({base['color']} {base['shape']})"
                   if base else "")
            props = []
            if not o.get('flat_top', True):
                props.append("no-flat-top")
            if o.get('rolls', False):
                props.append("ROLLS")
            if self._in_matching_zone(o, zones):
                props.append("ALREADY IN ITS ZONE")
            ptxt = (" [" + ", ".join(props) + "]") if props else " [flat-top]"
            lines.append(f"- id {o['id']}: {o['color']} {o['shape']}, "
                         f"pos=[{x:.3f}, {y:.3f}, {z:.3f}], size={o['size']}{rel}{ptxt}")
        if zones:
            zt = "; ".join(f"{z['color']} zone at ({z['position'][0]:.2f}, {z['position'][1]:.2f})"
                           for z in zones)
            lines.append(f"DROP ZONES: {zt}")
            lines.append("NOTE: do NOT move any object tagged [ALREADY IN ITS ZONE] — "
                         "it is sorted. Only act on objects NOT yet in their zone.")
        lines.append(f"CURRENTLY HOLDING: {held or 'nothing'}")
        if lessons:
            lines.append("LEARNED LESSONS (from REAL past outcomes — apply these, "
                         "they override your default handling):")
            for l in lessons:
                lines.append(f"- {l}")
        if recent_actions:
            lines.append("RECENT ACTIONS: " + "; ".join(recent_actions[-6:]))
        return "\n".join(lines)

    def judge_goal(self, goal, scene_objects, held=None, recent_actions=None,
                   zones=None):
        """GOAL CHECK: looking ONLY at the real world state + what the robot just
        did, decide whether the GOAL is achieved. Its own short LLM call (kept OUT
        of the planning conversation). Returns
        {"done": bool, "progress": 0..1, "remaining": "<one short phrase>"}."""
        world = self._world_text(scene_objects, held, recent_actions, zones, None)
        prompt = (
            f"{world}\n\nGOAL: \"{goal}\"\n\n"
            "Has the goal been ACHIEVED by the CURRENT world state above? Judge the "
            "RESULT, not the effort. Be strict: only 'done' if it is actually "
            "satisfied now. If not done, say briefly what still remains and rate "
            "progress 0.0-1.0. Return ONLY JSON: "
            '{"done": true|false, "progress": <0..1>, "remaining": "<short phrase>"}'
        )
        messages = [
            {"role": "system", "content": "You are a strict robot-task inspector. "
             "You verify whether a goal is truly met by the world state. Be honest "
             "and concise."},
            {"role": "user", "content": prompt},
        ]
        try:
            chat = self.client.chat.completions.create(
                messages=messages, model=self.model, temperature=0.0,
                response_format={"type": "json_object"},
            )
            data = json.loads(chat.choices[0].message.content)
            done = bool(data.get("done"))
            try:
                progress = max(0.0, min(1.0, float(data.get("progress", 0.0))))
            except (TypeError, ValueError):
                progress = 1.0 if done else 0.0
            remaining = (data.get("remaining") or "").strip()
            log.info("JUDGE goal=%r -> done=%s progress=%.2f remaining=%r",
                     goal, done, progress, remaining)
            return {"done": done, "progress": progress, "remaining": remaining}
        except Exception as e:
            log.warning("JUDGE failed: %s", e)
            # On judge failure, don't loop blindly: report done so we stop safely.
            return {"done": True, "progress": 1.0, "remaining": "(judge unavailable)"}

    def reflect(self, object_name, action_type, how_tried, reason):
        """After a failure that couldn't be recovered, work out what to do
        differently next time. Runs as its own short LLM call (kept OUT of the
        planning conversation) and returns (lesson_text, corrected_how)."""
        prompt = (
            f"A robot arm tried to {action_type} the {object_name} using handling "
            f"{json.dumps(how_tried or {})} and it FAILED: {reason}.\n"
            "Diagnose briefly and say what to do differently NEXT time so it "
            "succeeds. Return ONLY JSON: "
            '{"lesson":"<one short, concrete sentence>","how":{"grip":"gentle|normal|firm","careful":true|false}}'
        )
        messages = [
            {"role": "system", "content": "You improve a robot arm's manipulation "
             "by learning from failures. Be concrete, brief, and physical."},
            {"role": "user", "content": prompt},
        ]
        try:
            chat = self.client.chat.completions.create(
                messages=messages, model=self.model, temperature=0.2,
                response_format={"type": "json_object"},
            )
            data = json.loads(chat.choices[0].message.content)
            lesson = (data.get("lesson") or "").strip() or None
            how = data.get("how") if isinstance(data.get("how"), dict) else None
            log.info("REFLECT %s/%s -> %r how=%s", object_name, action_type,
                     lesson, how)
            return lesson, how
        except Exception as e:
            log.warning("REFLECT failed: %s", e)
            return None, None

    @staticmethod
    def _on_top_of(o, objs):
        for b in objs:
            if b['id'] == o['id']:
                continue
            dxy = ((o['position'][0] - b['position'][0]) ** 2 +
                   (o['position'][1] - b['position'][1]) ** 2) ** 0.5
            if dxy < 0.05 and o['position'][2] > b['position'][2] + 0.01:
                return b
        return None

    def _trim(self):
        if len(self.messages) > self.max_history + 1:
            self.messages = [self.messages[0]] + self.messages[-self.max_history:]

    # ---- parsing ----
    @staticmethod
    def _extract_actions(response):
        if isinstance(response, list):
            return response
        if isinstance(response, dict):
            for key in ("actions", "steps", "plan"):
                if isinstance(response.get(key), list):
                    return response[key]
            for value in response.values():
                if isinstance(value, list):
                    return value
            if "type" in response:
                return [response]
        return []

    @staticmethod
    def _sanitize_numeric_expressions(text):
        def _eval(match):
            try:
                return repr(round(eval(match.group(0), {"__builtins__": {}}), 4))
            except Exception:
                return match.group(0)
        return re.sub(r'-?\d+\.?\d*(?:\s*[+\-*]\s*-?\d+\.?\d*)+', _eval, text)


if __name__ == "__main__":
    mock = [{'id': 2, 'color': 'red', 'shape': 'soup can',
             'position': [0.48, -0.22, 0.17], 'size': 0.055}]
    zones = [{'color': 'red', 'position': [0.34, -0.26, 0.12]}]
    brain = GroqBrain()
    print(json.dumps(brain.plan_task("sort the objects into their zones", mock, zones=zones), indent=2))
