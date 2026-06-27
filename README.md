# 🤖 Voice-Controlled Robot Arm — a goal-oriented brain

**State a goal in plain language — the robot plans it, acts, checks its own work, and keeps going until the goal is actually done.**

A simulated Franka-Panda arm (PyBullet) that you command with a sentence — typed or spoken. A Groq-hosted LLM turns the goal into high-level actions; deterministic code turns those into collision-free motion and senses when an object lands; and a closed loop lets the robot verify the real result and fix its own mistakes instead of running a fixed script.

![demo](docs/demo.gif)

> *Real run — “put the red block in the red bucket”: pick → place → self-verify.*

---

## The idea I'm most proud of — Task vs Job

The brain classifies every command the way a person would, and that single distinction changes how it behaves:

| | **TASK** — a single order | **JOB** — an open mission |
|---|---|---|
| Example | “drop the hammer” | “sort everything into its colour bucket” |
| Behaviour | done the instant it acts; not re-checked | plan → act → re-check → fix → **repeat** |
| Stops when | the action is performed | the world actually matches the goal |

A job never runs away: it halts on success, after 2 rounds of no progress, after an 8-round cap, or a wall-clock limit — whichever comes first. A task makes no extra calls at all, so cost stays bounded.

## How it works — one closed loop

```
Voice / Text  ─►  Brain (LLM)  ─►  Perceive  ─►  Act  ─►  Verify  ─►  Learn
   goal in        intent + plan     pose & size   safe motion  real result   lessons
                        ▲                                           │
                        └────────────  re-plan if not done  ◄───────┘   (jobs only)
```

- **The judgment** — the LLM reads the goal and the scene and decides *what* to do (never raw coordinates).
- **The hands** — deterministic Python turns intent into collision-safe `up → over → down` motion with contact-based release.
- **The experience** — every success and failure is stored (`memory/`), so the next attempt is a little wiser.

## Five scenes, one brain

`--scenario` picks the world:

| Scenario | Goal example |
|---|---|
| `sorter` | “sort everything into its colour bucket” (15 blocks → 4 buckets) |
| `builder` | “build a tower with the blocks” |
| `kitchen` | “clear the table into the bin” (objects identified by sight) |
| `factory` | “put the tools in their zones” |
| `painter` | “paint a red star” |

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

echo "GROQ_API_KEY=your_key_here" > .env      # get a free key at console.groq.com

python run.py --scenario sorter
```

At the `>>>` prompt: **type** a command, or press **Enter on a blank line to speak** it.

## Testing (V-model)

| Level | What it covers | Status |
|---|---|---|
| Unit | goal-loop state machine, task/job classifier, footprint/stacking fix (mocked brain, zero-token) | ✅ |
| Integration | plan → act → verify → retry as one closed loop | ✅ |
| End-to-end | full simulated job until the goal holds | ✅ |
| Acceptance | requirement met? measured success rate over runs | 🚧 partial |

## Honest limitations

- Grasping irregular shapes is unreliable, so end-to-end sorting accuracy isn't high yet.
- Tall stacks of small blocks are unstable in simulation (sorting uses side-by-side placement instead).
- The vision model mislabels bare tool meshes, so those scenes trust an object catalogue.
- Simulation only; no large measured success-rate study yet.

**Next:** force-feedback grasping · learned stable stacking · a proper measured success-rate study.

## Tech

Python · PyBullet · Groq LLM (llama-3.3-70b) · Whisper (speech-to-text) · a perceive → act → verify → learn control loop with persistent memory.

---

Built by **Avneet Singh**.
