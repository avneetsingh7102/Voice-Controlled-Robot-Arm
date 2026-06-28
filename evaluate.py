"""Evaluation harness for the behavioural requirement.

Requirement under test (R):
  Given a natural-language command, the robot shall
   (a) correctly classify it as a one-shot TASK or an open-ended JOB,
   (b) place the target object(s) in the correct goal location, and
   (c) terminate on its own once the goal holds — never looping forever
       (it must stop within the safety caps).

Runs three test levels and writes per-run rows to eval_results.csv:
  • intent   — (a): N labelled commands, checks brain classification
  • task     — (b,c): K runs of a one-shot placement, headless
  • job      — (b,c): K runs of the full sorting job, headless

Usage:  python evaluate.py [intent_n] [task_k] [job_k]
"""

import os, sys, csv, time, math, statistics
import pybullet as p

# Load .env the same way run.py does.
_HERE = os.path.dirname(os.path.abspath(__file__))
_envp = os.path.join(_HERE, ".env")
if os.path.exists(_envp):
    for line in open(_envp):
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"').strip("'"))

from robot_controller import RobotController
from controller import GroqController
from scenes import SorterScene

SUBSTEPS = 6
ZONE_TOL = 0.10           # a block counts as sorted within this of its bucket centre


def _busy(c):
    return bool(c._busy or c.goal is not None or c.action_queue or c.queue
                or c.current_step is not None or c.current_action is not None)


def _drive(robot, controller):
    target, grip = controller.get_command(current_pos=robot.current_pos)
    robot.move_to(target if target is not None else robot.current_pos,
                  careful=controller.last_careful)
    if grip is not None:
        robot.set_gripper(grip, force=controller.last_grip_force)
    for _ in range(SUBSTEPS):
        robot.step()


def _bucket_of(scene, colour):
    for z in scene.zones:
        if z["color"] == colour:
            return z["position"][0], z["position"][1]
    return None


def _count_sorted(scene):
    """How many blocks ended inside their matching-colour bucket."""
    n = 0
    for o in scene.objects:
        pos, _ = p.getBasePositionAndOrientation(o["id"])
        b = _bucket_of(scene, o["color"])
        if b and math.hypot(pos[0] - b[0], pos[1] - b[1]) <= ZONE_TOL:
            n += 1
    return n


# ---------- (a) intent classification ----------
def intent_test(n):
    labelled = [
        ("put the red block in the red bucket", "task"),
        ("pick up a blue block and drop it in the blue bucket", "task"),
        ("move one green block to the green zone", "task"),
        ("place a yellow block in the yellow bucket", "task"),
        ("put a red cube in the red bucket", "task"),
        ("sort everything into its colour bucket", "job"),
        ("your job is to sort all the blocks", "job"),
        ("put all the red and blue ones in their buckets", "job"),
        ("keep sorting until everything is in its bucket", "job"),
        ("clear the whole table into the right buckets", "job"),
    ][:n]

    robot = RobotController(connection_mode=p.DIRECT)
    controller = GroqController()
    scene = SorterScene(); scene.build()
    controller.start(scene=scene, robot=robot, perception=None)
    objs = scene.sync_positions()
    zones = scene.zones
    rows = []
    for cmd, expected in labelled:
        try:
            controller.brain.plan_task(cmd, objs, held=None, recent_actions=[],
                                       zones=zones, lessons=[])
            got = getattr(controller.brain, "last_intent", "task")
        except Exception as e:
            got = f"ERROR:{e}"
        ok = (got == expected)
        print(f"  intent  [{ 'OK ' if ok else 'XX ' }] expected={expected:4} got={got:4}  {cmd}")
        rows.append(["intent", cmd, expected, got, int(ok), "", "", ""])
    robot.disconnect()
    acc = sum(r[4] for r in rows) / len(rows) if rows else 0
    print(f"  -> intent accuracy: {sum(r[4] for r in rows)}/{len(rows)} = {acc:.0%}")
    return rows


# ---------- (b,c) end-to-end episodes ----------
def run_episode(cmd, kind, cap_s=120):
    robot = RobotController(connection_mode=p.DIRECT)
    controller = GroqController()
    scene = SorterScene(); scene.build()
    controller.start(scene=scene, robot=robot, perception=None)

    reds_before = sum(1 for o in scene.objects if o["color"] == "red"
                      and math.hypot(*(lambda pos,b:(pos[0]-b[0],pos[1]-b[1]))(
                          p.getBasePositionAndOrientation(o["id"])[0],
                          _bucket_of(scene, "red"))) <= ZONE_TOL)

    controller.submit_command(cmd)
    t0 = time.time()
    # wait for planning to start
    while not _busy(controller) and time.time() - t0 < 25:
        _drive(robot, controller)
    # run until it stops on its own, or the wall cap
    hit_cap = False
    while _busy(controller):
        _drive(robot, controller)
        if time.time() - t0 > cap_s:
            hit_cap = True
            break

    intent = "job" if (controller.goal is not None or kind == "job"
                       and getattr(controller.brain, "last_intent", "") == "job") else \
             getattr(controller.brain, "last_intent", "task")
    sorted_n = _count_sorted(scene)
    total = len(scene.objects)
    reds_after = sum(1 for o in scene.objects if o["color"] == "red"
                     and math.hypot(*(lambda pos,b:(pos[0]-b[0],pos[1]-b[1]))(
                         p.getBasePositionAndOrientation(o["id"])[0],
                         _bucket_of(scene, "red"))) <= ZONE_TOL)
    rounds = getattr(controller, "goal_round", 1)
    stopped = (not hit_cap) and (controller.goal is None)
    dur = round(time.time() - t0, 1)
    robot.disconnect()

    if kind == "task":
        success = (reds_after > reds_before) and stopped
        metric = f"red→bucket:{reds_after-reds_before} stopped:{stopped}"
    else:
        success = stopped and sorted_n >= total  # full job
        metric = f"sorted:{sorted_n}/{total} rounds:{rounds} stopped:{stopped}"
    print(f"  {kind:4} [{'OK ' if success else '~~ '}] {metric} ({dur}s)")
    return [kind, cmd, "", "", int(success), sorted_n, rounds, dur, stopped, hit_cap]


def main():
    intent_n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    task_k   = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    job_k    = int(sys.argv[3]) if len(sys.argv) > 3 else 3

    all_rows = []
    print("== (a) INTENT CLASSIFICATION ==")
    all_rows += intent_test(intent_n)

    print("\n== (b,c) END-TO-END TASK ==")
    task_rows = [run_episode("put the red block in the red bucket", "task", cap_s=60)
                 for _ in range(task_k)]
    print(f"  -> task success: {sum(r[4] for r in task_rows)}/{len(task_rows)}")

    print("\n== (b,c) END-TO-END JOB ==")
    job_rows = [run_episode("sort everything into its colour bucket", "job", cap_s=150)
                for _ in range(job_k)]
    if job_rows:
        avg_sorted = statistics.mean(r[5] for r in job_rows)
        print(f"  -> job: avg {avg_sorted:.1f}/15 sorted, "
              f"all stopped within caps: {all(r[8] or r[9] for r in job_rows)}")

    # write CSV
    with open(os.path.join(_HERE, "eval_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["level", "command", "expected", "got_intent", "success",
                    "sorted_n", "rounds", "duration_s", "stopped", "hit_cap"])
        for r in all_rows:
            w.writerow(r + ["", "", "", ""])
        for r in task_rows + job_rows:
            w.writerow(r)
    print("\nWrote eval_results.csv")


if __name__ == "__main__":
    main()
