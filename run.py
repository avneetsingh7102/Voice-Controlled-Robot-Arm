#!/Users/avneetsingh/robotarm_env/bin/python
import sys
import os
import time
import queue
import threading
import pybullet as p

from runlog import get_log
from robot_controller import RobotController
from factory_scene import FactoryScene
from camera import SimCamera
from perception import Perception
from controller import GroqController
from voice import Voice

log = get_log("robot.run")

# Manually load .env if it exists
env_path = os.path.join(os.path.dirname(__file__), '.env')
if os.path.exists(env_path):
    with open(env_path, 'r') as f:
        for line in f:
            if '=' in line:
                key, value = line.strip().split('=', 1)
                os.environ[key] = value

# Make stdin/stdout UTF-8 so commands in ANY language (Hindi, Punjabi, ...) read
# correctly and never crash on non-ASCII characters.
for _stream in (sys.stdin, sys.stdout):
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Render the robot camera ~10x/second (the sim steps at 240 Hz).
CAMERA_EVERY = 24
# Physics substeps per loop. Real-time mode is OFF (it segfaulted the GUI), so we
# advance physics ourselves; stepping several times per loop keeps the arm moving
# fast enough to reach each waypoint within the timeout.
SUBSTEPS = 6


def input_thread(cmd_q, voice=None):
    """ONLY reads commands — typed OR spoken — and hands them to the main thread.

    Does NO PyBullet work (mic + speech-to-text are I/O only), so the sim never
    freezes and the GUI stays thread-safe. Press Enter on a blank line to speak.
    """
    while True:
        try:
            text = input("\n>>> (type a command, or press Enter to speak) ")
        except EOFError:
            cmd_q.put(None)
            break
        except (UnicodeError, KeyboardInterrupt):
            continue
        text = text.strip()
        if text.lower() == 'exit':
            cmd_q.put(None)
            break
        if not text:
            # blank Enter -> listen for a spoken command
            if voice is not None:
                spoken = voice.listen()
                if spoken:
                    if spoken.strip().lower().rstrip('.!') == 'exit':
                        cmd_q.put(None)
                        break
                    cmd_q.put(spoken)
            continue
        cmd_q.put(text)


def main(connection_mode=p.GUI, max_iterations=None, show_camera=True,
         scenario="factory"):
    robot = RobotController(connection_mode=connection_mode)
    controller = GroqController()

    if scenario == "painter":
        # Painter robot: a blank canvas instead of graspable objects. Same brain,
        # same command pipeline — "paint a red star" routes brain -> paint action.
        from painter import Painter, build_canvas, PaintScene
        canvas_center = (0.55, 0.0)
        build_canvas(center=canvas_center, half=0.16)
        scene = PaintScene()
        camera = SimCamera(target=(canvas_center[0], canvas_center[1], 0.05),
                           distance=0.9, pitch=-50)
        controller.start(scene=scene, robot=robot, perception=None)
        controller.painter = Painter(robot, center=canvas_center, size=0.13)
        print("🎨 Painter ready — say/type e.g. 'paint a red star' "
              "(shapes: star, heart, square, triangle).")
    else:
        from scenes import BuilderScene, SorterScene, KitchenScene
        scene_classes = {'factory': FactoryScene, 'builder': BuilderScene,
                         'sorter': SorterScene, 'kitchen': KitchenScene}
        scene = scene_classes.get(scenario, FactoryScene)()
        objects = scene.build()
        print(f"✅ Scene built — {len(objects)} objects for the robot to see:")
        for o in objects:
            print(f"   - {o['color']:<6} {o['shape']:<14} "
                  f"(size {o['size']}) at x={o['position'][0]}, y={o['position'][1]}")

        camera = SimCamera(target=(0.55, 0.0, 0.15), distance=1.15, pitch=-38)
        # Perception: locate objects from the CAMERA (segmentation + depth). Size
        # stays from this catalog (a measurement), but WHAT each object is comes
        # from LOOKING (the VLM below) — catalog is only an identity fallback.
        catalog = {o['id']: {'color': o['color'], 'shape': o['shape'], 'size': o['size'],
                             'flat_top': o.get('flat_top', True), 'rolls': o.get('rolls', False)}
                   for o in objects}
        # Phase 4: identify objects by SIGHT with a vision-language model — used
        # when the scene asks for it (set VLM_VISION=0 to force the catalog).
        vision = None
        if getattr(scene, 'use_vision', True) and os.environ.get("VLM_VISION", "1") != "0":
            try:
                from vision import VisionIdentifier
                from groq import Groq
                vision = VisionIdentifier(Groq(api_key=os.environ.get("GROQ_API_KEY")))
                print("👁️  Vision identification ON — the robot recognises objects "
                      "by sight (first look is slower).")
            except Exception as e:
                print(f"👁️  Vision unavailable ({e}); using the catalog instead.")
        perception = Perception(camera, catalog, vision=vision)
        controller.start(scene=scene, robot=robot, perception=perception)

    print("✅ Simulated camera ready — the 'Robot Camera' window shows its view.")

    interactive = max_iterations is None
    cmd_q = queue.Queue()
    t = None
    if interactive:
        try:
            voice = Voice()
        except Exception as e:
            voice = None
            print(f"🎤 Voice disabled ({e}) — type your commands instead.")
            log.exception("VOICE INIT FAILED")
        if voice is not None and voice.available:
            print("🎤 Voice ready — press Enter at the prompt to speak a command.")
        t = threading.Thread(target=input_thread, args=(cmd_q, voice), daemon=True)
        t.start()

    iteration = 0
    try:
        while True:
            # 1. Handle a typed/spoken command ON THE MAIN THREAD. Perception +
            #    planning do pybullet + network work; running them here (not in the
            #    input thread) keeps all pybullet single-threaded -> no GUI crash.
            if interactive:
                try:
                    text = cmd_q.get_nowait()
                    if text is None:
                        break
                    if text.strip().lower() == 'skills':
                        controller.report_skills()   # show what it has learned
                    else:
                        controller.submit_command(text)
                except queue.Empty:
                    pass
                except Exception as e:
                    print(f"⚠️  Couldn't handle that command ({e}). Try rephrasing.")
                    log.exception("COMMAND HANDLING FAILED")

            # 2. Advance the controller + physics.
            try:
                target_pos, grip = controller.get_command(current_pos=robot.current_pos)
                careful = controller.last_careful
                robot.move_to(target_pos if target_pos is not None else robot.current_pos,
                              careful=careful)
                if grip is not None:
                    robot.set_gripper(grip, force=controller.last_grip_force)
                if iteration % CAMERA_EVERY == 0:
                    rgb = camera.capture()
                    if show_camera:
                        camera.show(rgb)
                    elif iteration == 0:
                        print(f"   camera.capture() -> image {rgb.shape} OK")
                for _ in range(SUBSTEPS):
                    robot.step()
            except Exception as e:
                print(f"⚠️  Execution hiccup (continuing): {e}")
                log.exception("EXECUTION HICCUP at iteration %d", iteration)

            iteration += 1
            if max_iterations is not None and iteration >= max_iterations:
                print(f"Reached max iterations ({max_iterations}). Exiting.")
                break
            if interactive and not t.is_alive() and cmd_q.empty():
                break
            time.sleep(1. / 240.)

    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        camera.close()
        controller.stop()
        robot.disconnect()


if __name__ == "__main__":
    # Optional: --scenario <factory|painter>  (default factory)
    scenario = "factory"
    if "--scenario" in sys.argv:
        i = sys.argv.index("--scenario")
        if i + 1 < len(sys.argv):
            scenario = sys.argv[i + 1]

    if "--test" in sys.argv:
        # Headless: verify the scene spawns and the camera renders. No windows.
        main(connection_mode=p.DIRECT, max_iterations=10, show_camera=False,
             scenario=scenario)
    else:
        main(connection_mode=p.GUI, scenario=scenario)
