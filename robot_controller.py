import pybullet as p
import pybullet_data
import numpy as np
import time

class RobotController:
    def __init__(self, connection_mode=p.GUI):
        p.connect(connection_mode, options="--background_color_red=0.1 --background_color_green=0.1 --background_color_blue=0.1")
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1./240.)
        # IMPORTANT: keep real-time OFF. We advance physics ourselves with
        # step() every loop. Real-time mode (1) spawns a background physics
        # thread that races with our main-thread calls (grasp constraints,
        # getLinkState, camera) and segfaults the GUI on macOS
        # ("Python quit unexpectedly"). Single-threaded = stable.
        p.setRealTimeSimulation(0)
        p.loadURDF("plane.urdf")

        # Load robot with gripper (franka panda has built-in gripper)
        self.robot = p.loadURDF(
            "franka_panda/panda.urdf",
            [0, 0, 0],
            useFixedBase=True
        )

        self.num_joints = p.getNumJoints(self.robot)
        self.end_effector = 11   # panda end effector index
        self.finger_joint1 = 9   # left finger
        self.finger_joint2 = 10  # right finger

        # Gripper limits
        self.gripper_open   = 0.04  # meters
        self.gripper_closed = 0.0   # meters

        # Workspace
        self.x_range = (-0.5, 0.5)
        self.y_range = (-0.5, 0.5)
        self.z_range = (0.1, 0.8)

        self.current_pos    = [0.3, 0.0, 0.5]  # starting pos
        self.smoothing      = 0.3  # lower = smoother, more deliberate approach

        # Magic-grasp state: when the gripper closes near an object we weld it
        # to the hand with a fixed constraint so it can actually be carried.
        self.grasp_constraint = None
        self.grasped_object   = None
        self.grasp_range      = 0.12  # meters: how close the hand must be to grab

        self._reset_arm()

        print(f"✅ Panda robot loaded with gripper!")
        print(f"   Total joints: {self.num_joints}")

    def _reset_arm(self):
        """Put arm in neutral position at start"""
        neutral = [0, -0.3, 0, -2.0, 0, 1.8, 0.8]
        for i, angle in enumerate(neutral):
            p.resetJointState(self.robot, i, angle)

    def move_to(self, target_pos, careful=False):
        """Smooth interpolation toward target, solved with inverse kinematics.
        `careful=True` slows the arm down for soft, precise placements."""
        smoothing = 0.10 if careful else self.smoothing
        max_vel   = 0.45 if careful else 2.0

        self.current_pos[0] += (target_pos[0] - self.current_pos[0]) * smoothing
        self.current_pos[1] += (target_pos[1] - self.current_pos[1]) * smoothing
        self.current_pos[2] += (target_pos[2] - self.current_pos[2]) * smoothing

        joint_angles = p.calculateInverseKinematics(
            self.robot,
            self.end_effector,
            self.current_pos,
            maxNumIterations=200,    # higher = more precise placement
            residualThreshold=1e-4,  # tighter convergence
        )

        for i in range(7):
            p.setJointMotorControl2(
                bodyIndex=self.robot,
                jointIndex=i,
                controlMode=p.POSITION_CONTROL,
                targetPosition=joint_angles[i],
                force=500,
                maxVelocity=max_vel,
            )

    def set_gripper(self, grip_value, force=100):
        """Move the two gripper fingers (0.0 = open, 1.0 = closed).
        `force` is the squeeze strength — lower = gentler on soft/fragile items.
        Grasping/releasing objects is handled separately (by identity) via
        grasp_object()/release() so we pick the RIGHT object, not the nearest."""
        finger_pos = np.interp(
            grip_value,
            [0.0, 1.0],
            [self.gripper_open, self.gripper_closed]
        )
        for finger_joint in [self.finger_joint1, self.finger_joint2]:
            p.setJointMotorControl2(
                bodyIndex=self.robot,
                jointIndex=finger_joint,
                controlMode=p.POSITION_CONTROL,
                targetPosition=finger_pos,
                force=force
            )

    def get_end_effector_pos(self):
        """Actual world position of the gripper (not the commanded target)."""
        return list(p.getLinkState(self.robot, self.end_effector)[0])

    def grasp_object(self, obj_id, max_dist=0.2):
        """Grab a SPECIFIC object by id (not whatever is nearest). Returns True
        on success. If already holding a different object, drops it first."""
        if self.grasp_constraint is not None:
            if self.grasped_object == obj_id:
                return True
            self.release()
        ee_pos, ee_orn = p.getLinkState(self.robot, self.end_effector)[:2]
        opos, oorn = p.getBasePositionAndOrientation(obj_id)
        d = ((ee_pos[0] - opos[0]) ** 2 +
             (ee_pos[1] - opos[1]) ** 2 +
             (ee_pos[2] - opos[2]) ** 2) ** 0.5
        if d > max_dist:
            return False
        self._weld(obj_id, ee_pos, ee_orn, opos, oorn)
        return True

    def grasp_nearest(self, object_ids):
        """Fallback only: grab the nearest in-range object (used when the plan
        didn't say which object to pick)."""
        if self.grasp_constraint is not None:
            return
        ee_pos, ee_orn = p.getLinkState(self.robot, self.end_effector)[:2]
        nearest, best = None, 1e9
        for oid in object_ids:
            opos, _ = p.getBasePositionAndOrientation(oid)
            d = ((ee_pos[0] - opos[0]) ** 2 +
                 (ee_pos[1] - opos[1]) ** 2 +
                 (ee_pos[2] - opos[2]) ** 2) ** 0.5
            if d < best:
                best, nearest = d, oid
        if nearest is not None and best <= self.grasp_range:
            opos, oorn = p.getBasePositionAndOrientation(nearest)
            self._weld(nearest, ee_pos, ee_orn, opos, oorn)

    def _weld(self, obj_id, ee_pos, ee_orn, opos, oorn):
        """Attach an object to the hand at its current relative pose."""
        inv_pos, inv_orn = p.invertTransform(ee_pos, ee_orn)
        rel_pos, rel_orn = p.multiplyTransforms(inv_pos, inv_orn, opos, oorn)
        self.grasp_constraint = p.createConstraint(
            self.robot, self.end_effector, obj_id, -1,
            p.JOINT_FIXED, [0, 0, 0],
            parentFramePosition=rel_pos,
            childFramePosition=[0, 0, 0],
            parentFrameOrientation=rel_orn,
            childFrameOrientation=[0, 0, 0, 1],
        )
        self.grasped_object = obj_id

    def held_has_support(self):
        """True once the carried object is resting on SOMETHING other than the
        gripper (it has touched down). Lets us release at real contact instead of
        dropping from a guessed height — works for any object size, so placement
        precision survives swapping objects/scenes."""
        if self.grasped_object is None:
            return False
        for c in p.getContactPoints(bodyA=self.grasped_object):
            if c[2] != self.robot:          # bodyB is not the arm → it landed
                return True
        return False

    def release(self):
        """Let go of whatever is currently held."""
        if self.grasp_constraint is not None:
            p.removeConstraint(self.grasp_constraint)
            self.grasp_constraint = None
            self.grasped_object = None

    def step(self):
        p.stepSimulation()

    def disconnect(self):
        p.disconnect()


# ---- TEST IT ----
if __name__ == "__main__":
    robot = RobotController()

    print("✅ Moving robot to test positions...")

    test_positions = [
        [0.3,  0.0, 0.5],   # center up
        [0.4,  0.2, 0.2],   # right forward low
        [-0.3, 0.0, 0.4],   # left mid
    ]

    for pos in test_positions:
        print(f"Moving to: {pos}")
        for _ in range(200):
            robot.move_to(pos)
            robot.step()
            time.sleep(1./240.)
        time.sleep(0.5)

    print("✅ Test complete!")
    robot.disconnect()
