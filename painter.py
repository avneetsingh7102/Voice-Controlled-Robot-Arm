"""Painter capability (Phase 6 scenario) — the arm traces a shape on a canvas.

Unlike pick-and-place, this is a TRACE motion: the arm follows a path with the
"pen down" and leaves brush strokes behind. Each stroke segment is a thin
coloured box (a real visual body), so the drawing renders in the GUI, in the
camera, and from any angle — and persists. The brain just picks a shape name;
this module turns it into a precise stroke path and drives the arm along it.
"""

import math
import pybullet as p

from runlog import get_log

log = get_log("robot.painter")


# ---- shape library: each returns a list of STROKES; each stroke is a list of
# (x, y) points in a normalized [-1, 1] canvas frame. -------------------------
def star_points(n=5):
    outer = [(math.cos(math.radians(90 + i * 360.0 / n)),
              math.sin(math.radians(90 + i * 360.0 / n))) for i in range(n)]
    order = [0, 2, 4, 1, 3, 0]            # pentagram: one continuous stroke
    return [[outer[k] for k in order]]


def square_points():
    return [[(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]]


def triangle_points():
    return [[(0, 1), (-0.87, -0.5), (0.87, -0.5), (0, 1)]]


def heart_points(samples=48):
    pts = []
    for i in range(samples + 1):
        t = 2 * math.pi * i / samples
        x = 16 * math.sin(t) ** 3
        y = (13 * math.cos(t) - 5 * math.cos(2 * t)
             - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((x / 17.0, y / 17.0))
    return [pts]


SHAPES = {
    'star': star_points,
    'square': square_points,
    'triangle': triangle_points,
    'heart': heart_points,
}

COLORS = {
    'red': (0.85, 0.12, 0.12, 1), 'blue': (0.12, 0.3, 0.85, 1),
    'green': (0.12, 0.7, 0.2, 1), 'yellow': (0.95, 0.8, 0.1, 1),
    'purple': (0.6, 0.2, 0.8, 1), 'black': (0.1, 0.1, 0.1, 1),
}


class Painter:
    """Drives a robot arm to trace shapes on a flat canvas, leaving strokes."""

    def __init__(self, robot, center=(0.5, 0.0), size=0.13,
                 draw_z=0.012, pen_z=0.05, safe_z=0.28):
        self.robot = robot
        self.cx, self.cy = center
        self.size = size            # half-width of the drawing area (m)
        self.draw_z = draw_z        # height the strokes are painted at
        self.pen_z = pen_z          # gripper height while drawing
        self.safe_z = safe_z        # gripper height while moving pen-up

    def _world(self, nx, ny):
        return (self.cx + nx * self.size, self.cy + ny * self.size)

    # ---- used by the controller to drive painting through the normal pipeline --
    def world_strokes(self, shape):
        """Shape as a list of strokes in world coords (or [] if unknown)."""
        maker = SHAPES.get(shape)
        if maker is None:
            return []
        return [[self._world(nx, ny) for nx, ny in stroke] for stroke in maker()]

    @staticmethod
    def color_rgba(color):
        return COLORS.get(color, COLORS['red'])

    def segment(self, a, b, rgba):
        """Public: lay one brush stroke (used as each trace waypoint is reached)."""
        self._segment(a, b, rgba)

    def _move(self, x, y, z, max_iters=400, tol=0.02):
        """Drive the arm to (x,y,z); returns when reached or it gives up."""
        for _ in range(max_iters):
            self.robot.move_to([x, y, z], careful=True)
            for _ in range(4):
                self.robot.step()
            ee = self.robot.get_end_effector_pos()
            if ((ee[0] - x) ** 2 + (ee[1] - y) ** 2 + (ee[2] - z) ** 2) ** 0.5 < tol:
                return True
        return False

    def _segment(self, a, b, color, width=0.006):
        """Lay one brush stroke: a thin coloured box from a to b on the canvas."""
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        length = (dx * dx + dy * dy) ** 0.5
        if length < 1e-4:
            return
        yaw = math.atan2(dy, dx)
        vs = p.createVisualShape(p.GEOM_BOX,
                                 halfExtents=[length / 2 + width / 2, width / 2, 0.0015],
                                 rgbaColor=color)
        p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1,
                          baseVisualShapeIndex=vs,
                          basePosition=[(ax + bx) / 2, (ay + by) / 2, self.draw_z],
                          baseOrientation=p.getQuaternionFromEuler([0, 0, yaw]))

    def draw(self, shape, color='red', on_segment=None):
        """Trace `shape` in `color`. Returns the number of strokes laid."""
        maker = SHAPES.get(shape)
        if maker is None:
            log.warning("PAINT unknown shape %r", shape)
            print(f"   🖌️ I don't know how to paint a '{shape}'.")
            return 0
        rgba = COLORS.get(color, COLORS['red'])
        print(f"🖌️  Painting a {color} {shape}…")
        log.info("PAINT %s in %s", shape, color)
        segments = 0
        for stroke in maker():
            pts = [self._world(nx, ny) for nx, ny in stroke]
            self._move(pts[0][0], pts[0][1], self.safe_z)   # move over start
            self._move(pts[0][0], pts[0][1], self.pen_z)    # pen down
            prev = pts[0]
            for (x, y) in pts[1:]:
                self._move(x, y, self.pen_z)
                self._segment(prev, (x, y), rgba)
                segments += 1
                if on_segment:
                    on_segment(prev, (x, y))
                prev = (x, y)
            self._move(pts[-1][0], pts[-1][1], self.safe_z)  # pen up
        # Step back so the finished artwork is fully visible (not blocked by arm).
        self._move(self.cx, self.cy - 0.36, self.safe_z)
        print(f"   ✅ done — {segments} strokes.")
        return segments


class PaintScene:
    """A minimal 'scene' for the painter robot — no graspable objects, just a
    canvas. Satisfies the controller's scene interface (objects/zones/sync)."""

    def __init__(self):
        self.objects = []
        self.zones = []
        self.surface_z = 0.01

    def sync_positions(self):
        return self.objects


def build_canvas(center=(0.5, 0.0), half=0.16):
    """A flat light board to paint on. Returns its body id."""
    vs = p.createVisualShape(p.GEOM_BOX, halfExtents=[half, half, 0.005],
                             rgbaColor=(0.93, 0.93, 0.9, 1))
    cs = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half, half, 0.005])
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=cs,
                             baseVisualShapeIndex=vs,
                             basePosition=[center[0], center[1], 0.005])
