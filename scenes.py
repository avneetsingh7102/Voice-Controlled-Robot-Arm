"""Presentation scenarios — each a different world for the SAME brain.

  builder : wooden blocks         -> "build a tower"            (clean stacking)
  sorter  : colored blocks + zones-> "sort everything into its zone"
  kitchen : YCB food + a bin      -> "put all the food in the bin"

Every scene matches the Scene interface the controller expects: build() returns
the objects list, plus self.objects / self.zones / self.surface_z and
sync_positions(). `use_vision` says whether to identify objects by sight (VLM) or
trust ground truth — blocks/sorting stay reliable on ground truth; the kitchen
shows off vision on real objects.
"""

import os
import pybullet as p
try:
    # YCB meshes are only needed for the kitchen scene. Guard the import so the
    # primitive scenes (sorter/builder/painter) still run where the package /
    # meshes aren't installed — e.g. a lightweight cloud demo.
    from pybullet_object_models import ycb_objects
except Exception:
    ycb_objects = None

TABLE_TOP = 0.12

_ZONE_RGBA = {
    'red':    [0.85, 0.15, 0.15, 0.6], 'yellow': [0.90, 0.80, 0.15, 0.6],
    'blue':   [0.20, 0.40, 0.85, 0.6], 'green':  [0.20, 0.70, 0.25, 0.6],
    'bin':    [0.40, 0.40, 0.45, 0.7],
}


def _build_table():
    half = [0.32, 0.5, TABLE_TOP / 2]
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.55, 0.55, 0.58, 1])
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
    p.createMultiBody(0, col, vis, basePosition=[0.47, 0.0, TABLE_TOP / 2])


def _build_zone(color, x, y, half=0.07, label=None):
    rgba = _ZONE_RGBA.get(color, [0.5, 0.5, 0.5, 0.6])
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half, half, 0.004], rgbaColor=rgba)
    p.createMultiBody(0, -1, vis, basePosition=[x, y, TABLE_TOP + 0.004])
    try:
        p.addUserDebugText(label or f"{color.upper()} ZONE",
                           [x, y, TABLE_TOP + 0.06], rgba[:3], 1.0)
    except Exception:
        pass


def _spawn_cube(half, rgba, x, y, mass=0.2):
    vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[half, half, half], rgbaColor=rgba)
    col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[half, half, half])
    return p.createMultiBody(mass, col, vis,
                             basePosition=[x, y, TABLE_TOP + half + 0.002])


class _BaseScene:
    use_vision = True

    def __init__(self):
        self.objects = []
        self.zones = []
        self.surface_z = TABLE_TOP

    def _set_camera(self):
        try:
            p.resetDebugVisualizerCamera(1.6, 50, -35, [0.42, 0.0, 0.15])
        except Exception:
            pass

    def sync_positions(self):
        for o in self.objects:
            pos, _ = p.getBasePositionAndOrientation(o['id'])
            o['position'] = [round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)]
        return self.objects


class BuilderScene(_BaseScene):
    """Wooden blocks of decreasing size — for clean tower building."""
    use_vision = False
    _BLOCKS = [  # (half_size, color, rgba, x, y) — biggest first
        (0.045, 'red',    [0.80, 0.25, 0.20, 1], 0.46, -0.20),
        (0.038, 'green',  [0.25, 0.60, 0.28, 1], 0.46, 0.06),
        (0.030, 'blue',   [0.25, 0.45, 0.85, 1], 0.46, 0.26),
        (0.024, 'yellow', [0.92, 0.80, 0.20, 1], 0.63, -0.06),
    ]

    def build(self):
        self._set_camera()
        _build_table()
        for half, color, rgba, x, y in self._BLOCKS:
            oid = _spawn_cube(half, rgba, x, y)
            self.objects.append({
                'id': oid, 'color': color, 'shape': 'block', 'size': half,
                'flat_top': True, 'rolls': False,
                'position': [x, y, round(TABLE_TOP + half, 3)]})
        print(f"✅ Builder scene: {len(self.objects)} wooden blocks "
              f"(say 'build a tower').")
        return self.objects


class SorterScene(_BaseScene):
    """A PILE of colored blocks + four big colored buckets — a real sorting JOB.

    Say "your job is to sort everything into its colour bucket" and the robot will
    keep going (pick → place → re-check) until none are left to sort. Blocks are
    laid out SIDE BY SIDE inside each bucket (no stacking), so a big pile sorts
    cleanly and nothing topples. Or give a condition: "your job is to put all the
    red and blue ones in their buckets".
    """
    use_vision = False
    HALF = 0.025              # block half-size (small so many fit in a bucket)
    ZONE_HALF = 0.085         # bucket half-size (big enough to hold a grid of blocks)
    _RGBA = {
        'red':    [0.80, 0.25, 0.20, 1], 'blue':   [0.25, 0.45, 0.85, 1],
        'yellow': [0.92, 0.80, 0.20, 1], 'green':  [0.25, 0.65, 0.30, 1],
    }
    _COLS = (0.46, 0.56, 0.66)                       # x columns (in reach)
    _ROWS = (-0.28, -0.14, 0.0, 0.14, 0.28)          # y rows (in reach)
    # Four big buckets near the robot, one per colour, spaced so they don't overlap.
    _ZONES = [('red', (0.32, -0.27)), ('blue', (0.32, -0.09)),
              ('yellow', (0.32, 0.09)), ('green', (0.32, 0.27))]

    @property
    def _OBJS(self):
        """A big pile laid out on a grid, colours cycling — a long sorting job."""
        colours = list(self._RGBA)
        pile, i = [], 0
        for x in self._COLS:
            for y in self._ROWS:
                pile.append((self.HALF, colours[i % len(colours)], x, y))
                i += 1
        return pile

    def build(self):
        self._set_camera()
        _build_table()
        for color, (x, y) in self._ZONES:
            _build_zone(color, x, y, half=self.ZONE_HALF, label=f"{color.upper()} BUCKET")
            self.zones.append({'color': color, 'position': [x, y, TABLE_TOP],
                               'half': self.ZONE_HALF})
        for half, color, x, y in self._OBJS:
            oid = _spawn_cube(half, self._RGBA[color], x, y)
            self.objects.append({
                'id': oid, 'color': color, 'shape': 'block', 'size': half,
                'flat_top': True, 'rolls': False,
                'position': [x, y, round(TABLE_TOP + half, 3)]})
        print(f"✅ Sorter scene: {len(self.objects)} colored blocks, "
              f"{len(self.zones)} buckets (say "
              f"'your job is to sort everything into its bucket').")
        return self.objects


class KitchenScene(_BaseScene):
    """Real YCB food items + a bin — for clearing the table (vision ON)."""
    use_vision = True
    _ITEMS = [
        ('YcbTomatoSoupCan',  'red',    'soup can',       True,  False),
        ('YcbGelatinBox',     'red',    'gelatin box',    True,  False),
        ('YcbBanana',         'yellow', 'banana',         False, True),
        ('YcbMustardBottle',  'yellow', 'mustard bottle', False, False),
    ]
    _LAYOUT = [(0.48, -0.22), (0.48, 0.0), (0.48, 0.22), (0.64, 0.0)]

    def build(self):
        self._set_camera()
        _build_table()
        _build_zone('bin', 0.34, 0.0, half=0.12, label="BIN")
        self.zones.append({'color': 'bin', 'position': [0.34, 0.0, TABLE_TOP]})
        if ycb_objects is None:
            raise RuntimeError("The kitchen scene needs the 'pybullet_object_models' "
                               "package (YCB meshes); it isn't installed here.")
        dp = ycb_objects.getDataPath()
        for (folder, color, shape, flat_top, rolls), (x, y) in zip(self._ITEMS, self._LAYOUT):
            path = os.path.join(dp, folder, 'model.urdf')
            try:
                oid = p.loadURDF(path, [x, y, TABLE_TOP + 0.25])
            except Exception as e:
                print(f"  (could not load {folder}: {e})")
                continue
            lo, hi = p.getAABB(oid)
            half_h = max((hi[2] - lo[2]) / 2, 0.02)
            p.resetBasePositionAndOrientation(
                oid, [x, y, TABLE_TOP + half_h + 0.002], [0, 0, 0, 1])
            self.objects.append({
                'id': oid, 'color': color, 'shape': shape, 'size': round(half_h, 3),
                'flat_top': flat_top, 'rolls': rolls,
                'position': [x, y, round(TABLE_TOP + half_h, 3)]})
        print(f"✅ Kitchen scene: {len(self.objects)} food items + bin "
              f"(say 'put all the food in the bin').")
        return self.objects
