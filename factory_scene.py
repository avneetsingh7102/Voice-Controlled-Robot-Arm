"""
Workshop sorting scene: real YCB workshop/building tools on a worktable, colored
drop zones, a conveyor strip, and a nicer camera angle.

Interface matches Scene (build() -> objects list, sync_positions()), plus:
  - self.zones      : [{'color', 'position'}]  drop-zone targets
  - self.surface_z  : table-top height (the 'floor' objects rest on)

Color/shape come from a KNOWN catalog (the robot recognises the object); only the
position is measured from the camera by perception.
"""

import os
import pybullet as p
from pybullet_object_models import ycb_objects

TABLE_TOP = 0.12   # height of the worktable surface

# (YCB folder, known colour, friendly name, flat_top, rolls)
#   flat_top = can you safely stack something ON it?
#   rolls    = is it round/curved and likely to roll or tip (unstable base)?
_ITEMS = [
    ('YcbHammer',      'yellow', 'hammer',      False, True),
    ('YcbPowerDrill',  'red',    'power drill', False, False),
    ('YcbScissors',    'blue',   'scissors',    False, False),
    ('YcbMediumClamp', 'blue',   'clamp',       False, False),
    ('YcbFoamBrick',   'red',    'foam brick',  True,  False),
]
# where each object sits on the table (within the arm's reach)
_LAYOUT = [(0.48, -0.22), (0.48, 0.0), (0.48, 0.22),
           (0.64, -0.14), (0.64, 0.14)]
# colored drop zones (nearer the robot)
_ZONES = [('red', (0.34, -0.26)), ('yellow', (0.34, 0.0)), ('blue', (0.34, 0.26))]
_ZONE_RGBA = {'red':   [0.85, 0.15, 0.15, 0.6],
              'yellow':[0.90, 0.80, 0.15, 0.6],
              'blue':  [0.20, 0.40, 0.85, 0.6]}


class FactoryScene:
    # Tools are hard for the VLM to recognise from raw meshes (it guesses
    # "brown box", "orange bottle"...), so trust the ground-truth catalog names
    # instead — the robot KNOWS it's a hammer/drill/scissors/clamp/foam brick.
    use_vision = False

    def __init__(self):
        self.objects = []
        self.zones = []
        self.surface_z = TABLE_TOP

    def build(self):
        self._set_camera()
        self._build_table_and_belt()
        self._build_zones()
        self._build_objects()
        print(f"✅ Workshop scene: {len(self.objects)} tools, "
              f"{len(self.zones)} drop zones, table top z={TABLE_TOP:.2f}")
        return self.objects

    def _set_camera(self):
        try:
            p.resetDebugVisualizerCamera(1.6, 50, -35, [0.42, 0.0, 0.15])
        except Exception:
            pass

    def _build_table_and_belt(self):
        half = [0.32, 0.5, TABLE_TOP / 2]
        vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                  rgbaColor=[0.55, 0.55, 0.58, 1])
        col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        p.createMultiBody(0, col, vis, basePosition=[0.47, 0.0, TABLE_TOP / 2])
        # decorative conveyor strip on the table
        belt = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.16, 0.5, 0.004],
                                   rgbaColor=[0.15, 0.15, 0.15, 1])
        p.createMultiBody(0, -1, belt, basePosition=[0.64, 0.0, TABLE_TOP + 0.004])

    def _build_zones(self):
        for color, (x, y) in _ZONES:
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.07, 0.07, 0.004],
                                      rgbaColor=_ZONE_RGBA[color])
            p.createMultiBody(0, -1, vis, basePosition=[x, y, TABLE_TOP + 0.004])
            self.zones.append({'color': color, 'position': [x, y, TABLE_TOP]})
            try:
                p.addUserDebugText(f"{color.upper()} ZONE", [x, y, TABLE_TOP + 0.06],
                                   _ZONE_RGBA[color][:3], 1.0)
            except Exception:
                pass

    def _build_objects(self):
        dp = ycb_objects.getDataPath()
        for (folder, color, shape, flat_top, rolls), (x, y) in zip(_ITEMS, _LAYOUT):
            path = os.path.join(dp, folder, 'model.urdf')
            try:
                oid = p.loadURDF(path, [x, y, TABLE_TOP + 0.25])
            except Exception as e:
                print(f"  (could not load {folder}: {e})")
                continue
            lo, hi = p.getAABB(oid)
            half_h = max((hi[2] - lo[2]) / 2, 0.02)
            # rest it on the table at the right height
            p.resetBasePositionAndOrientation(
                oid, [x, y, TABLE_TOP + half_h + 0.002], [0, 0, 0, 1])
            self.objects.append({
                'id': oid, 'color': color, 'shape': shape,
                'size': round(half_h, 3), 'flat_top': flat_top, 'rolls': rolls,
                'position': [x, y, round(TABLE_TOP + half_h, 3)],
            })

    def sync_positions(self):
        for o in self.objects:
            pos, _ = p.getBasePositionAndOrientation(o['id'])
            o['position'] = [round(pos[0], 4), round(pos[1], 4), round(pos[2], 4)]
        return self.objects
