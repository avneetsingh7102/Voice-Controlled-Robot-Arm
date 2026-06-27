import numpy as np


class Perception:
    """Builds the scene the robot UNDERSTANDS from its camera.

      - WHICH objects are present + their identity: from the segmentation mask
        (each pixel tagged with the body it belongs to). Only ids in the catalog
        count as graspable objects — so the table, conveyor, drop zones, robot
        and floor are ignored automatically.
      - WHERE each object is: back-project its centroid pixel through the depth
        buffer into a 3D world position (real measurement from the sensor).
      - COLOUR / SHAPE / SIZE: from the known catalog keyed by id — the robot
        recognises the object, so it knows these (textured YCB colours don't
        render reliably in the perception view, so a catalog is the robust path).
    """

    def __init__(self, camera, catalog, vision=None):
        self.camera = camera
        self.catalog = catalog  # {body_id: {'color':.., 'shape':.., 'size':..}}
        # Optional VisionIdentifier: when present, WHAT each object is (colour,
        # shape, flat_top, rolls) comes from LOOKING at it; the catalog is only a
        # fallback. Position still comes from depth, size from geometry/catalog.
        self.vision = vision

    def perceive(self):
        """Capture + identify in one go (used standalone/in tests). In the live
        app these are split (capture on the pybullet thread, identify in the
        background) via capture() + identify()."""
        return self.identify(*self.capture())

    def capture(self):
        """The pybullet part: render and locate each manipulable object (which
        pixels, where in 3D, image bbox). MUST run on the main thread. Returns
        (rgb, regions) to hand to identify()."""
        rgb, depth, seg, view, proj = self.camera.capture_full()
        h, w = seg.shape
        inv = np.linalg.inv(
            np.asarray(proj).reshape(4, 4, order='F')
            @ np.asarray(view).reshape(4, 4, order='F')
        )
        body = np.where(seg >= 0, seg & ((1 << 24) - 1), -1)

        # First pass: locate each object the camera can SEE (which pixels, where
        # in 3D, its image bounding box) — independent of what it is.
        regions = []
        for oid in np.unique(body):
            oid = int(oid)
            if oid < 0:
                continue
            # The catalog's body ids mark which bodies are MANIPULABLE objects
            # (vs the table/robot/floor/drop-zones). Identity still comes from
            # vision; the catalog is just the "these are the things on the table"
            # gate plus an identity fallback.
            if self.catalog and oid not in self.catalog:
                continue
            ys, xs = np.where(body == oid)
            if len(xs) < 5:
                continue
            u, v = int(round(xs.mean())), int(round(ys.mean()))
            d = float(depth[v, u])
            pos = self._pixel_to_world(u, v, d, w, h, inv)
            regions.append({
                'id': oid, 'u': u, 'v': v, 'pos': pos, 'pixels': int(len(xs)),
                'bbox': (int(xs.min()), int(ys.min()),
                         int(xs.max()), int(ys.max())),
                'depth': depth, 'w': w, 'h': h, 'inv': inv,
            })
        return rgb, regions

    def identify(self, rgb, regions):
        """The non-pybullet part: ask the VLM what each object IS (cached, falls
        back to the catalog), and assemble the world objects. Safe to run off the
        main thread — it only does a network call + math."""
        ident = {}
        if self.vision is not None and regions:
            ident = self.vision.identify_all(rgb, regions)

        seen = []
        for r in regions:
            oid = r['id']
            cat = (self.catalog or {}).get(oid, {})
            vis = ident.get(oid, {})
            if not cat and not vis:
                continue   # unknown object the VLM also couldn't read — skip
            size = cat.get('size', self._estimate_size(r))
            center_z = max(r['pos'][2] - size, size)
            seen.append({
                'id': oid,
                'color': vis.get('color', cat.get('color', 'unknown')),
                'shape': vis.get('shape', cat.get('shape', 'object')),
                'size': size,
                'flat_top': vis.get('flat_top', cat.get('flat_top', True)),
                'rolls': vis.get('rolls', cat.get('rolls', False)),
                'position': [round(float(r['pos'][0]), 3),
                             round(float(r['pos'][1]), 3),
                             round(float(center_z), 3)],
                'pixels': r['pixels'],
                'seen_by': 'vision' if vis else 'catalog',
            })
        return seen

    def _estimate_size(self, region):
        """Rough half-height (m) from the object's vertical pixel extent, for
        objects with no catalog entry. Back-projects the top and bottom of the
        bounding box and halves the world-space distance."""
        x0, y0, x1, y1 = region['bbox']
        u, depth = region['u'], region['depth']
        w, h, inv = region['w'], region['h'], region['inv']
        try:
            top = self._pixel_to_world(u, y0, float(depth[y0, u]), w, h, inv)
            bot = self._pixel_to_world(u, y1, float(depth[y1, u]), w, h, inv)
            half = abs(float(top[2]) - float(bot[2])) / 2.0
            return round(max(0.02, min(half, 0.15)), 3)
        except Exception:
            return 0.03

    @staticmethod
    def _pixel_to_world(u, v, d, w, h, inv):
        """Back-project a pixel (u,v) at depth d into a 3D world point."""
        x = (2.0 * u / w) - 1.0
        y = 1.0 - (2.0 * v / h)
        z = 2.0 * d - 1.0
        world = inv @ np.array([x, y, z, 1.0])
        return world[:3] / world[3]
