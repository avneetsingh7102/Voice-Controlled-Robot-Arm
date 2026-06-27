import numpy as np
import pybullet as p

# cv2 is only used to display the camera window. It's optional: if OpenCV
# isn't installed, the sim still runs and captures images — it just won't
# pop up the separate "Robot Camera" window.
try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    cv2 = None
    _HAS_CV2 = False


class SimCamera:
    """A simulated camera — renders what the robot 'sees' from a fixed
    viewpoint over the table, and can show it in an OpenCV window.

    This is the eye the perception/identification step (and later the
    voice-driven arranging) will read from.
    """

    WINDOW = "Robot Camera"

    def __init__(self, width=400, height=300,
                 target=(0.53, 0.0, 0.03), distance=0.95,
                 yaw=90, pitch=-40, roll=0,
                 fov=60, near=0.05, far=3.0):
        self.width = width
        self.height = height

        self.view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=list(target),
            distance=distance,
            yaw=yaw, pitch=pitch, roll=roll,
            upAxisIndex=2,
        )
        self.proj = p.computeProjectionMatrixFOV(
            fov=fov, aspect=width / height, nearVal=near, farVal=far)

        # TinyRenderer is CPU-based but works reliably everywhere (incl. macOS),
        # which matters more than speed for a small throttled preview.
        self.renderer = p.ER_TINY_RENDERER
        self._window_open = False

    def capture(self):
        """Render the scene from the camera. Returns an HxWx3 RGB uint8 image."""
        rgb, _depth, _seg = self.capture_full()[:3]
        return rgb

    def capture_full(self):
        """Render everything the perception step needs:
          rgb  : HxWx3 uint8
          depth: HxW float (0..1, OpenGL depth buffer)
          seg  : HxW int  (each pixel = the body id it belongs to, -1 = background)
        plus the view/projection matrices (to back-project pixels to 3D)."""
        w, h, rgba, depth, seg = p.getCameraImage(
            self.width, self.height,
            viewMatrix=self.view,
            projectionMatrix=self.proj,
            renderer=self.renderer,
        )
        rgb = np.reshape(rgba, (h, w, 4))[:, :, :3].astype(np.uint8)
        depth = np.reshape(depth, (h, w)).astype(np.float32)
        seg = np.reshape(seg, (h, w)).astype(np.int32)
        return rgb, depth, seg, self.view, self.proj

    def show(self, rgb):
        """Display the latest camera image in a window (no-op if cv2 missing)."""
        if not _HAS_CV2:
            return
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.imshow(self.WINDOW, bgr)
        cv2.waitKey(1)
        self._window_open = True

    def close(self):
        if _HAS_CV2 and self._window_open:
            cv2.destroyWindow(self.WINDOW)
