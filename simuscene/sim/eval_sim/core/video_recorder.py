"""
Headless video recorder for MuJoCo simulation.
Uses mujoco.Renderer with EGL backend for GPU-accelerated offscreen rendering.
Saves as mp4 via imageio-ffmpeg (libx264, yuv420p).
"""

import numpy as np
from pathlib import Path
from typing import Optional

import mujoco


class VideoRecorder:
    """
    Records MuJoCo simulation frames to mp4.
    Requires MUJOCO_GL=egl (set before importing mujoco).

    Usage:
        recorder = VideoRecorder(model, width=1280, height=720)
        recorder.setup_camera_from_scene(data)
        recorder.capture_frame(data)  # initial frame
        for step in range(n_steps):
            mujoco.mj_step(model, data)
            recorder.capture_frame(data)
        recorder.save("output.mp4")
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        camera_distance: Optional[float] = None,
        camera_lookat: Optional[np.ndarray] = None,
    ):
        self.model = model
        self.width = width
        self.height = height
        self.fps = fps
        self.frames = []

        self.renderer = mujoco.Renderer(model, height=height, width=width)

        # Camera setup
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE

        if camera_lookat is not None:
            self.camera.lookat[:] = camera_lookat
        else:
            self.camera.lookat[:] = [0, 0, 0]

        if camera_distance is not None:
            self.camera.distance = camera_distance
        else:
            self.camera.distance = model.stat.extent * 2.0

        self.camera.azimuth = 135
        self.camera.elevation = -25

    def setup_camera_from_scene(
        self,
        data: mujoco.MjData,
        azimuth: float = 135,
        elevation: float = -25,
        distance_scale: float = 2.0,
    ):
        """Auto-setup camera to see all objects."""
        n_bodies = self.model.nbody
        if n_bodies <= 1:
            return

        positions = data.xpos[1:]  # skip world body
        if len(positions) == 0:
            return

        center = positions.mean(axis=0)
        extent = np.max(np.linalg.norm(positions - center, axis=1))
        extent = max(extent, 0.5)

        self.camera.lookat[:] = center
        self.camera.distance = extent * distance_scale
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation

    def setup_camera_from_intrinsics(
        self,
        data: mujoco.MjData,
        intrinsics: np.ndarray,
        img_h: int,
        img_w: int,
        meshes=None,
    ):
        """Setup camera to match depth-intrinsics based visualization camera.

        The visualization uses an identity camera (at origin) in p3d space
        with perspective projection from depth intrinsics.

        Since mesh vertices are in world space (p3d: X-right, Y-down, Z-forward)
        and body origins are at [0,0,0], we compute scene center from mesh
        bounding boxes, not from body positions.

        MuJoCo orbit camera convention (Z-up):
            cam_pos = lookat + dist * [cos(elev)*sin(azim), -cos(elev)*cos(azim), sin(elev)]

        Args:
            data: MuJoCo data
            intrinsics: (3,3) normalized camera intrinsic matrix
            img_h: image height
            img_w: image width
            meshes: list of LoadedMesh objects (for computing true scene center)
        """
        # Compute scene center from actual mesh bounding boxes (world space)
        if meshes and len(meshes) > 0:
            all_mins = np.array([m.bounding_box_min for m in meshes])
            all_maxs = np.array([m.bounding_box_max for m in meshes])
            scene_min = all_mins.min(axis=0)
            scene_max = all_maxs.max(axis=0)
            center = (scene_min + scene_max) / 2.0
        else:
            # Fallback to body positions
            positions = data.xpos[1:]
            if len(positions) == 0:
                return
            center = positions.mean(axis=0)

        dist = np.linalg.norm(center)
        if dist < 0.1:
            dist = 2.0

        # Camera at origin looking at scene center
        # MuJoCo orbit: cam = lookat + dist * [cos(e)*sin(a), -cos(e)*cos(a), sin(e)]
        # We want cam = [0,0,0], so:
        #   cos(e)*sin(a) = -center[0]/dist
        #   -cos(e)*cos(a) = -center[1]/dist  =>  cos(e)*cos(a) = center[1]/dist
        #   sin(e) = -center[2]/dist
        dx = -center[0] / dist
        dy = center[1] / dist
        dz = -center[2] / dist

        elevation_rad = np.arcsin(np.clip(dz, -1, 1))
        cos_elev = np.cos(elevation_rad)
        if abs(cos_elev) > 1e-6:
            azimuth_rad = np.arctan2(dx / cos_elev, dy / cos_elev)
        else:
            azimuth_rad = 0.0

        self.camera.lookat[:] = center
        self.camera.distance = dist
        self.camera.azimuth = np.degrees(azimuth_rad)
        self.camera.elevation = np.degrees(elevation_rad)

        # Set fovy from intrinsics
        fy_norm = float(intrinsics[1, 1])
        if fy_norm > 0:
            fovy_deg = 2.0 * np.degrees(np.arctan(0.5 / fy_norm))
            self.model.vis.global_.fovy = fovy_deg

        print(f"Camera from intrinsics: lookat={center}, dist={dist:.2f}, "
              f"azim={self.camera.azimuth:.1f}, elev={self.camera.elevation:.1f}, "
              f"fovy={self.model.vis.global_.fovy:.1f}")

    def capture_frame(self, data: mujoco.MjData):
        """Render current state and store frame."""
        self.renderer.update_scene(data, camera=self.camera)
        frame = self.renderer.render().copy()
        self.frames.append(frame)

    def save(self, path, cleanup: bool = True):
        """Save captured frames as mp4."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if not self.frames:
            print("VideoRecorder: no frames captured, skipping save")
            return

        try:
            import imageio
            writer = imageio.get_writer(
                str(path),
                fps=self.fps,
                codec="libx264",
                pixelformat="yuv420p",
                output_params=["-pix_fmt", "yuv420p"],
            )
            for frame in self.frames:
                writer.append_data(frame)
            writer.close()
        except ImportError:
            # Last resort: save as raw numpy
            npy_path = path.with_suffix(".npy")
            np.save(str(npy_path), np.stack(self.frames))
            print(f"VideoRecorder: imageio not available, saved raw frames to {npy_path}")
            print("  Install: pip install imageio[ffmpeg]")
            if cleanup:
                self.frames = []
            return

        n_frames = len(self.frames)
        duration = n_frames / self.fps
        print(f"Video saved: {path} ({n_frames} frames, {duration:.1f}s, {self.width}x{self.height})")

        if cleanup:
            self.frames = []

    def close(self):
        """Release renderer resources."""
        self.renderer.close()
        self.frames = []
