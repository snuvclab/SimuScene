"""
Pose recorder module.
Records intermediate object poses during simulation for visualization/debugging.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np


@dataclass
class PoseFrame:
    """Single frame of poses for all objects."""
    timestep: int
    sim_time: float
    poses: Dict[str, np.ndarray]  # object_name -> 4x4 transform matrix


class PoseRecorder:
    """
    Records intermediate object poses during simulation.

    Saves poses as numpy file with structure:
    - 'timesteps': (N,) array of timesteps
    - 'sim_times': (N,) array of simulation times
    - 'object_names': list of object names
    - 'poses': (N, M, 4, 4) array of poses (N frames, M objects, 4x4 transform)
    """

    def __init__(self, record_every: int = 1):
        """
        Args:
            record_every: Record pose every N steps (default: 1 = every step)
        """
        self.record_every = record_every
        self.frames: List[PoseFrame] = []
        self._object_names: Optional[List[str]] = None

    def record(self, step: int, meshes: List, poses: Dict) -> None:
        """
        Record callback compatible with PhysicsSimulator.run().

        Args:
            step: Current simulation step
            meshes: List of LoadedMesh objects
            poses: Dict mapping object name to ObjectPose
        """
        # if step % self.record_every != 0:
        #     return
        
        
        # Initialize object names on first call
        if self._object_names is None:
            self._object_names = [mesh.name for mesh in meshes]

        # Convert ObjectPose to 4x4 transform matrices
        pose_matrices = {}
        for name, pose in poses.items():
            pose_matrices[name] = pose.to_transform_matrix()

        frame = PoseFrame(
            timestep=step,
            sim_time=step * 0.01,  # Approximate, actual dt may differ
            poses=pose_matrices,
        )
        self.frames.append(frame)

    def save(self, output_path: Path, dt: float = 0.01) -> None:
        """
        Save recorded poses to numpy file.

        Args:
            output_path: Path to save .npy file
            dt: Simulation timestep for accurate sim_time calculation
        """
        if not self.frames:
            print("Warning: No frames recorded, nothing to save")
            return

        output_path = Path(output_path)

        # Prepare arrays
        n_frames = len(self.frames)
        object_names = self._object_names or list(self.frames[0].poses.keys())
        n_objects = len(object_names)

        timesteps = np.array([f.timestep for f in self.frames], dtype=np.int32)
        sim_times = timesteps * dt

        # Build poses array: (N, M, 4, 4)
        poses = np.zeros((n_frames, n_objects, 4, 4), dtype=np.float32)
        for i, frame in enumerate(self.frames):
            for j, name in enumerate(object_names):
                if name in frame.poses:
                    poses[i, j] = frame.poses[name]
                else:
                    poses[i, j] = np.eye(4)

        # Save as npz file
        np.savez(
            output_path,
            timesteps=timesteps,
            sim_times=sim_times,
            object_names=np.array(object_names, dtype=object),
            poses=poses,
        )

        print(f"Saved {n_frames} pose frames to {output_path}")

    def clear(self) -> None:
        """Clear recorded frames."""
        self.frames.clear()
        self._object_names = None

    @property
    def num_frames(self) -> int:
        return len(self.frames)


def create_pose_recorder(record_every: int = 10) -> PoseRecorder:
    """
    Create a pose recorder with default settings.

    Args:
        record_every: Record pose every N steps (default: 10)
    """
    return PoseRecorder(record_every=record_every)


def load_poses(path: Path) -> Dict:
    """
    Load recorded poses from numpy file.

    Returns:
        Dict with keys: 'timesteps', 'sim_times', 'object_names', 'poses'
    """
    data = np.load(path, allow_pickle=True)
    return {
        'timesteps': data['timesteps'],
        'sim_times': data['sim_times'],
        'object_names': data['object_names'].tolist(),
        'poses': data['poses'],
    }
