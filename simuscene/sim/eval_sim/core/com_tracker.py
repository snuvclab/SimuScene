"""
Center of Mass tracking for failure detection.
Monitors per-timestep CoM changes to detect simulation failures.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
import numpy as np


@dataclass
class CoMSnapshot:
    """Single timestep snapshot of object CoM positions."""
    
    timestep: int
    time: float
    positions: Dict[str, np.ndarray]  # object_name -> (3,) CoM position


@dataclass
class FailureEvent:
    """Detected failure event."""
    
    object_name: str
    timestep: int
    time: float
    delta: float  # CoM displacement
    reason: str
    
    def __repr__(self):
        return f"FailureEvent({self.object_name} at t={self.time:.3f}s: {self.reason}, delta={self.delta:.3f}m)"


@dataclass
class CoMTrackingResult:
    """Complete tracking result for a simulation."""
    
    # Full trajectory: object_name -> (T, 3) array
    trajectories: Dict[str, np.ndarray]
    
    # Per-timestep deltas: object_name -> (T-1,) array
    deltas: Dict[str, np.ndarray]
    
    # Detected failures
    failures: List[FailureEvent]
    
    # Summary
    is_valid: bool
    max_delta: float
    max_displacement: float  # Max total displacement from initial position
    
    @property
    def has_failures(self) -> bool:
        return len(self.failures) > 0


class CoMTracker:
    """
    Tracks center of mass for all objects during simulation.
    Detects failures based on sudden movements or large displacements.
    """
    
    def __init__(
        self,
        delta_threshold: float = 2.0,  # Max allowed per-step displacement (meters)
        max_displacement_threshold: float = 10.0,  # Max total displacement
        verbose: bool = True,
    ):
        """
        Args:
            delta_threshold: Maximum allowed CoM displacement per timestep
            max_displacement_threshold: Maximum allowed total displacement from start
            verbose: Print warnings on failure detection
        """
        self.delta_threshold = delta_threshold
        self.max_displacement_threshold = max_displacement_threshold
        self.verbose = verbose
        
        # Tracking data
        self.snapshots: List[CoMSnapshot] = []
        self.initial_positions: Dict[str, np.ndarray] = {}
        self.failures: List[FailureEvent] = []
        self.last_good_positions: Dict[str, np.ndarray] = {}

        self._current_timestep = 0
    
    def reset(self):
        """Reset tracker for new simulation."""
        self.snapshots.clear()
        self.initial_positions.clear()
        self.failures.clear()
        self.last_good_positions.clear()
        self._current_timestep = 0
    
    def record(
        self,
        positions: Dict[str, np.ndarray],
        time: float,
    ) -> List[FailureEvent]:
        """
        Record CoM positions for current timestep.
        
        Args:
            positions: Dict mapping object names to CoM positions (3,)
            time: Current simulation time
            
        Returns:
            List of any failure events detected this timestep
        """
        new_failures = []
        
        # Store initial positions on first record
        if self._current_timestep == 0:
            for name, pos in positions.items():
                self.initial_positions[name] = pos.copy()
                self.last_good_positions[name] = pos.copy()
        
        # Check for failures
        if self.snapshots:
            prev_snapshot = self.snapshots[-1]

            for name, pos in positions.items():
                if name not in prev_snapshot.positions:
                    continue

                prev_pos = prev_snapshot.positions[name]

                # Check per-step delta
                delta = np.linalg.norm(pos - prev_pos)
                if delta <= self.delta_threshold:
                    # Good position — update last known good
                    self.last_good_positions[name] = prev_pos.copy()

                if delta > self.delta_threshold:
                    failure = FailureEvent(
                        object_name=name,
                        timestep=self._current_timestep,
                        time=time,
                        delta=delta,
                        reason=f"Sudden movement: {delta:.3f}m in one timestep (threshold: {self.delta_threshold}m)",
                    )
                    new_failures.append(failure)
                    self.failures.append(failure)
                    
                    if self.verbose:
                        print(f"⚠️  FAILURE DETECTED: {failure}")
                
                # Check total displacement from initial
                if name in self.initial_positions:
                    total_disp = np.linalg.norm(pos - self.initial_positions[name])
                    if total_disp > self.max_displacement_threshold:
                        failure = FailureEvent(
                            object_name=name,
                            timestep=self._current_timestep,
                            time=time,
                            delta=total_disp,
                            reason=f"Large displacement: {total_disp:.3f}m from initial (threshold: {self.max_displacement_threshold}m)",
                        )
                        # Avoid duplicate failures for same object
                        if not any(f.object_name == name and f.reason.startswith("Large displacement") 
                                   for f in self.failures):
                            new_failures.append(failure)
                            self.failures.append(failure)
                            
                            if self.verbose:
                                print(f"⚠️  FAILURE DETECTED: {failure}")
        
        # Store snapshot
        snapshot = CoMSnapshot(
            timestep=self._current_timestep,
            time=time,
            positions={k: v.copy() for k, v in positions.items()},
        )
        self.snapshots.append(snapshot)
        self._current_timestep += 1
        
        return new_failures
    
    def get_result(self) -> CoMTrackingResult:
        """Get complete tracking result."""
        if not self.snapshots:
            return CoMTrackingResult(
                trajectories={},
                deltas={},
                failures=[],
                is_valid=True,
                max_delta=0.0,
                max_displacement=0.0,
            )
        
        # Build trajectories
        object_names = list(self.snapshots[0].positions.keys())
        trajectories = {}
        
        for name in object_names:
            positions = []
            for snap in self.snapshots:
                if name in snap.positions:
                    positions.append(snap.positions[name])
            trajectories[name] = np.array(positions)
        
        # Compute deltas
        deltas = {}
        max_delta = 0.0
        
        for name, traj in trajectories.items():
            if len(traj) > 1:
                d = np.linalg.norm(np.diff(traj, axis=0), axis=1)
                deltas[name] = d
                max_delta = max(max_delta, d.max())
            else:
                deltas[name] = np.array([])
        
        # Compute max displacement from initial
        max_displacement = 0.0
        for name, traj in trajectories.items():
            if name in self.initial_positions and len(traj) > 0:
                displacements = np.linalg.norm(traj - self.initial_positions[name], axis=1)
                max_displacement = max(max_displacement, displacements.max())
        
        is_valid = len(self.failures) == 0
        
        return CoMTrackingResult(
            trajectories=trajectories,
            deltas=deltas,
            failures=self.failures.copy(),
            is_valid=is_valid,
            max_delta=max_delta,
            max_displacement=max_displacement,
        )
    
    def print_summary(self):
        """Print tracking summary."""
        result = self.get_result()
        
        print(f"\n--- CoM Tracking Summary ---")
        print(f"Total timesteps: {len(self.snapshots)}")
        print(f"Objects tracked: {len(result.trajectories)}")
        print(f"Max per-step delta: {result.max_delta:.4f}m")
        print(f"Max displacement: {result.max_displacement:.4f}m")
        print(f"Failures detected: {len(result.failures)}")
        
        if result.failures:
            print("\nFailure details:")
            for f in result.failures:
                print(f"  - {f}")
        
        print(f"\nSimulation valid: {'✓ YES' if result.is_valid else '✗ NO'}")
