"""Concatenated pose recorder for the sequential sim.

The sequential loop runs multiple independent sims (one per object, up to
two per object when stretching). To produce a single ``pose_record.npz``
that captures the full timeline, we:

  - Accumulate the union of all object names seen so far.
  - For each sub-sim, append rows (one per recorded frame). Objects that
    haven't been introduced yet appear as NaN ``(4, 4)`` so downstream viz
    can mask them out and skip rendering.
  - Global step/time indices are monotonically increasing across sub-sims.

The per-sub-sim recorder is a plain :class:`PoseRecorder` (unchanged); this
class reconstructs a unified timeline once the loop is done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from core.pose_recorder import PoseRecorder


@dataclass
class _SubStint:
    """One sub-sim's recorded trajectory."""
    frames: List[Dict]                # List[{"step": int, "sim_time": float, "poses": {name: 4x4}}]
    dt: float
    tag: str                          # debug label, e.g., "obj_3/sim_1"


class ConcatenatedPoseRecorder:
    """Accumulates per-sub-sim PoseRecorders into a single NaN-padded NPZ."""

    def __init__(self):
        self._stints: List[_SubStint] = []
        self._object_order: List[str] = []   # preserves sequential introduction order
        self._seen: set = set()

    def begin_stint(self, record_every: int) -> PoseRecorder:
        """Create a fresh PoseRecorder for the next sub-sim. Caller wires it
        into the simulator as the render callback."""
        return PoseRecorder(record_every=record_every)

    def finalize_stint(self, recorder: PoseRecorder, dt: float, tag: str = "") -> None:
        """Commit a sub-sim's recordings to the concatenated timeline."""
        frames: List[Dict] = []
        for frame in recorder.frames:
            frames.append({
                "step": int(frame.timestep),
                "sim_time": float(frame.timestep) * float(dt),
                "poses": {name: np.asarray(mat, dtype=np.float64).copy() for name, mat in frame.poses.items()},
            })
            for name in frame.poses:
                if name not in self._seen:
                    self._seen.add(name)
                    self._object_order.append(name)
        self._stints.append(_SubStint(frames=frames, dt=float(dt), tag=tag))

    def register_object(self, name: str) -> None:
        """Reserve a slot for an object that will appear later. Keeps column
        ordering stable (useful when the runner knows the full order up-front)."""
        if name not in self._seen:
            self._seen.add(name)
            self._object_order.append(name)

    @property
    def num_frames(self) -> int:
        return sum(len(s.frames) for s in self._stints)

    @property
    def object_names(self) -> List[str]:
        return list(self._object_order)

    def save(self, output_path: Path) -> None:
        """Write concatenated NPZ.

        Layout:
          - ``timesteps``:   (T_total,) int32 monotonically increasing step index.
          - ``sim_times``:   (T_total,) float32 wall-clock offset from the first stint's start.
          - ``object_names``: (N,) object array of strings.
          - ``poses``:       (T_total, N, 4, 4) float32, NaN for frames
                             before an object enters the scene.
          - ``stint_spans``: (S, 2) int32 ``[start_frame, end_frame)`` per sub-sim.
          - ``stint_tags``:  (S,) object array of debug labels for each sub-sim.
        """
        if not self._stints or self.num_frames == 0:
            # Nothing to save — emit a minimal empty NPZ so downstream tooling
            # always has a file to key off.
            np.savez(
                str(output_path),
                timesteps=np.zeros((0,), dtype=np.int32),
                sim_times=np.zeros((0,), dtype=np.float32),
                object_names=np.array(self._object_order, dtype=object),
                poses=np.zeros((0, len(self._object_order), 4, 4), dtype=np.float32),
                stint_spans=np.zeros((0, 2), dtype=np.int32),
                stint_tags=np.array([], dtype=object),
            )
            print(f"Saved empty concatenated pose record to {output_path}")
            return

        names = self._object_order
        name_to_idx = {n: i for i, n in enumerate(names)}
        N = len(names)
        T = self.num_frames

        timesteps = np.zeros((T,), dtype=np.int32)
        sim_times = np.zeros((T,), dtype=np.float32)
        poses = np.full((T, N, 4, 4), np.nan, dtype=np.float32)
        stint_spans: List[List[int]] = []
        stint_tags: List[str] = []

        time_offset = 0.0
        step_offset = 0
        frame_idx = 0

        for stint in self._stints:
            span_start = frame_idx
            for frame in stint.frames:
                timesteps[frame_idx] = step_offset + int(frame["step"])
                sim_times[frame_idx] = float(time_offset + frame["sim_time"])
                for name, mat in frame["poses"].items():
                    col = name_to_idx.get(name)
                    if col is not None:
                        poses[frame_idx, col] = mat.astype(np.float32)
                frame_idx += 1
            span_end = frame_idx
            stint_spans.append([span_start, span_end])
            stint_tags.append(stint.tag)
            if stint.frames:
                last = stint.frames[-1]
                step_offset += int(last["step"]) + 1
                time_offset += float(last["sim_time"]) + stint.dt

        np.savez(
            str(output_path),
            timesteps=timesteps,
            sim_times=sim_times,
            object_names=np.array(names, dtype=object),
            poses=poses,
            stint_spans=np.array(stint_spans, dtype=np.int32),
            stint_tags=np.array(stint_tags, dtype=object),
        )
        print(f"Saved {T} concatenated pose frames across {len(self._stints)} stints to {output_path}")
