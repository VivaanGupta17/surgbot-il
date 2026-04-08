"""
Surgical task evaluation metrics.

Implements:
- Task success rate
- Completion time
- Path length (economy of motion)
- Smoothness / jerk minimisation
- Gesture classification accuracy (JIGSAWS)
- Modified OSATS proxy metrics

References:
- Martin et al., "Objective Structured Assessment of Technical Skill (OSATS)
  for Surgical Residents." British Journal of Surgery, 1997.
- Fard et al., "Automated robot‐assisted surgical skill evaluation: Predictive
  validity of kinematic‐based metrics." IEEE TBME, 2018.
- Gao et al., "JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS)."
  MICCAI Workshop MBIA, 2014.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Episode Record
# ---------------------------------------------------------------------------


@dataclass
class EpisodeMetrics:
    """Metrics for a single evaluation episode.

    Attributes:
        task_id: Task identifier string.
        success: Whether the task was completed successfully.
        completion_time_s: Time to completion in seconds (or max_time if failed).
        path_length_m: Total end-effector path length in metres.
        path_length_ratio: Path length relative to expert path length.
        max_force_n: Maximum recorded contact force in Newtons.
        mean_force_n: Mean contact force.
        jerk: Mean jerk metric (smoothness; lower is better).
        jerk_ratio: Jerk relative to expert jerk.
        gesture_accuracy: Fraction of timesteps with correct gesture label.
        economy_of_motion: Expert path length / policy path length [0,1].
        osats_score: Proxy OSATS score in [0, 5].
        n_collisions: Number of safety limit violations.
        trajectory: List of (psm1_pos, psm2_pos) tuples for trajectory analysis.
    """
    task_id: str
    success: bool
    completion_time_s: float
    path_length_m: float
    path_length_ratio: float = 1.0
    max_force_n: float = 0.0
    mean_force_n: float = 0.0
    jerk: float = 0.0
    jerk_ratio: float = 1.0
    gesture_accuracy: float = 0.0
    economy_of_motion: float = 0.0
    osats_score: float = 0.0
    n_collisions: int = 0
    trajectory: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Metrics Calculator
# ---------------------------------------------------------------------------


class SurgicalMetrics:
    """Computes and aggregates surgical task evaluation metrics.

    Args:
        control_freq_hz: Control loop frequency for time calculations.
        expert_path_lengths: Optional per-task expert path length baselines
            for normalised metrics. Keys are task names.
        expert_jerks: Optional per-task expert jerk baselines.
        low_pass_cutoff_hz: Cutoff frequency for trajectory smoothing before
            jerk computation.
    """

    def __init__(
        self,
        control_freq_hz: float = 30.0,
        expert_path_lengths: Optional[Dict[str, float]] = None,
        expert_jerks: Optional[Dict[str, float]] = None,
        low_pass_cutoff_hz: float = 5.0,
    ) -> None:
        self.control_freq_hz = control_freq_hz
        self.dt = 1.0 / control_freq_hz
        self.expert_path_lengths = expert_path_lengths or {}
        self.expert_jerks = expert_jerks or {}
        self.low_pass_cutoff_hz = low_pass_cutoff_hz

        self._episodes: List[EpisodeMetrics] = []

    # ------------------------------------------------------------------
    # Single Episode Metrics
    # ------------------------------------------------------------------

    def compute_path_length(self, trajectory: np.ndarray) -> float:
        """Compute total path length of an end-effector trajectory.

        Args:
            trajectory: Array of shape (T, 3) with (x, y, z) positions.

        Returns:
            Total path length in metres.
        """
        if len(trajectory) < 2:
            return 0.0
        deltas = np.diff(trajectory, axis=0)
        return float(np.sum(np.linalg.norm(deltas, axis=-1)))

    def compute_jerk(
        self,
        trajectory: np.ndarray,
        smooth: bool = True,
    ) -> float:
        """Compute mean squared jerk (third derivative of position).

        Jerk quantifies the smoothness of motion; lower values indicate
        more human-like, coordinated movements.

        Args:
            trajectory: Shape (T, 3) position trajectory.
            smooth: Apply low-pass filter before differentiation.

        Returns:
            Root mean squared jerk in m/s³.
        """
        if len(trajectory) < 8:
            return 0.0

        pos = trajectory.copy()
        if smooth:
            pos = self._lowpass_filter(pos)

        # First three derivatives via finite differences
        vel = np.diff(pos, axis=0) / self.dt
        acc = np.diff(vel, axis=0) / self.dt
        jerk = np.diff(acc, axis=0) / self.dt

        return float(np.sqrt(np.mean(np.sum(jerk**2, axis=-1))))

    def _lowpass_filter(self, signal: np.ndarray) -> np.ndarray:
        """Apply 4th-order Butterworth low-pass filter.

        Args:
            signal: Shape (T, D).

        Returns:
            Filtered signal.
        """
        nyquist = 0.5 * self.control_freq_hz
        cutoff = min(self.low_pass_cutoff_hz / nyquist, 0.99)
        b, a = butter(4, cutoff, btype="low")
        filtered = np.zeros_like(signal)
        for d in range(signal.shape[1]):
            if len(signal) > 15:  # filtfilt needs at least 3x filter order
                filtered[:, d] = filtfilt(b, a, signal[:, d])
            else:
                filtered[:, d] = signal[:, d]
        return filtered.astype(np.float32)

    def compute_economy_of_motion(
        self,
        policy_path_length: float,
        task_id: str,
    ) -> float:
        """Compute economy of motion score (higher = more efficient).

        Economy of motion = expert_path / policy_path, clamped to [0, 1].
        An expert-level policy has economy = 1.0; wasteful motions → < 1.0.

        Args:
            policy_path_length: Evaluated policy's total path length.
            task_id: Task name for expert baseline lookup.

        Returns:
            Economy score in [0, 1].
        """
        expert_len = self.expert_path_lengths.get(task_id)
        if expert_len is None or policy_path_length == 0:
            return 0.0
        return float(min(expert_len / policy_path_length, 1.0))

    def compute_gesture_accuracy(
        self,
        predicted_gestures: np.ndarray,
        ground_truth_gestures: np.ndarray,
    ) -> float:
        """Compute per-frame gesture classification accuracy.

        Args:
            predicted_gestures: Integer array of predicted gesture labels.
            ground_truth_gestures: Integer array of ground-truth labels.

        Returns:
            Classification accuracy in [0, 1].
        """
        if len(predicted_gestures) == 0:
            return 0.0
        correct = np.sum(predicted_gestures == ground_truth_gestures)
        return float(correct) / len(ground_truth_gestures)

    def compute_osats_proxy(
        self,
        success: bool,
        path_length_ratio: float,
        jerk_ratio: float,
        completion_time_ratio: float,
        n_collisions: int,
    ) -> float:
        """Compute a proxy OSATS score on a 0-5 scale.

        OSATS (Objective Structured Assessment of Technical Skill) is the
        gold standard for surgical skill assessment. This proxy estimates
        the OSATS score from kinematic metrics without a human assessor.

        Scoring rubric (adapted from Martin et al., 1997):
            5: Expert-level (ratio ≤ 1.1, few collisions, smooth)
            4: Proficient (ratio 1.1-1.3)
            3: Competent (ratio 1.3-1.6)
            2: Advanced Beginner (ratio 1.6-2.0)
            1: Novice (ratio > 2.0 or failed task)
            0: Unsafe (excessive collisions)

        Args:
            success: Task completion success.
            path_length_ratio: policy_path / expert_path.
            jerk_ratio: policy_jerk / expert_jerk.
            completion_time_ratio: policy_time / expert_time.
            n_collisions: Number of safety violations.

        Returns:
            Proxy OSATS score in [0, 5].
        """
        if n_collisions > 5:
            return 0.0
        if not success:
            return max(0.0, 1.0 - 0.2 * n_collisions)

        # Composite efficiency score
        efficiency = (path_length_ratio + jerk_ratio + completion_time_ratio) / 3.0

        if efficiency <= 1.1:
            base = 5.0
        elif efficiency <= 1.3:
            base = 4.0
        elif efficiency <= 1.6:
            base = 3.0
        elif efficiency <= 2.0:
            base = 2.0
        else:
            base = 1.0

        # Deduct for collisions
        base = max(0.0, base - 0.5 * n_collisions)
        return float(base)

    def process_episode(
        self,
        task_id: str,
        trajectory_psm1: np.ndarray,
        trajectory_psm2: np.ndarray,
        success: bool,
        n_steps: int,
        force_measurements: Optional[np.ndarray] = None,
        predicted_gestures: Optional[np.ndarray] = None,
        ground_truth_gestures: Optional[np.ndarray] = None,
        expert_path_length: Optional[float] = None,
        expert_jerk: Optional[float] = None,
        expert_completion_steps: Optional[int] = None,
    ) -> EpisodeMetrics:
        """Compute all metrics for a single episode.

        Args:
            task_id: Task identifier for normalisation lookups.
            trajectory_psm1: PSM1 positions of shape (T, 3).
            trajectory_psm2: PSM2 positions of shape (T, 3).
            success: Whether the episode was successful.
            n_steps: Number of environment steps taken.
            force_measurements: Optional wrench recordings (T, 6).
            predicted_gestures: Optional predicted gesture labels (T,).
            ground_truth_gestures: Optional ground-truth gesture labels (T,).
            expert_path_length: Expert baseline path length for normalisation.
            expert_jerk: Expert baseline jerk for normalisation.
            expert_completion_steps: Expert baseline steps for time normalisation.

        Returns:
            EpisodeMetrics populated with computed values.
        """
        completion_time_s = n_steps * self.dt

        # Path lengths
        path_psm1 = self.compute_path_length(trajectory_psm1)
        path_psm2 = self.compute_path_length(trajectory_psm2)
        total_path = path_psm1 + path_psm2

        # Path length ratio
        _expert_path = expert_path_length or self.expert_path_lengths.get(task_id, total_path)
        path_ratio = total_path / max(_expert_path, 1e-8)

        # Jerk
        jerk_val = self.compute_jerk(trajectory_psm1)
        _expert_jerk = expert_jerk or self.expert_jerks.get(task_id, jerk_val)
        jerk_ratio = jerk_val / max(_expert_jerk, 1e-8)

        # Economy of motion
        eom = self.compute_economy_of_motion(total_path, task_id)

        # Force metrics
        max_force = 0.0
        mean_force = 0.0
        if force_measurements is not None and len(force_measurements) > 0:
            forces = np.linalg.norm(force_measurements[:, :3], axis=-1)
            max_force = float(forces.max())
            mean_force = float(forces.mean())

        # Gesture accuracy
        gesture_acc = 0.0
        if predicted_gestures is not None and ground_truth_gestures is not None:
            gesture_acc = self.compute_gesture_accuracy(
                predicted_gestures, ground_truth_gestures
            )

        # Time ratio
        _expert_steps = expert_completion_steps or n_steps
        time_ratio = n_steps / max(_expert_steps, 1)

        # OSATS proxy
        osats = self.compute_osats_proxy(
            success=success,
            path_length_ratio=path_ratio,
            jerk_ratio=jerk_ratio,
            completion_time_ratio=time_ratio,
            n_collisions=0,  # Updated externally if available
        )

        metrics = EpisodeMetrics(
            task_id=task_id,
            success=success,
            completion_time_s=completion_time_s,
            path_length_m=total_path,
            path_length_ratio=path_ratio,
            max_force_n=max_force,
            mean_force_n=mean_force,
            jerk=jerk_val,
            jerk_ratio=jerk_ratio,
            gesture_accuracy=gesture_acc,
            economy_of_motion=eom,
            osats_score=osats,
        )
        self._episodes.append(metrics)
        return metrics

    # ------------------------------------------------------------------
    # Aggregate Statistics
    # ------------------------------------------------------------------

    def aggregate(self, episodes: Optional[List[EpisodeMetrics]] = None) -> Dict[str, float]:
        """Compute aggregate statistics across all recorded episodes.

        Args:
            episodes: Episodes to aggregate. Defaults to all recorded episodes.

        Returns:
            Dictionary of aggregate metric statistics.
        """
        eps = episodes or self._episodes
        if not eps:
            return {}

        successes = [e.success for e in eps]
        times = [e.completion_time_s for e in eps if e.success]
        paths = [e.path_length_m for e in eps]
        path_ratios = [e.path_length_ratio for e in eps]
        jerks = [e.jerk for e in eps]
        osats_scores = [e.osats_score for e in eps]
        eom = [e.economy_of_motion for e in eps]

        stats: Dict[str, float] = {
            "success_rate": float(np.mean(successes)),
            "n_episodes": len(eps),
            "n_success": sum(successes),
        }

        for name, values in [
            ("completion_time_s", times),
            ("path_length_m", paths),
            ("path_length_ratio", path_ratios),
            ("jerk", jerks),
            ("osats_score", osats_scores),
            ("economy_of_motion", eom),
        ]:
            if values:
                stats[f"{name}_mean"] = float(np.mean(values))
                stats[f"{name}_std"] = float(np.std(values))
                stats[f"{name}_median"] = float(np.median(values))
                stats[f"{name}_min"] = float(np.min(values))
                stats[f"{name}_max"] = float(np.max(values))

        return stats

    def print_summary(self, episodes: Optional[List[EpisodeMetrics]] = None) -> None:
        """Print a formatted summary of evaluation results."""
        agg = self.aggregate(episodes)
        print("\n" + "=" * 60)
        print("SURGICAL EVALUATION SUMMARY")
        print("=" * 60)
        print(f"  Episodes:        {agg.get('n_episodes', 0)}")
        print(f"  Success rate:    {agg.get('success_rate', 0.0):.1%} "
              f"({agg.get('n_success', 0)}/{agg.get('n_episodes', 0)})")
        print(f"  Completion time: {agg.get('completion_time_s_mean', 0.0):.2f}s "
              f"± {agg.get('completion_time_s_std', 0.0):.2f}s")
        print(f"  Path length:     {agg.get('path_length_m_mean', 0.0)*1000:.1f}mm "
              f"(ratio: {agg.get('path_length_ratio_mean', 0.0):.2f}x expert)")
        print(f"  Jerk (RMS):      {agg.get('jerk_mean', 0.0):.4f} m/s³")
        print(f"  OSATS score:     {agg.get('osats_score_mean', 0.0):.2f}/5.0")
        print(f"  Econ. of motion: {agg.get('economy_of_motion_mean', 0.0):.3f}")
        print("=" * 60 + "\n")

    def reset(self) -> None:
        """Clear all recorded episodes."""
        self._episodes.clear()

# Lower jerk = smoother motion = better surgical skill
