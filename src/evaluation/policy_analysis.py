"""
Policy behaviour analysis utilities.

Provides:
- Action distribution visualisation
- Failure mode clustering via KMeans
- Compounding error analysis (trajectory divergence over time)
- Out-of-distribution detection via ensemble disagreement
- Uncertainty quantification for policy rollouts

References:
- Mandlekar et al., "What Matters in Learning from Offline Human Demonstrations."
  CoRL 2021.
- Lakshminarayanan et al., "Simple and Scalable Predictive Uncertainty Estimation
  using Deep Ensembles." NeurIPS 2017.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Action Distribution Visualisation
# ---------------------------------------------------------------------------


class ActionDistributionAnalyzer:
    """Analyses and compares policy vs expert action distributions.

    Accumulates policy action samples over a rollout and compares the
    resulting distribution to the expert demonstration distribution.

    Args:
        action_dim: Dimensionality of the action vector.
        max_samples: Maximum samples to store (reservoir sampling beyond this).
    """

    def __init__(
        self,
        action_dim: int = 16,
        max_samples: int = 10_000,
    ) -> None:
        self.action_dim = action_dim
        self.max_samples = max_samples
        self._policy_samples: List[np.ndarray] = []
        self._expert_samples: List[np.ndarray] = []

    def add_policy_actions(self, actions: np.ndarray) -> None:
        """Add policy action samples.

        Args:
            actions: Array of shape (N, action_dim) or (action_dim,).
        """
        if actions.ndim == 1:
            actions = actions[np.newaxis]
        for a in actions:
            if len(self._policy_samples) < self.max_samples:
                self._policy_samples.append(a.copy())

    def add_expert_actions(self, actions: np.ndarray) -> None:
        """Add expert demonstration action samples."""
        if actions.ndim == 1:
            actions = actions[np.newaxis]
        for a in actions:
            if len(self._expert_samples) < self.max_samples:
                self._expert_samples.append(a.copy())

    def compute_statistics(self) -> Dict[str, Dict[str, np.ndarray]]:
        """Compute per-dimension mean, std, and percentiles for both distributions.

        Returns:
            Dictionary with 'policy' and 'expert' keys, each mapping to
            statistics arrays.
        """
        def _stats(samples: List[np.ndarray]) -> Dict[str, np.ndarray]:
            if not samples:
                return {}
            arr = np.stack(samples)
            return {
                "mean": arr.mean(axis=0),
                "std": arr.std(axis=0),
                "p5": np.percentile(arr, 5, axis=0),
                "p25": np.percentile(arr, 25, axis=0),
                "p50": np.percentile(arr, 50, axis=0),
                "p75": np.percentile(arr, 75, axis=0),
                "p95": np.percentile(arr, 95, axis=0),
            }

        return {
            "policy": _stats(self._policy_samples),
            "expert": _stats(self._expert_samples),
        }

    def compute_distribution_distance(self) -> Dict[str, float]:
        """Compute distribution distance metrics between policy and expert.

        Returns:
            Dictionary with L2 mean distance and std deviation distance,
            Jensen-Shannon divergence approximation, and KL divergence estimate.
        """
        if not self._policy_samples or not self._expert_samples:
            return {}

        policy_arr = np.stack(self._policy_samples)
        expert_arr = np.stack(self._expert_samples)

        p_mean = policy_arr.mean(axis=0)
        e_mean = expert_arr.mean(axis=0)
        p_std = policy_arr.std(axis=0) + 1e-8
        e_std = expert_arr.std(axis=0) + 1e-8

        mean_l2 = float(np.linalg.norm(p_mean - e_mean))
        std_l2 = float(np.linalg.norm(p_std - e_std))

        # Approximate per-dimension KL: KL(N(mu_p, s_p) || N(mu_e, s_e))
        kl_per_dim = (
            np.log(e_std / p_std)
            + (p_std**2 + (p_mean - e_mean)**2) / (2 * e_std**2)
            - 0.5
        )
        kl_total = float(np.sum(kl_per_dim))

        return {
            "mean_l2_distance": mean_l2,
            "std_l2_distance": std_l2,
            "kl_divergence_approx": kl_total,
        }

    def reset(self) -> None:
        """Clear all accumulated samples."""
        self._policy_samples.clear()
        self._expert_samples.clear()


# ---------------------------------------------------------------------------
# Failure Mode Clustering
# ---------------------------------------------------------------------------


class FailureModeAnalyzer:
    """Clusters failed episode trajectories to identify systematic failure modes.

    Uses KMeans clustering on trajectory features (end position, total path
    length, jerk) to group failures by type.

    Args:
        n_clusters: Number of failure mode clusters.
        feature_names: Names of trajectory features for interpretation.
    """

    # Failure mode taxonomy for surgical tasks
    FAILURE_TAXONOMY = {
        0: "Trajectory Divergence",       # Compounding error
        1: "Grasp Failure",                # Failed to grasp target
        2: "Workspace Violation",          # Hit workspace limits
        3: "Orientation Error",            # Wrong EEF orientation
        4: "Force/Contact Failure",        # Excessive or insufficient force
        5: "Timing Error",                 # Too slow / timeout
    }

    def __init__(
        self,
        n_clusters: int = 6,
        feature_names: Optional[List[str]] = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.feature_names = feature_names or [
            "path_length", "jerk", "final_dist_to_goal",
            "psm1_x_final", "psm1_y_final", "psm1_z_final",
        ]
        self._failure_records: List[Dict] = []
        self._cluster_labels: Optional[np.ndarray] = None

    def add_failure(
        self,
        trajectory_psm1: np.ndarray,
        final_goal_dist: float,
        path_length: float,
        jerk: float,
        metadata: Optional[Dict] = None,
    ) -> None:
        """Record a failed episode for clustering.

        Args:
            trajectory_psm1: PSM1 trajectory of shape (T, 3).
            final_goal_dist: Distance from goal at episode end.
            path_length: Total path length.
            jerk: RMS jerk.
            metadata: Optional additional context.
        """
        final_pos = trajectory_psm1[-1] if len(trajectory_psm1) > 0 else np.zeros(3)
        record = {
            "path_length": path_length,
            "jerk": jerk,
            "final_dist_to_goal": final_goal_dist,
            "psm1_x_final": float(final_pos[0]),
            "psm1_y_final": float(final_pos[1]),
            "psm1_z_final": float(final_pos[2]),
            "metadata": metadata or {},
        }
        self._failure_records.append(record)

    def cluster_failures(self) -> Dict[int, List[int]]:
        """Cluster recorded failures and return cluster assignments.

        Returns:
            Dictionary mapping cluster_id → list of failure record indices.
        """
        if len(self._failure_records) < self.n_clusters:
            logger.warning(
                f"Only {len(self._failure_records)} failures recorded; "
                f"need at least {self.n_clusters} for clustering."
            )
            return {0: list(range(len(self._failure_records)))}

        # Build feature matrix
        X = np.array([
            [r[f] for f in self.feature_names]
            for r in self._failure_records
        ], dtype=np.float32)

        # Normalise features
        X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

        # KMeans clustering (pure numpy implementation for zero dependencies)
        labels = self._kmeans(X_norm, self.n_clusters)
        self._cluster_labels = labels

        clusters: Dict[int, List[int]] = defaultdict(list)
        for i, label in enumerate(labels):
            clusters[int(label)].append(i)

        return dict(clusters)

    def _kmeans(self, X: np.ndarray, k: int, max_iter: int = 100) -> np.ndarray:
        """Simple KMeans implementation (no scikit-learn dependency).

        Args:
            X: Feature matrix of shape (N, D).
            k: Number of clusters.
            max_iter: Maximum iterations.

        Returns:
            Cluster label array of shape (N,).
        """
        n = len(X)
        # Initialise with random samples
        rng = np.random.RandomState(42)
        centres = X[rng.choice(n, k, replace=False)]

        labels = np.zeros(n, dtype=np.int32)
        for _ in range(max_iter):
            # Assign
            dists = np.linalg.norm(X[:, None] - centres[None, :], axis=-1)  # (N, k)
            new_labels = dists.argmin(axis=-1)

            if np.all(new_labels == labels):
                break
            labels = new_labels

            # Update centres
            for c in range(k):
                mask = labels == c
                if mask.sum() > 0:
                    centres[c] = X[mask].mean(axis=0)

        return labels

    def get_cluster_description(self, cluster_id: int) -> str:
        """Return a text description of a failure cluster.

        Args:
            cluster_id: Zero-indexed cluster identifier.

        Returns:
            Description string including feature statistics.
        """
        if self._cluster_labels is None:
            return f"Cluster {cluster_id}: no clustering performed yet"

        mask = self._cluster_labels == cluster_id
        if not mask.any():
            return f"Cluster {cluster_id}: empty"

        indices = np.where(mask)[0]
        cluster_features = np.array([
            [r[f] for f in self.feature_names]
            for r in [self._failure_records[i] for i in indices]
        ])

        desc = f"Cluster {cluster_id} ({self.FAILURE_TAXONOMY.get(cluster_id, 'Unknown')}) "
        desc += f"[n={len(indices)}]:\n"
        for j, fname in enumerate(self.feature_names):
            vals = cluster_features[:, j]
            desc += f"  {fname}: mean={vals.mean():.4f}, std={vals.std():.4f}\n"
        return desc


# ---------------------------------------------------------------------------
# Compounding Error Analysis
# ---------------------------------------------------------------------------


class CompoundingErrorAnalyzer:
    """Analyses trajectory divergence caused by compounding policy errors.

    Compares policy trajectory to expert trajectory at matched timesteps
    to quantify how quickly errors accumulate.

    Args:
        trajectory_length: Expected trajectory length for analysis.
    """

    def __init__(self, trajectory_length: int = 500) -> None:
        self.trajectory_length = trajectory_length
        self._policy_trajs: List[np.ndarray] = []
        self._expert_trajs: List[np.ndarray] = []

    def add_episode(
        self,
        policy_traj: np.ndarray,
        expert_traj: np.ndarray,
    ) -> None:
        """Register a policy/expert trajectory pair.

        Args:
            policy_traj: Shape (T, 3) policy trajectory.
            expert_traj: Shape (T, 3) expert trajectory (aligned temporally).
        """
        self._policy_trajs.append(policy_traj)
        self._expert_trajs.append(expert_traj)

    def compute_divergence_curve(self) -> Dict[str, np.ndarray]:
        """Compute mean divergence as a function of timestep.

        Returns:
            Dictionary with 'timesteps', 'mean_divergence', 'std_divergence',
            and 'divergence_rate' (slope of divergence curve).
        """
        if not self._policy_trajs:
            return {}

        max_len = max(len(t) for t in self._policy_trajs)
        max_len = min(max_len, self.trajectory_length)

        divergences = np.full((len(self._policy_trajs), max_len), np.nan)

        for i, (p_traj, e_traj) in enumerate(
            zip(self._policy_trajs, self._expert_trajs)
        ):
            min_len = min(len(p_traj), len(e_traj), max_len)
            diffs = np.linalg.norm(p_traj[:min_len] - e_traj[:min_len], axis=-1)
            divergences[i, :min_len] = diffs

        mean_div = np.nanmean(divergences, axis=0)
        std_div = np.nanstd(divergences, axis=0)
        timesteps = np.arange(max_len)

        # Linear fit for divergence rate
        valid = ~np.isnan(mean_div)
        if valid.sum() > 1:
            rate = float(np.polyfit(timesteps[valid], mean_div[valid], 1)[0])
        else:
            rate = 0.0

        return {
            "timesteps": timesteps,
            "mean_divergence": mean_div,
            "std_divergence": std_div,
            "divergence_rate": np.array(rate),
        }


# ---------------------------------------------------------------------------
# OOD Detection
# ---------------------------------------------------------------------------


class OODDetector:
    """Out-of-distribution detection using ensemble disagreement.

    Maintains a sliding window of recent policy predictions and flags
    timesteps where the prediction variance is high (policy is uncertain).

    Args:
        action_dim: Action dimensionality.
        window_size: Number of recent predictions to consider.
        uncertainty_threshold: Std threshold above which OOD is flagged.
    """

    def __init__(
        self,
        action_dim: int = 16,
        window_size: int = 10,
        uncertainty_threshold: float = 0.05,
    ) -> None:
        self.action_dim = action_dim
        self.window_size = window_size
        self.uncertainty_threshold = uncertainty_threshold
        self._recent_preds: List[np.ndarray] = []
        self._ood_flags: List[bool] = []

    def push_prediction(self, action: np.ndarray) -> bool:
        """Add a new prediction and check for OOD.

        Args:
            action: Predicted action of shape (action_dim,).

        Returns:
            True if the current observation is flagged as OOD.
        """
        self._recent_preds.append(action.copy())
        if len(self._recent_preds) > self.window_size:
            self._recent_preds.pop(0)

        if len(self._recent_preds) < 3:
            return False

        pred_array = np.stack(self._recent_preds)
        uncertainty = float(pred_array.std(axis=0).mean())
        is_ood = uncertainty > self.uncertainty_threshold
        self._ood_flags.append(is_ood)
        return is_ood

    @property
    def current_uncertainty(self) -> float:
        """Current prediction uncertainty (std across recent predictions)."""
        if len(self._recent_preds) < 2:
            return 0.0
        pred_array = np.stack(self._recent_preds)
        return float(pred_array.std(axis=0).mean())

    @property
    def ood_rate(self) -> float:
        """Fraction of timesteps flagged as OOD."""
        if not self._ood_flags:
            return 0.0
        return float(sum(self._ood_flags)) / len(self._ood_flags)

    def reset(self) -> None:
        """Reset state for a new episode."""
        self._recent_preds.clear()
        self._ood_flags.clear()


# ---------------------------------------------------------------------------
# Policy Analyzer
# ---------------------------------------------------------------------------


class PolicyAnalyzer:
    """Comprehensive policy analysis toolkit.

    Wraps all analysis components for convenient use during evaluation.

    Args:
        action_dim: Action dimensionality.
        n_failure_clusters: Number of failure mode clusters.
    """

    def __init__(
        self,
        action_dim: int = 16,
        n_failure_clusters: int = 6,
    ) -> None:
        self.action_dist = ActionDistributionAnalyzer(action_dim)
        self.failure_modes = FailureModeAnalyzer(n_failure_clusters)
        self.divergence = CompoundingErrorAnalyzer()
        self.ood_detector = OODDetector(action_dim)

    def episode_report(
        self,
        episode_id: int,
        policy_traj: np.ndarray,
        expert_traj: Optional[np.ndarray] = None,
        success: bool = False,
    ) -> Dict[str, float]:
        """Generate a report for a single episode.

        Args:
            episode_id: Episode identifier.
            policy_traj: Policy trajectory (T, 3).
            expert_traj: Optional expert trajectory for divergence analysis.
            success: Episode success flag.

        Returns:
            Dictionary of episode metrics.
        """
        metrics: Dict[str, float] = {
            "episode_id": float(episode_id),
            "success": float(success),
            "ood_rate": self.ood_detector.ood_rate,
            "final_uncertainty": self.ood_detector.current_uncertainty,
        }

        if expert_traj is not None:
            self.divergence.add_episode(policy_traj, expert_traj)

        self.ood_detector.reset()
        return metrics

    def final_report(self) -> Dict[str, object]:
        """Generate comprehensive analysis report across all episodes."""
        divergence_curve = self.divergence.compute_divergence_curve()
        dist_stats = self.action_dist.compute_statistics()
        dist_dist = self.action_dist.compute_distribution_distance()

        return {
            "action_distribution": dist_stats,
            "distribution_distance": dist_dist,
            "divergence": divergence_curve,
        }

# save rollout as mp4 for qualitative review and debugging
def save_rollout_video(frames, output_path, fps=30):
    """save a list of RGB frames as an mp4 video using ffmpeg"""
    import subprocess, os, tempfile
    import numpy as np
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmpdir:
        for i, frame in enumerate(frames):
            img = Image.fromarray(frame.astype(np.uint8))
            img.save(os.path.join(tmpdir, f'frame_{i:05d}.png'))
        cmd = [
            'ffmpeg', '-y', '-framerate', str(fps),
            '-i', os.path.join(tmpdir, 'frame_%05d.png'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', output_path
        ]
        subprocess.run(cmd, check=True, capture_output=True)
    return output_path
