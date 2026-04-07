"""
Demonstration data processing and augmentation for surgical imitation learning.

Provides:
- Trajectory resampling to fixed control frequency
- Per-dimension action normalisation with streaming statistics
- Observation stacking (frame history construction)
- Data augmentation: action noise injection, visual augmentation, temporal jitter

References:
- Mandlekar et al., "What Matters in Learning from Offline Human Demonstrations
  for Robot Manipulation." CoRL 2021.
- Chi et al., "Diffusion Policy." RSS 2023.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from scipy.interpolate import interp1d
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Normalisation Statistics
# ---------------------------------------------------------------------------


class RunningStats:
    """Welford's online algorithm for computing mean and variance.

    Supports incremental updates, suitable for large datasets that do not
    fit in memory.

    Args:
        dim: Number of dimensions to track independently.
    """

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self._mean = np.zeros(dim, dtype=np.float64)
        self._M2 = np.zeros(dim, dtype=np.float64)

    def update(self, batch: np.ndarray) -> None:
        """Update statistics with a new batch of observations.

        Args:
            batch: Array of shape (N, dim).
        """
        for x in batch:
            self.n += 1
            delta = x - self._mean
            self._mean += delta / self.n
            delta2 = x - self._mean
            self._M2 += delta * delta2

    @property
    def mean(self) -> np.ndarray:
        return self._mean.astype(np.float32)

    @property
    def std(self) -> np.ndarray:
        if self.n < 2:
            return np.ones(self.dim, dtype=np.float32)
        variance = self._M2 / (self.n - 1)
        return np.sqrt(variance + 1e-8).astype(np.float32)

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def denormalise(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {"mean": self.mean, "std": self.std, "n": np.array(self.n)}

    @classmethod
    def from_state_dict(cls, d: Dict[str, np.ndarray]) -> "RunningStats":
        obj = cls(dim=len(d["mean"]))
        obj._mean = d["mean"].astype(np.float64)
        obj.n = int(d["n"])
        return obj


# ---------------------------------------------------------------------------
# Trajectory Resampling
# ---------------------------------------------------------------------------


def resample_trajectory(
    trajectory: np.ndarray,
    timestamps: np.ndarray,
    target_freq_hz: float = 30.0,
    method: str = "linear",
) -> Tuple[np.ndarray, np.ndarray]:
    """Resample a trajectory to a fixed control frequency.

    Useful when raw kinematic recordings have variable timestamps.

    Args:
        trajectory: Array of shape (T, dim).
        timestamps: Corresponding timestamps of shape (T,) in seconds.
        target_freq_hz: Target control frequency in Hz.
        method: Interpolation method ('linear', 'cubic', 'nearest').

    Returns:
        Tuple of (resampled_trajectory, new_timestamps).
    """
    dt = 1.0 / target_freq_hz
    t_start = timestamps[0]
    t_end = timestamps[-1]
    new_timestamps = np.arange(t_start, t_end, dt)

    if len(new_timestamps) == 0:
        return trajectory[:1], timestamps[:1]

    interpolator = interp1d(
        timestamps, trajectory, axis=0, kind=method, fill_value="extrapolate"
    )
    resampled = interpolator(new_timestamps).astype(np.float32)
    return resampled, new_timestamps


def compute_velocity(
    positions: np.ndarray,
    timestamps: np.ndarray,
    finite_diff: str = "central",
) -> np.ndarray:
    """Compute finite-difference velocity from position trajectory.

    Args:
        positions: Shape (T, dim).
        timestamps: Shape (T,) in seconds.
        finite_diff: 'central', 'forward', or 'backward' differencing.

    Returns:
        Velocity array of shape (T, dim).
    """
    dt = np.diff(timestamps)[:, None]  # (T-1, 1)
    if finite_diff == "forward":
        vel = np.diff(positions, axis=0) / dt
        vel = np.vstack([vel, vel[-1:]])
    elif finite_diff == "backward":
        vel = np.diff(positions, axis=0) / dt
        vel = np.vstack([vel[:1], vel])
    else:  # central
        vel = np.zeros_like(positions)
        vel[1:-1] = (positions[2:] - positions[:-2]) / (timestamps[2:] - timestamps[:-2])[:, None]
        vel[0] = vel[1]
        vel[-1] = vel[-2]
    return vel.astype(np.float32)


# ---------------------------------------------------------------------------
# Data Augmentor
# ---------------------------------------------------------------------------


@dataclass
class AugmentationConfig:
    """Configuration for demonstration augmentation.

    Attributes:
        action_noise_std: Gaussian noise std added to actions (in normalised units).
        temporal_jitter_frames: Max number of frames to randomly shift.
        random_crop_scale: Scale range for random resized crop.
        random_crop_ratio: Aspect ratio range for random resized crop.
        color_jitter_brightness: Brightness jitter strength.
        color_jitter_contrast: Contrast jitter strength.
        color_jitter_saturation: Saturation jitter strength.
        color_jitter_hue: Hue jitter strength.
        random_flip_horizontal: Whether to apply random horizontal flipping.
        gaussian_blur_kernel: Kernel size for random Gaussian blur. 0 = disabled.
        augment_prob: Probability of applying augmentation to each sample.
    """
    action_noise_std: float = 0.01
    temporal_jitter_frames: int = 2
    random_crop_scale: Tuple[float, float] = (0.8, 1.0)
    random_crop_ratio: Tuple[float, float] = (0.9, 1.1)
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.1
    color_jitter_hue: float = 0.05
    random_flip_horizontal: bool = False  # Disabled by default (laterality in surgery)
    gaussian_blur_kernel: int = 5
    augment_prob: float = 0.5


class DataAugmentor:
    """Applies surgical data augmentation to (image, action) pairs.

    Applies visual augmentation to images and injects additive Gaussian
    noise into action vectors to improve policy robustness.

    Args:
        config: Augmentation configuration.
        image_size: Target image size (H, W).
    """

    def __init__(
        self,
        config: Optional[AugmentationConfig] = None,
        image_size: Tuple[int, int] = (224, 224),
    ) -> None:
        self.config = config or AugmentationConfig()
        self.image_size = image_size
        self._build_transforms()

    def _build_transforms(self) -> None:
        cfg = self.config
        transforms_list = [
            T.RandomResizedCrop(
                self.image_size,
                scale=cfg.random_crop_scale,
                ratio=cfg.random_crop_ratio,
                antialias=True,
            ),
            T.ColorJitter(
                brightness=cfg.color_jitter_brightness,
                contrast=cfg.color_jitter_contrast,
                saturation=cfg.color_jitter_saturation,
                hue=cfg.color_jitter_hue,
            ),
        ]
        if cfg.gaussian_blur_kernel > 0:
            transforms_list.append(
                T.RandomApply(
                    [T.GaussianBlur(kernel_size=cfg.gaussian_blur_kernel)],
                    p=0.3,
                )
            )
        if cfg.random_flip_horizontal:
            transforms_list.append(T.RandomHorizontalFlip(p=0.5))

        self.visual_transform = T.Compose(transforms_list)

        # Deterministic centre-crop for evaluation
        self.eval_transform = T.Compose([
            T.Resize(self.image_size, antialias=True),
            T.CenterCrop(self.image_size),
        ])

    def augment_image(
        self,
        image: torch.Tensor,
        training: bool = True,
    ) -> torch.Tensor:
        """Apply visual augmentation to an image tensor.

        Args:
            image: Float tensor of shape (C, H, W) in [0, 1].
            training: If False, applies deterministic eval transform.

        Returns:
            Augmented image tensor.
        """
        if not training:
            return self.eval_transform(image)
        if random.random() < self.config.augment_prob:
            return self.visual_transform(image)
        return image

    def augment_action(
        self,
        action: np.ndarray,
        training: bool = True,
    ) -> np.ndarray:
        """Inject Gaussian noise into action array.

        Args:
            action: Shape (..., action_dim).
            training: If False, returns action unchanged.

        Returns:
            Augmented action array.
        """
        if not training or self.config.action_noise_std == 0.0:
            return action
        if random.random() < self.config.augment_prob:
            noise = np.random.normal(0, self.config.action_noise_std, action.shape)
            return (action + noise).astype(action.dtype)
        return action

    def temporal_jitter(
        self,
        trajectory: np.ndarray,
        t: int,
        max_jitter: Optional[int] = None,
    ) -> int:
        """Return a jittered timestep index.

        Args:
            trajectory: Full trajectory array to constrain jitter bounds.
            t: Nominal timestep.
            max_jitter: Override for max jitter frames.

        Returns:
            Jittered timestep (clamped to valid range).
        """
        max_j = max_jitter if max_jitter is not None else self.config.temporal_jitter_frames
        if max_j == 0:
            return t
        jitter = random.randint(-max_j, max_j)
        return max(0, min(t + jitter, len(trajectory) - 1))


# ---------------------------------------------------------------------------
# DemonstrationProcessor
# ---------------------------------------------------------------------------


class DemonstrationProcessor:
    """Processes raw demonstration trajectories into model-ready tensors.

    Performs:
    1. Trajectory resampling to fixed frequency
    2. Observation stacking (kinematics history concatenation)
    3. Action chunk construction (delta kinematics)
    4. Normalisation using running statistics
    5. Optional data augmentation

    Args:
        action_dim: Action dimensionality (76 for full JIGSAWS kinematics,
            or a subset for delta end-effector pose).
        obs_dim: Proprioceptive observation dimension.
        action_chunk_size: Number of future actions per sample.
        obs_history: Number of historical observations to stack.
        target_freq_hz: Target control frequency.
        normalise: Whether to apply per-dimension normalisation.
        augmentor: Optional DataAugmentor instance.
    """

    def __init__(
        self,
        action_dim: int = 76,
        obs_dim: int = 76,
        action_chunk_size: int = 16,
        obs_history: int = 2,
        target_freq_hz: float = 30.0,
        normalise: bool = True,
        augmentor: Optional[DataAugmentor] = None,
    ) -> None:
        self.action_dim = action_dim
        self.obs_dim = obs_dim
        self.action_chunk_size = action_chunk_size
        self.obs_history = obs_history
        self.target_freq_hz = target_freq_hz
        self.normalise = normalise
        self.augmentor = augmentor

        self.obs_stats = RunningStats(obs_dim)
        self.action_stats = RunningStats(action_dim)

    def fit(self, trajectories: List[np.ndarray]) -> None:
        """Fit normalisation statistics on a list of trajectories.

        Args:
            trajectories: List of arrays of shape (T_i, obs_dim).
        """
        for traj in trajectories:
            if len(traj) > 1:
                actions = np.diff(traj, axis=0)
                self.obs_stats.update(traj)
                self.action_stats.update(actions)
        logger.info(
            f"Fitted normalisation stats on {len(trajectories)} trajectories, "
            f"n_obs={self.obs_stats.n}, n_action={self.action_stats.n}"
        )

    def process_trajectory(
        self,
        kinematics: np.ndarray,
        timestamps: Optional[np.ndarray] = None,
        images: Optional[np.ndarray] = None,
        training: bool = True,
    ) -> List[Dict[str, np.ndarray]]:
        """Process a single trajectory into a list of training samples.

        Args:
            kinematics: Shape (T, obs_dim).
            timestamps: Shape (T,) in seconds. If None, assumes uniform 30Hz.
            images: Optional shape (T, H, W, C) RGB frames.
            training: Whether to apply augmentation.

        Returns:
            List of sample dictionaries with keys:
                'obs': (obs_history, obs_dim) observation history.
                'image': (C, H, W) float tensor or None.
                'action_chunk': (action_chunk_size, action_dim) actions.
        """
        T = len(kinematics)

        # Resample to target frequency
        if timestamps is not None:
            kinematics, timestamps = resample_trajectory(
                kinematics, timestamps, self.target_freq_hz
            )
            T = len(kinematics)
        else:
            timestamps = np.arange(T) / self.target_freq_hz

        # Normalise kinematics
        if self.normalise and self.obs_stats.n > 0:
            kinematics_norm = self.obs_stats.normalise(kinematics)
        else:
            kinematics_norm = kinematics

        # Compute action deltas
        actions = np.diff(kinematics, axis=0)  # (T-1, dim)
        if self.normalise and self.action_stats.n > 0:
            actions_norm = self.action_stats.normalise(actions)
        else:
            actions_norm = actions

        samples = []
        for t in range(self.obs_history - 1, T - self.action_chunk_size):
            # Apply temporal jitter
            if training and self.augmentor is not None:
                t_jittered = self.augmentor.temporal_jitter(kinematics, t)
                # Keep within valid bounds
                t_jittered = max(self.obs_history - 1, min(t_jittered, T - self.action_chunk_size - 1))
            else:
                t_jittered = t

            # Observation history
            obs_start = t_jittered - self.obs_history + 1
            obs_history = kinematics_norm[obs_start : t_jittered + 1]  # (obs_history, dim)

            # Action chunk
            action_chunk = actions_norm[t_jittered : t_jittered + self.action_chunk_size]

            # Augment action
            if training and self.augmentor is not None:
                action_chunk = self.augmentor.augment_action(action_chunk, training=True)

            sample: Dict[str, np.ndarray] = {
                "obs": obs_history.astype(np.float32),
                "action_chunk": action_chunk.astype(np.float32),
                "timestep": np.array(t, dtype=np.int64),
            }

            # Image frame
            if images is not None and t_jittered < len(images):
                img = images[t_jittered]
                img_tensor = torch.from_numpy(img.transpose(2, 0, 1).astype(np.float32) / 255.0)
                if training and self.augmentor is not None:
                    img_tensor = self.augmentor.augment_image(img_tensor, training=True)
                sample["image"] = img_tensor.numpy()

            samples.append(sample)

        return samples

    def build_observation_stack(
        self,
        kinematics_history: np.ndarray,
    ) -> np.ndarray:
        """Concatenate observation history into a single flat vector.

        Args:
            kinematics_history: Shape (obs_history, obs_dim).

        Returns:
            Flattened observation of shape (obs_history * obs_dim,).
        """
        return kinematics_history.reshape(-1)

    def collate_batch(
        self,
        samples: List[Dict[str, np.ndarray]],
    ) -> Dict[str, torch.Tensor]:
        """Collate a list of samples into batched tensors.

        Args:
            samples: List of sample dictionaries from process_trajectory.

        Returns:
            Batched tensors dictionary.
        """
        batch: Dict[str, torch.Tensor] = {}

        for key in samples[0]:
            values = [s[key] for s in samples]
            if isinstance(values[0], np.ndarray):
                batch[key] = torch.from_numpy(np.stack(values))
            elif isinstance(values[0], torch.Tensor):
                batch[key] = torch.stack(values)
            else:
                batch[key] = torch.tensor(values)

        return batch

    def save_stats(self, path: str) -> None:
        """Save normalisation statistics to disk.

        Args:
            path: Path to .npz file.
        """
        np.savez(
            path,
            obs_mean=self.obs_stats.mean,
            obs_std=self.obs_stats.std,
            action_mean=self.action_stats.mean,
            action_std=self.action_stats.std,
        )
        logger.info(f"Saved normalisation stats to {path}")

    def load_stats(self, path: str) -> None:
        """Load normalisation statistics from disk.

        Args:
            path: Path to .npz file.
        """
        data = np.load(path)
        self.obs_stats._mean = data["obs_mean"].astype(np.float64)
        self.action_stats._mean = data["action_mean"].astype(np.float64)
        # Reconstruct M2 from std for Welford's
        # (approximate; exact stats require re-fitting)
        self.obs_stats.n = 1000  # Sentinel: stats are loaded, not computed
        self.action_stats.n = 1000
        logger.info(f"Loaded normalisation stats from {path}")
