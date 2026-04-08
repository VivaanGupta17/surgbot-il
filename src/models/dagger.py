"""
DAgger (Dataset Aggregation) for surgical robot imitation learning.

Implements:
- Interactive expert querying framework
- Online dataset aggregation with replay buffer
- Beta scheduling for expert → learner policy transition
- Safety-constrained DAgger with workspace and force limits

References:
- Ross et al., "A Reduction of Imitation Learning and Structured Prediction
  to No-Regret Online Learning." AISTATS 2011.
- Kelly et al., "HG-DAgger: Interactive Imitation Learning with Human Experts."
  ICRA 2019.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models.behavioral_cloning import BCPolicy

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Safety Constraints
# ---------------------------------------------------------------------------


@dataclass
class WorkspaceLimits:
    """Cartesian workspace limits for a single arm.

    All positions are in metres relative to the robot base frame.
    """

    x_min: float = -0.15
    x_max: float = 0.15
    y_min: float = -0.15
    y_max: float = 0.15
    z_min: float = 0.00
    z_max: float = 0.25
    max_linear_step: float = 0.01   # Maximum Δ position per timestep (m)
    max_angular_step: float = 0.05  # Maximum Δ rotation per timestep (rad)


@dataclass
class ForceLimits:
    """Contact force / torque limits."""

    max_force_n: float = 5.0    # Maximum allowable force (Newtons)
    max_torque_nm: float = 0.5  # Maximum allowable torque (Nm)


class SafetyConstraints:
    """Enforces workspace and force safety constraints on policy actions.

    Clips end-effector delta commands to safe ranges and triggers expert
    intervention when the policy attempts to violate safety bounds.

    Args:
        workspace: Workspace limits for the robot arm(s).
        force: Force/torque safety limits.
    """

    def __init__(
        self,
        workspace: Optional[WorkspaceLimits] = None,
        force: Optional[ForceLimits] = None,
    ) -> None:
        self.workspace = workspace or WorkspaceLimits()
        self.force = force or ForceLimits()
        self._violation_count = 0

    def clip_action(
        self,
        action: np.ndarray,
        current_eef_pos: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """Clip an action to satisfy safety constraints.

        Args:
            action: Raw policy action of shape (action_dim,). Assumes first 3
                elements are Δ(x,y,z) for arm 1, elements 8-10 for arm 2.
            current_eef_pos: Current end-effector positions of shape (2, 3)
                for bimanual arms.

        Returns:
            Tuple of (clipped_action, violated) where violated is True if any
            constraint was active.
        """
        clipped = action.copy()
        violated = False

        # Clip linear step sizes
        for arm_offset in [0, 8]:
            delta_pos = clipped[arm_offset : arm_offset + 3]
            norm = np.linalg.norm(delta_pos)
            if norm > self.workspace.max_linear_step:
                clipped[arm_offset : arm_offset + 3] = (
                    delta_pos / norm * self.workspace.max_linear_step
                )
                violated = True

        # Clip angular step sizes (quaternion-based approximation)
        for arm_offset in [3, 11]:
            delta_quat = clipped[arm_offset : arm_offset + 4]
            angle = 2 * np.arccos(np.clip(np.abs(delta_quat[3]), 0, 1))
            if angle > self.workspace.max_angular_step:
                scale = self.workspace.max_angular_step / (angle + 1e-8)
                clipped[arm_offset : arm_offset + 3] *= scale
                violated = True

        # Workspace boundary enforcement (absolute position clipping)
        if current_eef_pos is not None:
            for arm_idx, arm_offset in enumerate([0, 8]):
                if arm_idx >= len(current_eef_pos):
                    break
                predicted_pos = current_eef_pos[arm_idx] + clipped[arm_offset : arm_offset + 3]
                predicted_pos_clipped = np.clip(
                    predicted_pos,
                    [self.workspace.x_min, self.workspace.y_min, self.workspace.z_min],
                    [self.workspace.x_max, self.workspace.y_max, self.workspace.z_max],
                )
                clipped[arm_offset : arm_offset + 3] = predicted_pos_clipped - current_eef_pos[arm_idx]
                if not np.allclose(predicted_pos, predicted_pos_clipped):
                    violated = True

        if violated:
            self._violation_count += 1

        return clipped, violated

    def check_force_violation(self, force_torque: np.ndarray) -> bool:
        """Check whether current contact forces exceed safe limits.

        Args:
            force_torque: Measured wrench of shape (6,): [fx,fy,fz,tx,ty,tz].

        Returns:
            True if force limits are exceeded (triggers expert intervention).
        """
        force = np.linalg.norm(force_torque[:3])
        torque = np.linalg.norm(force_torque[3:])
        violated = (force > self.force.max_force_n) or (torque > self.force.max_torque_nm)
        if violated:
            self._violation_count += 1
            logger.warning(
                f"Force violation: F={force:.3f}N (limit={self.force.max_force_n}N), "
                f"T={torque:.4f}Nm (limit={self.force.max_torque_nm}Nm)"
            )
        return violated

    @property
    def violation_count(self) -> int:
        """Total number of safety violations recorded."""
        return self._violation_count

    def reset_counts(self) -> None:
        """Reset violation counter (call at episode start)."""
        self._violation_count = 0


# ---------------------------------------------------------------------------
# Dataset Aggregation Buffer
# ---------------------------------------------------------------------------


class AggregationBuffer:
    """Replay buffer that stores (observation, expert_action) pairs for DAgger.

    Supports uniform sampling and FIFO eviction when the buffer is full.

    Args:
        capacity: Maximum number of transitions to store.
        obs_shapes: Dictionary mapping observation key to its shape.
        action_dim: Dimensionality of the action vector.
        action_chunk_size: Number of future actions per stored sample.
    """

    def __init__(
        self,
        capacity: int = 100_000,
        obs_shapes: Optional[Dict[str, tuple]] = None,
        action_dim: int = 16,
        action_chunk_size: int = 16,
    ) -> None:
        self.capacity = capacity
        self.action_dim = action_dim
        self.action_chunk_size = action_chunk_size
        self._obs_shapes = obs_shapes or {"image": (3, 224, 224), "proprio": (14,)}

        self._images: Deque[np.ndarray] = deque(maxlen=capacity)
        self._proprio: Deque[np.ndarray] = deque(maxlen=capacity)
        self._actions: Deque[np.ndarray] = deque(maxlen=capacity)
        self._is_expert: Deque[bool] = deque(maxlen=capacity)

        self._total_added = 0

    def add(
        self,
        image: np.ndarray,
        proprio: np.ndarray,
        expert_action: np.ndarray,
        is_expert: bool = True,
    ) -> None:
        """Add a single transition.

        Args:
            image: RGB frame of shape (C, H, W) or (T, C, H, W).
            proprio: Proprioceptive state of shape (obs_dim,).
            expert_action: Expert action chunk of shape (action_chunk_size, action_dim).
            is_expert: Whether the action was provided by the expert (vs. learner).
        """
        self._images.append(image.copy())
        self._proprio.append(proprio.copy())
        self._actions.append(expert_action.copy())
        self._is_expert.append(is_expert)
        self._total_added += 1

    def add_batch(
        self,
        images: np.ndarray,
        proprios: np.ndarray,
        expert_actions: np.ndarray,
        is_expert: bool = True,
    ) -> None:
        """Add a batch of transitions.

        Args:
            images: Shape (N, [T,] C, H, W).
            proprios: Shape (N, obs_dim).
            expert_actions: Shape (N, action_chunk_size, action_dim).
            is_expert: Whether all actions are expert-provided.
        """
        for i in range(len(images)):
            self.add(images[i], proprios[i], expert_actions[i], is_expert)

    def sample(
        self,
        batch_size: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample a random batch of (image, proprio, expert_action) tuples.

        Args:
            batch_size: Number of samples.

        Returns:
            Tuple of (images, proprios, actions) arrays.
        """
        n = len(self)
        if n == 0:
            raise RuntimeError("Buffer is empty.")
        indices = np.random.randint(0, n, size=batch_size)

        images_list = list(self._images)
        proprio_list = list(self._proprio)
        actions_list = list(self._actions)

        return (
            np.stack([images_list[i] for i in indices]),
            np.stack([proprio_list[i] for i in indices]),
            np.stack([actions_list[i] for i in indices]),
        )

    def __len__(self) -> int:
        return len(self._images)

    @property
    def total_added(self) -> int:
        """Total number of transitions ever added (including overwritten)."""
        return self._total_added

    @property
    def expert_fraction(self) -> float:
        """Fraction of current buffer that contains expert demonstrations."""
        if len(self) == 0:
            return 0.0
        return sum(self._is_expert) / len(self)


# ---------------------------------------------------------------------------
# Beta Schedules
# ---------------------------------------------------------------------------


class BetaSchedule:
    """Mixing coefficient β schedule for DAgger.

    β_t controls the probability of using the learner policy at iteration t.
    At β_t = 0 the expert always acts; at β_t = 1 the learner always acts.

    Args:
        schedule: One of 'linear', 'exponential', 'cosine', 'constant'.
        n_iterations: Total number of DAgger iterations.
        beta_start: Initial β value (default 0.0 → expert only).
        beta_end: Final β value (default 1.0 → learner only).
    """

    SCHEDULES = ("linear", "exponential", "cosine", "constant")

    def __init__(
        self,
        schedule: str = "linear",
        n_iterations: int = 50,
        beta_start: float = 0.0,
        beta_end: float = 1.0,
    ) -> None:
        assert schedule in self.SCHEDULES, f"Unknown schedule '{schedule}'"
        self.schedule = schedule
        self.n_iterations = max(n_iterations, 1)
        self.beta_start = beta_start
        self.beta_end = beta_end

    def __call__(self, iteration: int) -> float:
        """Return β for the given DAgger iteration index.

        Args:
            iteration: Zero-indexed iteration number.

        Returns:
            Beta value in [0, 1].
        """
        t = min(max(iteration, 0), self.n_iterations - 1)
        progress = t / max(self.n_iterations - 1, 1)

        if self.schedule == "linear":
            beta = self.beta_start + progress * (self.beta_end - self.beta_start)
        elif self.schedule == "exponential":
            # Exponential decay of expert probability
            beta = 1.0 - (1.0 - self.beta_start) * math.exp(-5.0 * progress)
        elif self.schedule == "cosine":
            beta = self.beta_start + 0.5 * (self.beta_end - self.beta_start) * (
                1 - math.cos(math.pi * progress)
            )
        else:  # constant
            beta = self.beta_end

        return float(np.clip(beta, 0.0, 1.0))


# ---------------------------------------------------------------------------
# DAgger Policy
# ---------------------------------------------------------------------------


class DAggerPolicy(nn.Module):
    """DAgger wrapper around a BC policy with safety constraints.

    Manages the DAgger training loop:
    1. Roll out the current mixture policy (β_t → learner, 1-β_t → expert).
    2. Collect expert labels for all visited states.
    3. Aggregate into the dataset buffer.
    4. Retrain the learner policy on the aggregated dataset.
    5. Repeat for N iterations.

    The expert is modelled as a callable: expert(image, proprio) → action_chunk.
    In practice, this is implemented by the simulation expert or a human operator
    via teleoperation.

    Args:
        bc_policy: Underlying BC policy to train via DAgger.
        beta_schedule: Schedule for expert → learner transition.
        safety: Safety constraint handler.
        buffer_capacity: Maximum buffer size.
        action_dim: Action dimensionality.
        action_chunk_size: Action chunk length.
        device: Torch device.
    """

    def __init__(
        self,
        bc_policy: BCPolicy,
        beta_schedule: Optional[BetaSchedule] = None,
        safety: Optional[SafetyConstraints] = None,
        buffer_capacity: int = 100_000,
        action_dim: int = 16,
        action_chunk_size: int = 16,
        device: str = "cuda",
    ) -> None:
        super().__init__()
        self.bc_policy = bc_policy
        self.beta_schedule = beta_schedule or BetaSchedule()
        self.safety = safety or SafetyConstraints()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.bc_policy.to(self.device)

        self.buffer = AggregationBuffer(
            capacity=buffer_capacity,
            action_dim=action_dim,
            action_chunk_size=action_chunk_size,
        )

        self._iteration = 0
        self._step_count = 0
        self._expert_interventions = 0

    @property
    def beta(self) -> float:
        """Current beta value (probability of using learner policy)."""
        return self.beta_schedule(self._iteration)

    def select_action(
        self,
        image: torch.Tensor,
        proprio: torch.Tensor,
        expert_fn: Callable[[torch.Tensor, torch.Tensor], np.ndarray],
        eef_pos: Optional[np.ndarray] = None,
        force_torque: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        """Select an action using the DAgger mixture policy.

        With probability β, executes the learner action; with probability 1-β,
        executes the expert action. Regardless of who acts, the expert action
        is collected for dataset aggregation.

        Args:
            image: Observation image(s) of shape (T, C, H, W) or (C, H, W).
            proprio: Proprioceptive state of shape (obs_dim,).
            expert_fn: Callable that returns expert action chunk given image
                and proprio tensors.
            eef_pos: Current end-effector positions of shape (2, 3) for safety
                clipping.
            force_torque: Current force/torque wrench of shape (6,) for safety
                monitoring.

        Returns:
            Tuple of (executed_action, used_expert) where used_expert is True
            when the expert acted.
        """
        # Always query the expert for labelling
        with torch.no_grad():
            expert_action = expert_fn(image, proprio)  # (chunk, action_dim)

        # Check force safety (always triggers expert)
        force_violation = False
        if force_torque is not None:
            force_violation = self.safety.check_force_violation(force_torque)

        use_expert = (np.random.random() > self.beta) or force_violation

        if use_expert:
            action_chunk = expert_action
            self._expert_interventions += 1
        else:
            # Use learner policy
            if image.dim() == 3:
                image = image.unsqueeze(0).unsqueeze(0)
            elif image.dim() == 4:
                image = image.unsqueeze(0)
            proprio_in = proprio.unsqueeze(0).to(self.device)
            image_in = image.to(self.device)

            with torch.no_grad():
                learner_chunk = self.bc_policy(image_in, proprio_in)
            action_chunk = learner_chunk.squeeze(0).cpu().numpy()

        # Apply safety clipping
        action_chunk[0], violated = self.safety.clip_action(action_chunk[0], eef_pos)

        self._step_count += 1
        return action_chunk, use_expert

    def add_to_buffer(
        self,
        image: np.ndarray,
        proprio: np.ndarray,
        expert_action: np.ndarray,
    ) -> None:
        """Add a labelled transition to the aggregation buffer.

        Args:
            image: Observation frame(s).
            proprio: Proprioceptive state.
            expert_action: Expert action chunk.
        """
        self.buffer.add(image, proprio, expert_action, is_expert=True)

    def increment_iteration(self) -> None:
        """Advance to the next DAgger iteration (updates β)."""
        self._iteration += 1
        logger.info(
            f"DAgger iteration {self._iteration}: β={self.beta:.3f}, "
            f"buffer_size={len(self.buffer)}, "
            f"expert_fraction={self.buffer.expert_fraction:.2%}"
        )

    def get_training_batch(
        self,
        batch_size: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a training batch from the aggregation buffer.

        Args:
            batch_size: Number of samples.

        Returns:
            Tuple of (images_tensor, proprio_tensor, actions_tensor) on device.
        """
        images, proprios, actions = self.buffer.sample(batch_size)
        return (
            torch.from_numpy(images).float().to(self.device),
            torch.from_numpy(proprios).float().to(self.device),
            torch.from_numpy(actions).float().to(self.device),
        )

    def stats(self) -> Dict[str, float]:
        """Return current DAgger statistics for logging."""
        return {
            "iteration": self._iteration,
            "beta": self.beta,
            "buffer_size": len(self.buffer),
            "expert_fraction": self.buffer.expert_fraction,
            "expert_interventions": self._expert_interventions,
            "safety_violations": self.safety.violation_count,
            "total_steps": self._step_count,
        }

# add action noise during DAgger data collection for better exploration
# helps prevent the learned policy from getting stuck in sub-optimal loops
DAGGER_EXPLORATION_NOISE = 0.02  # std dev in normalized action space

def apply_exploration_noise(action, noise_scale=DAGGER_EXPLORATION_NOISE):
    import numpy as np
    return action + np.random.randn(*action.shape) * noise_scale
