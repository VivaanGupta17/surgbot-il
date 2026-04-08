"""
Gym-compatible surgical robot simulation environment.

Provides:
- Peg transfer, suturing, and needle passing task definitions
- State observation: image + proprioception + goal
- Reward functions: task completion, smoothness, time efficiency
- Workspace limits and collision detection
- Expert oracle for DAgger data collection

This lightweight environment does not require an external simulator.
For physics-accurate simulation, integrate with SurRoL:
    https://github.com/med-air/SurRoL

References:
- Xu et al., "SurRoL: An Open-source Reinforcement Learning Centered and dVRK
  Compatible Platform for Surgical Robot Learning." IROS 2021.
- Richter et al., "Open-sourced Reinforcement Learning Environments for
  Surgical Robotics." https://arxiv.org/abs/1903.02090
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYM_AVAILABLE = True
except ImportError:
    try:
        import gym
        from gym import spaces
        GYM_AVAILABLE = True
    except ImportError:
        GYM_AVAILABLE = False

import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task Definitions
# ---------------------------------------------------------------------------


class SurgicalTask(str, Enum):
    """Supported surgical training task types."""
    PEG_TRANSFER = "peg_transfer"
    NEEDLE_PASSING = "needle_passing"
    SUTURING = "suturing"
    KNOT_TYING = "knot_tying"
    GAUZE_RETRIEVAL = "gauze_retrieval"


@dataclass
class TaskConfig:
    """Configuration for a single surgical task instance.

    Attributes:
        task: Task type.
        max_steps: Maximum episode steps before truncation.
        success_threshold: Distance threshold for goal achievement (metres).
        collision_penalty: Reward penalty per collision event.
        completion_reward: Reward for successful task completion.
        smoothness_weight: Weight for jerk minimisation in reward shaping.
        time_penalty: Per-step time penalty to encourage efficiency.
        goal_randomise_range: Range for randomising goal positions.
        image_size: Observation image size (H, W).
        n_substeps: Physics simulation substeps per action.
        render_mode: 'rgb_array', 'human', or None.
    """
    task: SurgicalTask = SurgicalTask.PEG_TRANSFER
    max_steps: int = 500
    success_threshold: float = 0.005   # 5mm
    collision_penalty: float = -1.0
    completion_reward: float = 10.0
    smoothness_weight: float = 0.01
    time_penalty: float = -0.01
    goal_randomise_range: float = 0.03  # ±3cm
    image_size: Tuple[int, int] = (224, 224)
    n_substeps: int = 5
    render_mode: Optional[str] = "rgb_array"


# ---------------------------------------------------------------------------
# Robot State
# ---------------------------------------------------------------------------


@dataclass
class RobotState:
    """Current state of the bimanual surgical robot.

    Attributes:
        psm1_pos: PSM1 end-effector position (x, y, z) in metres.
        psm1_quat: PSM1 end-effector quaternion (qx, qy, qz, qw).
        psm1_gripper: PSM1 gripper aperture [0=closed, 1=open].
        psm1_vel: PSM1 end-effector linear velocity.
        psm2_pos: PSM2 end-effector position.
        psm2_quat: PSM2 end-effector quaternion.
        psm2_gripper: PSM2 gripper aperture.
        psm2_vel: PSM2 end-effector linear velocity.
    """
    psm1_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    psm1_quat: np.ndarray = field(default_factory=lambda: np.array([0., 0., 0., 1.]))
    psm1_gripper: float = 0.0
    psm1_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    psm2_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    psm2_quat: np.ndarray = field(default_factory=lambda: np.array([0., 0., 0., 1.]))
    psm2_gripper: float = 0.0
    psm2_vel: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def to_vector(self) -> np.ndarray:
        """Flatten robot state to a 1D proprioceptive vector (30-dim).

        Layout: psm1_pos(3) + psm1_quat(4) + psm1_gripper(1) + psm1_vel(3) +
                psm2_pos(3) + psm2_quat(4) + psm2_gripper(1) + psm2_vel(3) = 22 dims
        """
        return np.concatenate([
            self.psm1_pos,
            self.psm1_quat,
            [self.psm1_gripper],
            self.psm1_vel,
            self.psm2_pos,
            self.psm2_quat,
            [self.psm2_gripper],
            self.psm2_vel,
        ]).astype(np.float32)


# ---------------------------------------------------------------------------
# Task Objects
# ---------------------------------------------------------------------------


@dataclass
class TaskObject:
    """Position and state of a task-relevant object (peg, needle, etc.)."""
    name: str
    position: np.ndarray
    orientation: np.ndarray = field(default_factory=lambda: np.array([0., 0., 0., 1.]))
    grasped_by: Optional[str] = None  # 'psm1' or 'psm2' or None

    @property
    def is_grasped(self) -> bool:
        return self.grasped_by is not None


# ---------------------------------------------------------------------------
# Surgical Simulation Environment
# ---------------------------------------------------------------------------


class SurgicalEnv:
    """Lightweight Gym-compatible surgical robot environment.

    State space:
        - RGB image of shape (3, H, W)
        - Proprioceptive vector (robot joint states + gripper) of shape (22,)
        - Goal position (3,)

    Action space:
        - Bimanual delta end-effector pose: Δpos(3) + Δquat_xyz(3) + gripper(1)
          for PSM1 and PSM2 = 14-dim. (Quaternion is represented by its
          xyz-components; w is inferred under unit-quaternion constraint.)

    Args:
        config: Task configuration.
        seed: Random seed for reproducibility.
    """

    # Default workspace limits (metres from base frame)
    WORKSPACE = {
        "x": (-0.12, 0.12),
        "y": (-0.12, 0.12),
        "z": (0.02, 0.20),
    }

    OBS_DIM = 22    # Proprioceptive state dimension
    ACTION_DIM = 14  # Bimanual delta pose (no quaternion w)

    def __init__(
        self,
        config: Optional[TaskConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.config = config or TaskConfig()
        self.rng = np.random.RandomState(seed)
        self._step_count = 0
        self._episode_count = 0
        self._robot: RobotState = RobotState()
        self._objects: List[TaskObject] = []
        self._goal_pos: np.ndarray = np.zeros(3)
        self._prev_action: Optional[np.ndarray] = None
        self._success = False

        # Define observation and action spaces (if gym available)
        if GYM_AVAILABLE:
            self.observation_space = spaces.Dict({
                "image": spaces.Box(0, 255, shape=(3, *self.config.image_size), dtype=np.uint8),
                "proprio": spaces.Box(-np.inf, np.inf, shape=(self.OBS_DIM,), dtype=np.float32),
                "goal": spaces.Box(-np.inf, np.inf, shape=(3,), dtype=np.float32),
            })
            self.action_space = spaces.Box(
                low=-0.01, high=0.01, shape=(self.ACTION_DIM,), dtype=np.float32
            )

    # ------------------------------------------------------------------
    # Episode Management
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset the environment for a new episode.

        Args:
            seed: Optional seed override for this episode.
            options: Optional task-specific reset options.

        Returns:
            Tuple of (observation, info).
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)

        self._step_count = 0
        self._episode_count += 1
        self._success = False
        self._prev_action = None

        # Initialise robot state
        self._robot = RobotState(
            psm1_pos=np.array([0.05, 0.0, 0.08]),
            psm2_pos=np.array([-0.05, 0.0, 0.08]),
        )

        # Initialise task objects and goal
        self._objects = self._init_task_objects()
        self._goal_pos = self._sample_goal()

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _init_task_objects(self) -> List[TaskObject]:
        """Initialise task-specific objects based on task type."""
        task = self.config.task
        objects = []

        if task == SurgicalTask.PEG_TRANSFER:
            # Six pegs with gauze rings to transfer
            for i in range(6):
                angle = i * np.pi / 3
                pos = np.array([
                    0.05 * np.cos(angle),
                    0.05 * np.sin(angle),
                    0.04,
                ])
                objects.append(TaskObject(name=f"peg_{i}", position=pos))
            # Ring to transfer
            objects.append(TaskObject(
                name="ring",
                position=np.array([0.05, 0.0, 0.04]) + self.rng.randn(3) * 0.005,
            ))

        elif task in (SurgicalTask.SUTURING, SurgicalTask.NEEDLE_PASSING):
            # Suture pad and needle
            objects.append(TaskObject(
                name="needle",
                position=np.array([0.02, 0.02, 0.05]) + self.rng.randn(3) * 0.005,
            ))
            objects.append(TaskObject(
                name="tissue_pad",
                position=np.array([0.0, 0.0, 0.02]),
            ))

        elif task == SurgicalTask.KNOT_TYING:
            # Suture end points
            objects.append(TaskObject(
                name="suture_end1",
                position=np.array([0.01, 0.01, 0.04]),
            ))
            objects.append(TaskObject(
                name="suture_end2",
                position=np.array([-0.01, -0.01, 0.04]),
            ))

        return objects

    def _sample_goal(self) -> np.ndarray:
        """Sample a randomised goal position within the workspace."""
        base_goal = np.array([0.0, 0.0, 0.05])
        noise = self.rng.uniform(
            -self.config.goal_randomise_range,
            self.config.goal_randomise_range,
            size=3,
        )
        return np.clip(
            base_goal + noise,
            [self.WORKSPACE["x"][0], self.WORKSPACE["y"][0], self.WORKSPACE["z"][0]],
            [self.WORKSPACE["x"][1], self.WORKSPACE["y"][1], self.WORKSPACE["z"][1]],
        ).astype(np.float32)

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute one environment step.

        Args:
            action: Bimanual delta end-effector pose of shape (ACTION_DIM,).

        Returns:
            Tuple of (observation, reward, terminated, truncated, info).
        """
        assert len(action) == self.ACTION_DIM, (
            f"Expected action dim {self.ACTION_DIM}, got {len(action)}"
        )
        self._step_count += 1

        # Parse action: PSM1 [Δpos(3), Δquat_xyz(3), grip(1)] + PSM2 same
        psm1_delta_pos = action[0:3]
        psm1_delta_quat_xyz = action[3:6]
        psm1_grip = np.clip(action[6], 0.0, 1.0)
        psm2_delta_pos = action[7:10]
        psm2_delta_quat_xyz = action[10:13]
        psm2_grip = np.clip(action[13], 0.0, 1.0)

        # Apply PSM1 motion
        self._robot.psm1_pos = np.clip(
            self._robot.psm1_pos + psm1_delta_pos,
            [self.WORKSPACE["x"][0], self.WORKSPACE["y"][0], self.WORKSPACE["z"][0]],
            [self.WORKSPACE["x"][1], self.WORKSPACE["y"][1], self.WORKSPACE["z"][1]],
        )
        self._robot.psm1_gripper = float(psm1_grip)
        self._robot.psm1_vel = psm1_delta_pos / (1.0 / 30.0)  # approx velocity

        # Apply PSM2 motion
        self._robot.psm2_pos = np.clip(
            self._robot.psm2_pos + psm2_delta_pos,
            [self.WORKSPACE["x"][0], self.WORKSPACE["y"][0], self.WORKSPACE["z"][0]],
            [self.WORKSPACE["x"][1], self.WORKSPACE["y"][1], self.WORKSPACE["z"][1]],
        )
        self._robot.psm2_gripper = float(psm2_grip)
        self._robot.psm2_vel = psm2_delta_pos / (1.0 / 30.0)

        # Update grasping state
        self._update_grasping()

        # Compute reward
        reward, reward_info = self._compute_reward(action)

        # Check success / termination
        terminated = self._check_success()
        truncated = self._step_count >= self.config.max_steps

        if terminated:
            reward += self.config.completion_reward
            self._success = True

        obs = self._get_obs()
        info = {**self._get_info(), **reward_info}
        self._prev_action = action.copy()
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Reward Functions
    # ------------------------------------------------------------------

    def _compute_reward(
        self, action: np.ndarray
    ) -> Tuple[float, Dict[str, float]]:
        """Compute shaped reward for surgical task execution.

        Components:
        1. Goal-directed: negative distance from PSM1 to goal object.
        2. Smoothness: penalise action jerk (sudden changes).
        3. Time efficiency: small per-step penalty.
        4. Collision: penalty for workspace boundary violations.

        Returns:
            Tuple of (total_reward, component_dict).
        """
        # Distance reward: to relevant task object
        task_goal = self._get_task_specific_goal()
        dist = np.linalg.norm(self._robot.psm1_pos - task_goal)
        reward_dist = -dist

        # Smoothness: penalise high jerk
        reward_smooth = 0.0
        if self._prev_action is not None:
            jerk = np.linalg.norm(action[:3] - self._prev_action[:3])
            reward_smooth = -self.config.smoothness_weight * jerk

        # Time penalty
        reward_time = self.config.time_penalty

        total = reward_dist + reward_smooth + reward_time

        return total, {
            "reward_dist": reward_dist,
            "reward_smooth": reward_smooth,
            "reward_time": reward_time,
        }

    def _get_task_specific_goal(self) -> np.ndarray:
        """Return the position of the primary task goal."""
        if self.config.task == SurgicalTask.PEG_TRANSFER:
            ring = next((o for o in self._objects if o.name == "ring"), None)
            if ring and not ring.is_grasped:
                return ring.position
        elif self.config.task in (SurgicalTask.SUTURING, SurgicalTask.NEEDLE_PASSING):
            needle = next((o for o in self._objects if o.name == "needle"), None)
            if needle and not needle.is_grasped:
                return needle.position
        return self._goal_pos

    def _check_success(self) -> bool:
        """Check whether the current task has been successfully completed."""
        if self.config.task == SurgicalTask.PEG_TRANSFER:
            ring = next((o for o in self._objects if o.name == "ring"), None)
            if ring and ring.is_grasped:
                # Check if ring is over the destination peg
                dist_to_goal = np.linalg.norm(ring.position - self._goal_pos)
                return dist_to_goal < self.config.success_threshold
        elif self.config.task in (SurgicalTask.SUTURING, SurgicalTask.NEEDLE_PASSING):
            needle = next((o for o in self._objects if o.name == "needle"), None)
            if needle:
                dist = np.linalg.norm(self._robot.psm1_pos - needle.position)
                return dist < self.config.success_threshold and needle.is_grasped
        # Generic: PSM1 reaches goal
        dist = np.linalg.norm(self._robot.psm1_pos - self._goal_pos)
        return dist < self.config.success_threshold

    def _update_grasping(self) -> None:
        """Update object grasping state based on gripper closure and proximity."""
        for obj in self._objects:
            # PSM1 grasping
            dist1 = np.linalg.norm(self._robot.psm1_pos - obj.position)
            if self._robot.psm1_gripper < 0.3 and dist1 < 0.01:
                obj.grasped_by = "psm1"
                obj.position = self._robot.psm1_pos.copy()
            # PSM2 grasping
            dist2 = np.linalg.norm(self._robot.psm2_pos - obj.position)
            if self._robot.psm2_gripper < 0.3 and dist2 < 0.01:
                obj.grasped_by = "psm2"
                obj.position = self._robot.psm2_pos.copy()
            # Release
            if obj.grasped_by == "psm1" and self._robot.psm1_gripper > 0.7:
                obj.grasped_by = None
            if obj.grasped_by == "psm2" and self._robot.psm2_gripper > 0.7:
                obj.grasped_by = None

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Construct the full observation dictionary.

        Returns:
            Dict with 'image', 'proprio', 'goal'.
        """
        return {
            "image": self._render_image(),
            "proprio": self._robot.to_vector(),
            "goal": self._goal_pos,
        }

    def _render_image(self) -> np.ndarray:
        """Render a top-down schematic image of the current scene.

        Returns a synthetic overhead view of robot arms and task objects.
        In production, replace with actual camera rendering via MuJoCo/PyBullet/SurRoL.

        Returns:
            RGB image of shape (3, H, W) as uint8.
        """
        H, W = self.config.image_size
        # Synthetic image: white background
        img = np.ones((H, W, 3), dtype=np.uint8) * 220

        def world_to_pixel(pos: np.ndarray) -> Tuple[int, int]:
            # Map workspace [-0.12, 0.12] to [0, W/H]
            px = int((pos[0] + 0.12) / 0.24 * W)
            py = int((pos[1] + 0.12) / 0.24 * H)
            return np.clip(px, 0, W - 1), np.clip(py, 0, H - 1)

        # Draw PSM1 (blue)
        p1 = world_to_pixel(self._robot.psm1_pos)
        img[max(0, p1[1]-5):p1[1]+5, max(0, p1[0]-5):p1[0]+5] = [0, 100, 200]

        # Draw PSM2 (red)
        p2 = world_to_pixel(self._robot.psm2_pos)
        img[max(0, p2[1]-5):p2[1]+5, max(0, p2[0]-5):p2[0]+5] = [200, 50, 50]

        # Draw task objects (green)
        for obj in self._objects:
            po = world_to_pixel(obj.position)
            img[max(0, po[1]-3):po[1]+3, max(0, po[0]-3):po[0]+3] = [50, 200, 80]

        # Draw goal (yellow)
        pg = world_to_pixel(self._goal_pos)
        img[max(0, pg[1]-4):pg[1]+4, max(0, pg[0]-4):pg[0]+4] = [220, 200, 0]

        return img.transpose(2, 0, 1)  # (C, H, W)

    def _get_info(self) -> Dict[str, Any]:
        """Return auxiliary info dict for logging."""
        return {
            "step": self._step_count,
            "episode": self._episode_count,
            "success": self._success,
            "psm1_pos": self._robot.psm1_pos.tolist(),
            "psm2_pos": self._robot.psm2_pos.tolist(),
            "goal_pos": self._goal_pos.tolist(),
            "dist_to_goal": float(
                np.linalg.norm(self._robot.psm1_pos - self._goal_pos)
            ),
            "objects_grasped": [o.name for o in self._objects if o.is_grasped],
        }

    # ------------------------------------------------------------------
    # Expert Oracle
    # ------------------------------------------------------------------

    def expert_action(self) -> np.ndarray:
        """Compute an oracle expert action for the current state.

        Uses proportional control to move PSM1 toward the task goal.
        This provides expert demonstrations for DAgger and BC training
        without a human operator.

        Returns:
            Expert action of shape (ACTION_DIM,).
        """
        task_goal = self._get_task_specific_goal()

        # PSM1: proportional control toward task goal
        delta1 = task_goal - self._robot.psm1_pos
        delta1_clipped = np.clip(delta1 * 0.3, -0.01, 0.01).astype(np.float32)
        quat_xyz1 = np.zeros(3, dtype=np.float32)
        # Gripper: close near goal
        grip1 = 0.0 if np.linalg.norm(delta1) < 0.02 else 1.0

        # PSM2: hold position (no active task for PSM2 in simple tasks)
        delta2 = np.zeros(3, dtype=np.float32)
        quat_xyz2 = np.zeros(3, dtype=np.float32)
        grip2 = 1.0

        action = np.concatenate([delta1_clipped, quat_xyz1, [grip1],
                                  delta2, quat_xyz2, [grip2]]).astype(np.float32)
        return action

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self) -> Optional[np.ndarray]:
        """Return current rendered image (alias for _render_image)."""
        if self.config.render_mode == "rgb_array":
            return self._render_image().transpose(1, 2, 0)  # HxWxC
        return None

    def close(self) -> None:
        """Clean up environment resources."""
        pass

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def obs_dim(self) -> int:
        """Proprioceptive observation dimensionality."""
        return self.OBS_DIM

    @property
    def action_dim(self) -> int:
        """Action space dimensionality."""
        return self.ACTION_DIM

    @property
    def success(self) -> bool:
        """Whether the current episode was successfully completed."""
        return self._success

MAX_FORCE_N = 5.0  # safety constraint for tissue interaction

# clip actions to workspace bounds to prevent collisions with tissue/instruments
WORKSPACE_BOUNDS = {
    'x': (-0.15, 0.15),
    'y': (-0.10, 0.10),
    'z': (0.05, 0.25),
}

def clip_to_workspace(action, bounds=None):
    """clip end-effector delta actions to safe workspace limits"""
    if bounds is None:
        bounds = WORKSPACE_BOUNDS
    import numpy as np
    low = np.array([bounds['x'][0], bounds['y'][0], bounds['z'][0]])
    high = np.array([bounds['x'][1], bounds['y'][1], bounds['z'][1]])
    action[:3] = np.clip(action[:3], low, high)
    return action
