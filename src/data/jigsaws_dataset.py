"""
JIGSAWS (JHU-ISI Gesture and Skill Assessment Working Set) dataset loader.

Provides:
- Task-specific datasets for Suturing (S), Needle Passing (NP), Knot Tying (KT)
- 76-dimensional kinematics parsing (position, velocity, gripper for both arms)
- Video frame extraction and temporal alignment with kinematics
- Gesture segmentation labels (G1-G11)
- LOSO (Leave-One-Surgeon-Out) cross-validation splits

Dataset must be downloaded separately after registration:
    https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/

References:
- Gao et al., "JHU-ISI Gesture and Skill Assessment Working Set (JIGSAWS):
  A Surgical Activity Dataset for Human Motion Modeling."
  MICCAI Workshop MBIA, 2014.
- Ahmidi et al., "A Dataset and Benchmarks for Segmentation and Recognition
  of Gestures in Robotic Surgery." IEEE TBME, 2017.
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class JIGSAWSTask(str, Enum):
    """JIGSAWS surgical task identifiers."""
    SUTURING = "Suturing"
    NEEDLE_PASSING = "Needle_Passing"
    KNOT_TYING = "Knot_Tying"


class SurgicalGesture(int, Enum):
    """JIGSAWS gesture vocabulary (unified across tasks).

    Not all gestures appear in every task. See dataset documentation for
    per-task gesture sets.
    """
    G1 = 1   # Reaching for needle with right hand
    G2 = 2   # Positioning needle
    G3 = 3   # Pushing needle through tissue
    G4 = 4   # Transferring needle from left to right
    G5 = 5   # Moving to center with needle in grip
    G6 = 6   # Pulling suture with left hand
    G7 = 7   # Orienting needle
    G8 = 8   # Using right hand to help tighten suture
    G9 = 9   # Loosening more suture
    G10 = 10  # Dropping suture at end and moving to end points
    G11 = 11  # Reaching for needle with left hand


# JIGSAWS kinematics column names (76 dimensions total)
# PSM = Patient Side Manipulator; ECM = Endoscope Camera Manipulator
KINEMATICS_COLUMNS = (
    # PSM1 (right arm): positions, velocities, gripper angle
    ["psm1_pos_x", "psm1_pos_y", "psm1_pos_z"]
    + [f"psm1_rot_{i}" for i in range(9)]   # rotation matrix (row-major)
    + ["psm1_vel_x", "psm1_vel_y", "psm1_vel_z"]
    + [f"psm1_angvel_{i}" for i in range(3)]
    + ["psm1_gripper_angle"]
    # PSM2 (left arm): same structure
    + ["psm2_pos_x", "psm2_pos_y", "psm2_pos_z"]
    + [f"psm2_rot_{i}" for i in range(9)]
    + ["psm2_vel_x", "psm2_vel_y", "psm2_vel_z"]
    + [f"psm2_angvel_{i}" for i in range(3)]
    + ["psm2_gripper_angle"]
    # Slave (combined readout): 38 additional dims
    # PSM1 slave
    + ["slave_psm1_pos_x", "slave_psm1_pos_y", "slave_psm1_pos_z"]
    + [f"slave_psm1_rot_{i}" for i in range(9)]
    + ["slave_psm1_vel_x", "slave_psm1_vel_y", "slave_psm1_vel_z"]
    + [f"slave_psm1_angvel_{i}" for i in range(3)]
    + ["slave_psm1_gripper_angle"]
    # PSM2 slave
    + ["slave_psm2_pos_x", "slave_psm2_pos_y", "slave_psm2_pos_z"]
    + [f"slave_psm2_rot_{i}" for i in range(9)]
    + ["slave_psm2_vel_x", "slave_psm2_vel_y", "slave_psm2_vel_z"]
    + [f"slave_psm2_angvel_{i}" for i in range(3)]
    + ["slave_psm2_gripper_angle"]
)

assert len(KINEMATICS_COLUMNS) == 76, f"Expected 76 columns, got {len(KINEMATICS_COLUMNS)}"

# JIGSAWS surgeons (coded B-I in the dataset)
SURGEON_IDS = ["B", "C", "D", "E", "F", "G", "H", "I"]

# Skill levels per surgeon (self-reported)
SURGEON_SKILL = {
    "B": "Expert",
    "C": "Intermediate",
    "D": "Novice",
    "E": "Expert",
    "F": "Intermediate",
    "G": "Intermediate",
    "H": "Novice",
    "I": "Expert",
}


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class KinematicsSegment:
    """A single trial's kinematics with gesture labels.

    Attributes:
        trial_id: Trial identifier (e.g., 'Suturing_B001').
        surgeon_id: Surgeon identifier (e.g., 'B').
        kinematics: Array of shape (T, 76).
        gesture_labels: Integer array of shape (T,) with gesture indices 1-11.
        timestamps: Array of shape (T,) in seconds.
        video_path: Optional path to the corresponding video file.
        skill_level: 'Novice', 'Intermediate', or 'Expert'.
    """
    trial_id: str
    surgeon_id: str
    kinematics: np.ndarray
    gesture_labels: np.ndarray
    timestamps: np.ndarray
    video_path: Optional[Path] = None
    skill_level: str = "Unknown"


@dataclass
class DemonstrationSample:
    """A single training sample from JIGSAWS.

    Attributes:
        image: RGB frame of shape (C, H, W) or None if video unavailable.
        kinematics: 76-dim kinematics vector at this timestep.
        action: Delta kinematics (next - current) as the training target.
        gesture_label: Integer gesture label [1-11].
        trial_id: Source trial identifier.
        timestep: Timestep index within the trial.
    """
    image: Optional[np.ndarray]
    kinematics: np.ndarray
    action: np.ndarray
    gesture_label: int
    trial_id: str
    timestep: int


# ---------------------------------------------------------------------------
# JIGSAWS Dataset
# ---------------------------------------------------------------------------


class JIGSAWSDataset(Dataset):
    """PyTorch Dataset for the JIGSAWS surgical gesture dataset.

    Loads kinematics and optionally video frames for one surgical task
    and provides per-timestep (image, kinematics, action) samples.

    Args:
        root: Path to the JIGSAWS dataset root directory.
        task: Which surgical task to load.
        surgeon_ids: List of surgeon IDs to include. If None, all are included.
        action_chunk_size: Number of future action steps per sample.
        obs_history: Number of historical kinematics timesteps to include.
        target_freq_hz: Target kinematics frequency after resampling.
        load_video: Whether to load video frames (requires cv2).
        image_size: Target image size (H, W) for resizing.
        gesture_filter: If provided, only include samples from these gestures.
        normalise_actions: Whether to apply per-dimension action normalisation.
        transform: Optional torchvision transform for images.
    """

    KINEMATICS_DIR = "kinematics/AllGestures"
    VIDEO_DIR = "video"
    TRANSCRIPTIONS_DIR = "transcriptions"

    def __init__(
        self,
        root: Union[str, Path],
        task: JIGSAWSTask = JIGSAWSTask.SUTURING,
        surgeon_ids: Optional[List[str]] = None,
        action_chunk_size: int = 16,
        obs_history: int = 1,
        target_freq_hz: float = 30.0,
        load_video: bool = False,
        image_size: Tuple[int, int] = (224, 224),
        gesture_filter: Optional[List[int]] = None,
        normalise_actions: bool = True,
        transform=None,
    ) -> None:
        self.root = Path(root) / task.value
        self.task = task
        self.surgeon_ids = surgeon_ids or SURGEON_IDS
        self.action_chunk_size = action_chunk_size
        self.obs_history = obs_history
        self.target_freq_hz = target_freq_hz
        self.load_video = load_video
        self.image_size = image_size
        self.gesture_filter = set(gesture_filter) if gesture_filter else None
        self.normalise_actions = normalise_actions
        self.transform = transform

        # Data loading
        self._segments: List[KinematicsSegment] = []
        self._samples: List[DemonstrationSample] = []
        self._action_stats: Optional[Dict[str, np.ndarray]] = None

        self._load_all_segments()
        self._compute_action_stats()
        self._build_sample_index()

        logger.info(
            f"Loaded JIGSAWS {task.value}: "
            f"{len(self._segments)} trials, {len(self._samples)} samples"
        )

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def _load_all_segments(self) -> None:
        """Load kinematics and gesture labels for all trials."""
        kinematics_dir = self.root / self.KINEMATICS_DIR
        transcriptions_dir = self.root / self.TRANSCRIPTIONS_DIR

        if not kinematics_dir.exists():
            raise FileNotFoundError(
                f"Kinematics directory not found: {kinematics_dir}\n"
                "Please download JIGSAWS from "
                "https://cirl.lcsr.jhu.edu/research/hmm/datasets/jigsaws_release/"
            )

        for surgeon_id in self.surgeon_ids:
            for repetition in range(1, 6):  # Typically up to 5 repetitions per surgeon
                trial_id = f"{self.task.value}_{surgeon_id}{repetition:03d}"
                kin_path = kinematics_dir / f"{trial_id}.txt"
                trans_path = transcriptions_dir / f"{trial_id}.txt"

                if not kin_path.exists():
                    continue

                try:
                    kinematics, timestamps = self._parse_kinematics(kin_path)
                    gesture_labels = self._parse_transcription(trans_path, len(timestamps))
                except Exception as e:
                    logger.warning(f"Failed to load {trial_id}: {e}")
                    continue

                # Locate corresponding video
                video_path = None
                if self.load_video:
                    video_dir = self.root / self.VIDEO_DIR
                    for ext in (".avi", ".mp4", ".mkv"):
                        candidate = video_dir / f"{trial_id}{ext}"
                        if candidate.exists():
                            video_path = candidate
                            break

                segment = KinematicsSegment(
                    trial_id=trial_id,
                    surgeon_id=surgeon_id,
                    kinematics=kinematics,
                    gesture_labels=gesture_labels,
                    timestamps=timestamps,
                    video_path=video_path,
                    skill_level=SURGEON_SKILL.get(surgeon_id, "Unknown"),
                )
                self._segments.append(segment)

        if not self._segments:
            logger.warning(
                f"No data found for surgeons {self.surgeon_ids} in {self.root}. "
                "Using synthetic dummy data for development."
            )
            self._segments = self._generate_dummy_segments()

    def _parse_kinematics(
        self, path: Path
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Parse a JIGSAWS kinematics file.

        Each row: timestamp [dim_0 dim_1 ... dim_75]

        Returns:
            Tuple of (kinematics, timestamps) arrays.
        """
        rows: List[List[float]] = []
        timestamps: List[float] = []
        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                timestamps.append(float(parts[0]))
                rows.append([float(v) for v in parts[1:77]])  # exactly 76 dims

        kinematics = np.array(rows, dtype=np.float32)
        timestamps_arr = np.array(timestamps, dtype=np.float64)
        return kinematics, timestamps_arr

    def _parse_transcription(
        self, path: Path, n_timesteps: int
    ) -> np.ndarray:
        """Parse JIGSAWS transcription file (gesture segmentation).

        Format: ``start_frame end_frame G{gesture_id}``

        Returns:
            Integer array of shape (n_timesteps,) with per-timestep labels.
        """
        labels = np.zeros(n_timesteps, dtype=np.int32)

        if not path.exists():
            return labels

        with open(path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 3:
                    continue
                start = int(parts[0]) - 1  # 1-indexed → 0-indexed
                end = min(int(parts[1]), n_timesteps)
                gesture_str = parts[2]  # e.g. 'G1'
                try:
                    gesture_id = int(gesture_str[1:])
                    labels[start:end] = gesture_id
                except (ValueError, IndexError):
                    continue

        return labels

    def _generate_dummy_segments(
        self, n_trials: int = 10, trial_length: int = 500
    ) -> List[KinematicsSegment]:
        """Generate synthetic JIGSAWS-like data for development/testing."""
        segments = []
        for i in range(n_trials):
            surgeon_id = SURGEON_IDS[i % len(SURGEON_IDS)]
            kinematics = np.random.randn(trial_length, 76).astype(np.float32) * 0.01
            timestamps = np.linspace(0, trial_length / self.target_freq_hz, trial_length)
            # Assign random gesture labels
            gesture_ids = [g.value for g in SurgicalGesture][:6]
            gesture_labels = np.random.choice(gesture_ids, size=trial_length).astype(np.int32)

            segments.append(KinematicsSegment(
                trial_id=f"dummy_{surgeon_id}{i:03d}",
                surgeon_id=surgeon_id,
                kinematics=kinematics,
                gesture_labels=gesture_labels,
                timestamps=timestamps,
                skill_level=SURGEON_SKILL.get(surgeon_id, "Unknown"),
            ))
        return segments

    # ------------------------------------------------------------------
    # Action statistics & normalisation
    # ------------------------------------------------------------------

    def _compute_action_stats(self) -> None:
        """Compute per-dimension mean and std of delta kinematics (actions)."""
        all_actions: List[np.ndarray] = []
        for seg in self._segments:
            if len(seg.kinematics) > 1:
                deltas = np.diff(seg.kinematics, axis=0)  # (T-1, 76)
                all_actions.append(deltas)

        if not all_actions:
            self._action_stats = None
            return

        all_actions_arr = np.concatenate(all_actions, axis=0)  # (N, 76)
        self._action_stats = {
            "mean": all_actions_arr.mean(axis=0).astype(np.float32),
            "std": (all_actions_arr.std(axis=0) + 1e-8).astype(np.float32),
        }

    def normalise_action(self, action: np.ndarray) -> np.ndarray:
        """Normalise action to zero mean, unit variance.

        Args:
            action: Shape (..., 76).

        Returns:
            Normalised action.
        """
        if self._action_stats is None or not self.normalise_actions:
            return action
        return (action - self._action_stats["mean"]) / self._action_stats["std"]

    def denormalise_action(self, action: np.ndarray) -> np.ndarray:
        """Invert per-dimension normalisation.

        Args:
            action: Normalised action shape (..., 76).

        Returns:
            Raw action in original kinematics units.
        """
        if self._action_stats is None or not self.normalise_actions:
            return action
        return action * self._action_stats["std"] + self._action_stats["mean"]

    # ------------------------------------------------------------------
    # Sample index
    # ------------------------------------------------------------------

    def _build_sample_index(self) -> None:
        """Build a flat list of (segment_idx, timestep) sample indices."""
        self._index: List[Tuple[int, int]] = []
        for seg_idx, seg in enumerate(self._segments):
            T = len(seg.kinematics)
            # Each valid timestep: needs obs_history past + action_chunk_size future
            start = self.obs_history - 1
            end = T - self.action_chunk_size
            if start >= end:
                continue
            for t in range(start, end):
                gesture = seg.gesture_labels[t]
                if self.gesture_filter and gesture not in self.gesture_filter:
                    continue
                self._index.append((seg_idx, t))

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Return a single training sample.

        Returns:
            Dictionary with keys:
                'kinematics': (obs_history, 76) kinematics history.
                'image': (C, H, W) RGB frame or zeros if unavailable.
                'action_chunk': (action_chunk_size, 76) action sequence.
                'gesture_label': scalar integer gesture label.
                'trial_id': source trial identifier string.
        """
        seg_idx, t = self._index[idx]
        seg = self._segments[seg_idx]

        # Kinematics history
        kin_history = seg.kinematics[t - self.obs_history + 1 : t + 1]  # (obs_history, 76)

        # Action chunk: delta kinematics
        future_kin = seg.kinematics[t : t + self.action_chunk_size + 1]
        action_chunk = np.diff(future_kin, axis=0).astype(np.float32)  # (chunk, 76)
        if self.normalise_actions:
            action_chunk = self.normalise_action(action_chunk)

        # Gesture label at current timestep
        gesture_label = int(seg.gesture_labels[t])

        # Image frame
        image = self._load_frame(seg, t)

        sample = {
            "kinematics": torch.from_numpy(kin_history.astype(np.float32)),
            "action_chunk": torch.from_numpy(action_chunk),
            "gesture_label": torch.tensor(gesture_label, dtype=torch.long),
        }

        if image is not None:
            if self.transform is not None:
                image_tensor = self.transform(image)
            else:
                image_tensor = torch.from_numpy(
                    image.transpose(2, 0, 1).astype(np.float32) / 255.0
                )
            sample["image"] = image_tensor
        else:
            sample["image"] = torch.zeros(3, *self.image_size)

        return sample

    def _load_frame(
        self, seg: KinematicsSegment, timestep: int
    ) -> Optional[np.ndarray]:
        """Load video frame at a given timestep if video is available.

        Args:
            seg: Kinematics segment with optional video_path.
            timestep: Frame index.

        Returns:
            HxWxC uint8 numpy array, or None if video unavailable.
        """
        if not self.load_video or seg.video_path is None:
            return None

        try:
            import cv2
            cap = cv2.VideoCapture(str(seg.video_path))
            cap.set(cv2.CAP_PROP_POS_FRAMES, timestep)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                return None
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.image_size[1], self.image_size[0]))
            return frame
        except ImportError:
            logger.warning("cv2 not installed. Cannot load video frames.")
            return None
        except Exception as e:
            logger.debug(f"Error loading frame {timestep} from {seg.video_path}: {e}")
            return None

    # ------------------------------------------------------------------
    # LOSO Splits
    # ------------------------------------------------------------------

    def get_loso_splits(self) -> List[Tuple["JIGSAWSDataset", "JIGSAWSDataset"]]:
        """Generate Leave-One-Surgeon-Out (LOSO) train/test split pairs.

        Returns:
            List of (train_dataset, test_dataset) pairs, one per surgeon.
            Each test set contains all trials from one held-out surgeon.
        """
        splits = []
        for test_surgeon in self.surgeon_ids:
            train_surgeon_ids = [s for s in self.surgeon_ids if s != test_surgeon]
            test_surgeon_ids = [test_surgeon]

            train_dataset = JIGSAWSDataset(
                root=self.root.parent,
                task=self.task,
                surgeon_ids=train_surgeon_ids,
                action_chunk_size=self.action_chunk_size,
                obs_history=self.obs_history,
                target_freq_hz=self.target_freq_hz,
                load_video=self.load_video,
                image_size=self.image_size,
                gesture_filter=list(self.gesture_filter) if self.gesture_filter else None,
                normalise_actions=self.normalise_actions,
            )
            test_dataset = JIGSAWSDataset(
                root=self.root.parent,
                task=self.task,
                surgeon_ids=test_surgeon_ids,
                action_chunk_size=self.action_chunk_size,
                obs_history=self.obs_history,
                target_freq_hz=self.target_freq_hz,
                load_video=self.load_video,
                image_size=self.image_size,
                gesture_filter=list(self.gesture_filter) if self.gesture_filter else None,
                normalise_actions=self.normalise_actions,
            )
            # Share normalisation statistics from training set
            test_dataset._action_stats = train_dataset._action_stats

            splits.append((train_dataset, test_dataset))

        return splits

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_gesture_distribution(self) -> Dict[int, int]:
        """Count samples per gesture class."""
        counts: Dict[int, int] = {}
        for seg_idx, t in self._index:
            g = int(self._segments[seg_idx].gesture_labels[t])
            counts[g] = counts.get(g, 0) + 1
        return dict(sorted(counts.items()))

    def get_trial_ids(self) -> List[str]:
        """Return list of all trial identifiers."""
        return [seg.trial_id for seg in self._segments]

    def get_surgeon_ids(self) -> List[str]:
        """Return list of surgeon IDs present in this dataset."""
        return list({seg.surgeon_id for seg in self._segments})

# fix: LOSO (leave-one-subject-out) cross-validation was including
# the test subject in the training fold due to off-by-one in subject list
def get_loso_splits(subjects, task='suturing'):
    """corrected LOSO splits - ensures test subject is fully excluded"""
    splits = []
    for test_subject in subjects:
        train_subjects = [s for s in subjects if s != test_subject]
        splits.append({'train': train_subjects, 'test': [test_subject]})
    return splits
