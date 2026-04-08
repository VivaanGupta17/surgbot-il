"""
Behavioral Cloning (BC) policy for surgical robot imitation learning.

Implements:
- ResNet18 visual encoder for image observations
- CNN + MLP policy network mapping image → action
- Action chunking: predict N future actions, execute first K
- Temporal ensemble of overlapping action chunk predictions

References:
- Florence et al., "Implicit Behavioral Cloning." CoRL 2021.
- Zhao et al., "Learning Fine-Grained Bimanual Manipulation." RSS 2023.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, ResNet18_Weights


# ---------------------------------------------------------------------------
# Visual Encoder
# ---------------------------------------------------------------------------


class ResNet18Encoder(nn.Module):
    """ResNet-18 visual encoder with optional spatial softmax pooling.

    Extracts a feature vector from a single RGB frame. The final fully-
    connected layer of the original ResNet-18 is replaced with a configurable
    linear projection so the feature dimension can be adjusted without loading
    the classification weights.

    Args:
        out_dim: Dimensionality of the output feature vector.
        pretrained: Whether to initialise with ImageNet weights.
        freeze_backbone: If True, freeze all weights except the projection head.
        spatial_softmax: Replace global average pooling with spatial softmax
            pooling (retains spatial structure, often better for manipulation).
    """

    def __init__(
        self,
        out_dim: int = 512,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        spatial_softmax: bool = False,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Remove classification head; keep up to the last conv block.
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])  # → (B, 512, H', W')

        self.spatial_softmax = spatial_softmax
        if spatial_softmax:
            # Spatial softmax produces 2 coordinates per channel → 512*2 = 1024
            self.pool = SpatialSoftmax(num_channels=512, temperature=1.0)
            pool_out_dim = 512 * 2
        else:
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            pool_out_dim = 512

        self.projection = nn.Linear(pool_out_dim, out_dim)

        if freeze_backbone:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: RGB image tensor of shape (B, C, H, W), values in [0, 1].

        Returns:
            Feature vector of shape (B, out_dim).
        """
        features = self.encoder(x)           # (B, 512, H', W')
        if self.spatial_softmax:
            pooled = self.pool(features)     # (B, 512*2)
        else:
            pooled = self.pool(features)     # (B, 512, 1, 1)
            pooled = pooled.flatten(1)       # (B, 512)
        return self.projection(pooled)       # (B, out_dim)


class SpatialSoftmax(nn.Module):
    """Spatial softmax pooling layer.

    Computes the expected 2-D position of each feature channel using a
    softmax over spatial locations.

    Args:
        num_channels: Number of feature channels C.
        height: Feature map height H'. If None, inferred at runtime.
        width: Feature map width W'. If None, inferred at runtime.
        temperature: Sharpness of the softmax; lower → sharper peaks.
    """

    def __init__(
        self,
        num_channels: int,
        height: Optional[int] = None,
        width: Optional[int] = None,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.temperature = temperature
        self._height = height
        self._width = width
        self._pos = None  # cached position grid

    def _make_position_grid(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        xs = torch.linspace(-1, 1, w, device=device)
        ys = torch.linspace(-1, 1, h, device=device)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")  # (H, W) each
        pos = torch.stack([grid_x, grid_y], dim=0)               # (2, H, W)
        return pos.view(2, h * w)                                 # (2, H*W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Feature maps of shape (B, C, H, W).

        Returns:
            Expected positions of shape (B, C*2).
        """
        b, c, h, w = x.shape
        pos = self._make_position_grid(h, w, x.device)           # (2, H*W)

        x_flat = x.view(b, c, h * w)                             # (B, C, H*W)
        weights = F.softmax(x_flat / self.temperature, dim=-1)   # (B, C, H*W)

        # Expected position per channel: (B, C, 1) x (1, 2, H*W) → (B, C, 2)
        expected = torch.einsum("bcn,kn->bck", weights, pos)     # (B, C, 2)
        return expected.view(b, c * 2)                            # (B, C*2)


# ---------------------------------------------------------------------------
# BC Policy Network
# ---------------------------------------------------------------------------


class BCPolicy(nn.Module):
    """Behavioral cloning policy with optional action chunking.

    Architecture:
        1. ResNet-18 visual encoder processes each image in the observation
           history.
        2. Proprioceptive features are embedded with a small MLP.
        3. Concatenated image + proprioception features pass through an MLP
           policy head.
        4. Output is a flat vector of shape (action_chunk_size * action_dim,),
           reshaped to (action_chunk_size, action_dim) during inference.

    Action representation:
        End-effector delta pose: (Δx, Δy, Δz, Δqx, Δqy, Δqz, Δqw) for each
        arm + gripper aperture [0, 1].  Default action_dim = 8 per arm = 16
        for bimanual.

    Args:
        obs_dim: Dimensionality of proprioceptive observation vector.
        action_dim: Number of action dimensions (default 16 for bimanual).
        action_chunk_size: Number of future actions to predict per forward pass.
        image_feature_dim: Output dimensionality of the visual encoder.
        hidden_dims: Hidden layer sizes of the MLP policy head.
        n_image_history: Number of consecutive frames stacked as input.
        dropout: Dropout probability in the MLP layers.
        pretrained_encoder: Whether to use ImageNet-pretrained ResNet-18.
    """

    def __init__(
        self,
        obs_dim: int = 14,
        action_dim: int = 16,
        action_chunk_size: int = 16,
        image_feature_dim: int = 512,
        hidden_dims: Tuple[int, ...] = (1024, 512, 256),
        n_image_history: int = 1,
        dropout: float = 0.1,
        pretrained_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.action_chunk_size = action_chunk_size
        self.n_image_history = n_image_history

        # Visual encoder (shared weights across history frames)
        self.visual_encoder = ResNet18Encoder(
            out_dim=image_feature_dim,
            pretrained=pretrained_encoder,
        )

        # Proprioception embedding
        self.proprio_mlp = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
        )

        # Policy MLP head
        in_dim = image_feature_dim * n_image_history + 128
        layers: List[nn.Module] = []
        for h_dim in hidden_dims:
            layers += [
                nn.Linear(in_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h_dim

        layers.append(nn.Linear(in_dim, action_dim * action_chunk_size))
        self.policy_mlp = nn.Sequential(*layers)

    def forward(
        self,
        images: torch.Tensor,
        proprioception: torch.Tensor,
    ) -> torch.Tensor:
        """Predict action chunk from current observation.

        Args:
            images: RGB frames of shape (B, T, C, H, W) where T is the number
                of history frames (n_image_history).
            proprioception: Joint angles and gripper state of shape (B, obs_dim).

        Returns:
            Action chunk of shape (B, action_chunk_size, action_dim).
        """
        b, t, c, h, w = images.shape
        assert t == self.n_image_history, (
            f"Expected {self.n_image_history} history frames, got {t}"
        )

        # Encode each frame and concatenate
        images_flat = images.view(b * t, c, h, w)
        img_features = self.visual_encoder(images_flat)             # (B*T, D)
        img_features = img_features.view(b, t * img_features.size(-1))  # (B, T*D)

        # Embed proprioception
        proprio_features = self.proprio_mlp(proprioception)         # (B, 128)

        # Concatenate and predict
        combined = torch.cat([img_features, proprio_features], dim=-1)  # (B, T*D+128)
        action_flat = self.policy_mlp(combined)                     # (B, chunk*action_dim)
        actions = action_flat.view(b, self.action_chunk_size, self.action_dim)
        return actions

    @torch.no_grad()
    def predict(
        self,
        images: torch.Tensor,
        proprioception: torch.Tensor,
    ) -> np.ndarray:
        """Inference helper. Returns numpy array on CPU.

        Args:
            images: (B, T, C, H, W) or (T, C, H, W) for single env.
            proprioception: (B, obs_dim) or (obs_dim,).

        Returns:
            Actions of shape (B, action_chunk_size, action_dim) as numpy array.
        """
        single = images.dim() == 4
        if single:
            images = images.unsqueeze(0)
            proprioception = proprioception.unsqueeze(0)

        self.eval()
        actions = self(images, proprioception)
        actions = actions.cpu().numpy()
        if single:
            actions = actions[0]
        return actions


# ---------------------------------------------------------------------------
# Temporal Ensemble
# ---------------------------------------------------------------------------


class TemporalEnsemble:
    """Combines overlapping action chunk predictions via exponential weighting.

    At each timestep the policy generates an action chunk of length T_chunk.
    Multiple predictions for the same future timestep are combined using
    exponential weights that down-weight older predictions.

    Args:
        action_dim: Dimensionality of a single action.
        chunk_size: Number of future actions predicted per call.
        k: Exponential decay coefficient. Weight of prediction j steps ago is
           exp(-k * j). Larger k → recent predictions dominate.
    """

    def __init__(
        self,
        action_dim: int = 16,
        chunk_size: int = 16,
        k: float = 0.01,
    ) -> None:
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.k = k

        # Queue stores (action_chunk, timestamp_of_prediction)
        self._queue: List[Tuple[np.ndarray, int]] = []
        self._step = 0

    def reset(self) -> None:
        """Clear all queued predictions (call at episode start)."""
        self._queue.clear()
        self._step = 0

    def push(self, action_chunk: np.ndarray) -> None:
        """Add a new action chunk prediction to the ensemble queue.

        Args:
            action_chunk: Array of shape (chunk_size, action_dim).
        """
        assert action_chunk.shape == (self.chunk_size, self.action_dim), (
            f"Expected shape ({self.chunk_size}, {self.action_dim}), "
            f"got {action_chunk.shape}"
        )
        self._queue.append((action_chunk.copy(), self._step))

    def get_action(self) -> np.ndarray:
        """Compute the temporally-ensembled action for the current timestep.

        Returns:
            Weighted average action of shape (action_dim,).

        Raises:
            RuntimeError: If the queue is empty.
        """
        if not self._queue:
            raise RuntimeError("No action chunks in queue. Call push() first.")

        actions: List[np.ndarray] = []
        weights: List[float] = []

        for chunk, pred_step in self._queue:
            offset = self._step - pred_step
            if 0 <= offset < self.chunk_size:
                w = np.exp(-self.k * offset)
                actions.append(chunk[offset])
                weights.append(w)

        if not actions:
            # Fallback: use the most recent chunk's first action
            chunk, _ = self._queue[-1]
            return chunk[0]

        weights_arr = np.array(weights)
        weights_arr /= weights_arr.sum()
        action = sum(w * a for w, a in zip(weights_arr, actions))
        return action

    def step(self) -> None:
        """Advance the internal clock by one timestep."""
        self._step += 1
        # Prune expired predictions
        self._queue = [
            (c, t) for c, t in self._queue
            if (self._step - t) < self.chunk_size
        ]


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------


def bc_loss(
    pred_actions: torch.Tensor,
    target_actions: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """MSE loss for behavioral cloning with optional timestep masking.

    Args:
        pred_actions: Predicted actions of shape (B, T, action_dim).
        target_actions: Ground-truth actions of shape (B, T, action_dim).
        mask: Boolean mask of shape (B, T). True → include in loss.

    Returns:
        Dictionary with keys ``total``, ``position``, ``orientation``,
        ``gripper`` for component-wise monitoring.
    """
    if mask is not None:
        pred_actions = pred_actions[mask]
        target_actions = target_actions[mask]

    # Split into positional, orientation (quaternion), gripper components
    # Assuming bimanual: 3+4+1 = 8 per arm, 16 total
    # pos: indices 0-2, 8-10; ori: 3-6, 11-14; gripper: 7, 15
    pos_idx = list(range(0, 3)) + list(range(8, 11))
    ori_idx = list(range(3, 7)) + list(range(11, 15))
    grip_idx = [7, 15]

    mse_pos = F.mse_loss(pred_actions[..., pos_idx], target_actions[..., pos_idx])
    mse_ori = F.mse_loss(pred_actions[..., ori_idx], target_actions[..., ori_idx])
    mse_grip = F.mse_loss(pred_actions[..., grip_idx], target_actions[..., grip_idx])

    total = mse_pos + 0.5 * mse_ori + mse_grip

    return {
        "total": total,
        "position": mse_pos,
        "orientation": mse_ori,
        "gripper": mse_grip,
    }

DEFAULT_CHUNK_SIZE = 8  # predict 8 steps, execute 4
