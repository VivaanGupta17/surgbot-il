"""
Action Chunking Transformer (ACT) policy for surgical imitation learning.

Implements the ACT architecture from Zhao et al. (2023) with:
- CVAE encoder for diverse action generation during training
- Transformer policy for multi-step action prediction
- Temporal aggregation with exponential weighting
- Proprioception integration (joint angles + gripper state)

References:
- Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware."
  RSS 2023. https://arxiv.org/abs/2304.13705
- Kingma & Welling, "Auto-Encoding Variational Bayes." ICLR 2014.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.behavioral_cloning import ResNet18Encoder


# ---------------------------------------------------------------------------
# Positional Encoding
# ---------------------------------------------------------------------------


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding for Transformer sequence inputs.

    Args:
        d_model: Model embedding dimension.
        max_len: Maximum sequence length.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        d_model: int = 512,
        max_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input tensor.

        Args:
            x: Input of shape (B, seq_len, d_model).

        Returns:
            Position-encoded tensor.
        """
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


# ---------------------------------------------------------------------------
# CVAE (Conditional Variational Autoencoder)
# ---------------------------------------------------------------------------


class CVAEEncoder(nn.Module):
    """CVAE encoder: q(z | actions, obs) → (mu, log_var).

    Used during training to infer the style latent z from the full action chunk.
    During inference, z is sampled from the prior N(0, I).

    Args:
        action_dim: Action space dimensionality.
        action_chunk_size: Number of actions in a chunk.
        obs_cond_dim: Observation conditioning feature dimension.
        latent_dim: CVAE latent space dimension.
        d_model: Transformer hidden dimension.
        num_heads: Attention heads.
        num_layers: Transformer encoder depth.
    """

    def __init__(
        self,
        action_dim: int = 16,
        action_chunk_size: int = 100,
        obs_cond_dim: int = 512,
        latent_dim: int = 32,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        # Action token embedding
        self.action_embed = nn.Linear(action_dim, d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=action_chunk_size + 2)

        # Class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Observation conditioning (prepend as a token)
        self.obs_token_proj = nn.Linear(obs_cond_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)

        # Mean and log-variance projections
        self.fc_mu = nn.Linear(d_model, latent_dim)
        self.fc_log_var = nn.Linear(d_model, latent_dim)

    def forward(
        self,
        actions: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode action chunk + observation into latent parameters.

        Args:
            actions: Action chunk of shape (B, T_action, action_dim).
            obs_cond: Observation conditioning vector of shape (B, obs_cond_dim).

        Returns:
            Tuple of (mu, log_var), each of shape (B, latent_dim).
        """
        b = actions.size(0)

        # Embed actions
        action_tokens = self.action_embed(actions)  # (B, T_action, d_model)

        # Obs token
        obs_token = self.obs_token_proj(obs_cond).unsqueeze(1)  # (B, 1, d_model)

        # CLS token
        cls = self.cls_token.expand(b, -1, -1)  # (B, 1, d_model)

        # Concatenate: [CLS | OBS | a_0, ..., a_T]
        tokens = torch.cat([cls, obs_token, action_tokens], dim=1)
        tokens = self.pos_enc(tokens)

        encoded = self.transformer(tokens)
        encoded = self.norm(encoded)

        # Extract CLS representation
        cls_feat = encoded[:, 0]  # (B, d_model)

        mu = self.fc_mu(cls_feat)
        log_var = self.fc_log_var(cls_feat)
        return mu, log_var


class CVAE(nn.Module):
    """Conditional VAE for latent style encoding in ACT.

    During training, encodes action diversity into a latent space z.
    During inference, z is drawn from N(0, I) to enable diverse sampling.

    Args:
        action_dim: Action dimensionality.
        action_chunk_size: Actions per chunk.
        obs_cond_dim: Observation feature dimension.
        latent_dim: Latent space dimension.
        d_model: Transformer hidden dimension.
        kl_weight: Weighting factor for the KL divergence term.
    """

    def __init__(
        self,
        action_dim: int = 16,
        action_chunk_size: int = 100,
        obs_cond_dim: int = 512,
        latent_dim: int = 32,
        d_model: int = 512,
        kl_weight: float = 1e-4,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight

        self.encoder = CVAEEncoder(
            action_dim=action_dim,
            action_chunk_size=action_chunk_size,
            obs_cond_dim=obs_cond_dim,
            latent_dim=latent_dim,
            d_model=d_model,
        )

        # Projection from latent to conditioning token
        self.latent_proj = nn.Linear(latent_dim, d_model)

    def reparameterise(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """Apply the reparameterisation trick z = mu + eps * sigma.

        Args:
            mu: Mean of shape (B, latent_dim).
            log_var: Log variance of shape (B, latent_dim).

        Returns:
            Sampled latent z of shape (B, latent_dim).
        """
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def kl_divergence(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        """KL divergence KL[q(z|x,c) || p(z)] = N(0,I).

        Args:
            mu: Shape (B, latent_dim).
            log_var: Shape (B, latent_dim).

        Returns:
            Mean KL loss (scalar).
        """
        return -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

    def encode(
        self,
        actions: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode and sample z.

        Returns:
            Tuple of (z, mu, log_var).
        """
        mu, log_var = self.encoder(actions, obs_cond)
        z = self.reparameterise(mu, log_var)
        return z, mu, log_var

    def prior_sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample z from the prior N(0, I) for inference.

        Returns:
            z of shape (B, latent_dim).
        """
        return torch.randn(batch_size, self.latent_dim, device=device)


# ---------------------------------------------------------------------------
# ACT Policy (Action Chunking Transformer)
# ---------------------------------------------------------------------------


class ACTPolicy(nn.Module):
    """Action Chunking Transformer policy (Zhao et al., 2023).

    Architecture:
        1. ResNet-18 encodes each camera view.
        2. Proprioception (joint angles, gripper) is embedded into tokens.
        3. CVAE latent z (style token) is appended.
        4. All tokens pass through a Transformer encoder (obs encoder).
        5. Learnable action query tokens cross-attend to obs encoder output
           (Transformer decoder) to produce the action chunk.

    Args:
        obs_dim: Proprioceptive observation dimension.
        action_dim: Action space dimension.
        action_chunk_size: Number of future actions to predict.
        image_feature_dim: Visual encoder output dimension.
        n_cameras: Number of camera views.
        d_model: Transformer hidden dimension.
        num_heads: Attention heads.
        num_encoder_layers: Observation Transformer encoder depth.
        num_decoder_layers: Action Transformer decoder depth.
        latent_dim: CVAE latent dimension.
        kl_weight: KL loss weighting.
        dropout: Dropout probability.
    """

    def __init__(
        self,
        obs_dim: int = 14,
        action_dim: int = 16,
        action_chunk_size: int = 100,
        image_feature_dim: int = 512,
        n_cameras: int = 2,
        d_model: int = 512,
        num_heads: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 7,
        latent_dim: int = 32,
        kl_weight: float = 1e-4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.action_chunk_size = action_chunk_size

        # Visual encoders (one per camera)
        self.visual_encoders = nn.ModuleList([
            ResNet18Encoder(out_dim=image_feature_dim, pretrained=True)
            for _ in range(n_cameras)
        ])
        total_vis_dim = image_feature_dim * n_cameras

        # Observation conditioning feature dimension
        obs_cond_dim = total_vis_dim + obs_dim

        # CVAE for style encoding
        self.cvae = CVAE(
            action_dim=action_dim,
            action_chunk_size=action_chunk_size,
            obs_cond_dim=obs_cond_dim,
            latent_dim=latent_dim,
            d_model=d_model,
            kl_weight=kl_weight,
        )

        # Project inputs to d_model
        self.vis_proj = nn.Linear(total_vis_dim, d_model)
        self.proprio_proj = nn.Linear(obs_dim, d_model)
        self.latent_proj = nn.Linear(latent_dim, d_model)

        # Positional encoding for the observation sequence
        self.pos_enc = SinusoidalPositionalEncoding(d_model, dropout=dropout)

        # Observation Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.obs_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Learnable action query tokens
        self.action_queries = nn.Parameter(torch.zeros(1, action_chunk_size, d_model))
        nn.init.trunc_normal_(self.action_queries, std=0.02)

        # Action Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=d_model * 4,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # Action output projection
        self.action_proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, action_dim),
        )

    def _encode_observations(
        self,
        images: Tuple[torch.Tensor, ...],
        proprioception: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode multi-camera images and proprioception.

        Args:
            images: Tuple of (B, C, H, W) tensors, one per camera.
            proprioception: Shape (B, obs_dim).

        Returns:
            Tuple of (obs_cond, obs_tokens):
                obs_cond: (B, obs_cond_dim) for CVAE conditioning.
                obs_tokens: (B, n_tokens, d_model) for Transformer input.
        """
        vis_features = []
        for encoder, img in zip(self.visual_encoders, images):
            vis_features.append(encoder(img))       # (B, img_feat_dim)
        vis_cat = torch.cat(vis_features, dim=-1)   # (B, total_vis_dim)

        # CVAE conditioning vector (obs_cond_dim)
        obs_cond = torch.cat([vis_cat, proprioception], dim=-1)

        # Transformer tokens: [vis_token, proprio_token, latent_token]
        vis_token = self.vis_proj(vis_cat).unsqueeze(1)          # (B, 1, d_model)
        proprio_token = self.proprio_proj(proprioception).unsqueeze(1)  # (B, 1, d_model)

        return obs_cond, torch.cat([vis_token, proprio_token], dim=1)  # (B, 2, d_model)

    def forward(
        self,
        images: Tuple[torch.Tensor, ...],
        proprioception: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        During training (actions provided), encodes style via CVAE.
        During inference (actions=None), samples z from prior.

        Args:
            images: Tuple of camera image tensors (B, C, H, W).
            proprioception: Joint state (B, obs_dim).
            actions: Optional ground-truth actions (B, T_action, action_dim)
                for CVAE encoding during training.

        Returns:
            Dictionary with keys:
                'actions': predicted action chunk (B, T_action, action_dim).
                'kl_loss': KL divergence loss (scalar, 0 during inference).
                'mu': CVAE mean (B, latent_dim).
                'log_var': CVAE log variance (B, latent_dim).
        """
        b = proprioception.size(0)
        device = proprioception.device

        obs_cond, obs_tokens = self._encode_observations(images, proprioception)

        if actions is not None:
            # Training: encode style from expert actions
            z, mu, log_var = self.cvae.encode(actions, obs_cond)
            kl_loss = self.cvae.kl_divergence(mu, log_var)
        else:
            # Inference: sample from prior
            z = self.cvae.prior_sample(b, device)
            mu = torch.zeros(b, self.cvae.latent_dim, device=device)
            log_var = torch.zeros(b, self.cvae.latent_dim, device=device)
            kl_loss = torch.tensor(0.0, device=device)

        # Append latent token to observation sequence
        latent_token = self.latent_proj(z).unsqueeze(1)  # (B, 1, d_model)
        tokens = torch.cat([obs_tokens, latent_token], dim=1)  # (B, 3, d_model)
        tokens = self.pos_enc(tokens)

        # Encode observation tokens
        memory = self.obs_encoder(tokens)  # (B, 3, d_model)

        # Decode action queries
        query = self.action_queries.expand(b, -1, -1)  # (B, T_action, d_model)
        query = self.pos_enc(query)
        decoded = self.action_decoder(query, memory)   # (B, T_action, d_model)

        pred_actions = self.action_proj(decoded)       # (B, T_action, action_dim)

        return {
            "actions": pred_actions,
            "kl_loss": kl_loss,
            "mu": mu,
            "log_var": log_var,
        }

    def loss(
        self,
        images: Tuple[torch.Tensor, ...],
        proprioception: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute ACT training loss = L1(action) + kl_weight * KL.

        Args:
            images: Camera images.
            proprioception: Joint state.
            target_actions: Ground-truth actions (B, T_action, action_dim).

        Returns:
            Dictionary with 'total', 'action_l1', 'kl_loss' keys.
        """
        out = self.forward(images, proprioception, actions=target_actions)
        action_l1 = F.l1_loss(out["actions"], target_actions)
        kl = out["kl_loss"]
        total = action_l1 + self.cvae.kl_weight * kl
        return {"total": total, "action_l1": action_l1, "kl_loss": kl}


# ---------------------------------------------------------------------------
# Temporal Aggregation for ACT
# ---------------------------------------------------------------------------


class ACTTemporalAggregator:
    """Exponentially-weighted temporal aggregation for ACT action chunks.

    ACT generates overlapping action chunk predictions. This class combines
    them using exp(-k * j) weights where j is the prediction age in steps.

    Args:
        action_dim: Action dimensionality.
        chunk_size: Action chunk size.
        k: Exponential decay coefficient (Zhao et al. use k=0.01).
    """

    def __init__(
        self,
        action_dim: int = 16,
        chunk_size: int = 100,
        k: float = 0.01,
    ) -> None:
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.k = k
        self._predictions: list = []
        self._step = 0

    def reset(self) -> None:
        """Clear all predictions and reset step counter."""
        self._predictions.clear()
        self._step = 0

    def push(self, action_chunk: torch.Tensor) -> None:
        """Register a new action chunk prediction.

        Args:
            action_chunk: Shape (T_action, action_dim) tensor.
        """
        self._predictions.append((action_chunk.detach().cpu(), self._step))

    def get_action(self) -> torch.Tensor:
        """Compute temporally-aggregated action for current step.

        Returns:
            Weighted action tensor of shape (action_dim,).
        """
        if not self._predictions:
            raise RuntimeError("No predictions in buffer.")

        weighted_sum = torch.zeros(self.action_dim)
        weight_total = 0.0

        for chunk, pred_step in self._predictions:
            offset = self._step - pred_step
            if 0 <= offset < self.chunk_size:
                w = math.exp(-self.k * offset)
                weighted_sum += w * chunk[offset]
                weight_total += w

        if weight_total == 0.0:
            # Fallback to most recent chunk
            chunk, _ = self._predictions[-1]
            return chunk[0]

        return weighted_sum / weight_total

    def step(self) -> None:
        """Advance timestep and prune expired predictions."""
        self._step += 1
        self._predictions = [
            (c, t) for c, t in self._predictions
            if (self._step - t) < self.chunk_size
        ]
