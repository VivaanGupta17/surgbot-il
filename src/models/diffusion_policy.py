"""
Diffusion Policy for surgical robot imitation learning.

Implements DDPM-based action denoising conditioned on visual observations.
Supports DDIM sampling for faster inference at test time.

References:
- Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion."
  RSS 2023. https://arxiv.org/abs/2303.04137
- Ho et al., "Denoising Diffusion Probabilistic Models." NeurIPS 2020.
- Song et al., "Denoising Diffusion Implicit Models." ICLR 2021.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.behavioral_cloning import ResNet18Encoder


# ---------------------------------------------------------------------------
# Noise Scheduling
# ---------------------------------------------------------------------------


class NoiseScheduler:
    """DDPM noise schedule with linear, cosine, or sqrt variance schedules.

    Args:
        num_diffusion_steps: Number of denoising steps T.
        beta_schedule: Type of variance schedule ('linear', 'cosine', 'sqrt').
        beta_start: Starting noise level.
        beta_end: Final noise level.
        clip_sample: Whether to clip denoised samples to [-1, 1].
        prediction_type: Either 'epsilon' (predict noise) or 'sample' (predict x0).
    """

    def __init__(
        self,
        num_diffusion_steps: int = 100,
        beta_schedule: str = "cosine",
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        clip_sample: bool = True,
        prediction_type: str = "epsilon",
    ) -> None:
        self.num_diffusion_steps = num_diffusion_steps
        self.clip_sample = clip_sample
        self.prediction_type = prediction_type

        betas = self._make_betas(num_diffusion_steps, beta_schedule, beta_start, beta_end)
        self.register_buffers(betas)

    def _make_betas(
        self,
        T: int,
        schedule: str,
        beta_start: float,
        beta_end: float,
    ) -> torch.Tensor:
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        elif schedule == "cosine":
            # Nichol & Dhariwal (2021) cosine schedule
            steps = T + 1
            t = torch.linspace(0, T, steps, dtype=torch.float64) / T
            alphas_cumprod = torch.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            return torch.clip(betas, 0.0001, 0.9999)
        elif schedule == "sqrt":
            return torch.linspace(beta_start**0.5, beta_end**0.5, T, dtype=torch.float64) ** 2
        else:
            raise ValueError(f"Unknown beta schedule: '{schedule}'")

    def register_buffers(self, betas: torch.Tensor) -> None:
        """Pre-compute all diffusion constants."""
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alphas_cumprod = alphas_cumprod.float()
        self.alphas_cumprod_prev = alphas_cumprod_prev.float()

        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).float()
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).float()
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - alphas_cumprod).float()
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod).float()
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / alphas_cumprod - 1).float()

        # Posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        ).float()
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(self.posterior_variance, min=1e-20)
        ).float()
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        ).float()
        self.posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod)
        ).float()

    def to(self, device: torch.device) -> "NoiseScheduler":
        """Move all schedule tensors to the specified device."""
        for attr in [
            "betas", "alphas", "alphas_cumprod", "alphas_cumprod_prev",
            "sqrt_alphas_cumprod", "sqrt_one_minus_alphas_cumprod",
            "log_one_minus_alphas_cumprod", "sqrt_recip_alphas_cumprod",
            "sqrt_recipm1_alphas_cumprod", "posterior_variance",
            "posterior_log_variance_clipped", "posterior_mean_coef1",
            "posterior_mean_coef2",
        ]:
            setattr(self, attr, getattr(self, attr).to(device))
        return self

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward diffusion q(x_t | x_0): add noise at timestep t.

        Args:
            x_start: Clean sample x_0 of shape (B, ...).
            t: Timestep indices of shape (B,).
            noise: Optional pre-sampled noise (same shape as x_start).

        Returns:
            Noisy sample x_t.
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, *([1] * (x_start.dim() - 1)))
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(
            -1, *([1] * (x_start.dim() - 1))
        )
        return sqrt_alpha * x_start + sqrt_one_minus * noise

    def predict_x0_from_eps(
        self, x_t: torch.Tensor, t: torch.Tensor, eps: torch.Tensor
    ) -> torch.Tensor:
        """Recover x_0 estimate from noise prediction eps."""
        recip = self.sqrt_recip_alphas_cumprod[t].view(-1, *([1] * (x_t.dim() - 1)))
        recipm1 = self.sqrt_recipm1_alphas_cumprod[t].view(-1, *([1] * (x_t.dim() - 1)))
        return recip * x_t - recipm1 * eps

    def p_mean_variance(
        self,
        model_output: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute the mean and variance of p(x_{t-1} | x_t)."""
        if self.prediction_type == "epsilon":
            x0_pred = self.predict_x0_from_eps(x_t, t, model_output)
        elif self.prediction_type == "sample":
            x0_pred = model_output
        else:
            raise ValueError(f"Unknown prediction_type: {self.prediction_type}")

        if self.clip_sample:
            x0_pred = x0_pred.clamp(-1.0, 1.0)

        mean_coef1 = self.posterior_mean_coef1[t].view(-1, *([1] * (x_t.dim() - 1)))
        mean_coef2 = self.posterior_mean_coef2[t].view(-1, *([1] * (x_t.dim() - 1)))
        posterior_mean = mean_coef1 * x0_pred + mean_coef2 * x_t

        posterior_log_var = self.posterior_log_variance_clipped[t].view(
            -1, *([1] * (x_t.dim() - 1))
        )
        return {"mean": posterior_mean, "log_variance": posterior_log_var, "x0_pred": x0_pred}

    @torch.no_grad()
    def p_sample(
        self,
        model_fn: torch.nn.Module,
        x_t: torch.Tensor,
        t: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Single reverse denoising step p(x_{t-1} | x_t).

        Args:
            model_fn: Noise prediction model.
            x_t: Noisy sample at timestep t.
            t: Timestep tensor of shape (B,).
            condition: Optional conditioning signal.

        Returns:
            Denoised sample x_{t-1}.
        """
        model_out = model_fn(x_t, t, condition)
        out = self.p_mean_variance(model_out, x_t, t)

        noise = torch.randn_like(x_t)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (x_t.dim() - 1)))
        sample = out["mean"] + nonzero_mask * torch.exp(0.5 * out["log_variance"]) * noise
        return sample

    @torch.no_grad()
    def ddim_sample(
        self,
        model_fn: torch.nn.Module,
        x_T: torch.Tensor,
        num_inference_steps: int = 10,
        condition: Optional[torch.Tensor] = None,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM accelerated sampling (Song et al., 2021).

        Args:
            model_fn: Noise prediction model.
            x_T: Initial noise sample of shape (B, T_action, action_dim).
            num_inference_steps: Number of DDIM denoising steps (< T).
            condition: Optional conditioning signal.
            eta: DDIM stochasticity parameter. 0 → deterministic.

        Returns:
            Denoised action sequence x_0.
        """
        # Select subset of timesteps
        step_size = self.num_diffusion_steps // num_inference_steps
        timesteps = list(range(0, self.num_diffusion_steps, step_size))[::-1]

        x = x_T
        for i, t_val in enumerate(timesteps):
            t_batch = torch.full((x.shape[0],), t_val, device=x.device, dtype=torch.long)
            eps = model_fn(x, t_batch, condition)

            alpha_bar = self.alphas_cumprod[t_val]
            alpha_bar_prev = (
                self.alphas_cumprod[timesteps[i + 1]] if i + 1 < len(timesteps)
                else torch.tensor(1.0)
            )

            # DDIM update rule
            x0_pred = (x - math.sqrt(1 - alpha_bar) * eps) / math.sqrt(alpha_bar)
            if self.clip_sample:
                x0_pred = x0_pred.clamp(-1.0, 1.0)

            sigma = eta * math.sqrt(
                (1 - alpha_bar_prev) / (1 - alpha_bar) * (1 - alpha_bar / alpha_bar_prev)
            )
            noise = torch.randn_like(x) if eta > 0 else torch.zeros_like(x)

            x = (
                math.sqrt(alpha_bar_prev) * x0_pred
                + math.sqrt(1 - alpha_bar_prev - sigma**2) * eps
                + sigma * noise
            )

        return x


# ---------------------------------------------------------------------------
# Conditional U-Net for Diffusion Policy
# ---------------------------------------------------------------------------


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for diffusion timestep t."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class ResidualBlock1D(nn.Module):
    """1D residual block with FiLM conditioning on timestep and observation.

    Args:
        in_channels: Input channel count.
        out_channels: Output channel count.
        cond_dim: Dimensionality of the conditioning vector.
        kernel_size: Convolution kernel size.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        cond_dim: int,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.GroupNorm(4, out_channels)
        self.norm2 = nn.GroupNorm(4, out_channels)

        # FiLM: scale and shift from conditioning
        self.film = nn.Linear(cond_dim, out_channels * 2)

        # Residual projection if channel mismatch
        self.residual_proj = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, L).
            cond: Conditioning vector of shape (B, cond_dim).

        Returns:
            Output tensor of shape (B, out_channels, L).
        """
        film_params = self.film(cond)  # (B, 2*out_channels)
        scale, shift = film_params.chunk(2, dim=-1)
        scale = scale.unsqueeze(-1)    # (B, out_channels, 1)
        shift = shift.unsqueeze(-1)

        h = self.conv1(x)
        h = self.norm1(h)
        h = h * (1 + scale) + shift   # FiLM modulation
        h = F.silu(h)
        h = self.conv2(h)
        h = self.norm2(h)
        h = F.silu(h)
        return h + self.residual_proj(x)


class ConditionalUNet(nn.Module):
    """1D Conditional U-Net for action denoising.

    Processes action sequences as 1D signals conditioned on visual
    observations and diffusion timestep embeddings.

    Args:
        action_dim: Dimensionality of the action space.
        obs_dim: Dimensionality of the flattened observation conditioning vector.
        time_emb_dim: Dimension of sinusoidal timestep embedding.
        down_channels: Channel counts for each encoder stage.
        up_channels: Channel counts for each decoder stage (reversed).
        kernel_size: Convolution kernel size.
    """

    def __init__(
        self,
        action_dim: int = 16,
        obs_dim: int = 640,  # image_feat(512) + proprio(128)
        time_emb_dim: int = 256,
        down_channels: Tuple[int, ...] = (256, 512, 1024),
        up_channels: Tuple[int, ...] = (1024, 512, 256),
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim

        # Timestep embedding MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        # Condition projection (obs + time → cond_dim)
        cond_dim = obs_dim + time_emb_dim
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 512),
        )
        cond_final_dim = 512

        # Input projection: action_dim → first channel
        in_ch = action_dim
        self.input_proj = nn.Conv1d(in_ch, down_channels[0], 1)

        # Encoder (downsampling) path
        self.down_blocks = nn.ModuleList()
        self.down_samples = nn.ModuleList()
        for out_ch in down_channels:
            self.down_blocks.append(
                nn.ModuleList([
                    ResidualBlock1D(in_ch, out_ch, cond_final_dim, kernel_size),
                    ResidualBlock1D(out_ch, out_ch, cond_final_dim, kernel_size),
                ])
            )
            self.down_samples.append(nn.Conv1d(out_ch, out_ch, 3, stride=2, padding=1))
            in_ch = out_ch

        # Bottleneck
        self.mid_block1 = ResidualBlock1D(in_ch, in_ch, cond_final_dim, kernel_size)
        self.mid_block2 = ResidualBlock1D(in_ch, in_ch, cond_final_dim, kernel_size)

        # Decoder (upsampling) path
        self.up_blocks = nn.ModuleList()
        self.up_samples = nn.ModuleList()
        for out_ch in up_channels:
            skip_ch = down_channels[len(up_channels) - len(self.up_blocks) - 1]
            self.up_samples.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv1d(in_ch, in_ch, 3, padding=1),
                )
            )
            self.up_blocks.append(
                nn.ModuleList([
                    ResidualBlock1D(in_ch + skip_ch, out_ch, cond_final_dim, kernel_size),
                    ResidualBlock1D(out_ch, out_ch, cond_final_dim, kernel_size),
                ])
            )
            in_ch = out_ch

        # Output projection back to action_dim
        self.output_proj = nn.Sequential(
            nn.GroupNorm(4, in_ch),
            nn.SiLU(),
            nn.Conv1d(in_ch, action_dim, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        obs_cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict noise (or x_0) for denoising step.

        Args:
            x: Noisy action sequence of shape (B, action_dim, T_action).
            t: Diffusion timestep of shape (B,).
            obs_cond: Observation conditioning of shape (B, obs_dim).

        Returns:
            Predicted noise of shape (B, action_dim, T_action).
        """
        # Build conditioning vector
        t_emb = self.time_mlp(t)  # (B, time_emb_dim)

        if obs_cond is not None:
            cond = torch.cat([obs_cond, t_emb], dim=-1)  # (B, obs_dim + time_emb_dim)
        else:
            cond = t_emb.new_zeros(t_emb.shape[0], self.cond_proj[0].in_features)
            cond[:, -t_emb.shape[-1]:] = t_emb

        cond = self.cond_proj(cond)  # (B, 512)

        # Encoder
        h = self.input_proj(x)  # (B, down_channels[0], L)
        skips = []
        for (blk1, blk2), downsample in zip(self.down_blocks, self.down_samples):
            h = blk1(h, cond)
            h = blk2(h, cond)
            skips.append(h)
            h = downsample(h)

        # Bottleneck
        h = self.mid_block1(h, cond)
        h = self.mid_block2(h, cond)

        # Decoder
        for (blk1, blk2), upsample, skip in zip(
            self.up_blocks, self.up_samples, reversed(skips)
        ):
            h = upsample(h)
            # Pad if needed (for non-power-of-2 sequence lengths)
            if h.shape[-1] < skip.shape[-1]:
                h = F.pad(h, (0, skip.shape[-1] - h.shape[-1]))
            elif h.shape[-1] > skip.shape[-1]:
                h = h[..., :skip.shape[-1]]
            h = torch.cat([h, skip], dim=1)
            h = blk1(h, cond)
            h = blk2(h, cond)

        return self.output_proj(h)


# ---------------------------------------------------------------------------
# Diffusion Policy
# ---------------------------------------------------------------------------


class DiffusionPolicy(nn.Module):
    """Diffusion-based visuomotor policy (Chi et al., 2023).

    Encodes visual observations, then denoises action sequences conditioned
    on the encoded features using a 1D U-Net score network.

    Args:
        obs_dim: Proprioceptive observation dimensionality.
        action_dim: Action space dimensionality.
        action_horizon: Number of actions to predict (T_action).
        obs_horizon: Number of observation frames to condition on.
        image_feature_dim: Visual encoder output size.
        num_diffusion_steps: Total diffusion steps T.
        num_inference_steps: DDIM steps during inference.
        beta_schedule: Variance schedule type.
        pretrained_encoder: Use ImageNet-pretrained ResNet-18.
    """

    def __init__(
        self,
        obs_dim: int = 14,
        action_dim: int = 16,
        action_horizon: int = 16,
        obs_horizon: int = 2,
        image_feature_dim: int = 512,
        num_diffusion_steps: int = 100,
        num_inference_steps: int = 10,
        beta_schedule: str = "cosine",
        pretrained_encoder: bool = True,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.obs_horizon = obs_horizon
        self.num_inference_steps = num_inference_steps

        # Visual encoder
        self.visual_encoder = ResNet18Encoder(
            out_dim=image_feature_dim,
            pretrained=pretrained_encoder,
        )

        # Proprioception embedding
        self.proprio_mlp = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )

        obs_cond_dim = image_feature_dim * obs_horizon + 128

        # Score network (conditional U-Net)
        self.score_net = ConditionalUNet(
            action_dim=action_dim,
            obs_dim=obs_cond_dim,
        )

        # Noise scheduler
        self.noise_scheduler = NoiseScheduler(
            num_diffusion_steps=num_diffusion_steps,
            beta_schedule=beta_schedule,
        )

    def _encode_obs(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
    ) -> torch.Tensor:
        """Encode observations into a conditioning vector.

        Args:
            images: Shape (B, T_obs, C, H, W).
            proprio: Shape (B, obs_dim).

        Returns:
            Conditioning vector of shape (B, obs_cond_dim).
        """
        b, t, c, h, w = images.shape
        img_flat = images.view(b * t, c, h, w)
        img_feat = self.visual_encoder(img_flat).view(b, -1)  # (B, t * img_feat_dim)
        proprio_feat = self.proprio_mlp(proprio)               # (B, 128)
        return torch.cat([img_feat, proprio_feat], dim=-1)

    def forward(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        actions: torch.Tensor,
        t: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute diffusion training loss (epsilon prediction).

        Args:
            images: Observation images of shape (B, T_obs, C, H, W).
            proprio: Proprioceptive state of shape (B, obs_dim).
            actions: Ground-truth action chunk of shape (B, T_action, action_dim).
            t: Optional timestep indices. If None, sampled uniformly.

        Returns:
            Dictionary with keys 'loss' and 'noise_pred'.
        """
        b = images.shape[0]
        device = images.device

        if t is None:
            t = torch.randint(
                0, self.noise_scheduler.num_diffusion_steps, (b,), device=device
            )

        # Encode observations
        obs_cond = self._encode_obs(images, proprio)            # (B, cond_dim)

        # Add noise to actions
        noise = torch.randn_like(actions)
        self.noise_scheduler.to(device)
        noisy_actions = self.noise_scheduler.q_sample(actions, t, noise)

        # Predict noise; reshape to (B, action_dim, T_action) for Conv1d
        noisy_actions_t = noisy_actions.permute(0, 2, 1)       # (B, action_dim, T_action)
        noise_pred = self.score_net(noisy_actions_t, t, obs_cond)
        noise_pred = noise_pred.permute(0, 2, 1)               # (B, T_action, action_dim)

        loss = F.mse_loss(noise_pred, noise)

        return {"loss": loss, "noise_pred": noise_pred}

    @torch.no_grad()
    def sample(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        use_ddim: bool = True,
    ) -> torch.Tensor:
        """Generate action chunk by denoising from Gaussian noise.

        Args:
            images: Observation images of shape (B, T_obs, C, H, W).
            proprio: Proprioceptive state of shape (B, obs_dim).
            use_ddim: If True, use DDIM sampling (faster). Otherwise, DDPM.

        Returns:
            Action chunk of shape (B, T_action, action_dim).
        """
        b = images.shape[0]
        device = images.device
        self.noise_scheduler.to(device)

        obs_cond = self._encode_obs(images, proprio)

        # Start from pure noise
        x = torch.randn(b, self.action_horizon, self.action_dim, device=device)
        x_t = x.permute(0, 2, 1)  # (B, action_dim, T_action)

        def model_fn(x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
            return self.score_net(x_t, t, cond)

        if use_ddim:
            x_0_t = self.noise_scheduler.ddim_sample(
                model_fn, x_t, self.num_inference_steps, obs_cond
            )
        else:
            x_0_t = x_t
            for t_val in reversed(range(self.noise_scheduler.num_diffusion_steps)):
                t_batch = torch.full((b,), t_val, device=device, dtype=torch.long)
                x_0_t = self.noise_scheduler.p_sample(model_fn, x_0_t, t_batch, obs_cond)

        return x_0_t.permute(0, 2, 1)  # (B, T_action, action_dim)


# ---------------------------------------------------------------------------
# EMA Model Averaging
# ---------------------------------------------------------------------------


class EMAModel:
    """Exponential Moving Average of model parameters.

    Maintains a shadow copy of model weights updated via EMA.
    Used during training to produce smooth, high-quality inference checkpoints.

    Args:
        model: The model to track.
        decay: EMA decay factor (higher → slower adaptation, smoother weights).
        update_after_step: Number of steps before EMA updates begin.
        update_every: Update EMA every this many training steps.
    """

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.9999,
        update_after_step: int = 100,
        update_every: int = 10,
    ) -> None:
        self.decay = decay
        self.update_after_step = update_after_step
        self.update_every = update_every
        self._step = 0

        # Shadow copy
        import copy
        self.shadow_model = copy.deepcopy(model)
        self.shadow_model.eval()
        for p in self.shadow_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA weights.

        Args:
            model: Source model with current training weights.
        """
        self._step += 1

        if self._step < self.update_after_step:
            self._copy_weights(model)
            return

        if self._step % self.update_every != 0:
            return

        # Decay schedule (gradually approach target decay)
        decay = min(self.decay, (1 + self._step) / (10 + self._step))

        for ema_p, model_p in zip(
            self.shadow_model.parameters(), model.parameters()
        ):
            ema_p.data.mul_(decay).add_(model_p.data, alpha=1 - decay)

    def _copy_weights(self, model: nn.Module) -> None:
        for ema_p, model_p in zip(
            self.shadow_model.parameters(), model.parameters()
        ):
            ema_p.data.copy_(model_p.data)

    def state_dict(self) -> dict:
        return self.shadow_model.state_dict()

DDIM_STEPS = 10  # fast inference mode
