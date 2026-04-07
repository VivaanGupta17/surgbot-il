"""
Diffusion Policy training loop.

Features:
- Noise prediction (epsilon) loss
- EMA model averaging for smooth inference weights
- Conditional generation on visual observations
- DDIM sampling for fast inference
- Cosine noise schedule
- Mixed precision training

References:
- Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion."
  RSS 2023. https://arxiv.org/abs/2303.04137
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, random_split

from src.data.jigsaws_dataset import JIGSAWSDataset, JIGSAWSTask
from src.models.diffusion_policy import DiffusionPolicy, EMAModel
from src.training.train_bc import _SyntheticDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class DiffusionTrainingConfig:
    """Configuration for Diffusion Policy training.

    Attributes:
        data_root: Path to JIGSAWS dataset.
        task: Surgical task name.
        output_dir: Output directory for checkpoints and logs.
        obs_dim: Proprioceptive state dimension.
        action_dim: Action space dimension.
        action_horizon: Number of actions to predict.
        obs_horizon: Number of conditioning observation frames.
        image_feature_dim: Visual encoder output size.
        num_diffusion_steps: Total DDPM diffusion steps T.
        num_inference_steps: DDIM steps during inference.
        beta_schedule: Noise variance schedule ('cosine', 'linear', 'sqrt').
        n_epochs: Total training epochs.
        batch_size: Mini-batch size.
        learning_rate: Learning rate.
        weight_decay: AdamW weight decay.
        grad_clip_norm: Gradient norm clipping.
        ema_decay: EMA decay coefficient.
        ema_update_every: EMA update frequency in steps.
        val_fraction: Validation data fraction.
        save_every_n_epochs: Checkpoint frequency.
        eval_every_n_epochs: Evaluation frequency.
        use_amp: Use automatic mixed precision.
        device: Training device.
        seed: Random seed.
    """
    data_root: str = "data/JIGSAWS"
    task: str = "Suturing"
    output_dir: str = "outputs/diffusion_training"
    obs_dim: int = 14
    action_dim: int = 16
    action_horizon: int = 16
    obs_horizon: int = 2
    image_feature_dim: int = 512
    num_diffusion_steps: int = 100
    num_inference_steps: int = 10
    beta_schedule: str = "cosine"
    n_epochs: int = 200
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-6
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.9999
    ema_update_every: int = 10
    val_fraction: float = 0.1
    save_every_n_epochs: int = 20
    eval_every_n_epochs: int = 10
    use_amp: bool = True
    device: str = "cuda"
    seed: int = 42


# ---------------------------------------------------------------------------
# Diffusion Trainer
# ---------------------------------------------------------------------------


class DiffusionTrainer:
    """Training manager for the Diffusion Policy.

    Args:
        config: Training configuration.
    """

    def __init__(self, config: DiffusionTrainingConfig) -> None:
        self.config = config
        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        Path(config.output_dir).mkdir(parents=True, exist_ok=True)
        self._setup_logging()

        self.model = self._build_model()
        self.ema = EMAModel(
            self.model,
            decay=config.ema_decay,
            update_every=config.ema_update_every,
        )
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.scaler = GradScaler(enabled=config.use_amp)
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.n_epochs * len(self.train_loader),
            eta_min=1e-6,
        )

        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

    def _setup_logging(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(Path(self.config.output_dir) / "training.log"),
            ],
        )

    def _build_model(self) -> DiffusionPolicy:
        model = DiffusionPolicy(
            obs_dim=self.config.obs_dim,
            action_dim=self.config.action_dim,
            action_horizon=self.config.action_horizon,
            obs_horizon=self.config.obs_horizon,
            image_feature_dim=self.config.image_feature_dim,
            num_diffusion_steps=self.config.num_diffusion_steps,
            num_inference_steps=self.config.num_inference_steps,
            beta_schedule=self.config.beta_schedule,
        ).to(self.device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Diffusion Policy parameters: {n_params:,}")
        return model

    def _build_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        try:
            dataset = JIGSAWSDataset(
                root=self.config.data_root,
                task=JIGSAWSTask(self.config.task),
                action_chunk_size=self.config.action_horizon,
                obs_history=self.config.obs_horizon,
                normalise_actions=True,
            )
        except FileNotFoundError:
            logger.warning("JIGSAWS not found. Using synthetic data.")
            dataset = _SyntheticDataset(
                n_samples=3000,
                obs_dim=self.config.obs_dim,
                action_dim=self.config.action_dim,
                chunk_size=self.config.action_horizon,
                n_history=self.config.obs_horizon,
            )

        n_val = max(1, int(len(dataset) * self.config.val_fraction))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(self.config.seed),
        )

        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size, shuffle=True,
            num_workers=4, pin_memory=True, drop_last=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.config.batch_size, shuffle=False,
            num_workers=2, pin_memory=True,
        )
        logger.info(f"Dataset: {n_train} train, {n_val} val")
        return train_loader, val_loader

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full diffusion policy training loop."""
        logger.info(
            f"Training Diffusion Policy: {self.config.task}, "
            f"{self.config.n_epochs} epochs on {self.device}"
        )

        for epoch in range(self.config.n_epochs):
            self.epoch = epoch + 1
            t0 = time.time()

            train_loss = self._train_epoch()
            dt = time.time() - t0

            log_str = (
                f"Epoch {self.epoch}/{self.config.n_epochs} "
                f"[{dt:.1f}s] loss={train_loss:.4f}"
            )

            if self.epoch % self.config.eval_every_n_epochs == 0:
                val_loss = self._validate()
                log_str += f" val_loss={val_loss:.4f}"

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint("best")
                    log_str += " [BEST]"

            logger.info(log_str)

            if self.epoch % self.config.save_every_n_epochs == 0:
                self._save_checkpoint(f"epoch_{self.epoch:04d}")

        logger.info(f"Training complete. Best val loss: {self.best_val_loss:.4f}")
        self._save_checkpoint("final")

    def _train_epoch(self) -> float:
        """Execute one training epoch.

        Returns:
            Mean training loss for this epoch.
        """
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in self.train_loader:
            images = batch["image"].to(self.device, non_blocking=True)
            proprio = batch["kinematics"].to(self.device, non_blocking=True)
            # Use last obs_horizon kinematics frames
            proprio_last = proprio[:, -1, :self.config.obs_dim]
            actions = batch["action_chunk"].to(self.device, non_blocking=True)
            actions = actions[..., :self.config.action_dim]

            # Ensure images have (B, T_obs, C, H, W) shape
            if images.dim() == 4:
                images = images.unsqueeze(1).expand(
                    -1, self.config.obs_horizon, -1, -1, -1
                )
            elif images.dim() == 5 and images.shape[1] < self.config.obs_horizon:
                # Repeat frames if not enough history
                images = images.expand(-1, self.config.obs_horizon, -1, -1, -1)

            self.optimizer.zero_grad()

            with autocast(enabled=self.config.use_amp):
                out = self.model(images, proprio_last, actions)
                loss = out["loss"]

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Update EMA
            self.ema.update(self.model)

            total_loss += loss.item()
            n_batches += 1
            self.global_step += 1

        return total_loss / max(n_batches, 1)

    def _validate(self) -> float:
        """Run validation and return mean loss."""
        # Use EMA model for validation
        self.ema.shadow_model.eval()
        total_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device)
                proprio = batch["kinematics"].to(self.device)
                proprio_last = proprio[:, -1, :self.config.obs_dim]
                actions = batch["action_chunk"].to(self.device)
                actions = actions[..., :self.config.action_dim]

                if images.dim() == 4:
                    images = images.unsqueeze(1).expand(
                        -1, self.config.obs_horizon, -1, -1, -1
                    )

                with autocast(enabled=self.config.use_amp):
                    out = self.ema.shadow_model(images, proprio_last, actions)
                    loss = out["loss"]

                total_loss += loss.item()
                n_batches += 1

        return total_loss / max(n_batches, 1)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    @torch.no_grad()
    def sample_actions(
        self,
        images: torch.Tensor,
        proprio: torch.Tensor,
        use_ema: bool = True,
        use_ddim: bool = True,
    ) -> np.ndarray:
        """Sample action chunk from the (EMA) model.

        Args:
            images: (B, T_obs, C, H, W).
            proprio: (B, obs_dim).
            use_ema: Whether to use the EMA shadow model.
            use_ddim: Whether to use DDIM (faster) or DDPM sampling.

        Returns:
            Action array of shape (B, T_action, action_dim).
        """
        model = self.ema.shadow_model if use_ema else self.model
        model.eval()
        actions = model.sample(images, proprio, use_ddim=use_ddim)
        return actions.cpu().numpy()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, tag: str) -> None:
        path = Path(self.config.output_dir) / f"checkpoint_{tag}.pt"
        torch.save(
            {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "model_state_dict": self.model.state_dict(),
                "ema_state_dict": self.ema.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "best_val_loss": self.best_val_loss,
                "config": vars(self.config),
            },
            path,
        )
        logger.info(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if "ema_state_dict" in ckpt:
            self.ema.shadow_model.load_state_dict(ckpt["ema_state_dict"])
        self.epoch = ckpt.get("epoch", 0)
        self.global_step = ckpt.get("global_step", 0)
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        logger.info(f"Loaded checkpoint (epoch {self.epoch})")
