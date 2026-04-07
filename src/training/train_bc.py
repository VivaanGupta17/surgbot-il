"""
Behavioral Cloning and DAgger training loop.

Features:
- MSE loss for continuous action prediction
- Action chunking loss (multi-step prediction)
- Temporal ensemble inference
- Mixed precision (AMP) training
- Gradient clipping
- Checkpoint saving and early stopping
- Weights & Biases logging (optional)

Usage:
    python scripts/train.py --config configs/suturing_bc_config.yaml
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, random_split

from src.data.jigsaws_dataset import JIGSAWSDataset, JIGSAWSTask
from src.models.behavioral_cloning import BCPolicy, TemporalEnsemble, bc_loss

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Training Configuration
# ---------------------------------------------------------------------------


@dataclass
class BCTrainingConfig:
    """Configuration for BC / DAgger training.

    Attributes:
        data_root: Path to JIGSAWS dataset root.
        task: Surgical task to train on.
        output_dir: Directory for checkpoints and logs.
        obs_dim: Proprioceptive observation dimension.
        action_dim: Action space dimension.
        action_chunk_size: Action prediction horizon.
        n_image_history: Number of historical frames.
        image_feature_dim: Visual encoder output size.
        hidden_dims: Policy MLP hidden layer sizes.
        n_epochs: Total training epochs.
        batch_size: Mini-batch size.
        learning_rate: Peak learning rate.
        weight_decay: AdamW weight decay.
        grad_clip_norm: Gradient clipping norm.
        warmup_epochs: Linear LR warmup duration.
        val_fraction: Fraction of training data for validation.
        save_every_n_epochs: Checkpoint frequency.
        eval_every_n_epochs: Evaluation frequency.
        use_amp: Whether to use automatic mixed precision.
        use_wandb: Whether to log to Weights & Biases.
        wandb_project: W&B project name.
        device: Training device ('cuda', 'cpu', 'mps').
        seed: Random seed.
    """
    data_root: str = "data/JIGSAWS"
    task: str = "Suturing"
    output_dir: str = "outputs/bc_training"
    obs_dim: int = 14
    action_dim: int = 16
    action_chunk_size: int = 16
    n_image_history: int = 1
    image_feature_dim: int = 512
    hidden_dims: Tuple[int, ...] = (1024, 512, 256)
    n_epochs: int = 100
    batch_size: int = 64
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    warmup_epochs: int = 5
    val_fraction: float = 0.1
    save_every_n_epochs: int = 10
    eval_every_n_epochs: int = 5
    use_amp: bool = True
    use_wandb: bool = False
    wandb_project: str = "surgbot-il"
    device: str = "cuda"
    seed: int = 42


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class BCTrainer:
    """Behavioral cloning trainer.

    Manages the full training pipeline including data loading, model
    initialisation, optimisation, validation, and checkpointing.

    Args:
        config: Training configuration.
    """

    def __init__(self, config: BCTrainingConfig) -> None:
        self.config = config
        self.device = torch.device(
            config.device if torch.cuda.is_available() else "cpu"
        )
        self._setup_seed()
        self._setup_output_dir()
        self._setup_logging()

        # Initialise components
        self.model = self._build_model()
        self.optimizer = self._build_optimizer()
        self.scaler = GradScaler(enabled=config.use_amp)
        self.train_loader, self.val_loader = self._build_dataloaders()
        self.scheduler = self._build_scheduler()
        self.ensemble = TemporalEnsemble(
            action_dim=config.action_dim,
            chunk_size=config.action_chunk_size,
        )

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self._history: List[Dict[str, float]] = []

        if config.use_wandb:
            self._init_wandb()

    def _setup_seed(self) -> None:
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

    def _setup_output_dir(self) -> None:
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

    def _setup_logging(self) -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(
                    Path(self.config.output_dir) / "training.log"
                ),
            ],
        )

    def _build_model(self) -> BCPolicy:
        """Instantiate and move model to device."""
        model = BCPolicy(
            obs_dim=self.config.obs_dim,
            action_dim=self.config.action_dim,
            action_chunk_size=self.config.action_chunk_size,
            image_feature_dim=self.config.image_feature_dim,
            hidden_dims=self.config.hidden_dims,
            n_image_history=self.config.n_image_history,
        ).to(self.device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Model parameters: {n_params:,}")
        return model

    def _build_optimizer(self) -> AdamW:
        """Build AdamW optimizer with weight decay on non-bias parameters."""
        decay_params = [p for n, p in self.model.named_parameters()
                        if "bias" not in n and "norm" not in n]
        no_decay_params = [p for n, p in self.model.named_parameters()
                           if "bias" in n or "norm" in n]
        param_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        return AdamW(param_groups, lr=self.config.learning_rate)

    def _build_dataloaders(self) -> Tuple[DataLoader, DataLoader]:
        """Build train and validation data loaders."""
        try:
            dataset = JIGSAWSDataset(
                root=self.config.data_root,
                task=JIGSAWSTask(self.config.task),
                action_chunk_size=self.config.action_chunk_size,
                obs_history=self.config.n_image_history,
                normalise_actions=True,
            )
        except FileNotFoundError:
            logger.warning(
                "JIGSAWS data not found. Using synthetic dataset for debugging."
            )
            dataset = _SyntheticDataset(
                n_samples=2000,
                obs_dim=self.config.obs_dim,
                action_dim=self.config.action_dim,
                chunk_size=self.config.action_chunk_size,
                n_history=self.config.n_image_history,
            )

        n_val = max(1, int(len(dataset) * self.config.val_fraction))
        n_train = len(dataset) - n_val
        train_ds, val_ds = random_split(
            dataset, [n_train, n_val],
            generator=torch.Generator().manual_seed(self.config.seed),
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )
        logger.info(
            f"Dataset: {n_train} train, {n_val} val samples"
        )
        return train_loader, val_loader

    def _build_scheduler(self) -> SequentialLR:
        """Build cosine annealing LR with linear warmup."""
        warmup_steps = self.config.warmup_epochs * len(self.train_loader)
        total_steps = self.config.n_epochs * len(self.train_loader)
        warmup_sched = LinearLR(
            self.optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_sched = CosineAnnealingLR(
            self.optimizer, T_max=total_steps - warmup_steps, eta_min=1e-6
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps],
        )

    def _init_wandb(self) -> None:
        """Initialise Weights & Biases logging."""
        try:
            import wandb
            wandb.init(
                project=self.config.wandb_project,
                config=vars(self.config),
                name=f"bc_{self.config.task}_{time.strftime('%Y%m%d_%H%M%S')}",
            )
        except ImportError:
            logger.warning("wandb not installed. Disabling W&B logging.")
            self.config.use_wandb = False

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop."""
        logger.info(f"Starting BC training on {self.device}")
        logger.info(f"Task: {self.config.task}, Epochs: {self.config.n_epochs}")

        for epoch in range(self.config.n_epochs):
            self.epoch = epoch + 1
            epoch_start = time.time()

            train_metrics = self._train_epoch()
            epoch_time = time.time() - epoch_start

            log_str = (
                f"Epoch {self.epoch}/{self.config.n_epochs} "
                f"[{epoch_time:.1f}s] "
                f"train_loss={train_metrics['total']:.4f} "
                f"lr={self.optimizer.param_groups[0]['lr']:.6f}"
            )

            if self.epoch % self.config.eval_every_n_epochs == 0:
                val_metrics = self._validate()
                log_str += f" val_loss={val_metrics['total']:.4f}"

                if val_metrics["total"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["total"]
                    self._save_checkpoint("best")
                    log_str += " [BEST]"

                if self.config.use_wandb:
                    import wandb
                    wandb.log({f"val/{k}": v for k, v in val_metrics.items()},
                               step=self.global_step)

            logger.info(log_str)

            if self.epoch % self.config.save_every_n_epochs == 0:
                self._save_checkpoint(f"epoch_{self.epoch:04d}")

            if self.config.use_wandb:
                import wandb
                wandb.log({f"train/{k}": v for k, v in train_metrics.items()},
                           step=self.global_step)

            self._history.append({**train_metrics, "epoch": self.epoch})

        logger.info(f"Training complete. Best val loss: {self.best_val_loss:.4f}")
        self._save_checkpoint("final")

    def _train_epoch(self) -> Dict[str, float]:
        """Run one training epoch.

        Returns:
            Dictionary of averaged metrics.
        """
        self.model.train()
        metrics = {k: 0.0 for k in ("total", "position", "orientation", "gripper")}
        n_batches = 0

        for batch in self.train_loader:
            images = batch["image"].to(self.device, non_blocking=True)  # (B, T, C, H, W)
            proprio = batch["kinematics"].to(self.device, non_blocking=True)
            # Use last timestep of kinematics history as proprioception
            proprio_last = proprio[:, -1, :self.config.obs_dim]
            target_actions = batch["action_chunk"].to(self.device, non_blocking=True)
            # Adapt action dim if needed
            target_actions = target_actions[..., :self.config.action_dim]

            self.optimizer.zero_grad()

            with autocast(enabled=self.config.use_amp):
                # Add time dimension for images if missing
                if images.dim() == 4:
                    images = images.unsqueeze(1)
                pred_actions = self.model(images, proprio_last)
                losses = bc_loss(pred_actions, target_actions)

            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip_norm
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            for k in metrics:
                metrics[k] += losses[k].item()
            n_batches += 1
            self.global_step += 1

        return {k: v / max(n_batches, 1) for k, v in metrics.items()}

    def _validate(self) -> Dict[str, float]:
        """Run validation epoch.

        Returns:
            Dictionary of averaged validation metrics.
        """
        self.model.eval()
        metrics = {k: 0.0 for k in ("total", "position", "orientation", "gripper")}
        n_batches = 0

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device)
                proprio = batch["kinematics"].to(self.device)
                proprio_last = proprio[:, -1, :self.config.obs_dim]
                target_actions = batch["action_chunk"].to(self.device)
                target_actions = target_actions[..., :self.config.action_dim]

                if images.dim() == 4:
                    images = images.unsqueeze(1)

                with autocast(enabled=self.config.use_amp):
                    pred_actions = self.model(images, proprio_last)
                    losses = bc_loss(pred_actions, target_actions)

                for k in metrics:
                    metrics[k] += losses[k].item()
                n_batches += 1

        return {k: v / max(n_batches, 1) for k, v in metrics.items()}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, tag: str) -> None:
        """Save model checkpoint.

        Args:
            tag: Checkpoint name tag (e.g., 'best', 'epoch_0010').
        """
        ckpt_path = Path(self.config.output_dir) / f"checkpoint_{tag}.pt"
        torch.save(
            {
                "epoch": self.epoch,
                "global_step": self.global_step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_val_loss": self.best_val_loss,
                "config": vars(self.config),
            },
            ckpt_path,
        )
        logger.info(f"Saved checkpoint: {ckpt_path}")

    def load_checkpoint(self, path: str) -> None:
        """Load a saved checkpoint.

        Args:
            path: Path to checkpoint .pt file.
        """
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.epoch = ckpt["epoch"]
        self.global_step = ckpt["global_step"]
        self.best_val_loss = ckpt.get("best_val_loss", float("inf"))
        logger.info(
            f"Loaded checkpoint from epoch {self.epoch}, "
            f"global_step={self.global_step}"
        )


# ---------------------------------------------------------------------------
# Synthetic Dataset (for development without JIGSAWS)
# ---------------------------------------------------------------------------


class _SyntheticDataset(torch.utils.data.Dataset):
    """Synthetic demonstration dataset for unit testing and development.

    Generates random (image, kinematics, action) tuples without requiring
    real JIGSAWS data.
    """

    def __init__(
        self,
        n_samples: int = 1000,
        obs_dim: int = 14,
        action_dim: int = 16,
        chunk_size: int = 16,
        n_history: int = 1,
        image_size: Tuple[int, int] = (224, 224),
    ) -> None:
        self.n_samples = n_samples
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.chunk_size = chunk_size
        self.n_history = n_history
        self.image_size = image_size

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "image": torch.randn(3, *self.image_size),
            "kinematics": torch.randn(self.n_history, self.obs_dim),
            "action_chunk": torch.randn(self.chunk_size, self.action_dim) * 0.01,
            "gesture_label": torch.tensor(1, dtype=torch.long),
        }
