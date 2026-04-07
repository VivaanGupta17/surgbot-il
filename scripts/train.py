#!/usr/bin/env python3
"""
Training entry point for SurgBot-IL policies.

Supports Behavioral Cloning, DAgger, Diffusion Policy, ACT, and VLA models.

Usage:
    # BC (default)
    python scripts/train.py --config configs/suturing_bc_config.yaml

    # Diffusion Policy
    python scripts/train.py --config configs/diffusion_policy_config.yaml

    # Override config values
    python scripts/train.py --config configs/suturing_bc_config.yaml \\
        training.batch_size=128 \\
        training.learning_rate=5e-5 \\
        model.action_chunk_size=8

    # Resume from checkpoint
    python scripts/train.py --config configs/suturing_bc_config.yaml \\
        --resume outputs/bc_suturing/checkpoint_epoch_0050.pt
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

# Add project root to Python path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration Loading
# ---------------------------------------------------------------------------


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file.

    Args:
        config_path: Path to YAML config file.

    Returns:
        Parsed configuration dictionary.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    logger.info(f"Loaded config from {config_path}")
    return config


def apply_overrides(config: Dict[str, Any], overrides: list) -> Dict[str, Any]:
    """Apply command-line key=value overrides to config.

    Supports dotted key paths: ``training.batch_size=64``.

    Args:
        config: Base configuration dictionary.
        overrides: List of ``key=value`` strings.

    Returns:
        Modified configuration dictionary.
    """
    for override in overrides:
        if "=" not in override:
            logger.warning(f"Ignoring malformed override: {override!r}")
            continue
        key, value = override.split("=", 1)
        keys = key.split(".")

        # Auto-parse value types
        try:
            parsed = yaml.safe_load(value)
        except yaml.YAMLError:
            parsed = value

        # Navigate to nested key
        d = config
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = parsed
        logger.info(f"Override: {key} = {parsed}")

    return config


# ---------------------------------------------------------------------------
# Trainer Selection
# ---------------------------------------------------------------------------


def build_trainer(config: Dict[str, Any], resume: Optional[str] = None):
    """Instantiate the appropriate trainer based on model type.

    Args:
        config: Training configuration dictionary.
        resume: Optional path to checkpoint to resume from.

    Returns:
        Trainer instance.
    """
    model_type = config.get("model", {}).get("type", "bc").lower()
    training_cfg = config.get("training", {})
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    hardware_cfg = config.get("hardware", {})
    ckpt_cfg = config.get("checkpointing", {})

    if model_type == "bc":
        from src.training.train_bc import BCTrainer, BCTrainingConfig
        trainer_config = BCTrainingConfig(
            data_root=data_cfg.get("root", "data/JIGSAWS"),
            task=data_cfg.get("task", "Suturing"),
            output_dir=ckpt_cfg.get("output_dir", "outputs/bc_training"),
            obs_dim=model_cfg.get("obs_dim", 14),
            action_dim=model_cfg.get("action_dim", 16),
            action_chunk_size=model_cfg.get("action_chunk_size", 16),
            n_image_history=model_cfg.get("n_image_history", 1),
            image_feature_dim=model_cfg.get("image_feature_dim", 512),
            n_epochs=training_cfg.get("n_epochs", 100),
            batch_size=training_cfg.get("batch_size", 64),
            learning_rate=training_cfg.get("learning_rate", 1e-4),
            weight_decay=training_cfg.get("weight_decay", 1e-4),
            grad_clip_norm=training_cfg.get("grad_clip_norm", 1.0),
            warmup_epochs=training_cfg.get("warmup_epochs", 5),
            val_fraction=data_cfg.get("val_fraction", 0.1),
            save_every_n_epochs=ckpt_cfg.get("save_every_n_epochs", 10),
            eval_every_n_epochs=ckpt_cfg.get("eval_every_n_epochs", 5),
            use_amp=training_cfg.get("use_amp", True),
            device=hardware_cfg.get("device", "cuda"),
            seed=hardware_cfg.get("seed", 42),
        )
        trainer = BCTrainer(trainer_config)

    elif model_type == "diffusion":
        from src.training.train_diffusion import DiffusionTrainer, DiffusionTrainingConfig
        noise_cfg = model_cfg.get("noise_schedule", {})
        trainer_config = DiffusionTrainingConfig(
            data_root=data_cfg.get("root", "data/JIGSAWS"),
            task=data_cfg.get("task", "Suturing"),
            output_dir=ckpt_cfg.get("output_dir", "outputs/diffusion_training"),
            obs_dim=model_cfg.get("obs_dim", 14),
            action_dim=model_cfg.get("action_dim", 16),
            action_horizon=model_cfg.get("action_horizon", 16),
            obs_horizon=model_cfg.get("obs_horizon", 2),
            image_feature_dim=model_cfg.get("image_feature_dim", 512),
            num_diffusion_steps=noise_cfg.get("num_diffusion_steps", 100),
            num_inference_steps=noise_cfg.get("num_inference_steps", 10),
            beta_schedule=noise_cfg.get("beta_schedule", "cosine"),
            n_epochs=training_cfg.get("n_epochs", 200),
            batch_size=training_cfg.get("batch_size", 64),
            learning_rate=training_cfg.get("learning_rate", 1e-4),
            weight_decay=training_cfg.get("weight_decay", 1e-6),
            grad_clip_norm=training_cfg.get("grad_clip_norm", 1.0),
            use_amp=training_cfg.get("use_amp", True),
            device=hardware_cfg.get("device", "cuda"),
            seed=hardware_cfg.get("seed", 42),
        )
        trainer = DiffusionTrainer(trainer_config)

    else:
        raise ValueError(
            f"Unknown model type: {model_type!r}. "
            "Supported: 'bc', 'diffusion'"
        )

    if resume:
        logger.info(f"Resuming from checkpoint: {resume}")
        trainer.load_checkpoint(resume)

    return trainer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a surgical imitation learning policy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Config overrides in key=value format (e.g. training.batch_size=128)",
    )
    args = parser.parse_args()

    # Setup root logger
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    # Load and patch config
    config = load_config(args.config)
    if args.overrides:
        config = apply_overrides(config, args.overrides)

    # Print resolved config
    logger.info("Resolved configuration:")
    logger.info(yaml.dump(config, default_flow_style=False, indent=2))

    # Build trainer and run
    trainer = build_trainer(config, resume=args.resume)
    trainer.train()


if __name__ == "__main__":
    main()
