#!/usr/bin/env python3
"""
Evaluation script for SurgBot-IL policies.

Rolls out a trained policy in the simulation environment, computes surgical
metrics (success rate, path length, jerk, OSATS), and saves results to JSON.

Usage:
    # Evaluate a BC checkpoint
    python scripts/evaluate.py \\
        --checkpoint outputs/bc_suturing/checkpoint_best.pt \\
        --model-type bc \\
        --task suturing \\
        --num-episodes 50

    # Evaluate Diffusion Policy with DDIM
    python scripts/evaluate.py \\
        --checkpoint outputs/diffusion_suturing/checkpoint_best.pt \\
        --model-type diffusion \\
        --task suturing \\
        --num-episodes 50 \\
        --ddim-steps 10
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.surgical_sim import SurgicalEnv, SurgicalTask, TaskConfig
from src.evaluation.surgical_metrics import SurgicalMetrics, EpisodeMetrics
from src.evaluation.policy_analysis import PolicyAnalyzer

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Policy Loading
# ---------------------------------------------------------------------------


def load_policy(
    checkpoint_path: str,
    model_type: str = "bc",
    device: str = "cuda",
) -> object:
    """Load a trained policy from a checkpoint.

    Args:
        checkpoint_path: Path to .pt checkpoint file.
        model_type: 'bc', 'diffusion', 'act', 'vla'.
        device: Device string.

    Returns:
        Loaded policy model.
    """
    ckpt = torch.load(checkpoint_path, map_location=device)
    config = ckpt.get("config", {})

    if model_type == "bc":
        from src.models.behavioral_cloning import BCPolicy
        model = BCPolicy(
            obs_dim=config.get("obs_dim", 14),
            action_dim=config.get("action_dim", 16),
            action_chunk_size=config.get("action_chunk_size", 16),
        )
        model.load_state_dict(ckpt["model_state_dict"])

    elif model_type == "diffusion":
        from src.models.diffusion_policy import DiffusionPolicy
        model = DiffusionPolicy(
            obs_dim=config.get("obs_dim", 14),
            action_dim=config.get("action_dim", 16),
            action_horizon=config.get("action_horizon", 16),
            obs_horizon=config.get("obs_horizon", 2),
        )
        state_dict = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(state_dict)

    elif model_type == "act":
        from src.models.transformer_policy import ACTPolicy
        model = ACTPolicy(
            obs_dim=config.get("obs_dim", 14),
            action_dim=config.get("action_dim", 16),
            action_chunk_size=config.get("action_chunk_size", 100),
        )
        model.load_state_dict(ckpt["model_state_dict"])

    elif model_type == "vla":
        from src.models.vla_model import VLAModel
        model = VLAModel(
            obs_dim=config.get("obs_dim", 14),
            action_dim=config.get("action_dim", 16),
        )
        model.load_state_dict(ckpt["model_state_dict"])

    else:
        raise ValueError(f"Unknown model type: {model_type!r}")

    model = model.to(device)
    model.eval()
    logger.info(f"Loaded {model_type} checkpoint (epoch {ckpt.get('epoch', '?')})")
    return model


# ---------------------------------------------------------------------------
# Episode Runner
# ---------------------------------------------------------------------------


def run_episode(
    policy,
    env: SurgicalEnv,
    model_type: str = "bc",
    device: str = "cuda",
    action_chunk_size: int = 16,
    ddim_steps: int = 10,
    obs_horizon: int = 2,
    task_language: str = "perform surgical suturing task",
) -> Dict:
    """Run a single evaluation episode.

    Args:
        policy: Loaded policy model.
        env: Surgical simulation environment.
        model_type: Policy type for appropriate inference call.
        device: Device string.
        action_chunk_size: Action chunk size for temporal ensemble.
        ddim_steps: DDIM inference steps (diffusion only).
        obs_horizon: Observation history frames.
        task_language: Language instruction for VLA models.

    Returns:
        Dictionary with episode results and trajectory data.
    """
    obs, info = env.reset()
    done = False
    step_count = 0

    traj_psm1 = []
    traj_psm2 = []
    action_buffer = []  # For action chunking (execute first action of each chunk)
    obs_history = []

    latencies = []

    while not done:
        # Build observation tensors
        image_np = obs["image"].astype(np.float32) / 255.0
        proprio_np = obs["proprio"]

        image_t = torch.from_numpy(image_np).unsqueeze(0).to(device)  # (1, C, H, W)
        proprio_t = torch.from_numpy(proprio_np).unsqueeze(0).to(device)

        # Maintain obs history
        obs_history.append(image_t)
        if len(obs_history) > obs_horizon:
            obs_history = obs_history[-obs_horizon:]

        t_start = time.perf_counter()

        with torch.no_grad():
            if model_type == "bc":
                imgs = torch.stack(obs_history, dim=1)  # (1, T, C, H, W)
                chunk = policy(imgs, proprio_t[:, :14])
                action = chunk[0, 0].cpu().numpy()

            elif model_type == "diffusion":
                imgs = torch.stack(obs_history, dim=1)
                if imgs.shape[1] < obs_horizon:
                    imgs = imgs.expand(-1, obs_horizon, -1, -1, -1)
                action_chunk = policy.sample(imgs, proprio_t[:, :14], use_ddim=True)
                action = action_chunk[0, 0].cpu().numpy()

            elif model_type == "act":
                imgs_tuple = (image_t, image_t)  # bimanual: 2 cameras
                out = policy(imgs_tuple, proprio_t[:, :14])
                action = out["actions"][0, 0].cpu().numpy()

            elif model_type == "vla":
                # Encode language instruction as dummy token IDs
                token_ids = torch.randint(0, 49408, (1, 77)).to(device)
                imgs = image_t.unsqueeze(1).expand(-1, 2, -1, -1, -1)
                action_chunk = policy(imgs, token_ids, proprio_t[:, :14])
                action = action_chunk[0, 0].cpu().numpy()

            else:
                action = env.expert_action()

        latency_ms = (time.perf_counter() - t_start) * 1000
        latencies.append(latency_ms)

        # Map action to environment action dim
        env_action_dim = env.action_dim
        if len(action) != env_action_dim:
            # Pad or truncate action to env dims
            env_action = np.zeros(env_action_dim, dtype=np.float32)
            n = min(len(action), env_action_dim)
            env_action[:n] = action[:n]
        else:
            env_action = action.astype(np.float32)

        obs, reward, terminated, truncated, info = env.step(env_action)
        done = terminated or truncated
        step_count += 1

        # Record trajectory
        traj_psm1.append(info["psm1_pos"].copy())
        traj_psm2.append(info["psm2_pos"].copy())

    return {
        "success": info["success"],
        "n_steps": step_count,
        "trajectory_psm1": np.array(traj_psm1),
        "trajectory_psm2": np.array(traj_psm2),
        "latency_mean_ms": float(np.mean(latencies)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
    }


# ---------------------------------------------------------------------------
# Main Evaluation Loop
# ---------------------------------------------------------------------------


def evaluate(
    checkpoint_path: str,
    model_type: str,
    task_name: str,
    num_episodes: int,
    device: str,
    output_path: Optional[str],
    ddim_steps: int = 10,
    seed: int = 42,
) -> Dict:
    """Full evaluation loop.

    Args:
        checkpoint_path: Checkpoint file path.
        model_type: Policy model type.
        task_name: Task name (suturing, needle_passing, etc.).
        num_episodes: Number of evaluation episodes.
        device: Device string.
        output_path: Optional path to save results JSON.
        ddim_steps: DDIM inference steps for diffusion policy.
        seed: Random seed.

    Returns:
        Evaluation results dictionary.
    """
    # Task mapping
    task_map = {
        "suturing": SurgicalTask.SUTURING,
        "needle_passing": SurgicalTask.NEEDLE_PASSING,
        "knot_tying": SurgicalTask.KNOT_TYING,
        "peg_transfer": SurgicalTask.PEG_TRANSFER,
    }
    gym_task = task_map.get(task_name.lower(), SurgicalTask.PEG_TRANSFER)

    # Build environment
    env_config = TaskConfig(task=gym_task, max_steps=500)
    env = SurgicalEnv(config=env_config, seed=seed)

    # Load policy
    policy = load_policy(checkpoint_path, model_type, device)

    # Metrics tracker
    metrics = SurgicalMetrics(
        control_freq_hz=30.0,
        expert_path_lengths={"suturing": 0.412, "needle_passing": 0.385},
        expert_jerks={"suturing": 0.028, "needle_passing": 0.031},
    )
    analyzer = PolicyAnalyzer(action_dim=16)

    episode_results = []
    for ep in range(num_episodes):
        result = run_episode(
            policy, env,
            model_type=model_type,
            device=device,
            ddim_steps=ddim_steps,
        )

        ep_metrics = metrics.process_episode(
            task_id=task_name,
            trajectory_psm1=result["trajectory_psm1"],
            trajectory_psm2=result["trajectory_psm2"],
            success=result["success"],
            n_steps=result["n_steps"],
        )

        episode_results.append({
            "episode": ep,
            "success": result["success"],
            "n_steps": result["n_steps"],
            "latency_mean_ms": result["latency_mean_ms"],
            "path_length_m": ep_metrics.path_length_m,
            "jerk": ep_metrics.jerk,
            "osats_score": ep_metrics.osats_score,
        })

        if (ep + 1) % 10 == 0:
            partial = metrics.aggregate()
            logger.info(
                f"  Episode {ep+1}/{num_episodes}: "
                f"success={partial['success_rate']:.1%}"
            )

    aggregate = metrics.aggregate()
    metrics.print_summary()

    results = {
        "checkpoint": checkpoint_path,
        "model_type": model_type,
        "task": task_name,
        "num_episodes": num_episodes,
        "aggregate": aggregate,
        "episodes": episode_results,
    }

    if output_path:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to {output_path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate a SurgBot-IL policy in simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--model-type",
        type=str,
        default="bc",
        choices=["bc", "diffusion", "act", "vla"],
    )
    parser.add_argument("--task", type=str, default="suturing")
    parser.add_argument("--num-episodes", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--ddim-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    evaluate(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        task_name=args.task,
        num_episodes=args.num_episodes,
        device=args.device,
        output_path=args.output,
        ddim_steps=args.ddim_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
