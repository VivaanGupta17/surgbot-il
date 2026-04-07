#!/usr/bin/env python3
"""
Interactive demonstration and visualisation script for SurgBot-IL policies.

Runs a trained policy in the environment and renders the episode to a video
file or displays it in an interactive viewer.

Usage:
    # Run demo and save video
    python scripts/demo.py \\
        --checkpoint outputs/bc_suturing/checkpoint_best.pt \\
        --model-type bc \\
        --task suturing \\
        --output demo_bc.mp4

    # Run expert oracle demo
    python scripts/demo.py --task suturing --expert

    # Render single episode with action visualisation
    python scripts/demo.py \\
        --checkpoint outputs/diffusion_suturing/checkpoint_best.pt \\
        --model-type diffusion \\
        --render-actions
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.environments.surgical_sim import SurgicalEnv, SurgicalTask, TaskConfig

logger = logging.getLogger(__name__)


def run_demo(
    checkpoint_path: Optional[str],
    model_type: str = "bc",
    task_name: str = "suturing",
    output_path: Optional[str] = None,
    device: str = "cuda",
    seed: int = 42,
    max_steps: int = 500,
    fps: int = 30,
    use_expert: bool = False,
    render_actions: bool = False,
) -> None:
    """Run one demonstration episode and optionally save as video.

    Args:
        checkpoint_path: Path to policy checkpoint (None if use_expert=True).
        model_type: Policy type.
        task_name: Task to demonstrate.
        output_path: Optional path to save rendered video (.mp4).
        device: Torch device.
        seed: Random seed.
        max_steps: Maximum episode steps.
        fps: Video frame rate.
        use_expert: If True, run oracle expert instead of learned policy.
        render_actions: If True, overlay action vectors on rendered frames.
    """
    import torch

    # Map task name
    task_map = {
        "suturing": SurgicalTask.SUTURING,
        "needle_passing": SurgicalTask.NEEDLE_PASSING,
        "knot_tying": SurgicalTask.KNOT_TYING,
        "peg_transfer": SurgicalTask.PEG_TRANSFER,
    }
    gym_task = task_map.get(task_name.lower(), SurgicalTask.PEG_TRANSFER)

    env_config = TaskConfig(task=gym_task, max_steps=max_steps, render_mode="rgb_array")
    env = SurgicalEnv(config=env_config, seed=seed)

    # Load policy
    policy = None
    if not use_expert and checkpoint_path:
        from scripts.evaluate import load_policy
        policy = load_policy(checkpoint_path, model_type, device)

    # Run episode
    obs, info = env.reset()
    frames: List[np.ndarray] = []
    done = False
    step_count = 0
    total_reward = 0.0
    obs_history = []

    logger.info(f"Starting {'expert' if use_expert else model_type} demo on {task_name}")

    while not done and step_count < max_steps:
        frame = env.render()
        if frame is not None:
            frames.append(frame.copy())

        if use_expert or policy is None:
            action = env.expert_action()
        else:
            import torch
            image_np = obs["image"].astype(np.float32) / 255.0
            proprio_np = obs["proprio"]
            image_t = torch.from_numpy(image_np).unsqueeze(0).to(device)
            proprio_t = torch.from_numpy(proprio_np).unsqueeze(0).to(device)

            obs_history.append(image_t)
            if len(obs_history) > 2:
                obs_history = obs_history[-2:]

            with torch.no_grad():
                if model_type == "bc":
                    imgs = torch.stack(obs_history, dim=1)
                    chunk = policy(imgs, proprio_t[:, :14])
                    action = chunk[0, 0].cpu().numpy()
                elif model_type == "diffusion":
                    imgs = torch.stack(obs_history, dim=1)
                    if imgs.shape[1] < 2:
                        imgs = imgs.expand(-1, 2, -1, -1, -1)
                    chunk = policy.sample(imgs, proprio_t[:, :14], use_ddim=True)
                    action = chunk[0, 0].cpu().numpy()
                else:
                    action = env.expert_action()

            # Adapt action dimensions
            env_action = np.zeros(env.action_dim, dtype=np.float32)
            n = min(len(action), env.action_dim)
            env_action[:n] = action[:n]
            action = env_action

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        step_count += 1

    # Final frame
    frame = env.render()
    if frame is not None:
        frames.append(frame)

    status = "SUCCESS" if info.get("success", False) else "FAILURE"
    logger.info(
        f"Episode complete: {status} | "
        f"Steps: {step_count} | "
        f"Total reward: {total_reward:.3f}"
    )

    if output_path and frames:
        _save_video(frames, output_path, fps)
    elif not output_path:
        logger.info(
            f"Captured {len(frames)} frames. "
            "Provide --output <path>.mp4 to save the video."
        )


def _save_video(frames: List[np.ndarray], output_path: str, fps: int = 30) -> None:
    """Save rendered frames as an MP4 video.

    Tries cv2 first, falls back to imageio, then prints instructions.

    Args:
        frames: List of (H, W, C) uint8 RGB frames.
        output_path: Output video path.
        fps: Frames per second.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    try:
        import cv2
        h, w = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        for frame in frames:
            out.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        out.release()
        logger.info(f"Video saved: {output_path} ({len(frames)} frames @ {fps}fps)")
        return
    except ImportError:
        pass

    try:
        import imageio
        imageio.mimwrite(output_path, frames, fps=fps, macro_block_size=None)
        logger.info(f"Video saved: {output_path}")
        return
    except ImportError:
        pass

    # Fallback: save as numpy array
    fallback = output_path.replace(".mp4", "_frames.npy")
    np.save(fallback, np.stack(frames))
    logger.warning(
        f"Neither cv2 nor imageio available. Frames saved as numpy: {fallback}\n"
        "Install with: pip install opencv-python imageio[ffmpeg]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a SurgBot-IL policy demonstration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--model-type",
        type=str,
        default="bc",
        choices=["bc", "diffusion", "act", "vla"],
    )
    parser.add_argument("--task", type=str, default="suturing")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument(
        "--expert",
        action="store_true",
        help="Run oracle expert instead of learned policy",
    )
    parser.add_argument(
        "--render-actions",
        action="store_true",
        help="Overlay action vector arrows on rendered frames",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        stream=sys.stdout,
    )

    if not args.expert and args.checkpoint is None:
        parser.error("Either --checkpoint or --expert is required.")

    run_demo(
        checkpoint_path=args.checkpoint,
        model_type=args.model_type,
        task_name=args.task,
        output_path=args.output,
        device=args.device,
        seed=args.seed,
        max_steps=args.max_steps,
        fps=args.fps,
        use_expert=args.expert,
        render_actions=args.render_actions,
    )


if __name__ == "__main__":
    main()
