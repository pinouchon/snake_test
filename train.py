"""Training script for PPO snake agent."""
import os

import numpy as np

from ppo_agent import PPOAgent
from snake_env import SnakeEnv


def main():
    """Main training loop."""
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)

    # Initialize environment and agent
    print("Initializing environment and agent...")
    env = SnakeEnv(headless=True)
    agent = PPOAgent(
        env,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.05,  # Increased from 0.01 to 0.05 for more exploration
        max_grad_norm=0.5,
        n_steps=2048,
        batch_size=64,
        n_epochs=10
    )

    # Training configuration
    num_updates = 1000 #1000
    log_interval = 10 #10
    save_interval = 100 # 100

    # Tracking
    total_timesteps = 0
    best_mean_reward = -float('inf')

    print(f"Starting training for {num_updates} updates...")
    print(f"Target timesteps: ~{num_updates * agent.n_steps:,}\n")

    # Training loop
    for update in range(1, num_updates + 1):
        # Collect trajectories
        trajectories = agent.collect_trajectories()
        total_timesteps += agent.n_steps

        # Update policy
        metrics = agent.update(trajectories)

        # Logging
        if update % log_interval == 0:
            # Calculate statistics
            if len(agent.episode_rewards) >= 100:
                mean_reward = np.mean(agent.episode_rewards[-100:])
                mean_length = np.mean(agent.episode_lengths[-100:])
                mean_score = np.mean(agent.episode_scores[-100:]) if agent.episode_scores else 0
            else:
                mean_reward = np.mean(agent.episode_rewards) if agent.episode_rewards else 0
                mean_length = np.mean(agent.episode_lengths) if agent.episode_lengths else 0
                mean_score = np.mean(agent.episode_scores) if agent.episode_scores else 0

            print(f"Update {update}/{num_updates}")
            print(f"  Timesteps: {total_timesteps:,}")
            print(f"  Episodes: {len(agent.episode_rewards)}")
            print(f"  Mean Reward (last 100): {mean_reward:.2f}")
            print(f"  Mean Length (last 100): {mean_length:.2f}")
            print(f"  Mean Score (last 100): {mean_score:.2f}")
            print(f"  Policy Loss: {metrics['policy_loss']:.4f}")
            print(f"  Value Loss: {metrics['value_loss']:.4f}")
            print(f"  Entropy: {metrics['entropy']:.4f}")
            print()

            # Save best model
            if mean_reward > best_mean_reward and len(agent.episode_rewards) >= 100:
                best_mean_reward = mean_reward
                agent.save("models/best_model.pt")
                print(f"  New best model saved! Mean reward: {mean_reward:.2f}\n")

        # Periodic checkpoint
        if update % save_interval == 0:
            agent.save(f"models/checkpoint_{update}.pt")
            print(f"Checkpoint saved: checkpoint_{update}.pt\n")

    # Final save
    agent.save("models/final_model.pt")
    print("\nTraining complete!")
    print(f"Total timesteps: {total_timesteps:,}")
    print(f"Total episodes: {len(agent.episode_rewards)}")
    print(f"Best mean reward: {best_mean_reward:.2f}")
    print(f"Final model saved to: models/final_model.pt")


if __name__ == "__main__":
    main()
