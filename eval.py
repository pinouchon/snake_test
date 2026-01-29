"""Evaluation script for trained PPO snake agent."""
import time
import argparse
import numpy as np
import torch
import pygame
from snake_env import SnakeEnv
from ppo_agent import PPOAgent
from snake_game import WINDOW_WIDTH, WINDOW_HEIGHT, BLACK, GRAY, GREEN, DARK_GREEN, RED, WHITE, GRID_SIZE


def evaluate_agent(model_path: str, num_episodes: int = 10, render: bool = True, delay: float = 0.1):
    """
    Evaluate trained agent.

    Args:
        model_path: Path to saved model checkpoint
        num_episodes: Number of episodes to run
        render: If True, show pygame visualization
        delay: Delay between frames in seconds (for visualization)
    """
    # Initialize environment
    env = SnakeEnv(headless=not render)

    # Initialize pygame if rendering
    if render:
        pygame.init()
        screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Snake Game - RL Agent")
        clock = pygame.time.Clock()

    # Load trained agent
    print(f"Loading model from {model_path}...")
    agent = PPOAgent(env)
    agent.load(model_path)
    agent.policy.eval()
    print("Model loaded successfully!\n")

    # Evaluation metrics
    episode_rewards = []
    episode_lengths = []
    episode_scores = []

    # Run evaluation episodes
    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            # Handle pygame events if rendering
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return

            # Get action from policy (deterministic)
            state_tensor = torch.FloatTensor(state).to(agent.device)
            with torch.no_grad():
                action, _, _ = agent.policy.get_action(state_tensor, deterministic=True)
            action = action.item()

            # Step environment
            state, reward, done, info = env.step(action)
            episode_reward += reward
            episode_length += 1

            # Render if enabled
            if render:
                # Draw game state
                screen.fill(BLACK)

                # Draw grid
                for x in range(0, WINDOW_WIDTH, GRID_SIZE):
                    pygame.draw.line(screen, GRAY, (x, 0), (x, WINDOW_HEIGHT))
                for y in range(0, WINDOW_HEIGHT, GRID_SIZE):
                    pygame.draw.line(screen, GRAY, (0, y), (WINDOW_WIDTH, y))

                # Draw snake
                for i, segment in enumerate(env.game.snake.body):
                    color = DARK_GREEN if i == 0 else GREEN
                    rect = pygame.Rect(
                        segment.x * GRID_SIZE,
                        segment.y * GRID_SIZE,
                        GRID_SIZE,
                        GRID_SIZE
                    )
                    pygame.draw.rect(screen, color, rect)

                # Draw food
                food_rect = pygame.Rect(
                    env.game.food.position.x * GRID_SIZE,
                    env.game.food.position.y * GRID_SIZE,
                    GRID_SIZE,
                    GRID_SIZE
                )
                pygame.draw.rect(screen, RED, food_rect)

                # Draw score and info
                font = pygame.font.Font(None, 36)
                score_text = font.render(f"Score: {info['score']}", True, WHITE)
                screen.blit(score_text, (10, 10))

                episode_text = font.render(f"Episode: {episode + 1}/{num_episodes}", True, WHITE)
                screen.blit(episode_text, (10, 50))

                length_text = font.render(f"Length: {info['length']}", True, WHITE)
                screen.blit(length_text, (10, 90))

                # Update display
                pygame.display.flip()
                time.sleep(delay)

        # Store episode metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        episode_scores.append(info['score'])

        print(f"Episode {episode + 1}/{num_episodes}:")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Length: {episode_length}")
        print(f"  Score: {info['score']}\n")

    # Print summary statistics
    print("="*50)
    print("EVALUATION SUMMARY")
    print("="*50)
    print(f"Episodes: {num_episodes}")
    print(f"Mean Reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Mean Length: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print(f"Mean Score: {np.mean(episode_scores):.2f} ± {np.std(episode_scores):.2f}")
    print(f"Best Score: {max(episode_scores)}")
    print(f"Worst Score: {min(episode_scores)}")
    print("="*50)

    if render:
        pygame.quit()


def main():
    """Main evaluation function with argument parsing."""
    parser = argparse.ArgumentParser(description="Evaluate trained PPO snake agent")
    parser.add_argument(
        "--model",
        type=str,
        default="models/best_model.pt",
        help="Path to model checkpoint (default: models/best_model.pt)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of episodes to run (default: 10)"
    )
    parser.add_argument(
        "--no-render",
        action="store_true",
        help="Disable pygame rendering"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between frames in seconds (default: 0.1)"
    )

    args = parser.parse_args()

    evaluate_agent(
        model_path=args.model,
        num_episodes=args.episodes,
        render=not args.no_render,
        delay=args.delay
    )


if __name__ == "__main__":
    main()