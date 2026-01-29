"""PPO algorithm implementation."""
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from ppo_model import ActorCriticNetwork


class PPOAgent:
    """PPO agent for training snake game."""

    def __init__(
        self,
        env,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        device: str = None,
        epsilon_start: float = 0.3,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995
    ):
        """
        Initialize PPO agent.

        Args:
            env: Snake environment
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            clip_epsilon: PPO clipping parameter
            value_coef: Value loss coefficient
            entropy_coef: Entropy bonus coefficient
            max_grad_norm: Maximum gradient norm for clipping
            n_steps: Number of steps to collect before update
            batch_size: Minibatch size for updates
            n_epochs: Number of optimization epochs per update
            device: Device to use (cuda/cpu)
        """
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs

        # Epsilon-greedy exploration parameters
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Policy network
        self.policy = ActorCriticNetwork().to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # Episode tracking
        self.episode_rewards = []
        self.episode_lengths = []

    def collect_trajectories(self) -> Dict:
        """
        Collect n_steps of experience from environment.

        Returns:
            Dictionary containing states, actions, rewards, values, log_probs, dones
        """
        states = []
        actions = []
        rewards = []
        values = []
        log_probs = []
        dones = []

        state = self.env.reset()
        episode_reward = 0
        episode_length = 0

        for step in range(self.n_steps):
            # Convert state to tensor
            state_tensor = torch.FloatTensor(state).to(self.device)

            # Epsilon-greedy exploration
            if np.random.random() < self.epsilon:
                # Random action for exploration
                action_np = np.random.randint(0, 4)
                # Still get value and log_prob from policy for consistency
                with torch.no_grad():
                    _, value, _ = self.policy.get_action(state_tensor)
                    # Recompute log_prob for the random action
                    action_logits, _ = self.policy.forward(state_tensor)
                    dist = torch.distributions.Categorical(logits=action_logits)
                    log_prob = dist.log_prob(torch.tensor(action_np).to(self.device))
                value_np = value.item()
                log_prob_np = log_prob.item()
            else:
                # Get action from policy
                with torch.no_grad():
                    action, value, log_prob = self.policy.get_action(state_tensor)
                # Convert to numpy
                action_np = action.item()
                value_np = value.item()
                log_prob_np = log_prob.item()

            # Step environment
            next_state, reward, done, info = self.env.step(action_np)

            # Store transition
            states.append(state)
            actions.append(action_np)
            rewards.append(reward)
            values.append(value_np)
            log_probs.append(log_prob_np)
            dones.append(done)

            # Update episode tracking
            episode_reward += reward
            episode_length += 1

            # Handle episode end
            if done:
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                state = self.env.reset()
                episode_reward = 0
                episode_length = 0
            else:
                state = next_state

        # Get value for last state (for GAE)
        state_tensor = torch.FloatTensor(state).to(self.device)
        with torch.no_grad():
            _, last_value, _ = self.policy.get_action(state_tensor)
            last_value = last_value.item()

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return {
            'states': np.array(states),
            'actions': np.array(actions),
            'rewards': np.array(rewards),
            'values': np.array(values),
            'log_probs': np.array(log_probs),
            'dones': np.array(dones),
            'last_value': last_value
        }

    def compute_advantages(self, trajectories: Dict) -> tuple:
        """
        Compute advantages using Generalized Advantage Estimation (GAE).

        Args:
            trajectories: Dictionary from collect_trajectories

        Returns:
            advantages: Computed advantages
            returns: Value targets (advantages + values)
        """
        rewards = trajectories['rewards']
        values = trajectories['values']
        dones = trajectories['dones']
        last_value = trajectories['last_value']

        # Compute advantages using GAE
        advantages = np.zeros_like(rewards)
        gae = 0

        # Add last value to values array for easier computation
        values_extended = np.append(values, last_value)

        for t in reversed(range(len(rewards))):
            if dones[t]:
                next_value = 0
            else:
                next_value = values_extended[t + 1]

            delta = rewards[t] + self.gamma * next_value - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae

        # Compute returns
        returns = advantages + values

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return advantages, returns

    def update(self, trajectories: Dict) -> Dict:
        """
        Update policy using PPO algorithm.

        Args:
            trajectories: Dictionary from collect_trajectories

        Returns:
            Dictionary of training metrics
        """
        # Compute advantages and returns
        advantages, returns = self.compute_advantages(trajectories)

        # Convert to tensors
        states = torch.FloatTensor(trajectories['states']).to(self.device)
        actions = torch.LongTensor(trajectories['actions']).to(self.device)
        old_log_probs = torch.FloatTensor(trajectories['log_probs']).to(self.device)
        advantages_tensor = torch.FloatTensor(advantages).to(self.device)
        returns_tensor = torch.FloatTensor(returns).to(self.device)
        old_values = torch.FloatTensor(trajectories['values']).to(self.device)

        # Training metrics
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        n_updates = 0

        # Multiple epochs of updates
        for epoch in range(self.n_epochs):
            # Generate random minibatch indices
            indices = np.arange(len(states))
            np.random.shuffle(indices)

            # Minibatch updates
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]

                # Get batch data
                batch_states = states[batch_indices]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages_tensor[batch_indices]
                batch_returns = returns_tensor[batch_indices]
                batch_old_values = old_values[batch_indices]

                # Evaluate actions
                values, log_probs, entropy = self.policy.evaluate_actions(batch_states, batch_actions)

                # Compute ratio for PPO
                ratio = torch.exp(log_probs - batch_old_log_probs)

                # Compute clipped surrogate loss
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Compute value loss with clipping
                values_clipped = batch_old_values + torch.clamp(
                    values.squeeze() - batch_old_values,
                    -self.clip_epsilon,
                    self.clip_epsilon
                )
                value_loss_unclipped = (values.squeeze() - batch_returns) ** 2
                value_loss_clipped = (values_clipped - batch_returns) ** 2
                value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()

                # Entropy bonus
                entropy_loss = entropy.mean()

                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_loss

                # Update network
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                # Track metrics
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy_loss.item()
                n_updates += 1

        # Return average metrics
        return {
            'policy_loss': total_policy_loss / n_updates,
            'value_loss': total_value_loss / n_updates,
            'entropy': total_entropy / n_updates
        }

    def save(self, path: str) -> None:
        """
        Save model checkpoint.

        Args:
            path: Path to save checkpoint
        """
        torch.save({
            'policy_state_dict': self.policy.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)

    def load(self, path: str) -> None:
        """
        Load model checkpoint.

        Args:
            path: Path to checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
