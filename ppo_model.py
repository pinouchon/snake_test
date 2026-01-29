"""Actor-Critic neural network for PPO."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import Tuple


class ActorCriticNetwork(nn.Module):
    """Simple MLP with shared layers and separate actor-critic heads."""

    def __init__(self, state_dim: int = 3, action_dim: int = 4, hidden_dim: int = 64):
        """
        Initialize actor-critic network.

        Args:
            state_dim: Input state dimension (default 3)
            action_dim: Output action dimension (default 4)
            hidden_dim: Hidden layer dimension (default 64)
        """
        super().__init__()

        # Shared feature extraction layers
        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Actor head (policy network)
        self.actor = nn.Linear(hidden_dim, action_dim)

        # Critic head (value network)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through network.

        Args:
            state: State tensor of shape (batch, 3)

        Returns:
            action_logits: Action logits of shape (batch, 4)
            value: State value estimate of shape (batch, 1)
        """
        features = self.shared(state)
        action_logits = self.actor(features)
        value = self.critic(features)
        return action_logits, value

    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample action from policy.

        Args:
            state: State tensor of shape (batch, 3) or (3,)
            deterministic: If True, select action with highest probability

        Returns:
            action: Selected action
            value: State value estimate
            log_prob: Log probability of selected action
        """
        # Ensure state has batch dimension
        if state.dim() == 1:
            state = state.unsqueeze(0)

        action_logits, value = self.forward(state)
        probs = F.softmax(action_logits, dim=-1)

        if deterministic:
            action = torch.argmax(probs, dim=-1)
            dist = Categorical(probs)
            log_prob = dist.log_prob(action)
        else:
            dist = Categorical(probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action, value, log_prob

    def evaluate_actions(self, states: torch.Tensor, actions: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate actions for given states.

        Args:
            states: State tensor of shape (batch, 3)
            actions: Action tensor of shape (batch,)

        Returns:
            values: State value estimates of shape (batch, 1)
            log_probs: Log probabilities of actions of shape (batch,)
            entropy: Entropy of policy distribution of shape (batch,)
        """
        action_logits, values = self.forward(states)
        dist = Categorical(logits=action_logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return values, log_probs, entropy