"""Gym-like environment wrapper for Snake game."""
from typing import Tuple, Dict
import numpy as np
from snake_game import SnakeGame, Direction, GRID_WIDTH, GRID_HEIGHT


class SnakeEnv:
    """Environment wrapper for RL training."""

    def __init__(self, grid_width: int = GRID_WIDTH, grid_height: int = GRID_HEIGHT, headless: bool = True):
        """
        Initialize environment.

        Args:
            grid_width: Grid width (default 32)
            grid_height: Grid height (default 24)
            headless: If True, skip pygame initialization for faster training
        """
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.headless = headless
        self.game = SnakeGame(grid_width, grid_height)

        # Action to direction mapping
        self.action_to_direction = {
            0: Direction.UP,
            1: Direction.DOWN,
            2: Direction.LEFT,
            3: Direction.RIGHT
        }

    def reset(self) -> np.ndarray:
        """
        Reset environment to initial state.

        Returns:
            Initial state as numpy array of shape (3,)
        """
        self.game.reset()
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """
        Extract current state as 3-element vector.

        Returns:
            State array: [head_x, head_y, body_length]
        """
        head = self.game.snake.get_head()
        return np.array([
            head.x,
            head.y,
            len(self.game.snake.body)
        ], dtype=np.float32)

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        """
        Execute action and return next state, reward, done flag, and info.

        Args:
            action: Integer action (0=UP, 1=DOWN, 2=LEFT, 3=RIGHT)

        Returns:
            state: Next state as numpy array (3,)
            reward: Reward for this step
            done: Whether episode is finished
            info: Additional information dict
        """
        # Store previous state for reward calculation
        old_head = self.game.snake.get_head()
        old_distance = abs(old_head.x - self.game.food.position.x) + \
                      abs(old_head.y - self.game.food.position.y)
        old_score = self.game.score

        # Set direction (with validation to prevent 180-degree reversals)
        new_direction = self.action_to_direction[action]
        current_direction = self.game.snake.direction

        # Check if move is valid (not opposite to current direction)
        opposite_directions = {
            Direction.UP: Direction.DOWN,
            Direction.DOWN: Direction.UP,
            Direction.LEFT: Direction.RIGHT,
            Direction.RIGHT: Direction.LEFT
        }

        # Only change direction if it's not opposite to current direction
        if new_direction != opposite_directions[current_direction]:
            self.game.snake.direction = new_direction

        self.game.update()

        # Calculate reward
        new_head = self.game.snake.get_head()
        new_distance = abs(new_head.x - self.game.food.position.x) + \
                      abs(new_head.y - self.game.food.position.y)

        reward = self._reward_new(old_distance, old_score, new_distance)

        # Get new state
        state = self.get_state()
        done = self.game.game_over

        info = {
            'score': self.game.score,
            'length': len(self.game.snake.body)
        }

        return state, reward, done, info

    def _reward_old(self, old_distance: int, old_score: int, new_distance: int) -> float:
        """Legacy reward function kept for reference."""
        # Distance-based reward (primary signal)
        reward = -float(new_distance)

        # Food consumption bonus
        if self.game.score > old_score:
            reward += 100.0

        # Death penalty
        if self.game.game_over:
            reward -= 100.0

        # Small step penalty to encourage efficiency
        reward -= 0.1
        return reward

    def _reward_new(self, old_distance: int, old_score: int, new_distance: int) -> float:
        """
        New reward function with sparse bonuses and shaped distance delta.

        - Strong positive when eating food
        - Strong negative when dying
        - Small dense signal for moving closer to food
        - Small step penalty to encourage efficiency
        """
        # Terminal conditions first
        if self.game.game_over:
            return -10.0

        # Food bonus
        if self.game.score > old_score:
            return 10.0

        # Dense shaping: encourage movement toward food
        distance_delta = old_distance - new_distance
        shaped = 0.2 * distance_delta

        # Small time penalty
        return shaped - 0.01
