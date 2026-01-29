"""Classic Snake Game implemented with PyGame."""
import random
from enum import Enum
from typing import List, NamedTuple

import pygame

# Constants
WINDOW_WIDTH = 640
WINDOW_HEIGHT = 480
GRID_SIZE = 20
GRID_WIDTH = WINDOW_WIDTH // GRID_SIZE
GRID_HEIGHT = WINDOW_HEIGHT // GRID_SIZE
FPS = 10

# Colors
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
DARK_GREEN = (0, 200, 0)
RED = (255, 0, 0)
GRAY = (50, 50, 50)


class Direction(Enum):
    """Snake movement directions with coordinate deltas."""
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)


class Position(NamedTuple):
    """Immutable grid position."""
    x: int
    y: int


class Snake:
    """Snake entity with movement and collision logic."""

    def __init__(self, start_pos: Position, length: int = 3):
        """Initialize snake with starting position and length."""
        self.body: List[Position] = [
            Position(start_pos.x - i, start_pos.y) for i in range(length)
        ]
        self.direction = Direction.RIGHT
        self.grow_pending = False

    def move(self) -> None:
        """Move snake in current direction."""
        dx, dy = self.direction.value
        new_head = Position(self.body[0].x + dx, self.body[0].y + dy)
        self.body.insert(0, new_head)

        if not self.grow_pending:
            self.body.pop()
        else:
            self.grow_pending = False

    def grow(self) -> None:
        """Mark snake to grow on next move."""
        self.grow_pending = True

    def get_head(self) -> Position:
        """Return head position."""
        return self.body[0]

    def check_self_collision(self) -> bool:
        """Check if head collides with body."""
        return self.get_head() in self.body[1:]


class Food:
    """Food entity with random spawning."""

    def __init__(self):
        """Initialize food at origin."""
        self.position = Position(0, 0)

    def spawn(self, avoid_positions: List[Position], grid_width: int, grid_height: int) -> None:
        """Spawn food at random position avoiding given positions."""
        while True:
            pos = Position(
                random.randint(0, grid_width - 1),
                random.randint(0, grid_height - 1)
            )
            if pos not in avoid_positions:
                self.position = pos
                break


class SnakeGame:
    """Main game controller managing game state and logic."""

    def __init__(self, grid_width: int, grid_height: int):
        """Initialize game with grid dimensions."""
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.snake = Snake(Position(grid_width // 2, grid_height // 2))
        self.food = Food()
        self.food.spawn(self.snake.body, grid_width, grid_height)
        self.score = 0
        self.game_over = False

    def handle_input(self, event: pygame.event.Event) -> None:
        """Handle keyboard input for direction changes."""
        if event.key == pygame.K_UP and self.snake.direction != Direction.DOWN:
            self.snake.direction = Direction.UP
        elif event.key == pygame.K_DOWN and self.snake.direction != Direction.UP:
            self.snake.direction = Direction.DOWN
        elif event.key == pygame.K_LEFT and self.snake.direction != Direction.RIGHT:
            self.snake.direction = Direction.LEFT
        elif event.key == pygame.K_RIGHT and self.snake.direction != Direction.LEFT:
            self.snake.direction = Direction.RIGHT

    def update(self) -> None:
        """Update game state each frame."""
        self.snake.move()

        # Check collisions
        if self.check_collisions():
            self.game_over = True
            return

        # Check food consumption
        if self.snake.get_head() == self.food.position:
            self.snake.grow()
            self.score += 10
            self.food.spawn(self.snake.body, self.grid_width, self.grid_height)

    def check_collisions(self) -> bool:
        """Check for wall or self collisions."""
        head = self.snake.get_head()

        # Wall collision
        if (head.x < 0 or head.x >= self.grid_width or
            head.y < 0 or head.y >= self.grid_height):
            return True

        # Self collision
        if self.snake.check_self_collision():
            return True

        return False

    def draw(self, screen: pygame.Surface) -> None:
        """Render game state to screen."""
        # Draw grid
        for x in range(0, WINDOW_WIDTH, GRID_SIZE):
            pygame.draw.line(screen, GRAY, (x, 0), (x, WINDOW_HEIGHT))
        for y in range(0, WINDOW_HEIGHT, GRID_SIZE):
            pygame.draw.line(screen, GRAY, (0, y), (WINDOW_WIDTH, y))

        # Draw snake (head darker than body)
        for i, segment in enumerate(self.snake.body):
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
            self.food.position.x * GRID_SIZE,
            self.food.position.y * GRID_SIZE,
            GRID_SIZE,
            GRID_SIZE
        )
        pygame.draw.rect(screen, RED, food_rect)

        # Draw score
        font = pygame.font.Font(None, 36)
        score_text = font.render(f"Score: {self.score}", True, WHITE)
        screen.blit(score_text, (10, 10))

        # Draw game over message
        if self.game_over:
            font_large = pygame.font.Font(None, 72)
            text = font_large.render("GAME OVER", True, RED)
            text_rect = text.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2))
            screen.blit(text, text_rect)

            font_small = pygame.font.Font(None, 36)
            restart_text = font_small.render("Press SPACE to restart", True, WHITE)
            restart_rect = restart_text.get_rect(
                center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + 50)
            )
            screen.blit(restart_text, restart_rect)

    def reset(self) -> None:
        """Reset game to initial state."""
        self.snake = Snake(Position(self.grid_width // 2, self.grid_height // 2))
        self.food.spawn(self.snake.body, self.grid_width, self.grid_height)
        self.score = 0
        self.game_over = False


def main() -> None:
    """Main game loop."""
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Snake Game")
    clock = pygame.time.Clock()

    game = SnakeGame(GRID_WIDTH, GRID_HEIGHT)

    running = True
    while running:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if game.game_over and event.key == pygame.K_SPACE:
                    game.reset()
                else:
                    game.handle_input(event)

        # Update game state
        if not game.game_over:
            game.update()

        # Render
        screen.fill(BLACK)
        game.draw(screen)
        pygame.display.flip()

        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
