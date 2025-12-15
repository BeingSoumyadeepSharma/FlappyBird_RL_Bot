"""
Enhanced Environment for Flappy Bird-style Game RL Training.

Adapted for custom game with:
- Non-standard player character
- Hand-shaped obstacles
- Mouse-click based jumping

Features:
- Gym-like interface for RL algorithms
- Configurable reward shaping
- Game state detection and management
- Episode tracking and statistics
- Debug visualization mode
"""

import numpy as np
import time
import cv2
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass
import logging
import json
import os

# Import vision and control modules
from src.vision import capture, processing, controls

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
with open(config_path, 'r') as f:
    config = json.load(f)

REWARDS_CONFIG = config.get('rewards', {})
TRAINING_CONFIG = config.get('training', {})


@dataclass
class EpisodeStats:
    """Statistics for a single episode."""
    episode_num: int
    total_reward: float
    steps: int
    obstacles_passed: int
    duration: float
    max_height: float
    min_height: float
    cause_of_death: str


class FlappyBirdEnv:
    """
    Gym-like environment wrapper for Flappy Bird-style game.
    
    Adapted for custom game with hand-shaped obstacles and mouse controls.
    
    Provides:
    - Standard RL interface (reset, step)
    - Automatic game over detection
    - Configurable reward shaping
    - Episode statistics tracking
    - Debug visualization
    """
    
    def __init__(self, render_mode: str = "none"):
        """
        Initialize the environment.
        
        Args:
            render_mode: "none", "human" (show debug window), or "rgb_array"
        """
        # Action space: 0 = do nothing, 1 = jump (click)
        self.action_space_n = 2
        self.action_names = ['no_op', 'click']
        
        # State configuration
        self.state_size = config['rl_params']['state_size']
        
        # Reward configuration
        self.reward_alive = REWARDS_CONFIG.get('alive', 0.1)
        self.reward_pass_obstacle = REWARDS_CONFIG.get('pass_obstacle', 10.0)
        self.reward_death = REWARDS_CONFIG.get('death', -100.0)
        self.height_penalty_factor = REWARDS_CONFIG.get('height_penalty_factor', 0.01)
        self.center_bonus = REWARDS_CONFIG.get('center_bonus', 0.05)
        
        # Game state
        self.is_running = False
        self.steps_in_episode = 0
        self.total_reward = 0
        self.obstacles_passed = 0
        self.episode_num = 0
        
        # Tracking
        self.last_obstacle_x = None
        self.last_player_y = None
        self.heights = []
        self.episode_start_time = None
        
        # Render mode
        self.render_mode = render_mode
        
        # Controller
        self.controller = controls.get_controller()
        
        # Frame settings
        self.frame_skip = 1  # Number of frames to repeat action
        self.action_delay = config['controls'].get('action_delay', 0.05)
        
        # Game over detection cooldown
        self.game_over_cooldown = 0
        self.consecutive_game_over_frames = 0
        self.game_over_threshold = 3  # Frames to confirm game over
        
        logger.info("FlappyBirdEnv initialized for custom game (mouse click controls)")
    
    def reset(self, wait_for_game: bool = True) -> np.ndarray:
        """
        Reset the environment for a new episode.
        
        Args:
            wait_for_game: Whether to wait for game to be ready
            
        Returns:
            Initial state observation
        """
        self.episode_num += 1
        self.is_running = True
        self.steps_in_episode = 0
        self.total_reward = 0
        self.obstacles_passed = 0
        self.heights = []
        self.last_obstacle_x = None
        self.last_player_y = None
        self.consecutive_game_over_frames = 0
        self.episode_start_time = time.time()
        
        # Reset processing state
        processing.reset_processor()
        
        # Reset capture frame buffer
        capture.reset_capture()
        
        # Optional: Wait for game to be in playable state
        if wait_for_game:
            self._wait_for_game_ready()
        
        # Get initial state
        frame = capture.get_game_frame(processed=False, fps_limit=False)
        initial_state = processing.get_game_state(frame)
        
        logger.info(f"Episode {self.episode_num} started")
        
        return initial_state
    
    def _wait_for_game_ready(self, timeout: float = 5.0) -> bool:
        """
        Wait for the game to be in a playable state.
        
        Args:
            timeout: Maximum time to wait in seconds
            
        Returns:
            True if game is ready, False if timeout
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            frame = capture.get_game_frame(processed=False, fps_limit=False)
            
            if frame is not None:
                # Check if game over screen is showing
                if not processing.check_game_over(frame):
                    # Game appears to be running
                    return True
            
            time.sleep(0.1)
        
        logger.warning("Timeout waiting for game to be ready")
        return False
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.
        
        Args:
            action: Action to take (0=no_op, 1=jump)
            
        Returns:
            Tuple of (next_state, reward, terminated, truncated, info)
        """
        self.steps_in_episode += 1
        
        # Execute action
        self._execute_action(action)
        
        # Wait for game to update (frame timing)
        time.sleep(self.action_delay)
        
        # Get next frame and state
        frame = capture.get_game_frame(processed=False, fps_limit=False)
        next_state = processing.get_game_state(frame)
        
        # Get full game state for reward calculation
        game_state = processing._processor.get_full_state(frame) if frame is not None else None
        
        # Calculate reward
        reward, terminated, death_cause = self._calculate_reward(frame, game_state, action)
        
        # Update tracking
        self.total_reward += reward
        
        # Track player height
        if game_state and game_state.player:
            self.heights.append(game_state.player.center_y)
            self.last_player_y = game_state.player.center_y
        
        # Check for truncation (max steps)
        max_steps = TRAINING_CONFIG.get('max_steps_per_episode', 10000)
        truncated = self.steps_in_episode >= max_steps
        
        # Build info dict
        info = {
            'steps': self.steps_in_episode,
            'total_reward': self.total_reward,
            'obstacles_passed': self.obstacles_passed,
            'action_name': self.action_names[action]
        }
        
        if terminated:
            info['cause_of_death'] = death_cause
            self.is_running = False
        
        # Render if requested
        if self.render_mode == "human":
            self._render_debug(frame, game_state, action, reward)
        
        return next_state, reward, terminated, truncated, info
    
    def _execute_action(self, action: int) -> None:
        """Execute the given action."""
        if action == 1:
            self.controller.jump()
        else:
            self.controller.no_op()
    
    def _calculate_reward(self, frame: np.ndarray, game_state, action: int) -> Tuple[float, bool, str]:
        """
        Calculate reward based on game state.
        
        Args:
            frame: Current frame
            game_state: Processed game state
            action: Action taken
            
        Returns:
            Tuple of (reward, is_terminated, cause_of_death)
        """
        reward = 0.0
        terminated = False
        death_cause = ""
        
        # Check for game over
        if frame is not None:
            is_game_over = processing.check_game_over(frame)
            
            if is_game_over:
                self.consecutive_game_over_frames += 1
            else:
                self.consecutive_game_over_frames = 0
            
            # Confirm game over after multiple frames
            if self.consecutive_game_over_frames >= self.game_over_threshold:
                terminated = True
                reward = self.reward_death
                death_cause = "collision"
                return reward, terminated, death_cause
        
        # Survival reward
        reward += self.reward_alive
        
        # Check if obstacle was passed
        if game_state and game_state.next_obstacle:
            current_obstacle_x = game_state.next_obstacle.x
            
            if self.last_obstacle_x is not None:
                # Obstacle passed if it moved significantly to the left
                if self.last_obstacle_x > 50 and current_obstacle_x < 50:
                    self.obstacles_passed += 1
                    reward += self.reward_pass_obstacle
                    logger.debug(f"Obstacle passed! Total: {self.obstacles_passed}")
            
            self.last_obstacle_x = current_obstacle_x
        
        # Height-based reward shaping (encourage staying near gap center)
        if game_state and game_state.player and game_state.next_obstacle:
            player_y = game_state.player.center_y
            gap_y = game_state.next_obstacle.gap_center_y
            
            # Penalty for being far from gap
            height_diff = abs(player_y - gap_y)
            height_penalty = height_diff * self.height_penalty_factor
            reward -= height_penalty
            
            # Small bonus for being well-centered in gap
            if height_diff < 30:
                reward += self.center_bonus
        
        # Boundary detection (player hitting top/bottom)
        if game_state and game_state.player:
            player_y = game_state.player.center_y
            frame_height = frame.shape[0] if frame is not None else 543
            
            if player_y < 20 or player_y > frame_height - 20:
                terminated = True
                reward = self.reward_death
                death_cause = "boundary"
        
        return reward, terminated, death_cause
    
    def _render_debug(self, frame: np.ndarray, game_state, action: int, reward: float) -> None:
        """Render debug visualization."""
        if frame is None:
            return
        
        debug_frame = processing.get_debug_frame(frame)
        
        if debug_frame is not None:
            # Add action and reward text
            cv2.putText(debug_frame, f"Action: {self.action_names[action]}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(debug_frame, f"Reward: {reward:.2f}", 
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(debug_frame, f"Total: {self.total_reward:.2f}", 
                       (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(debug_frame, f"Obstacles: {self.obstacles_passed}", 
                       (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            cv2.imshow("Flappy Bird RL - Debug", debug_frame)
            cv2.waitKey(1)
    
    def get_episode_stats(self) -> EpisodeStats:
        """Get statistics for the current/last episode."""
        duration = time.time() - self.episode_start_time if self.episode_start_time else 0
        
        return EpisodeStats(
            episode_num=self.episode_num,
            total_reward=self.total_reward,
            steps=self.steps_in_episode,
            obstacles_passed=self.obstacles_passed,
            duration=duration,
            max_height=max(self.heights) if self.heights else 0,
            min_height=min(self.heights) if self.heights else 0,
            cause_of_death=""
        )
    
    def close(self) -> None:
        """Clean up environment resources."""
        if self.render_mode == "human":
            cv2.destroyAllWindows()
        
        capture.cleanup_capture()
        logger.info("Environment closed")
    
    def seed(self, seed: int) -> None:
        """Set random seed for reproducibility."""
        np.random.seed(seed)
    
    @property
    def action_space(self):
        """Return action space size (Gym-like interface)."""
        return self.action_space_n
    
    @property
    def observation_space(self):
        """Return observation space size (Gym-like interface)."""
        return self.state_size


class FlappyBirdEnvStacked(FlappyBirdEnv):
    """
    Flappy Bird environment with stacked frame observations.
    
    Returns stacked frames instead of processed state vector,
    suitable for CNN-based agents.
    """
    
    def __init__(self, stack_size: int = 4, **kwargs):
        """
        Initialize stacked frame environment.
        
        Args:
            stack_size: Number of frames to stack
            **kwargs: Arguments passed to base class
        """
        super().__init__(**kwargs)
        self.stack_size = stack_size
        self.frame_stack = None
    
    def reset(self, wait_for_game: bool = True) -> np.ndarray:
        """Reset and return stacked frames."""
        super().reset(wait_for_game)
        
        # Initialize frame stack
        self.frame_stack = capture.reset_capture()
        
        return self.frame_stack
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute step and return stacked frames."""
        # Execute action
        self._execute_action(action)
        time.sleep(self.action_delay)
        
        # Get next stacked frames
        self.frame_stack = capture.get_stacked_frames()
        
        # Get raw frame for reward calculation
        frame = capture.get_game_frame(processed=False, fps_limit=False)
        game_state = processing._processor.get_full_state(frame) if frame is not None else None
        
        # Calculate reward
        reward, terminated, death_cause = self._calculate_reward(frame, game_state, action)
        
        self.steps_in_episode += 1
        self.total_reward += reward
        
        # Check truncation
        max_steps = TRAINING_CONFIG.get('max_steps_per_episode', 10000)
        truncated = self.steps_in_episode >= max_steps
        
        info = {
            'steps': self.steps_in_episode,
            'total_reward': self.total_reward,
            'obstacles_passed': self.obstacles_passed
        }
        
        if terminated:
            info['cause_of_death'] = death_cause
            self.is_running = False
        
        return self.frame_stack, reward, terminated, truncated, info


if __name__ == '__main__':
    print("=" * 60)
    print("Testing FlappyBirdEnv")
    print("=" * 60)
    
    # Create environment
    print("\n[1] Creating environment...")
    env = FlappyBirdEnv(render_mode="none")
    print(f"    ✓ Environment created")
    print(f"    Action space: {env.action_space_n}")
    print(f"    State size: {env.state_size}")
    
    # Test reset
    print("\n[2] Testing reset...")
    state = env.reset(wait_for_game=False)
    print(f"    ✓ Initial state shape: {state.shape}")
    print(f"    State values: {state}")
    
    # Test step
    print("\n[3] Testing step (no_op)...")
    next_state, reward, terminated, truncated, info = env.step(0)
    print(f"    ✓ Next state: {next_state}")
    print(f"    Reward: {reward:.4f}")
    print(f"    Terminated: {terminated}")
    print(f"    Info: {info}")
    
    # Test jump
    print("\n[4] Testing step (jump)...")
    next_state, reward, terminated, truncated, info = env.step(1)
    print(f"    ✓ Jump executed")
    print(f"    Reward: {reward:.4f}")
    
    # Run a few steps
    print("\n[5] Running 10 random steps...")
    for i in range(10):
        action = np.random.randint(0, 2)
        state, reward, terminated, truncated, info = env.step(action)
        
        if terminated or truncated:
            print(f"    Episode ended at step {i+1}")
            break
    
    # Get episode stats
    print("\n[6] Episode Statistics:")
    stats = env.get_episode_stats()
    print(f"    Steps: {stats.steps}")
    print(f"    Total Reward: {stats.total_reward:.2f}")
    print(f"    Obstacles Passed: {stats.obstacles_passed}")
    
    # Clean up
    env.close()
    
    print("\n" + "=" * 60)
    print("Environment tests completed!")
    print("=" * 60)