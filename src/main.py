"""
Flappy Bird RL Bot - Main Training Script.

Features:
- Complete training loop with logging
- Model checkpointing
- Training visualization
- CLI arguments for configuration
- Resume training from checkpoint
- Evaluation mode
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Optional
import numpy as np
import logging

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.agent import DQNAgent
from src.core.environment import FlappyBirdEnv
from src.vision.controls import emergency_stop, resume_controller

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), '../config.json')
with open(config_path, 'r') as f:
    config = json.load(f)

TRAINING_CONFIG = config.get('training', {})


class TrainingLogger:
    """Logger for training statistics and progress."""
    
    def __init__(self, log_dir: str = "logs"):
        """Initialize logger."""
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        
        # Create timestamped log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file = os.path.join(log_dir, f"training_{timestamp}.csv")
        
        # Initialize CSV with headers
        with open(self.log_file, 'w') as f:
            f.write("episode,steps,reward,epsilon,loss,obstacles_passed,duration\n")
        
        # Running statistics
        self.episode_rewards = []
        self.episode_steps = []
        self.episode_obstacles = []
        self.losses = []
        
        logger.info(f"Training log: {self.log_file}")
    
    def log_episode(self, episode: int, steps: int, reward: float, 
                    epsilon: float, loss: float, obstacles: int, duration: float) -> None:
        """Log episode statistics."""
        # Write to CSV
        with open(self.log_file, 'a') as f:
            f.write(f"{episode},{steps},{reward:.2f},{epsilon:.4f},{loss:.6f},{obstacles},{duration:.2f}\n")
        
        # Update running stats
        self.episode_rewards.append(reward)
        self.episode_steps.append(steps)
        self.episode_obstacles.append(obstacles)
        if loss > 0:
            self.losses.append(loss)
    
    def get_running_stats(self, window: int = 100) -> dict:
        """Get running average statistics."""
        return {
            'avg_reward': np.mean(self.episode_rewards[-window:]) if self.episode_rewards else 0,
            'avg_steps': np.mean(self.episode_steps[-window:]) if self.episode_steps else 0,
            'avg_obstacles': np.mean(self.episode_obstacles[-window:]) if self.episode_obstacles else 0,
            'avg_loss': np.mean(self.losses[-window:]) if self.losses else 0,
            'max_reward': max(self.episode_rewards) if self.episode_rewards else 0,
            'max_obstacles': max(self.episode_obstacles) if self.episode_obstacles else 0
        }


def train_agent(args):
    """
    Main training function.
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 60)
    logger.info("Flappy Bird RL Bot - Training")
    logger.info("=" * 60)
    
    # Create environment
    render_mode = "human" if args.render else "none"
    env = FlappyBirdEnv(render_mode=render_mode)
    
    # Create agent
    agent = DQNAgent()
    
    # Load checkpoint if resuming
    if args.resume and os.path.exists(args.resume):
        agent.load(args.resume)
        logger.info(f"Resumed from checkpoint: {args.resume}")
    
    # Create logger
    training_logger = TrainingLogger(log_dir=args.log_dir)
    
    # Training parameters
    episodes = args.episodes or TRAINING_CONFIG.get('episodes', 5000)
    save_freq = args.save_freq or TRAINING_CONFIG.get('save_freq', 100)
    log_freq = args.log_freq or TRAINING_CONFIG.get('log_freq', 10)
    checkpoint_dir = args.checkpoint_dir or TRAINING_CONFIG.get('checkpoint_dir', 'models')
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    logger.info(f"Training for {episodes} episodes")
    logger.info(f"Save frequency: every {save_freq} episodes")
    logger.info(f"Checkpoints: {checkpoint_dir}")
    
    # Countdown before starting
    if not args.no_countdown:
        logger.info("\nStarting in 5 seconds... Position the game window!")
        for i in range(5, 0, -1):
            logger.info(f"  {i}...")
            time.sleep(1)
    
    best_reward = float('-inf')
    best_obstacles = 0
    
    try:
        for episode in range(1, episodes + 1):
            episode_start = time.time()
            
            # Reset environment
            state = env.reset(wait_for_game=args.wait_for_game)
            
            episode_reward = 0
            episode_loss = 0
            loss_count = 0
            done = False
            truncated = False
            
            # Episode loop
            while not done and not truncated:
                # Choose action
                action = agent.choose_action(state, training=True)
                
                # Execute action
                next_state, reward, done, truncated, info = env.step(action)
                
                # Store experience
                agent.remember(state, action, reward, next_state, done)
                
                # Learn from experience
                loss = agent.learn()
                if loss is not None:
                    episode_loss += loss
                    loss_count += 1
                
                # Update state
                state = next_state
                episode_reward += reward
            
            # Episode complete
            episode_duration = time.time() - episode_start
            avg_loss = episode_loss / loss_count if loss_count > 0 else 0
            
            # Decay epsilon
            agent.decay_epsilon()
            agent.episodes = episode
            
            # Get episode stats
            stats = env.get_episode_stats()
            
            # Log episode
            training_logger.log_episode(
                episode=episode,
                steps=stats.steps,
                reward=episode_reward,
                epsilon=agent.epsilon,
                loss=avg_loss,
                obstacles=stats.obstacles_passed,
                duration=episode_duration
            )
            
            # Update best scores
            if episode_reward > best_reward:
                best_reward = episode_reward
                # Save best model
                agent.save(os.path.join(checkpoint_dir, "best_reward.pth"))
            
            if stats.obstacles_passed > best_obstacles:
                best_obstacles = stats.obstacles_passed
                agent.save(os.path.join(checkpoint_dir, "best_obstacles.pth"))
            
            # Print progress
            if episode % log_freq == 0:
                running_stats = training_logger.get_running_stats()
                logger.info(
                    f"Episode {episode}/{episodes} | "
                    f"Reward: {episode_reward:.1f} | "
                    f"Steps: {stats.steps} | "
                    f"Obstacles: {stats.obstacles_passed} | "
                    f"ε: {agent.epsilon:.4f} | "
                    f"Avg100: {running_stats['avg_reward']:.1f}"
                )
            
            # Save checkpoint
            if episode % save_freq == 0:
                checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_ep{episode}.pth")
                agent.save(checkpoint_path)
                logger.info(f"Checkpoint saved: {checkpoint_path}")
            
            # Brief pause between episodes
            if not done:  # If not game over, give time to restart
                time.sleep(0.5)
    
    except KeyboardInterrupt:
        logger.info("\nTraining interrupted by user")
    
    finally:
        # Save final model
        final_path = os.path.join(checkpoint_dir, "final_model.pth")
        agent.save(final_path)
        logger.info(f"Final model saved: {final_path}")
        
        # Print final statistics
        running_stats = training_logger.get_running_stats()
        logger.info("\n" + "=" * 60)
        logger.info("Training Complete!")
        logger.info("=" * 60)
        logger.info(f"Total Episodes: {episode}")
        logger.info(f"Best Reward: {best_reward:.2f}")
        logger.info(f"Best Obstacles Passed: {best_obstacles}")
        logger.info(f"Final Epsilon: {agent.epsilon:.4f}")
        logger.info(f"Avg Reward (last 100): {running_stats['avg_reward']:.2f}")
        logger.info(f"Avg Obstacles (last 100): {running_stats['avg_obstacles']:.2f}")
        
        # Cleanup
        env.close()


def evaluate_agent(args):
    """
    Evaluate a trained agent.
    
    Args:
        args: Command line arguments
    """
    logger.info("=" * 60)
    logger.info("Flappy Bird RL Bot - Evaluation")
    logger.info("=" * 60)
    
    if not args.model or not os.path.exists(args.model):
        logger.error(f"Model not found: {args.model}")
        return
    
    # Create environment
    env = FlappyBirdEnv(render_mode="human")
    
    # Create and load agent
    agent = DQNAgent()
    agent.load(args.model)
    agent.set_eval_mode()
    
    # Disable exploration
    agent.epsilon = 0.0
    
    logger.info(f"Loaded model: {args.model}")
    logger.info(f"Running {args.eval_episodes} evaluation episodes")
    
    # Countdown
    if not args.no_countdown:
        logger.info("\nStarting in 3 seconds...")
        time.sleep(3)
    
    rewards = []
    obstacles_list = []
    steps_list = []
    
    try:
        for episode in range(1, args.eval_episodes + 1):
            state = env.reset(wait_for_game=args.wait_for_game)
            
            episode_reward = 0
            done = False
            truncated = False
            
            while not done and not truncated:
                action = agent.choose_action(state, training=False)
                state, reward, done, truncated, info = env.step(action)
                episode_reward += reward
            
            stats = env.get_episode_stats()
            rewards.append(episode_reward)
            obstacles_list.append(stats.obstacles_passed)
            steps_list.append(stats.steps)
            
            logger.info(f"Episode {episode}: Reward={episode_reward:.1f}, Obstacles={stats.obstacles_passed}, Steps={stats.steps}")
            
            time.sleep(1)
    
    except KeyboardInterrupt:
        logger.info("\nEvaluation interrupted")
    
    finally:
        # Print summary
        logger.info("\n" + "=" * 60)
        logger.info("Evaluation Summary")
        logger.info("=" * 60)
        logger.info(f"Episodes: {len(rewards)}")
        logger.info(f"Avg Reward: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
        logger.info(f"Avg Obstacles: {np.mean(obstacles_list):.2f} ± {np.std(obstacles_list):.2f}")
        logger.info(f"Avg Steps: {np.mean(steps_list):.1f}")
        logger.info(f"Max Obstacles: {max(obstacles_list)}")
        
        env.close()


def calibrate_game_area(args):
    """
    Interactive tool to calibrate the game capture area.
    
    Args:
        args: Command line arguments
    """
    import cv2
    from src.vision import capture
    
    logger.info("=" * 60)
    logger.info("Game Area Calibration Tool")
    logger.info("=" * 60)
    logger.info("Press 'q' to quit, 's' to save current settings")
    
    # Load current config
    with open(config_path, 'r') as f:
        current_config = json.load(f)
    
    game_area = current_config['game_area']
    
    def update_config(key, delta):
        game_area[key] += delta
        game_area[key] = max(0, game_area[key])
    
    with capture.GameCapture() as cap:
        while True:
            frame = cap.get_raw_frame()
            
            if frame is not None:
                # Draw info
                cv2.putText(frame, f"Top: {game_area['top']}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Left: {game_area['left']}", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Width: {game_area['width']}", (10, 90), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Height: {game_area['height']}", (10, 120), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                cv2.putText(frame, "Arrow keys: adjust position", (10, frame.shape[0] - 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, "+/-: adjust size, 's': save, 'q': quit", (10, frame.shape[0] - 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow("Calibration", frame)
            
            key = cv2.waitKey(100) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                current_config['game_area'] = game_area
                with open(config_path, 'w') as f:
                    json.dump(current_config, f, indent=4)
                logger.info("Configuration saved!")
            elif key == 82:  # Up arrow
                update_config('top', -5)
            elif key == 84:  # Down arrow
                update_config('top', 5)
            elif key == 81:  # Left arrow
                update_config('left', -5)
            elif key == 83:  # Right arrow
                update_config('left', 5)
            elif key == ord('+') or key == ord('='):
                update_config('width', 10)
                update_config('height', 10)
            elif key == ord('-'):
                update_config('width', -10)
                update_config('height', -10)
    
    cv2.destroyAllWindows()


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Flappy Bird RL Bot - Train an AI to play Flappy Bird",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train a new agent:
    python -m src.main train
    
  Resume training from checkpoint:
    python -m src.main train --resume models/checkpoint_ep500.pth
    
  Evaluate a trained model:
    python -m src.main eval --model models/best_model.pth
    
  Calibrate game capture area:
    python -m src.main calibrate
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train the agent')
    train_parser.add_argument('--episodes', type=int, help='Number of episodes')
    train_parser.add_argument('--resume', type=str, help='Checkpoint to resume from')
    train_parser.add_argument('--render', action='store_true', help='Show debug visualization')
    train_parser.add_argument('--save-freq', type=int, help='Save checkpoint frequency')
    train_parser.add_argument('--log-freq', type=int, help='Log frequency')
    train_parser.add_argument('--checkpoint-dir', type=str, default='models', help='Checkpoint directory')
    train_parser.add_argument('--log-dir', type=str, default='logs', help='Log directory')
    train_parser.add_argument('--no-countdown', action='store_true', help='Skip countdown')
    train_parser.add_argument('--wait-for-game', action='store_true', help='Wait for game to be ready')
    
    # Eval command
    eval_parser = subparsers.add_parser('eval', help='Evaluate a trained agent')
    eval_parser.add_argument('--model', type=str, required=True, help='Model to evaluate')
    eval_parser.add_argument('--eval-episodes', type=int, default=10, help='Number of evaluation episodes')
    eval_parser.add_argument('--no-countdown', action='store_true', help='Skip countdown')
    eval_parser.add_argument('--wait-for-game', action='store_true', help='Wait for game to be ready')
    
    # Calibrate command
    calibrate_parser = subparsers.add_parser('calibrate', help='Calibrate game capture area')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_agent(args)
    elif args.command == 'eval':
        evaluate_agent(args)
    elif args.command == 'calibrate':
        calibrate_game_area(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()