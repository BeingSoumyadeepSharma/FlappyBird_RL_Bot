# 🐦 Flappy Bird RL Bot - Complete User Guide

An AI-powered bot that learns to play Flappy Bird-style games using Deep Reinforcement Learning (DQN). This bot uses computer vision to detect the game state and automatically learns optimal play strategies.

![Python](https://img.shields.io/badge/python-3.12+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9+-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

---

## 📑 Table of Contents

1. [Features](#-features)
2. [Project Structure](#-project-structure)
3. [Installation Guide](#-installation-guide)
4. [Configuration Guide](#️-configuration-guide)
5. [Component Documentation](#-component-documentation)
6. [Usage Guide](#-usage-guide)
7. [Training Your Bot](#-training-your-bot)
8. [Troubleshooting](#-troubleshooting)
9. [Advanced Topics](#-advanced-topics)

---

## 🎮 Features

| Feature | Description |
|---------|-------------|
| **Deep Q-Network (DQN)** | Neural network-based reinforcement learning agent |
| **Double DQN** | Reduces overestimation bias for more stable training |
| **Dueling DQN** | Optional architecture for better value estimation |
| **Real-time Screen Capture** | High-performance capture using MSS library |
| **Adaptive Vision System** | Multiple detection methods for custom game visuals |
| **Frame Stacking** | Temporal information through consecutive frames |
| **Humanized Input** | Natural-looking mouse/keyboard inputs |
| **Model Checkpointing** | Save and resume training at any point |
| **Training Visualization** | Debug mode to see what the bot sees |

---

## 📁 Project Structure

```
FlappyBird_RL_Bot/
├── config.json              # ⚙️ All configuration settings
├── pyproject.toml           # 📦 Project metadata
├── requirements.txt         # 📋 Python dependencies
├── README.md                # 📖 This documentation
│
├── logs/                    # 📊 Training logs (CSV format)
│   └── training_*.csv       # Episode-by-episode statistics
│
├── models/                  # 🧠 Saved neural network models
│   ├── best_model.pth       # Best performing model
│   └── checkpoint_*.pth     # Training checkpoints
│
├── templates/               # 🖼️ Template images for detection
│   ├── game_over.png        # Game over screen template
│   └── player.png           # Player character template
│
└── src/                     # 💻 Source code
    ├── __init__.py          # Package initializer
    ├── main.py              # 🚀 Main entry point & CLI
    │
    ├── core/                # 🧠 Core RL components
    │   ├── __init__.py
    │   ├── agent.py         # DQN Agent implementation
    │   └── environment.py   # Gym-like game environment
    │
    └── vision/              # 👁️ Vision & control components
        ├── __init__.py
        ├── capture.py       # Screen capture module
        ├── processing.py    # Image processing & detection
        └── controls.py      # Game input controls
```

---

## 🚀 Installation Guide

### Prerequisites

- **Python 3.12+** (required)
- **macOS/Linux/Windows** (macOS recommended)
- **Your Flappy Bird-style game** running in a window

### Step 1: Clone or Navigate to the Project

```bash
cd /path/to/FlappyBird_RL_Bot
```

### Step 2: Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- **PyTorch 2.9.1** - Deep learning framework
- **OpenCV 4.11** - Computer vision
- **MSS 10.1** - Fast screen capture
- **pyautogui 0.9.54** - Mouse/keyboard control
- **NumPy** - Numerical computing

### Step 4: Verify Installation

```bash
python -c "from src.vision import capture, processing, controls; from src.core import agent, environment; print('✅ All modules imported successfully!')"
```

---

## ⚙️ Configuration Guide

All settings are in `config.json`. Here's a complete breakdown:

### 🖥️ Game Area Settings

Defines the screen region to capture:

```json
"game_area": {
    "top": 54,        // Pixels from top of screen
    "left": 19,       // Pixels from left of screen
    "width": 659,     // Capture width
    "height": 543     // Capture height
}
```

**How to configure:**
1. Run `python -m src.main calibrate`
2. Adjust to match your game window exactly
3. Press 's' to save

### 👁️ Vision Settings

Controls how the bot detects the player and obstacles:

```json
"vision": {
    "detection_method": "adaptive",    // "adaptive", "hsv", "edge", or "template"
    
    // Player detection (HSV color range)
    "player_hsv_lower": [0, 50, 50],   // [Hue, Saturation, Value] minimum
    "player_hsv_upper": [180, 255, 255], // [Hue, Saturation, Value] maximum
    "player_area_x_range": [0.1, 0.35], // Player is in left 10-35% of screen
    
    // Obstacle detection (HSV color range)
    "obstacle_hsv_lower": [0, 0, 0],
    "obstacle_hsv_upper": [180, 255, 120],
    
    // Detection enhancements
    "use_edge_detection": true,        // Detect obstacle edges
    "use_motion_detection": true,      // Track moving obstacles
    "background_threshold": 200,       // For background subtraction
    
    // Size filters
    "min_obstacle_area": 1000,         // Minimum pixels for obstacle
    "min_player_area": 200,            // Minimum pixels for player
    
    // Template matching (optional)
    "game_over_template": "templates/game_over.png",
    "player_template": "templates/player.png"
}
```

**Detection Methods:**
| Method | Best For |
|--------|----------|
| `adaptive` | Custom games with unknown colors (tries all methods) |
| `hsv` | Games with distinct, consistent colors |
| `edge` | Games with clear object outlines |
| `template` | Games where you can screenshot the player/obstacles |

### 🎮 Control Settings

How the bot interacts with the game:

```json
"controls": {
    "input_method": "mouse",           // "mouse" or "keyboard"
    "jump_key": "space",               // Key for keyboard mode
    "click_x": 300,                    // X position for mouse clicks
    "click_y": 300,                    // Y position for mouse clicks
    "action_delay": 0.05,              // Seconds between actions
    
    // Human-like input (avoid detection)
    "humanize_input": true,
    "reaction_jitter_range": [0.005, 0.030],  // Random delay variance
    "hold_duration_range": [0.050, 0.150]     // Key/click hold time
}
```

**Important:** Set `click_x` and `click_y` to coordinates inside your game window!

### 🧠 RL Parameters

Neural network and learning settings:

```json
"rl_params": {
    // Learning
    "learning_rate": 0.00025,          // How fast the network learns
    "gamma": 0.99,                     // Future reward discount
    
    // Exploration (epsilon-greedy)
    "epsilon_start": 1.0,              // Start with 100% exploration
    "epsilon_end": 0.01,               // End with 1% exploration
    "epsilon_decay": 0.99995,          // Decay rate per step
    
    // Memory
    "memory_size": 100000,             // Experience replay buffer size
    "batch_size": 32,                  // Training batch size
    
    // Network
    "state_size": 4,                   // Input features (position, velocity, etc.)
    "action_size": 2,                  // Actions: [do nothing, jump]
    "target_update_freq": 1000,        // Steps between target network updates
    
    // Frame processing
    "frame_stack": 4,                  // Consecutive frames to stack
    
    // Algorithm variants
    "use_double_dqn": true,            // Reduce overestimation
    "use_dueling_dqn": false           // Separate value/advantage streams
}
```

### 📈 Training Settings

```json
"training": {
    "episodes": 5000,                  // Total training episodes
    "max_steps_per_episode": 10000,    // Timeout per episode
    "save_freq": 100,                  // Save checkpoint every N episodes
    "log_freq": 10,                    // Log stats every N episodes
    "render_training": false,          // Show debug visualization
    "checkpoint_dir": "models",        // Where to save models
    "log_dir": "logs"                  // Where to save logs
}
```

### 🎯 Reward Settings

Define what behaviors to encourage/discourage:

```json
"rewards": {
    "alive": 0.1,                      // Reward per frame survived
    "pass_obstacle": 10.0,             // Reward for passing obstacle
    "death": -100.0,                   // Penalty for dying
    "height_penalty_factor": 0.01,     // Penalty for extreme positions
    "center_bonus": 0.05               // Bonus for staying centered
}
```

---

## 📚 Component Documentation

### 1. Screen Capture (`src/vision/capture.py`)

**Purpose:** Captures game frames from the screen at high speed.

**Key Classes:**
- `GameCapture` - Singleton class for thread-safe capture

**Key Functions:**
| Function | Description |
|----------|-------------|
| `get_game_frame()` | Returns current game frame as numpy array |
| `get_stacked_frames()` | Returns stack of N consecutive frames |
| `reset_capture()` | Clears frame history |
| `cleanup_capture()` | Releases resources |

**Usage Example:**
```python
from src.vision.capture import get_game_frame, get_stacked_frames

# Get single frame
frame = get_game_frame()

# Get stacked frames (for temporal info)
frames = get_stacked_frames(n_frames=4)
```

---

### 2. Image Processing (`src/vision/processing.py`)

**Purpose:** Detects player position, obstacles, and game state.

**Key Data Classes:**
```python
@dataclass
class PlayerInfo:
    x: int              # Player X position
    y: int              # Player Y position
    width: int          # Bounding box width
    height: int         # Bounding box height
    velocity_y: float   # Estimated vertical velocity
    detected: bool      # Was player found?

@dataclass
class ObstacleInfo:
    x: int              # Obstacle X position
    gap_y: int          # Center of gap (Y)
    gap_height: int     # Gap size
    width: int          # Obstacle width
    distance: float     # Distance from player
```

**Key Functions:**
| Function | Description |
|----------|-------------|
| `get_game_state(frame)` | Returns (player_info, obstacles, game_over) |
| `check_game_over(frame)` | Returns True if game over detected |
| `get_debug_frame(frame)` | Returns frame with detection visualization |

**Usage Example:**
```python
from src.vision.processing import get_game_state

frame = get_game_frame()
player, obstacles, game_over = get_game_state(frame)

print(f"Player at Y={player.y}, Velocity={player.velocity_y}")
print(f"Next obstacle at X={obstacles[0].x if obstacles else 'None'}")
```

---

### 3. Game Controls (`src/vision/controls.py`)

**Purpose:** Sends input to the game (mouse clicks or keyboard).

**Key Functions:**
| Function | Description |
|----------|-------------|
| `perform_action(action)` | Execute action (0=nothing, 1=jump) |
| `jump()` | Trigger a jump |
| `click_game()` | Click at configured position |
| `emergency_stop()` | Stop all inputs |

**Usage Example:**
```python
from src.vision.controls import perform_action, jump

# Let the bot decide
perform_action(1)  # Jump!

# Or call directly
jump()
```

---

### 4. DQN Agent (`src/core/agent.py`)

**Purpose:** The neural network brain that learns to play.

**Key Class: `DQNAgent`**

**Methods:**
| Method | Description |
|--------|-------------|
| `choose_action(state, training=True)` | Select action using ε-greedy |
| `remember(state, action, reward, next_state, done)` | Store experience |
| `replay()` | Learn from stored experiences |
| `save(path)` | Save model to file |
| `load(path)` | Load model from file |
| `set_eval_mode()` | Switch to evaluation (no exploration) |

**Neural Network Architecture:**
```
Input (state_size) 
    → Linear(128) → ReLU 
    → Linear(128) → ReLU 
    → Linear(action_size)
```

**Usage Example:**
```python
from src.core.agent import DQNAgent

agent = DQNAgent()

# Training loop
action = agent.choose_action(state)
agent.remember(state, action, reward, next_state, done)
loss = agent.replay()

# Save best model
agent.save("models/best_model.pth")
```

---

### 5. Game Environment (`src/core/environment.py`)

**Purpose:** Gym-like wrapper that connects vision, controls, and agent.

**Key Class: `FlappyBirdEnv`**

**Methods:**
| Method | Description |
|--------|-------------|
| `reset()` | Start new episode, return initial state |
| `step(action)` | Execute action, return (state, reward, done, truncated, info) |
| `get_episode_stats()` | Get statistics for current episode |
| `close()` | Clean up resources |

**State Vector:**
```python
state = [
    player_y / screen_height,      # Normalized Y position
    player_velocity_y / max_vel,   # Normalized velocity
    gap_y / screen_height,         # Normalized gap position
    obstacle_x / screen_width      # Normalized obstacle distance
]
```

**Usage Example:**
```python
from src.core.environment import FlappyBirdEnv

env = FlappyBirdEnv()
state = env.reset()

while True:
    action = agent.choose_action(state)
    next_state, reward, done, truncated, info = env.step(action)
    
    if done:
        break
    state = next_state

stats = env.get_episode_stats()
print(f"Score: {stats.obstacles_passed}")
```

---

### 6. Main CLI (`src/main.py`)

**Purpose:** Command-line interface for training, evaluation, and calibration.

**Commands:**

```bash
# Training
python -m src.main train [options]

# Evaluation
python -m src.main eval --model PATH [options]

# Calibration
python -m src.main calibrate
```

---

## 🎯 Usage Guide

### Step-by-Step: First Time Setup

#### Step 1: Open Your Game
Launch your Flappy Bird-style game and position the window where you want it.

#### Step 2: Calibrate Game Area
```bash
python -m src.main calibrate
```

Controls:
- **Arrow keys**: Move capture area
- **+/-**: Resize capture area
- **s**: Save and exit
- **q**: Quit without saving

Make sure the capture area covers ONLY the game area (not window borders).

#### Step 3: Configure Detection Colors (Optional)

If the bot can't detect your player/obstacles:

1. Take a screenshot of your game
2. Open it in an image editor
3. Find the HSV values of your player color
4. Update `config.json`:

```json
"vision": {
    "player_hsv_lower": [H_min, S_min, V_min],
    "player_hsv_upper": [H_max, S_max, V_max]
}
```

#### Step 4: Set Click Position
In `config.json`, set where mouse clicks should happen:

```json
"controls": {
    "click_x": 300,  // X coordinate inside game
    "click_y": 300   // Y coordinate inside game
}
```

#### Step 5: Test Detection
```bash
python -m src.main train --render --episodes 1
```

This runs one episode with visualization so you can see if detection is working.

---

### Training the Bot

#### Basic Training
```bash
python -m src.main train
```

#### Training with Options
```bash
python -m src.main train \
    --episodes 2000 \
    --render \
    --save-freq 50 \
    --no-countdown
```

**Options:**
- `--episodes N` - Train for N episodes (default: 5000)
- `--render` - Show what the bot sees
- `--save-freq N` - Save every N episodes (default: 100)
- `--no-countdown` - Skip 3-second countdown

#### Resume Training
```bash
python -m src.main train --resume models/checkpoint_ep500.pth
```

#### Monitor Progress
Training logs are saved to `logs/training_TIMESTAMP.csv`:

```csv
episode,steps,reward,epsilon,loss,obstacles_passed,duration
1,45,4.5,0.9999,0.0234,0,2.3
2,89,8.9,0.9995,0.0189,1,4.1
...
```

---

### Evaluating a Trained Model

```bash
python -m src.main eval --model models/best_model.pth --eval-episodes 10
```

**Options:**
- `--model PATH` - Path to trained model (required)
- `--eval-episodes N` - Number of episodes (default: 10)
- `--no-countdown` - Skip countdown
- `--wait-for-game` - Wait for game to be ready

Output:
```
Episode 1: Reward=156.2, Obstacles=15, Steps=1562
Episode 2: Reward=203.4, Obstacles=20, Steps=2034
...
Evaluation Summary:
  Episodes: 10
  Avg Reward: 175.3 ± 32.1
  Avg Obstacles: 17.2 ± 3.4
  Max Obstacles: 23
```

---

## 🔧 Troubleshooting

### ❌ "Player not detected"

**Solutions:**
1. Run calibration to verify game area is correct
2. Adjust HSV values in `config.json` for your player's color
3. Try `"detection_method": "edge"` or `"template"`
4. Create a `templates/player.png` screenshot of your player

### ❌ "Obstacles not detected"

**Solutions:**
1. Check `min_obstacle_area` - lower it if obstacles are small
2. Enable `"use_edge_detection": true`
3. Adjust `obstacle_hsv_lower/upper` for your obstacle colors

### ❌ "Clicks not working"

**Solutions:**
1. Verify `click_x` and `click_y` are inside the game window
2. Make sure the game window has focus
3. Try `"input_method": "keyboard"` instead
4. Increase `action_delay` (some games need slower input)

### ❌ "Game over detected immediately"

**Solutions:**
1. Create accurate `templates/game_over.png`
2. Or disable template matching and rely on motion detection
3. Check if your game has a start screen that looks like game over

### ❌ "Training is very slow"

**Solutions:**
1. Set `"render_training": false` in config
2. Reduce `frame_stack` from 4 to 2
3. Ensure you're using GPU (`torch.cuda.is_available()`)
4. Close other applications

### ❌ "Model not improving"

**Solutions:**
1. Run for more episodes (at least 1000+)
2. Adjust reward values - increase `pass_obstacle` reward
3. Try `"use_double_dqn": true` for more stable learning
4. Check if detection is working correctly with `--render`

### ❌ "ModuleNotFoundError"

**Solution:**
```bash
pip install -r requirements.txt
```

### ❌ "Permission denied for screen capture"

**Solution (macOS):**
Go to System Preferences → Security & Privacy → Privacy → Screen Recording → Enable for Terminal/Python

---

## 🔬 Advanced Topics

### Using Template Matching

For games with complex visuals, create template images:

1. Screenshot your player character → save as `templates/player.png`
2. Screenshot game over screen → save as `templates/game_over.png`
3. Update config:

```json
"vision": {
    "detection_method": "template",
    "player_template": "templates/player.png",
    "game_over_template": "templates/game_over.png"
}
```

### Tuning Hyperparameters

| Parameter | Effect of Increasing |
|-----------|---------------------|
| `learning_rate` | Faster learning, but unstable |
| `gamma` | Values future rewards more |
| `epsilon_decay` | Slower exploration reduction |
| `batch_size` | More stable updates, slower |
| `memory_size` | Better experience diversity |
| `target_update_freq` | More stable, slower adaptation |

### Custom Reward Shaping

Edit `src/core/environment.py` to add custom rewards:

```python
def _calculate_reward(self, player, obstacles, game_over):
    reward = self.config['rewards']['alive']
    
    # Add your custom logic:
    if player.y < 50:  # Too high
        reward -= 0.5
    if player.y > 400:  # Too low
        reward -= 0.5
    
    return reward
```

### Exporting for Inference Only

To create a lightweight model for deployment:

```python
import torch
from src.core.agent import DQNAgent

agent = DQNAgent()
agent.load("models/best_model.pth")
agent.set_eval_mode()

# Export just the policy network
torch.save(agent.policy_net.state_dict(), "models/policy_only.pth")
```

---

## 📊 Understanding Training Metrics

| Metric | Good Sign | Bad Sign |
|--------|-----------|----------|
| **Reward** | Increasing over episodes | Flat or decreasing |
| **Epsilon** | Gradually decreasing | Stuck at high value |
| **Loss** | Decreasing, then stable | Increasing or erratic |
| **Obstacles** | Increasing average | Always 0 |
| **Steps** | Increasing (surviving longer) | Always low |

---

## 📋 Quick Reference Card

### Commands
```bash
# Install
pip install -r requirements.txt

# Calibrate
python -m src.main calibrate

# Train
python -m src.main train

# Train with visualization
python -m src.main train --render

# Resume training
python -m src.main train --resume models/checkpoint.pth

# Evaluate
python -m src.main eval --model models/best_model.pth
```

### Key Files
| File | Purpose |
|------|---------|
| `config.json` | All settings |
| `models/best_model.pth` | Best trained model |
| `logs/training_*.csv` | Training statistics |
| `templates/` | Detection templates |

### State Vector
```
[player_y, velocity_y, gap_y, obstacle_distance]
```

### Actions
```
0 = Do nothing (fall)
1 = Jump (flap)
```

---

## 🤝 Contributing

Contributions are welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

## 📜 License

This project is licensed under the MIT License.

---

## 🙏 Acknowledgments

- **OpenAI Gym** - Environment interface design
- **DeepMind** - DQN algorithm paper
- **MSS Library** - Fast screen capture
- **PyTorch** - Deep learning framework
