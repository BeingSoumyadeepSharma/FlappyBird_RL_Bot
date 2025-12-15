"""
Enhanced DQN Agent for Flappy Bird RL Bot.

Features:
- Double DQN support for reduced overestimation
- Dueling DQN architecture option
- Prioritized Experience Replay
- Target network with soft/hard updates
- Model saving and loading
- Training statistics and logging
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import json
import os
from collections import deque, namedtuple
from typing import Optional, Tuple, List
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
with open(config_path, 'r') as f:
    config = json.load(f)

RL_PARAMS = config['rl_params']
TRAINING_CONFIG = config.get('training', {})

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
logger.info(f"Using device: {device}")

# Experience tuple for replay buffer
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience Replay Buffer for storing and sampling transitions.
    
    Stores (state, action, reward, next_state, done) tuples and
    provides random sampling for training stability.
    """
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """Add an experience to the buffer."""
        self.buffer.append(Experience(state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """
        Sample a random batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of batched tensors (states, actions, rewards, next_states, dones)
        """
        experiences = random.sample(self.buffer, batch_size)
        
        states = torch.FloatTensor(np.array([e.state for e in experiences])).to(device)
        actions = torch.LongTensor([e.action for e in experiences]).to(device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(device)
        next_states = torch.FloatTensor(np.array([e.next_state for e in experiences])).to(device)
        dones = torch.FloatTensor([e.done for e in experiences]).to(device)
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer.
    
    Samples experiences with probability proportional to their TD error,
    allowing more learning from surprising transitions.
    """
    
    def __init__(self, capacity: int = 100000, alpha: float = 0.6, 
                 beta_start: float = 0.4, beta_frames: int = 100000):
        """
        Initialize prioritized replay buffer.
        
        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta_start: Initial importance sampling weight
            beta_frames: Number of frames to anneal beta to 1.0
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.max_priority = 1.0
    
    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool) -> None:
        """Add experience with max priority."""
        experience = Experience(state, action, reward, next_state, done)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            self.buffer[self.position] = experience
        
        self.priorities[self.position] = self.max_priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple[torch.Tensor, ...]:
        """Sample batch with prioritized probabilities."""
        N = len(self.buffer)
        
        # Calculate sampling probabilities
        priorities = self.priorities[:N] ** self.alpha
        probs = priorities / priorities.sum()
        
        # Sample indices
        indices = np.random.choice(N, batch_size, p=probs, replace=False)
        
        # Calculate importance sampling weights
        beta = min(1.0, self.beta_start + self.frame * (1.0 - self.beta_start) / self.beta_frames)
        weights = (N * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = torch.FloatTensor(weights).to(device)
        
        self.frame += 1
        
        # Get experiences
        experiences = [self.buffer[i] for i in indices]
        
        states = torch.FloatTensor(np.array([e.state for e in experiences])).to(device)
        actions = torch.LongTensor([e.action for e in experiences]).to(device)
        rewards = torch.FloatTensor([e.reward for e in experiences]).to(device)
        next_states = torch.FloatTensor(np.array([e.next_state for e in experiences])).to(device)
        dones = torch.FloatTensor([e.done for e in experiences]).to(device)
        
        return states, actions, rewards, next_states, dones, weights, indices
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = abs(td_error) + 1e-6
            self.max_priority = max(self.max_priority, self.priorities[idx])
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def is_ready(self, batch_size: int) -> bool:
        return len(self.buffer) >= batch_size


class QNetwork(nn.Module):
    """
    Standard Q-Network for DQN.
    
    Maps state to action values using fully connected layers.
    """
    
    def __init__(self, state_size: int, action_size: int, hidden_sizes: List[int] = [128, 128]):
        """
        Initialize Q-Network.
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            hidden_sizes: List of hidden layer sizes
        """
        super(QNetwork, self).__init__()
        
        layers = []
        prev_size = state_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size
        
        layers.append(nn.Linear(prev_size, action_size))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.constant_(layer.bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through network."""
        return self.network(state)


class DuelingQNetwork(nn.Module):
    """
    Dueling Q-Network architecture.
    
    Separates state value and action advantage estimation
    for better learning of state values.
    """
    
    def __init__(self, state_size: int, action_size: int, hidden_sizes: List[int] = [128, 128]):
        """
        Initialize Dueling Q-Network.
        
        Args:
            state_size: Dimension of state space
            action_size: Number of possible actions
            hidden_sizes: List of hidden layer sizes
        """
        super(DuelingQNetwork, self).__init__()
        
        # Shared feature layers
        self.feature_layer = nn.Sequential(
            nn.Linear(state_size, hidden_sizes[0]),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_sizes[0], hidden_sizes[1]),
            nn.ReLU(),
            nn.Linear(hidden_sizes[1], action_size)
        )
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass combining value and advantage."""
        features = self.feature_layer(state)
        
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Combine using the dueling formula
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values


class ConvQNetwork(nn.Module):
    """
    Convolutional Q-Network for image-based state input.
    
    Uses CNN layers to process stacked frames before dense layers.
    """
    
    def __init__(self, input_shape: Tuple[int, int, int], action_size: int):
        """
        Initialize Conv Q-Network.
        
        Args:
            input_shape: (channels, height, width) of input
            action_size: Number of possible actions
        """
        super(ConvQNetwork, self).__init__()
        
        self.conv = nn.Sequential(
            nn.Conv2d(input_shape[0], 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU()
        )
        
        # Calculate conv output size
        conv_out_size = self._get_conv_output_size(input_shape)
        
        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, 512),
            nn.ReLU(),
            nn.Linear(512, action_size)
        )
    
    def _get_conv_output_size(self, shape: Tuple[int, int, int]) -> int:
        """Calculate output size of conv layers."""
        with torch.no_grad():
            dummy = torch.zeros(1, *shape)
            output = self.conv(dummy)
            return int(np.prod(output.shape[1:]))
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Forward pass through conv and fc layers."""
        conv_out = self.conv(state)
        flat = conv_out.view(conv_out.size(0), -1)
        return self.fc(flat)


class DQNAgent:
    """
    Enhanced DQN Agent with Double DQN and various improvements.
    
    Features:
    - Epsilon-greedy exploration with decay
    - Experience replay with optional prioritization
    - Target network for stable learning
    - Double DQN for reduced overestimation
    - Model checkpointing
    """
    
    def __init__(self, state_size: Optional[int] = None, action_size: Optional[int] = None,
                 use_conv: bool = False, input_shape: Optional[Tuple[int, int, int]] = None):
        """
        Initialize DQN Agent.
        
        Args:
            state_size: State vector dimension (for non-conv)
            action_size: Number of actions
            use_conv: Whether to use convolutional network
            input_shape: Input shape for conv network (channels, height, width)
        """
        # Load from config if not provided
        self.state_size = state_size or RL_PARAMS['state_size']
        self.action_size = action_size or RL_PARAMS['action_size']
        self.use_conv = use_conv
        
        # Hyperparameters
        self.gamma = RL_PARAMS['gamma']
        self.learning_rate = RL_PARAMS['learning_rate']
        self.epsilon = RL_PARAMS['epsilon_start']
        self.epsilon_min = RL_PARAMS['epsilon_end']
        self.epsilon_decay = RL_PARAMS.get('epsilon_decay', 0.99995)
        self.batch_size = RL_PARAMS['batch_size']
        self.target_update_freq = RL_PARAMS.get('target_update_freq', 1000)
        self.use_double_dqn = RL_PARAMS.get('use_double_dqn', True)
        self.use_dueling = RL_PARAMS.get('use_dueling_dqn', False)
        
        # Create networks
        if use_conv and input_shape:
            self.q_network = ConvQNetwork(input_shape, self.action_size).to(device)
            self.target_network = ConvQNetwork(input_shape, self.action_size).to(device)
        elif self.use_dueling:
            self.q_network = DuelingQNetwork(self.state_size, self.action_size).to(device)
            self.target_network = DuelingQNetwork(self.state_size, self.action_size).to(device)
        else:
            self.q_network = QNetwork(self.state_size, self.action_size).to(device)
            self.target_network = QNetwork(self.state_size, self.action_size).to(device)
        
        # Initialize target network with same weights
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()
        
        # Optimizer and loss
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.learning_rate)
        self.criterion = nn.SmoothL1Loss()  # Huber loss for stability
        
        # Experience replay
        self.memory = ReplayBuffer(capacity=RL_PARAMS['memory_size'])
        
        # Training tracking
        self.steps = 0
        self.episodes = 0
        self.total_reward = 0
        self.losses = []
        
        logger.info(f"DQNAgent initialized - State: {self.state_size}, Actions: {self.action_size}, "
                   f"Double DQN: {self.use_double_dqn}, Dueling: {self.use_dueling}")
    
    def choose_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Choose action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode (enables exploration)
            
        Returns:
            Action index
        """
        # Exploration
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)
        
        # Exploitation
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
        
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        
        return q_values.argmax(dim=1).item()
    
    def remember(self, state: np.ndarray, action: int, reward: float,
                 next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
    
    def learn(self) -> Optional[float]:
        """
        Perform one step of learning.
        
        Returns:
            Loss value or None if not enough samples
        """
        if not self.memory.is_ready(self.batch_size):
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Current Q values
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Target Q values
        with torch.no_grad():
            if self.use_double_dqn:
                # Double DQN: use online network to select actions
                next_actions = self.q_network(next_states).argmax(1, keepdim=True)
                next_q = self.target_network(next_states).gather(1, next_actions)
            else:
                # Standard DQN
                next_q = self.target_network(next_states).max(1, keepdim=True)[0]
            
            target_q = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.gamma * next_q
        
        # Compute loss
        loss = self.criterion(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
        
        self.optimizer.step()
        
        # Update step counter
        self.steps += 1
        
        # Update target network periodically
        if self.steps % self.target_update_freq == 0:
            self.update_target_network()
        
        loss_value = loss.item()
        self.losses.append(loss_value)
        
        return loss_value
    
    def update_target_network(self, tau: float = 1.0) -> None:
        """
        Update target network weights.
        
        Args:
            tau: Soft update factor (1.0 = hard update)
        """
        if tau == 1.0:
            # Hard update
            self.target_network.load_state_dict(self.q_network.state_dict())
        else:
            # Soft update
            for target_param, local_param in zip(self.target_network.parameters(),
                                                  self.q_network.parameters()):
                target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)
        
        logger.debug("Target network updated")
    
    def decay_epsilon(self) -> None:
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath: str) -> None:
        """
        Save model checkpoint.
        
        Args:
            filepath: Path to save checkpoint
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        checkpoint = {
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
            'config': {
                'state_size': self.state_size,
                'action_size': self.action_size,
                'gamma': self.gamma,
                'learning_rate': self.learning_rate
            }
        }
        
        torch.save(checkpoint, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str) -> None:
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to load checkpoint from
        """
        if not os.path.exists(filepath):
            logger.error(f"Checkpoint not found: {filepath}")
            return
        
        checkpoint = torch.load(filepath, map_location=device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.steps = checkpoint['steps']
        self.episodes = checkpoint.get('episodes', 0)
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_stats(self) -> dict:
        """Get training statistics."""
        avg_loss = np.mean(self.losses[-100:]) if self.losses else 0
        
        return {
            'epsilon': self.epsilon,
            'steps': self.steps,
            'episodes': self.episodes,
            'avg_loss': avg_loss,
            'memory_size': len(self.memory),
            'learning_rate': self.learning_rate
        }
    
    def set_eval_mode(self) -> None:
        """Set network to evaluation mode."""
        self.q_network.eval()
    
    def set_train_mode(self) -> None:
        """Set network to training mode."""
        self.q_network.train()


if __name__ == '__main__':
    print("=" * 60)
    print("Testing Enhanced DQN Agent")
    print("=" * 60)
    
    # Test basic agent
    print("\n[1] Creating DQN Agent...")
    agent = DQNAgent()
    print(f"    ✓ Agent created on device: {device}")
    
    # Test action selection
    print("\n[2] Testing action selection...")
    state = np.random.randn(agent.state_size).astype(np.float32)
    action = agent.choose_action(state)
    print(f"    ✓ Action selected: {action}")
    
    # Test experience storage
    print("\n[3] Testing experience replay...")
    for i in range(100):
        s = np.random.randn(agent.state_size).astype(np.float32)
        a = random.randint(0, 1)
        r = random.random()
        ns = np.random.randn(agent.state_size).astype(np.float32)
        d = random.random() < 0.1
        agent.remember(s, a, r, ns, d)
    print(f"    ✓ Memory size: {len(agent.memory)}")
    
    # Test learning
    print("\n[4] Testing learning step...")
    loss = agent.learn()
    print(f"    ✓ Loss: {loss:.6f}" if loss else "    ✓ Not enough samples")
    
    # Test model saving/loading
    print("\n[5] Testing model save/load...")
    test_path = "models/test_checkpoint.pth"
    agent.save(test_path)
    agent.load(test_path)
    print(f"    ✓ Save/Load successful")
    
    # Clean up test file
    if os.path.exists(test_path):
        os.remove(test_path)
    
    # Print stats
    print("\n[6] Agent Statistics:")
    stats = agent.get_stats()
    for key, value in stats.items():
        print(f"    {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Agent tests completed!")
    print("=" * 60)