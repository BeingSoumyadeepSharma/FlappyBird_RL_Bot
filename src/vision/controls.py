"""
Enhanced Game Controls Module for Flappy Bird RL Bot.

Features:
- Keyboard and mouse input support
- Humanized input with jitter for anti-detection
- Thread-safe action execution
- Emergency stop functionality
- Action cooldown to prevent spam
"""

import pyautogui
import time
import random
import json
import os
from threading import Lock, Event
from typing import Optional, Callable
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration with error handling
config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
try:
    with open(config_path, 'r') as f:
        config = json.load(f)
except FileNotFoundError:
    logger.error("config.json not found, using defaults")
    config = {
        'controls': {
            'input_method': 'keyboard',
            'jump_key': 'space',
            'click_x': 300,
            'click_y': 300,
            'action_delay': 0.05,
            'humanize_input': True,
            'reaction_jitter_range': [0.005, 0.030],
            'hold_duration_range': [0.050, 0.150]
        }
    }

CONTROLS_CONFIG = config.get('controls', {})

# Disable PyAutoGUI fail-safe only if we have our own emergency stop
# pyautogui.FAILSAFE = True  # Keep enabled for safety
pyautogui.PAUSE = 0.0  # Remove default pause for faster actions


class GameController:
    """
    Enhanced game controller with multiple input methods and safety features.
    
    Supports keyboard and mouse input with humanization options.
    """
    
    def __init__(self):
        """Initialize the controller."""
        # Configuration
        self.input_method = CONTROLS_CONFIG.get('input_method', 'keyboard')
        self.jump_key = CONTROLS_CONFIG.get('jump_key', 'space')
        self.click_x = CONTROLS_CONFIG.get('click_x', 300)
        self.click_y = CONTROLS_CONFIG.get('click_y', 300)
        self.action_delay = CONTROLS_CONFIG.get('action_delay', 0.05)
        self.humanize = CONTROLS_CONFIG.get('humanize_input', True)
        
        # Jitter ranges
        jitter_range = CONTROLS_CONFIG.get('reaction_jitter_range', [0.005, 0.030])
        self.jitter_min, self.jitter_max = jitter_range
        
        hold_range = CONTROLS_CONFIG.get('hold_duration_range', [0.050, 0.150])
        self.hold_min, self.hold_max = hold_range
        
        # Thread safety
        self._lock = Lock()
        self._emergency_stop = Event()
        
        # Action tracking
        self.last_action_time = 0
        self.action_count = 0
        self.jump_count = 0
        
        # Statistics
        self.stats = {
            'total_actions': 0,
            'jumps': 0,
            'no_ops': 0,
            'blocked_by_cooldown': 0
        }
        
        logger.info(f"GameController initialized - Method: {self.input_method}, "
                   f"Key: {self.jump_key}, Humanize: {self.humanize}")
    
    def _add_human_jitter(self) -> None:
        """Add random delay to simulate human reaction time."""
        if self.humanize:
            delay = random.uniform(self.jitter_min, self.jitter_max)
            time.sleep(delay)
    
    def _get_hold_duration(self) -> float:
        """Get randomized button hold duration."""
        if self.humanize:
            return random.uniform(self.hold_min, self.hold_max)
        return 0.05  # Fixed short duration
    
    def _check_cooldown(self) -> bool:
        """Check if enough time has passed since last action."""
        current_time = time.time()
        if current_time - self.last_action_time < self.action_delay:
            self.stats['blocked_by_cooldown'] += 1
            return False
        return True
    
    def emergency_stop(self) -> None:
        """Trigger emergency stop - no more actions will be executed."""
        self._emergency_stop.set()
        logger.warning("EMERGENCY STOP ACTIVATED")
    
    def resume(self) -> None:
        """Resume actions after emergency stop."""
        self._emergency_stop.clear()
        logger.info("Controller resumed")
    
    def is_stopped(self) -> bool:
        """Check if emergency stop is active."""
        return self._emergency_stop.is_set()
    
    def jump_keyboard(self) -> bool:
        """
        Execute jump using keyboard input.
        
        Returns:
            True if action was executed, False otherwise
        """
        if self._emergency_stop.is_set():
            return False
        
        with self._lock:
            if not self._check_cooldown():
                return False
            
            try:
                self._add_human_jitter()
                
                # Key press
                pyautogui.keyDown(self.jump_key)
                time.sleep(self._get_hold_duration())
                pyautogui.keyUp(self.jump_key)
                
                self.last_action_time = time.time()
                self.stats['jumps'] += 1
                self.stats['total_actions'] += 1
                
                return True
                
            except Exception as e:
                logger.error(f"Keyboard jump error: {e}")
                return False
    
    def jump_mouse(self) -> bool:
        """
        Execute jump using mouse click.
        
        Returns:
            True if action was executed, False otherwise
        """
        if self._emergency_stop.is_set():
            return False
        
        with self._lock:
            if not self._check_cooldown():
                return False
            
            try:
                self._add_human_jitter()
                
                # Add slight position variation for humanization
                x = self.click_x
                y = self.click_y
                
                if self.humanize:
                    x += random.randint(-3, 3)
                    y += random.randint(-3, 3)
                
                # Mouse click
                pyautogui.mouseDown(x=x, y=y, button='left')
                time.sleep(self._get_hold_duration())
                pyautogui.mouseUp(x=x, y=y, button='left')
                
                self.last_action_time = time.time()
                self.stats['jumps'] += 1
                self.stats['total_actions'] += 1
                
                return True
                
            except Exception as e:
                logger.error(f"Mouse jump error: {e}")
                return False
    
    def jump(self) -> bool:
        """
        Execute jump using configured input method.
        
        Returns:
            True if action was executed, False otherwise
        """
        if self.input_method == 'keyboard':
            return self.jump_keyboard()
        else:
            return self.jump_mouse()
    
    def no_op(self) -> bool:
        """
        Execute no-operation (do nothing).
        
        Returns:
            True always (no-op never fails)
        """
        if self._emergency_stop.is_set():
            return False
        
        # Optional tiny delay for consistency
        if self.humanize and random.random() < 0.1:
            time.sleep(random.uniform(0.001, 0.005))
        
        self.stats['no_ops'] += 1
        self.stats['total_actions'] += 1
        
        return True
    
    def execute_action(self, action: int) -> bool:
        """
        Execute an action by index.
        
        Args:
            action: 0 for no-op, 1 for jump
            
        Returns:
            True if action was executed successfully
        """
        if action == 0:
            return self.no_op()
        elif action == 1:
            return self.jump()
        else:
            logger.warning(f"Unknown action index: {action}")
            return False
    
    def click_at(self, x: int, y: int) -> bool:
        """
        Click at specific coordinates (for menu navigation).
        
        Args:
            x: X coordinate
            y: Y coordinate
            
        Returns:
            True if click was executed
        """
        if self._emergency_stop.is_set():
            return False
        
        with self._lock:
            try:
                self._add_human_jitter()
                pyautogui.click(x=x, y=y)
                return True
            except Exception as e:
                logger.error(f"Click error: {e}")
                return False
    
    def press_key(self, key: str) -> bool:
        """
        Press a specific key (for menu navigation).
        
        Args:
            key: Key to press
            
        Returns:
            True if key was pressed
        """
        if self._emergency_stop.is_set():
            return False
        
        with self._lock:
            try:
                self._add_human_jitter()
                pyautogui.press(key)
                return True
            except Exception as e:
                logger.error(f"Key press error: {e}")
                return False
    
    def get_stats(self) -> dict:
        """Get controller statistics."""
        return self.stats.copy()
    
    def reset_stats(self) -> None:
        """Reset statistics."""
        self.stats = {
            'total_actions': 0,
            'jumps': 0,
            'no_ops': 0,
            'blocked_by_cooldown': 0
        }
    
    def set_input_method(self, method: str) -> None:
        """
        Change input method at runtime.
        
        Args:
            method: 'keyboard' or 'mouse'
        """
        if method in ['keyboard', 'mouse']:
            self.input_method = method
            logger.info(f"Input method changed to: {method}")
        else:
            logger.warning(f"Invalid input method: {method}")
    
    def set_humanize(self, enabled: bool) -> None:
        """Enable or disable input humanization."""
        self.humanize = enabled
        logger.info(f"Humanization {'enabled' if enabled else 'disabled'}")


# Global controller instance (singleton)
_controller: Optional[GameController] = None
_controller_lock = Lock()


def get_controller() -> GameController:
    """Get or create the global controller instance."""
    global _controller
    
    with _controller_lock:
        if _controller is None:
            _controller = GameController()
    
    return _controller


# Convenience functions for backward compatibility
def jump() -> bool:
    """Execute a jump action."""
    return get_controller().jump()


def no_op() -> bool:
    """Execute no-op action."""
    return get_controller().no_op()


def execute_action(action: int) -> bool:
    """Execute action by index (0=no-op, 1=jump)."""
    return get_controller().execute_action(action)


def emergency_stop() -> None:
    """Trigger emergency stop."""
    get_controller().emergency_stop()


def resume_controller() -> None:
    """Resume controller after emergency stop."""
    get_controller().resume()


if __name__ == '__main__':
    print("=" * 60)
    print("Testing Enhanced GameController Module")
    print("=" * 60)
    
    controller = GameController()
    
    # Test no-op
    print("\n[1] Testing no-op action...")
    result = controller.no_op()
    print(f"    ✓ No-op executed: {result}")
    
    # Test jump (keyboard)
    print("\n[2] Testing keyboard jump in 3 seconds...")
    print("    (Move mouse to game window)")
    time.sleep(3)
    
    controller.set_input_method('keyboard')
    result = controller.jump()
    print(f"    ✓ Keyboard jump executed: {result}")
    
    time.sleep(0.5)
    
    # Test jump (mouse)
    print("\n[3] Testing mouse jump...")
    controller.set_input_method('mouse')
    result = controller.jump()
    print(f"    ✓ Mouse jump executed: {result}")
    
    # Test rapid actions (cooldown)
    print("\n[4] Testing action cooldown...")
    controller.set_input_method('keyboard')
    successful = 0
    for i in range(5):
        if controller.jump():
            successful += 1
    print(f"    Rapid jumps: {successful}/5 executed (cooldown working)")
    
    # Test emergency stop
    print("\n[5] Testing emergency stop...")
    controller.emergency_stop()
    result = controller.jump()
    print(f"    ✓ Jump blocked by emergency stop: {not result}")
    
    controller.resume()
    result = controller.jump()
    print(f"    ✓ Jump after resume: {result}")
    
    # Print stats
    print("\n[6] Controller Statistics:")
    stats = controller.get_stats()
    for key, value in stats.items():
        print(f"    {key}: {value}")
    
    print("\n" + "=" * 60)
    print("Controller tests completed!")
    print("=" * 60)