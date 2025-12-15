"""
Vision and Control Components for Flappy Bird Bot.

This module contains:
    - capture: Screen capture with frame stacking
    - processing: Image processing for player/obstacle detection
    - controls: Game input controls (keyboard/mouse)
"""

from . import capture
from . import processing
from . import controls

# Convenient imports
from .capture import (
    GameCapture,
    get_game_frame,
    get_stacked_frames,
    reset_capture,
    cleanup_capture
)

from .processing import (
    get_game_state,
    check_game_over,
    reset_processor,
    get_debug_frame
)

from .controls import (
    GameController,
    get_controller,
    jump,
    no_op,
    execute_action,
    emergency_stop
)

__all__ = [
    # Capture
    'GameCapture',
    'get_game_frame',
    'get_stacked_frames', 
    'reset_capture',
    'cleanup_capture',
    # Processing
    'get_game_state',
    'check_game_over',
    'reset_processor',
    'get_debug_frame',
    # Controls
    'GameController',
    'get_controller',
    'jump',
    'no_op',
    'execute_action',
    'emergency_stop'
]
