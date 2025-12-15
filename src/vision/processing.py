"""
Enhanced Image Processing Module for Flappy Bird-style Game RL Bot.

Adapted for custom game with:
- Non-standard player character (not a bird)
- Hand-shaped obstacles (not pipes)
- Mouse-click based jumping

Features:
- Adaptive player detection using multiple methods
- Obstacle detection for hand-shaped barriers
- Game over detection
- State extraction for reinforcement learning
- Debug visualization tools
"""

import cv2
import numpy as np
import json
import os
from typing import Optional, Tuple, Dict, List
from dataclasses import dataclass
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration
config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
with open(config_path, 'r') as f:
    config = json.load(f)

VISION_CONFIG = config['vision']
RL_PARAMS = config['rl_params']


@dataclass
class PlayerInfo:
    """Container for player character detection results."""
    x: int
    y: int
    width: int
    height: int
    center_x: int
    center_y: int
    velocity_y: float = 0.0  # Estimated from frame differences
    detected: bool = True


@dataclass
class ObstacleInfo:
    """Container for obstacle (hand) detection results."""
    x: int  # Left edge of obstacle
    gap_top: int  # Y coordinate of gap top
    gap_bottom: int  # Y coordinate of gap bottom
    gap_center_y: int
    width: int
    distance_to_player: float
    detected: bool = True


@dataclass
class GameState:
    """Complete game state information."""
    player: Optional[PlayerInfo]
    next_obstacle: Optional[ObstacleInfo]
    second_obstacle: Optional[ObstacleInfo]
    score: int
    is_game_over: bool
    frame_number: int


class GameProcessor:
    """
    Advanced image processing for custom Flappy Bird-style game.
    
    Uses multiple detection methods to find:
    - Player character (any shape/color)
    - Hand-shaped obstacles with gaps
    - Game over state
    """
    
    def __init__(self):
        """Initialize the processor with configuration."""
        # Player detection parameters
        self.player_hsv_lower = np.array(VISION_CONFIG.get('player_hsv_lower', [0, 50, 50]))
        self.player_hsv_upper = np.array(VISION_CONFIG.get('player_hsv_upper', [180, 255, 255]))
        self.player_x_range = VISION_CONFIG.get('player_area_x_range', [0.1, 0.35])
        self.min_player_area = VISION_CONFIG.get('min_player_area', 200)
        
        # Obstacle detection parameters
        self.obstacle_hsv_lower = np.array(VISION_CONFIG.get('obstacle_hsv_lower', [0, 0, 0]))
        self.obstacle_hsv_upper = np.array(VISION_CONFIG.get('obstacle_hsv_upper', [180, 255, 120]))
        self.min_obstacle_area = VISION_CONFIG.get('min_obstacle_area', 1000)
        
        # Detection methods
        self.use_edge_detection = VISION_CONFIG.get('use_edge_detection', True)
        self.use_motion_detection = VISION_CONFIG.get('use_motion_detection', True)
        self.detection_method = VISION_CONFIG.get('detection_method', 'adaptive')
        
        # Template matching (optional)
        self.player_template = None
        self.game_over_template = None
        self._load_templates()
        
        # State tracking
        self.last_player_y = None
        self.last_frame = None
        self.frame_count = 0
        
        # Background model for motion detection
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=50, varThreshold=50, detectShadows=False
        )
        
        logger.info("GameProcessor initialized for custom game")
    
    def _load_templates(self):
        """Load template images if available."""
        template_dir = os.path.join(os.path.dirname(__file__), '../../templates')
        
        player_path = os.path.join(template_dir, 'player.png')
        if os.path.exists(player_path):
            self.player_template = cv2.imread(player_path)
            logger.info("Loaded player template")
        
        game_over_path = os.path.join(template_dir, 'game_over.png')
        if os.path.exists(game_over_path):
            self.game_over_template = cv2.imread(game_over_path, cv2.IMREAD_GRAYSCALE)
            logger.info("Loaded game over template")
    
    def detect_player(self, frame: np.ndarray) -> Optional[PlayerInfo]:
        """
        Detect the player character using multiple methods.
        
        The player is typically on the left side of the screen and moves vertically.
        
        Args:
            frame: BGR frame from capture
            
        Returns:
            PlayerInfo or None if not detected
        """
        if frame is None:
            return None
        
        h, w = frame.shape[:2]
        
        # Define search region (player is usually on left portion of screen)
        x_start = int(w * self.player_x_range[0])
        x_end = int(w * self.player_x_range[1])
        search_region = frame[:, x_start:x_end]
        
        player_info = None
        
        # Method 1: Motion detection (player moves while obstacles scroll)
        if self.use_motion_detection and self.last_frame is not None:
            player_info = self._detect_by_motion(frame, x_start, x_end)
        
        # Method 2: Find most distinct object in player region
        if player_info is None:
            player_info = self._detect_by_contrast(search_region, x_start)
        
        # Method 3: Edge-based detection
        if player_info is None and self.use_edge_detection:
            player_info = self._detect_by_edges(search_region, x_start)
        
        # Method 4: Template matching (if template available)
        if player_info is None and self.player_template is not None:
            player_info = self._detect_by_template(frame)
        
        # Calculate velocity if we have previous position
        if player_info is not None and self.last_player_y is not None:
            player_info.velocity_y = player_info.center_y - self.last_player_y
        
        if player_info is not None:
            self.last_player_y = player_info.center_y
        
        return player_info
    
    def _detect_by_motion(self, frame: np.ndarray, x_start: int, x_end: int) -> Optional[PlayerInfo]:
        """Detect player by analyzing motion in the player region."""
        try:
            # Get foreground mask
            fg_mask = self.background_subtractor.apply(frame)
            
            # Focus on player region
            player_region_mask = fg_mask[:, x_start:x_end]
            
            # Find contours in motion mask
            contours, _ = cv2.findContours(player_region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Find the contour most likely to be the player (based on position and size)
            best_contour = None
            best_score = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_player_area:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # Score based on size and vertical movement
                score = area
                
                if score > best_score:
                    best_score = score
                    best_contour = contour
            
            if best_contour is None:
                return None
            
            x, y, w, h = cv2.boundingRect(best_contour)
            x += x_start  # Adjust for region offset
            
            return PlayerInfo(
                x=x, y=y, width=w, height=h,
                center_x=x + w // 2, center_y=y + h // 2,
                detected=True
            )
            
        except Exception as e:
            logger.debug(f"Motion detection error: {e}")
            return None
    
    def _detect_by_contrast(self, region: np.ndarray, x_offset: int) -> Optional[PlayerInfo]:
        """Detect player by finding high-contrast objects."""
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            
            # Apply adaptive thresholding
            binary = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 11, 2
            )
            
            # Morphological operations to clean up
            kernel = np.ones((5, 5), np.uint8)
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Find best candidate
            h_region = region.shape[0]
            best_contour = None
            best_score = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_player_area or area > h_region * region.shape[1] * 0.3:
                    continue
                
                x, y, w, h = cv2.boundingRect(contour)
                
                # Prefer objects in middle vertical region
                center_y = y + h // 2
                vertical_score = 1.0 - abs(center_y - h_region // 2) / (h_region // 2)
                
                score = area * vertical_score
                
                if score > best_score:
                    best_score = score
                    best_contour = contour
            
            if best_contour is None:
                return None
            
            x, y, w, h = cv2.boundingRect(best_contour)
            
            return PlayerInfo(
                x=x + x_offset, y=y, width=w, height=h,
                center_x=x + x_offset + w // 2, center_y=y + h // 2,
                detected=True
            )
            
        except Exception as e:
            logger.debug(f"Contrast detection error: {e}")
            return None
    
    def _detect_by_edges(self, region: np.ndarray, x_offset: int) -> Optional[PlayerInfo]:
        """Detect player using edge detection."""
        try:
            gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            edges = cv2.Canny(blurred, 50, 150)
            
            # Dilate edges to connect
            kernel = np.ones((3, 3), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=2)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Find the most compact contour (player is usually a cohesive shape)
            best_contour = None
            best_compactness = float('inf')
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_player_area:
                    continue
                
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                
                compactness = perimeter ** 2 / (4 * np.pi * area)
                
                if compactness < best_compactness:
                    best_compactness = compactness
                    best_contour = contour
            
            if best_contour is None:
                return None
            
            x, y, w, h = cv2.boundingRect(best_contour)
            
            return PlayerInfo(
                x=x + x_offset, y=y, width=w, height=h,
                center_x=x + x_offset + w // 2, center_y=y + h // 2,
                detected=True
            )
            
        except Exception as e:
            logger.debug(f"Edge detection error: {e}")
            return None
    
    def _detect_by_template(self, frame: np.ndarray) -> Optional[PlayerInfo]:
        """Detect player using template matching."""
        if self.player_template is None:
            return None
        
        try:
            result = cv2.matchTemplate(frame, self.player_template, cv2.TM_CCOEFF_NORMED)
            min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(result)
            
            if max_val < 0.6:
                return None
            
            h, w = self.player_template.shape[:2]
            x, y = max_loc
            
            return PlayerInfo(
                x=x, y=y, width=w, height=h,
                center_x=x + w // 2, center_y=y + h // 2,
                detected=True
            )
            
        except Exception as e:
            logger.debug(f"Template matching error: {e}")
            return None
    
    def detect_obstacles(self, frame: np.ndarray, player_x: int = 0) -> List[ObstacleInfo]:
        """
        Detect hand-shaped obstacles in the frame.
        
        Hand obstacles come from top and bottom, with a gap in between.
        
        Args:
            frame: BGR frame from capture
            player_x: Player's x position for distance calculation
            
        Returns:
            List of ObstacleInfo sorted by distance to player
        """
        if frame is None:
            return []
        
        obstacles = []
        h, w = frame.shape[:2]
        
        try:
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Method 1: Detect dark/distinct vertical structures
            obstacles = self._detect_obstacles_by_columns(gray, player_x, w, h)
            
            # Method 2: Edge-based detection if first method fails
            if not obstacles and self.use_edge_detection:
                obstacles = self._detect_obstacles_by_edges(frame, player_x, w, h)
            
            # Sort by distance to player
            obstacles.sort(key=lambda o: o.distance_to_player)
            
            # Keep only obstacles ahead of player
            obstacles = [o for o in obstacles if o.distance_to_player > -30]
            
            return obstacles[:2]  # Return at most 2 nearest obstacles
            
        except Exception as e:
            logger.error(f"Error detecting obstacles: {e}")
            return []
    
    def _detect_obstacles_by_columns(self, gray: np.ndarray, player_x: int, 
                                     w: int, h: int) -> List[ObstacleInfo]:
        """Detect obstacles by analyzing vertical columns."""
        obstacles = []
        
        # Only look ahead of player (right side of screen)
        start_x = max(player_x + 20, int(w * 0.25))
        
        # Analyze columns to find vertical structures with gaps
        col_step = 10  # Check every 10 pixels
        potential_obstacles = []
        
        for x in range(start_x, w - 20, col_step):
            # Get column slice
            col = gray[:, x:x+10]
            col_mean = np.mean(col, axis=1)
            
            # Find dark regions (obstacles are usually darker or distinct)
            threshold = np.mean(col_mean) - np.std(col_mean) * 0.5
            dark_mask = col_mean < threshold
            
            # Find gap (continuous bright region)
            gap_start = None
            gap_end = None
            in_gap = False
            
            for y in range(h):
                if not dark_mask[y] and not in_gap:
                    gap_start = y
                    in_gap = True
                elif dark_mask[y] and in_gap:
                    gap_end = y
                    break
            
            # Check if we found a valid gap
            if gap_start is not None and gap_end is not None:
                gap_size = gap_end - gap_start
                if 50 < gap_size < 300:  # Reasonable gap size
                    potential_obstacles.append({
                        'x': x,
                        'gap_top': gap_start,
                        'gap_bottom': gap_end,
                        'gap_size': gap_size
                    })
        
        # Cluster nearby detections
        if potential_obstacles:
            clusters = self._cluster_obstacles(potential_obstacles)
            
            for cluster in clusters:
                avg_x = int(np.mean([o['x'] for o in cluster]))
                avg_gap_top = int(np.mean([o['gap_top'] for o in cluster]))
                avg_gap_bottom = int(np.mean([o['gap_bottom'] for o in cluster]))
                
                obstacles.append(ObstacleInfo(
                    x=avg_x,
                    gap_top=avg_gap_top,
                    gap_bottom=avg_gap_bottom,
                    gap_center_y=(avg_gap_top + avg_gap_bottom) // 2,
                    width=50,
                    distance_to_player=avg_x - player_x,
                    detected=True
                ))
        
        return obstacles
    
    def _detect_obstacles_by_edges(self, frame: np.ndarray, player_x: int,
                                   w: int, h: int) -> List[ObstacleInfo]:
        """Detect obstacles using edge detection."""
        obstacles = []
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            
            # Find vertical edges
            kernel = np.ones((20, 1), np.uint8)
            vertical_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(vertical_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Group contours by x position
            x_groups = {}
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self.min_obstacle_area:
                    continue
                
                x, y, cw, ch = cv2.boundingRect(contour)
                
                # Only consider obstacles ahead of player
                if x < player_x + 20:
                    continue
                
                # Group by x position
                group_x = x // 50 * 50
                if group_x not in x_groups:
                    x_groups[group_x] = []
                x_groups[group_x].append((y, y + ch))
            
            # Find gaps in each group
            for group_x, regions in x_groups.items():
                if len(regions) < 2:
                    continue
                
                regions.sort()
                
                # Find gap between top and bottom
                top_bottom = regions[0][1]
                bottom_top = regions[-1][0]
                
                if bottom_top > top_bottom:
                    obstacles.append(ObstacleInfo(
                        x=group_x,
                        gap_top=top_bottom,
                        gap_bottom=bottom_top,
                        gap_center_y=(top_bottom + bottom_top) // 2,
                        width=50,
                        distance_to_player=group_x - player_x,
                        detected=True
                    ))
            
        except Exception as e:
            logger.debug(f"Edge obstacle detection error: {e}")
        
        return obstacles
    
    def _cluster_obstacles(self, detections: List[dict], threshold: int = 40) -> List[List[dict]]:
        """Cluster nearby obstacle detections."""
        if not detections:
            return []
        
        detections.sort(key=lambda d: d['x'])
        clusters = [[detections[0]]]
        
        for det in detections[1:]:
            if det['x'] - clusters[-1][-1]['x'] < threshold:
                clusters[-1].append(det)
            else:
                clusters.append([det])
        
        return clusters
    
    def detect_game_over(self, frame: np.ndarray) -> bool:
        """
        Detect if the game is over.
        
        Args:
            frame: BGR frame from capture
            
        Returns:
            True if game over detected
        """
        if frame is None:
            return True
        
        try:
            # Method 1: Template matching (if template available)
            if self.game_over_template is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                result = cv2.matchTemplate(gray, self.game_over_template, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, _ = cv2.minMaxLoc(result)
                
                if max_val > 0.7:
                    return True
            
            # Method 2: Detect sudden color/brightness change
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            
            # Flash or very dark usually indicates game over
            if mean_brightness > 240 or mean_brightness < 15:
                return True
            
            # Method 3: Check for mostly static/red screen
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Red tint check
            lower_red1 = np.array([0, 100, 100])
            upper_red1 = np.array([10, 255, 255])
            lower_red2 = np.array([160, 100, 100])
            upper_red2 = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
            mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
            red_mask = mask1 | mask2
            
            red_ratio = np.sum(red_mask > 0) / red_mask.size
            
            if red_ratio > 0.3:
                return True
            
            # Method 4: Check for lack of motion (game frozen)
            if self.last_frame is not None:
                diff = cv2.absdiff(frame, self.last_frame)
                motion = np.mean(diff)
                
                # Very low motion might indicate game over screen
                if motion < 1.0:
                    return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error detecting game over: {e}")
            return False
    
    def get_full_state(self, frame: np.ndarray) -> GameState:
        """
        Extract complete game state from frame.
        
        Args:
            frame: BGR frame from capture
            
        Returns:
            GameState with all detected information
        """
        self.frame_count += 1
        
        # Store frame for next iteration
        if frame is not None:
            self.last_frame = frame.copy()
        
        # Detect player
        player = self.detect_player(frame)
        player_x = player.center_x if player else (frame.shape[1] // 4 if frame is not None else 100)
        
        # Detect obstacles
        obstacles = self.detect_obstacles(frame, player_x)
        next_obstacle = obstacles[0] if len(obstacles) > 0 else None
        second_obstacle = obstacles[1] if len(obstacles) > 1 else None
        
        # Detect game over
        is_game_over = self.detect_game_over(frame)
        
        return GameState(
            player=player,
            next_obstacle=next_obstacle,
            second_obstacle=second_obstacle,
            score=0,
            is_game_over=is_game_over,
            frame_number=self.frame_count
        )
    
    def reset(self):
        """Reset processor state for new episode."""
        self.last_player_y = None
        self.last_frame = None
        self.frame_count = 0
        # Reset background subtractor
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=50, varThreshold=50, detectShadows=False
        )


# Create global processor instance
_processor = GameProcessor()


def get_game_state(frame: np.ndarray) -> np.ndarray:
    """
    Translates the raw image frame into the numerical state vector for the AI.
    
    Returns: numpy array with normalized state values:
        [player_y, player_velocity, delta_y_to_gap, delta_x_to_obstacle]
    """
    if frame is None:
        return np.zeros(RL_PARAMS['state_size'])
    
    # Get full game state
    game_state = _processor.get_full_state(frame)
    
    frame_height = frame.shape[0]
    frame_width = frame.shape[1]
    
    # Extract player info
    if game_state.player is not None:
        player_y = game_state.player.center_y
        player_velocity = game_state.player.velocity_y
    else:
        player_y = frame_height // 2
        player_velocity = 0
    
    # Extract obstacle info
    if game_state.next_obstacle is not None:
        gap_y = game_state.next_obstacle.gap_center_y
        obstacle_x = game_state.next_obstacle.x
        player_x = game_state.player.center_x if game_state.player else frame_width // 4
        delta_y_obstacle = gap_y - player_y
        delta_x_obstacle = obstacle_x - player_x
    else:
        delta_y_obstacle = 0
        delta_x_obstacle = frame_width
    
    # Normalize state values to [-1, 1] or [0, 1] range
    state = np.array([
        player_y / frame_height,                    # Player Y position (0 to 1)
        np.clip(player_velocity / 20.0, -1, 1),     # Player velocity (-1 to 1)
        delta_y_obstacle / frame_height,            # Vertical distance to gap
        delta_x_obstacle / frame_width              # Horizontal distance to obstacle
    ], dtype=np.float32)
    
    return state


def check_game_over(frame: np.ndarray) -> bool:
    """Check if the game is over."""
    return _processor.detect_game_over(frame)


def reset_processor():
    """Reset the processor state."""
    _processor.reset()


def get_debug_frame(frame: np.ndarray) -> np.ndarray:
    """
    Create a debug visualization frame showing detections.
    
    Args:
        frame: BGR frame from capture
        
    Returns:
        Frame with drawn detection overlays
    """
    if frame is None:
        return None
    
    debug_frame = frame.copy()
    game_state = _processor.get_full_state(frame)
    
    # Draw player
    if game_state.player is not None:
        player = game_state.player
        cv2.rectangle(debug_frame, (player.x, player.y), 
                     (player.x + player.width, player.y + player.height), 
                     (0, 255, 0), 2)
        cv2.circle(debug_frame, (player.center_x, player.center_y), 5, (0, 255, 0), -1)
        cv2.putText(debug_frame, f"Player: ({player.center_x}, {player.center_y})",
                   (player.x, player.y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        
        # Draw velocity indicator
        vel_end_y = int(player.center_y + player.velocity_y * 3)
        cv2.arrowedLine(debug_frame, (player.center_x, player.center_y),
                       (player.center_x, vel_end_y), (255, 255, 0), 2)
    
    # Draw obstacles (hands)
    if game_state.next_obstacle is not None:
        obs = game_state.next_obstacle
        # Draw gap region
        cv2.rectangle(debug_frame, (obs.x, obs.gap_top),
                     (obs.x + obs.width, obs.gap_bottom),
                     (255, 0, 0), 2)
        cv2.circle(debug_frame, (obs.x + obs.width // 2, obs.gap_center_y), 
                  5, (255, 0, 0), -1)
        cv2.putText(debug_frame, f"Gap: {obs.gap_center_y}",
                   (obs.x, obs.gap_top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Draw line to gap center
        if game_state.player is not None:
            cv2.line(debug_frame, 
                    (game_state.player.center_x, game_state.player.center_y),
                    (obs.x, obs.gap_center_y), (255, 255, 0), 1)
    
    # Draw second obstacle
    if game_state.second_obstacle is not None:
        obs = game_state.second_obstacle
        cv2.rectangle(debug_frame, (obs.x, obs.gap_top),
                     (obs.x + obs.width, obs.gap_bottom),
                     (255, 100, 100), 1)
    
    # Draw game over indicator
    if game_state.is_game_over:
        cv2.putText(debug_frame, "GAME OVER", (50, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
    
    # Draw frame info
    cv2.putText(debug_frame, f"Frame: {game_state.frame_number}", 
               (10, debug_frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    return debug_frame


if __name__ == '__main__':
    from . import capture
    
    print("=" * 60)
    print("Testing GameProcessor for Custom Flappy-style Game")
    print("=" * 60)
    
    # Get a test frame
    print("\n[1] Capturing test frame...")
    frame = capture.get_game_frame(processed=False, fps_limit=False)
    
    if frame is not None:
        print(f"    ✓ Frame captured: shape={frame.shape}")
        
        # Test player detection
        print("\n[2] Testing player detection...")
        player = _processor.detect_player(frame)
        if player:
            print(f"    ✓ Player detected at ({player.center_x}, {player.center_y})")
        else:
            print("    ✗ Player not detected")
        
        # Test obstacle detection
        print("\n[3] Testing obstacle detection...")
        obstacles = _processor.detect_obstacles(frame, player.center_x if player else 0)
        print(f"    Found {len(obstacles)} obstacles")
        for i, obs in enumerate(obstacles):
            print(f"    Obstacle {i+1}: x={obs.x}, gap_center={obs.gap_center_y}")
        
        # Test game state
        print("\n[4] Testing full game state...")
        state = get_game_state(frame)
        print(f"    State vector: {state}")
        
        # Test game over detection
        print("\n[5] Testing game over detection...")
        is_over = check_game_over(frame)
        print(f"    Game over: {is_over}")
        
        # Save debug frame
        print("\n[6] Saving debug visualization...")
        debug_frame = get_debug_frame(frame)
        if debug_frame is not None:
            cv2.imwrite('debug_frame.png', debug_frame)
            print("    ✓ Saved to debug_frame.png")
    else:
        print("    ✗ Failed to capture frame")
    
    print("\n" + "=" * 60)
    print("Processing tests completed!")
    print("=" * 60)