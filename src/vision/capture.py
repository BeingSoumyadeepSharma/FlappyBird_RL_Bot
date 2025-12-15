"""
Enhanced Screen Capture Module for Flappy Bird RL Bot.

Features:
- High-performance screen capture using MSS
- Frame stacking for temporal information
- Thread-safe singleton pattern
- Automatic frame preprocessing for RL
- Performance monitoring and FPS limiting
"""

import mss
import numpy as np
import cv2
import json
import os
import time
from threading import Lock
from typing import Optional, Tuple, List
from collections import deque
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load configuration once with proper path resolution
config_path = os.path.join(os.path.dirname(__file__), '../../config.json')
with open(config_path, 'r') as f:
    config = json.load(f)

# Define the monitor area based on config
MONITOR_AREA = config['game_area']
FRAME_STACK_SIZE = config['rl_params'].get('frame_stack', 4)


class FrameBuffer:
    """Circular buffer for frame stacking with efficient memory management."""
    
    def __init__(self, size: int = 4, frame_shape: Tuple[int, int] = (84, 84)):
        self.size = size
        self.frame_shape = frame_shape
        self.buffer = deque(maxlen=size)
        self._initialized = False
    
    def add(self, frame: np.ndarray) -> None:
        """Add a frame to the buffer."""
        self.buffer.append(frame)
        if len(self.buffer) == self.size:
            self._initialized = True
    
    def get_stacked(self) -> Optional[np.ndarray]:
        """Get stacked frames as a single array (channels = stack size)."""
        if not self._initialized:
            return None
        return np.stack(list(self.buffer), axis=0)
    
    def reset(self, initial_frame: np.ndarray) -> None:
        """Reset buffer with copies of the initial frame."""
        self.buffer.clear()
        for _ in range(self.size):
            self.buffer.append(initial_frame.copy())
        self._initialized = True
    
    @property
    def is_ready(self) -> bool:
        return self._initialized


class PerformanceMonitor:
    """Monitor capture performance metrics."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.capture_times = deque(maxlen=window_size)
        self.process_times = deque(maxlen=window_size)
        self._last_report_time = time.time()
        self._frame_count = 0
    
    def record_capture(self, duration: float) -> None:
        self.capture_times.append(duration)
        self._frame_count += 1
    
    def record_process(self, duration: float) -> None:
        self.process_times.append(duration)
    
    def get_stats(self) -> dict:
        """Get performance statistics."""
        current_time = time.time()
        elapsed = current_time - self._last_report_time
        
        stats = {
            'avg_capture_ms': np.mean(self.capture_times) * 1000 if self.capture_times else 0,
            'avg_process_ms': np.mean(self.process_times) * 1000 if self.process_times else 0,
            'fps': self._frame_count / elapsed if elapsed > 0 else 0,
            'frame_count': self._frame_count
        }
        
        return stats
    
    def reset(self) -> None:
        self._last_report_time = time.time()
        self._frame_count = 0


class GameCapture:
    """
    Enhanced game frame capture class with performance optimizations.
    
    Features:
    - Thread-safe capture with locking
    - Frame stacking for temporal information
    - Automatic preprocessing for RL
    - Performance monitoring
    - FPS limiting to reduce CPU usage
    """
    
    def __init__(self, target_size: Tuple[int, int] = (84, 84), fps_target: int = 60):
        """
        Initialize the capture instance.
        
        Args:
            target_size: Output frame size for RL (width, height)
            fps_target: Target FPS for capture limiting
        """
        self.sct = None
        self._lock = Lock()
        self.last_frame = None
        self.last_raw_frame = None
        self.last_capture_time = 0
        
        # Configuration
        self.target_size = target_size
        self.fps_target = fps_target
        self.frame_interval = 1.0 / fps_target
        
        # Frame buffer for stacking
        self.frame_buffer = FrameBuffer(size=FRAME_STACK_SIZE, frame_shape=target_size)
        
        # Performance monitoring
        self.perf_monitor = PerformanceMonitor()
        
        # Pre-calculate monitor area dict for MSS
        self.monitor_dict = {
            'top': MONITOR_AREA['top'],
            'left': MONITOR_AREA['left'],
            'width': MONITOR_AREA['width'],
            'height': MONITOR_AREA['height']
        }
        
        logger.info(f"GameCapture initialized - Area: {self.monitor_dict}, Target: {target_size}, FPS: {fps_target}")
    
    def __enter__(self):
        """Context manager entry."""
        self.sct = mss.mss()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
    
    def close(self) -> None:
        """Clean up resources."""
        if self.sct:
            self.sct.close()
            self.sct = None
    
    def _ensure_sct(self) -> None:
        """Ensure MSS instance is available."""
        if self.sct is None:
            self.sct = mss.mss()
    
    def get_raw_frame(self) -> Optional[np.ndarray]:
        """
        Capture the raw game area.
        
        Returns:
            np.ndarray: Raw BGR frame or None if capture fails
        """
        start_time = time.perf_counter()
        
        try:
            self._ensure_sct()
            
            # Capture the screen region
            sct_img = self.sct.grab(self.monitor_dict)
            
            # Convert to numpy array (BGRA format from MSS)
            frame = np.array(sct_img, dtype=np.uint8)
            
            # Remove alpha channel (BGRA -> BGR)
            frame = frame[:, :, :3]
            
            # Store raw frame
            self.last_raw_frame = frame
            
            # Record performance
            self.perf_monitor.record_capture(time.perf_counter() - start_time)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error capturing raw frame: {e}")
            return self.last_raw_frame  # Return last valid frame
    
    def get_processed_frame(self, grayscale: bool = True, 
                            resize: bool = True, 
                            normalize: bool = True) -> Optional[np.ndarray]:
        """
        Capture and preprocess frame for RL consumption.
        
        Args:
            grayscale: Convert to grayscale
            resize: Resize to target size
            normalize: Normalize pixel values to [0, 1]
            
        Returns:
            np.ndarray: Processed frame or None if capture fails
        """
        frame = self.get_raw_frame()
        if frame is None:
            return None
        
        start_time = time.perf_counter()
        
        try:
            # Convert BGR to grayscale
            if grayscale:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize for consistent input size
            if resize:
                frame = cv2.resize(frame, self.target_size, interpolation=cv2.INTER_AREA)
            
            # Normalize pixel values
            if normalize:
                frame = frame.astype(np.float32) / 255.0
            
            self.last_frame = frame
            
            # Record performance
            self.perf_monitor.record_process(time.perf_counter() - start_time)
            
            return frame
            
        except Exception as e:
            logger.error(f"Error processing frame: {e}")
            return self.last_frame
    
    def get_frame_with_fps_limit(self, process: bool = True) -> Optional[np.ndarray]:
        """
        Capture frame with FPS limiting to prevent excessive CPU usage.
        
        Args:
            process: Whether to apply preprocessing
            
        Returns:
            np.ndarray: Captured frame or last valid frame if rate limited
        """
        current_time = time.time()
        
        with self._lock:
            # Check if enough time has passed since last capture
            time_since_last = current_time - self.last_capture_time
            if time_since_last < self.frame_interval:
                return self.last_frame if process else self.last_raw_frame
            
            # Capture new frame
            if process:
                frame = self.get_processed_frame()
            else:
                frame = self.get_raw_frame()
            
            self.last_capture_time = current_time
            return frame
    
    def get_stacked_frames(self, new_frame: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """
        Get stacked frames for temporal information.
        
        Args:
            new_frame: Optional new frame to add to stack. If None, captures one.
            
        Returns:
            np.ndarray: Stacked frames with shape (stack_size, height, width)
        """
        if new_frame is None:
            new_frame = self.get_processed_frame()
        
        if new_frame is None:
            return None
        
        self.frame_buffer.add(new_frame)
        return self.frame_buffer.get_stacked()
    
    def reset_frame_buffer(self) -> Optional[np.ndarray]:
        """
        Reset frame buffer with current frame (for episode start).
        
        Returns:
            np.ndarray: Initial stacked frames
        """
        frame = self.get_processed_frame()
        if frame is None:
            return None
        
        self.frame_buffer.reset(frame)
        return self.frame_buffer.get_stacked()
    
    def capture_sequence(self, num_frames: int = 4, 
                        interval: float = 0.016) -> List[np.ndarray]:
        """
        Capture a sequence of frames for analysis.
        
        Args:
            num_frames: Number of frames to capture
            interval: Time interval between captures
            
        Returns:
            list: List of captured frames
        """
        frames = []
        
        for i in range(num_frames):
            frame = self.get_processed_frame()
            if frame is not None:
                frames.append(frame)
            
            if i < num_frames - 1:
                time.sleep(interval)
        
        return frames
    
    def get_roi(self, frame: np.ndarray, 
                roi_coords: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Extract a region of interest from a frame.
        
        Args:
            frame: Input frame
            roi_coords: (x, y, width, height) of the ROI
            
        Returns:
            np.ndarray: ROI or None if invalid
        """
        try:
            x, y, w, h = roi_coords
            h_frame, w_frame = frame.shape[:2]
            
            if x + w <= w_frame and y + h <= h_frame and x >= 0 and y >= 0:
                return frame[y:y+h, x:x+w].copy()
            else:
                logger.warning(f"ROI {roi_coords} exceeds frame dimensions {frame.shape}")
                return None
        except Exception as e:
            logger.error(f"Error extracting ROI: {e}")
            return None
    
    def get_performance_stats(self) -> dict:
        """Get capture performance statistics."""
        return self.perf_monitor.get_stats()


# Global capture instance (singleton pattern)
_capture_instance: Optional[GameCapture] = None
_capture_lock = Lock()


def get_capture_instance() -> GameCapture:
    """Get or create the global capture instance."""
    global _capture_instance
    
    with _capture_lock:
        if _capture_instance is None:
            _capture_instance = GameCapture()
            _capture_instance.__enter__()
    
    return _capture_instance


def get_game_frame(processed: bool = True, fps_limit: bool = True) -> Optional[np.ndarray]:
    """
    Convenient function to get a game frame.
    
    Args:
        processed: Whether to apply preprocessing
        fps_limit: Whether to apply FPS limiting
        
    Returns:
        np.ndarray: Game frame or None if capture fails
    """
    capture = get_capture_instance()
    
    if fps_limit:
        return capture.get_frame_with_fps_limit(process=processed)
    elif processed:
        return capture.get_processed_frame()
    else:
        return capture.get_raw_frame()


def get_stacked_frames() -> Optional[np.ndarray]:
    """Get stacked frames from the global capture instance."""
    capture = get_capture_instance()
    return capture.get_stacked_frames()


def reset_capture() -> Optional[np.ndarray]:
    """Reset the frame buffer and return initial stacked frames."""
    capture = get_capture_instance()
    return capture.reset_frame_buffer()


def cleanup_capture() -> None:
    """Clean up the global capture instance."""
    global _capture_instance
    
    with _capture_lock:
        if _capture_instance is not None:
            _capture_instance.__exit__(None, None, None)
            _capture_instance = None


if __name__ == '__main__':
    print("=" * 60)
    print("Testing Enhanced GameCapture Module")
    print("=" * 60)
    
    with GameCapture() as capture:
        # Test raw frame capture
        print("\n[1] Testing raw frame capture...")
        raw_frame = capture.get_raw_frame()
        if raw_frame is not None:
            print(f"    ✓ Raw frame: shape={raw_frame.shape}, dtype={raw_frame.dtype}")
        else:
            print("    ✗ Failed to capture raw frame")
        
        # Test processed frame capture
        print("\n[2] Testing processed frame capture...")
        proc_frame = capture.get_processed_frame()
        if proc_frame is not None:
            print(f"    ✓ Processed frame: shape={proc_frame.shape}, dtype={proc_frame.dtype}")
            print(f"    Value range: [{proc_frame.min():.3f}, {proc_frame.max():.3f}]")
        else:
            print("    ✗ Failed to capture processed frame")
        
        # Test frame stacking
        print("\n[3] Testing frame stacking...")
        stacked = capture.reset_frame_buffer()
        if stacked is not None:
            print(f"    ✓ Stacked frames: shape={stacked.shape}")
        else:
            print("    ✗ Failed to create stacked frames")
        
        # Test FPS limiting
        print("\n[4] Testing FPS limiting (30 frames)...")
        start_time = time.time()
        frame_count = 0
        for i in range(30):
            frame = capture.get_frame_with_fps_limit()
            if frame is not None:
                frame_count += 1
        elapsed = time.time() - start_time
        print(f"    ✓ Captured {frame_count} frames in {elapsed:.3f}s")
        print(f"    Effective FPS: {frame_count/elapsed:.1f}")
        
        # Performance stats
        print("\n[5] Performance Statistics:")
        stats = capture.get_performance_stats()
        print(f"    Avg capture time: {stats['avg_capture_ms']:.2f}ms")
        print(f"    Avg process time: {stats['avg_process_ms']:.2f}ms")
        print(f"    Overall FPS: {stats['fps']:.1f}")
    
    # Test convenient functions
    print("\n[6] Testing convenient functions...")
    frame = get_game_frame()
    if frame is not None:
        print(f"    ✓ get_game_frame(): shape={frame.shape}")
    
    cleanup_capture()
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)