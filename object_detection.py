"""Camera-based obstacle detection node for ROS 2.

Publishes /camera_obstacle (Float32MultiArray: [dist_m, lateral_norm, confidence])
  dist_m       — estimated distance to nearest obstacle [m], inf when none
  lateral_norm — normalised lateral position [-1 = full right, +1 = full left]
  confidence   — detection confidence [0, 1]
"""

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge
import cv2
import numpy as np


IMAGE_TOPIC    = '/zed/zed_node/left/color/rect/image'
OBSTACLE_TOPIC = '/camera_obstacle'

# ROI: fraction of image height where floor-level obstacles appear
ROI_TOP    = 0.30
ROI_BOTTOM = 0.88

# Minimum contour area (px²) — filters sensor noise and distant specks
MIN_CONTOUR_AREA = 600

# Pin-hole distance model: dist = FOCAL_PX * REAL_HEIGHT / pixel_height
# Calibrate FOCAL_PX for your lens + resolution (ZED 720p ≈ 700 px)
FOCAL_PX            = 700.0
OBSTACLE_REAL_H_M   = 0.25   # expected real obstacle height [m]

# HSV ranges for obstacle colors; red wraps around 0/180 so it needs two entries
_COLOR_RANGES = [
    (np.array([0,   120,  60], np.uint8), np.array([10,  255, 255], np.uint8)),  # red low
    (np.array([165, 120,  60], np.uint8), np.array([180, 255, 255], np.uint8)),  # red high
    (np.array([100, 100,  50], np.uint8), np.array([130, 255, 255], np.uint8)),  # blue
    (np.array([10,  150,  80], np.uint8), np.array([25,  255, 255], np.uint8)),  # orange
]

# Morphological structuring element shared across frames
_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


class CameraObstacleDetector(Node):
    """Detect coloured obstacles from the ZED camera and publish range + bearing."""

    def __init__(self) -> None:
        super().__init__('camera_obstacle_detector')

        # BEST_EFFORT + depth-1 matches ZED driver QoS and drops stale frames
        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._bridge: CvBridge    = CvBridge()
        self._frame: np.ndarray | None = None

        self.create_subscription(Image, IMAGE_TOPIC, self._image_cb, sensor_qos)
        self._pub = self.create_publisher(Float32MultiArray, OBSTACLE_TOPIC, 10)

        self.create_timer(0.05, self._process)  # 20 Hz
        self.get_logger().info('Camera obstacle detector ready.')

    # ------------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------------

    def _image_cb(self, msg: Image) -> None:
        # imgmsg_to_cv2 allocates a new array each call; the old one is GC'd
        self._frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    # ------------------------------------------------------------------
    # Detection pipeline (called at 20 Hz)
    # ------------------------------------------------------------------

    def _process(self) -> None:
        if self._frame is None:
            return

        frame = self._frame   # capture reference; callback may replace but not mutate
        h, w  = frame.shape[:2]

        # Crop to ROI containing floor-level obstacles
        y1  = int(h * ROI_TOP)
        y2  = int(h * ROI_BOTTOM)
        roi = frame[y1:y2]

        hsv  = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = _build_color_mask(hsv)

        best = _largest_contour(mask)
        if best is None:
            self._publish(float('inf'), 0.0, 0.0)
            return

        bx, by, bw, bh = cv2.boundingRect(best)
        area = float(cv2.contourArea(best))

        cx   = bx + bw / 2.0
        dist = (FOCAL_PX * OBSTACLE_REAL_H_M / bh) if bh > 0 else float('inf')

        # +1 = obstacle is on the left side of frame, -1 = right
        lateral = (w / 2.0 - cx) / (w / 2.0)

        # Confidence grows with contour-area fraction of ROI
        roi_area  = float(w * (y2 - y1))
        confidence = min(1.0, math.sqrt(area / (roi_area * 0.04)))

        self._publish(dist, lateral, confidence)
        self.get_logger().debug(
            f'Obstacle  dist={dist:.2f} m  lat={lateral:+.2f}  conf={confidence:.2f}'
        )

    def _publish(self, dist: float, lateral: float, conf: float) -> None:
        msg = Float32MultiArray()
        msg.data = [dist, lateral, conf]
        self._pub.publish(msg)


# ------------------------------------------------------------------
# Pure functions — no Node state, easy to unit-test
# ------------------------------------------------------------------

def _build_color_mask(hsv: np.ndarray) -> np.ndarray:
    """Union of all obstacle color masks, morphologically cleaned."""
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in _COLOR_RANGES:
        mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  _MORPH_KERNEL)
    return mask


def _largest_contour(mask: np.ndarray):
    """Return the largest contour above MIN_CONTOUR_AREA, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]
    return max(valid, key=cv2.contourArea) if valid else None


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraObstacleDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
