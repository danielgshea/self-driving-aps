"""Camera-based obstacle detection node for ROS 2.

Publishes:
  /camera_obstacle (Float32MultiArray): [dist_m, lateral_norm, confidence]
  /camera_obstacle/annotated (Image): Foxglove-ready visual debug stream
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
import message_filters

COLOR_TOPIC = '/zed/zed_node/left/color/rect/image'
DEPTH_TOPIC = '/zed/zed_node/depth/depth_registered'
OBSTACLE_TOPIC = '/camera_obstacle'
ANNOTATED_TOPIC = '/camera_obstacle/annotated'

# Minimum contour area (px²)
MIN_CONTOUR_AREA = 800

# HSV ranges for obstacle colors
_COLOR_RANGES = [
    (np.array([0,   120,  60], np.uint8), np.array([10,  255, 255], np.uint8)),  # red low
    (np.array([165, 120,  60], np.uint8), np.array([180, 255, 255], np.uint8)),  # red high
    (np.array([100, 100,  50], np.uint8), np.array([130, 255, 255], np.uint8)),  # blue
    (np.array([10,  150,  80], np.uint8), np.array([25,  255, 255], np.uint8)),  # orange
]

_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))


class CameraObstacleDetector(Node):
    def __init__(self) -> None:
        super().__init__('camera_obstacle_detector')

        sensor_qos = QoSProfile(
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self._bridge = CvBridge()

        # Synchronize RGB and Depth topics
        self.color_sub = message_filters.Subscriber(self, Image, COLOR_TOPIC, qos_profile=sensor_qos)
        self.depth_sub = message_filters.Subscriber(self, Image, DEPTH_TOPIC, qos_profile=sensor_qos)
        
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.color_sub, self.depth_sub], queue_size=5, slop=0.05
        )
        self.ts.registerCallback(self._sync_cb)

        self.data_pub = self.create_publisher(Float32MultiArray, OBSTACLE_TOPIC, 10)
        self.viz_pub  = self.create_publisher(Image, ANNOTATED_TOPIC, 10)

        self.get_logger().info('ZED Depth-Fused Obstacle Detector ready.')

    def _sync_cb(self, color_msg: Image, depth_msg: Image) -> None:
        """Processes synchronized color and depth frames."""
        try:
            color_frame = self._bridge.imgmsg_to_cv2(color_msg, desired_encoding='bgr8')
            # Depth maps from ZED are typically 32-bit floats in meters
            depth_frame = self._bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
        except Exception as e:
            self.get_logger().error(f"CV Bridge Error: {e}")
            return

        h, w = color_frame.shape[:2]

        # 1. Create Exclusion Mask (Ignore sky and the car's hood)
        # Define the polygon of the area we actually care about (the drivable floor)
        floor_poly = np.array([
            [0, int(h * 0.40)],           # Top left
            [w, int(h * 0.40)],           # Top right
            [w, int(h * 0.85)],           # Bottom right (above hood)
            [int(w * 0.75), h],           # Hood right slant
            [int(w * 0.25), h],           # Hood left slant
            [0, int(h * 0.85)]            # Bottom left (above hood)
        ], np.int32)

        # 2. Apply Color Mask
        hsv = cv2.cvtColor(color_frame, cv2.COLOR_BGR2HSV)
        color_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in _COLOR_RANGES:
            color_mask = cv2.bitwise_or(color_mask, cv2.inRange(hsv, lower, upper))
        
        # Clean the mask
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, _MORPH_KERNEL)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN,  _MORPH_KERNEL)

        # Mask out anything outside our defined floor polygon
        roi_mask = np.zeros_like(color_mask)
        cv2.fillPoly(roi_mask, [floor_poly], 255)
        final_mask = cv2.bitwise_and(color_mask, roi_mask)

        # 3. Find Contours
        contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        valid_contours = [c for c in contours if cv2.contourArea(c) >= MIN_CONTOUR_AREA]

        dist, lateral, confidence = float('inf'), 0.0, 0.0

        if valid_contours:
            best = max(valid_contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(best)
            area = float(cv2.contourArea(best))

            cx = int(bx + bw / 2.0)
            cy = int(by + bh / 2.0)

            # 4. Extract Depth (Take median of a 5x5 patch to avoid NaN holes)
            patch_size = 5
            x_min, x_max = max(0, cx - patch_size), min(w, cx + patch_size)
            y_min, y_max = max(0, cy - patch_size), min(h, cy + patch_size)
            
            depth_patch = depth_frame[y_min:y_max, x_min:x_max]
            valid_depths = depth_patch[np.isfinite(depth_patch) & (depth_patch > 0)]
            
            if len(valid_depths) > 0:
                dist = float(np.median(valid_depths))
            
            lateral = (w / 2.0 - cx) / (w / 2.0)
            roi_area = cv2.contourArea(floor_poly)
            confidence = min(1.0, math.sqrt(area / (roi_area * 0.08)))

            # --- Visual Annotations ---
            # Draw Bounding Box and Centroid
            cv2.rectangle(color_frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            cv2.circle(color_frame, (cx, cy), 5, (0, 0, 255), -1)
            
            # Write Data onto image
            label = f"Dist: {dist:.2f}m | Conf: {confidence:.2f}"
            cv2.putText(color_frame, label, (bx, by - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw the exclusion polygon outline for debugging
        cv2.polylines(color_frame, [floor_poly], isClosed=True, color=(255, 0, 255), thickness=2)

        # Publish Data
        data_msg = Float32MultiArray()
        data_msg.data = [dist, lateral, confidence]
        self.data_pub.publish(data_msg)

        # Publish Annotated Image for Foxglove
        viz_msg = self._bridge.cv2_to_imgmsg(color_frame, encoding='bgr8')
        self.viz_pub.publish(viz_msg)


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