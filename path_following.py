import argparse
import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int64, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray

POSE_TOPIC     = '/zed/zed_node/pose'
SCAN_TOPIC     = '/scan'
STEERING_TOPIC = '/ps_steer'
THROTTLE_TOPIC = '/ps_throttle'
VIZ_TOPIC      = '/path_vector'
VIZ_FRAME      = 'map'

LOOKAHEAD_DISTANCE = 0.3
TARGET_THROTTLE    = 23.0
MINIMUM_THROTTLE   = 22.0

STEERING_KP      = 60.0
STEERING_KI      = 0.0
STEERING_KD      = 0.0
STEERING_CMD_MIN = -100.0
STEERING_CMD_MAX =  100.0

WAYPOINTS_X   = [0.0, 3.0, 3.0, 0.0, 0.0]
WAYPOINTS_Y   = [0.0, 0.0, 0.6, 0.6, 0.0]
NUM_WAYPOINTS = len(WAYPOINTS_X)
GOAL_TOLERANCE = 0.4

# Artificial Potential Field Tuning
W_ATTRACTIVE = 1.3         # Weight of the goal pull
W_REPULSIVE  = 1.5         # Weight of obstacle push (higher = wider berth)
OBSTACLE_THRESHOLD  = 1.0  # Ignore obstacles beyond this distance (meters)

# Camera obstacle integration
CAMERA_OBSTACLE_TOPIC = '/camera_obstacle'
CAMERA_CONF_MIN       = 0.15               # ignore detections below this confidence
CAMERA_HALF_FOV_RAD   = math.radians(30)   # approximate ZED horizontal half-FOV


def euler_from_quaternion(x, y, z, w):
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sinr, cosr), math.asin(sinp), math.atan2(siny, cosy)

def normalize_angle(a):
    while a >  math.pi: a -= 2.0 * math.pi
    while a < -math.pi: a += 2.0 * math.pi
    return a


class PIDController:
    def __init__(self, kp, ki, kd, out_min, out_max):
        self.kp = kp; self.ki = ki; self.kd = kd
        self.out_min = out_min; self.out_max = out_max
        self.integral = 0.0; self.prev_error = 0.0; self.prev_time = None

    def compute(self, error):
        now = time.monotonic()
        dt  = 0.05 if self.prev_time is None else max(now - self.prev_time, 0.001)
        self.integral  += error * dt
        output = -(self.kp * error + self.ki * self.integral +
                   self.kd * (error - self.prev_error) / dt)
        self.prev_error = error; self.prev_time = now
        return max(self.out_min, min(self.out_max, output))


class PathFollowingNode(Node):
    def __init__(self, loop: bool = False):
        super().__init__('path_following_node')
        self.loop_mode = loop
        self.pid = PIDController(STEERING_KP, STEERING_KI, STEERING_KD, STEERING_CMD_MIN, STEERING_CMD_MAX)

        self.x = 0.0; self.y = 0.0; self.yaw = 0.0
        self.pose_received = False
        self.wp_idx = 0
        self.reached_final = False
        self.scan = None
        # (dist_m, lateral_norm, confidence) from object_detection.py
        self._camera_obs: tuple[float, float, float] = (float('inf'), 0.0, 0.0)

        # State vectors for visualization
        self.v_att_global = (0.0, 0.0)
        self.v_rep_global = (0.0, 0.0)
        self.v_cam_global = (0.0, 0.0)
        self.v_tot_global = (0.0, 0.0)

        self.create_subscription(PoseStamped,      POSE_TOPIC,            self._pose_cb,       10)
        self.create_subscription(LaserScan,         SCAN_TOPIC,            self._scan_cb,       10)
        self.create_subscription(Float32MultiArray, CAMERA_OBSTACLE_TOPIC, self._camera_obs_cb, 10)

        self.steer_pub    = self.create_publisher(Int64, STEERING_TOPIC, 10)
        self.throttle_pub = self.create_publisher(Int64, THROTTLE_TOPIC, 10)
        self.viz_pub      = self.create_publisher(MarkerArray, VIZ_TOPIC, 10)

        self.create_timer(0.05, self.control_loop)
        self.get_logger().info('APF Path following node started (Continuous Avoidance Mode).')

    def _pose_cb(self, msg: PoseStamped):
        self.x = msg.pose.position.x
        self.y = msg.pose.position.y
        q = msg.pose.orientation
        _, _, self.yaw = euler_from_quaternion(q.x, q.y, q.z, q.w)
        self.pose_received = True

    def _scan_cb(self, msg: LaserScan):
        self.scan = msg

    def _camera_obs_cb(self, msg: Float32MultiArray) -> None:
        if len(msg.data) >= 3:
            self._camera_obs = (float(msg.data[0]), float(msg.data[1]), float(msg.data[2]))

    def _drive(self, throttle: float, steering: float):
        t = Int64(); t.data = int(max(0.0, min(throttle, 25.0)))
        s = Int64(); s.data = int(steering)
        self.throttle_pub.publish(t)
        self.steer_pub.publish(s)

    def _lookahead_target(self):
        """Finds the furthest waypoint within or just beyond the lookahead circle."""
        for i in range(self.wp_idx, NUM_WAYPOINTS):
            if math.hypot(WAYPOINTS_X[i] - self.x, WAYPOINTS_Y[i] - self.y) >= LOOKAHEAD_DISTANCE:
                return WAYPOINTS_X[i], WAYPOINTS_Y[i]
        return WAYPOINTS_X[-1], WAYPOINTS_Y[-1]


    def _local_to_global_vec(self, lx, ly):
        gx = lx * math.cos(self.yaw) - ly * math.sin(self.yaw)
        gy = lx * math.sin(self.yaw) + ly * math.cos(self.yaw)
        return gx, gy


    def _calculate_potential_field(self, tx, ty):
        """Calculates local attractive, repulsive, and total heading vectors."""
        
        # 1. Attractive Vector (Local Frame)
        angle_to_target = normalize_angle(math.atan2(ty - self.y, tx - self.x) - self.yaw)
        v_att_x = math.cos(angle_to_target) * W_ATTRACTIVE
        v_att_y = math.sin(angle_to_target) * W_ATTRACTIVE

        # 2. Repulsive Vector (Local Frame - LiDAR)
        v_rep_x = 0.0
        v_rep_y = 0.0
        rep_count = 0

        if self.scan is not None:
            for i, r in enumerate(self.scan.ranges):
                if math.isfinite(r) and 0.05 < r < OBSTACLE_THRESHOLD:
                    angle = self.scan.angle_min + i * self.scan.angle_increment
                    force = (OBSTACLE_THRESHOLD - r) / OBSTACLE_THRESHOLD
                    
                    v_rep_x -= force * math.cos(angle)
                    v_rep_y -= force * math.sin(angle)
                    rep_count += 1

        if rep_count > 0:
            v_rep_x = (v_rep_x / rep_count) * W_REPULSIVE
            v_rep_y = (v_rep_y / rep_count) * W_REPULSIVE

        # 2b. Repulsive Vector (Camera)
        v_cam_x = 0.0
        v_cam_y = 0.0
        cam_dist, cam_lat, cam_conf = self._camera_obs
        
        if cam_conf >= CAMERA_CONF_MIN and cam_dist < OBSTACLE_THRESHOLD:
            cam_angle = cam_lat * CAMERA_HALF_FOV_RAD
            cam_force = ((OBSTACLE_THRESHOLD - cam_dist) / OBSTACLE_THRESHOLD) * cam_conf
            
            v_cam_x = -cam_force * W_REPULSIVE * math.cos(cam_angle)
            v_cam_y = -cam_force * W_REPULSIVE * math.sin(cam_angle)

        # Combine Repulsive Forces
        v_tot_rep_x = v_rep_x + v_cam_x
        v_tot_rep_y = v_rep_y + v_cam_y

        # --- THE FIX: TANGENTIAL ESCAPE FORCE (VORTEX FIELD) ---
        # If the obstacle is dead center, the math generates ZERO sideways push.
        # We fix this by converting strong backward blocking forces into a sideways sweep.
        if v_tot_rep_x < -0.1:
            # Pick a side to sweep around. 
            # If the camera sees the bin is slightly to the left (cam_lat > 0), sweep right (-1.0).
            # Otherwise, use the LiDAR bias, or default to sweeping right.
            sweep_dir = -1.0 
            if cam_conf >= CAMERA_CONF_MIN and abs(cam_lat) > 0.02:
                sweep_dir = -1.0 if cam_lat > 0 else 1.0
            elif abs(v_tot_rep_y) > 0.05:
                sweep_dir = 1.0 if v_tot_rep_y > 0 else -1.0
            
            # Inject a massive perpendicular force proportional to how blocked the car is
            v_tot_rep_y += sweep_dir * abs(v_tot_rep_x) * 3.5

        # 3. Total Resultant Vector
        v_tot_x = v_att_x + v_tot_rep_x
        v_tot_y = v_att_y + v_tot_rep_y

        # --- FORWARD PROGRESS CLAMP ---
        # Ensure the car always tries to inch forward so it doesn't stall steering in place
        if v_tot_x < 0.3:
            v_tot_x = 0.3

        # Save global vectors for Foxglove visualization
        self.v_att_global = self._local_to_global_vec(v_att_x, v_att_y)
        self.v_rep_global = self._local_to_global_vec(v_tot_rep_x, v_tot_rep_y)
        self.v_tot_global = self._local_to_global_vec(v_tot_x, v_tot_y)

        desired_heading_err = math.atan2(v_tot_y, v_tot_x)
        return desired_heading_err

    def _publish_vector_viz(self):
        """Publishes all visual elements (car, route, waypoints, APF vectors) to Foxglove."""
        markers = MarkerArray()
        now = self.get_clock().now().to_msg()

        def create_arrow(m_id, name, color, vec):
            m = Marker()
            m.header.frame_id = VIZ_FRAME; m.header.stamp = now
            m.ns = name; m.id = m_id
            m.type = Marker.ARROW; m.action = Marker.ADD
            m.scale.x = 0.05; m.scale.y = 0.1; m.scale.z = 0.1
            m.color.r, m.color.g, m.color.b, m.color.a = color
            p1 = Point(); p1.x = float(self.x); p1.y = float(self.y); p1.z = 0.2
            p2 = Point(); p2.x = float(self.x + vec[0]); p2.y = float(self.y + vec[1]); p2.z = 0.2
            m.points = [p1, p2]
            return m

        # 1. APF Vectors (Consolidated for cleaner view)
        markers.markers.append(create_arrow(0, 'attractive_vec', (0.0, 0.5, 1.0, 1.0), self.v_att_global))
        markers.markers.append(create_arrow(1, 'repulsive_vec', (1.0, 0.0, 0.0, 1.0), self.v_rep_global))
        markers.markers.append(create_arrow(2, 'resultant_vec', (0.0, 1.0, 0.0, 1.0), self.v_tot_global))

        # 2. Waypoint Line Strip (Cyan Path)
        route_m = Marker()
        route_m.header.frame_id = VIZ_FRAME; route_m.header.stamp = now
        route_m.ns = 'full_route'; route_m.id = 0
        route_m.type = Marker.LINE_STRIP; route_m.action = Marker.ADD
        route_m.scale.x = 0.03
        route_m.color.r = 0.0; route_m.color.g = 1.0; route_m.color.b = 1.0; route_m.color.a = 0.5
        for i in range(NUM_WAYPOINTS):
            p = Point(); p.x = float(WAYPOINTS_X[i]); p.y = float(WAYPOINTS_Y[i]); p.z = 0.01
            route_m.points.append(p)
        if self.loop_mode:
            p = Point(); p.x = float(WAYPOINTS_X[0]); p.y = float(WAYPOINTS_Y[0]); p.z = 0.01
            route_m.points.append(p)
        markers.markers.append(route_m)

        # 3. Waypoint Spheres
        for i in range(NUM_WAYPOINTS):
            wp_m = Marker()
            wp_m.header.frame_id = VIZ_FRAME; wp_m.header.stamp = now
            wp_m.ns = 'waypoints'; wp_m.id = i
            wp_m.type = Marker.SPHERE; wp_m.action = Marker.ADD
            wp_m.pose.position.x = float(WAYPOINTS_X[i])
            wp_m.pose.position.y = float(WAYPOINTS_Y[i])
            wp_m.pose.position.z = 0.05
            wp_m.scale.x = 0.15; wp_m.scale.y = 0.15; wp_m.scale.z = 0.15
            
            # Active waypoint is yellow, others are dim gray
            if i == self.wp_idx:
                wp_m.color.r = 1.0; wp_m.color.g = 1.0; wp_m.color.b = 0.0; wp_m.color.a = 1.0 
            else:
                wp_m.color.r = 0.4; wp_m.color.g = 0.4; wp_m.color.b = 0.4; wp_m.color.a = 0.7
            markers.markers.append(wp_m)

        # 4. Car Position & Heading (Thick White Arrow)
        car_m = Marker()
        car_m.header.frame_id = VIZ_FRAME; car_m.header.stamp = now
        car_m.ns = 'car_pose'; car_m.id = 0
        car_m.type = Marker.ARROW; car_m.action = Marker.ADD
        car_m.scale.x = 0.4; car_m.scale.y = 0.15; car_m.scale.z = 0.15
        car_m.color.r = 1.0; car_m.color.g = 1.0; car_m.color.b = 1.0; car_m.color.a = 1.0
        
        # Position base of arrow at car location
        car_m.pose.position.x = float(self.x)
        car_m.pose.position.y = float(self.y)
        car_m.pose.position.z = 0.10
        
        car_m.pose.orientation.w = float(math.cos(self.yaw / 2.0))
        car_m.pose.orientation.x = 0.0
        car_m.pose.orientation.y = 0.0
        car_m.pose.orientation.z = float(math.sin(self.yaw / 2.0))
        markers.markers.append(car_m)

        self.viz_pub.publish(markers)


    def control_loop(self):
        if not self.pose_received or self.reached_final:
            return

        wp_x, wp_y = WAYPOINTS_X[self.wp_idx], WAYPOINTS_Y[self.wp_idx]
        
        # Check if current waypoint is reached
        if math.hypot(wp_x - self.x, wp_y - self.y) < GOAL_TOLERANCE:
            if self.wp_idx == NUM_WAYPOINTS - 1:
                if self.loop_mode:
                    self.wp_idx = 0
                else:
                    self.reached_final = True
                    self._drive(0.0, 0.0)
                    self.get_logger().info('Final waypoint reached. Shutting down.')
                    rclpy.shutdown()
                return
            self.wp_idx += 1

        tx, ty = self._lookahead_target()
        
        # Calculate APF Vectors
        desired_err = self._calculate_potential_field(tx, ty)
        self._publish_vector_viz()

        # Throttle scaling based on repulsive force magnitude (slows down if cramped)
        rep_magnitude = math.hypot(self.v_rep_global[0], self.v_rep_global[1])
        throttle_scale = max(0.4, 1.0 - (rep_magnitude / W_REPULSIVE))
        
        # Calculate scaled throttle, then clamp to MINIMUM_THROTTLE
        scaled_throttle = TARGET_THROTTLE * throttle_scale
        throttle = max(MINIMUM_THROTTLE, scaled_throttle)

        steering_cmd = self.pid.compute(desired_err)
        self._drive(throttle, steering_cmd)


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--loop', action='store_true', help='Restart from wp 0')
    parsed, ros_args = parser.parse_known_args(args)

    rclpy.init(args=ros_args)
    node = PathFollowingNode(loop=parsed.loop)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._drive(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()