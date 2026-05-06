""" 
This node is responsible for running the MCL algorithm and publishing the results. 
It subscribes to the laser scan and odometry topics, and publishes the estimated pose of the robot
overlayed on the pre-loaded map.
"""
# Python imports
import numpy as np
import math
import cv2
import os

# ROS2 imports
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ament_index_python.packages import get_package_share_directory


def yaw_from_quaternion(q) -> float:
    """Extracts yaw angle from a ROS2 quaternion."""
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def get_free_pixels(map_img: np.ndarray, initial_theta: float = 0.0, free_threshold: int = 200) -> list[tuple[float, float, float]]:
    """
    Returns all free pixel coordinates as (row, col, theta) floats.
    All particles start with the same initial heading.
    """
    rows, cols = np.where(map_img >= free_threshold)
    return [(float(r), float(c), initial_theta) for r, c in zip(rows, cols)]


def laser_scan_to_image(scan, meters_per_pixel: float) -> np.ndarray:
    """
    Converts a ROS2 LaserScan message to a grayscale occupancy image.
    Robot is at the center. White = free/unknown, Black = hit point.
    The scan is in the robot's local frame — rotation is applied per-particle in filter_particles.
    """
    half_size = int(np.ceil(scan.range_max / meters_per_pixel))
    size = 2 * half_size + 1

    image = np.ones((size, size), dtype=np.uint8) * 255

    cx, cy = half_size, half_size

    angles = np.arange(
        scan.angle_min,
        scan.angle_max + scan.angle_increment,
        scan.angle_increment
    )
    ranges = np.array(scan.ranges)

    for angle, r in zip(angles, ranges):
        if not (scan.range_min <= r <= scan.range_max):
            continue
        
        x = r * np.cos(angle)
        y = r * np.sin(angle)

        py = cy - int(round(x / meters_per_pixel))  # row
        px = cx - int(round(y / meters_per_pixel))  # col

        if 0 <= px < size and 0 <= py < size:
            image[py, px] = 0

    return image


def rotate_scan_image(scan_image: np.ndarray, theta: float) -> np.ndarray:
    """
    Rotates the scan image by theta radians around its center.
    theta is the particle's heading in the map frame.
    Converts from ROS (CCW positive) to image (CW positive) convention.
    """
    h, w = scan_image.shape
    cx, cy = w // 2, h // 2

    # Negate theta: ROS CCW → image CW
    angle_deg = math.degrees(theta)

    M = cv2.getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    rotated = cv2.warpAffine(scan_image, M, (w, h),
                             flags=cv2.INTER_NEAREST,
                             borderValue=255)  # fill with white (unknown)
    return rotated


def motion_update(
    particles: list[tuple[float, float, float]],
    current_odom,
    last_odom,
    meters_per_pixel: float
) -> list[tuple[float, float, float]]:
    """
    Moves all particles according to the odometry delta between two timesteps.
    Applies both translation and rotation.
    ROS convention: x forward, y left → image: col = x, row = -y
    """
    x_curr = current_odom.pose.pose.position.x
    y_curr = current_odom.pose.pose.position.y
    x_last = last_odom.pose.pose.position.x
    y_last = last_odom.pose.pose.position.y

    yaw_curr = yaw_from_quaternion(current_odom.pose.pose.orientation)
    yaw_last = yaw_from_quaternion(last_odom.pose.pose.orientation)

    dx = x_curr - x_last
    dy = y_curr - y_last
    dtheta = yaw_curr - yaw_last

    # Wrap dtheta to [-pi, pi] to avoid jumps at +/-pi boundary
    dtheta = math.atan2(math.sin(dtheta), math.cos(dtheta))

    d_row = -dx / meters_per_pixel   # x → up
    d_col =  -dy / meters_per_pixel   # y → right

    print(f"[odom] x={x_curr:.3f}, y={y_curr:.3f}, theta={yaw_curr:.3f}")
    print(f"[odom] dx={dx:.3f}, dy={dy:.3f}, dtheta={dtheta:.3f}")
    print(f"[odom] d_row={d_row:.3f}, d_col={d_col:.3f}")
    print(f"[particles] count={len(particles)}, sample={particles[0]}")

    updated = []
    for (row, col, theta) in particles:
        new_theta = theta + dtheta
        new_theta = math.atan2(math.sin(new_theta), math.cos(new_theta))

        dx_world = dx * math.cos(theta) - dy * math.sin(theta)
        dy_world = dx * math.sin(theta) + dy * math.cos(theta)

        d_row = -dx_world / meters_per_pixel
        d_col = -dy_world / meters_per_pixel

        updated.append((row + d_row, col + d_col, new_theta))
    
    return updated


def filter_particles(
    map_image: np.ndarray,
    particles: list[tuple[float, float, float]],
    scan_image: np.ndarray,
    best_score_multiplier: float = 3.5,
) -> list[tuple[float, float, float]]:
    """
    Scores each particle by rotating the scan image to match the particle's heading,
    then comparing hit points against the map using SAD.
    Keeps all particles within best_score_multiplier * best_score.
    """
    map_h, map_w = map_image.shape
    scan_h, scan_w = scan_image.shape
    scan_cy, scan_cx = scan_h // 2, scan_w // 2

    # Dilate map walls for tolerance
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    map_dilated = cv2.dilate(255 - map_image, kernel)
    map_dilated = 255 - map_dilated

    scores = []

    for (row, col, theta) in particles:
        r, c = int(round(row)), int(round(col))

        # Rotate scan image to match this particle's heading
        rotated_scan = rotate_scan_image(scan_image, theta)

        map_r1 = r - scan_cy
        map_r2 = r + (scan_h - scan_cy)
        map_c1 = c - scan_cx
        map_c2 = c + (scan_w - scan_cx)

        clip_r1 = max(0, map_r1)
        clip_r2 = min(map_h, map_r2)
        clip_c1 = max(0, map_c1)
        clip_c2 = min(map_w, map_c2)

        if clip_r1 >= clip_r2 or clip_c1 >= clip_c2:
            scores.append(np.inf)
            continue

        scan_r1 = clip_r1 - map_r1
        scan_r2 = scan_r1 + (clip_r2 - clip_r1)
        scan_c1 = clip_c1 - map_c1
        scan_c2 = scan_c1 + (clip_c2 - clip_c1)

        map_patch  = map_dilated[clip_r1:clip_r2, clip_c1:clip_c2].astype(np.int16)
        scan_patch = rotated_scan[scan_r1:scan_r2, scan_c1:scan_c2].astype(np.int16)

        hit_mask = scan_patch < 128
        if hit_mask.sum() == 0:
            scores.append(np.inf)
            continue

        sad = np.sum(np.abs(map_patch[hit_mask] - scan_patch[hit_mask]))
        scores.append(sad)

    scores = np.array(scores)
    valid_scores = scores[scores != np.inf]

    if len(valid_scores) == 0:
        print("[filter_particles] WARNING: No valid particles, resetting to free pixels.")
        return get_free_pixels(map_image)

    best_sad = np.min(valid_scores)
    threshold = best_sad * best_score_multiplier
    selected_indices = np.where(scores <= threshold)[0]

    print(f"[filter_particles] best_sad={best_sad:.1f}, threshold={threshold:.1f}, "
          f"kept={len(selected_indices)}/{len(particles)}")

    return [particles[i] for i in selected_indices]


def visualize_particles(
    map_img: np.ndarray,
    particles: list[tuple[float, float, float]],
    window_name: str = 'Particle Filter',
    scale: int = 4,
) -> None:
    """
    Draws current particles on the map in red with a small line indicating heading.
    """
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    for (row, col, theta) in particles:
        r, c = int(round(row)), int(round(col))

        # Draw particle as a dot
        cv2.circle(vis, (c, r), radius=1, color=(0, 0, 255), thickness=-1)

        # Draw heading arrow (3px long in image space)
        arrow_len = 3
        dr = int(round(-arrow_len * math.cos(theta)))  # x → up
        dc = int(round( arrow_len * math.sin(theta)))  # y → right
        cv2.line(vis, (c, r), (c + dc, r + dr), color=(0, 165, 255), thickness=1)

    vis = cv2.resize(vis, (vis.shape[1] * scale, vis.shape[0] * scale),
                     interpolation=cv2.INTER_NEAREST)

    cv2.imshow(window_name, vis)
    cv2.waitKey(1)


class MCLNode(Node):
    def __init__(self):
        super().__init__('mcl_node')

        self.scan_subscriber = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.odom_subscriber = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.timer = self.create_timer(0.1, self.mcl_algorithm)

        self.current_scan = None
        self.current_odom = None
        self.last_odom = None

        self.declare_parameter('meters_per_pixel', 0.05)
        self.meters_per_pixel = self.get_parameter('meters_per_pixel').value

        pkg_path = get_package_share_directory('mcl_python')
        default_map = os.path.join(pkg_path, 'MonteCarloMap.png')
        self.declare_parameter('map_file', default_map)
        self.map_file = self.get_parameter('map_file').value
        self.map = cv2.imread(self.map_file, cv2.IMREAD_GRAYSCALE)

        if self.map is None:
            raise RuntimeError(f"Failed to load map image from {self.map_file}")

        # Initialize particles with theta=0 — adjust if robot starts at a known heading
        self.particles = get_free_pixels(self.map, initial_theta=0.0)
        self.get_logger().info(f"Initialized {len(self.particles)} particles from free pixels.")

    def scan_callback(self, msg):
        self.current_scan = msg

    def odom_callback(self, msg):
        self.last_odom = self.current_odom
        self.current_odom = msg

    def mcl_algorithm(self):
        if self.current_scan is None or self.current_odom is None:
            return

        # 1. Motion update — translate and rotate particles via odometry
        if self.last_odom is not None:
            self.particles = motion_update(
                self.particles,
                self.current_odom,
                self.last_odom,
                self.meters_per_pixel
            )

        # 2. Sensor update — rotate scan per particle, score, filter
        scan_image = laser_scan_to_image(self.current_scan, self.meters_per_pixel)
        self.particles = filter_particles(self.map, self.particles, scan_image)

        # 3. Visualize
        visualize_particles(self.map, self.particles)


def main(args=None):
    rclpy.init(args=args)
    mcl_node = MCLNode()
    rclpy.spin(mcl_node)
    mcl_node.destroy_node()
    rclpy.shutdown()