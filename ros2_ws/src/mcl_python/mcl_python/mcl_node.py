""" 
This node is responsible for running the MCL algorithm and publishing the results. 
It subscribes to the laser scan and odometry topics, and publishes the estimated pose of the robot
overlayed on the pre-loaded map.
"""
# Python imports
from email.mime import image

import numpy as np
import matplotlib.pyplot as plt
import time
import math
import cv2
import os

# ROS2 imports
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ament_index_python.packages import get_package_share_directory

# Helper function to visualize particlses on the map image, to be used in the MCL algorithm
def visualize_particles(
    map_img: np.ndarray,
    particles: list[tuple[int, int]],
    window_name: str = 'Particle Filter',
    scale: int = 4,
) -> None:
    """
    Draws current particles on top of the map and displays it.

    Args:
        map_img:     Grayscale map image as np.ndarray (uint8)
        particles:   List of (row, col) particle coordinates
        window_name: OpenCV window name
        scale:       Upscale factor for visibility (default 4 = 320x480 for our map)
    """
    # Convert to BGR so we can draw colored particles
    vis = cv2.cvtColor(map_img, cv2.COLOR_GRAY2BGR)

    for (row, col) in particles:
        cv2.circle(vis, (col, row), radius=1, color=(0, 0, 255), thickness=-1)

    # Scale up for visibility (our map is only 80x120 px natively)
    vis = cv2.resize(vis, (vis.shape[1] * scale, vis.shape[0] * scale),
                     interpolation=cv2.INTER_NEAREST)

    cv2.imshow(window_name, vis)
    cv2.waitKey(1)

# Helper function to convert laser_scan data to an image to be used in the MCL algorithm
def laser_scan_to_image(scan, meters_per_pixel):
    
    # Determine image size
    half_size = int(np.ceil((scan.range_max) / meters_per_pixel))
    size = 2 * half_size + 1 # Ensure the size is odd to have a center pixel

   
    # Create an empty image
    image = np.ones((size, size), dtype=np.uint8) * 255

    cx, cy = half_size, half_size  # Center of the image

    angles = np.arange(scan.angle_min, scan.angle_max + scan.angle_increment, scan.angle_increment)

    ranges = np.array(scan.ranges)
    print(f"[DEBUG] ranges: min={np.nanmin(ranges):.2f}, max={np.nanmax(ranges):.2f}")
    print(f"[DEBUG] valid readings: {np.sum((ranges >= scan.range_min) & (ranges <= scan.range_max))} / {len(ranges)}")
    print(f"[DEBUG] scan image: {size}x{size}, non-white pixels: {np.sum(image < 255)}")
    print(f"[DEBUG] range_max={scan.range_max}, half_size={half_size}, cx={cx}, cy={cy}")
    print(f"[DEBUG] sample px={cx + int(round(ranges[0] * np.cos(angles[0]) / meters_per_pixel))}, py={cy + int(round(-ranges[0] * np.sin(angles[0]) / meters_per_pixel))}")
    for angle, r in zip(angles, ranges):
        # Skip invalid readings
        if not (scan.range_min <= r <= scan.range_max):
            continue

        # Convert polar coordinates to pixel coordinates
        px = cx + int(round(r * np.cos(angle) / meters_per_pixel))
        py = cy + int(round(-r * np.sin(angle) / meters_per_pixel))
        print(f"[DEBUG] angle={angle:.2f}, r={r:.2f}, px={px}, py={py}, in_bounds={0 <= px < size and 0 <= py < size}")


        # Mark the pixel as occupied
        if 0 <= px < size and 0 <= py < size:
            image[py, px] = 0

    return image

# Helper function to obtain number of free pixels in the map image to be used in the MCL algorithm
def get_free_pixels(map_img: np.ndarray, free_threshold: int = 200) -> list[tuple[int, int]]:
    return list(zip(*np.where(map_img >= free_threshold)))

# Function for the particle filter
def filter_particles(map_image, particles, scan_image, best_score_multiplier=0.5):
    
    # Get map dimensions
    map_h, map_w = map_image.shape
    scan_h, scan_w = scan_image.shape

    # Obtain the center of the scan image
    scan_cx, scan_cy = scan_w // 2, scan_h // 2

    # Scores to keep track of the best particles
    scores = []

    for (row, col) in particles:
        map_r1 = row - scan_cy
        map_r2 = row + (scan_h - scan_cy)
        map_c1 = col - scan_cx
        map_c2 = col + (scan_w - scan_cx)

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

        map_patch = map_image[clip_r1:clip_r2, clip_c1:clip_c2].astype(np.int16)
        scan_patch = scan_image[scan_r1:scan_r2, scan_c1:scan_c2].astype(np.int16)

        hit_mask = scan_patch < 128
        if hit_mask.sum() == 0:
            scores.append(np.inf)
            continue

        sad = np.sum(np.abs(map_patch[hit_mask] - scan_patch[hit_mask]))
        scores.append(sad)
    
    # Keep all particles within best_score_multiplier of the best score
    scores = np.array(scores)

    valid_scores = scores[scores != np.inf]

    if len(valid_scores) == 0:
        print("[filter_particles] WARNING: No valid particles, resetting.")
        return get_free_pixels(map_image)

    best_sad = np.min(scores[scores != np.inf])
    threshold = best_sad * best_score_multiplier
    selected_indices = np.where(scores <= threshold)[0]
    
    return [particles[i] for i in selected_indices]

def motion_update(particles, current_odom, last_odom, meters_per_pixel):
    """
    Updates particle positions based on odometry delta.

    Args:
        particles:        List of (row, col) float coordinates
        current_odom:     Latest Odometry message
        last_odom:        Previous Odometry message
        meters_per_pixel: Map scale (default 0.05)

    Returns:
        List of updated (row, col) float coordinates
    """
    # Extract positions
    x_curr = current_odom.pose.pose.position.x
    y_curr = current_odom.pose.pose.position.y
    x_last = last_odom.pose.pose.position.x
    y_last = last_odom.pose.pose.position.y

    # Extract yaw from quaternion
    def yaw_from_quaternion(q):
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    yaw_curr = yaw_from_quaternion(current_odom.pose.pose.orientation)
    yaw_last = yaw_from_quaternion(last_odom.pose.pose.orientation)

    # Compute odometry delta in world frame
    dx = x_curr - x_last
    dy = y_curr - y_last
    dtheta = yaw_curr - yaw_last

    # Convert translation to pixels
    # ROS: x forward, y left → image: row = -y, col = x
    d_col =  dx / meters_per_pixel
    d_row = -dy / meters_per_pixel

    updated = []
    for (row, col) in particles:
        new_row = row + d_row
        new_col = col + d_col
        updated.append((new_row, new_col))

    return updated

"""
MCL Node class that inherits from the ROS2 Node class. 
It initializes the MCL algorithm, subscribes to the necessary topics, 
and publishes the estimated pose of the robot.
"""

class MCLNode(Node):
    def __init__(self):
        super().__init__('mcl_node')

        # Subscribers
        self.scan_subscriber = self.create_subscription(LaserScan, '/scan', self.scan_callback, 10)
        self.odom_subscriber = self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # Timer to run the MCL algorithm at a fixed rate
        self.timer = self.create_timer(0.1, self.mcl_algorithm)

        # Variables to store the latest laser scan and odometry data
        self.current_scan = None
        self.current_odom = None
        self.last_odom = None

        # Declare Parameters for the MCL algorit
        self.declare_parameter('meters_per_pixel', 0.05)
        self.meters_per_pixel = self.get_parameter('meters_per_pixel').value

        pkg_path = get_package_share_directory('mcl_python')

        default_map = os.path.join(pkg_path, 'MonteCarloMap.png')

        self.declare_parameter('map_file', default_map)
        self.map_file = self.get_parameter('map_file').value
        self.map = cv2.imread(self.map_file, cv2.IMREAD_GRAYSCALE)
        
        if self.map is None:
            raise RuntimeError(f"Failed to load map image from {self.map_file}")
        
        self.particles = get_free_pixels(self.map)
        

    def scan_callback(self, msg):
        self.current_scan = msg
    
    def odom_callback(self, msg):
        self.last_odom = self.current_odom
        self.current_odom = msg
    
    def mcl_algorithm(self):
        if self.current_scan is None or self.current_odom is None:
            return
        
        if self.last_odom is not None:
            self.particles = motion_update(
            self.particles,
            self.current_odom,
            self.last_odom,
            self.meters_per_pixel
        )
            
        # Convert the latest laser scan to an image
        scan_image = laser_scan_to_image(self.current_scan, self.meters_per_pixel)

        # Create a particle filter to determine which are the best particles
        self.particles = filter_particles(self.map, self.particles, scan_image)

        # For demonstration purposes, we will just display the scan image
        visualize_particles(self.map, self.particles)

def main(args=None):
    rclpy.init(args=args)
    mcl_node = MCLNode()
    rclpy.spin(mcl_node)
    mcl_node.destroy_node()
    rclpy.shutdown()