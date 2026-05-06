"""
MCL Python Implementation

This module implements a simple Monte Carlo Localization (MCL) algorithm in Python using ROS 2. It subscribes to laser scan and odometry data, maintains a set of particles representing 
possible robot poses, and visualizes the particles on a map.

"""

# Python imports
import numpy as np
import math
import cv2

# ROS 2 imports
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry

# Constants
METERS_PER_PIXEL = 0.05  # 5 cm per pixel
FREE_THRESHOLD = 200  # Pixel intensity threshold to consider a cell free (0-255)


# Particle class to represent a single particle with x position, y_position, and orientation (theta)
class Particle:
    def __init__(self, x, y, theta):
        self.x = x
        self.y = y
        self.theta = theta

# Map class to represent the environment map and its properties
class Map:
    def __init__(self, map_image_path):
        self.map_image = cv2.imread(map_image_path, cv2.IMREAD_GRAYSCALE)
        self.height, self.width = self.map_image.shape
        self._set_map_boundaries()
    
    def _set_map_boundaries(self):
        self.x_min = -self.width * METERS_PER_PIXEL / 2  # Centered at (0,0)
        self.x_max = self.width * METERS_PER_PIXEL / 2  # Centered at (0,0)
        self.y_min = -self.height * METERS_PER_PIXEL / 2  # Centered at (0,0)
        self.y_max = self.height * METERS_PER_PIXEL / 2  # Centered at (0,0)
    
    def is_free(self, x, y):
        px, py = self.meters_to_pixel(x, y)

        # Check bounds
        if px < 0 or px >= self.width or py < 0 or py >= self.height:
            return False

        return self.map_image[py, px] >= FREE_THRESHOLD

    def meters_to_pixel(self, x, y):
        px = int((x - self.x_min) / METERS_PER_PIXEL)
        py = int((self.y_max - y) / METERS_PER_PIXEL)  # Invert y-axis for image coordinates
        return px, py

def laser_scan_to_image(scan, meters_per_pixel: float) -> np.ndarray:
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

# -------- Particle Initialization --------
# Optimize with CUDA after initial testing and validation of the basic implementation
# ----------------------------------------- 
def get_initial_sample(map, num_particles):
    min_x = map.x_min
    max_x = map.x_max   
    y_min = map.y_min
    y_max = map.y_max

    particles = []    
    for i in range(num_particles):
        x = np.random.uniform(min_x, max_x)
        y = np.random.uniform(y_min, y_max)
        theta = np.random.uniform(-math.pi, math.pi)
        
        if map.is_free(x, y):
            particles.append(Particle(x, y, theta))
    
    return particles

# -------- Particle Filtering -------------
# Optimize with CUDA after initial testing and validation of the basic implementation
# -----------------------------------------
def filter_particles(particles, scan_image, map, threshold=0.3):
    """
    Filter particles based on how well the laser scan matches the map at each particle's pose.

    For each particle:
      1. Rotate the scan image to align with the particle's orientation.
      2. Extract a map patch centered at the particle's pixel location.
      3. Compute normalized cross-correlation (NCC) between the rotated scan and the map patch.
      4. Keep the particle if its NCC score exceeds the threshold.

    NCC is computed as a dot product between two zero-mean, unit-norm vectors,
    giving a score in [-1, 1] where 1 = perfect match.

    Args:
        particles:   List of Particle objects.
        scan_image:  2D np.ndarray (uint8) from laser_scan_to_image().
        map:         Map object with .map_image (uint8) and .meters_to_pixel().
        threshold:   NCC score in [-1, 1] above which a particle is kept.

    Returns:
        List of Particle objects that passed the filter.
    """
    filtered_particles = []
    scan_h, scan_w = scan_image.shape
    half_h, half_w = scan_h // 2, scan_w // 2

    # Pre-convert images to float32 for linear algebra operations
    scan_f = scan_image.astype(np.float32)
    map_f  = map.map_image.astype(np.float32)

    for particle in particles:
        
        # --- Step 1: Rotate scan image to particle's orientation ---
        # The scan is robot-centric, so we rotate it by theta to align with the map frame.
        theta_deg = math.degrees(particle.theta)
        rot_matrix = cv2.getRotationMatrix2D(
            center=(half_w, half_h),
            angle=theta_deg,        # cv2 rotates counter-clockwise for positive angles
            scale=1.0
        )

        rotated_scan = cv2.warpAffine(
            scan_f, rot_matrix, (scan_w, scan_h),
            flags=cv2.INTER_LINEAR,
            borderValue=255.0       # Fill borders with 255 (free space)
        )

        # --- Step 2: Extract map patch centered at particle's pixel location ---
        px, py = map.meters_to_pixel(particle.x, particle.y)

        top    = py - half_h
        bottom = py + (scan_h - half_h)
        left   = px - half_w
        right  = px + (scan_w - half_w)

        # Skip particle if its scan window falls outside the map
        if top < 0 or bottom > map.height or left < 0 or right > map.width:
            continue

        map_patch = map_f[top:bottom, left:right]

        # Guard against shape mismatch after slicing
        if map_patch.shape != rotated_scan.shape:
            continue

        # --- Step 3: Normalized Cross-Correlation via linear algebra ---
        # Flatten both patches into 1D vectors, then:
        #   NCC = (a - mean(a)) · (b - mean(b)) / (||a - mean(a)|| * ||b - mean(b)||)
        a = rotated_scan.ravel()
        b = map_patch.ravel()

        a_centered = a - a.mean()
        b_centered = b - b.mean()

        norm_a = np.linalg.norm(a_centered)
        norm_b = np.linalg.norm(b_centered)

        # Avoid division by zero (e.g. blank patch)
        if norm_a < 1e-6 or norm_b < 1e-6:
            continue

        ncc_score = np.dot(a_centered, b_centered) / (norm_a * norm_b)

        # --- Step 4: Keep particle if score exceeds threshold ---
        if ncc_score >= threshold:
            filtered_particles.append(particle)

    return filtered_particles

def motion_update(particles, odom, dt):
    # Placeholder for motion update logic using odometry data
    # This function should update the particles' positions based on the robot's movement
    pass

class MCLNode(Node):
    def __init__(self):
        super().__init__('mcl_node')

        # Subscribers
        self.scan_subscriber = self.create_subscription(LaserScan, 'scan', self.scan_callback, 10)
        self.odom_subscriber = self.create_subscription(Odometry, 'odom', self.odom_callback, 10)

        # Node Parameters
        self.declare_parameter('num_particles', 1000)
        self.declare_parameter('map_image_path', 'map.png')

        self.num_particles = int(self.get_parameter('num_particles').value)
        self.map_path = str(self.get_parameter('map_image_path').value)

        # Node objects                    
        self.map = Map(self.map_path)
        self.particles = get_initial_sample(self.map, self.num_particles)
        self.scan_image = None
        self.last_odom = None
        
    def scan_callback(self, msg):
        self.scan_image = laser_scan_to_image(msg, METERS_PER_PIXEL)
    
    def odom_callback(self, msg):
        self.last_odom = msg
    
    def run_mcl_alg(self):
        if self.scan_image is None or self.last_odom is None:
            return

        # 
        self.particles = filter_particles(self.particles, self.scan_image, self.map)
        self.get_logger().info(f'Particles after filtering: {len(self.particles)}')


def main(args=None):
    rclpy.init(args=args)
    node = MCLNode()
 
    # Run MCL at ~10 Hz independently of the subscriber callbacks
    node.create_timer(0.1, node.run_mcl_alg)
 
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()
 
 
if __name__ == '__main__':
    main()