"""
MCL Python Implementation

This module implements a simple Monte Carlo Localization (MCL) algorithm in Python using ROS 2. It subscribes to laser scan and odometry data, maintains a set of particles representing 
possible robot poses, and visualizes the particles on a map.

"""

# Python imports
import numpy as np
import math
import cv2
import os

# ROS 2 imports
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from ament_index_python.packages import get_package_share_directory

# Constants
METERS_PER_PIXEL = 0.05  # 5 cm per pixel
FREE_THRESHOLD = 200     # Pixel intensity threshold to consider a cell free (0-255)

# Motion model noise (standard deviations)
# Tune these to match your robot's odometry noise characteristics.
ALPHA_1 = 0.05   # Rotational noise from rotation
ALPHA_2 = 0.01   # Rotational noise from translation
ALPHA_3 = 0.05   # Translational noise from translation
ALPHA_4 = 0.01   # Translational noise from rotation


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

class Particle:
    """Single particle: a hypothesis for the robot's pose."""
    def __init__(self, x, y, theta):
        self.x = x
        self.y = y
        self.theta = theta


class Map:
    """Occupancy-grid map loaded from a grayscale PNG."""
    def __init__(self, map_image_path):
        self.map_image = cv2.imread(map_image_path, cv2.IMREAD_GRAYSCALE)
        self.height, self.width = self.map_image.shape
        self._set_map_boundaries()

    def _set_map_boundaries(self):
        self.x_min = -self.width  * METERS_PER_PIXEL / 2
        self.x_max =  self.width  * METERS_PER_PIXEL / 2
        self.y_min = -self.height * METERS_PER_PIXEL / 2
        self.y_max =  self.height * METERS_PER_PIXEL / 2

    def is_free(self, x, y):
        px, py = self.meters_to_pixel(x, y)
        if px < 0 or px >= self.width or py < 0 or py >= self.height:
            return False
        return self.map_image[py, px] >= FREE_THRESHOLD

    def meters_to_pixel(self, x, y):
        px = int((x - self.x_min) / METERS_PER_PIXEL)
        py = int((self.y_max - y) / METERS_PER_PIXEL)  # invert y for image coords
        return px, py


# ---------------------------------------------------------------------------
# Laser scan → image
# ---------------------------------------------------------------------------

def laser_scan_to_image(scan, meters_per_pixel: float) -> np.ndarray:
    """Convert a LaserScan message into a top-down binary occupancy image."""
    half_size = int(np.ceil(scan.range_max / meters_per_pixel))
    size = 2 * half_size + 1
    image = np.ones((size, size), dtype=np.uint8) * 255
    cx, cy = half_size, half_size

    angles = np.arange(
        scan.angle_min,
        scan.angle_max + scan.angle_increment,
        scan.angle_increment,
    )
    ranges = np.array(scan.ranges)

    for angle, r in zip(angles, ranges):
        if not (scan.range_min <= r <= scan.range_max):
            continue
        x = r * np.cos(angle)
        y = r * np.sin(angle)
        py = cy - int(round(x / meters_per_pixel))
        px = cx - int(round(y / meters_per_pixel))
        if 0 <= px < size and 0 <= py < size:
            image[py, px] = 0

    return image


# ---------------------------------------------------------------------------
# Particle initialization
# ---------------------------------------------------------------------------
# Optimize with CUDA after initial testing and validation of the basic implementation

def get_initial_sample(map, num_particles):
    """Scatter particles uniformly over free cells using rejection sampling."""
    particles = []
    while len(particles) < num_particles:
        x     = np.random.uniform(map.x_min, map.x_max)
        y     = np.random.uniform(map.y_min, map.y_max)
        theta = np.random.uniform(-math.pi, math.pi)
        if map.is_free(x, y):
            particles.append(Particle(x, y, theta))
    return particles


# ---------------------------------------------------------------------------
# Motion model
# ---------------------------------------------------------------------------

def apply_motion_model(particles, delta_odom):
    """
    Propagate each particle using the odometry motion model with sampled
    Gaussian noise (Probabilistic Robotics, Thrun et al., Table 5.6).

    The displacement is decomposed into the canonical rot1 → trans → rot2
    sequence so that directional information is preserved.

    Args:
        particles:   List of Particle objects (modified in-place and returned).
        delta_odom:  Tuple (dx, dy, dtheta) representing the robot's displacement
                     in the *odometry* frame since the last update. Positive dx is
                     forward, positive dtheta is counter-clockwise.

    Returns:
        The same list of Particle objects with updated poses.
    """
    dx, dy, dtheta = delta_odom
    d_trans = math.sqrt(dx**2 + dy**2)

    # Correct Thrun decomposition: rot1 → trans → rot2
    d_rot1 = math.atan2(dy, dx) - math.atan2(0, 1)
    d_rot2 = dtheta - d_rot1

    # Pre-compute noise standard deviations
    std_rot1  = math.sqrt(max(0.0, ALPHA_1 * d_rot1**2  + ALPHA_2 * d_trans**2))
    std_trans = math.sqrt(max(0.0, ALPHA_3 * d_trans**2 + ALPHA_4 * (d_rot1**2 + d_rot2**2)))
    std_rot2  = math.sqrt(max(0.0, ALPHA_1 * d_rot2**2  + ALPHA_2 * d_trans**2))

    for p in particles:
        noisy_rot1  = d_rot1  + np.random.normal(0.0, std_rot1)
        noisy_trans = d_trans + np.random.normal(0.0, std_trans)
        noisy_rot2  = d_rot2  + np.random.normal(0.0, std_rot2)

        p.x     += noisy_trans * math.cos(p.theta + noisy_rot1)
        p.y     += noisy_trans * math.sin(p.theta + noisy_rot1)
        p.theta  = (p.theta + noisy_rot1 + noisy_rot2 + math.pi) % (2 * math.pi) - math.pi

    return particles


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
# Optimize with CUDA after initial testing and validation of the basic implementation

def score_particles(particles, scan_image, map):
    """
    Assign an NCC-based weight to every particle.

    NCC is computed as a dot product between two zero-mean, unit-norm vectors,
    giving a score in [-1, 1] where 1 = perfect match.  Particles whose scan
    window falls outside the map, or that yield a degenerate patch, receive a
    weight of 0.

    Args:
        particles:   List of Particle objects.
        scan_image:  2D np.ndarray (uint8) from laser_scan_to_image().
        map:         Map object with .map_image (uint8) and .meters_to_pixel().

    Returns:
        weights: np.ndarray of shape (N,) with non-negative scores.
    """
    scan_h, scan_w = scan_image.shape
    half_h, half_w = scan_h // 2, scan_w // 2

    scan_f = scan_image.astype(np.float32)
    map_f  = map.map_image.astype(np.float32)

    weights = np.zeros(len(particles), dtype=np.float64)

    for i, particle in enumerate(particles):
        # --- Rotate scan to particle orientation ---
        theta_deg  = math.degrees(particle.theta)
        rot_matrix = cv2.getRotationMatrix2D(
            center=(half_w, half_h),
            angle=theta_deg,
            scale=1.0,
        )
        rotated_scan = cv2.warpAffine(
            scan_f, rot_matrix, (scan_w, scan_h),
            flags=cv2.INTER_LINEAR,
            borderValue=255.0,
        )

        # --- Extract map patch ---
        px, py = map.meters_to_pixel(particle.x, particle.y)
        top    = py - half_h
        bottom = py + (scan_h - half_h)
        left   = px - half_w
        right  = px + (scan_w - half_w)

        if top < 0 or bottom > map.height or left < 0 or right > map.width:
            continue  # out-of-bounds → weight stays 0

        map_patch = map_f[top:bottom, left:right]
        if map_patch.shape != rotated_scan.shape:
            continue

        # --- NCC ---
        a = rotated_scan.ravel()
        b = map_patch.ravel()
        a_c = a - a.mean()
        b_c = b - b.mean()
        norm_a = np.linalg.norm(a_c)
        norm_b = np.linalg.norm(b_c)

        if norm_a < 1e-6 or norm_b < 1e-6:
            continue

        ncc = np.dot(a_c, b_c) / (norm_a * norm_b)
        # Shift NCC from [-1, 1] to [0, 1] so all weights are non-negative.
        weights[i] = max(0.0, (ncc + 1.0) / 2.0)

    return weights


def filter_particles(particles, scan_image, map, threshold=0.3):
    """
    Keep particles whose NCC score exceeds *threshold* (legacy helper,
    still useful for an initial cull after the motion step).

    Returns a list of surviving Particle objects.
    """
    weights = score_particles(particles, scan_image, map)
    # Convert shifted weight back to NCC in [-1, 1] for threshold comparison
    return [p for p, w in zip(particles, weights) if (w * 2.0 - 1.0) >= threshold]


# ---------------------------------------------------------------------------
# Resampling
# ---------------------------------------------------------------------------

def resample_particles(particles, weights, num_particles):
    """
    Low-variance (systematic) resampler.

    Draws *num_particles* new particles proportional to *weights*.  If all
    weights collapse to zero (total weight ≈ 0), falls back to uniform
    resampling to avoid a degenerate distribution.

    Args:
        particles:     List of Particle objects (N elements).
        weights:       np.ndarray of shape (N,) with non-negative scores.
        num_particles: Desired number of output particles.

    Returns:
        List of *num_particles* new Particle objects.
    """
    N = len(particles)
    total = weights.sum()

    if total < 1e-12 or N == 0:
        # Degenerate: all weights zero → uniform resample (robot is lost)
        indices = np.random.randint(0, max(N, 1), size=num_particles)
    else:
        # Normalize
        probs = weights / total

        # Systematic resampling: O(N), lower variance than multinomial
        cumsum = np.cumsum(probs)
        step   = 1.0 / num_particles
        start  = np.random.uniform(0.0, step)
        pointers = start + step * np.arange(num_particles)

        indices = np.searchsorted(cumsum, pointers)
        indices = np.clip(indices, 0, N - 1)

    new_particles = []
    for idx in indices:
        src = particles[idx]
        new_particles.append(Particle(src.x, src.y, src.theta))

    return new_particles


# ---------------------------------------------------------------------------
# Pose estimation
# ---------------------------------------------------------------------------

def estimate_pose(particles, weights):
    """
    Compute a weighted mean pose from the particle distribution.

    Position is a simple weighted mean.  Orientation uses the circular mean
    (via unit-vector averaging) to handle the ±π wrap-around correctly.

    Args:
        particles: List of Particle objects.
        weights:   np.ndarray of shape (N,) with non-negative scores.
                   If all zero, falls back to uniform weighting.

    Returns:
        (x, y, theta): Estimated pose as a tuple of floats.
    """
    if len(particles) == 0:
        return 0.0, 0.0, 0.0

    total = weights.sum()
    if total < 1e-12:
        w = np.ones(len(particles), dtype=np.float64) / len(particles)
    else:
        w = weights / total

    xs     = np.array([p.x     for p in particles])
    ys     = np.array([p.y     for p in particles])
    thetas = np.array([p.theta for p in particles])

    x_est = float(np.dot(w, xs))
    y_est = float(np.dot(w, ys))

    # Circular mean: average unit vectors on the unit circle
    sin_mean = float(np.dot(w, np.sin(thetas)))
    cos_mean = float(np.dot(w, np.cos(thetas)))
    theta_est = math.atan2(sin_mean, cos_mean)

    return x_est, y_est, theta_est


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize_particles(particles, map, estimated_pose=None):
    """
    Render particles on a color copy of the map image.

    Each particle is drawn as a small cyan dot.  If *estimated_pose* is
    provided it is drawn as a larger red circle with a heading arrow.

    Args:
        particles:      List of Particle objects.
        map:            Map object (provides image and coordinate transform).
        estimated_pose: Optional (x, y, theta) tuple for the best-guess pose.

    Returns:
        A BGR np.ndarray (same resolution as map.map_image) suitable for
        cv2.imshow() or cv2.imwrite().
    """
    vis = cv2.cvtColor(map.map_image, cv2.COLOR_GRAY2BGR)

    # Draw each particle as a small dot
    for p in particles:
        px, py = map.meters_to_pixel(p.x, p.y)
        if 0 <= px < map.width and 0 <= py < map.height:
            cv2.circle(vis, (px, py), radius=2, color=(255, 200, 0), thickness=-1)

    # Draw estimated pose (red circle + heading arrow)
    if estimated_pose is not None:
        ex, ey, etheta = estimated_pose
        epx, epy = map.meters_to_pixel(ex, ey)

        arrow_len_px = 12
        ax = int(epx + arrow_len_px * math.cos(etheta))
        ay = int(epy - arrow_len_px * math.sin(etheta))  # y inverted in image

        cv2.circle(vis, (epx, epy), radius=6, color=(0, 0, 220), thickness=2)
        cv2.arrowedLine(vis, (epx, epy), (ax, ay),
                        color=(0, 0, 220), thickness=2, tipLength=0.4)

    return vis


# ---------------------------------------------------------------------------
# ROS 2 node
# ---------------------------------------------------------------------------

def _extract_odom_pose(odom_msg):
    """Pull (x, y, yaw) from a nav_msgs/Odometry message."""
    pos = odom_msg.pose.pose.position
    ori = odom_msg.pose.pose.orientation

    # Quaternion → yaw
    siny_cosp = 2.0 * (ori.w * ori.z + ori.x * ori.y)
    cosy_cosp = 1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return pos.x, pos.y, yaw


class MCLNode(Node):
    def __init__(self):
        super().__init__('mcl_node')

        # Subscribers
        self.scan_subscriber = self.create_subscription(
            LaserScan, 'scan', self.scan_callback, 10)
        self.odom_subscriber = self.create_subscription(
            Odometry, 'odom', self.odom_callback, 10)

        # Parameters
        self.declare_parameter('num_particles', 1000)

        pkg_path = get_package_share_directory('mcl_python')
        default_map = os.path.join(pkg_path, 'MonteCarloMap.png')

        self.num_particles = int(self.get_parameter('num_particles').value)
        self.map_path      = str(default_map)

        # State
        self.map            = Map(self.map_path)
        self.particles      = get_initial_sample(self.map, self.num_particles)
        self.scan_image     = None
        self.last_odom      = None
        self.prev_odom_pose = None   # (x, y, theta) at the previous update

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def scan_callback(self, msg):
        self.scan_image = laser_scan_to_image(msg, METERS_PER_PIXEL)

    def odom_callback(self, msg):
        self.last_odom = msg

    # ------------------------------------------------------------------
    # MCL main loop — call this on a timer or from a combined callback
    # ------------------------------------------------------------------

    def run_mcl_alg(self):
        if self.scan_image is None or self.last_odom is None:
            return

        # ── 1. Compute odometry delta ──────────────────────────────────────
        current_pose = _extract_odom_pose(self.last_odom)

        if self.prev_odom_pose is None:
            self.prev_odom_pose = current_pose
            return

        cx, cy, ctheta = current_pose
        px, py, ptheta = self.prev_odom_pose

        dx     = cx - px
        dy     = cy - py
        dtheta = (ctheta - ptheta + math.pi) % (2 * math.pi) - math.pi

        # Skip if the robot hasn't moved (avoids degenerate noise injection)
        if abs(dx) < 1e-3 and abs(dy) < 1e-3 and abs(dtheta) < 1e-3:
            return

        self.prev_odom_pose = current_pose

        # ── 2. Motion model: propagate particles ──────────────────────────
        self.particles = apply_motion_model(self.particles, (dx, dy, dtheta))

        # ── 3. Score particles against the laser scan ─────────────────────
        weights = score_particles(self.particles, self.scan_image, self.map)

        # ── 4. Estimate pose BEFORE resampling (weights are meaningful here)
        estimated_pose = estimate_pose(self.particles, weights)
        ex, ey, etheta = estimated_pose

        self.get_logger().info(
            f'Estimated pose → x={ex:.3f}  y={ey:.3f}  θ={math.degrees(etheta):.1f}°  '
            f'particles={len(self.particles)}  max_weight={weights.max():.3f}'
        )

        # ── 5. Resample proportional to weights ───────────────────────────
        self.particles = resample_particles(
            self.particles, weights, self.num_particles)

        # ── 6. Visualize ──────────────────────────────────────────────────
        vis_image = visualize_particles(self.particles, self.map, estimated_pose)
        cv2.imshow('MCL', vis_image)
        cv2.waitKey(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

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