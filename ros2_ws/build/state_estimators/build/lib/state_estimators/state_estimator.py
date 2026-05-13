# Python imports
from math import cos, sin

# ROS2 imports
import rclpy
from rclpy.node import Node
from rclpy.time import Time

# Message imports
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry

from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster



class StateEstimator(Node):
    
    def __init__(self):
        super().__init__('state_estimator')

        # Parameters
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("odom_frame", "odom")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("publish_rate_hz", 50.0)
        self.declare_parameter("cmd_vel_timeout_s", 0.5)

        self._base_frame = self.get_parameter("base_frame").value
        self._odom_frame = self.get_parameter("odom_frame").value
        self._world_frame = self.get_parameter("world_frame").value
        publish_rate = self.get_parameter("publish_rate_hz").value
        self._cmd_vel_timeout = self.get_parameter("cmd_vel_timeout_s").value

        # Subscribers
        self.cmd_vel_subscriber = self.create_subscription(
            msg_type=Twist,  # Replace with appropriate message type
            topic='/robot/velocity',
            callback=self.cmd_vel_callback,
            qos_profile=10
        )

        # Publishers
        self.odom_publisher = self.create_publisher(
            msg_type= Odometry,  # Replace with appropriate message type
            topic='odom',
            qos_profile=10
        )

        # TF Broadcasters
        self.tf_broadcaster = TransformBroadcaster(self)
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self.publish_static_transforms()

        # State variables
        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0

        # Last received velocities
        self.last_v = 0.0
        self.last_omega = 0.0

        # Current system and last command timestamps
        self.current_time = self.get_clock().now()
        self.last_update_time = self.get_clock().now()

        # Timer for state estimation
        self.create_timer(1.0 / publish_rate, self.estimate_state)

    def cmd_vel_callback(self, msg):
        # Update last received velocities and timestamp
        self.get_logger().info(f"Received cmd_vel: linear.x={msg.linear.x:.2f}, angular.z={msg.angular.z:.2f}")
        self.last_v = msg.linear.x
        self.last_omega = msg.angular.z
    
    def publish_static_transforms(self):
        # Publish static transform from world to odom
        static_transform = TransformStamped()
        static_transform.header.stamp = self.get_clock().now().to_msg()
        static_transform.header.frame_id = self._world_frame
        static_transform.child_frame_id = self._odom_frame
        static_transform.transform.translation.x = 0.0
        static_transform.transform.translation.y = 0.0
        static_transform.transform.translation.z = 0.0
        static_transform.transform.rotation.x = 0.0
        static_transform.transform.rotation.y = 0.0
        static_transform.transform.rotation.z = 0.0
        static_transform.transform.rotation.w = 1.0

        self.static_tf_broadcaster.sendTransform(static_transform)

        static_transform = TransformStamped()
        static_transform.header.stamp = self.get_clock().now().to_msg()
        static_transform.header.frame_id = self._odom_frame
        static_transform.child_frame_id = self._base_frame
        static_transform.transform.translation.x = 0.0
        static_transform.transform.translation.y = 0.0
        static_transform.transform.translation.z = 0.0
        static_transform.transform.rotation.x = 0.0
        static_transform.transform.rotation.y = 0.0
        static_transform.transform.rotation.z = 0.0
        static_transform.transform.rotation.w = 1.0

        self.static_tf_broadcaster.sendTransform(static_transform)
    
    def estimate_state(self):
        # Update current time
        now = self.get_clock().now()

        # Compute time
        dt = now - self.last_update_time
        dt = dt.nanoseconds / 1e9  # Convert to seconds

        # Update state using simple kinematic model
        self.x += self.last_v * dt * cos(self.theta)
        self.y += self.last_v * dt * sin(self.theta)
        self.theta += self.last_omega * dt

        self.get_logger().info(f"Estimated state: x={self.x:.2f}, y={self.y:.2f}, theta={self.theta:.2f}, DT={dt:.3f}s")

        # Publish TF transform from odom to base_link
        qz = sin(self.theta / 2.0)
        qw = cos(self.theta / 2.0)
        
        t = TransformStamped()
        t.header.stamp = now.to_msg()
        t.header.frame_id = self._odom_frame
        t.child_frame_id = self._base_frame
        t.transform.translation.x = self.x
        t.transform.translation.y = self.y
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(t)

        # Publish odometry message
        odom_msg = Odometry()
        odom_msg.header.stamp = now.to_msg()
        odom_msg.header.frame_id = self._odom_frame
        odom_msg.child_frame_id = self._base_frame
        odom_msg.pose.pose.position.x = self.x
        odom_msg.pose.pose.position.y = self.y
        odom_msg.pose.pose.position.z = 0.0
        # Convert theta to quaternion (assuming 2D planar motion)
        odom_msg.pose.pose.orientation.x = 0.0
        odom_msg.pose.pose.orientation.y = 0.0
        odom_msg.pose.pose.orientation.z = sin(self.theta / 2.0)
        odom_msg.pose.pose.orientation.w = cos(self.theta / 2.0)
        odom_msg.twist.twist.linear.x = self.last_v
        odom_msg.twist.twist.angular.z = self.last_omega
        self.odom_publisher.publish(odom_msg)

        # Update timestamp of last update
        self.last_update_time = now
    
def main():
    rclpy.init()
    estimator = StateEstimator()
    rclpy.spin(estimator)
    estimator.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()