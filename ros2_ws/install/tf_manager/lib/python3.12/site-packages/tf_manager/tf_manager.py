#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster
from geometry_msgs.msg import TransformStamped


class TFManagerNode(Node):

    def __init__(self):
        super().__init__('tf_manager_node')
        self.static_tf_broadcaster = StaticTransformBroadcaster(self)
        self.publish_transforms()
        self.get_logger().info('TF Manager Node initialized')

    def publish_transforms(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = 'world'
        t.child_frame_id = 'odom'
        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0
        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0
        self.static_tf_broadcaster.sendTransform(t)

        # base_link -> laser_frame (THIS is the important static one)
        t2 = TransformStamped()
        t2.header.stamp = self.get_clock().now().to_msg()
        t2.header.frame_id = 'base_link'
        t2.child_frame_id = 'laser_frame'

        # 👇 Replace these with your actual LiDAR mounting offsets
        t2.transform.translation.x = 0.2   # forward of robot center
        t2.transform.translation.y = 0.0
        t2.transform.translation.z = 0.1   # height

        t2.transform.rotation.x = 0.0
        t2.transform.rotation.y = 0.0
        t2.transform.rotation.z = 0.0
        t2.transform.rotation.w = 1.0



def main(args=None):
    rclpy.init(args=args)
    node = TFManagerNode()
    rclpy.spin(node)
    rclpy.shutdown()


if __name__ == '__main__':
    main()