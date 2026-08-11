#!/usr/bin/env python3
from math import degrees

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.node import Node
from tf2_ros import TransformException
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener



class EndEffectorPoseTracker(Node):
    def __init__(self):
        super().__init__('end_effector_pose_tracker')

        # 设置坐标系
        self.base_frame = 'fr3_link0'  # 机器人基础坐标系
        self.eef_frame = 'fr3_hand'    # 末端执行器坐标系

        # 创建 TF2 监听器
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 创建定时器定期获取位姿
        self.timer = self.create_timer(0.1, self.timer_callback)

        # 创建位姿发布器（可选）
        self.pose_publisher = self.create_publisher(PoseStamped, 'end_effector_pose', 10)

        self.get_logger().info(f"开始监听 {self.eef_frame} 相对于 {self.base_frame} 的位姿...")

    def timer_callback(self):
        try:
            # 获取最新的坐标系变换
            transform: TransformStamped = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.eef_frame,
                rclpy.time.Time()
            )

            # 将变换转换为位姿
            pose = PoseStamped()
            pose.header = transform.header
            pose.pose.position.x = transform.transform.translation.x
            pose.pose.position.y = transform.transform.translation.y
            pose.pose.position.z = transform.transform.translation.z
            pose.pose.orientation = transform.transform.rotation

            # 发布位姿（可选）
            self.pose_publisher.publish(pose)

            # 转换为欧拉角（可选）
            roll, pitch, yaw = self.quaternion_to_euler(
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w
            )

            # 打印位姿信息
            self.get_logger().info(
                f"末端位姿: \n"
                f"  位置: x={pose.pose.position.x:.3f}, y={pose.pose.position.y:.3f}, z={pose.pose.position.z:.3f}\n"
                f"  方向: roll={degrees(roll):.1f}°, pitch={degrees(pitch):.1f}°, yaw={degrees(yaw):.1f}°\n"
                f"  四元数: x={pose.pose.orientation.x:.3f}, y={pose.pose.orientation.y:.3f}, "
                f"z={pose.pose.orientation.z:.3f}, w={pose.pose.orientation.w:.3f}\n"
                f"  p=[{pose.pose.position.x:.3f}, {pose.pose.position.y:.3f}, {pose.pose.position.z:.3f}], q=[{pose.pose.orientation.x:.3f}, {pose.pose.orientation.y:.3f}, {pose.pose.orientation.z:.3f}, {pose.pose.orientation.w:.3f}]"
            )

        except TransformException as ex:
            self.get_logger().warn(
                f"无法获取变换: {ex}",
                throttle_duration_sec=5.0  # 每5秒只打印一次警告
            )

    def quaternion_to_euler(self, x, y, z, w):
        """将四元数转换为欧拉角 (roll, pitch, yaw)"""
        # 四元数到旋转矩阵的转换
        sinr_cosp = 2 * (w * x + y * z)
        cosr_cosp = 1 - 2 * (x * x + y * y)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = 2 * (w * y - z * x)
        if abs(sinp) >= 1:
            pitch = np.copysign(np.pi / 2, sinp)  # 使用90度
        else:
            pitch = np.arcsin(sinp)

        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return roll, pitch, yaw



def main(args=None):
    rclpy.init(args=args)
    node = EndEffectorPoseTracker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
