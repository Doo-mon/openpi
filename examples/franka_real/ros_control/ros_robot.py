#!/usr/bin/env python3
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from moveit_msgs.action import MoveGroup
from moveit_msgs.srv import GetPositionIK
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from tf2_ros import Buffer, TransformException, TransformListener



class Robot(Node):
    def __init__(self):
        super().__init__('robot_controller')

        # 坐标系定义
        self.base_frame = 'fr3_link0'
        self.eef_frame = 'fr3_hand'

        # TF2 监听器
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 末端位姿发布器
        self.pose_publisher = self.create_publisher(PoseStamped, 'end_effector_pose', 10)

        # IK 服务客户端
        self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
        while not self.ik_client.wait_for_service(timeout_sec=3.0):
            self.get_logger().warn('等待 IK 服务...')

        # MoveGroup 动作客户端
        self.move_action_client = ActionClient(self, MoveGroup, '/move_action')

        # 关节状态订阅
        self.joint_state = None
        self.joint_subscriber = self.create_subscription(JointState, '/joint_states', self.joint_state_callback, 10)

        # 夹爪控制与状态
        self.gripper_pub = self.create_publisher(Float64, '/gripper_command', 10)
        self.gripper_state = 0.0  # 假设夹爪状态用开度表示

        self.get_logger().info("Robot 控制器初始化完成")

    # ==================== GET ====================
    def get_end_effector_pose(self):
        """即时获取末端位姿"""
        try:
            transform: TransformStamped = self.tf_buffer.lookup_transform(
                self.base_frame,
                self.eef_frame,
                rclpy.time.Time()
            )
            pose = PoseStamped()
            pose.header = transform.header
            pose.pose.position.x = transform.transform.translation.x
            pose.pose.position.y = transform.transform.translation.y
            pose.pose.position.z = transform.transform.translation.z
            pose.pose.orientation = transform.transform.rotation

            self.pose_publisher.publish(pose)
            return pose
        except TransformException as ex:
            self.get_logger().warn(f"无法获取末端位姿: {ex}")
            return None


    def joint_state_callback(self, msg: JointState):
        self.joint_state = msg

    def get_joint_state(self):
        return self.joint_state

    def get_gripper_state(self):
        return self.gripper_state

    # ==================== SET ====================
    def compute_ik(self, target_pose, group_name='fr3_arm', timeout=5.0):
        request = GetPositionIK.Request()
        request.ik_request.group_name = group_name
        request.ik_request.avoid_collisions = True
        request.ik_request.pose_stamped = target_pose
        request.ik_request.timeout.sec = int(timeout)
        future = self.ik_client.call_async(request)
        start_time = time.time()

        while rclpy.ok() and time.time() - start_time < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            if future.done():
                break
        if future.done() and future.result() is not None:
            response = future.result()
            if response.error_code.val == response.error_code.SUCCESS:
                return response.solution.joint_state
            else:
                self.get_logger().error(f"IK 计算失败: {response.error_code.val}")
        return None

    def move_to_pose(self, target_pose, group_name='fr3_manipulator'):
        from moveit_msgs.msg import (Constraints, OrientationConstraint,
                                     PositionConstraint)
        goal_msg = MoveGroup.Goal()
        goal_msg.request.group_name = group_name
        goal_msg.request.num_planning_attempts = 10
        goal_msg.request.allowed_planning_time = 5.0
        goal_msg.request.max_velocity_scaling_factor = 0.2
        goal_msg.request.max_acceleration_scaling_factor = 0.2

        # 位置与方向约束
        position_constraint = PositionConstraint()
        position_constraint.header = target_pose.header
        position_constraint.link_name = self.eef_frame
        position_constraint.constraint_region.primitive_poses.append(target_pose.pose)
        position_constraint.weight = 1.0

        orientation_constraint = OrientationConstraint()
        orientation_constraint.header = target_pose.header
        orientation_constraint.link_name = self.eef_frame
        orientation_constraint.orientation = target_pose.pose.orientation
        orientation_constraint.absolute_x_axis_tolerance = 0.1
        orientation_constraint.absolute_y_axis_tolerance = 0.1
        orientation_constraint.absolute_z_axis_tolerance = 0.1
        orientation_constraint.weight = 1.0

        constraints = Constraints()
        constraints.position_constraints.append(position_constraint)
        constraints.orientation_constraints.append(orientation_constraint)
        goal_msg.request.goal_constraints = [constraints]

        if not self.move_action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("动作服务器不可用")
            return False

        self.get_logger().info("发送运动目标...")
        future = self.move_action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        if not future.done():
            self.get_logger().error("发送目标超时")
            return False

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("运动目标被拒绝")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=20.0)
        if result_future.done():
            result = result_future.result().result
            if result.error_code.val == result.error_code.SUCCESS:
                self.get_logger().info("运动规划执行成功")
                return True
        self.get_logger().error("运动失败")
        return False

    def set_joint_state(self, joint_state):
        from moveit_msgs.msg import Constraints, JointConstraint
        goal_msg = MoveGroup.Goal()
        goal_msg.request.group_name = 'fr3_manipulator'
        goal_msg.request.num_planning_attempts = 10
        goal_msg.request.allowed_planning_time = 5.0
        goal_msg.request.max_velocity_scaling_factor = 0.2
        goal_msg.request.max_acceleration_scaling_factor = 0.2

        constraints = Constraints()
        for i, joint_name in enumerate(joint_state.name):
            joint_constraint = JointConstraint()
            joint_constraint.joint_name = joint_name
            joint_constraint.position = joint_state.position[i]
            joint_constraint.tolerance_above = 0.01
            joint_constraint.tolerance_below = 0.01
            joint_constraint.weight = 1.0
            constraints.joint_constraints.append(joint_constraint)
        goal_msg.request.goal_constraints = [constraints]

        if not self.move_action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("动作服务器不可用")
            return False

        self.get_logger().info("发送关节目标...")
        future = self.move_action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
        if not future.done():
            self.get_logger().error("发送目标超时")
            return False

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("关节目标被拒绝")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=20.0)
        if result_future.done():
            result = result_future.result().result
            if result.error_code.val == result.error_code.SUCCESS:
                self.get_logger().info("关节运动执行成功")
                return True
        self.get_logger().error("关节运动失败")
        return False

    def set_gripper(self, width: float):
        msg = Float64()
        msg.data = width
        self.gripper_pub.publish(msg)
        self.gripper_state = width
        self.get_logger().info(f"夹爪设置为 {width}")

    # 工具函数
    def create_pose(self, position, orientation, frame_id='fr3_link0'):
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = position
        pose.pose.orientation.x, pose.pose.orientation.y, pose.pose.orientation.z, pose.pose.orientation.w = orientation
        return pose






def main(args=None):
    rclpy.init(args=args)
    robot = Robot()

    # 示例：获取末端位姿
    pose = robot.get_end_effector_pose()
    print(pose)
    if pose:
        robot.get_logger().info(f"当前末端位置: {pose.pose.position}")

    # # 示例：获取关节状态
    # joint = robot.get_joint_state()
    # if joint:
    #     robot.get_logger().info(f"当前关节状态: {joint.position}")

    # # 示例：控制夹爪
    # robot.set_gripper(0.04)
    # robot.get_logger().info(f"夹爪当前开度: {robot.get_gripper_state()}")

    # robot.destroy_node()
    # rclpy.shutdown()

if __name__ == '__main__':
    main()
