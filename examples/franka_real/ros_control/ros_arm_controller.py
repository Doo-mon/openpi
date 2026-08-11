import time
import copy
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import DisplayTrajectory, RobotState
from moveit_msgs.srv import GetPositionIK
from moveit_msgs.action import MoveGroup
from sensor_msgs.msg import JointState
from franka_msgs.action import Grasp, Move
from moveit_msgs.msg import Constraints, JointConstraint




class MoveItArmController(Node):
	def __init__(self):
		super().__init__('moveit_arm_controller')
		self.ik_client = self.create_client(GetPositionIK, '/compute_ik')
		while not self.ik_client.wait_for_service(timeout_sec=3.0):
			self.get_logger().warn('IK 服务不可用，等待中...')

		self.move_action_client = ActionClient(self, MoveGroup, '/move_action')
		self.current_joint_state = None
		self.joint_state_sub = self.create_subscription(JointState, '/joint_states', self._joint_state_callback, 10)

    # 实时接收关节状态
	def _joint_state_callback(self, msg: JointState) -> None:
		self.current_joint_state = msg
		self.get_logger().info(f"Current joints: {msg.position}")
		self.get_logger().info(f"Joints name: {msg.name}")

    # MoveIt 的 IK 求解通常需要一个初始关节角（种子），作为求解起点
	def _build_seed_robot_state(self) -> RobotState:
		robot_state = RobotState()
		if self.current_joint_state and self.current_joint_state.name:
			robot_state.joint_state = self.current_joint_state
		return robot_state

    # 异步调用 IK 服务
	def _call_ik(self, request: GetPositionIK.Request, timeout: float):
		future = self.ik_client.call_async(request)
		start_time = time.time()
		while rclpy.ok() and time.time() - start_time < timeout:
			rclpy.spin_once(self, timeout_sec=0.1)
			if future.done():
				break
		if future.done() and future.result() is not None:
			return future.result()
		return None



	def compute_ik(self, target_pose, group_name='fr3_arm', timeout=5.0):

		if not target_pose.header.frame_id:
			target_pose = copy.deepcopy(target_pose)
			target_pose.header.frame_id = 'fr3_link0'

		# 尝试多种IK策略
		strategies = [
			{'avoid_collisions': True, 'timeout': timeout},
			{'avoid_collisions': False, 'timeout': timeout},  # 不避免碰撞
			{'avoid_collisions': True, 'timeout': timeout * 2},  # 更长超时
		]

		for i, strategy in enumerate(strategies):
			self.get_logger().info(f"尝试IK策略 {i+1}/{len(strategies)}: 避免碰撞={strategy['avoid_collisions']}, 超时={strategy['timeout']}s")

			request = GetPositionIK.Request()
			request.ik_request.group_name = group_name
			request.ik_request.avoid_collisions = strategy['avoid_collisions']
			request.ik_request.pose_stamped = target_pose
			request.ik_request.timeout.sec = int(strategy['timeout'])

			seed_state = self._build_seed_robot_state()
			if seed_state.joint_state.name:
				request.ik_request.robot_state = seed_state

			response = self._call_ik(request, strategy['timeout'])
			if response and response.error_code.val == response.error_code.SUCCESS:
				self.get_logger().info(f"IK计算成功（策略 {i+1}）")
				return response.solution.joint_state
			else:
				error_msg = f"IK策略 {i+1} 失败"
				if response:
					error_msg += f": {response.error_code.val}"
				self.get_logger().warn(error_msg)

		self.get_logger().error("所有IK策略都失败了")
		return None


	def move_to_joint_state(self, joint_state, group_name='fr3_manipulator'):
		self.get_logger().info(f"=== 开始移动到关节状态 ===")
		self.get_logger().info(f"目标关节: {list(zip(joint_state.name, joint_state.position))}")
		self.get_logger().info(f"组名: {group_name}")

        # 构造一个 MoveIt 规划目标
		goal_msg = MoveGroup.Goal()
		goal_msg.request.group_name = group_name
		goal_msg.request.num_planning_attempts = 10
		goal_msg.request.allowed_planning_time = 10.0
		goal_msg.request.max_velocity_scaling_factor = 0.08
		goal_msg.request.max_acceleration_scaling_factor = 0.08

        # 构造约束
		constraints = Constraints()
		for i, name in enumerate(joint_state.name):
			jc = JointConstraint()
			jc.joint_name = name
			jc.position = joint_state.position[i]
			jc.tolerance_above = 0.01
			jc.tolerance_below = 0.01
			jc.weight = 1.0
			constraints.joint_constraints.append(jc)
		goal_msg.request.goal_constraints = [constraints]


		self.get_logger().info("等待动作服务器...")
		if not self.move_action_client.wait_for_server(timeout_sec=5.0):
			self.get_logger().error("动作服务器不可用")
			return False
		self.get_logger().info("动作服务器可用，发送目标...")

		future = self.move_action_client.send_goal_async(goal_msg)
		self.get_logger().info("等待目标接受...")
		rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
		if not future.done():
			self.get_logger().error("发送目标超时")
			return False
		goal_handle = future.result()
		if not goal_handle.accepted:
			self.get_logger().error("目标被拒绝")
			return False
		self.get_logger().info("目标已接受，等待执行结果...")

		result_future = goal_handle.get_result_async()
		self.get_logger().info("等待移动执行完成...")
		rclpy.spin_until_future_complete(self, result_future, timeout_sec=20.0)
		if not result_future.done():
			self.get_logger().error("获取结果超时")
			return False

		result = result_future.result().result
		success = result.error_code.val == result.error_code.SUCCESS
		self.get_logger().info(f"移动执行完成，结果: {'成功' if success else '失败'} (错误码: {result.error_code.val})")
		return success




	def create_pose(self, position, orientation, frame_id='fr3_link0'):
		pose = PoseStamped()
		pose.header.frame_id = frame_id
		pose.header.stamp = self.get_clock().now().to_msg()
		pose.pose.position.x = position[0]
		pose.pose.position.y = position[1]
		pose.pose.position.z = position[2]
		pose.pose.orientation.x = orientation[0]
		pose.pose.orientation.y = orientation[1]
		pose.pose.orientation.z = orientation[2]
		pose.pose.orientation.w = orientation[3]
		return pose




	def reset(self):
		self.get_logger().info("返回初始位置")
		joint_state = JointState()
		joint_state.name = ['fr3_joint1', 'fr3_joint2', 'fr3_joint3', 'fr3_joint4', 'fr3_joint5', 'fr3_joint6', 'fr3_joint7']
		joint_state.position = [5.55312450e-03,-8.87941458e-01, -8.35401710e-03, -2.83871033e+00,-2.36575555e-03,  3.49681465e+00,  7.84867329e-01]
		return self.move_to_joint_state(joint_state)



	def joint_move(self, position, orientation):
		self.get_logger().info(f"=== 开始关节移动 ===")
		self.get_logger().info(f"目标位置: {position}")
		self.get_logger().info(f"目标姿态: {orientation}")

		pose = self.create_pose(position, orientation) # 获取对应格式的pose

		self.get_logger().info("开始计算IK...")
		joint_state = self.compute_ik(pose) # 转换为关节角
		if joint_state:
			self.get_logger().info("IK计算成功，开始执行移动...")
			success = self.move_to_joint_state(joint_state)
			if not success:
				self.get_logger().error("IK计算成功但移动失败")
				return False
			self.get_logger().info("关节移动完成")
			return True
		else:
			self.get_logger().error("无法计算IK解")
			return False






def main():
    pass




if __name__ == '__main__':
    main()