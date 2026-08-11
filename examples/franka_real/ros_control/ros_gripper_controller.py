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



class GripperController(Node):
	def __init__(self):
		super().__init__('gripper_controller')
		self.grasp_action_client = ActionClient(self, Grasp, '/fr3_gripper/grasp')
		self.move_client = ActionClient(self, Move, '/fr3_gripper/move')

	def grasp(self, width, force, speed=0.1, epsilon_inner=0.02, epsilon_outer=0.02,
			 send_timeout: float = 10.0, result_timeout: float = 30.0) -> bool:

		self.get_logger().info("=== 开始执行抓取动作 ===")
		self.get_logger().info(f"参数: width={width}, force={force}, speed={speed}, eps_in={epsilon_inner}, eps_out={epsilon_outer}")

        # 等待动作服务器
		self.get_logger().info("等待抓取动作服务器 /fr3_gripper/grasp ...")
		if not self.grasp_action_client.wait_for_server(timeout_sec=5.0):
			self.get_logger().error("抓取动作服务器 '/fr3_gripper/grasp' 不可用")
			return False
		self.get_logger().info("抓取动作服务器可用，发送目标...")

        # 构造目标
		goal_msg = Grasp.Goal()
		goal_msg.width = width
		goal_msg.force = force
		goal_msg.speed = speed
		goal_msg.epsilon.inner = epsilon_inner
		goal_msg.epsilon.outer = epsilon_outer

        # 发送目标
		future = self.grasp_action_client.send_goal_async(goal_msg)
		rclpy.spin_until_future_complete(self, future, timeout_sec=send_timeout)
		if not future.done():
			self.get_logger().error(f"发送抓取目标超时（>{send_timeout}s）")
			return False
		goal_handle = future.result()
		if not goal_handle or not goal_handle.accepted:
			self.get_logger().error("抓取目标被拒绝")
			return False
		self.get_logger().info("抓取目标已接受，等待结果...")

        # 等待结果
		result_future = goal_handle.get_result_async()
		rclpy.spin_until_future_complete(self, result_future, timeout_sec=result_timeout)
		if not result_future.done():
			self.get_logger().error(f"抓取结果超时（>{result_timeout}s），尝试取消目标")
			try:
				cancel_future = goal_handle.cancel_goal_async()
				rclpy.spin_until_future_complete(self, cancel_future, timeout_sec=5.0)
				self.get_logger().warn("抓取目标已请求取消")
			except Exception as e:
				self.get_logger().error(f"取消抓取目标失败: {e}")
			return False

		result_handle = result_future.result()
		result = result_handle.result if result_handle else None
		success = bool(result and getattr(result, 'success', False))
		self.get_logger().info(f"抓取结果: {'成功' if success else '失败'}")
		return success



	def open(self, speed=0.1) -> bool:

		self.get_logger().info("=== 开始打开夹爪 ===")
		if not self.move_client.wait_for_server(timeout_sec=5.0):
			self.get_logger().error("移动动作服务器 '/fr3_gripper/move' 不可用")
			return False
		self.get_logger().info("夹爪移动服务器可用")

        # 构造目标
		goal_msg = Move.Goal()
		goal_msg.width = 0.08
		goal_msg.speed = speed
		self.get_logger().info("发送打开夹爪目标...")

        # 发送目标
		future = self.move_client.send_goal_async(goal_msg)
		rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
		if not future.done():
			self.get_logger().error("发送打开夹爪目标超时")
			return False
		goal_handle = future.result()
		if not goal_handle or not goal_handle.accepted:
			self.get_logger().error("打开夹爪目标被拒绝")
			return False
		self.get_logger().info("打开夹爪目标已接受，等待结果...")

        # 等待结果
		result_future = goal_handle.get_result_async()
		rclpy.spin_until_future_complete(self, result_future, timeout_sec=20.0)
		if not result_future.done():
			self.get_logger().error("打开夹爪结果超时")
			return False
		self.get_logger().info("打开夹爪完成")
		return True




	def get_gripper_width(self, timeout_sec=3.0) -> Optional[float]:
		"""读取当前夹爪宽度"""
		from rclpy.executors import SingleThreadedExecutor

		# 创建一个临时订阅者来读取夹爪状态
		width = None
		received = False

		def joint_state_callback(msg: JointState):
			nonlocal width, received
			if received:
				return

			# 查找手指关节
			name_to_pos = dict(zip(msg.name, msg.position))
			finger_joints = [n for n in msg.name if 'finger' in n.lower()]

			if len(finger_joints) >= 2:
				width = name_to_pos.get(finger_joints[0], 0.0) + name_to_pos.get(finger_joints[1], 0.0)
			elif len(finger_joints) == 1:
				width = 2.0 * name_to_pos.get(finger_joints[0], 0.0)

			received = True

		# 创建临时订阅
		subscription = self.create_subscription(
			JointState, '/fr3_gripper/joint_states', joint_state_callback, 10
		)

		# 等待接收数据
		start_time = time.time()
		while rclpy.ok() and time.time() - start_time < timeout_sec and not received:
			rclpy.spin_once(self, timeout_sec=0.1)

		# 清理订阅
		self.destroy_subscription(subscription)

		return width