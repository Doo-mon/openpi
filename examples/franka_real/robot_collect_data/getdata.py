import datetime
import glob
import time
from pathlib import Path
import argparse

import cv2
import numpy as np
import pyrealsense2 as rs
from gello.agents.gello_agent import GelloAgent
from gello.data_utils.format_obs import save_frame, save_frame_new
from gello.data_utils.keyboard_interface import KBReset
from gello.env import RobotEnv
from gello.zmq_core.robot_node import ZMQClientRobot
from polymetis import RobotInterface


def parse_args():
    parser = argparse.ArgumentParser(description="Setting for data collection.")

    parser.add_argument("--hostname", type=str, default="127.0.0.1")
    parser.add_argument("--robot_port", type=int, default=50053)
    parser.add_argument("--save_dir", type=str, default="/media/pnp/A87838A778387662/e0_data")
    parser.add_argument("--task_name", type=str, default="pick_red_block")
    parser.add_argument("--save_detph", action="store_true", default=False)
    parser.add_argument("--hz", type=int, default=30)

    args = parser.parse_args()
    return args


def print_color(*args, color=None, attrs=(), **kwargs):
    import termcolor
    if len(args) > 0:
        args = tuple(termcolor.colored(arg, color=color, attrs=attrs) for arg in args)
    print(*args, **kwargs)


class MultiRealSenseCapture:
    def __init__(self):
        self.ctx = rs.context()
        self.devices = self.ctx.query_devices()
        self.serials = [dev.get_info(rs.camera_info.serial_number) for dev in self.devices]

        if len(self.serials) < 1:
            raise RuntimeError("需要至少连接一个 RealSense 相机")

        self.pipelines = {}
        for serial in self.serials:
            pipeline, config, align = self._create_pipeline(serial)
            pipeline.start(config)
            self.pipelines[serial] = {
                "pipeline":pipeline,
                "config": config,
                "align": align,
            }

    def _create_pipeline(self, serial):
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        align = rs.align(rs.stream.color)
        return pipeline, config, align


    def get_rgbd_frames(self, with_depth : bool = True):
        results = {}
        for serial, items in self.pipelines.items():
            try:
                frames = items["pipeline"].wait_for_frames()
                aligned = items["align"].process(frames)

                depth_frame = aligned.get_depth_frame() if with_depth else None
                color_frame = aligned.get_color_frame()

                if not color_frame:
                    print(f"[WARN] 相机 {serial} 未获取到 color 帧")
                    results[serial] = None
                    continue

                rgb = np.asanyarray(color_frame.get_data())
                depth = np.asanyarray(depth_frame.get_data()) if (with_depth and depth_frame) else None

                results[serial] = (rgb, depth)

            except Exception as e:
                print(f"[ERROR] 获取相机 {serial}  数据失败: {e}")
                results[serial] = None

        return results


    def show(self, with_depth:bool = True):
        prev_time = cv2.getTickCount()
        while True:
            frames = self.get_rgbd_frames(with_depth=with_depth)
            # 计算当前时间和上一帧时间的间隔
            curr_time = cv2.getTickCount()
            time_diff = (curr_time - prev_time) / cv2.getTickFrequency()  # 单位：秒
            prev_time = curr_time
            fps = 1 / time_diff if time_diff > 0 else 0 # 计算帧率 (FPS)
            fps_text = f"FPS: {fps:.2f}"
            for i, (seriail, data) in enumerate(frames.items()):
                if data is None:
                    continue
                font = cv2.FONT_HERSHEY_SIMPLEX
                rgb, depth = data

                # if depth is not None:
                #     # depth_vis = visualize_depth(depth)
                #     depth_vis = e(depth)
                #     cv2.putText(depth_vis, fps_text, (10, 30), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
                #     cv2.imshow(f"Cam {i+1} ({seriail}) Depth", depth_vis)

                cv2.putText(rgb, fps_text, (10, 30), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
                cv2.imshow(f"Cam {i+1} ({seriail}) RGB", rgb)


            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.stop()
        cv2.destroyAllWindows()


    def stop(self):
        for serial, items in self.pipelines.items():
            items["pipeline"].stop()

    def __del__(self):
        try:
            self.stop()
        except:
            pass


class GelloDataCollector:
    def __init__(self, hostname, robot_port, data_dir, task_name, save_depth=False, hz=30):
        self.robot_port = hostname
        self.hostname = robot_port
        self.hz = hz
        self.reset_joints = np.deg2rad([0, -90, 90, -90, -90, 0, 0])
        self.gello_port = None
        self.mock = False
        self.save_path = None
        self.data_dir = Path(data_dir).expanduser()
        self.save_depth = save_depth
        self.task_name = task_name

        self._init_robot()
        self._init_agent()
        self._reset_robot()
        self._move_to_start_position()

        self.cap = MultiRealSenseCapture()

        self.robot = RobotInterface(ip_address="localhost",)

    def _init_robot(self):
        self.robot_client = ZMQClientRobot(port=self.robot_port, host=self.hostname)
        self.kb_interface = KBReset()
        self.env = RobotEnv(self.robot_client, control_rate_hz = self.hz, camera_dict={})

    def _init_agent(self):
        if self.gello_port is None:
            usb_ports = glob.glob("/dev/serial/by-id/*")
            print(f"Found {len(usb_ports)} ports")
            if len(usb_ports) > 0:
                self.gello_port = usb_ports[0]
                print(f"Using port {self.gello_port}")
            else:
                raise ValueError("No gello port found, please plug in device or specify port")

        self.agent = GelloAgent(port=self.gello_port, start_joints=None)

    def _reset_robot(self):
        curr_joints = self.env.get_obs()["joint_positions"]
        if self.reset_joints.shape == curr_joints.shape:
            max_delta = np.abs(curr_joints - self.start_joints).max()
            steps = min(int(max_delta / 0.01), 100)
            for jnt in np.linspace(curr_joints, self.start_joints, steps):
                self.env.step(jnt)
                time.sleep(0.001)

    def _move_to_start_position(self):
        print("Going to start position")
        start_pos = self.agent.act(self.env.get_obs())
        obs = self.env.get_obs()
        joints = obs["joint_positions"]

        abs_deltas = np.abs(start_pos - joints)
        id_max_joint_delta = np.argmax(abs_deltas)
        if abs_deltas[id_max_joint_delta] > 0.8:
            for i in np.where(abs_deltas > 0.8)[0]:
                print(f"joint[{i}]: delta={abs_deltas[i]:.3f}, leader={start_pos[i]:.3f}, follower={joints[i]:.3f}")
            raise RuntimeError("Initial pose difference too large")

        # 平滑动作执行
        max_delta = 0.05
        for _ in range(25):
            obs = self.env.get_obs()
            command_joints = self.agent.act(obs)
            current_joints = obs["joint_positions"]
            delta = command_joints - current_joints
            max_joint_delta = np.abs(delta).max()
            if max_joint_delta > max_delta:
                delta = delta / max_joint_delta * max_delta
            self.env.step(current_joints + delta)

        # 再次验证
        obs = self.env.get_obs()
        joints = obs["joint_positions"]
        action = self.agent.act(obs)
        if (action - joints > 0.5).any():
            for j in np.where(action - joints > 0.8)[0]:
                print(f"Joint [{j}] too large: leader={action[j]}, follower={joints[j]}")
            raise RuntimeError("Start action too large")


    def run(self,):
        print_color("\nStart ", color="green", attrs=("bold",))
        start_time = time.time()
        obs = self.env.get_obs()

        while True:
            num = time.time() - start_time
            print_color(f"\rTime passed: {round(num, 2)}", color="white", attrs=("bold",), end="", flush=True)

            ee_pos, ee_quat = self.robot.get_ee_pose()
            frames = self.cap.get_rgbd_frames(with_depth=self.save_depth)
            action = self.agent.act(obs) # 返回了 关节值 8维

            dt_time = datetime.datetime.now()
            state = self.kb_interface.update() # 处理键盘状态

            if state == "start":
                self.save_path = self.data_dir / self.task_name / dt_time.strftime("%m%d_%H%M%S")
                self.save_path.mkdir(parents=True, exist_ok=True)
                print(f"\nSaving to {self.save_path}")

            elif state == "save":
                if self.save_path is None:
                    raise RuntimeError("Save path not set!")
                save_frame_new(self.save_path, dt_time, obs, action, ee_pos, ee_quat, frames, save_detph=self.save_depth)

            elif state == "normal":
                self.save_path = None

            else:
                raise ValueError(f"Invalid state {state}")

            obs = self.env.step(action)


if __name__ == "__main__":

    args = parse_args()
    collector = GelloDataCollector(args.hostname, args.robot_port,
                                   args.save_dir, args.task_name,
                                   args.save_depth, args.hz,)
    collector.run()
