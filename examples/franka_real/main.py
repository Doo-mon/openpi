import dataclasses
import logging

from openpi_client import action_chunk_broker
from openpi_client import rtc as _rtc
from openpi_client import websocket_client_policy as _websocket_client_policy
from openpi_client.runtime import runtime as _runtime
from openpi_client.runtime.agents import policy_agent as _policy_agent
import tyro

from examples.franka_real import env as _env

"""
目前底层控制代码用的是 franky 接口 (ros 由于不太稳定 暂时没接上去) 使用这个需要装上 openpi_client 包

1. 自动执行模型的输出
python main.py

2. 交互模式
python main.py --args.interactive-mode

"""


@dataclasses.dataclass
class Args:
    # ==================== 服务端设置 ====================
    host: str = "127.0.0.1"
    port: int = 10000

    # ==================== Franka hardware ====================
    robot_ip: str = "192.168.3.120"
    setup_robots: bool = True

    # ==================== 调用特殊环境 ====================
    interactive_mode: bool = False  # 交互式环境 (既可以接收远端的指令 又可以接收本地的指令)
    # local_mode: bool = False # 只在本地启动环境 (用于调试)
    bench_mode: bool = False  # 启动bench的环境

    exp_mode: bool = True
    pure_exp_mode: bool = False

    # ==================== 执行任务设置 ====================
    max_hz: int = 30
    num_episodes: int = 20
    ### press 150
    ### open
    ### pull
    ### pick 200
    ### stack 600
    max_episode_steps: int = 2000
    camera_num: int = 2
    action_horizon: int = 10  # 推理的action步长

    # ==================== Real-time chunking ====================
    rtc: bool = False
    rtc_min_execution_horizon: int = 2
    rtc_initial_delay_steps: int = 4
    rtc_delay_history_size: int = 8
    rtc_delay_margin_steps: int = 0

    final_retry_times: int = 0  # 这个暂时用来控制最终尝试抓取的时候失败然后重新尝试的次数

    ### pick_block stack_block close_door press_button pull_drawer
    ### pick_object_and_put_in_twice open_drawer_and_put_in_object put_in_object_and_close_door
    ### pick_pepper_corn pick_potato_eggplant pick_carrot_cucumber
    ### bench
    task_name: str = "pick_block"  # 在 exp 模式中需要这个输入 并且会自动获取任务prompt
    task_prompt: str = "Pick up the object on the table."  # 任务的指令 (目前暂时没有很大的影响)
    motion_mode: str = "abs"  #  相对运动 rel  绝对运动 abs (相对运动的代码还有点问题 暂时都使用绝对的)

    smooth_actions: bool = False  # 是否再对policy输出的action进行插值平滑
    start_wo_reset: bool = False  # 设置为 True 表示使用当前位置继续执行
    convert_bgr_to_rgb: bool = True  # 原始保存的图像是bgr格式 开启这个会在传输给远端模型前转换成rgb格式

    # ========== 是否采用远端配置文件的信息 (启用之后下面的字段都会被覆盖) --args.use-policy-metadata ==========
    use_policy_metadata: bool = False

    action_space: str = "joint"  # 动作空间 对应策略模型的输出 joint | ee
    state_space: str = "joint"  # 状态空间  joint | ee
    use_quat: bool = False  # 是否使用四元数作为朝向表示
    cal_euler_order: str = "zyx"  # 要与数据处理时一致 默认情况下使用 zyx 的欧拉角 [yaw, pitch, roll]
    use_degrees: bool = False  # 默认是使用弧度


def main(args: Args) -> None:
    ws_client_policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
    )
    logging.info(f"Server metadata: {ws_client_policy.get_server_metadata()}")

    metadata = ws_client_policy.get_server_metadata()
    # print(" ============================ metadata ============================ ")
    # print(metadata)

    if args.use_policy_metadata:
        print("Use metadata infomation !")
        args.action_space = metadata.get("action_space", args.action_space)
        args.state_space = metadata.get("state_space", args.state_space)
        args.use_quat = metadata.get("use_quat", args.use_quat)
        args.cal_euler_order = metadata.get("cal_euler_order", args.cal_euler_order)
        args.use_degrees = metadata.get("use_degrees", args.use_degrees)

    ## franka 真机环境
    env = _env.FrankaRealEnvironment(**dataclasses.asdict(args))

    if args.rtc:
        policy = _rtc.RealTimeChunkingPolicy(
            policy=ws_client_policy,
            min_execution_horizon=args.rtc_min_execution_horizon,
            initial_delay_steps=args.rtc_initial_delay_steps,
            delay_history_size=args.rtc_delay_history_size,
            delay_margin_steps=args.rtc_delay_margin_steps,
        )
    else:
        policy = action_chunk_broker.ActionChunkBroker(
            policy=ws_client_policy,
            action_horizon=args.action_horizon,
        )
    agent = _policy_agent.PolicyAgent(policy=policy)

    # 可以用这个监控每个轨迹开始和结束时的状态
    # subscriber = _subscriber.FrankaRealSubscriber()

    # TODO: 在原openpi_client的基础上 新添加了更新agent的代码 后续代码记得同步更新
    runtime = _runtime.Runtime(
        environment=env,
        agent=agent,
        subscribers=[],
        max_hz=args.max_hz,
        num_episodes=args.num_episodes,
        max_episode_steps=args.max_episode_steps,
    )
    runtime.run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    tyro.cli(main)
