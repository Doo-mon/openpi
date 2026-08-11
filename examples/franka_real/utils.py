### 设定相机参数 real_env.py
WIDTH = 640
HEIGHT = 480
FPS = 60

### 设定一些常用位姿 franky_robot.py
HOME_JOINTS = [-0.06173697, -0.82587762, 0.04173763, -2.45493389, 0.0306236,  1.62901584, 0.75014108]
HOME_EE_T = [0.30, 0.00, 0.45]
HOME_EE_Q = [1.00 , 0.00 , 0.00 , 0.00] # 朝下的
HOME_EE_POSE = HOME_EE_T + HOME_EE_Q

## 二层抓取位姿
FLOOR_2_CATCH_JOINTS =[-0.01962077, -1.14009025, 0.00320194, -2.55371966, -0.01871825, 2.80510829, 0.79554693]

## 采集数据时的初始抓取位姿
START_JOINTS = [ 0.10541233, -0.62125134, -0.17258245, -1.85871562, -0.15030898 , 1.75584733, 0.77609249]

TASK_DICT = {
    "test": "Do something",

    "bench": "Pick up the red block.",

    "pick_block": "Pick up the red block on the table.",
    "stack_block": "Pick up the red block and stack on the green block.",
    "close_door": "Close the microwave oven door.",
    "press_button": "Press the green button.",
    "pull_drawer": "Pull out the top drawer",

    "pick_object_and_put_in_twice":"Pick up the red and orange cubes in turn and place them in the green dish.",
    "open_drawer_and_put_in_object":"Open the top drawer and pick up the red cube and put it in.",
    "put_in_object_and_close_door":"Pick up the red plate, put it in the microwave, and close the door.",

    "pick_pepper_corn": "Pick up the red pepper and yellow corn in turn and place them in the green dish.",
    "pick_carrot_cucumber": "Pick up the orange carrot and green cucumber in turn and place them in the green dish.",
    "pick_potato_eggplant":"Pick up the yellow potato and purple eggplant in turn and place them in the green dish.",
}



### 根据任务设定初始位置 目前是用第一个条轨迹的初始帧数据确定的 TODO: 后面可以考虑改成所有数据的平均值
START_DICT = {
    "bench": [ 0.01196606,  0.03183568, -0.03435138, -1.73851228, -0.02433222, 1.75799072,  0.61994916],

    "pick_block": [ 0.16827892,  0.3525368 , -0.04366834, -1.70639706, -0.00772997, 2.11010814,  0.93295145],
    "stack_block": [0.01568721,  0.3140448 ,  0.02228968, -1.80577433, -0.14529622, 2.21245217,  0.90476668],
    "close_door": [ 0.0165238 , -0.35451612,  0.0438627 , -2.3057313 ,  0.02542426, 2.01724601,  0.87635297],
    "press_button": [-0.06348207,  0.31653088,  0.14615524, -1.80771947, -0.17992155, 2.26712155,  0.88620108],
    "pull_drawer": [0.0166384 , -0.06620191,  0.06757375, -2.16296339,  0.00855661, 2.21537614,  0.95332056],

    "pick_object_and_put_in_twice": [0.01622854,  0.1165894 , -0.02349837, -1.95228028, -0.06604896, 2.24482226,  0.71551383],
    "open_drawer_and_put_in_object": [0.01176581,  0.0992144 ,  0.02068069, -2.03903222, -0.03717709, 2.23124623,  0.83378464],
    "put_in_object_and_close_door": [ 8.24467071e-02, -2.00090432e-01, -7.72820946e-02,-2.37379879, -1.11529364e-03 , 2.26884482e+00, 0.812216033e-01],

    "pick_pepper_corn":[ 0.07396665, -0.10731954, -0.08831125, -2.26406956, -0.06101337, 2.18739724,  0.75511277],
    "pick_carrot_cucumber":[ 0.07396665, -0.10731954, -0.08831125, -2.26406956, -0.06101337, 2.18739724,  0.75511277],
    "pick_potato_eggplant":[ 0.07396665, -0.10731954, -0.08831125, -2.26406956, -0.06101337, 2.18739724,  0.75511277],
}




### 设定机械臂一些移动限制 franky_robot.py (也可以参考设置更细节的约束)
ROBOT_SPEED_FACTOR = 0.1
GRIPPER_SPEED = 0.03 # [m/s] 夹爪的移动速度
GRIPPER_FORCE = 15.0 # [N] 夹爪的抓取力量
# self.robot.translation_velocity_limit.set(3.0)
# self.robot.rotation_velocity_limit.set(2.5)
# self.robot.elbow_velocity_limit.set(2.62)
# self.robot.translation_acceleration_limit.set(9.0)
# self.robot.rotation_acceleration_limit.set(17.0)
# self.robot.elbow_acceleration_limit.set(10.0)
# self.robot.translation_jerk_limit.set(4500.0)
# self.robot.rotation_jerk_limit.set(8500.0)
# self.robot.elbow_jerk_limit.set(5000.0)
# self.robot.joint_velocity_limit.set([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26])
# self.robot.joint_acceleration_limit.set([10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0])
# self.robot.joint_jerk_limit.set([5000.0, 5000.0, 5000.0, 5000.0, 5000.0, 5000.0, 5000.0])


### 设置一些约束
# DT = 0.001