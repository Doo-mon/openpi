import json
import time

import cv2
import numpy as np
import pyrealsense2 as rs

# import open3d as o3d # 暂时不用点云

"""
注意现在的摄像头直接返回的彩色图是 bgr 格式
"""


## 之前写的一个相机类 只支持单个摄像头 需要外部写函数适配
class Camera():
    """
    Camera class
    Need to be initialized with the width, height, and fps of the camera align_frames() should be called every frame !!!
    """
    def __init__(self, WIDTH, HEIGHT, fps, device_index=0):

        # 用于控制连接到电脑的多个摄像头
        context = rs.context()
        devices = context.query_devices()
        selected_device_serial = devices[device_index].get_info(rs.camera_info.serial_number)

        self.pipeline = rs.pipeline()

        # 启用具体的数据流，并设置每个数据流的分辨率、格式及帧率
        self.config = rs.config()
        self.config.enable_device(selected_device_serial) # 强制启用指定的摄像头

        self.config.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, fps)

        ## rs.format.bgr8 能够直接 imshow 出来正常的图像
        self.config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, fps) # rs.format.rgb8

        # 启动数据流并保存流启动后的设备配置文件（profile） 设备的详细配置信息（如摄像头序列号、内参矩阵、畸变参数）
        self.profile = self.pipeline.start(self.config)


        # 获取设备及其传感器
        # profile = self.pipeline.get_active_profile()
        # device = profile.get_device()
        # color_sensor = device.query_sensors()[1]  # 通常彩色传感器是第二个

        # # 设置白平衡为自动
        # color_sensor.set_option(rs.option.enable_auto_white_balance, 1)

        # # 或者手动设置白平衡
        # auto_white_balance = False
        # if not auto_white_balance:
        #     color_sensor.set_option(rs.option.enable_auto_white_balance, 0)
        #     color_sensor.set_option(rs.option.white_balance, 4000)  # 设置为所需的白平衡温度值，单位是 Kelvin

        self.align_to = rs.stream.color
        self.align = rs.align(self.align_to) # 在每一帧采集时，将深度数据对齐到彩色图像坐标系下，以保证像素位置一一对应

        self.aligned_frames = None
        # 预热一下 前面的帧不太稳定
        for i in range(3):
            self.align_frames()
            self.get_rgb_frame()
            time.sleep(1)

        # 相机参数
        color_intrinsics = self.intrinsics
        print("Color Camera Intrinsics:")
        print(f"fx: {color_intrinsics.fx}, fy: {color_intrinsics.fy}")
        print(f"ppx: {color_intrinsics.ppx}, ppy: {color_intrinsics.ppy}")
        print(f"width: {color_intrinsics.width}, height: {color_intrinsics.height}")


    def check_frames(self):
        return self.aligned_frames is not None

    # 每一个帧都需要调用这个函数 这个会更新类内的 aligned_frames
    # 后面那两个 get 函数直接从这个参数直接获取
    def align_frames(self):
        frames = self.pipeline.wait_for_frames()
        self.aligned_frames = self.align.process(frames)
        return self.aligned_frames


    def get_rgb_frame(self):
        color_frame = self.aligned_frames.get_color_frame()
        image_np = np.asanyarray(color_frame.get_data())
        return image_np


    def get_depth_frame(self):
        depth_frame = self.aligned_frames.get_depth_frame()
        depth = np.asanyarray(depth_frame.get_data())
        return depth

    # 像素坐标和深度值转换为世界坐标 使用深度相机的内参
    def pixel_to_world(self, u, v, dis):
        return rs.rs2_deproject_pixel_to_point(self.depth_intrinsics, pixel = [u, v], depth = dis)


    def get_pixel_to_ee(self, u, v):
        self.align_frames()
        rgb_image = self.get_rgb_frame()  # 获取 RGB 图
        depth_image = self.get_depth_frame()  # 获取深度图
        intrinsics = self.depth_intrinsics  # 相机内参
        depth_scale = self.depth_scale  # 深度缩放比例

        # 获取图像尺寸
        height, width = depth_image.shape

        # 读取深度信息并转换为实际物理单位（单位：米）
        print('depth',depth_image[v, u], depth_scale,(depth_image * depth_scale).max(),(depth_image * depth_scale).min())
        z = depth_image[v, u] * depth_scale
        valid_mask = (z > 0) & (z < 5.0)  # TODO: 过滤无效深度
        # 计算 3D 坐标
        x = (u - intrinsics.ppx) * z / intrinsics.fx
        y = (v - intrinsics.ppy) * z / intrinsics.fy
        return x, y, z


    # # 生成点云数据
    # def get_point_cloud(self, visualize=False, use_seg=True, seg=None):
    #     rgb_image = self.get_rgb_frame()  # 获取 RGB 图
    #     depth_image = self.get_depth_frame()  # 获取深度图
    #     intrinsics = self.depth_intrinsics  # 相机内参
    #     depth_scale = self.depth_scale  # 深度缩放比例

    #     # 获取图像尺寸
    #     height, width = depth_image.shape

    #     # 生成像素坐标网格
    #     u, v = np.meshgrid(np.arange(width), np.arange(height))

    #     # 读取深度信息并转换为实际物理单位（单位：米）
    #     z = depth_image * depth_scale
    #     valid_mask = (z > 0) & (z < 5.0)  # 过滤无效深度

    #     # 计算 3D 坐标
    #     x = (u - intrinsics.ppx) * z / intrinsics.fx
    #     y = (v - intrinsics.ppy) * z / intrinsics.fy

    #     # 仅保留有效的点
    #     x, y, z = x[valid_mask], y[valid_mask], z[valid_mask]

    #     # 处理颜色
    #     rgb_image = rgb_image.astype(np.float32) / 255.0  # 归一化
    #     colors = rgb_image.reshape(-1, 3)[valid_mask.ravel()]  # 仅取有效像素的颜色

    #     # 组合点云
    #     points = np.stack((x, y, z), axis=-1)

    #     # Open3D 可视化
    #     if visualize:
    #         pcd = o3d.geometry.PointCloud()
    #         pcd.points = o3d.utility.Vector3dVector(points)
    #         pcd.colors = o3d.utility.Vector3dVector(colors)
    #         o3d.visualization.draw_geometries([pcd], window_name="Point Cloud")

    #     return points, colors

    @property
    def intrinsics(self):
        color_frame = self.pipeline.wait_for_frames().get_color_frame()
        return color_frame.profile.as_video_stream_profile().intrinsics

    @property
    def depth_intrinsics(self):
        alighed_frames = self.align.process(self.pipeline.wait_for_frames())
        depth_frame = alighed_frames.get_depth_frame()
        return depth_frame.profile.as_video_stream_profile().intrinsics

    @property
    def depth_scale(self):
        return self.profile.get_device().first_depth_sensor().get_depth_scale()





## 现在采集数据时使用的相机类 支持动态数量的摄像头 但是返回的图片是以串口号为键的字典
class MultiRealSenseCapture():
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

                if depth is not None:
                    # depth_vis = visualize_depth(depth)
                    depth_vis = e(depth)
                    cv2.putText(depth_vis, fps_text, (10, 30), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
                    cv2.imshow(f"Cam {i+1} ({seriail}) Depth", depth_vis)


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


def interpolate_depth_image(depth_image: np.ndarray) -> np.ndarray:

    # 复制一份深度图像，避免修改原图
    interpolated_image = depth_image.copy()

    # 获取图像的高度和宽度
    height, width = interpolated_image.shape

    # 遍历所有像素，进行插值处理
    for i in range(1, height-1):
        for j in range(1, width-1):
            if interpolated_image[i, j] == 0:  # 找到值为0的像素
                # 获取该像素周围的邻域像素
                neighbors = [
                    interpolated_image[i-1, j],   # 上
                    interpolated_image[i+1, j],   # 下
                    interpolated_image[i, j-1],   # 左
                    interpolated_image[i, j+1]    # 右
                ]
                # 过滤掉值为0的邻居
                valid_neighbors = [x for x in neighbors if x != 0]

                # 如果邻居中有有效值，则取邻居的平均值
                if valid_neighbors:
                    interpolated_image[i, j] = int(np.mean(valid_neighbors))
                else:
                    # 如果没有有效的邻居，保持该像素值为0
                    interpolated_image[i, j] = 0

    return interpolated_image

def e(depth_image: np.ndarray, max_value: int = 400000) -> np.ndarray:

   # depth_image = interpolate_depth_image(depth_image)
    if depth_image.dtype != np.uint16:
        raise ValueError("depth_image 必须是 uint16 类型")

    # 剪裁并归一化到 0-255
    max_value = depth_image.max()
    min_value = depth_image.min()
    clipped = np.clip(depth_image, min_value, max_value)
    normalized = (clipped / max_value * 255).astype(np.uint8)
    return normalized

def visualize_depth(depth):
    depth_scaled = cv2.convertScaleAbs(depth,alpha=0.03)
    depth_colormap = cv2.applyColorMap(depth_scaled,cv2.COLORMAP_JET)
    return  depth_colormap


def test_camera():
    camera = Camera(640, 480, 60)
    while True:
        camera.align_frames()
        # 彩色图象的显示
        frame = camera.get_rgb_frame()
        # bgr_image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        bgr_image = frame
        #cv2.imshow("frame", bgr_image)
        # 深度图象的显示
        depth_frame = camera.get_depth_frame()
        #cv2.imshow("frame", depth_frame)
        depth_colored = cv2.applyColorMap(cv2.convertScaleAbs(depth_frame, alpha=0.03), cv2.COLORMAP_TURBO)
        combined = np.hstack((bgr_image, depth_colored))
        cv2.imshow("RGB + Depth", combined)

        # 点云的显示
        # camera.get_point_cloud(visualize=True)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

def test_multicamera():
    cap = MultiRealSenseCapture()
    cap.show()

if __name__=="__main__":

    # 测试摄像头
    # test_camera()
    test_multicamera()
