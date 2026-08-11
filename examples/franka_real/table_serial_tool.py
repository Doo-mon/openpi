import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

import serial
import serial.tools.list_ports
import threading
import time
import sys

"""
port = "COM48" if sys.platform.startswith("win") else "/dev/ttyACM0"
baud = 115200
"""

class TableController:
    def __init__(self, port: str, baud: int = 115200):
        self.port = port
        self.baud = baud
        self.serial_port = None

    def connect(self):
        """连接串口"""
        try:
            self.serial_port = serial.Serial(self.port, self.baud, timeout=1)
            print(f"[INFO] 已连接到 {self.port}, 波特率 {self.baud}")
        except Exception as e:
            print(f"[ERROR] 串口连接失败: {e}")
            sys.exit(1)

    def disconnect(self):
        """断开串口"""
        if self.serial_port and self.serial_port.is_open:
            self.serial_port.close()
            print("[INFO] 已断开串口连接")

    def send(self, cmd: str):
        """发送指令"""
        if not self.serial_port or not self.serial_port.is_open:
            print("[WARN] 串口未连接")
            return
        try:
            self.serial_port.write((cmd + "\n").encode())
            print(f"[SEND] {cmd}")
            # 等待设备应答
            time.sleep(0.1)
            if self.serial_port.in_waiting:
                response = self.serial_port.readline().decode(errors="ignore").strip()
                print(f"[RECV] {response}")
        except Exception as e:
            print(f"[ERROR] 发送失败: {e}")


class SerialTool:
    def __init__(self, root,):
        self.root = root
        self.root.title("ORBOT串口通信工具")
        self.root.geometry("600x500")

        # 串口对象
        self.serial_port = None
        self.is_connected = False

        # 创建界面
        self.create_widgets()

        # 更新串口列表
        self.update_port_list()

    def create_widgets(self):
        # 主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 配置区域
        config_frame = ttk.LabelFrame(main_frame, text="串口配置", padding="5")
        config_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        # 串口选择
        ttk.Label(config_frame, text="串口:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.port_var = tk.StringVar()
        self.port_combo = ttk.Combobox(config_frame, textvariable=self.port_var, width=15)
        self.port_combo.grid(row=0, column=1, sticky=tk.W, padx=(0, 10))

        # 刷新串口按钮
        ttk.Button(config_frame, text="刷新", command=self.update_port_list).grid(row=0, column=2, padx=(0, 10))

        # 波特率选择
        ttk.Label(config_frame, text="波特率:").grid(row=0, column=3, sticky=tk.W, padx=(0, 5))
        self.baud_var = tk.StringVar(value="115200")
        baud_combo = ttk.Combobox(config_frame, textvariable=self.baud_var,
                                 values=["9600", "19200", "38400", "57600", "115200"], width=10)
        baud_combo.grid(row=0, column=4, sticky=tk.W, padx=(0, 10))

        # 连接按钮
        self.connect_btn = ttk.Button(config_frame, text="连接", command=self.toggle_connection)
        self.connect_btn.grid(row=0, column=5)

        # 接收区域
        receive_frame = ttk.LabelFrame(main_frame, text="接收数据", padding="5")
        receive_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10))

        # 接收文本框
        self.receive_text = scrolledtext.ScrolledText(receive_frame, height=15, width=70)
        self.receive_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # 清空接收按钮
        ttk.Button(receive_frame, text="清空接收", command=self.clear_receive).grid(row=1, column=0, pady=(5, 0))

        # 发送区域
        send_frame = ttk.LabelFrame(main_frame, text="发送数据", padding="5")
        send_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))

        # 发送输入框
        self.send_var = tk.StringVar()
        send_entry = ttk.Entry(send_frame, textvariable=self.send_var, width=50)
        send_entry.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 10))
        send_entry.bind('<Return>', self.send_data)

        # 发送按钮
        ttk.Button(send_frame, text="发送", command=self.send_data).grid(row=0, column=1)

        # 快捷命令区域
        cmd_frame = ttk.LabelFrame(main_frame, text="快捷命令", padding="5")
        cmd_frame.grid(row=3, column=0, columnspan=2, sticky=(tk.W, tk.E))

        ttk.Button(cmd_frame, text="open", command=lambda: self.send_command("open")).grid(row=0, column=0, padx=(0, 5))
        ttk.Button(cmd_frame, text="close", command=lambda: self.send_command("close")).grid(row=0, column=1, padx=(0, 5))
        ttk.Button(cmd_frame, text="清空发送", command=self.clear_send).grid(row=0, column=2)

        # 配置网格权重
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)
        receive_frame.columnconfigure(0, weight=1)
        receive_frame.rowconfigure(0, weight=1)
        send_frame.columnconfigure(0, weight=1)

    def update_port_list(self):
        """更新可用串口列表"""
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.port_combo['values'] = ports
        if ports:
            self.port_combo.set(ports[0])
        else:
            self.port_combo.set("")

    def toggle_connection(self):
        """切换连接状态"""
        if not self.is_connected:
            self.connect_serial()
        else:
            self.disconnect_serial()

    def connect_serial(self):
        """连接串口"""
        try:
            port = self.port_var.get()
            baud = int(self.baud_var.get())

            if not port:
                messagebox.showerror("错误", "请选择串口")
                return

            self.serial_port = serial.Serial(port, baud, timeout=1)
            self.is_connected = True
            self.connect_btn.config(text="断开")

            # 启动接收线程
            self.receive_thread = threading.Thread(target=self.receive_data, daemon=True)
            self.receive_thread.start()

            self.log_message(f"已连接到 {port}，波特率: {baud}")

        except Exception as e:
            messagebox.showerror("连接错误", f"无法连接到串口: {str(e)}")

    def disconnect_serial(self):
        """断开串口连接"""
        if self.serial_port:
            self.serial_port.close()
            self.serial_port = None
            self.is_connected = False
            self.connect_btn.config(text="连接")
            self.log_message("已断开连接")

    def send_data(self, event=None):
        """发送数据"""
        if not self.is_connected:
            messagebox.showwarning("警告", "请先连接串口")
            return

        data = self.send_var.get()
        if data:
            try:
                self.serial_port.write((data + '\n').encode())
                self.log_message(f"发送: {data}")
                self.send_var.set("")  # 清空输入框
            except Exception as e:
                messagebox.showerror("发送错误", f"发送失败: {str(e)}")

    def send_command(self, command):
        """发送快捷命令"""
        self.send_var.set(command)
        self.send_data()

    def receive_data(self):
        """接收数据的线程函数"""
        while self.is_connected and self.serial_port:
            try:
                if self.serial_port.in_waiting:
                    data = self.serial_port.readline().decode().strip()
                    if data:
                        self.root.after(0, self.log_message, f"接收: {data}")
                time.sleep(0.1)
            except Exception as e:
                self.root.after(0, self.log_message, f"接收错误: {str(e)}")
                break

    def log_message(self, message):
        """在接收区域显示消息"""
        timestamp = time.strftime("%H:%M:%S")
        self.receive_text.insert(tk.END, f"[{timestamp}] {message}\n")
        self.receive_text.see(tk.END)

    def clear_receive(self):
        """清空接收区域"""
        self.receive_text.delete(1.0, tk.END)

    def clear_send(self):
        """清空发送输入框"""
        self.send_var.set("")

    def on_closing(self):
        """关闭窗口时的处理"""
        if self.is_connected:
            self.disconnect_serial()
        self.root.destroy()



def main():
    root = tk.Tk()
    app = SerialTool(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


def test():
    table_port = "COM48" if sys.platform.startswith("win") else "/dev/ttyACM0"
    table_baud = 115200
    table = TableController(table_port, table_baud)

    table.connect()

    table.send("open")
    time.sleep(3)
    table.send("close")
    time.sleep(3)

    table.disconnect()

if __name__ == "__main__":
    # main()
    test()