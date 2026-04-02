# Copyright {2026} {Biolyene}
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# 
# Author: {Biolyene}


import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ncps.torch import LTC
from ncps.wirings import AutoNCP
import matplotlib.pyplot as plt
from collections import deque

# ==========================================
# 1. Webots 环境与路径配置
# ==========================================
WEBOTS_HOME = r"D:\Program Files\Webots"  
SAVE_PATH = "trained_car_brain_cpg_fixed.pth" 

py_path = os.path.join(WEBOTS_HOME, 'lib', 'controller', 'python')
if py_path not in sys.path: sys.path.append(py_path)
lib_path = os.path.join(WEBOTS_HOME, 'lib', 'controller')
if os.path.exists(lib_path): os.add_dll_directory(lib_path)

from controller import Robot, Display, Keyboard

# ==========================================
# 2. SLAM 与 屏幕显示管理器
# ==========================================
class SLAMManager:
    def __init__(self, display, res=0.1):
        self.display = display
        self.res = res
        self.width = self.display.getWidth()
        self.height = self.display.getHeight()
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        self.display.setColor(0x000000)
        self.display.fillRectangle(0, 0, self.width, self.height)

    def update(self, rx, ry, ryaw, lidar_ranges, angles, is_stuck=False, mode_text=""):
        self.display.setColor(0xFFFFFF)
        for i, dist in enumerate(lidar_ranges):
            if 0.5 < dist < 3.0:
                obj_x = rx + np.cos(angles[i] + ryaw) * dist
                obj_y = ry + np.sin(angles[i] + ryaw) * dist
                gx, gy = self.world_to_grid(obj_x, obj_y)
                if 0 <= gx < self.width and 0 <= gy < self.height:
                    self.display.drawPixel(gx, gy)
        self.display.setColor(0xFF0000)
        curr_gx, curr_gy = self.world_to_grid(rx, ry)
        if 0 <= curr_gx < self.width and 0 <= curr_gy < self.height:
            self.display.drawPixel(curr_gx, curr_gy)
        if is_stuck:
            self.display.setColor(0xFFFF00)
            if 0 <= curr_gx < self.width and 0 <= curr_gy < self.height:
                self.display.fillOval(curr_gx, curr_gy, 4, 4) 
        self.display.setColor(0x000000)
        self.display.fillRectangle(0, 0, 180, 20)
        self.display.setColor(0x00FF00)
        self.display.drawText(mode_text, 5, 5)

    def world_to_grid(self, x, y):
        gx = int(x / self.res) + self.center_x
        gy = int(-y / self.res) + self.center_y
        return gx, gy

# ==========================================
# 3. 机器人与传感器初始化
# ==========================================
robot = Robot()
TIME_STEP = 32
DT = TIME_STEP / 1000.0

keyboard = robot.getKeyboard()
keyboard.enable(TIME_STEP)
display = robot.getDevice('display')
lidar = robot.getDevice('lidar'); lidar.enable(TIME_STEP)
gps = robot.getDevice('gps'); gps.enable(TIME_STEP)
imu = robot.getDevice('inertial unit'); imu.enable(TIME_STEP)
gyro = robot.getDevice('gyro'); gyro.enable(TIME_STEP)

motors = [robot.getDevice(n) for n in ['front left', 'front right', 'back left', 'back right']]
for m in motors:
    m.setPosition(float('inf'))
    m.setVelocity(0.0)

# ==========================================
# 4. 🧠 大脑 (LNN) + 🦴 脊髓 (CPG)
# ==========================================
INPUT_SIZE = 27  
wiring = AutoNCP(64, 2) 
model = LTC(INPUT_SIZE, wiring, batch_first=True)
optimizer = optim.Adam(model.parameters(), lr=0.01)
imitation_loss_fn = nn.MSELoss()

if os.path.exists(SAVE_PATH):
    try: model.load_state_dict(torch.load(SAVE_PATH)); print("[LNN] 加载成功")
    except: pass

# --- CPG 动力学模型 ---
cpg_x1, cpg_y1, cpg_x2, cpg_y2 = 0.0, 0.0, 0.0, 0.0
cpg_alpha = 10.0      
cpg_omega = 2.0 * np.pi * 2.0  
cpg_w = 1.0          
cpg_phi = np.pi      

def update_cpg(target_amp):
    global cpg_x1, cpg_y1, cpg_x2, cpg_y2
    mu = target_amp ** 2 
    r1_sq = cpg_x1**2 + cpg_y1**2
    r2_sq = cpg_x2**2 + cpg_y2**2
    
    c1 = cpg_w * (cpg_x2 * np.cos(-cpg_phi) - cpg_y2 * np.sin(-cpg_phi))
    c2 = cpg_w * (cpg_x1 * np.cos(cpg_phi) - cpg_y1 * np.sin(cpg_phi))
    
    dx1 = cpg_alpha * (mu - r1_sq) * cpg_x1 - cpg_omega * cpg_y1 + c1
    dy1 = cpg_alpha * (mu - r1_sq) * cpg_y1 + cpg_omega * cpg_x1 + c1
    dx2 = cpg_alpha * (mu - r2_sq) * cpg_x2 - cpg_omega * cpg_y2 + c2
    dy2 = cpg_alpha * (mu - r2_sq) * cpg_y2 + cpg_omega * cpg_x2 + c2
    
    cpg_x1 += dx1 * DT; cpg_y1 += dy1 * DT
    cpg_x2 += dx2 * DT; cpg_y2 += dy2 * DT
    return cpg_x1, cpg_x2

# ==========================================
# 5. 📊 实时 Matplotlib 图表初始化
# ==========================================
# 使用滑动窗口存储最近 200 帧 (约 6.4 秒) 的数据
HISTORY_LEN = 200
t_hist = deque(maxlen=HISTORY_LEN)
cpg_l_hist = deque(maxlen=HISTORY_LEN)
cpg_r_hist = deque(maxlen=HISTORY_LEN)
dist_hist = deque(maxlen=HISTORY_LEN)
amp_hist = deque(maxlen=HISTORY_LEN)

plt.ion() # 开启交互模式，非阻塞显示
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
fig.canvas.manager.set_window_title('CPG Spinal Reflex Monitor')

# 上图：CPG 输出波形 (直接加给电机的扭动值)
line_cpg_l, = ax1.plot([], [], 'b-', linewidth=2, label='Left Motor CPG Added')
line_cpg_r, = ax1.plot([], [], 'r--', linewidth=2, label='Right Motor CPG Added')
ax1.set_ylim(-6, 6)
ax1.set_ylabel('CPG Amplitude (rad/s)')
ax1.set_title('Top: CPG Output | Bottom: Environment Triggers')
ax1.legend(loc='upper right')
ax1.grid(True)

# 下图：雷达探测距离 vs CPG 触发信号
line_dist, = ax2.plot([], [], 'k-', linewidth=2, label='Front Distance (m)')
line_amp, = ax2.plot([], [], 'g-', linewidth=2, label='CPG Trigger Intention (Target Amp)')
ax2.axhline(y=0.8, color='orange', linestyle='-', linewidth=2, alpha=0.8, label='Danger Threshold (0.8m)')
ax2.set_ylim(-0.5, 6)
ax2.set_ylabel('Distance / Trigger')
ax2.set_xlabel('Time (s)')
ax2.legend(loc='upper right')
ax2.grid(True)
plt.tight_layout()

# ==========================================
# 6. 状态变量
# ==========================================
if display is not None: slam = SLAMManager(display, res=0.1)
h_state = torch.zeros(1, wiring.units) 

last_gps_pos = np.array([0.0, 0.0, 0.0])
pos_2sec_ago = np.array([0.0, 0.0, 0.0])
last_time_check = 0.0
recovery_until = 0.0
step_count = 0

smoothed_speed = 0.0
smoothed_steer = 0.0 
prev_min_front_dist = 3.0
reward_baseline = 0.0
current_mode = 'L' 

robot.step(TIME_STEP)
last_gps_pos = np.array(gps.getValues())

print("✅ 系统已启动！请把 Matplotlib 窗口拖到一旁。")
print("👉 正常驾驶：↑↓←→。故意把车开向墙壁观察波形！")

# ==========================================
# 7. 主循环
# ==========================================
while robot.step(TIME_STEP) != -1:
    curr_time = robot.getTime()
    step_count += 1
    
    # --- A. 键盘输入 ---
    key = keyboard.getKey()
    manual_speed, manual_steer = 0.0, 0.0
    
    while key != -1:
        if key == ord('L') or key == ord('l'): current_mode = 'L'
        elif key == ord('T') or key == ord('t'): current_mode = 'T'
        elif key == ord('P') or key == ord('p'): current_mode = 'P'
            
        if key == Keyboard.UP: manual_speed = 8.0     
        elif key == Keyboard.DOWN: manual_speed = -8.0  
        elif key == Keyboard.LEFT: manual_steer = 3.0  
        elif key == Keyboard.RIGHT: manual_steer = -3.0   
        key = keyboard.getKey()

    # --- B. 读取传感器 ---
    curr_gps = np.array(gps.getValues())
    if np.isnan(curr_gps).any(): curr_gps = last_gps_pos
    yaw = imu.getRollPitchYaw()[2]
    gyro_z = gyro.getValues()[2]
    
    lidar_width = lidar.getHorizontalResolution()
    lidar_layers = lidar.getNumberOfLayers()  
    lidar_fov = lidar.getFov()                
    
    raw_ranges = np.array(lidar.getRangeImage())
    raw_ranges = np.nan_to_num(raw_ranges, posinf=3.0, neginf=0.0)
    
    if len(raw_ranges) == lidar_width * lidar_layers:
        safe_ranges = np.min(raw_ranges.reshape(lidar_layers, lidar_width), axis=0)
    else: safe_ranges = np.ones(lidar_width) * 3.0

    lidar_angles = np.linspace(lidar_fov/2, -lidar_fov/2, lidar_width)
    center_idx = lidar_width // 2
    window = max(1, lidar_width // 10) 
    min_front_dist = np.min(safe_ranges[center_idx - window : center_idx + window])
    
    if min_front_dist >= 2.9 and prev_min_front_dist < 0.7 and abs(gyro_z) < 1.0:
        min_front_dist = 0.1; safe_ranges[:] = 0.1  
    prev_min_front_dist = min_front_dist 

    # --- C. 大脑感知与推理 (LNN) ---
    forward_speed = np.linalg.norm((curr_gps - last_gps_pos)[[0, 1]]) / DT
    if smoothed_speed < 0: forward_speed = -forward_speed 
    
    idx = np.linspace(0, lidar_width-1, 25).astype(int)
    lidar_input = np.clip(safe_ranges[idx] / 3.0, 0.0, 1.0) 
    
    x = np.hstack([lidar_input, [forward_speed, gyro_z]])
    x_tensor = torch.as_tensor(x, dtype=torch.float32).view(1, 1, -1)
    
    prediction, h_state = model(x_tensor, h_state)
    h_state = h_state.detach().clone()

    # --- D. 大脑决策 ---
    is_stuck = False
    if current_mode in ['T', 'P']:
        if min_front_dist < 0.65 and recovery_until < curr_time:
            is_stuck = True; recovery_until = curr_time + 1.5  
        elif curr_time - last_time_check >= 2.0:
            if np.linalg.norm(curr_gps - pos_2sec_ago) < 0.3 and recovery_until < curr_time:
                is_stuck = True; recovery_until = curr_time + 2.5 
            pos_2sec_ago = np.copy(curr_gps); last_time_check = curr_time

    target_speed, target_steer = 0.0, 0.0

    if current_mode == 'L':
        mode_str = "Mode: [L] Learn"
        target_speed, target_steer = manual_speed, manual_steer
        target = torch.tensor([[[manual_speed, manual_steer]]], dtype=torch.float32)
        loss = imitation_loss_fn(prediction, target)
        optimizer.zero_grad(); loss.backward(); optimizer.step()

    elif current_mode == 'T':
        mode_str = "Mode: [T] AI Train"
        reward = 0.0
        if min_front_dist > 1.5: reward += forward_speed * 2.0
        else: reward -= (1.5 - min_front_dist) * 15.0
        if is_stuck: reward -= 50.0; reward_baseline = -20.0 

        reward_baseline = 0.95 * reward_baseline + 0.05 * reward
        advantage = reward - reward_baseline

        action_std = torch.tensor([0.5, 0.2]) 
        dist = torch.distributions.Normal(prediction[0, 0], action_std)
        action = dist.sample() 

        if curr_time < recovery_until:
            target_speed, target_steer = -5.0, 3.0 
            h_state = torch.zeros(1, wiring.units)
        else:
            target_speed = torch.clamp(action[0], -10.0, 10.0).item()
            target_steer = torch.clamp(action[1], -5.0, 5.0).item() 
            loss = -dist.log_prob(action).sum() * advantage 
            optimizer.zero_grad(); loss.backward(); optimizer.step()

    elif current_mode == 'P':
        mode_str = "Mode: [P] Auto Run"
        if curr_time < recovery_until:
            target_speed, target_steer = -5.0, 3.0 
            h_state = torch.zeros(1, wiring.units) 
        else:
            target_speed = torch.clamp(prediction[0, 0, 0], -10.0, 10.0).item()
            target_steer = torch.clamp(prediction[0, 0, 1], -5.0, 5.0).item()

    # ==========================================
    # 🌟 E. 核心融合与 CPG 更新
    # ==========================================
    smoothed_speed = 0.8 * smoothed_speed + 0.2 * target_speed
    smoothed_steer = 0.8 * smoothed_steer + 0.2 * target_steer

    # 脊髓反射逻辑：靠近墙壁 (<0.8m) 或卡死自救期间，强制触发 CPG
    cpg_target_amp = 0.0
    if min_front_dist < 0.8 or curr_time < recovery_until:
        cpg_target_amp = 5.0  # 触发挣扎
        mode_str += " [CPG ACTIVE!]" 
        
    cpg_out_left, cpg_out_right = update_cpg(cpg_target_amp)

    left_motor_cmd = smoothed_speed - smoothed_steer + cpg_out_left
    right_motor_cmd = smoothed_speed + smoothed_steer + cpg_out_right

    motors[0].setVelocity(left_motor_cmd) 
    motors[1].setVelocity(right_motor_cmd) 
    motors[2].setVelocity(left_motor_cmd) 
    motors[3].setVelocity(right_motor_cmd)

    # ==========================================
    # 📈 F. 实时图表数据更新与渲染
    # ==========================================
    t_hist.append(curr_time)
    cpg_l_hist.append(cpg_out_left)
    cpg_r_hist.append(cpg_out_right)
    dist_hist.append(min_front_dist)
    amp_hist.append(cpg_target_amp)

    # 每 5 帧刷新一次图表 (避免拖慢仿真器)
    if step_count % 5 == 0 and len(t_hist) > 1:
        curr_t_list = list(t_hist)
        
        # 更新波形数据
        line_cpg_l.set_data(curr_t_list, list(cpg_l_hist))
        line_cpg_r.set_data(curr_t_list, list(cpg_r_hist))
        line_dist.set_data(curr_t_list, list(dist_hist))
        line_amp.set_data(curr_t_list, list(amp_hist))
        
        # 动态滚动 X 轴
        ax1.set_xlim(curr_t_list[0], curr_t_list[-1])
        ax2.set_xlim(curr_t_list[0], curr_t_list[-1])
        
        # 让 matplotlib 立即重绘
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    # --- G. 屏幕刷新与保存 ---
    if display is not None:
        slam.update(curr_gps[0], curr_gps[1], yaw, safe_ranges, lidar_angles, is_stuck, mode_str)

    if step_count % 1000 == 0 and current_mode in ['L', 'T']:
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"[{curr_time:.1f}s] 模型已保存...")

    last_gps_pos = curr_gps