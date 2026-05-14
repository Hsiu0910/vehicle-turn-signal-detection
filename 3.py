#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import csv
import math
from collections import deque
from ultralytics import YOLO
import time
from collections import defaultdict
from dataclasses import dataclass
import os

# ========== ⚙️ 初始化 YOLO 與攝影機 ==========

MODEL_PATH = r"/Users/hsiu/Desktop/project/best-1.pt"
CAM_INDEX = 0
CONF_TH = 0.6  # 偵測門檻

# [PERF] 降載參數(預設關閉)
DETECT_EVERY = 1  # 每幀都執行 YOLO;設為 5 則每 5 幀執行一次
USE_ROI_GATE = False  # ROI 閘門(預設關閉)
ROI_MAX_SHIFT = 120  # ROI 閘門:最大允許位移(像素)

# 🔧 Mac CPU 環境修正:完全禁用模型融合
os.environ['YOLO_VERBOSE'] = 'False'

model = YOLO(MODEL_PATH)

# 關鍵修正:覆蓋模型的 fuse 方法,使其不執行任何操作
if hasattr(model, 'model'):
    model.model.fuse = lambda *args, **kwargs: model.model
    # 同時設置模型不使用半精度
    try:
        model.model.float()
    except Exception:
        pass

cap = cv2.VideoCapture(CAM_INDEX)
# 一些後端不支援 BUFFERSIZE,失敗也沒關係
try:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
except Exception:
    pass

# 獲取實際 FPS
actual_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
if actual_fps <= 0:
    actual_fps = 30.0  # 預設值
print(f"📹 攝影機 FPS: {actual_fps:.1f}")

# ========== 🔲 透視校正設定 ==========

perspective_points = []
setting_perspective = True
perspective_matrix = None
real_width = None
real_height = None
show_perspective = False  # 按 p 切換顯示 warp 畫面

print("🔧 由於攝影機是斜後上方角度,建議先進行透視校正")
print("📐 請依序點選地面上一個矩形的四個角點(順時針):")
print("   1. 左上角  2. 右上角  3. 右下角  4. 左下角")
print("💡 建議選擇地面上的矩形膠帶框或磁磚")
print("🖱️  左鍵:新增點  |  滑鼠滾輪:刪除最後一個點  |  R:全部重設  |  S:跳過")

def perspective_mouse_callback(event, x, y, flags, param):
    global perspective_points, setting_perspective
    if event == cv2.EVENT_LBUTTONDOWN and len(perspective_points) < 4 and setting_perspective:
        perspective_points.append((x, y))
        print(f"已選擇第 {len(perspective_points)} 個角點: ({x}, {y})")
    elif event == cv2.EVENT_MOUSEWHEEL and len(perspective_points) > 0 and setting_perspective:
        removed_point = perspective_points.pop()
        print(f"已刪除點: {removed_point},目前剩餘 {len(perspective_points)} 個點")

cv2.namedWindow("Set Perspective", cv2.WINDOW_NORMAL)
cv2.setMouseCallback("Set Perspective", perspective_mouse_callback)

while setting_perspective:
    ret, frame = cap.read()
    if not ret:
        print("❌ 無法讀取攝影機畫面")
        break

    tmp = frame.copy()

    # 繪製已選擇的點
    labels = ["topleft", "topright", "bottomright", "bottomleft"]
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]
    for i, pt in enumerate(perspective_points):
        cv2.circle(tmp, pt, 8, colors[i], -1)
        cv2.putText(tmp, f"{i+1}:{labels[i]}", (pt[0]+10, pt[1]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)

    # 如果有足夠的點,畫出多邊形
    if len(perspective_points) >= 2:
        points = np.array(perspective_points, np.int32)
        cv2.polylines(tmp, [points], len(perspective_points) == 4, (255, 255, 255), 2)

    if len(perspective_points) == 4:
        cv2.putText(tmp, "Press ENTER to confirm, R to reset, S to skip",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    else:
        cv2.putText(tmp, f"Please click {4-len(perspective_points)} more corner(s)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(tmp, "Mouse wheel: undo last point | S: skip | R: reset",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("Set Perspective", tmp)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        setting_perspective = False
        perspective_points = []
        break
    elif key == ord('r'):  # 重設
        perspective_points = []
        print("🔄 重設透視校正點選")
    elif key == ord('s'):  # 跳過透視校正
        perspective_points = []
        setting_perspective = False
        print("⏭️ 跳過透視校正")
    elif key == 13 and len(perspective_points) == 4:  # Enter
        setting_perspective = False

cv2.destroyWindow("Set Perspective")

# 建立透視變換矩陣(若有)
if len(perspective_points) == 4:
    # 詢問實際矩形大小(cm)
    try:
        real_width = float(input("寬度(cm):"))
        real_height = float(input("長度(cm):"))
    except Exception:
        real_width = 30.0
        real_height = 60.0
        print("⚠️ 讀取尺寸失敗,改用預設 30x60 cm")

    # 來源點(你點選的四個角)
    src_points = np.float32(perspective_points)

    # 目標點(校正後的矩形,使用實際比例;放大 2 倍便於觀察)
    dst_points = np.float32([
        [0, 0],
        [real_width * 2, 0],
        [real_width * 2, real_height * 2],
        [0, real_height * 2]
    ])

    perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
    scaling_ratio = 1.0 / 2.0  # 放大 2 倍 → 0.5 cm/px
    print(f"✅ 透視校正已設定,比例尺: {scaling_ratio} cm/px")
else:
    # 原始的比例尺設定方法(兩點量尺)
    scaling_ratio = None
    scale_points = []
    setting_scale = True

    print("📏 請滑鼠點擊畫面上兩點,代表一段真實距離(建議選擇地面上的膠帶)")
    print("💡 提示:選擇較長的距離可以提高精度")
    print("🖱️  左鍵:新增點  |  滑鼠滾輪:刪除最後一個點  |  R:重設")

    def scale_mouse_callback(event, x, y, flags, param):
        global scale_points, setting_scale
        if event == cv2.EVENT_LBUTTONDOWN and len(scale_points) < 2 and setting_scale:
            scale_points.append((x, y))
            print(f"已選擇點 {len(scale_points)}: ({x}, {y})")
        elif event == cv2.EVENT_MOUSEWHEEL and len(scale_points) > 0 and setting_scale:
            removed_point = scale_points.pop()
            print(f"已刪除點: {removed_point},目前剩餘 {len(scale_points)} 個點")

    cv2.namedWindow("Set Scale", cv2.WINDOW_NORMAL)
    cv2.setMouseCallback("Set Scale", scale_mouse_callback)

    while setting_scale:
        ret, frame = cap.read()
        if not ret:
            break

        tmp = frame.copy()
        for i, pt in enumerate(scale_points):
            cv2.circle(tmp, pt, 8, (0, 0, 255), -1)
            cv2.putText(tmp, f"P{i+1}", (pt[0]+10, pt[1]-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if len(scale_points) == 2:
            cv2.line(tmp, scale_points[0], scale_points[1], (0, 255, 0), 3)
            dx = scale_points[0][0] - scale_points[1][0]
            dy = scale_points[0][1] - scale_points[1][1]
            pixel_distance = math.hypot(dx, dy)

            mid_x = int((scale_points[0][0] + scale_points[1][0]) / 2)
            mid_y = int((scale_points[0][1] + scale_points[1][1]) / 2)
            cv2.putText(tmp, f"{pixel_distance:.1f} pixels",
                        (mid_x, mid_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            cv2.putText(tmp, "Press ENTER to confirm, R to reset",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        else:
            cv2.putText(tmp, f"Please click {2-len(scale_points)} more point(s)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(tmp, "Mouse wheel: undo last point | R: reset",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Set Scale", tmp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            setting_scale = False
            scale_points = []
            break
        elif key == ord('r'):
            scale_points = []
            print("🔄 重設比例尺點選")
        elif key == 13 and len(scale_points) == 2:
            setting_scale = False

    cv2.destroyWindow("Set Scale")

    if len(scale_points) != 2:
        print("❌ 未正確設定比例尺")
        cap.release()
        cv2.destroyAllWindows()
        raise SystemExit

    while True:
        try:
            true_length_cm = float(input("請輸入你剛剛點的兩點之間真實距離(單位 cm):"))
            if true_length_cm > 0:
                break
            else:
                print("⚠️ 請輸入正數")
        except ValueError:
            print("⚠️ 請輸入有效數字")

    dx = scale_points[0][0] - scale_points[1][0]
    dy = scale_points[0][1] - scale_points[1][1]
    pixel_distance = math.hypot(dx, dy)
    scaling_ratio = true_length_cm / pixel_distance

    print(f"📏 計算完成:{pixel_distance:.2f} 像素 = {true_length_cm} cm")
    print(f"📐 比例尺 = {scaling_ratio:.4f} cm/像素")

# ========== 🔧 1D 橫向運動分析參數 ==========
# [LATERAL-ONLY]

class LateralMotionTracker:
    """純 1D 橫向運動追蹤(只依據 cx)"""
    
    def __init__(self, scaling_ratio):
        self.scaling_ratio = scaling_ratio

        # [LATERAL-ONLY] 只記錄 cx 序列
        self.cx_history = deque(maxlen=15)
        self.vx_history = deque(maxlen=8)
        self.ax_history = deque(maxlen=8)

        # EMA 平滑參數
        self.alpha = 0.2
        self.smoothed_vx = 0.0
        self.smoothed_ax = 0.0

        # [LATERAL-ONLY] 1D 蛇行偵測門檻
        self.ax_threshold = 150  # cm/s²,|ax| > 此值為高加速度
        self.min_speed_for_detection = 5  # cm/s

        self.snake_history = deque(maxlen=30)
        self.confidence_threshold = 5

        self.stable_count = 0

        # [REAL-DT] 實測時間追蹤
        self.frames_without_detection = 0
        self.max_time_without_detection = 2.0  # 秒
        self.last_detection_time = None
        self.is_fresh_track = True

    def reset_tracker(self):
        """重設追蹤器"""
        self.cx_history.clear()
        self.vx_history.clear()
        self.ax_history.clear()
        self.smoothed_vx = 0.0
        self.smoothed_ax = 0.0
        self.snake_history.clear()
        self.stable_count = 0
        self.frames_without_detection = 0
        self.last_detection_time = None
        self.is_fresh_track = True
        print("🔄 追蹤器已重設 - 偵測到新車輛")

    def vehicle_lost(self, current_time):
        """更新遺失計數"""
        # [REAL-DT] 使用實際時間判斷是否重設
        if self.last_detection_time is not None:
            time_since_last = current_time - self.last_detection_time
            if time_since_last >= self.max_time_without_detection:
                self.reset_tracker()
                return True
        return False

    def update(self, cx, cy, dt, current_time):
        """
        [LATERAL-ONLY] 只依據 cx 計算橫向運動學
        [REAL-DT] 使用實測 dt 計算速度與加速度
        
        輸出:(lateral_cm, vx_cmps, ax_cmps2, status)
        """
        # [REAL-DT] 更新最後偵測時間
        was_lost = (self.last_detection_time is not None and 
                    current_time - self.last_detection_time >= self.max_time_without_detection)
        self.last_detection_time = current_time
        self.frames_without_detection = 0

        if was_lost and len(self.cx_history) > 0:
            self.reset_tracker()

        self.cx_history.append(cx)

        if self.is_fresh_track and len(self.cx_history) >= 3:
            self.is_fresh_track = False

        if len(self.cx_history) < 3:
            return 0.0, 0.0, 0.0, "INITIALIZING"

        # [LATERAL-ONLY] 使用 3 幀前的 cx 計算橫向位移(k=2 幀差)
        prev_cx = self.cx_history[-3]
        dpx = cx - prev_cx
        dpixel = abs(dpx)
        # [REAL-DT] 使用實測 dt 計算有效時間間隔
        effective_dt = dt * 2  # k=2 幀差

        if dpixel < 3:
            lateral_cm = 0.0
            vx = 0.0
            ax = 0.0
            self.stable_count += 1
        else:
            # [LATERAL-ONLY] 帶符號的橫向位移
            lateral_cm = dpx * self.scaling_ratio

            # [LATERAL-ONLY] 橫向速度(cm/s)
            # [REAL-DT] 使用實測 effective_dt
            vx = lateral_cm / effective_dt if effective_dt > 0 else 0.0

            # EMA 平滑
            if self.smoothed_vx == 0:
                self.smoothed_vx = vx
            else:
                self.smoothed_vx = self.alpha * vx + (1 - self.alpha) * self.smoothed_vx

            # [LATERAL-ONLY] 橫向加速度(cm/s²)
            if len(self.vx_history) >= 2:
                recent_vx = list(self.vx_history)[-3:] + [self.smoothed_vx]
                if len(recent_vx) >= 2:
                    # [REAL-DT] 使用實測 effective_dt
                    time_span = effective_dt * (len(recent_vx) - 1)
                    ax = (recent_vx[-1] - recent_vx[0]) / time_span if time_span > 0 else 0.0
                    if self.smoothed_ax == 0:
                        self.smoothed_ax = ax
                    else:
                        self.smoothed_ax = self.alpha * ax + (1 - self.alpha) * self.smoothed_ax
                else:
                    ax = 0.0
            else:
                ax = 0.0
                self.smoothed_ax = 0.0

            self.stable_count = 0

        self.vx_history.append(self.smoothed_vx)
        self.ax_history.append(self.smoothed_ax)

        # [LATERAL-ONLY] 蛇行偵測
        if abs(self.smoothed_vx) > self.min_speed_for_detection:
            status = self._detect_lateral_snaking()
        else:
            status = "SLOW_SPEED"

        return lateral_cm, self.smoothed_vx, self.smoothed_ax, status

    def _detect_lateral_snaking(self):
        """
        [LATERAL-ONLY] 1D 蛇行偵測:
        依據 |ax| 大幅值、正負切換頻率、短窗變異係數
        """
        snake_score = 0

        if len(self.ax_history) < 5:
            return "ANALYZING"

        # 指標 1:近期 |ax| > threshold 的次數
        recent_ax = list(self.ax_history)[-5:]
        high_acc_count = sum(1 for a in recent_ax if abs(a) > self.ax_threshold)
        if high_acc_count >= 2:
            snake_score += 2
        elif high_acc_count >= 1:
            snake_score += 1

        # 指標 2:正負切換頻率
        if len(self.ax_history) >= 5:
            recent_ax = list(self.ax_history)[-6:]
            sign_changes = 0
            for i in range(1, len(recent_ax)):
                if recent_ax[i] * recent_ax[i - 1] < 0:  # 符號改變
                    sign_changes += 1
            if sign_changes >= 2:
                snake_score += 2
            elif sign_changes >= 1:
                snake_score += 1

        # 指標 3:短窗變異係數(vx)
        if len(self.vx_history) >= 6:
            speeds = list(self.vx_history)[-6:]
            speed_mean = abs(np.mean(speeds))
            speed_std = float(np.std(speeds))
            if speed_mean > self.min_speed_for_detection:
                variation_coeff = speed_std / (speed_mean + 1e-6)
                if variation_coeff > 0.4:
                    snake_score += 1

        self.snake_history.append(snake_score)

        # 綜合評判
        recent_scores = list(self.snake_history)[-10:]
        high_score_count = sum(1 for score in recent_scores if score >= 2)
        total_score = sum(recent_scores)

        if high_score_count >= 3 and total_score >= 15:
            return "SNAKING"
        elif high_score_count >= 2 or total_score >= 8:
            return "SUSPICIOUS"
        else:
            return "NORMAL"

# [LATERAL-ONLY] 初始化追蹤器
tracker = LateralMotionTracker(scaling_ratio)

# ========== 📝 寫入 CSV 準備 ==========

csv_file = open("motion_analysis.csv", mode="w", newline="", encoding="utf-8")
csv_writer = csv.writer(csv_file)
# [LATERAL-ONLY] 修改 CSV 欄位:移除 distance,改用 lateral_cm、vx_cmps、ax_cmps2
csv_writer.writerow(["frame_id", "timestamp", "cx", "cy", "lateral_cm", "vx_cmps", "ax_cmps2", "status"])

# ========== 🎬 主循環 ==========

print("🚗 開始追蹤與分析車輛橫向運動...")
print("按 'q' 退出, 按 's' 截圖, 按 'p' 切換透視校正顯示")

frame_id = 0
start_time = time.time()
# [REAL-DT] 使用 perf_counter 計算實際幀間隔
prev_time = time.perf_counter()
# [PERF] 降載相關變數
last_cx, last_cy = None, None
detect_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # [REAL-DT] 計算實際幀間隔
    current_perf_time = time.perf_counter()
    dt = current_perf_time - prev_time
    prev_time = current_perf_time
    
    current_time = time.time() - start_time

    # [DISPLAY-WARP-ONLY] 建立顯示用畫面副本
    disp = frame.copy()
    
    # [DISPLAY-WARP-ONLY] 透視校正僅用於顯示
    if perspective_matrix is not None and show_perspective:
        if real_width is not None and real_height is not None:
            out_w = max(320, int(real_width * 4))
            out_h = max(240, int(real_height * 4))
        else:
            h, w = frame.shape[:2]
            out_w, out_h = w, h
        disp = cv2.warpPerspective(disp, perspective_matrix, (out_w, out_h))

    # [PERF] 降載邏輯:每 DETECT_EVERY 幀執行一次 YOLO
    detect_counter += 1
    should_detect = (detect_counter % DETECT_EVERY == 0)
    
    status = "NO_VEHICLE"
    motion_info = ("", "", "")
    vehicle_detected = False
    cx, cy = None, None

    if should_detect:
        # YOLO 偵測(始終在原始 frame 上執行)
        results = model(frame, verbose=False)[0]

        # 只處理第一個符合條件的框
        for r in results.boxes:
            conf = float(r.conf[0].item()) if hasattr(r.conf, "numel") else float(r.conf)
            if conf < CONF_TH:
                continue

            label_idx = int(r.cls[0].item()) if hasattr(r.cls, "numel") else int(r.cls)
            label = model.names.get(label_idx, str(label_idx))
            if label != 'vehicle':
                continue

            x1, y1, x2, y2 = map(int, r.xyxy[0].tolist())
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # [ROI-GATE] ROI 閘門檢查(可選)
            if USE_ROI_GATE and last_cx is not None:
                if abs(cx - last_cx) > ROI_MAX_SHIFT:
                    continue  # 跳過位移過大的候選框

            vehicle_detected = True
            last_cx, last_cy = cx, cy
            break  # 只處理第一個合格框
    else:
        # [PERF] 非偵測幀:使用線性外推
        if last_cx is not None and len(tracker.cx_history) >= 2:
            cx_list = list(tracker.cx_history)
            if len(cx_list) >= 2:
                cx = cx_list[-1] + (cx_list[-1] - cx_list[-2])
                cy = last_cy
                vehicle_detected = True

    # 處理偵測到的車輛
    if vehicle_detected and cx is not None and cy is not None:
        # [LATERAL-ONLY] [REAL-DT] 更新:只依據 cx 計算 1D 運動,使用實測 dt
        lateral_cm, vx, ax, status = tracker.update(cx, cy, dt, current_time)
        motion_info = (f"{lateral_cm:.1f}cm", f"{vx:.1f}cm/s", f"{ax:.1f}cm/s²")

        # [LATERAL-ONLY] 寫入 CSV
        csv_writer.writerow([frame_id, current_time, cx, cy, lateral_cm, vx, ax, status])

        # 顏色對應狀態
        color_map = {
            "NORMAL": (0, 255, 0),
            "SUSPICIOUS": (0, 165, 255),
            "SNAKING": (0, 0, 255),
            "SLOW_SPEED": (128, 128, 128),
            "ANALYZING": (255, 255, 0),
            "INITIALIZING": (255, 0, 255)
        }
        color = color_map.get(status, (0, 255, 0))

        # [DISPLAY-WARP-ONLY] 在顯示畫面上繪製(如果有透視變換,座標需轉換)
        if perspective_matrix is not None and show_perspective:
            # 將原始座標轉換到透視校正後的座標
            pt = np.array([[[cx, cy]]], dtype=np.float32)
            pt_transformed = cv2.perspectiveTransform(pt, perspective_matrix)
            disp_cx = int(pt_transformed[0][0][0])
            disp_cy = int(pt_transformed[0][0][1])
            
            # 繪製邊界框(需要轉換四個角點)
            # 由於我們沒有原始 bbox,這裡簡化為只繪製中心點和軌跡
            cv2.circle(disp, (disp_cx, disp_cy), 6, color, -1)
            cv2.putText(disp, f"({cx},{cy})", (disp_cx + 10, disp_cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        else:
            # 無透視變換或未啟用:直接在原始座標繪製
            # 注意:這裡我們沒有 bbox 資訊(在降載模式的外推幀),所以只繪製中心點
            if should_detect and 'r' in locals():
                x1, y1, x2, y2 = map(int, r.xyxy[0].tolist())
                cv2.rectangle(disp, (x1, y1), (x2, y2), color, 2)
            cv2.circle(disp, (cx, cy), 6, color, -1)
            cv2.putText(disp, f"({cx},{cy})", (cx + 10, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # [LATERAL-ONLY] 繪製簡化軌跡(只在 cx 軸上)
        if len(tracker.cx_history) > 1:
            cx_points = list(tracker.cx_history)
            if not (tracker.is_fresh_track and len(cx_points) < 5):
                for i in range(1, len(cx_points)):
                    alpha = i / len(cx_points)
                    pt1_cx = cx_points[i-1]
                    pt2_cx = cx_points[i]
                    
                    # [DISPLAY-WARP-ONLY] 如果有透視變換且已啟用,轉換軌跡點座標
                    if perspective_matrix is not None and show_perspective:
                        pt1_arr = np.array([[[pt1_cx, cy]]], dtype=np.float32)
                        pt2_arr = np.array([[[pt2_cx, cy]]], dtype=np.float32)
                        pt1_trans = cv2.perspectiveTransform(pt1_arr, perspective_matrix)
                        pt2_trans = cv2.perspectiveTransform(pt2_arr, perspective_matrix)
                        pt1 = (int(pt1_trans[0][0][0]), int(pt1_trans[0][0][1]))
                        pt2 = (int(pt2_trans[0][0][0]), int(pt2_trans[0][0][1]))
                    else:
                        pt1 = (pt1_cx, cy)
                        pt2 = (pt2_cx, cy)
                    
                    cv2.line(disp, pt1, pt2, (255, int(255 * alpha), 0), 2)

    # 沒偵測到車輛 → 更新遺失計數
    if not vehicle_detected:
        tracker_reset = tracker.vehicle_lost(current_time)
        if tracker_reset:
            status = "VEHICLE_LOST_RESET"

    # 顯示狀態資訊
    if vehicle_detected:
        color_map = {
            "NORMAL": (0, 255, 0),
            "SUSPICIOUS": (0, 165, 255),
            "SNAKING": (0, 0, 255),
            "SLOW_SPEED": (128, 128, 128),
            "ANALYZING": (255, 255, 0),
            "INITIALIZING": (255, 0, 255)
        }
        status_color = color_map.get(status, (0, 255, 0))
        cv2.putText(disp, f"Status: {status}", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

        if motion_info[0]:
            # [LATERAL-ONLY] 顯示橫向運動資訊
            cv2.putText(disp, f"Lateral: {motion_info[0]}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(disp, f"Vx: {motion_info[1]}", (30, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(disp, f"Ax: {motion_info[2]}", (30, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        track_status = "FRESH" if tracker.is_fresh_track else "STABLE"
        cv2.putText(disp, f"Track: {len(tracker.cx_history)}/15 ({track_status})",
                    (30, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # [REAL-DT] 顯示實際 dt
        cv2.putText(disp, f"dt: {dt*1000:.1f}ms", (30, 160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    else:
        cv2.putText(disp, "No Vehicle Detected", (30, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (128, 128, 128), 2)
        if tracker.last_detection_time is not None:
            time_since = current_time - tracker.last_detection_time
            cv2.putText(disp,
                        f"Time without detection: {time_since:.1f}s/{tracker.max_time_without_detection}s",
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # 顯示比例尺和透視校正資訊
    info_text = f"Scale: {scaling_ratio:.4f} cm/px"
    if perspective_matrix is not None:
        info_text += f" | Perspective: {'ON' if show_perspective else 'OFF'}"
    # [PERF] 顯示降載資訊
    if DETECT_EVERY > 1:
        info_text += f" | Detect: 1/{DETECT_EVERY}"
    cv2.putText(disp, info_text, (30, disp.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Motion Analysis", disp)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        cv2.imwrite(f"screenshot_{frame_id}.jpg", disp)
        print(f"📸 已儲存截圖: screenshot_{frame_id}.jpg")
    elif key == ord('p') and perspective_matrix is not None:
        show_perspective = not show_perspective
        print(f"🔄 透視校正顯示: {'開啟' if show_perspective else '關閉'}")

    frame_id += 1

# ========== 🧹 清理資源 ==========

cap.release()
csv_file.close()
cv2.destroyAllWindows()

print("✅ 分析完成,資料已寫入 motion_analysis.csv")
print(f"📊 總共處理了 {frame_id} 幀畫面")

# ========== 🚦 轉向燈偵測部分 ==========

# 你的 best.pt 路徑(寫死)
MODEL_PATH_TURN = "/Users/hsiu/Desktop/project/best.pt"   # ←改成你的
DEVICE = "cpu"  # mac 沒 CUDA

# 你資料集中可能的命名(會自動模糊比對)
ALIASES = dict(
    car=["car","vehicle","auto"],
    left=["left","turn_left","leftturn","left-signal","left_indicator","blink_left"],
    right=["right","turn_right","rightturn","right-signal","right_indicator","blink_right"],
    signal=["signal","indicator","turn","blinker","lamp","tail","light"]
)

@dataclass
class TSParams:
    # 偵測/追蹤
    conf: float = 0.25
    iou_nms: float = 0.65
    imgsz: int = 640
    # 幾何/濾波
    min_car_area: int = 4000
    min_sig_area: int = 60
    left_band_w: float = 0.30     # 左/右帶寬(各佔車寬 30%)
    tail_band_h0: float = 0.60    # 只在車框下方 40% 找燈
    # 中線自適應 margin(車越近越嚴)
    half_margin_lo: float = 0.06  # w<150px
    half_margin_md: float = 0.08  # 150~300px
    half_margin_hi: float = 0.10  # w>=300px
    # 時間投票
    vote_history: int = 8
    vote_min: int = 3
    # 除錯視覺化
    draw_guides: bool = True
    draw_signals: bool = True
    # 由中線判斷側別(核心開關)
    side_from_midline: bool = True
    # 綜合分數門檻與左右拉開比例
    decide_thr: float = 0.35
    side_gap_ratio: float = 1.10

class Smoother:
    def __init__(self, history_len=8, min_votes=3):
        self.hist = defaultdict(lambda: deque(maxlen=history_len))
        self.min_votes = min_votes
    def update(self, tid, state):
        self.hist[tid].append(state)
    def get(self, tid):
        dq = self.hist.get(tid, deque())
        if not dq: return "none", 0.0
        cnt = defaultdict(int)
        for v in dq: cnt[v] += 1
        best = max(cnt, key=cnt.get)
        score = cnt[best] / len(dq)
        if cnt[best] < self.min_votes: return "none", score
        return best, score

# ---------- 幾何小工具 ----------
def iou_xyxy(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    if inter <= 0: return 0.0
    area = lambda t: max(0,(t[2]-t[0])) * max(0,(t[3]-t[1]))
    return inter / (area(a) + area(b) - inter + 1e-6)

def merge_overlaps_car(boxes, thr=0.6):
    """boxes: [(xyxy, conf, id)] -> 合併高度重疊的車框"""
    if not boxes: return []
    boxes = sorted(boxes, key=lambda x: x[1], reverse=True)
    kept = []
    while boxes:
        b0,c0,id0 = boxes.pop(0)
        group, rest = [(b0,c0)], []
        for (b,c,i) in boxes:
            (group if iou_xyxy(b0,b)>=thr else rest).append((b,c,i))
        ws = np.array([g[1] for g in group]); coords = np.stack([g[0] for g in group], 0)
        fused = (coords * ws[:,None]).sum(0) / (ws.sum() + 1e-6)
        kept.append((fused, float(ws.max()), id0))
        boxes = rest
    return kept

def inside_band(b, band):
    x1,y1,x2,y2 = band
    cx = 0.5*(b[0]+b[2]); cy = 0.5*(b[1]+b[3])
    return (x1 <= cx <= x2) and (y1 <= cy <= y2)

def geom_score(b, car):
    # 越靠車框側邊/越靠下分數越高(0~1)
    x1,y1,x2,y2 = car
    w = max(1.0, x2-x1); h = max(1.0, y2-y1)
    cx = 0.5*(b[0]+b[2]); cy = 0.5*(b[1]+b[3])
    edge = max(1.0 - (cx-x1)/w, 1.0 - (x2-cx)/w)
    down = (cy - y1) / h
    return 0.6*edge + 0.4*down

# ---------- 類別對應 ----------
def fuzzy_map_ids(model):
    names = {i:n for i,n in model.names.items()}
    low   = {i:n.lower() for i,n in names.items()}
    def like(keys):
        for i,s in low.items():
            if any(k in s for k in keys): return i
        return None
    car_id   = like(ALIASES["car"])
    left_id  = like(ALIASES["left"])
    right_id = like(ALIASES["right"])
    signal_id= like(ALIASES["signal"])  # 泛用燈類別(若有)
    return names, car_id, left_id, right_id, signal_id

# ---------- 主流程 ----------
def main():
    P = TSParams()
    model_turn = YOLO(MODEL_PATH_TURN)
    
    # 🔧 同樣的模型融合修正
    if hasattr(model_turn, 'model'):
        model_turn.model.fuse = lambda *args, **kwargs: model_turn.model
        try:
            model_turn.model.float()
        except Exception:
            pass
    
    names, car_id, left_id, right_id, signal_id = fuzzy_map_ids(model_turn)
    print("➡ model.names =", names)
    print("➡ mapped:", dict(car=car_id, left=left_id, right=right_id, signal=signal_id))

    # 追蹤(拿到穩定 car ID)
    stream = model_turn.track(
        source=1, imgsz=P.imgsz, conf=P.conf, iou=P.iou_nms,
        tracker="bytetrack.yaml", stream=True, persist=True,
        verbose=False, device=DEVICE
    )

    smoother = Smoother(history_len=P.vote_history, min_votes=P.vote_min)

    for r in stream:
        frame = r.orig_img.copy()
        H, W = frame.shape[:2]
        b = r.boxes
        if b is None or len(b) == 0:
            cv2.imshow("turn-signal", frame)
            if (cv2.waitKey(1) & 0xFF) == 27: break
            continue

        xyxy = b.xyxy.cpu().numpy()
        cls  = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        ids  = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)

        # 分發:車&燈候選(把 left/right/signal 都當成燈候選,由中線決側別)
        cars, sigs = [], []
        for bb,cc,pp,tid in zip(xyxy, cls, conf, ids):
            x1,y1,x2,y2 = bb
            area = max(0,(x2-x1)) * max(0,(y2-y1))
            if cc == car_id and pp >= P.conf and area >= P.min_car_area:
                cars.append((bb, float(pp), int(tid)))
            elif (cc == left_id or cc == right_id or (signal_id is not None and cc == signal_id)) and \
                 pp >= P.conf and area >= P.min_sig_area:
                sigs.append((bb, float(pp), cc))

        # 合併重疊車框(降重)
        cars = merge_overlaps_car(cars, thr=0.6)

        for (cb, cp, tid) in cars:
            x1,y1,x2,y2 = map(int, cb)
            wbox = max(1, x2-x1); hbox = max(1, y2-y1)
            x_mid = x1 + wbox * 0.5

            # 中線 margin(自適應)
            if   wbox >= 300: margin = P.half_margin_hi * wbox
            elif wbox >= 150: margin = P.half_margin_md * wbox
            else:             margin = P.half_margin_lo * wbox

            # 左右合法帶(各 30% × 下方 40%)
            lw = int(wbox * P.left_band_w)
            left_band  = (x1, int(y1 + hbox*P.tail_band_h0), x1 + lw, y2)
            right_band = (x2 - lw, int(y1 + hbox*P.tail_band_h0), x2, y2)

            Lcand, Rcand = [], []

            for (bb, pp, cc) in sigs:
                cx = 0.5*(bb[0]+bb[2])
                # 只在車框內考慮
                if not (x1 <= cx <= x2): 
                    continue

                # 以「中線 + 合法帶」決定側別
                is_left_side  = (cx <= x_mid - margin) and inside_band(bb, left_band)
                is_right_side = (cx >= x_mid + margin) and inside_band(bb, right_band)

                # 若模型本身有 left/right,仍須符合側別;若是 generic 就完全靠側別
                if P.side_from_midline:
                    if is_left_side:
                        score = 0.6*geom_score(bb, cb) + 0.4*pp
                        Lcand.append((bb, pp, score))
                    elif is_right_side:
                        score = 0.6*geom_score(bb, cb) + 0.4*pp
                        Rcand.append((bb, pp, score))
                else:
                    # 傳統:用類別名,再加側別檢查(較嚴)
                    if cc == left_id and is_left_side:
                        Lcand.append((bb, pp, 0.6*geom_score(bb, cb)+0.4*pp))
                    if (cc == right_id or (signal_id is not None and cc == signal_id)) and is_right_side:
                        Rcand.append((bb, pp, 0.6*geom_score(bb, cb)+0.4*pp))

            # 取綜合分數最高
            Lbest = max([s for *_, s in Lcand], default=0.0)
            Rbest = max([s for *_, s in Rcand], default=0.0)

            state_now = "none"
            if max(Lbest, Rbest) >= P.decide_thr:
                if Lbest > Rbest * P.side_gap_ratio:   state_now = "left"
                elif Rbest > Lbest * P.side_gap_ratio: state_now = "right"

            smoother.update(tid, state_now)
            state, vote_score = smoother.get(tid)

            # 視覺化
            color = (0,255,0)
            if state == "left":  color = (0,165,255)
            if state == "right": color = (255,0,0)
            cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            tag = f"Car#{tid if tid!=-1 else '?'} {state.upper()} ({vote_score:.2f})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1-th-6)), (x1+tw+6, y1), color, -1)
            cv2.putText(frame, tag, (x1+3, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)

            # 除錯導引
            if P.draw_guides:
                cv2.line(frame, (int(x_mid), y1), (int(x_mid), y2), (180,180,180), 1)
                cv2.rectangle(frame, (left_band[0],left_band[1]), (left_band[2],left_band[3]), (100,100,100), 1)
                cv2.rectangle(frame, (right_band[0],right_band[1]), (right_band[2],right_band[3]), (100,100,100), 1)

            if P.draw_signals:
                for (bb,_,_) in Lcand:
                    sx1,sy1,sx2,sy2 = map(int, bb)
                    cv2.rectangle(frame, (sx1,sy1), (sx2,sy2), (0,165,255), 2)
                for (bb,_,_) in Rcand:
                    sx1,sy1,sx2,sy2 = map(int, bb)
                    cv2.rectangle(frame, (sx1,sy1), (sx2,sy2), (255,0,0), 2)

        cv2.imshow("turn-signal", frame)
        if (cv2.waitKey(1) & 0xFF) == 27: break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()