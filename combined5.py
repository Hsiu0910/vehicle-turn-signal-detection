#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Turn Signal + Lateral Motion (1D) — FULL INTEGRATION
====================================================
單一檔案，同步整合你原本兩支程式（1013.py + 1018.py）的所有核心功能：
1) 方向燈偵測（中線帶判斷 + 投票平滑）
2) 車輛追蹤（ByteTrack）與穩定 ID
3) 橫向運動（cx-only）位移/速度/加速度（支援 real-dt）
4) 透視校正（滑鼠點 4 點）+ 比例尺（cm/px）
5) 單檔同時載入兩個 best.pt（motion 與 turn 可不同）
6) CSV 紀錄 & 視覺化 HUD、截圖、快捷鍵

Run example:
    python turnsignal_motion_full.py \
        --weights_motion "/path/to/motion_best.pt" \
        --weights_turn "/path/to/turn_best.pt" \
        --source 0 \
        --device cpu \
        --imgsz 640 \
        --conf 0.5

Keys:
  q: quit
  s: save screenshot
  g: toggle guides
  p: toggle perspective display (不改變畫面，只提示是否啟用)
  R: reset 4-corner selection (when in perspective mode)
  S: skip perspective setup (比例尺回到 1.0 cm/px)
  滑鼠左鍵（Perspective 模式）: 順時針點四角
"""

import os
import cv2
import csv
import time
import math
import argparse
import numpy as np
from dataclasses import dataclass
from collections import defaultdict, deque
from ultralytics import YOLO

# ========================
# ---- CLI ARGUMENTS ----
# ========================

def parse_args():
    ap = argparse.ArgumentParser()
    # 兩個不同的 .pt（可分工：一個專注車體/追蹤，另一個專注方向燈）
    ap.add_argument('--weights_motion',default="/Users/hsiu/Desktop/project/best-1.pt",help='車輛/追蹤模型 (best-1.pt)')
    ap.add_argument('--weights_turn',default="/Users/hsiu/Desktop/project/best.pt",help='方向燈模型 (best.pt)')
    ap.add_argument('--source', default=0, help='攝影機 index 或影片路徑')
    ap.add_argument('--device', default='cpu', help='cpu / 0 / 0,1 ...')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--conf_motion', type=float, default=0.30, help='覆寫 motion 模型 conf（預設 0.30；未給則沿用 --conf）')
    ap.add_argument('--conf_turn', type=float, default=0.25, help='覆寫 turn 模型 conf（預設 0.25；未給則沿用 --conf）')
    ap.add_argument('--iou', type=float, default=0.65)
    ap.add_argument('--min_car_area', type=int, default=3000)
    ap.add_argument('--min_sig_area', type=int, default=40)
    ap.add_argument('--vote_hist', type=int, default=8)
    ap.add_argument('--vote_min', type=int, default=3)
    ap.add_argument('--decide_thr', type=float, default=0.35)
    ap.add_argument('--side_gap_ratio', type=float, default=1.10)
    ap.add_argument('--side_from_midline', action='store_true', default=True,
                    help='以中線 + 合法帶判斷 left/right（建議 ON）')
    ap.add_argument('--no_side_from_midline', dest='side_from_midline', action='store_false')
    ap.add_argument('--draw_guides', action='store_true', default=True)
    ap.add_argument('--draw_signals', action='store_true', default=True)
    ap.add_argument('--csv', default='motion_log.csv')
    ap.add_argument('--skip_perspective', action='store_true', help='跳過透視校正（比例尺=1.0 cm/px）')
    ap.add_argument('--left_band_w', type=float, default=0.30, help='左右合法帶寬佔車寬比例')
    ap.add_argument('--tail_band_h0', type=float, default=0.60, help='只在車框底部 (1-h0) 區找燈')
    ap.add_argument('--half_margin_lo', type=float, default=0.06)
    ap.add_argument('--half_margin_md', type=float, default=0.08)
    ap.add_argument('--half_margin_hi', type=float, default=0.10)
    return ap.parse_args()

# ======================
# ---- CONFIG DATA  ----
# ======================

ALIASES = dict(
    car=["car", "vehicle", "auto"],
    left=["left", "turn_left", "leftturn", "left-signal", "left_indicator", "blink_left"],
    right=["right", "turn_right", "rightturn", "right-signal", "right_indicator", "blink_right"],
    signal=["signal", "indicator", "turn", "blinker", "lamp", "tail", "light"],
)

@dataclass
class TSParams:
    conf: float
    iou_nms: float
    imgsz: int
    min_car_area: int
    min_sig_area: int
    left_band_w: float
    tail_band_h0: float
    half_margin_lo: float
    half_margin_md: float
    half_margin_hi: float
    vote_history: int
    vote_min: int
    draw_guides: bool
    draw_signals: bool
    side_from_midline: bool
    decide_thr: float
    side_gap_ratio: float

class Smoother:
    def __init__(self, history_len=8, min_votes=3):
        self.hist = defaultdict(lambda: deque(maxlen=history_len))
        self.min_votes = min_votes
    def update(self, tid, state):
        self.hist[tid].append(state)
    def get(self, tid):
        dq = self.hist.get(tid, deque())
        if not dq:
            return "none", 0.0
        cnt = defaultdict(int)
        for v in dq:
            cnt[v] += 1
        best = max(cnt, key=cnt.get)
        score = cnt[best] / len(dq)
        if cnt[best] < self.min_votes:
            return "none", score
        return best, score

# =================================
# ---- Perspective Calibration ----
# =================================

perspective_points = []  # four points
setting_perspective = False
perspective_matrix = None
scaling_ratio = 1.0  # cm/px (fallback)
show_perspective = False

def perspective_mouse_callback(event, x, y, flags, param):
    global perspective_points, setting_perspective
    if not setting_perspective:
        return
    if event == cv2.EVENT_LBUTTONDOWN and len(perspective_points) < 4:
        perspective_points.append((x, y))
        print(f"已選擇第 {len(perspective_points)} 個角點: ({x}, {y})")

def compute_scaling_ratio(img, pts, true_length_cm):
    (x1, y1), (x2, y2), (x3, y3), (x4, y4) = pts
    dx = x2 - x1; dy = y2 - y1
    pixel_distance = math.hypot(dx, dy)
    if pixel_distance <= 0:
        return 1.0
    ratio = true_length_cm / pixel_distance
    print(f"\n📐 比例尺計算：{pixel_distance:.2f} 像素 = {true_length_cm:.2f} cm => {ratio:.4f} cm/px")
    return ratio

# ========================================
# ---- Lateral Motion (1D, cx only)  ----
# ========================================

class LateralMotionTracker:
    """ 每台車一個 tracker：只用 cx，real-dt 計算 vx/ax，輸出位移 dx(相對初見) """
    def __init__(self, cm_per_px=1.0):
        self.cmpp = cm_per_px
        self.cx_history = deque(maxlen=15)
        self.vx_history = deque(maxlen=8)
        self.ax_history = deque(maxlen=8)
        self.alpha = 0.2
        self.smoothed_vx = 0.0
        self.smoothed_ax = 0.0
        self.last_t = None
    def update(self, cx, t):
        if self.last_t is None:
            self.last_t = t
            self.cx_history.append(cx)
            return 0.0, 0.0, 0.0, "INITIALIZING"
        dt = max(1e-6, t - self.last_t)
        self.last_t = t
        self.cx_history.append(cx)
        vx = 0.0; ax = 0.0
        if len(self.cx_history) >= 2:
            dx_px = self.cx_history[-1] - self.cx_history[-2]
            vx = (dx_px * self.cmpp) / dt
            self.vx_history.append(vx)
            if len(self.vx_history) >= 2:
                dv = self.vx_history[-1] - self.vx_history[-2]
                ax = dv / dt
                self.ax_history.append(ax)
        self.smoothed_vx = self.alpha * vx + (1 - self.alpha) * self.smoothed_vx
        self.smoothed_ax = self.alpha * ax + (1 - self.alpha) * self.smoothed_ax
        status = "NORMAL"
        if abs(self.smoothed_vx) < 3:
            status = "SLOW_SPEED"
        elif abs(self.smoothed_ax) > 150 and abs(self.smoothed_vx) > 5:
            status = "SNAKING"
        dx_rel_cm = (self.cx_history[-1] - self.cx_history[0]) * self.cmpp
        return dx_rel_cm, self.smoothed_vx, self.smoothed_ax, status

# =============================
# ---- Helper: geometry/IOU ----
# =============================

def inside_band(b, band):
    x1, y1, x2, y2 = band
    cx = 0.5 * (b[0] + b[2]); cy = 0.5 * (b[1] + b[3])
    return (x1 <= cx <= x2) and (y1 <= cy <= y2)

def geom_score(b, car):
    x1, y1, x2, y2 = car
    w = max(1.0, x2 - x1); h = max(1.0, y2 - y1)
    cx = 0.5 * (b[0] + b[2]); cy = 0.5 * (b[1] + b[3])
    edge = max(1.0 - (cx - x1) / w, 1.0 - (x2 - cx) / w)
    down = (cy - y1) / h
    return 0.6 * edge + 0.4 * down

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    aw = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    bw = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = aw + bw - inter + 1e-6
    return inter / union

def merge_overlaps_car(cars, thr=0.6):
    cars = sorted(cars, key=lambda x: x[1], reverse=True)
    kept = []
    for bb, pp, tid in cars:
        keep = True
        for kbb, kpp, ktid in kept:
            if iou(bb, kbb) >= thr:
                keep = False
                break
        if keep:
            kept.append((bb, pp, tid))
    return kept

# ==============================
# ---- Class mapping by name ----
# ==============================

def fuzzy_map_ids(model):
    names = {i: n for i, n in model.names.items()}
    low = {i: n.lower() for i, n in names.items()}
    def like(keys):
        for i, s in low.items():
            if any(k in s for k in keys):
                return i
        return None
    car_id = like(ALIASES["car"])
    left_id = like(ALIASES["left"])
    right_id = like(ALIASES["right"])
    signal_id = like(ALIASES["signal"])  # optional generic signal（未直接使用，但保留擴充）
    return names, car_id, left_id, right_id, signal_id

# ======================
# ---- Main Routine ----
# ======================

def main():
    args = parse_args()

    P = TSParams(
        conf=args.conf,
        iou_nms=args.iou,
        imgsz=args.imgsz,
        min_car_area=args.min_car_area,
        min_sig_area=args.min_sig_area,
        left_band_w=args.left_band_w,
        tail_band_h0=args.tail_band_h0,
        half_margin_lo=args.half_margin_lo,
        half_margin_md=args.half_margin_md,
        half_margin_hi=args.half_margin_hi,
        vote_history=args.vote_hist,
        vote_min=args.vote_min,
        draw_guides=args.draw_guides,
        draw_signals=args.draw_signals,
        side_from_midline=args.side_from_midline,
        decide_thr=args.decide_thr,
        side_gap_ratio=args.side_gap_ratio,
    )

    print(f"🚗 Motion model: {args.weights_motion}")
    print(f"💡 Turn   model: {args.weights_turn}")
    model_motion = YOLO(args.weights_motion)
    model_turn   = YOLO(args.weights_turn)

    # 🔧 dtype 安全設定：CPU 一律用 float32；只有在非 CPU 裝置才考慮 half
    use_half = str(args.device).lower() != 'cpu'
    try:
        if use_half:
            model_motion.half(); model_turn.half()
        else:
            model_motion.float(); model_turn.float()
    except Exception:
        model_motion.float(); model_turn.float()
        use_half = False

    # 個別 conf 門檻（可獨立微調）
    conf_motion = args.conf_motion if args.conf_motion is not None else args.conf
    conf_turn   = args.conf_turn   if args.conf_turn   is not None else args.conf
    print(f"➡ conf_motion={conf_motion}, conf_turn={conf_turn}")

    names_m, car_id_m, _, _, _ = fuzzy_map_ids(model_motion)
    names_t, car_id_t, left_id_t, right_id_t, signal_id_t = fuzzy_map_ids(model_turn)
    print("➡ motion.names =", names_m)
    print("➡ turn.names   =", names_t)
    print("➡ mapped:", dict(car_m=car_id_m, car_t=car_id_t, left=left_id_t, right=right_id_t, signal=signal_id_t))

    # CSV
    csv_f = open(args.csv, 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_f)
    csv_writer.writerow(['frame', 't', 'tid', 'cx', 'cy', 'lateral_cm', 'vx_cmps', 'ax_cmps2', 'signal_state'])

    # ByteTrack 追蹤（使用 motion 模型拿穩定 car ID）
    # 注意：明確關閉 half，避免 CPU/BN dtype 衝突
    stream = model_motion.track(
        source=args.source,
        imgsz=P.imgsz,
        conf=conf_motion,
        iou=P.iou_nms,
        tracker='bytetrack.yaml',
        stream=True,
        persist=True,
        verbose=False,
        device=args.device,
        half=False
    )

    # 每台車的平滑器與 lateral tracker
    smoothers: dict[int, Smoother] = {}
    lateral_trackers: dict[int, LateralMotionTracker] = {}

    # 透視互動初始化
    global setting_perspective, perspective_points, perspective_matrix, scaling_ratio, show_perspective
    if not args.skip_perspective:
        setting_perspective = True
        perspective_points = []
        print("\n🔧 透視校正（可跳過 S）：請依序點選地面矩形四角（順時針）：")
        print("   1. 左上  2. 右上  3. 右下  4. 左下")

    frame_id = 0
    last_time = time.time()
    cv2.namedWindow('TurnSignal+Motion', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('TurnSignal+Motion', perspective_mouse_callback)

    for r in stream:
        frame = r.orig_img.copy()
        H, W = frame.shape[:2]
        now = time.time()
        dt = max(1e-6, now - last_time)
        last_time = now

        # 完成透視設定 → 計算比例尺（預設使用 100 cm 為參考邊長）
        if setting_perspective and len(perspective_points) == 4:
            setting_perspective = False
            scaling_ratio = compute_scaling_ratio(frame, perspective_points, true_length_cm=100.0)
            perspective_matrix = cv2.getPerspectiveTransform(
                np.array(perspective_points, dtype=np.float32),
                np.array(perspective_points, dtype=np.float32)  # 顯示不 warp，只用來標記狀態
            )
            print("✅ 透視與比例尺設定完成（顯示仍為原圖，但已計算比例尺）")

        b = r.boxes
        if b is None or len(b) == 0:
            info = f"Scale: {scaling_ratio:.4f} cm/px | Cars: 0 | Detect: OFF"
            cv2.putText(frame, info, (30, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
            cv2.imshow('TurnSignal+Motion', frame)
            if (cv2.waitKey(1) & 0xFF) == 27:
                break
            frame_id += 1
            continue

        xyxy = b.xyxy.cpu().numpy()
        cls  = b.cls.cpu().numpy().astype(int)
        conf = b.conf.cpu().numpy()
        ids  = b.id.cpu().numpy().astype(int) if b.id is not None else np.full(len(b), -1)

        # motion 偵測到的車 and turn 偵測到的燈（針對同一張 frame 執行 turn.predict）
        # 先收車
        cars = []
        for bb, cc, pp, tid in zip(xyxy, cls, conf, ids):
            x1, y1, x2, y2 = bb
            area = max(0, (x2 - x1)) * max(0, (y2 - y1))
            if cc == car_id_m and pp >= conf_motion and area >= P.min_car_area:
                cars.append((bb, float(pp), int(tid)))
        cars = merge_overlaps_car(cars, thr=0.6)

        # 再跑一次 turn 模型在同一張 frame 上
        turn_res = model_turn.predict(frame, conf=conf_turn, iou=P.iou_nms, imgsz=P.imgsz, verbose=False, half=False)[0]
        sigs = []
        turn_cars = []  # 以 turn 模型偵測到的 car（做為 car 偵測的備援）
        if turn_res is not None and turn_res.boxes is not None and len(turn_res.boxes) > 0:
            tx = turn_res.boxes.xyxy.cpu().numpy()
            tc = turn_res.boxes.cls.cpu().numpy().astype(int)
            tp = turn_res.boxes.conf.cpu().numpy()
            for bb, cc, pp in zip(tx, tc, tp):
                x1, y1, x2, y2 = bb
                area = max(0, (x2 - x1)) * max(0, (y2 - y1))
                # 收集 turn 模型的 car 當備援（若名稱表 car 為 car_id_t）
                if cc == car_id_t and area >= P.min_car_area:
                    turn_cars.append((bb, float(pp), -1))
                if (cc == left_id_t or cc == right_id_t or (signal_id_t is not None and cc == signal_id_t)) \
                   and pp >= conf_turn and area >= P.min_sig_area:
                    sigs.append((bb, float(pp), int(cc)))
        # 若 motion 沒抓到車，嘗試用 turn 模型的 'car' 作為備援
        if not cars and turn_cars:
            cars = turn_cars

        # 對每台車處理：側別決策 + 平滑 + lateral 追蹤 + 視覺化
        # 另外收集「顯示在左上角的 1013 狀態」：選擇面積最大的車作為主車
        top_status = None
        top_status_color = (200, 200, 200)
        top_status_area = 0
        for (cb, cp, tid) in cars:
            x1, y1, x2, y2 = map(int, cb)
            wbox = max(1, x2 - x1); hbox = max(1, y2 - y1)
            x_mid = x1 + wbox * 0.5
            # 自適應 margin（車越大越嚴格）
            if wbox >= 300:
                margin = P.half_margin_hi * wbox
            elif wbox >= 150:
                margin = P.half_margin_md * wbox
            else:
                margin = P.half_margin_lo * wbox
            # 自動放寬/收緊合法帶：如果車框較小，增加帶寬以容許更多候選
            dyn_band_w = P.left_band_w if wbox >= 180 else min(0.45, P.left_band_w + 0.1)
            lw = int(wbox * dyn_band_w)
            left_band  = (x1, int(y1 + hbox * P.tail_band_h0), x1 + lw, y2)
            right_band = (x2 - lw, int(y1 + hbox * P.tail_band_h0), x2, y2)

            Lcand, Rcand = [], []
            for (bb, pp, cc) in sigs:
                cx = 0.5 * (bb[0] + bb[2])
                if not (x1 <= cx <= x2):
                    continue
                is_left_side  = (cx <= x_mid - margin) and inside_band(bb, left_band)
                is_right_side = (cx >= x_mid + margin) and inside_band(bb, right_band)
                if P.side_from_midline:
                    if is_left_side:
                        Lcand.append((bb, pp, 0.6 * geom_score(bb, cb) + 0.4 * pp))
                    elif is_right_side:
                        Rcand.append((bb, pp, 0.6 * geom_score(bb, cb) + 0.4 * pp))
                else:
                    if cc == left_id_t and is_left_side:
                        Lcand.append((bb, pp, 0.6 * geom_score(bb, cb) + 0.4 * pp))
                    if (cc == right_id_t or (signal_id_t is not None and cc == signal_id_t)) and is_right_side:
                        Rcand.append((bb, pp, 0.6 * geom_score(bb, cb) + 0.4 * pp))

            Lbest = max([s for *_, s in Lcand], default=0.0)
            Rbest = max([s for *_, s in Rcand], default=0.0)

            state_now = "none"
            if max(Lbest, Rbest) >= P.decide_thr:
                if Lbest > Rbest * P.side_gap_ratio:
                    state_now = "left"
                elif Rbest > Lbest * P.side_gap_ratio:
                    state_now = "right"

            # 平滑器（每台車一個）
            sm = smoothers.get(tid)
            if sm is None:
                sm = Smoother(history_len=P.vote_history, min_votes=P.vote_min)
                smoothers[tid] = sm
            sm.update(tid, state_now)
            state, vote_score = sm.get(tid)

            # Lateral tracker（每台車一個，吃比例尺）
            lt = lateral_trackers.get(tid)
            if lt is None:
                lt = LateralMotionTracker(cm_per_px=scaling_ratio)
                lateral_trackers[tid] = lt
            cx = int(0.5 * (x1 + x2)); cy = int(0.5 * (y1 + y2))
            lateral_cm, vx, ax, motion_status = lt.update(cx, now)

            # 收集要顯示在左上角的 1013 狀態（選面積最大的車）
            area_now = wbox * hbox
            color_map = {
                "NORMAL": (0, 255, 0),
                "SUSPICIOUS": (0, 165, 255),
                "SNAKING": (0, 0, 255),
                "SLOW_SPEED": (128, 128, 128),
                "ANALYZING": (255, 255, 0),
                "INITIALIZING": (255, 0, 255)
            }
            status_color = color_map.get(motion_status, (0, 255, 0))
            if area_now > top_status_area:
                top_status = motion_status
                top_status_color = status_color
                top_status_area = area_now

            # 視覺化
            color = (0, 255, 0)
            if state == 'left':
                color = (0, 165, 255)
            elif state == 'right':
                color = (255, 0, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            tag = f"Car#{tid if tid!=-1 else '?'} {state.upper()} ({vote_score:.2f})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, tag, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

            if P.draw_guides:
                cv2.line(frame, (int(x_mid), y1), (int(x_mid), y2), (180, 180, 180), 1)
                cv2.rectangle(frame, (left_band[0], left_band[1]), (left_band[2], left_band[3]), (100, 100, 100), 1)
                cv2.rectangle(frame, (right_band[0], right_band[1]), (right_band[2], right_band[3]), (100, 100, 100), 1)

            hud = f"dx={lateral_cm:.1f}cm  vx={vx:.1f}cm/s  ax={ax:.1f}cm/s²  [{motion_status}]  band={dyn_band_w:.2f}  decide={P.decide_thr:.2f}"
            cv2.putText(frame, hud, (x1, min(H - 10, y2 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)

            # CSV
            csv_writer.writerow([frame_id, now, tid, cx, cy, f"{lateral_cm:.3f}", f"{vx:.3f}", f"{ax:.3f}", state])

        # 左上角顯示 1013 狀態（主車）
        if top_status is not None:
            cv2.putText(frame, f"Status: {top_status}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, top_status_color, 2)

        # 全局 HUD
        info = f"Scale: {scaling_ratio:.4f} cm/px | Cars: {len(cars)} | conf_m={conf_motion:.2f} conf_t={conf_turn:.2f}"
        if P.draw_guides:
            info += " | Guides: ON"
        cv2.putText(frame, info, (30, H - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow('TurnSignal+Motion', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            fn = f"screenshot_{frame_id}.jpg"
            cv2.imwrite(fn, frame)
            print(f"📸 saved {fn}")
        elif key == ord('g'):
            P.draw_guides = not P.draw_guides
            print(f"Draw guides: {'ON' if P.draw_guides else 'OFF'}")
        elif key == ord('p'):
            show_perspective = not show_perspective
            print(f"Perspective display: {'ON' if show_perspective else 'OFF'}")
        elif key == ord('R') and setting_perspective:
            perspective_points.clear()
            print("重設角點：請重新點四個角")
        elif key == ord('S') and setting_perspective:
            setting_perspective = False
            scaling_ratio = 1.0
            print("已跳過透視設定（比例尺=1.0 cm/px）")

        frame_id += 1

    # cleanup
    csv_f.close()
    cv2.destroyAllWindows()
    print(f"✅ 完成，CSV 已寫入：{os.path.abspath(args.csv)}")


if __name__ == '__main__':
    main()
