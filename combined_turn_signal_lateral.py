#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined Turn-Signal + Lateral Motion (Fixed Paths Version)
============================================================
本版本整合：
1. 車輛偵測 (car_model)
2. 方向燈偵測 (signal_model)
3. 投票平滑、中線、橫向運動、CSV紀錄
4. 不需再輸入模型路徑，直接在程式內設定
"""

import cv2
import numpy as np
import csv, time, math
from collections import defaultdict, deque
from dataclasses import dataclass
from ultralytics import YOLO

# ===============================
#  模型固定路徑（請依照你的實際路徑修改）
# ===============================
CAR_MODEL_PATH = r"/Users/hsiu/Desktop/project/best-1.pt"
SIGNAL_MODEL_PATH = r"/Users/hsiu/Desktop/project/best.pt"

# ===============================
#  系統參數設定
# ===============================
@dataclass
class Params:
    conf: float = 0.35
    iou_nms: float = 0.65
    imgsz: int = 640
    min_car_area: int = 2500
    min_sig_area: int = 50
    left_band_w: float = 0.30
    tail_band_h0: float = 0.60
    half_margin_lo: float = 0.06
    half_margin_md: float = 0.08
    half_margin_hi: float = 0.10
    vote_hist: int = 10
    vote_min: int = 3
    decide_thr: float = 0.35
    side_gap_ratio: float = 1.10
    draw_guides: bool = True
    draw_signals: bool = True
    alpha: float = 0.2

# ===============================
#  工具函式
# ===============================
def iou_xyxy(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix1,iy1=max(ax1,bx1),max(ay1,by1)
    ix2,iy2=min(ax2,bx2),min(ay2,by2)
    iw,ih=max(0,ix2-ix1),max(0,iy2-iy1)
    inter=iw*ih
    if inter<=0: return 0.0
    aa=(ax2-ax1)*(ay2-ay1); bb=(bx2-bx1)*(by2-by1)
    return inter/max(1e-6, aa+bb-inter)

def merge_overlaps(boxes, thr=0.6):
    if not boxes: return []
    boxes=sorted(boxes,key=lambda x:x[1],reverse=True)
    kept=[]
    while boxes:
        b0,c0=boxes.pop(0)
        group=[(b0,c0)]; rest=[]
        for (b,c) in boxes:
            (group if iou_xyxy(b0,b)>=thr else rest).append((b,c))
        ws=np.array([g[1] for g in group]); coords=np.stack([g[0] for g in group],0)
        fused=(coords*ws[:,None]).sum(0)/(ws.sum()+1e-6)
        kept.append((fused,float(ws.max())))
        boxes=rest
    return kept

def inside_band(b, band):
    x1,y1,x2,y2=band
    cx=0.5*(b[0]+b[2]); cy=0.5*(b[1]+b[3])
    return (x1<=cx<=x2) and (y1<=cy<=y2)

def geom_score(b,car):
    x1,y1,x2,y2=car
    w=max(1.0,x2-x1); h=max(1.0,y2-y1)
    cx=0.5*(b[0]+b[2]); cy=0.5*(b[1]+b[3])
    edge=max(1.0-(cx-x1)/w, 1.0-(x2-cx)/w)
    down=(cy-y1)/h
    return 0.6*edge+0.4*down

# ===============================
#  簡易追蹤（最近鄰）
# ===============================
class SimpleTracker:
    def __init__(self,max_lost=30,match_thr=80.0):
        self.next_id=1
        self.tracks={}  # id -> (cx,cy,box,last_frame)
        self.max_lost=max_lost
        self.match_thr=match_thr
    def update(self, boxes, frame_idx):
        assigned={}
        for b in boxes:
            cx=0.5*(b[0]+b[2]); cy=0.5*(b[1]+b[3])
            best,bestd=None,1e9
            for tid,(tx,ty,tb,tf) in self.tracks.items():
                d=((cx-tx)**2+(cy-ty)**2)**0.5
                if d<bestd: best,bestd=tid,d
            if best is not None and bestd<=self.match_thr:
                assigned[best]=(cx,cy,b,frame_idx)
            else:
                tid=self.next_id; self.next_id+=1
                assigned[tid]=(cx,cy,b,frame_idx)
        self.tracks={tid:val for tid,val in {**self.tracks,**assigned}.items()
                     if frame_idx - val[3] <= self.max_lost}
        return self.tracks

# ===============================
#  橫向速度計算
# ===============================
class LateralMotion:
    def __init__(self, scaling_cm_per_px=1.0, alpha=0.2):
        self.scaling=scaling_cm_per_px
        self.alpha=alpha
        self.prev_cx=None
        self.prev_t=None
        self.vx=0.0
        self.ax=0.0
    def update(self,cx,t):
        if self.prev_cx is None:
            self.prev_cx,self.prev_t=cx,t
            return 0.0,0.0
        dt=max(1e-3,t-self.prev_t)
        dx_px=float(cx-self.prev_cx)
        vx=(dx_px*self.scaling)/dt
        ax=(vx-self.vx)/dt
        self.vx=self.alpha*vx+(1-self.alpha)*self.vx
        self.ax=self.alpha*ax+(1-self.alpha)*self.ax
        self.prev_cx,self.prev_t=cx,t
        return self.vx,self.ax

# ===============================
#  主程式
# ===============================
def main():
    P=Params()
    car_model=YOLO(CAR_MODEL_PATH)
    sig_model=YOLO(SIGNAL_MODEL_PATH)
    print("✅ 模型載入完成")

    cap=cv2.VideoCapture(0)  # 攝影機索引
    tracker=SimpleTracker()
    votes=defaultdict(lambda: deque(maxlen=P.vote_hist))
    csvf=open("motion_analysis.csv","w",newline="",encoding="utf-8")
    w=csv.writer(csvf)
    w.writerow(["frame_id","time","track_id","cx","vx(cm/s)","ax(cm/s^2)","side","scoreL","scoreR"])

    frame_id=0
    lm=LateralMotion(1.0,P.alpha)
    while True:
        ok,frame=cap.read()
        if not ok: break
        t_now=time.time()

        # --- 車輛 ---
        res_car=car_model(frame, imgsz=P.imgsz, conf=P.conf, iou=P.iou_nms, verbose=False)[0]
        cars=[]
        for b in res_car.boxes:
            c=float(b.conf[0]) if hasattr(b.conf,"numel") else float(b.conf)
            bb=list(map(float,b.xyxy[0].tolist()))
            if (bb[2]-bb[0])*(bb[3]-bb[1])>=P.min_car_area:
                cars.append((bb,c))
        cars=merge_overlaps(cars)
        car_boxes=[b for b,_ in cars]
        tracks=tracker.update(car_boxes,frame_id)

        # --- 方向燈 ---
        res_sig=sig_model(frame, imgsz=P.imgsz, conf=P.conf, iou=P.iou_nms, verbose=False)[0]
        sigs=[]
        for b in res_sig.boxes:
            c=float(b.conf[0]) if hasattr(b.conf,"numel") else float(b.conf)
            bb=list(map(float,b.xyxy[0].tolist()))
            if (bb[2]-bb[0])*(bb[3]-bb[1])>=P.min_sig_area:
                sigs.append((bb,c))

        for tid,(_,_,cb,_) in tracks.items():
            x1,y1,x2,y2=map(int,cb)
            wbox=max(1,x2-x1); hbox=max(1,y2-y1)
            x_mid=x1+wbox*0.5
            if wbox>=300: margin=P.half_margin_hi*wbox
            elif wbox>=150: margin=P.half_margin_md*wbox
            else: margin=P.half_margin_lo*wbox
            lw=int(wbox*P.left_band_w)
            left_band=(x1,int(y1+hbox*P.tail_band_h0),x1+lw,y2)
            right_band=(x2-lw,int(y1+hbox*P.tail_band_h0),x2,y2)

            Lcand,Rcand=[],[]
            for (bb,sc) in sigs:
                cx_s=0.5*(bb[0]+bb[2])
                if not (x1<=cx_s<=x2): continue
                is_left=(cx_s<=x_mid-margin) and inside_band(bb,left_band)
                is_right=(cx_s>=x_mid+margin) and inside_band(bb,right_band)
                if is_left: Lcand.append((bb,sc*geom_score(bb,cb)))
                if is_right: Rcand.append((bb,sc*geom_score(bb,cb)))

            scoreL=max([s for _,s in Lcand],default=0.0)
            scoreR=max([s for _,s in Rcand],default=0.0)
            side="none"
            if max(scoreL,scoreR)>=P.decide_thr and (max(scoreL,scoreR)>=P.side_gap_ratio*min(scoreL,scoreR)+1e-6):
                side="left" if scoreL>scoreR else "right"

            votes[tid].append(side)
            cntL=sum(1 for v in votes[tid] if v=="left")
            cntR=sum(1 for v in votes[tid] if v=="right")
            state="left" if cntL>=P.vote_min and cntL>cntR else ("right" if cntR>=P.vote_min and cntR>cntL else "none")

            vx,ax=lm.update(int(0.5*(x1+x2)),t_now)
            w.writerow([frame_id,f"{t_now:.3f}",tid,int(0.5*(x1+x2)),f"{vx:.2f}",f"{ax:.2f}",state,f"{scoreL:.3f}",f"{scoreR:.3f}"])

            color=(0,255,0) if state=="none" else ((0,165,255) if state=="left" else (255,0,0))
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame,f"ID {tid} [{state}]",(x1,y1-6),cv2.FONT_HERSHEY_SIMPLEX,0.55,color,2)

        cv2.imshow("Turn+Lateral",frame)
        if cv2.waitKey(1)&0xFF in (27,ord('q')): break
        frame_id+=1

    cap.release()
    csvf.close()
    cv2.destroyAllWindows()
    print("✅ 結束，結果已寫入 motion_analysis.csv")

if __name__=="__main__":
    main()
