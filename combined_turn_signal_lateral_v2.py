#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Combined Turn-Signal + Lateral Motion (v2, safer argparse)
- 若未提供 --car_model / --signal_model，會嘗試讀取環境變數 CAR_MODEL / SIGNAL_MODEL
  或在執行時以 input() 互動輸入，避免 AttributeError。
"""
import os, cv2, csv, math, time, argparse
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from ultralytics import YOLO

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

ALIASES = dict(
    car=["car","vehicle","auto","car_body"],
    left=["left","turn_left","leftturn","left-signal","left_indicator","blink_left"],
    right=["right","turn_right","rightturn","right-signal","right_indicator","blink_right"],
    signal=["signal","blinker","indicator","turn_signal"]
)

def fuzzy_map_ids(model):
    names = {i:n.lower() for i,n in model.names.items()}
    def find_one(keys):
        for k, n in names.items():
            for q in keys:
                if q in n:
                    return k
        return None
    return dict(
        car=find_one(ALIASES["car"]),
        left=find_one(ALIASES["left"]),
        right=find_one(ALIASES["right"]),
        signal=find_one(ALIASES["signal"]),
        names=names
    )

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

class SimpleTracker:
    def __init__(self,max_lost=30,match_thr=80.0):
        self.next_id=1; self.tracks={}  # id->(cx,cy,box,last_frame)
        self.max_lost=max_lost; self.match_thr=match_thr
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

class LateralMotion:
    def __init__(self, scaling_cm_per_px=1.0, alpha=0.2):
        self.scaling=scaling_cm_per_px; self.alpha=alpha
        self.prev_cx=None; self.prev_t=None
        self.vx=0.0; self.ax=0.0
    def update(self,cx,t):
        if self.prev_cx is None:
            self.prev_cx, self.prev_t = cx, t
            return 0.0,0.0
        dt=max(1e-3,t-self.prev_t)
        dx_px=float(cx-self.prev_cx)
        vx=(dx_px*self.scaling)/dt
        ax=(vx-self.vx)/dt
        self.vx=self.alpha*vx+(1-self.alpha)*self.vx
        self.ax=self.alpha*ax+(1-self.alpha)*self.ax
        self.prev_cx,self.prev_t=cx,t
        return self.vx,self.ax

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--car_model", type=str, default=None, help="Users/hsiu/Desktop/project/best-1.pt")
    ap.add_argument("--signal_model", type=str, default=None, help="Users/hsiu/Desktop/project/best.pt")
    ap.add_argument("--source", type=int, default=0, help="攝影機索引")
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--conf", type=float, default=0.35)
    args=ap.parse_args()

    # 安全取得模型路徑
    car_path = args.car_model or os.getenv("CAR_MODEL") or None
    sig_path = args.signal_model or os.getenv("SIGNAL_MODEL") or None
    if not car_path:
        car_path = input("請輸入車輛模型路徑 (.pt): ").strip()
    if not sig_path:
        sig_path = input("請輸入方向燈模型路徑 (.pt): ").strip()

    P=Params(conf=args.conf)
    car_model=YOLO(car_path)
    signal_model=YOLO(sig_path)

    car_map=fuzzy_map_ids(car_model)
    sig_map=fuzzy_map_ids(signal_model)
    print("car model classes:", car_map["names"])
    print("sig model classes:", sig_map["names"])

    cap=cv2.VideoCapture(args.source)
    try: cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    except: pass

    perspective_points=[]
    perspective_matrix=None
    scaling_ratio=1.0
    show_warp=False
    real_width=real_height=None

    wnd="Set Perspective"
    cv2.namedWindow(wnd, cv2.WINDOW_NORMAL)
    def on_mouse(event,x,y,flags,param):
        nonlocal perspective_points
        if event==cv2.EVENT_LBUTTONDOWN and len(perspective_points)<4:
            perspective_points.append((x,y)); print(f"點{len(perspective_points)}: {(x,y)}")
    cv2.setMouseCallback(wnd,on_mouse)

    while True and len(perspective_points)<4:
        r,frame=cap.read()
        if not r: break
        tmp=frame.copy()
        for i,pt in enumerate(perspective_points):
            cv2.circle(tmp,pt,6,(0,255,255),-1)
            cv2.putText(tmp,str(i+1),(pt[0]+8,pt[1]-8),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,255,255),2)
        cv2.imshow(wnd,tmp)
        if (cv2.waitKey(1)&0xFF)==ord('s'):
            break
    cv2.destroyWindow(wnd)

    if len(perspective_points)==4:
        try:
            rw=float(input("實際寬(cm)[預設30]: ") or "30")
            rh=float(input("實際長(cm)[預設60]: ") or "60")
        except: rw,rh=30.0,60.0
        src=np.float32(perspective_points)
        dst=np.float32([[0,0],[rw*2,0],[rw*2,rh*2],[0,rh*2]])
        perspective_matrix=cv2.getPerspectiveTransform(src,dst)
        scaling_ratio=0.5  # cm/px

    csvf=open("motion_analysis.csv","w",newline="",encoding="utf-8"); w=csv.writer(csvf)
    w.writerow(["frame_id","time","track_id","cx","vx(cm/s)","ax(cm/s^2)","side","scoreL","scoreR"])

    tracker=SimpleTracker()
    votes=defaultdict(lambda: deque(maxlen=Params.vote_hist))

    frame_id=0
    t0=time.time()
    while True:
        ok,frame=cap.read()
        if not ok: break
        t_now=time.time()

        res_car=car_model(frame, imgsz=P.imgsz, conf=P.conf, iou=P.iou_nms, verbose=False)[0]
        cars=[]
        for b in res_car.boxes:
            c=float(b.conf[0].item()) if hasattr(b.conf,"numel") else float(b.conf)
            bb=list(map(float, b.xyxy[0].tolist()))
            if (bb[2]-bb[0])*(bb[1]-bb[3]) if False else (bb[2]-bb[0])*(bb[3]-bb[1]) >= P.min_car_area:
                cars.append((bb,c))
        cars=merge_overlaps(cars,thr=0.6)
        car_boxes=[b for b,_ in cars]
        tracks=tracker.update(car_boxes, frame_id)

        res_sig=signal_model(frame, imgsz=P.imgsz, conf=P.conf, iou=P.iou_nms, verbose=False)[0]
        sigs=[]
        for b in res_sig.boxes:
            c=float(b.conf[0].item()) if hasattr(b.conf,"numel") else float(b.conf)
            bb=list(map(float, b.xyxy[0].tolist()))
            if (bb[2]-bb[0])*(bb[3]-bb[1]) >= P.min_sig_area:
                sigs.append((bb,c,int(b.cls[0].item()) if hasattr(b.cls,"numel") else int(b.cls)))

        for tid,(_,_,cb,_) in tracks.items():
            x1,y1,x2,y2=map(int,cb)
            wbox=max(1,x2-x1); hbox=max(1,y2-y1)
            x_mid=x1+wbox*0.5
            if wbox>=300: margin=P.half_margin_hi*wbox
            elif wbox>=150: margin=P.half_margin_md*wbox
            else: margin=P.half_margin_lo*wbox
            lw=int(wbox*P.left_band_w)
            left_band=(x1,int(y1+hbox*P.tail_band_h0), x1+lw, y2)
            right_band=(x2-lw,int(y1+hbox*P.tail_band_h0), x2, y2)

            Lcand,Rcand=[],[]
            for (bb,sc,clsid) in sigs:
                cx_s=0.5*(bb[0]+bb[2])
                if not (x1<=cx_s<=x2): continue
                is_left=(cx_s<=x_mid-margin) and inside_band(bb,left_band)
                is_right=(cx_s>=x_mid+margin) and inside_band(bb,right_band)
                if is_left:  Lcand.append((bb, sc*geom_score(bb,cb)))
                if is_right: Rcand.append((bb, sc*geom_score(bb,cb)))

            scoreL=max([s for _,s in Lcand], default=0.0)
            scoreR=max([s for _,s in Rcand], default=0.0)
            side="none"
            if max(scoreL,scoreR)>=P.decide_thr and (max(scoreL,scoreR) >= P.side_gap_ratio*min(scoreL,scoreR)+1e-6):
                side="left" if scoreL>scoreR else "right"

            votes[tid].append(side if side in ("left","right") else "none")
            cntL=sum(1 for v in votes[tid] if v=="left")
            cntR=sum(1 for v in votes[tid] if v=="right")
            state = "left" if (cntL>=P.vote_min and cntL>cntR) else ("right" if (cntR>=P.vote_min and cntR>cntL) else "none")

            lm=LateralMotion(scaling_ratio, alpha=P.alpha)
            vx,ax=lm.update(int(0.5*(x1+x2)), t_now)
            w.writerow([frame_id, f"{t_now:.3f}", tid, int(0.5*(x1+x2)), f"{vx:.2f}", f"{ax:.2f}", state, f"{scoreL:.3f}", f"{scoreR:.3f}"])

            color=(0,255,0) if state=="none" else ((0,165,255) if state in ("left","right") else (200,200,200))
            cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
            cv2.putText(frame, f"ID {tid} [{state}] L={scoreL:.2f} R={scoreR:.2f}", (x1,y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX,0.55,color,2)

        cv2.imshow("combined_v2", frame)
        k=cv2.waitKey(1)&0xFF
        if k==27 or k==ord('q'): break

        frame_id+=1

    cap.release()
    csvf.close()
    cv2.destroyAllWindows()
    print("done. CSV -> motion_analysis.csv")

if __name__=="__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
