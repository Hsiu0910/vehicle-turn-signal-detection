# 1018_mac_midline_mapper.py
# macOS: pip install ultralytics opencv-python
import cv2, numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass
from ultralytics import YOLO

# ====== 你的 best.pt 路徑（寫死）======
MODEL_PATH = "/Users/hsiu/Desktop/project/best.pt"   # ←改成你的
DEVICE     = "cpu"                                    # mac 沒 CUDA
# =====================================

# 你資料集中可能的命名（會自動模糊比對）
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
    left_band_w: float = 0.30     # 左/右帶寬（各佔車寬 30%）
    tail_band_h0: float = 0.60    # 只在車框下方 40% 找燈
    # 中線自適應 margin（車越近越嚴）
    half_margin_lo: float = 0.06  # w<150px
    half_margin_md: float = 0.08  # 150~300px
    half_margin_hi: float = 0.10  # w>=300px
    # 時間投票
    vote_history: int = 8
    vote_min: int = 3
    # 除錯視覺化
    draw_guides: bool = True
    draw_signals: bool = True
    # 由中線判斷側別（核心開關）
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
    # 越靠車框側邊/越靠下分數越高（0~1）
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
    signal_id= like(ALIASES["signal"])  # 泛用燈類別（若有）
    return names, car_id, left_id, right_id, signal_id

# ---------- 主流程 ----------
def main():
    P = TSParams()
    model = YOLO(MODEL_PATH)
    names, car_id, left_id, right_id, signal_id = fuzzy_map_ids(model)
    print("➡ model.names =", names)
    print("➡ mapped:", dict(car=car_id, left=left_id, right=right_id, signal=signal_id))

    # 追蹤（拿到穩定 car ID）
    stream = model.track(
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

        # 分發：車＆燈候選（把 left/right/signal 都當成燈候選，由中線決側別）
        cars, sigs = [], []
        for bb,cc,pp,tid in zip(xyxy, cls, conf, ids):
            x1,y1,x2,y2 = bb
            area = max(0,(x2-x1)) * max(0,(y2-y1))
            if cc == car_id and pp >= P.conf and area >= P.min_car_area:
                cars.append((bb, float(pp), int(tid)))
            elif (cc == left_id or cc == right_id or (signal_id is not None and cc == signal_id)) and \
                 pp >= P.conf and area >= P.min_sig_area:
                sigs.append((bb, float(pp), cc))

        # 合併重疊車框（降重）
        cars = merge_overlaps_car(cars, thr=0.6)

        for (cb, cp, tid) in cars:
            x1,y1,x2,y2 = map(int, cb)
            wbox = max(1, x2-x1); hbox = max(1, y2-y1)
            x_mid = x1 + wbox * 0.5

            # 中線 margin（自適應）
            if   wbox >= 300: margin = P.half_margin_hi * wbox
            elif wbox >= 150: margin = P.half_margin_md * wbox
            else:             margin = P.half_margin_lo * wbox

            # 左右合法帶（各 30% × 下方 40%）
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

                # 若模型本身有 left/right，仍須符合側別；若是 generic 就完全靠側別
                if P.side_from_midline:
                    if is_left_side:
                        score = 0.6*geom_score(bb, cb) + 0.4*pp
                        Lcand.append((bb, pp, score))
                    elif is_right_side:
                        score = 0.6*geom_score(bb, cb) + 0.4*pp
                        Rcand.append((bb, pp, score))
                else:
                    # 傳統：用類別名，再加側別檢查（較嚴）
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
