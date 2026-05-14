# debug_check_names.py -- 列出模型類別 & 即時把所有偵測畫出來
import cv2
from ultralytics import YOLO

MODEL_PATH = "/Users/hsiu/Desktop/project/best.pt"  # 改成你的
model = YOLO(MODEL_PATH)

print("➡ model.names =", model.names)  # ★ 先看清楚類別表

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("❌ 無法開啟攝影機")

while True:
    ok, frame = cap.read()
    if not ok: break

    # 低一點門檻 + 大一點輸入，先確定「看得到」
    res = model.predict(frame, conf=0.15, imgsz=832, verbose=False)[0]
    if res.boxes is not None:
        for b in res.boxes:
            x1,y1,x2,y2 = map(int, b.xyxy[0].tolist())
            cls = int(b.cls[0].item()); conf = float(b.conf[0].item())
            name = model.names.get(cls, str(cls))
            cv2.rectangle(frame, (x1,y1), (x2,y2), (60,220,255), 2)
            cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
    cv2.imshow("DEBUG: all detections", frame)
    if (cv2.waitKey(1) & 0xFF) == 27: break

cap.release()
cv2.destroyAllWindows()
