import cv2
from ultralytics import YOLO

# 你的訓練好模型路徑
MODEL_PATH = "/Users/hsiu/Desktop/project/best.pt"

# 類別名稱（要和 data.yaml 一致）
CAR_CLASS = "car"
LEFT_CLASS = "left"
RIGHT_CLASS = "right"

# 初始化模型
model = YOLO(MODEL_PATH)

# 開啟攝影機（0 = 預設攝影機）
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ 無法開啟攝影機")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 預測（直接丟原始 frame）
    results = model(frame, conf=0.3)

    # 畫面複製
    output = frame.copy()

    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue

        for box in boxes:
            cls_id = int(box.cls[0].item())
            conf   = float(box.conf[0].item())
            label  = model.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # 先框車
            if label == CAR_CLASS:
                cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(output, f"Car {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                # 找方向燈框是否落在車框內
                for sub_box in boxes:
                    sub_cls = int(sub_box.cls[0].item())
                    sub_conf = float(sub_box.conf[0].item())
                    sub_label = model.names[sub_cls]
                    sx1, sy1, sx2, sy2 = map(int, sub_box.xyxy[0].tolist())

                    if sub_label in [LEFT_CLASS, RIGHT_CLASS]:
                        # 檢查方向燈框中心是否在車框內
                        cx = (sx1 + sx2) // 2
                        cy = (sy1 + sy2) // 2
                        if x1 <= cx <= x2 and y1 <= cy <= y2:
                            color = (0, 165, 255) if sub_label == LEFT_CLASS else (255, 0, 0)
                            cv2.rectangle(output, (sx1, sy1), (sx2, sy2), color, 2)
                            cv2.putText(output, f"{sub_label} {sub_conf:.2f}",
                                        (sx1, sy1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6, color, 2)

    # 顯示畫面
    cv2.imshow("Turn Signal Detection", output)

    # 按 q 離開
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
