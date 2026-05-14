# 車輛方向燈偵測 + 橫向運動追蹤系統

即時偵測前方車輛方向燈狀態，並分析車輛橫向移動行為，適用於 ADAS 或行車記錄儀應用。

---

## 功能概覽

- **方向燈偵測**：判斷前車是否打左燈、右燈，或無訊號
- **車輛追蹤**：使用 ByteTrack 對每台車分配穩定 ID
- **橫向運動分析**：計算車輛橫向位移、速度、加速度，偵測蛇行行為
- **透視校正**：滑鼠點選地面四角，自動計算 cm/px 比例尺
- **資料記錄**：每幀追蹤結果輸出至 CSV

---

## 模型說明

| 檔案 | 用途 |
|------|------|
| `best-1.pt` | 車體偵測模型（供 ByteTrack 追蹤使用） |
| `best.pt` | 方向燈偵測模型（辨識 left / right / signal） |

兩個模型皆為 YOLOv8 格式（Ultralytics）。

---

## 環境需求

```bash
pip install ultralytics opencv-python numpy
```

Python 3.8 以上。

---

## 快速開始

```bash
python combined5.py \
    --weights_motion best-1.pt \
    --weights_turn best.pt \
    --source 0 \
    --device cpu \
    --conf 0.5
```

- `--source 0`：使用預設攝影機；也可傳入影片路徑，例如 `--source video.mp4`
- `--device cpu`：無 GPU 時使用 CPU；有 GPU 可改為 `--device 0`

---

## 啟動流程

1. 程式開啟後會進入**透視校正模式**，請依序以滑鼠點選畫面中地面矩形的四個角（順時針）
2. 點完四點後自動計算 cm/px 比例尺（預設參考邊長 100 cm）
3. 按 `S` 可跳過透視設定，比例尺預設為 1.0 cm/px
4. 開始即時偵測，HUD 資訊疊加於畫面上

---

## 操作快捷鍵

| 按鍵 | 功能 |
|------|------|
| `q` | 結束程式 |
| `s` | 儲存當前畫面截圖 |
| `g` | 切換輔助線顯示（合法帶、中線） |
| `p` | 切換透視資訊顯示 |
| `R` | 重設透視四角點 |
| `S` | 跳過透視設定 |

---

## 方向燈判斷邏輯

```
車框底部 (tail_band_h0 以下)
┌────────────┬────────────────┬────────────┐
│  左合法帶  │    中間區域    │  右合法帶  │
│ (left_band)│  (忽略燈號)   │(right_band)│
└────────────┴────────────────┴────────────┘
```

1. 偵測到的燈訊號落在左合法帶 → 累積左燈票數
2. 最近 N 幀投票，票數達門檻才輸出 `left` / `right`
3. 兩側分數差距不夠時輸出 `none`，避免誤判

---

## 橫向運動狀態說明

| 狀態 | 說明 |
|------|------|
| `NORMAL` | 正常行駛 |
| `SLOW_SPEED` | 橫向速度過低（近乎靜止） |
| `SNAKING` | 橫向加速度異常，疑似蛇行 |
| `INITIALIZING` | 初始化中（第一幀） |

---

## 輸出 CSV 欄位

`motion_log.csv`

| 欄位 | 說明 |
|------|------|
| `frame` | 幀編號 |
| `t` | 時間戳（秒） |
| `tid` | 車輛追蹤 ID |
| `cx / cy` | 車輛中心像素座標 |
| `lateral_cm` | 相對初始位置的橫向位移（cm） |
| `vx_cmps` | 橫向速度（cm/s） |
| `ax_cmps2` | 橫向加速度（cm/s²） |
| `signal_state` | 方向燈狀態（left / right / none） |

---

## 檔案結構

```
project/
├── combined5.py                        # 主程式（最終整合版）
├── combined_turn_signal_lateral_v2.py  # 前一版（SimpleTracker）
├── combined.py / combined-2.py / ...   # 開發中間版本
├── 1013.py / 1016.py / 1018.py         # 早期模組化版本
├── best.pt                             # 方向燈 YOLO 模型
├── best-1.pt                           # 車體 YOLO 模型
├── motion_log.csv                      # 追蹤資料輸出
├── motion_analysis.csv                 # 分析資料輸出
└── README.md
```

---

## 主要參數說明

| 參數 | 預設值 | 說明 |
|------|--------|------|
| `--conf_motion` | 0.30 | 車體偵測信心門檻 |
| `--conf_turn` | 0.25 | 方向燈偵測信心門檻 |
| `--vote_hist` | 8 | 投票歷史幀數 |
| `--vote_min` | 3 | 輸出判決所需最低票數 |
| `--left_band_w` | 0.30 | 左右合法帶佔車寬比例 |
| `--min_car_area` | 3000 | 車體最小像素面積（過濾遠距小目標） |
