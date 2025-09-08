import cv2
import torch
import numpy as np
import time
from tracker import Sort  # Import SORT tracker

# Load YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')

# Initialize SORT tracker
tracker = Sort()

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Could not open video source")
    exit()

fps_start_time = time.time()
fps_counter = 0
fps_val = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ No frame captured, exiting...")
        break

    fps_counter += 1
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run YOLOv5
    results = model(frame_rgb)
    detections = results.xyxy[0].cpu().numpy()

    dets_for_tracker = []
    for *xyxy, conf, cls in detections:
        x1, y1, x2, y2 = map(int, xyxy)
        dets_for_tracker.append([x1, y1, x2, y2, float(conf)])

    if len(dets_for_tracker) > 0:
        dets_for_tracker = np.array(dets_for_tracker, dtype=np.float32)
    else:
        dets_for_tracker = np.empty((0, 5), dtype=np.float32)

    tracks = tracker.update(dets_for_tracker)

    for track in tracks:
        x1, y1, x2, y2, track_id = track.astype(int)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    if fps_counter >= 10:
        end_time = time.time()
        fps_val = fps_counter / (end_time - fps_start_time)
        fps_start_time = time.time()
        fps_counter = 0

    cv2.putText(frame, f"FPS: {fps_val:.2f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("YOLOv5 + SORT Tracking (Press Q to Exit)", frame)

    # ✅ Detect "q" key OR window close
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty("YOLOv5 + SORT Tracking (Press Q to Exit)", cv2.WND_PROP_VISIBLE) < 1:
        print("👋 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
