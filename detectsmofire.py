from ultralytics import YOLO
import cv2

# ==============================
# CONFIG
# ==============================
MODEL_PATH = "runs/detect/train2/weights/best.pt"
VIDEO_SOURCE = "firesmo22.mp4"       # 0 = webcam or "fire.mp4"
CONF_THRESHOLD = 0.3
REQUIRED_FRAMES = 60    # fire+smoke must persist this long

# ==============================
# INIT
# ==============================
model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_SOURCE)

fire_smoke_counter = 0
alert_triggered = False

# ==============================
# LOOP
# ==============================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=CONF_THRESHOLD)

    fire_detected = False
    smoke_detected = False

    for box in results[0].boxes:
        cls_id = int(box.cls[0])

        if cls_id == 0:      # fire
            fire_detected = True
        elif cls_id == 1:    # smoke
            smoke_detected = True

    # ==============================
    # PERSISTENCE LOGIC
    # ==============================
    if fire_detected and smoke_detected:
        fire_smoke_counter += 1
    else:
        fire_smoke_counter = 0
        alert_triggered = False

    # ==============================
    # ALERT
    # ==============================
    if fire_smoke_counter >= REQUIRED_FRAMES and not alert_triggered:
        print("🚨🚨 REAL FIRE CONFIRMED 🚨🚨")
        alert_triggered = True

    # ==============================
    # VISUAL FEEDBACK
    # ==============================
    annotated_frame = results[0].plot()

    if fire_smoke_counter > 0:
        cv2.putText(
            annotated_frame,
            f"Fire+Smoke Frames: {fire_smoke_counter}",
            (30, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )

    if alert_triggered:
        cv2.putText(
            annotated_frame,
            "🔥🔥 REAL FIRE ALERT 🔥🔥",
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )

    cv2.imshow("🔥 Fire & Smoke Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
