from ultralytics import YOLO
import cv2

# Load YOLOv8 model (will auto-download first time)
model = YOLO("yolov8n.pt")

# Vehicle classes (COCO dataset)
vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck

def process_video(video_path):
    print("Starting video processing...")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Error: Could not open video.")
        return

    class_names = model.names

    cv2.namedWindow("Traffic Monitoring", cv2.WINDOW_NORMAL)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("✅ End of video")
            break

        # YOLO detection
        results = model(frame)

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])

                if cls in vehicle_classes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    label = class_names[cls]

                    # Draw box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

                    # Draw label
                    cv2.putText(frame, label, (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (0,255,0), 2)

        cv2.imshow("Traffic Monitoring", frame)

        # Press ESC to exit
        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()