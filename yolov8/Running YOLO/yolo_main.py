from ultralytics import YOLO
import cv2
import cvzone
import math

cap = cv2.VideoCapture("../Videos/traffic.mp4")
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Set width to 1280 pixels
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
model = YOLO("../Project Weight/project_weight_2.pt")

classNames = ['Bike', 'Car', 'Pedestrian', 'Auto weg', 'Cycle Lane', 'Dead-end', 'Speed Limit 100', 'Speed Limit 30',
              'Speed Limit 50', 'Speed Limit 60', 'Speed Limit 80', 'One Way', 'Roundabout', 'Forbidden', 'Priority',
              'Walkway', ' Warning-Bicycle', 'Warning-Junction', 'Warning-Roadworks', 'Warning-Roundabouts',
              'Warning-School', 'Warning-Speedbump', 'Yield Sign', 'Green Light', 'Red Light', 'Yellow Light', 'Truck']

while True:
    success, img = cap.read()
    results = model(img, stream=True)
    for r in results:
        boxes = r.boxes
        for box in boxes:

            # Bounding Box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2-x1, y2-y1
            cvzone.cornerRect(img,(x1, y1, w, h))
            # Confidence
            conf = math.ceil((box.conf[0]*100))/100

            # Class Name
            cls = int(box.cls[0])

            cvzone.putTextRect(img, f'{classNames[cls]} {conf}', (max(0, x1), max(0, y1)), scale=1, thickness=1)

    cv2.imshow("Image", img)
    cv2.waitKey(1)