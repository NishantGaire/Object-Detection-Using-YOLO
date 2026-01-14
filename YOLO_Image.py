# from flask import Flask, render_template, request, jsonify, send_file
# import cv2
# import cvzone
# import math
# import os
# from ultralytics import YOLO
# import base64
# import numpy as np


# app = Flask(__name__)

# # Load YOLOv8 model
# model = YOLO("../weights/custom_weight.pt")

# # Class names for the detected objects
# classNames = ['bicycle', 'bus', 'car', 'motorbike', 'person']


# def run_yolo_inference(file_path):
#     img = cv2.imread(file_path)
#     results = model(img, stream=True)
#     inference_data = []

#     for r in results:
#         boxes = r.boxes
#         for box in boxes:
#             x1,y1,x2,y2=box.xyxy[0]
#             x1,y1,x2,y2=int(x1), int(y1), int(x2), int(y2)
#             print(x1,y1,x2,y2)
#             cv2.rectangle(img, (x1,y1), (x2,y2), (255,0,255),3)
#             conf=math.ceil((box.conf[0]*100))/100
#             cls=int(box.cls[0])
#             label=f'{classNames[cls]}{conf}'
#             t_size = cv2.getTextSize(label, 0, fontScale=2, thickness=2)[0]
#             print(t_size)
#             c2 = x1 + t_size[0], y1 - t_size[1] - 3
#             cv2.rectangle(img, (x1,y1), c2, [255,0,255], -1, cv2.LINE_AA)  # filled
#             cv2.putText(img, label, (x1,y1-2),0, 2,[255,255,255], thickness=2,lineType=cv2.LINE_AA)

#             inference_data.append({'label': classNames[cls], 'accuracy': conf})


#     # Convert image to base64 for rendering in HTML
#     _, img_encoded = cv2.imencode('.png', img)
#     img_base64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')

#     return img_base64, inference_data
