# Object Detection Using YOLO (Flask Web App)

This project is a **Flask-based web application** for **object detection using a custom-trained YOLOv8 model**. It allows users to upload images or videos through a web interface and performs object detection on traffic signs and signals. The detected results are displayed visually with bounding boxes, labels, confidence scores, and simple performance visualizations.

The project combines **computer vision**, **deep learning**, and **backend web development** to demonstrate a complete end-to-end object detection pipeline using YOLO, Flask, OpenCV, and SQLite.

This repository is intended for **learning, experimentation, and demonstration purposes**.

---

## Features

- Image upload and object detection
- Video upload and frame-by-frame detection
- Live detection streaming using multipart responses
- Custom YOLOv8 model integration
- Precision and Recall visualization for detected classes
- Simple user authentication (login & signup)
- SQLite database using SQLAlchemy
- Image preprocessing script for dataset preparation

---

## Detected Classes

The YOLO model used in this project is trained to detect the following **traffic signs and signals**:

- 20  
- 30  
- Forward  
- Forward Left  
- Green Light  
- Left  
- No Entry  
- No Left  
- No Parking  
- No Right  
- Parking  
- Red Light  
- Right  
- Stall  
- Stop  
- Yellow Light  

Each detected class is displayed with a bounding box and label on the output image or video frame.

---

## Web Application Overview

### Authentication System

The application includes a basic authentication system:

- **Signup**: Create a new user
- **Login**: Authenticate existing users
- User credentials are stored in an SQLite database

Routes involved:
- `/` – Login page  
- `/signup` – Signup page  
- `/login` – Login submission  

> ⚠️ Passwords are currently stored in plain text. This is acceptable for demos and coursework but **not recommended for production use**.

---

### Image Detection Workflow

Users can upload an image and receive:

- The processed image with bounding boxes and labels
- Confidence score for each detected object
- A descriptive sentence such as:  
  *“It detected the sign Stop with 95% accuracy.”*
- A bar chart visualizing **Precision vs Recall** for the detected class

Routes:
- `/image`  
- `/upload` (POST)

---

### Video Detection Workflow

The application supports video-based detection in two modes:

#### 1. Video Upload Detection
- Users upload a video file
- YOLO runs on each frame
- Processed frames are returned as base64-encoded images

Route:
- `/upload_video` (POST)

#### 2. Live / Streamed Detection
- Streams YOLO-processed frames using multipart HTTP responses
- Suitable for webcam or near real-time processing

Routes:
- `/FrontPage`  
- `/video`  
- `/webapp`  

---

## YOLO Model Details

The application loads a custom YOLOv8 model using the Ultralytics library:

```python
model = YOLO("../weights/best.pt")
