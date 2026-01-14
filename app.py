import os
from tkinter import Image
import cv2
from flask import Flask, render_template, Response, session, request, jsonify, send_file
from flask_wtf import FlaskForm
from werkzeug.utils import secure_filename
from wtforms import FileField, SubmitField
from wtforms.validators import InputRequired
from ultralytics import YOLO
import cvzone
import math
from flask_migrate import Migrate
import base64
from YOLO_Video import video_detection
from flask_sqlalchemy import SQLAlchemy
import matplotlib.pyplot as plt
from io import BytesIO

app = Flask(__name__)
app.config['SECRET_KEY'] = 'nishantgaire'
app.config['UPLOAD_FOLDER'] = 'uploads'

# Configure the SQLite database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False  # Disable modification tracking, as it's not needed here


# Create the database instance
db = SQLAlchemy(app)

migrate = Migrate(app, db)


# Define the User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)


class UploadFileForm(FlaskForm):
    file = FileField("File", validators=[InputRequired()])
    submit = SubmitField("Run")


# Load YOLOv8 model
model = YOLO("../weights/best.pt")

class_precision_recall = {
    '20': {'precision': 0.88, 'recall': 0.976},
    '30': {'precision': 0.962, 'recall': 0.938},
    'Forward': {'precision': 0.814, 'recall': 0.817},
    'Forward Left': {'precision': 0.791, 'recall': 0.731},
    'Green Light': {'precision': 0.922, 'recall': 0.873},
    'Left': {'precision': 0.948, 'recall': 0.834},
    'No Entry': {'precision': 0.979, 'recall': 0.941},
    'No Left': {'precision': 0.921, 'recall': 0.903},
    'No Parking': {'precision': 0.92, 'recall': 0.953},
    'No Right': {'precision': 0.848, 'recall': 0.863},
    'Parking': {'precision': 0.979, 'recall': 0.949},
    'Red Light': {'precision': 0.938, 'recall': 0.89},
    'Right': {'precision': 0.961, 'recall': 0.967},
    'Stall': {'precision': 0.981, 'recall': 0.981},
    'Stop': {'precision': 0.943, 'recall': 0.975},
    'Yellow Light': {'precision': 0.933, 'recall': 0.889},
}

classNames = ['20', '30', 'Forward', 'Forward Left', 'Green Light', 'Left', 'No Entry', 'No Left', 'No Parking', 'No Right','Parking', 'Red Light', 'Right', 'Stall', 'Stop','Yellow Light']

def plot_precision_recall(precision, recall):
    plt.figure(figsize=(5, 3))
    categories = ['Precision', 'Recall']
    values = [precision, recall]
    plt.bar(categories, values, color=['blue', 'green'])
    plt.ylim(0, 1.0)
    plt.title('Precision and Recall')
    buf = BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def run_yolo_inference(file_path):
    img = cv2.imread(file_path)
    results = model(img, stream=True)
    inference_data = []

    precision = 0.8
    recall = 0.8

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 3)
            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            label = f'{classNames[cls]}'
            t_size = cv2.getTextSize(label, 0, fontScale=2, thickness=2)[0]
            c2 = x1 + t_size[0], y1 - t_size[1] - 3
            cv2.rectangle(img, (x1, y1), c2, [255, 0, 255], -1, cv2.LINE_AA)  # filled
            cv2.putText(img, label, (x1, y1 - 2), 0, 2, [255, 255, 255], thickness=2, lineType=cv2.LINE_AA)

            # Append detection data for rendering in HTML
            inference_data.append({'label': classNames[cls], 'accuracy': conf})

            metrics = class_precision_recall.get(label) 
            precision = metrics['precision']
            recall = metrics['recall']

    # Generate detection text based on inference data
    if len(inference_data) > 0:
        detection_text = f"It detected the sign {inference_data[0]['label']} with {inference_data[0]['accuracy']*100}% accuracy."
    else:
        detection_text = "No signs were detected."
        

    # Convert image to base64 for rendering in HTML
    plot_img = plot_precision_recall(precision, recall)
    _, img_encoded = cv2.imencode('.png', img)
    img_base64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')

    return img_base64, inference_data, detection_text, plot_img



def run_yolo_inference_video(video_path):
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    result_frames = []

    for _ in range(frame_count):
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, stream=True)

        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                conf = math.ceil((box.conf[0] * 100)) / 100
                cls = int(box.cls[0])
                
                cvzone.putTextReact(frame, f'{classNames[cls]} {conf}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 2)

        _, img_encoded = cv2.imencode('.png', frame)
        img_base64 = base64.b64encode(img_encoded.tobytes()).decode('utf-8')
        result_frames.append(img_base64)

    cap.release()
    return result_frames


def generate_frames(path_x=''):
    yolo_output = video_detection(path_x)
    for detection_ in yolo_output:
        ref, buffer = cv2.imencode('.jpg', detection_)

        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


def generate_frames_web(path_x):
    yolo_output = video_detection(path_x)
    for detection_ in yolo_output:
        ref, buffer = cv2.imencode('.jpg', detection_)

        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/')
def index():
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def login():
    # Handle login logic here
    username = request.form['username']
    password = request.form['password']
    user = User.query.filter_by(username=username).first()  # Query the database for the user
    if user and user.password == password:  # Check if the user exists and the password matches
        return render_template('home.html')
    else:
        error_message = 'Invalid username or password. Please try again.'
        return render_template('login.html', error=error_message)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        # Handle signup logic here
        username = request.form['username']
        password = request.form['password']
        # Check if the username is already taken
        if User.query.filter_by(username=username).first():
            error_message = 'Username already taken'
            return render_template('signup.html', error=error_message)
            
        # Create a new User object and add it to the database
        new_user = User(username=username, password=password)
        db.session.add(new_user)
        db.session.commit()
        return render_template('login.html')
    return render_template('signup.html')

@app.route('/image', methods=['GET', 'POST'])
def imgRef():
    session.clear()
    return render_template('image.html')


@app.route('/FrontPage', methods=['GET', 'POST'])
def front():
    form = UploadFileForm()
    if form.validate_on_submit():
        file = form.file.data
        file.save(os.path.join(os.path.abspath(os.path.dirname(__file__)), app.config['UPLOAD_FOLDER'],
                               secure_filename(file.filename)))
        session['video_path'] = os.path.join(os.path.abspath(os.path.dirname(__file__)), app.config['UPLOAD_FOLDER'],
                                             secure_filename(file.filename))
    return render_template('video.html', form=form)

@app.route('/video')
def video():
    return Response(generate_frames(path_x=session.get('video_path', None)), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/webapp')
def webapp():
    return Response(generate_frames_web(path_x=0), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        warning_message = "No file selected. Please choose a file to upload."
        return render_template('image.html', warning=warning_message)

    file = request.files['file']

    if file.filename == '':
        warning_message = "No file selected. Please choose a file to upload."
        return render_template('image.html', warning=warning_message)

    uploads_dir = os.path.join(app.root_path, 'uploads')
    os.makedirs(uploads_dir, exist_ok=True)
    file_path = os.path.join(uploads_dir, secure_filename(file.filename))
    file.save(file_path)

    # Run YOLO inference and get detection results and detection text
    result_img, inference_data, detection_text, plot_img = run_yolo_inference(file_path)

    return render_template('image.html', result_img_path=result_img, plot_img=plot_img, inference_data=inference_data, detection_text=detection_text)


        
@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'file' not in request.files:
        warning_message = "No file selected. Please choose a video file to upload."
        return render_template('video.html', warning=warning_message)

    file = request.files['file']

    if file.filename == '':
        warning_message = "No file selected. Please choose a video file to upload."
        return render_template('video.html', warning=warning_message)

    uploads_dir = os.path.join(app.root_path, 'uploads')
    os.makedirs(uploads_dir, exist_ok=True)
    file_path = os.path.join(uploads_dir, secure_filename(file.filename))
    file.save(file_path)

    # Run YOLO inference on video and get result frames and inference data
    result_frames, inference_data = run_yolo_inference_video(file_path)

    return jsonify({'result_frames': result_frames, 'inference_data': inference_data})


if __name__ == "__main__":
    app.run(debug=True)
