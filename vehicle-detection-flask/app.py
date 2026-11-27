import os
import mimetypes
import base64
import csv
import time
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from ultralytics import YOLO
import cv2
import numpy as np
from datetime import datetime
from flask_socketio import SocketIO, emit
from authlib.integrations.flask_client import OAuth

# --- App & Socket.IO Initialization ---
app = Flask(__name__)
# IMPORTANT: In production, load these from environment variables, not directly in code!
app.config['SECRET_KEY'] = 'a_super_secret_key_change_this_for_production'
app.config['GOOGLE_CLIENT_ID'] = os.environ.get('GOOGLE_CLIENT_ID')
app.config['GOOGLE_CLIENT_SECRET'] = os.environ.get('GOOGLE_CLIENT_SECRET')
socketio = SocketIO(app)

# --- App Configuration ---
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(basedir, 'instance', 'project.db')
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
app.config['DETECT_FOLDER'] = 'static/detections/'
app.config['REPORT_FOLDER'] = 'static/reports/'
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024

db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
oauth = OAuth(app)

# --- Configure Google OAuth ---
oauth.register(
    name='google',
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_kwargs={
        'scope': 'openid email profile'
    }
)

# --- Load Models ---
MODELS = {
    'person': YOLO('models/person.pt'),
    'fruit': YOLO('models/fruit.pt'),
    'skin': YOLO('models/skin.pt')
}

# --- Database Models ---
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=True) # Nullable for Google users
    google_id = db.Column(db.String(30), unique=True, nullable=True)
    name = db.Column(db.String(150), nullable=True)
    histories = db.relationship('DetectionHistory', backref='user', lazy=True)

class DetectionHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    media_type = db.Column(db.String(10))
    original_path = db.Column(db.String(300))
    detected_path = db.Column(db.String(300))
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)

@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

# --- Authentication Routes ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated: return redirect(url_for('dashboard'))
    if request.method == 'POST':
        user = User.query.filter_by(email=request.form.get('email')).first()
        if user and user.password and check_password_hash(user.password, request.form.get('password')):
            login_user(user, remember=True)
            return redirect(url_for('dashboard'))
        flash('Login Unsuccessful. Please check email and password', 'danger')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated: return redirect(url_for('dashboard'))
    if request.method == 'POST':
        if User.query.filter_by(email=request.form.get('email')).first():
            flash('That email is already registered. Please log in or use a different one.', 'danger')
            return redirect(url_for('register'))
        
        hashed_password = generate_password_hash(request.form.get('password'), method='pbkdf2:sha256')
        new_user = User(
            email=request.form.get('email'), 
            name=request.form.get('name'), 
            password=hashed_password
        )
        db.session.add(new_user)
        db.session.commit()
        flash('Your account has been created! You are now able to log in', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# --- Google Auth Routes ---
@app.route('/google/login')
def google_login():
    redirect_uri = url_for('google_auth', _external=True)
    return oauth.google.authorize_redirect(redirect_uri)

@app.route('/google/auth')
def google_auth():
    try:
        token = oauth.google.authorize_access_token()
        userinfo = token.get('userinfo')
        
        if userinfo:
            google_id = userinfo['sub']
            email = userinfo['email']
            name = userinfo['name']
            
            user = User.query.filter_by(google_id=google_id).first()
            if not user:
                user = User.query.filter_by(email=email).first()
                if user:
                    user.google_id = google_id
                else:
                    user = User(google_id=google_id, email=email, name=name, password=None)
                    db.session.add(user)
                db.session.commit()
            
            login_user(user, remember=True)
            return redirect(url_for('dashboard'))
            
    except Exception as e:
        flash(f'Google authentication failed: {e}', 'danger')
        return redirect(url_for('login'))
        
    flash('Google authentication failed.', 'danger')
    return redirect(url_for('login'))

# --- Main Application Routes ---
@app.route('/')
@login_required
def dashboard():
    return render_template('dashboard.html', page='dashboard', user_name=current_user.name or current_user.email)

@app.route('/history')
@login_required
def history_page():
    all_history = DetectionHistory.query.filter_by(user_id=current_user.id).order_by(DetectionHistory.id.desc()).all()
    return render_template('dashboard.html', page='history', all_history=all_history, user_name=current_user.name or current_user.email)

@app.route('/realtime')
@login_required
def realtime():
    return render_template('dashboard.html', page='realtime', user_name=current_user.name or current_user.email)

# --- Backend Logic for Detections and Reports (UNCHANGED) ---
def process_media_sync(media_path, model_name, confidence_threshold):
    model = MODELS.get(model_name, MODELS['person'])
    output_filename = 'detected_' + os.path.basename(media_path)
    output_path = os.path.join(app.config['DETECT_FOLDER'], output_filename)
    media_type = mimetypes.guess_type(media_path)[0]
    
    detections, summary, keyframes = [], {}, []
    processing_time = 0.0
    start_time = time.time()
    speed_stats = {'preprocess': 0.0, 'inference': 0.0, 'postprocess': 0.0}

    if media_type and media_type.startswith('image'):
        image = cv2.imread(media_path)
        h, w, _ = image.shape
        results = model(image, conf=confidence_threshold)[0]
        speed_stats = results.speed
        for box in results.boxes:
            label = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            detections.append({'label': label, 'confidence': f"{conf:.2f}"})
            if label in summary:
                summary[label]['count'] += 1
                summary[label]['confidences'].append(conf)
            else:
                summary[label] = {'count': 1, 'confidences': [conf]}
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, f'{label} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36,255,12), 2)
        cv2.imwrite(output_path, image)
        processing_time = time.time() - start_time
        summary['meta'] = {'resolution': f"{w}x{h}", 'processing_time': f"{processing_time:.2f}s", 'speed_stats': speed_stats}

    elif media_type and media_type.startswith('video'):
        cap = cv2.VideoCapture(media_path)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, total_frames = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        frame_num = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            frame_num += 1
            results = model(frame, conf=confidence_threshold)[0]
            if frame_num == 1: speed_stats = results.speed
            for box in results.boxes:
                label = model.names[int(box.cls[0])]
                conf = float(box.conf[0])
                if frame_num % 15 == 0: 
                    detections.append({'label': label, 'confidence': f"{conf:.2f}", 'frame': frame_num})
                if label in summary:
                    summary[label]['count'] += 1
                    summary[label]['confidences'].append(conf)
                else:
                    summary[label] = {'count': 1, 'confidences': [conf]}
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f'{label} {conf:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (36,255,12), 2)
            out.write(frame)
        cap.release()
        out.release()
        processing_time = time.time() - start_time
        summary['meta'] = {'resolution': f"{w}x{h}", 'total_frames': total_frames, 'processing_time': f"{processing_time:.2f}s", 'speed_stats': speed_stats}
        
        cap_out = cv2.VideoCapture(output_path)
        keyframe_index = total_frames // 2 if total_frames > 0 else 0
        cap_out.set(cv2.CAP_PROP_POS_FRAMES, keyframe_index)
        ret, frame = cap_out.read()
        if ret:
            keyframe_filename = f"kf_{keyframe_index}_{os.path.basename(output_path)}.jpg"
            keyframe_path = os.path.join(app.config['DETECT_FOLDER'], keyframe_filename)
            cv2.imwrite(keyframe_path, frame)
            keyframes.append('/' + keyframe_path.replace('\\', '/'))
        cap_out.release()
    
    for label, data in summary.items():
        if label != 'meta':
            if data['count'] > 0:
                avg_conf = sum(data['confidences']) / data['count']
                summary[label]['avg_confidence'] = f"{avg_conf:.2f}"
            else:
                summary[label]['avg_confidence'] = "N/A"
            if 'confidences' in data:
                del data['confidences']

    return output_path, detections, summary, keyframes

def generate_reports(detections, summary):
    from reportlab.platypus import SimpleDocTemplate, Table, Paragraph, Spacer
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pdf_filename = f'report_{timestamp}.pdf'
    csv_filename = f'report_{timestamp}.csv'
    pdf_path = os.path.join(app.config['REPORT_FOLDER'], pdf_filename)
    csv_path = os.path.join(app.config['REPORT_FOLDER'], csv_filename)

    doc = SimpleDocTemplate(pdf_path, pagesize=letter)
    styles = getSampleStyleSheet()
    story = [Paragraph("Detection Report", styles['Title']), Spacer(1, 12)]
    summary_data = [['Class', 'Count', 'Avg. Confidence']] + [[k, v['count'], v.get('avg_confidence', 'N/A')] for k, v in summary.items() if k != 'meta']
    summary_table = Table(summary_data)
    story.append(Paragraph("Detection Summary", styles['Heading2']))
    story.append(summary_table)
    doc.build(story)

    with open(csv_path, 'w', newline='') as f:
        if not detections: return pdf_path, csv_path
        fieldnames = list(detections[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(detections)
        
    return pdf_path, csv_path

@app.route('/detect', methods=['POST'])
@login_required
def detect():
    if 'media' not in request.files: return jsonify({'error': 'No file part'}), 400
    file = request.files['media']
    if file.filename == '': return jsonify({'error': 'No selected file'}), 400

    filename = secure_filename(file.filename)
    upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(upload_path)
    
    confidence = float(request.form.get('confidence', 0.25))
    
    detected_path, detections, summary, keyframes = process_media_sync(upload_path, request.form.get('model'), confidence)
    
    if detected_path:
        pdf_path, csv_path = generate_reports(detections, summary)
        media_type = 'image' if mimetypes.guess_type(upload_path)[0].startswith('image') else 'video'
        new_history = DetectionHistory(media_type=media_type, original_path=upload_path, detected_path=detected_path, user_id=current_user.id)
        db.session.add(new_history)
        db.session.commit()
        
        return jsonify({
            'success': True, 'media_type': media_type,
            'original_path': '/' + upload_path.replace('\\', '/'),
            'detected_path': '/' + detected_path.replace('\\', '/'),
            'summary': summary, 'keyframes': keyframes,
            'pdf_url': '/' + pdf_path.replace('\\', '/'),
            'csv_url': '/' + csv_path.replace('\\', '/')
        })
    return jsonify({'error': 'File processing failed'}), 500

# --- Socket.IO for Real-time Webcam (UNCHANGED) ---
@socketio.on('video_frame')
def handle_video_frame(data):
    model_name = data.get('model', 'person')
    confidence = data.get('confidence', 0.25)
    model = MODELS.get(model_name, MODELS['person'])
    
    image_data = base64.b64decode(data['image_data'].split(',')[1])
    nparr = np.frombuffer(image_data, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    results = model(frame, conf=confidence, verbose=False)[0]
    boxes = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        boxes.append({'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2, 'label': f'{label} {conf:.2f}'})
        
    emit('response_frame', {'boxes': boxes})

# --- Automatic Folder and Database Creation ---
with app.app_context():
    os.makedirs(os.path.join(basedir, 'instance'), exist_ok=True)
    for folder in [app.config['UPLOAD_FOLDER'], app.config['DETECT_FOLDER'], app.config['REPORT_FOLDER']]:
        os.makedirs(folder, exist_ok=True)
    db.create_all()

if __name__ == '__main__':
    socketio.run(app, debug=True)