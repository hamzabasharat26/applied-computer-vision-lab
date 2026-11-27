import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile
import cv2
import numpy as np

# ---------------------------
st.set_page_config(page_title="Vechile Detector", layout="wide")
st.title("🦁 YOLOv8 Object & Video Detection App")
st.markdown("Welcome to the **Best Ever YOLO App** – upload an image or video, pick your model, and let's go wild! 🐾")

# ---------------------------
st.sidebar.header("💡 Configuration")
model_choice = st.sidebar.selectbox("Choose YOLOv8 Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
confidence = st.sidebar.slider("Detection Confidence", 0.25, 1.0, 0.5, 0.05)

# Load the model
model = YOLO(model_choice)

# ---------------------------
tab1, tab2 = st.tabs(["📷 Image Detection", "🎥 Video Detection"])

# ---------------------------
with tab1:
    uploaded_img = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if uploaded_img:
        image = Image.open(uploaded_img)
        st.image(image, caption="Uploaded Image", use_column_width=True)

        results = model.predict(image, conf=confidence)
        result_img = results[0].plot()
        st.image(result_img, caption="Detection Result", use_column_width=True)

# ---------------------------
with tab2:
    uploaded_vid = st.file_uploader("Upload a Video", type=["mp4", "mov", "avi"])
    if uploaded_vid:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_vid.read())

        st.video(tfile.name)

        run_detect = st.button("⚡ Run YOLOv8 on Video")
        if run_detect:
            cap = cv2.VideoCapture(tfile.name)
            stframe = st.empty()

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = model.predict(frame_rgb, conf=confidence)
                annotated_frame = results[0].plot()

                stframe.image(annotated_frame, channels="RGB", use_column_width=True)

            cap.release()
