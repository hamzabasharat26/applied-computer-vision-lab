# Applied Computer Vision Lab

A collection of independent computer vision and generative AI prototypes: detection web apps, depth-camera measurement, keypoint-based image registration and training notebooks. Each folder stands alone; these are learning and prototype projects rather than a packaged library.

## Contents

| Folder | What it does | Stack |
|---|---|---|
| `flask-cv-app` | Person, fruit and skin detection on uploads and webcam, with user accounts, history and reports | Flask, Socket.IO, Ultralytics YOLO, ReportLab |
| `vehicle-detection-flask` | The same detection platform with Google sign-in added | Flask, Authlib, Ultralytics YOLO |
| `vehicle-detection` | Image and video detection with selectable YOLOv8 sizes | Streamlit, Ultralytics |
| `segmentation` | Runs a segmentation model on a single image | Ultralytics, OpenCV |
| `keypoint-image-registration` | SIFT matching with RANSAC homography, plus manual keypoint annotation tools | OpenCV, NumPy, Matplotlib |
| `oak-d-depth` | Point-to-point 3D measurement with a Luxonis OAK-D; `dis_meas.py` targets a ZED camera | DepthAI, ZED SDK |
| `dinov3-demo` | Visualises DINOv3 patch features for an image | PyTorch, scikit-learn |
| `image-ai-app` | Text-to-image web app using local Stable Diffusion v1.4 weights on CPU | Flask, Diffusers |
| `ai-cv-web-app` | CV (resume) text generator, not computer vision | FastAPI, Gemini API |
| `notebooks` | YOLO training notebooks: bone fracture, person detection, licence plate detection | Ultralytics, Roboflow, Colab |

## Running a folder

```bash
cd flask-cv-app
python -m venv .venv
.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Folders without a `requirements.txt` list their dependencies in the imports of each script.

## Things you need to supply

- **Model weights are not included.** The Flask apps expect `models/person.pt`, `models/fruit.pt` and `models/skin.pt`; `segmentation` expects `seg.pt`.
- **Datasets and media are not included.** Notebooks download datasets from Roboflow.
- **Some scripts contain local file paths** (for example in `dinov3-demo` and `segmentation`). Change them to your own files.
- **Notebook outputs are removed.**

## Configuration

Credentials are not included. Copy `.env.example` and set `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET` and `ROBOFLOW_API_KEY` as environment variables. `ai-cv-web-app` also reads `GEMINI_API_KEY`. Model names used by third-party APIs may need updating.

The Flask apps carry a placeholder `SECRET_KEY`; replace it before deploying.
