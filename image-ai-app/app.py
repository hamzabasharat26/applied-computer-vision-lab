import os
import io
import torch
from flask import Flask, render_template, request, jsonify, send_file
from dotenv import load_dotenv
from diffusers import DiffusionPipeline

# --- Initialization ---
load_dotenv()
app = Flask(__name__)

# --- CONFIGURATION: Point this to your downloaded model folder ---
SD_MODEL_PATH = './models/sd-v1-4'
models = {}

# --- Model Loading (for CPU) ---
def load_model():
    print(f"Loading Stable Diffusion v1.4 model from {SD_MODEL_PATH} onto CPU...")
    try:
        pipe = DiffusionPipeline.from_pretrained(SD_MODEL_PATH)
        models['sd_pipe'] = pipe
        print("✅ Vision AI Platform Ready. Model loaded successfully.")
    except Exception as e:
        print(f"❌ Critical Error: Could not load the model: {e}")

load_model()

# --- Flask Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/generate-image', methods=['POST'])
def generate_image():
    if 'sd_pipe' not in models:
        return jsonify({"error": "Model not loaded. Check server logs."}), 503

    data = request.json
    user_prompt = data.get("prompt")
    negative_prompt = data.get("negative_prompt", "")
    steps = int(data.get("steps", 30)) # Increased default steps for quality
    guidance_scale = float(data.get("guidance_scale", 8.0)) # Slightly higher guidance
    width = int(data.get("width", 512))
    height = int(data.get("height", 512))
    seed = data.get("seed")

    # --- PROMPT ENGINEERING FOR HIGHER QUALITY ---
    # We add "magic words" to the user's prompt to guide the model better.
    quality_enhancers = "photorealistic, 4k, 8k, high quality, masterpiece, detailed, professional photography"
    enhanced_prompt = f"{user_prompt}, {quality_enhancers}"
    
    # --- Seed Handling for Reproducibility ---
    generator = None
    if seed and seed != -1:
        try:
            seed_int = int(seed)
            generator = torch.Generator().manual_seed(seed_int)
        except ValueError:
            return jsonify({"error": "Invalid seed."}), 400

    print(f"Generating: '{enhanced_prompt}' | Steps: {steps}, CFG: {guidance_scale}, Seed: {seed}, Size: {width}x{height}")
    
    try:
        image = models['sd_pipe'](
            prompt=enhanced_prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
        ).images[0]

        byte_io = io.BytesIO()
        image.save(byte_io, 'PNG')
        byte_io.seek(0)

        print("✅ Image generated.")
        return send_file(byte_io, mimetype='image/png')
    except Exception as e:
        print(f"❌ Error during generation: {e}")
        return jsonify({"error": f"Server error: {e}"}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', threaded=False)