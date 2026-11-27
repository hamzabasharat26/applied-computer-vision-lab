from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import google.generativeai as genai
import os
import json

app = FastAPI()

# --- Load API Key ---
API_KEY = os.getenv("GEMINI_API_KEY")

# Fallback to config.json if env var not set
if not API_KEY:
    try:
        with open("config.json", "r") as f:
            data = json.load(f)
            API_KEY = data.get("GEMINI_API_KEY")
    except FileNotFoundError:
        API_KEY = None

if not API_KEY:
    raise RuntimeError(
        "❌ No API key found. Please set GEMINI_API_KEY as an environment variable "
        "or add it to config.json"
    )

genai.configure(api_key=API_KEY)

# Serve frontend (static HTML/JS/CSS)
app.mount("/", StaticFiles(directory="static", html=True), name="static")

@app.post("/generate-cv")
async def generate_cv(request: Request):
    try:
        data = await request.json()

        # Build prompt
        prompt = f"""
        Generate a professional CV in Markdown format based on this data:

        Full Name: {data.get('full_name')}
        Phone: {data.get('phone')}
        Email: {data.get('email')}
        LinkedIn: {data.get('linkedin_url')}
        Target Job Title: {data.get('job_title_target')}

        Summary Keywords: {', '.join(data.get('summary_keywords', []))}

        Education:
        {data.get('education')}

        Work Experience:
        {data.get('work_experience')}

        Skills:
        {data.get('skills')}
        """

        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)

        return {"cv_text": response.text}

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
