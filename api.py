"""
FastAPI REST API for DeepGuard / Sach-AI
Endpoint: POST /detect

Run with:
  uvicorn api:app --host 0.0.0.0 --port 8000 --reload
"""

import tempfile
import os
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse

import config
from utils.inference import DeepGuardInference

app = FastAPI(
    title="DeepGuard / Sach-AI API",
    description="Multimodal Deepfake Detection — Video, Audio, Image",
    version="1.0.0",
)

# Lazy global engine
_engine: DeepGuardInference = None

def get_engine() -> DeepGuardInference:
    global _engine
    if _engine is None:
        _engine = DeepGuardInference(load_pretrained_weights=True)
    return _engine


SUPPORTED_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".webm",   # video
    ".wav", ".mp3", ".flac", ".ogg", ".m4a",   # audio
    ".jpg", ".jpeg", ".png", ".bmp",            # image
}


@app.get("/")
def root():
    return {"message": "DeepGuard / Sach-AI API is running", "device": config.DEVICE}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    """
    Upload any video, audio, or image file.
    Returns verdict + confidence scores per modality.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {ext}. "
                   f"Supported: {sorted(SUPPORTED_EXTS)}"
        )

    # Write to temp file
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        engine = get_engine()
        result = engine.predict(tmp_path)
        return JSONResponse(content=result.to_dict())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.get("/health")
def health():
    return {"status": "ok", "device": config.DEVICE}
