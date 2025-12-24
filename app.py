#app.py
#uvicorn app:app --host 0.0.0.0 --port 8000 --reload

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from services.cnn_service import CNNService
import logging
import json
from src.utils import log_return

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Audio CNN API", description="Audio classification with CNN", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

cnn_service = CNNService()

@app.on_event("startup")
async def startup_event():
    logger.info("loading CNN model")
    cnn_service.load_model()
    logger.info("loaded")

@log_return("GET /")
@app.get("/")
async def root():
    return {
        "message": "Audio CNN API",
        "version": "1.0.0",
        "endpoints": {"health": "GET /health", "predict": "POST /predict"}
    }

@log_return("GET /health")
@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": cnn_service.is_model_loaded(), "service": "audio-cnn"}

@app.post("/predict")
async def predict(audio: UploadFile = File(...)):
    try:
        if not audio.filename:
            raise HTTPException(status_code=400, detail="파일 이름이 없습니다")
        ext = audio.filename.split(".")[-1].lower()
        allowed = ["wav", "mp3", "m4a", "flac", "ogg"]
        if ext not in allowed:
            raise HTTPException(status_code=400, detail=f"not allowed file. allowed: {', '.join(allowed)}")
        data = await audio.read()
        if not data:
            raise HTTPException(status_code=400, detail="empty file")
        out = cnn_service.infer(data, ext)
        content = {
            "success": True,
            "filename": audio.filename,
            "code": out["code"],
            "label": out["label"],
            "confidence": out["confidence"],
            "probs": out["probs"]
        }
        try:
            logger.info("return [POST /predict]: %s", json.dumps(content, ensure_ascii=False, default=str))
        except Exception:
            logger.exception("failed to log return for POST /predict")
        return JSONResponse(
            status_code=200,
            content=content,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("inference error")
        raise HTTPException(status_code=500, detail=f"추론 실패: {str(e)}")

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
