import os
import tempfile
import json
import uvicorn
import logging
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

from ipynb.fs.full.extraction import RegulatoryExtractor
from train_ner import train_spacy_ner
from test_speed import run_diagnostic


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_PATH = os.path.join(BASE_DIR, "structured_rules.json")
app = FastAPI(title="Regulatory OCR API")

@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logging.exception("Unhandled server error:")
    return JSONResponse(
        status_code=500,
        content={"status": "error", "message": "Internal server error"}
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the extractor once (models will load here)
extractor = RegulatoryExtractor()

@app.get("/")
async def serve_index():
    return FileResponse(os.path.join(BASE_DIR, "index.html"))



@app.get("/favicon.ico")
async def serve_favicon():
    return FileResponse(os.path.join(BASE_DIR, "favicon.ico")) if os.path.exists(os.path.join(BASE_DIR, "favicon.ico")) else JSONResponse(status_code=204, content="")

@app.get("/api/health")
async def health_check():
    return JSONResponse(content={"status": "ok", "message": "API is available"})

@app.get("/api/rules")
async def get_rules():
    try:
        if os.path.exists(JSON_PATH):
            with open(JSON_PATH, "r", encoding="utf-8") as f:
                rules = json.load(f)
        else:
            rules = []
        return JSONResponse(content={"status": "success", "data": rules})
    except Exception as e:
        logging.exception("Failed to load rules")
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)

@app.post("/api/extract")
async def extract_rules(file: UploadFile = File(...), model: str = "clinical"):
    temp_path = None
    try:
        suffix = f".{file.filename.split('.')[-1]}" if '.' in file.filename else ""
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=BASE_DIR) as temp_file:
            temp_file.write(await file.read())
            temp_path = temp_file.name

        raw_data = extractor.extract_text(temp_path)
        rules = extractor.parse_structured_rules(raw_data, spacy_model=model)

        with open(JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(rules, f, indent=4)

        return JSONResponse(content={"status": "success", "data": {"rules": rules}})
    except Exception as e:
        logging.exception("Extraction error")
        return JSONResponse(content={"status": "error", "message": str(e) or "Extraction failed"}, status_code=500)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/api/extract_path")
async def extract_path(payload: dict):
    path = payload.get("path", "").strip()
    if not path:
        return JSONResponse(status_code=400, content={"status": "error", "message": "No path provided."})

    file_path = os.path.abspath(os.path.join(BASE_DIR, path))
    if not file_path.startswith(BASE_DIR) or not os.path.exists(file_path):
        return JSONResponse(status_code=400, content={"status": "error", "message": "Path not found or invalid."})

    try:
        raw_data = extractor.extract_text(file_path)
        rules = extractor.parse_structured_rules(raw_data, spacy_model="clinical")

        with open(JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(rules, f, indent=4)

        return JSONResponse(content={"status": "success", "data": {"rules": rules}})
    except Exception as e:
        logging.exception("Path extraction error")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e) or "Extraction failed"})




# Setup timing logger

@app.post("/api/train")
async def api_train_ner():
    try:
        # Run training
        train_spacy_ner(model_output_dir="custom_med_ner", iterations=20)
        return JSONResponse(content={"status": "success", "message": "Model trained successfully."})
    except Exception as e:
        logging.exception("Training error")
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)

@app.get("/api/test_speed")
async def api_test_speed():
    try:
        run_diagnostic()
        return JSONResponse(content={"status": "success", "message": "Diagnostic completed. Check server logs."})
    except Exception as e:
        logging.exception("Diagnostic error")
        return JSONResponse(content={"status": "error", "message": str(e)}, status_code=500)



if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
