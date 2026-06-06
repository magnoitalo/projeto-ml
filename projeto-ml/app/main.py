from fastapi import FastAPI
from app.routers import classification

app = FastAPI(title="ML Microsserviço – PRF Acidentes", version="1.0.0")

app.include_router(classification.router)

@app.get("/health")
def health():
    return {"status": "ok"}
