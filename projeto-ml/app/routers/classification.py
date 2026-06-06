from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.models.classification import train, predict
from app.datasources.public_api import fetch_prf_accidents

router = APIRouter(prefix="/classify", tags=["Classificação PRF"])


class PredictRequest(BaseModel):
    uf: str
    br: int
    km: float
    fase_dia: str
    sentido_via: str
    condicao_metereologica: str
    tipo_pista: str
    tracado_via: str
    uso_solo: str
    pessoas: int
    veiculos: int


@router.post("/train")
def train_model(year: int = 2023):
    """Treina o modelo com dados públicos da PRF para o ano especificado."""
    try:
        df = fetch_prf_accidents(year)
        metrics = train(df)
        return {"status": "trained", "metrics": metrics}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/predict")
def predict_severity(body: PredictRequest):
    """Prediz a classificação de gravidade de um acidente."""
    try:
        result = predict(body.dict())
        return result
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="Modelo não treinado. Execute /classify/train primeiro.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
