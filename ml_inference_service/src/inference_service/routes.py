"""API routes for inference service."""

import pandas as pd
from fastapi import APIRouter, HTTPException
from src.inference_service.schemas import PredictionRequest, PredictionResponse
from src.inference_service.model_loader import model_loader

router = APIRouter()


@router.get("/health")
def health():
    """Return metadata of the currently loaded model."""
    if model_loader.model is None:
        return {"status": "error: model not loaded"}

    meta = model_loader.current_model_metadata or {}
    return {
        "status": "ok",
        "current_model": meta.get("model_name"),
        "version": meta.get("version"),
        "creation_date": meta.get("creation_date"),
        "metrics": meta.get("metrics"),
        "path": meta.get("path"),
    }

@router.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Выполняет предсказание для одного объекта.
    Принимает данные в формате PredictionRequest, конвертирует в DataFrame
    и возвращает результат предсказания.
    """
    # Проверяем, загружена ли модель
    if model_loader.model is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Please check the model registry."
        )

    try:
        # Конвертируем Pydantic-схему в pandas DataFrame.
        # Большинство ML-моделей (XGBoost, Sklearn) ожидают именно такой формат.
        input_df = pd.DataFrame([request.model_dump()])

        # Выполняем предсказание
        prediction = model_loader.model.predict(input_df)[0]

        # Возвращаем ответ согласно схеме PredictionResponse
        return PredictionResponse(prediction=int(prediction))

    except Exception as e:
        # В случае ошибки логируем её и возвращаем 500 статус
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


# {
# "creditscore": 600,
# "geography": "France",
# "gender": "Female",
# "age": 40,
# "tenure": 3,
# "balance": 60000.0,
# "numofproducts": 2,
# "hascrcard": 1,
# "isactivemember": 1,
# "estimatedsalary": 50000.0
# }