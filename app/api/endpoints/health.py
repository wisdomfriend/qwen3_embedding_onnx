"""

"""
import logging
from fastapi import APIRouter
from app.models.schemas import HealthResponse
from app.core.lifespan import get_embedding_model
from app.core.config import ModelConfig

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/", response_model=dict, tags=["health"])
async def root():
    """"""
    return {
        "message": "Qwen3 Embedding ONNX API Service",
        "version": "1.0.0",
        "docs": "/docs"
    }


@router.get("/health", response_model=HealthResponse, tags=["health"])
async def health_check():
    """"""
    model = get_embedding_model()
    
    if model is None:
        return HealthResponse(
            status="unhealthy",
            model=ModelConfig.MODEL_NAME,
            providers=[],
            environment="unknown"
        )
    
    providers = []
    if model.session:
        providers = model.session.get_providers()
    
    return HealthResponse(
        status="healthy",
        model=ModelConfig.MODEL_NAME,
        providers=providers,
        environment="production"
    )

