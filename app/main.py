"""
FastAPI 
"""
import logging
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from app.core.logging_config import setup_logging
from app.core.lifespan import lifespan
from app.core.middleware import log_requests_middleware
from app.core.exceptions import (
    not_found_handler,
    global_exception_handler,
    validation_exception_handler
)
from app.core.config import ServerConfig, ModelConfig
from app.api.routes import api_router

# 
setup_logging(ServerConfig.LOG_LEVEL)
logger = logging.getLogger(__name__)

#  FastAPI 
app = FastAPI(
    title="Qwen3 Embedding ONNX API Service",
    description="High-performance Qwen3 embedding service based on ONNX Runtime",
    version="1.0.0",
    lifespan=lifespan
)

# 
# app.middleware("http")(log_requests_middleware)

# 
app.add_exception_handler(404, not_found_handler)
app.add_exception_handler(Exception, global_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)

# 
app.include_router(api_router)

