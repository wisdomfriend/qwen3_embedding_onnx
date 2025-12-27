"""
API
"""
from fastapi import APIRouter
from app.api.endpoints import health, embeddings

# 
api_router = APIRouter()

# 
api_router.add_api_route("/", health.root, methods=["GET"], tags=["health"])
api_router.add_api_route("/health", health.health_check, methods=["GET"], tags=["health"])

# Embedding
api_router.add_api_route("/v1/embeddings", embeddings.create_embeddings, methods=["POST"], tags=["embeddings"])

