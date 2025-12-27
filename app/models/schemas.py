"""
APIPydantic Schemas
"""
from typing import List, Union, Optional
from pydantic import BaseModel, field_validator
from app.core.config import ModelConfig


class EmbeddingRequest(BaseModel):
    """Embedding"""
    input: Union[str, List[str], List[List[int]]]
    model: str = ModelConfig.MODEL_NAME
    encoding_format: Optional[str] = None
    dimensions: Optional[int] = None
    user: Optional[str] = None
    
    @field_validator('input')
    @classmethod
    def validate_input(cls, v):
        if isinstance(v, str):
            return v
        elif isinstance(v, list):
            if len(v) == 0:
                raise ValueError("Input list cannot be empty")
            if all(isinstance(item, str) for item in v):
                return v
            elif all(isinstance(item, list) for item in v) and all(
                    isinstance(subitem, int) for item in v for subitem in item):
                return v
            raise ValueError("Input must be strings, list of strings, or list of integer lists")
        raise ValueError("Invalid input type")
    
    @field_validator('encoding_format')
    @classmethod
    def validate_encoding_format(cls, v):
        if v is not None and v not in ["float", "base64"]:
            raise ValueError("encoding_format must be 'float' or 'base64'")
        return v
    
    @field_validator('dimensions')
    @classmethod
    def validate_dimensions(cls, v):
        if v is not None and (v <= 0 or v > 4096):
            raise ValueError("dimensions must be a positive integer not exceeding 4096")
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "input": "",
                "model": ModelConfig.MODEL_NAME,
                "encoding_format": None
            }
        }


class EmbeddingData(BaseModel):
    """Embedding"""
    object: str = "embedding"
    index: int
    embedding: Union[List[float], str]  # base64
    
    class Config:
        json_schema_extra = {
            "example": {
                "object": "embedding",
                "index": 0,
                "embedding": [0.1, 0.2, 0.3, ...]
            }
        }


class EmbeddingUsage(BaseModel):
    """Token"""
    prompt_tokens: int
    total_tokens: int
    processing_time: Optional[float] = None
    
    class Config:
        json_schema_extra = {
            "example": {
                "prompt_tokens": 10,
                "total_tokens": 10,
                "processing_time": 0.123
            }
        }


class EmbeddingResponse(BaseModel):
    """Embedding"""
    object: str = "list"
    data: List[EmbeddingData]
    model: str
    usage: EmbeddingUsage
    
    class Config:
        json_schema_extra = {
            "example": {
                "object": "list",
                "data": [
                    {
                        "object": "embedding",
                        "index": 0,
                        "embedding": [0.1, 0.2, 0.3, ...]
                    }
                ],
                "model": ModelConfig.MODEL_NAME,
                "usage": {
                    "prompt_tokens": 10,
                    "total_tokens": 10
                }
            }
        }


class HealthResponse(BaseModel):
    """"""
    status: str
    model: str
    providers: List[str]
    environment: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "model": ModelConfig.MODEL_NAME,
                "providers": ["CPUExecutionProvider"],
                "environment": "production"
            }
        }

