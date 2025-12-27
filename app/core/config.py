"""

"""
import os
import platform
from pathlib import Path
from typing import List, Any

# 
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# 
class ModelConfig:
    """"""
    # 
    if platform.system().lower().startswith("win"):
        MODEL_PATH = os.getenv(
            "MODEL_PATH",
            r"D:\MyProject\tool_project\qwen3_embedding_onnx\scripts\qwen3_embedding_optimum\model.onnx"
        )
        TOKENIZER_PATH = os.getenv(
            "TOKENIZER_PATH",
            r"D:\MyProject\tool_project\qwen3_embedding_onnx\scripts\qwen3_embedding_optimum"
        )
    else:
        MODEL_PATH = os.getenv(
            "MODEL_PATH",
            "/embeddings/model/Qwen3-Embedding-0.6B-ONNX/model.onnx"
        )
        TOKENIZER_PATH = os.getenv(
            "TOKENIZER_PATH",
            "/embeddings/model/Qwen3-Embedding-0.6B-ONNX"
        )
    
    MODEL_NAME = os.getenv("MODEL_NAME", "qwen3-embedding-0.6b")


# 
class ServiceConfig:
    """"""
    # 
    MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "8"))
    MAX_BATCH_SIZE_ALL = int(os.getenv("MAX_BATCH_SIZE_ALL", "256"))
    
    # 
    #  executorGPU1,works
    EXECUTOR_MAX_WORKERS = int(os.getenv("EXECUTOR_MAX_WORKERS", "2"))
    # Tokenizer executor tokenize 
    TOKENIZER_EXECUTOR_WORKERS = int(os.getenv("TOKENIZER_EXECUTOR_WORKERS", "4"))
    
    # 
    MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_INPUT_LENGTH", "1024"))
    
    # ONNX Runtime
    ONNX_INTER_OP_NUM_THREADS = int(os.getenv("ONNX_INTER_OP_NUM_THREADS", "1"))
    ONNX_LOG_SEVERITY_LEVEL = int(os.getenv("ONNX_LOG_SEVERITY_LEVEL", "3"))
    
    # Embedding归一化（默认True，用于余弦相似度计算）
    NORMALIZE_EMBEDDINGS = os.getenv("NORMALIZE_EMBEDDINGS", "true").lower() == "true"


# 
class ServerConfig:
    """"""
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8080"))
    RELOAD = os.getenv("RELOAD", "false").lower() == "true"
    WORKERS = int(os.getenv("WORKERS", "1"))
    TIMEOUT_KEEP_ALIVE = int(os.getenv("TIMEOUT_KEEP_ALIVE", "300"))
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


# ONNX Runtime Provider
class ProviderConfig:
    """ONNX Runtime Provider"""
    @staticmethod
    def get_providers():
        """"""
        import onnxruntime as ort
        available_providers = ort.get_available_providers()
        
        # ROCMAMD GPUCUDACPU
        if 'ROCMExecutionProvider' in available_providers:
            return [('ROCMExecutionProvider', {'device_id': 0})]
        elif 'CUDAExecutionProvider' in available_providers:
            return [('CUDAExecutionProvider', {'device_id': 0})]
        else:
            return ['CPUExecutionProvider']

