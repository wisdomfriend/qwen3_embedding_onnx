"""
Embedding
"""
import os
import numpy as np
import onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer
from typing import List, Dict, Any, Optional
import logging

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Qwen3 Embedding"""
    
    def __init__(
        self,
        model_path: str,
        tokenizer_path: str,
        providers: List[Any],
        max_workers: int = 2,
        tokenizer_executor_workers: int = 4,
        inter_op_num_threads: int = 1,
        log_severity_level: int = 3
    ):
        """
        
        
        Args:
            model_path: ONNX
            tokenizer_path: Tokenizer
            providers: ONNX Runtime
            max_workers:  GPU  1-2
            tokenizer_executor_workers: Tokenizer CPU 
            inter_op_num_threads: ONNX Runtime
            log_severity_level: ONNX Runtime
        """
        self.tokenizer = None
        self.pad_token_id = 0
        self.session = None
        #  executor GPU 
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        # Tokenizer executor tokenize 
        self.tokenizer_executor = ThreadPoolExecutor(max_workers=tokenizer_executor_workers)
        self.model_path = model_path
        self.tokenizer_path = tokenizer_path
        
        self._load_model(providers, inter_op_num_threads, log_severity_level)
    
    def _load_model(
        self,
        providers: List[Any],
        inter_op_num_threads: int,
        log_severity_level: int
    ):
        """tokenizer"""
        try:
            # tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_path,
                trust_remote_code=True
            )
            self.pad_token_id = self.tokenizer.pad_token_id or 0
            logger.info(f"Tokenizer loaded from {self.tokenizer_path}")
            logger.info(f"Vocabulary size: {self.tokenizer.vocab_size}")
            
            # 
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found at {self.model_path}")
            
            # ONNX Runtime
            sess_options = ort.SessionOptions()
            sess_options.log_severity_level = log_severity_level
            sess_options.intra_op_num_threads = inter_op_num_threads
            
            self.session = ort.InferenceSession(
                self.model_path,
                sess_options=sess_options,
                providers=providers
            )
            logger.info(f"ONNX Runtime session created")
            logger.info(f"Available providers: {self.session.get_providers()}")
            
        except Exception as e:
            logger.exception(f"Model loading failed: {str(e)}")
            # 
            self.tokenizer = None
            self.session = None
            raise RuntimeError(f"Model initialization failed: {str(e)}")
    
    def tokenize(
        self,
        texts: List[str],
        max_length: int = 1024,
        return_tensors: str = "np"
    ) -> Dict[str, np.ndarray]:
        """
        Tokenize
        
        Args:
            texts: 
            max_length: 
            return_tensors:  ('np'  'pt')
            
        Returns:
            tokenized
        """
        if self.tokenizer is None:
            raise RuntimeError("Tokenizer not loaded")
        
        processed = self.tokenizer(
            texts,
            return_tensors=return_tensors,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False
        )
        
        return processed
    
    def process_tokenized_input(
        self,
        tokenized_inputs: List[List[int]],
        max_length: int = 1024
    ) -> Dict[str, np.ndarray]:
        """
        tokenized
        
        Args:
            tokenized_inputs: token ID
            max_length: 
            
        Returns:
            
        """
        input_ids = []
        attention_masks = []
        
        for tokens in tokenized_inputs:
            truncated = tokens[:max_length]
            pad_length = max_length - len(truncated)
            padded = truncated + [self.pad_token_id] * pad_length
            input_ids.append(padded)
            attention_masks.append([1] * len(truncated) + [0] * pad_length)
        
        return {
            "input_ids": np.array(input_ids, dtype=np.int64),
            "attention_mask": np.array(attention_masks, dtype=np.int64),
            "total_tokens": sum(len(t[:max_length]) for t in tokenized_inputs)
        }
    
    def inference(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        normalize: bool = True
    ) -> np.ndarray:
        """
        执行推理
        
        Args:
            input_ids: token IDs
            attention_mask: 注意力掩码
            normalize: 是否进行L2归一化（默认True，用于余弦相似度计算）
            
        Returns:
            embeddings（如果normalize=True，则返回归一化后的向量）
        """
        if self.session is None:
            raise RuntimeError("ONNX session not loaded")
        
        feed_dict = {
            "input_ids": input_ids.astype(np.int64),
            "attention_mask": attention_mask.astype(np.int64)
        }
        
        # 检查模型是否需要 position_ids
        input_names = [inp.name for inp in self.session.get_inputs()]
        if 'position_ids' in input_names:
            batch_size, seq_length = input_ids.shape
            position_ids = np.arange(seq_length, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)
            feed_dict['position_ids'] = position_ids
        
        outputs = self.session.run(None, feed_dict)
        
        # Qwen3-Embedding 使用 outputs[1] (pooler_output)
        # 如果只有一个输出，使用最后一个token
        if len(outputs) >= 2:
            embeddings = outputs[1]
        elif len(outputs) == 1:
            last_hidden_state = outputs[0]
            embeddings = last_hidden_state[:, -1, :]
        else:
            raise ValueError(f"模型没有输出，输出数量: {len(outputs)}")
        
        # L2归一化（用于余弦相似度计算）
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            # 只对非零向量进行归一化，避免除零
            embeddings = np.where(norms > 0, embeddings / norms, embeddings)
        
        return embeddings
    
    def __del__(self):
        """"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)
        if hasattr(self, 'tokenizer_executor'):
            self.tokenizer_executor.shutdown(wait=False)

