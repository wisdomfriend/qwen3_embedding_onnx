"""
Token
"""
import tiktoken
import logging
from typing import List

logger = logging.getLogger(__name__)

#  OpenAI tokenizer token IDs
try:
    encoding = tiktoken.get_encoding("cl100k_base")
except Exception as e:
    logger.warning(f"Failed to load tiktoken encoding: {e}")
    encoding = None


def decode_token_ids(token_ids: List[int]) -> str:
    """
     token IDs 
    
    Args:
        token_ids: token ID 
        
    Returns:
        
    """
    if encoding is None:
        raise RuntimeError("Tiktoken encoding not available")
    
    try:
        return encoding.decode(token_ids)
    except Exception as e:
        logger.error(f"Failed to decode token IDs: {e}")
        raise


def get_optimal_max_length(model, texts: List[str], max_length: int = 1024) -> int:
    """
    tokenizemax_length
    
    Args:
        model: EmbeddingModel 
        texts: 
        max_length: 
        
    Returns:
         max_length
    """
    # tokenizetoken
    token_counts = []
    for text in texts:
        tokens = model.tokenizer.encode(text, add_special_tokens=False)
        token_counts.append(len(tokens))
    
    # 8
    optimal_length = min(max(token_counts) + 8, max_length) if token_counts else max_length
    
    return optimal_length

