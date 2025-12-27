# Qwen3 Embedding OptimumONNX - 
import os
import torch
import numpy as np
from transformers import AutoTokenizer

# 
os.environ['HF_HOME'] = r'C:\Users\62792\.cache\huggingface'
os.environ['SENTENCE_TRANSFORMERS_HOME'] = r'C:\Users\62792\.cache\huggingface\hub'
model_name = r"C:\Users\62792\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B\snapshots\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418"


def convert_qwen3_to_onnx_optimum():
    """OptimumQwen3 EmbeddingONNX"""
    print(" OptimumQwen3 EmbeddingONNX ()...")
    
    # 

    max_length = 512
    
    try:
        # 1. tokenizer
        print(" tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        print(" Tokenizer")
        
        # 2. Optimum
        print(" OptimumONNX...")
        from optimum.onnxruntime import ORTModelForFeatureExtraction
        
        # ONNX - feature-extraction
        model = ORTModelForFeatureExtraction.from_pretrained(
            model_name,
            export=True,
            trust_remote_code=True
        )
        
        # 
        model.save_pretrained("qwen3_embedding_optimum")
        print(f" Optimum ONNX: qwen3_embedding_optimum/")
        
        # 3. 测试ONNX模型（使用PyTorch接口）
        print("测试Optimum ONNX模型...")
        test_texts = [
            "Hello",
            "Hello, this is a test.",
            "Hello, this is a longer test sentence with more words.",
        ]
        test_optimum_onnx_model_pytorch("qwen3_embedding_optimum", test_texts, max_length)
        
        return True
        
    except Exception as e:
        print(f" Optimum: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_optimum_onnx_model_pytorch(model_path: str, test_texts: list, max_length: int = 512):
    """
    使用 Optimum (PyTorch接口) 测试 ONNX 模型
    
    Args:
        model_path: ONNX模型目录路径（包含model.onnx的目录）
        test_texts: 待测试的文本列表
        max_length: 最大序列长度
    
    Returns:
        bool: 测试是否成功
    """
    try:
        from optimum.onnxruntime import ORTModelForFeatureExtraction
        from transformers import AutoTokenizer
        
        print(f"\n加载模型: {model_path}")
        # 检查是否为本地路径
        import os
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型路径不存在: {model_path}")
        
        # 加载模型和tokenizer（从本地路径）
        model = ORTModelForFeatureExtraction.from_pretrained(
            model_path,
            export=False,  # 不重新导出，直接加载已转换的模型
            trust_remote_code=True,
            local_files_only=True  # 只使用本地文件，不从Hub下载
        )
        
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,  # 只使用本地文件，不从Hub下载
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        
        print(f"模型加载成功，使用提供者: {model.model.get_providers()}")
        
        for i, test_text in enumerate(test_texts):
            print(f"\n测试文本 {i+1}: '{test_text}'")
            
            # 编码文本
            encoded = tokenizer(
                [test_text],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"  # 使用PyTorch tensor
            )
            
            # 生成 position_ids（如果模型需要）
            if 'position_ids' not in encoded:
                batch_size, seq_length = encoded['input_ids'].shape
                position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
                encoded['position_ids'] = position_ids
            
            print(f"  编码长度: {encoded['input_ids'].shape[1]}")
            
            # 使用Optimum模型进行推理（通过PyTorch接口）
            with torch.no_grad():
                outputs = model(**encoded)
                print(f"  推理成功，输出形状: {outputs.last_hidden_state.shape}")
                
                # 获取embedding（优先使用pooler_output，如果没有则使用最后一个token，不进行归一化）
                if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                    embeddings = outputs.pooler_output
                    print(f"  使用 pooler_output")
                else:
                    # 如果没有pooler_output，使用最后一个token
                    last_hidden_state = outputs.last_hidden_state
                    embeddings = last_hidden_state[:, -1, :]
                    print(f"  使用 last_hidden_state 的最后一个token")
                
                print(f"  Embedding形状: {embeddings.shape}")
                print(f"  L2范数: {torch.norm(embeddings[0]).item():.6f}")
                
                # 打印生成的向量（前10个和后10个值）
                embedding_array = embeddings[0].cpu().numpy()
                print(f"  生成的向量 (前10个值): {embedding_array[:10]}")
                print(f"  生成的向量 (后10个值): {embedding_array[-10:]}")
                print(f"  向量维度: {len(embedding_array)}")
        
        return True
        
    except Exception as e:
        print(f"Optimum模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_onnx_model_service(model_path: str, tokenizer_path: str, test_texts: list, max_length: int = 512):
    """
    使用 Service 中的推理方法（ONNX Runtime直接推理）测试模型
    
    Args:
        model_path: ONNX模型文件路径（.onnx文件）
        tokenizer_path: Tokenizer路径
        test_texts: 待测试的文本列表
        max_length: 最大序列长度
    
    Returns:
        bool: 测试是否成功
    """
    try:
        import onnxruntime as ort
        from transformers import AutoTokenizer
        
        print(f"\n加载模型: {model_path}")
        print(f"加载Tokenizer: {tokenizer_path}")
        
        # 检查路径是否存在
        import os
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer路径不存在: {tokenizer_path}")
        
        # 加载tokenizer（从本地路径）
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=True,
            local_files_only=True,  # 只使用本地文件，不从Hub下载
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        
        # 创建ONNX Runtime会话
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        
        available_providers = ort.get_available_providers()
        if 'ROCMExecutionProvider' in available_providers:
            providers = [('ROCMExecutionProvider', {'device_id': 0})]
        elif 'CUDAExecutionProvider' in available_providers:
            providers = [('CUDAExecutionProvider', {'device_id': 0})]
        else:
            providers = ['CPUExecutionProvider']
        
        session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
        print(f"ONNX Runtime会话创建成功，使用提供者: {session.get_providers()}")
        
        # 获取模型输入和输出信息
        input_names = [inp.name for inp in session.get_inputs()]
        output_names = [out.name for out in session.get_outputs()]
        print(f"模型输入: {input_names}")
        print(f"模型输出: {output_names} (共 {len(output_names)} 个输出)")
        
        for i, test_text in enumerate(test_texts):
            print(f"\n测试文本 {i+1}: '{test_text}'")
            
            # Tokenize
            encoded = tokenizer(
                [test_text],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="np"
            )
            
            print(f"  编码长度: {encoded['input_ids'].shape[1]}")
            
            # 构建输入字典
            feed_dict = {
                'input_ids': encoded['input_ids'].astype('int64'),
                'attention_mask': encoded['attention_mask'].astype('int64')
            }
            
            # 生成 position_ids（如果模型需要）
            if 'position_ids' in input_names:
                batch_size, seq_length = encoded['input_ids'].shape
                position_ids = np.arange(seq_length, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)
                feed_dict['position_ids'] = position_ids
            
            # 使用ONNX Runtime直接推理（Service中的方法）
            outputs = session.run(None, feed_dict)
            
            print(f"  推理成功，输出数量: {len(outputs)}")
            for i, output in enumerate(outputs):
                print(f"    输出 {i}: 形状 {output.shape}, 名称: {output_names[i] if i < len(output_names) else 'unknown'}")
            
            # 根据输出数量选择embedding
            # 如果有多个输出，通常 outputs[1] 是 pooler_output
            # 如果只有一个输出，使用 outputs[0] 的最后一个token
            if len(outputs) >= 2:
                # 使用 pooler_output (outputs[1])
                embeddings = outputs[1]
                print(f"  使用 pooler_output (输出1)")
            elif len(outputs) == 1:
                # 只有一个输出，使用最后一个token
                last_hidden_state = outputs[0]
                embeddings = last_hidden_state[:, -1, :]
                print(f"  使用 last_hidden_state 的最后一个token")
            else:
                raise ValueError(f"模型没有输出，输出数量: {len(outputs)}")
            
            print(f"  Embedding形状: {embeddings.shape}")
            
            # 计算L2范数（仅用于显示，不进行归一化）
            l2_norm = np.linalg.norm(embeddings[0])
            print(f"  L2范数: {l2_norm:.6f}")
            
            # 打印生成的向量（前10个和后10个值）
            embedding_array = embeddings[0]
            print(f"  生成的向量 (前10个值): {embedding_array[:10]}")
            print(f"  生成的向量 (后10个值): {embedding_array[-10:]}")
            print(f"  向量维度: {len(embedding_array)}")
        
        return True
        
    except Exception as e:
        print(f"ONNX Runtime模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_sentence_transformers(model_path: str, test_texts: list, max_length: int = 512):
    """
    使用 SentenceTransformers 调用原始模型进行测试
    
    Args:
        model_path: 原始模型路径（HuggingFace模型路径）
        test_texts: 待测试的文本列表
        max_length: 最大序列长度（用于信息显示）
    
    Returns:
        bool: 测试是否成功
    """
    try:
        from sentence_transformers import SentenceTransformer
        
        print(f"\n加载模型: {model_path}")
        
        # 加载SentenceTransformers模型
        model = SentenceTransformer(model_path)
        print(f"模型加载成功")
        
        for i, test_text in enumerate(test_texts):
            print(f"\n测试文本 {i+1}: '{test_text}'")
            
            # 直接使用模型的底层来获取未归一化的输出
            # SentenceTransformer.encode() 可能会进行归一化，即使设置了 normalize_embeddings=False
            # 所以我们需要直接访问模型的底层 transformer
            
            # 获取第一个模块（通常是transformer模型）
            transformer_module = model._first_module()
            
            # 获取tokenizer和模型
            tokenizer_st = model.tokenizer
            transformer_model = transformer_module.auto_model
            
            # Tokenize
            import torch
            encoded = tokenizer_st(
                [test_text],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
            
            # 生成 position_ids（如果模型需要）
            if 'position_ids' not in encoded:
                batch_size, seq_length = encoded['input_ids'].shape
                position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
                encoded['position_ids'] = position_ids
            
            print(f"  编码长度: {encoded['input_ids'].shape[1]}")
            
            # 使用transformer模型进行推理（不经过SentenceTransformer的归一化层）
            with torch.no_grad():
                outputs = transformer_model(**encoded)
                
                # 获取last_hidden_state
                last_hidden_state = outputs.last_hidden_state
                
                # 使用最后一个token（与ONNX方法保持一致）
                embeddings = last_hidden_state[:, -1, :]
                
                # 转换为numpy
                embeddings = embeddings.cpu().numpy()
            
            print(f"  推理完成，embedding形状: {embeddings.shape}")
            
            # 计算L2范数（仅用于显示）
            l2_norm = np.linalg.norm(embeddings[0])
            print(f"  L2范数: {l2_norm:.6f}")
            
            # 打印生成的向量（前10个和后10个值）
            embedding_array = embeddings[0]
            print(f"  生成的向量 (前10个值): {embedding_array[:10]}")
            print(f"  生成的向量 (后10个值): {embedding_array[-10:]}")
            print(f"  向量维度: {len(embedding_array)}")
        
        return True
        
    except Exception as e:
        print(f"SentenceTransformers模型测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def atest_onnx_runtime_inference():
    """ONNX Runtime"""
    print(" ONNX Runtime...")
    
    try:
        import onnxruntime as ort
        
        # 
        model_path = "qwen3_embedding_optimum/model.onnx"
        if not os.path.exists(model_path):
            print(f" ONNX: {model_path}")
            return False
        
        # 
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        
        available_providers = ort.get_available_providers()
        if 'ROCMExecutionProvider' in available_providers:
            providers = [('ROCMExecutionProvider', {'device_id': 0})]
        elif 'CUDAExecutionProvider' in available_providers:
            providers = [('CUDAExecutionProvider', {'device_id': 0})]
        else:
            providers = ['CPUExecutionProvider']
        
        session = ort.InferenceSession(model_path, sess_options=sess_options, providers=providers)
        print(f" ONNX Runtime: {session.get_providers()}")
        
        # 
        input_details = session.get_inputs()
        print(" :")
        for input_detail in input_details:
            print(f"  : {input_detail.name}, : {input_detail.type}, : {input_detail.shape}")
        
        # 
        test_text = "Hello, this is a test sentence."
        tokenizer = AutoTokenizer.from_pretrained(
            r"C:\Users\62792\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B\snapshots\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418",
            trust_remote_code=True,
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        
        encoded = tokenizer(
            [test_text],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np"
        )
        
        # 生成 position_ids（如果模型需要）
        batch_size, seq_length = encoded['input_ids'].shape
        position_ids = np.arange(seq_length, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)
        
        feed_dict = {
            'input_ids': encoded['input_ids'].astype('int64'),
            'attention_mask': encoded['attention_mask'].astype('int64')
        }
        
        # 检查模型是否需要 position_ids
        input_names = [inp.name for inp in session.get_inputs()]
        if 'position_ids' in input_names:
            feed_dict['position_ids'] = position_ids
        
        outputs = session.run(None, feed_dict)
        print(f"ONNX Runtime推理成功，输出形状: {outputs[0].shape}")
        
        return True
        
    except Exception as e:
        print(f" ONNX Runtime: {e}")
        import traceback
        traceback.print_exc()
        return False


def atest_onnx_vs_sentence_transformers():
    """ONNXSentenceTransformer"""
    print(" ONNXSentenceTransformer...")
    
    try:
        import onnxruntime as ort
        from sentence_transformers import SentenceTransformer
        import numpy as np
        
        # 
        test_text = ",."
        print(f" : '{test_text}'")
        
        # 1. ONNX
        print("\n ONNX...")
        onnx_model_path = "qwen3_embedding_optimum/model.onnx"
        
        if not os.path.exists(onnx_model_path):
            print(f" ONNX: {onnx_model_path}")
            print(" ONNX")
            return False
        
        # ONNX
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        
        available_providers = ort.get_available_providers()
        if 'ROCMExecutionProvider' in available_providers:
            providers = [('ROCMExecutionProvider', {'device_id': 0})]
        elif 'CUDAExecutionProvider' in available_providers:
            providers = [('CUDAExecutionProvider', {'device_id': 0})]
        else:
            providers = ['CPUExecutionProvider']
        
        onnx_session = ort.InferenceSession(onnx_model_path, sess_options=sess_options, providers=providers)
        print(f" ONNX: {onnx_session.get_providers()}")
        
        # 2. SentenceTransformer
        print("\n SentenceTransformer...")
        st_model = SentenceTransformer(r"C:\Users\62792\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B\snapshots\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418")
        print(" SentenceTransformer")
        
        # 3. tokenizer
        print("\n tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            r"C:\Users\62792\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B\snapshots\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418",
            trust_remote_code=True,
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        print(" Tokenizer")
        
        # 4. ONNX
        print("\n ONNX...")
        encoded = tokenizer(
            [test_text],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="np"
        )
        
        print(f"  编码长度: {encoded['input_ids'].shape[1]}")
        
        # 生成 position_ids（如果模型需要）
        batch_size, seq_length = encoded['input_ids'].shape
        position_ids = np.arange(seq_length, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)
        
        feed_dict = {
            'input_ids': encoded['input_ids'].astype('int64'),
            'attention_mask': encoded['attention_mask'].astype('int64')
        }
        
        # 检查模型是否需要 position_ids
        input_names = [inp.name for inp in onnx_session.get_inputs()]
        if 'position_ids' in input_names:
            feed_dict['position_ids'] = position_ids
        
        onnx_outputs = onnx_session.run(None, feed_dict)
        onnx_last_hidden_state = onnx_outputs[0]
        
        # tokenpooling
        onnx_embeddings = onnx_last_hidden_state[:, -1, :]
        # L2
        onnx_embeddings = onnx_embeddings / np.linalg.norm(onnx_embeddings, axis=1, keepdims=True)
        
        print(f"   ONNXembedding: {onnx_embeddings.shape}")
        print(f"   ONNX L2: {np.linalg.norm(onnx_embeddings[0]):.6f}")
        
        # 5. SentenceTransformer
        print("\n SentenceTransformer...")
        st_embeddings = st_model.encode([test_text])
        print(f"   SentenceTransformerembedding: {st_embeddings.shape}")
        print(f"   SentenceTransformer L2: {np.linalg.norm(st_embeddings[0]):.6f}")
        
        # 6. 
        print("\n ...")
        
        # 
        print(f"  :")
        print(f"    ONNX: {onnx_embeddings.shape}")
        print(f"    SentenceTransformer: {st_embeddings.shape}")
        
        # 
        onnx_embedding = onnx_embeddings[0]
        st_embedding = st_embeddings[0]
        
        # 
        diff = np.abs(onnx_embedding - st_embedding)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        cosine_similarity = np.dot(onnx_embedding, st_embedding) / (np.linalg.norm(onnx_embedding) * np.linalg.norm(st_embedding))
        
        print(f"  :")
        print(f"    : {max_diff:.8f}")
        print(f"    : {mean_diff:.8f}")
        print(f"    : {cosine_similarity:.8f}")
        
        # 
        tolerance = 1e-6
        is_same = max_diff < tolerance
        
        print(f"\n :")
        if is_same:
            print(f"    ( < {tolerance})")
        else:
            print(f"    (: {max_diff:.8f})")
        
        # 10
        print(f"\n 10:")
        print(f"      ONNX           SentenceTransformer   ")
        print(f"  ----    -------         --------------------   ------")
        for i in range(min(10, len(onnx_embedding))):
            onnx_val = onnx_embedding[i]
            st_val = st_embedding[i]
            diff_val = abs(onnx_val - st_val)
            print(f"  {i:4d}    {onnx_val:12.8f}    {st_val:12.8f}    {diff_val:8.8f}")
        
        return True
        
    except Exception as e:
        print(f" : {e}")
        import traceback
        traceback.print_exc()
        return False

def atest_onnx_similarity():
    """ONNX-"""
    print(" ONNX-...")
    
    try:
        import onnxruntime as ort
        from sentence_transformers import SentenceTransformer
        import numpy as np
        
        # 
        queries = [
            "What is the capital of China?",
            "Explain gravity",
        ]
        documents = [
            "The capital of China is Beijing.",
            "Gravity is a force that attracts two bodies towards each other. It gives weight to physical objects and is responsible for the movement of planets around the sun.",
        ]
        
        print(f" : {queries}")
        print(f" : {documents}")
        
        # 1. ONNX
        print("\n ONNX...")
        onnx_model_path = "qwen3_embedding_optimum/model.onnx"
        
        if not os.path.exists(onnx_model_path):
            print(f" ONNX: {onnx_model_path}")
            print(" ONNX")
            return False
        
        # ONNX
        sess_options = ort.SessionOptions()
        sess_options.log_severity_level = 3
        
        available_providers = ort.get_available_providers()
        if 'ROCMExecutionProvider' in available_providers:
            providers = [('ROCMExecutionProvider', {'device_id': 0})]
        elif 'CUDAExecutionProvider' in available_providers:
            providers = [('CUDAExecutionProvider', {'device_id': 0})]
        else:
            providers = ['CPUExecutionProvider']
        
        onnx_session = ort.InferenceSession(onnx_model_path, sess_options=sess_options, providers=providers)
        print(f" ONNX: {onnx_session.get_providers()}")
        
        # 2. SentenceTransformer
        print("\n SentenceTransformer...")
        st_model = SentenceTransformer(r"C:\Users\62792\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B\snapshots\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418")
        print(" SentenceTransformer")
        
        # 3. tokenizer
        print("\n tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            r"C:\Users\62792\.cache\huggingface\hub\models--Qwen--Qwen3-Embedding-0.6B\snapshots\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418",
            trust_remote_code=True,
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        print(" Tokenizer")
        
        # 4. ONNX - embedding
        print("\n ONNX - embedding...")
        query_embeddings_onnx = []
        
        for i, query in enumerate(queries):
            print(f"   {i+1}: '{query}'")
            
            # query prompt
            try:
                # query prompt
                query_with_prompt = f"Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:{query}"
            except:
                query_with_prompt = query
            
            encoded = tokenizer(
                [query_with_prompt],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np"
            )
            
            # 生成 position_ids（如果模型需要）
            batch_size, seq_length = encoded['input_ids'].shape
            position_ids = np.arange(seq_length, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)
            
            feed_dict = {
                'input_ids': encoded['input_ids'].astype('int64'),
                'attention_mask': encoded['attention_mask'].astype('int64')
            }
            
            # 检查模型是否需要 position_ids
            input_names = [inp.name for inp in onnx_session.get_inputs()]
            if 'position_ids' in input_names:
                feed_dict['position_ids'] = position_ids
            
            onnx_outputs = onnx_session.run(None, feed_dict)
            onnx_last_hidden_state = onnx_outputs[0]
            
            # 使用最后一个token进行pooling
            onnx_embedding0 = onnx_last_hidden_state[:, -1, :]
            # L2归一化
            onnx_embedding1 = onnx_embedding0 / np.linalg.norm(onnx_embedding0, axis=1, keepdims=True)

            # 直接使用pooled_output（第二个输出）
            onnx_embedding2 = onnx_outputs[1]  # 形状: (1, 1024)
            # L2归一化
            onnx_embedding = onnx_embedding2 / np.linalg.norm(onnx_embedding2, axis=1, keepdims=True)

            query_embeddings_onnx.append(onnx_embedding2[0])
            l2_norm = np.linalg.norm(onnx_embedding2[0])
            print(f"    查询embedding形状: {onnx_embedding2[0].shape}, L2范数: {l2_norm}")
        
        query_embeddings_onnx = np.array(query_embeddings_onnx)
        print(f"   embedding: {query_embeddings_onnx.shape}")
        
        # 5. ONNX - embedding
        print("\n ONNX - embedding...")
        document_embeddings_onnx = []
        
        for i, document in enumerate(documents):
            print(f"   {i+1}: '{document[:50]}...'")
            
            encoded = tokenizer(
                [document],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np"
            )
            
            # 生成 position_ids（如果模型需要）
            batch_size, seq_length = encoded['input_ids'].shape
            position_ids = np.arange(seq_length, dtype=np.int64).reshape(1, -1).repeat(batch_size, axis=0)
            
            feed_dict = {
                'input_ids': encoded['input_ids'].astype('int64'),
                'attention_mask': encoded['attention_mask'].astype('int64')
            }
            
            # 检查模型是否需要 position_ids
            input_names = [inp.name for inp in onnx_session.get_inputs()]
            if 'position_ids' in input_names:
                feed_dict['position_ids'] = position_ids
            
            onnx_outputs = onnx_session.run(None, feed_dict)
            onnx_last_hidden_state = onnx_outputs[0]
            
            # 使用最后一个token进行pooling
            onnx_embedding = onnx_last_hidden_state[:, -1, :]
            # L2归一化
            onnx_embedding = onnx_embedding / np.linalg.norm(onnx_embedding, axis=1, keepdims=True)

            onnx_embedding2 = onnx_outputs[1]
            
            document_embeddings_onnx.append(onnx_embedding2[0])
            l2_norm = np.linalg.norm(onnx_embedding2[0])
            print(f"    文档embedding形状: {onnx_embedding2[0].shape}, L2范数: {l2_norm}")
        
        document_embeddings_onnx = np.array(document_embeddings_onnx)
        print(f"   embedding: {document_embeddings_onnx.shape}")
        
        # 6. SentenceTransformer
        print("\n SentenceTransformer...")
        try:
            # query prompt
            query_embeddings_st = st_model.encode(queries, prompt_name="query")
        except:
            # prompt
            query_embeddings_st = st_model.encode(queries)
        
        document_embeddings_st = st_model.encode(documents)
        l2_norm1 = np.linalg.norm(query_embeddings_st, axis=1)  # L2
        l2_norm2 = np.linalg.norm(document_embeddings_st, axis=1)  # L2
        print(f"   SentenceTransformerembedding: {query_embeddings_st}, {l2_norm1}")
        print(f"   SentenceTransformerembedding: {document_embeddings_st}, {l2_norm2}")
        
        # 7. 
        print("\n ...")
        
        # ONNX
        def cosine_similarity_matrix(embeddings1, embeddings2):
            """embedding"""
            # 
            embeddings1_norm = embeddings1 / np.linalg.norm(embeddings1, axis=1, keepdims=True)
            embeddings2_norm = embeddings2 / np.linalg.norm(embeddings2, axis=1, keepdims=True)
            
            # 
            similarity_matrix = np.dot(embeddings1_norm, embeddings2_norm.T)
            return similarity_matrix
        
        onnx_similarity = cosine_similarity_matrix(query_embeddings_onnx, document_embeddings_onnx)
        
        # SentenceTransformer
        try:
            st_similarity = st_model.similarity(query_embeddings_st, document_embeddings_st)
            if hasattr(st_similarity, 'numpy'):
                st_similarity = st_similarity.numpy()
        except:
            # similarity
            st_similarity = cosine_similarity_matrix(query_embeddings_st, document_embeddings_st)
        
        # 8. 
        print("\n ...")
        
        print(f"ONNX:")
        print(onnx_similarity)
        
        print(f"\nSentenceTransformer:")
        print(st_similarity)
        
        # 
        diff = np.abs(onnx_similarity - st_similarity)
        max_diff = np.max(diff)
        mean_diff = np.mean(diff)
        
        print(f"\n:")
        print(f"  : {max_diff:.8f}")
        print(f"  : {mean_diff:.8f}")
        
        # 
        tolerance = 1e-6
        is_same = max_diff < tolerance
        
        print(f"\n :")
        if is_same:
            print(f"    ( < {tolerance})")
        else:
            print(f"    (: {max_diff:.8f})")
        
        # 
        print(f"\n :")
        print(f"  -    ONNX    SentenceTransformer   ")
        print(f"  ------------   -----------   -----------------------   ------")
        for i in range(len(queries)):
            for j in range(len(documents)):
                onnx_sim = onnx_similarity[i, j]
                st_sim = st_similarity[i, j]
                diff_sim = abs(onnx_sim - st_sim)
                print(f"  Q{i+1}-D{j+1}        {onnx_sim:10.6f}    {st_sim:22.6f}    {diff_sim:8.6f}")
        
        return True
        
    except Exception as e:
        print(f" : {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """"""
    print(" Qwen3 Embedding Optimum ONNX ")
    print("=" * 60)
    
    # 1: Optimum
    print("\n 1: Optimum")
    success1 = convert_qwen3_to_onnx_optimum()
    
    if not success1:
        # 2: SentenceTransformers + Optimum
        print("\n 2: SentenceTransformers + Optimum")
        success2 = convert_using_sentence_transformers_optimum()
        
        if success2:
            # ONNX Runtime
            print("\n ONNX Runtime")
            atest_onnx_runtime_inference()
    
    if success1 or success2:
        print("\n ")
        print(" ONNXoptimum")
        print(" ONNX Runtime")
        print(" Optimum")
        
        # 
        print("\n" + "=" * 60)
        atest_onnx_vs_sentence_transformers()
        
        # 
        print("\n" + "=" * 60)
        atest_onnx_similarity()
    else:
        print("\n ")


if __name__ == "__main__":
    import sys
    
    # 如果直接运行，执行转换
    if len(sys.argv) == 1:
        main()
    # 如果提供了参数，执行测试
    elif len(sys.argv) >= 3:
        if sys.argv[1] == "test_pytorch":
            # 使用PyTorch接口测试
            # 用法: python convert_to_onnx_dynamic_optimum.py test_pytorch <model_path> <text1> <text2> ...
            model_path = sys.argv[2]
            test_texts = sys.argv[3:] if len(sys.argv) > 3 else ["Hello, this is a test."]
            test_optimum_onnx_model_pytorch(model_path, test_texts)
        elif sys.argv[1] == "test_service":
            # 使用Service方法测试
            # 用法: python convert_to_onnx_dynamic_optimum.py test_service <model_path> <tokenizer_path> <text1> <text2> ...
            if len(sys.argv) < 4:
                print("用法: python convert_to_onnx_dynamic_optimum.py test_service <model_path> <tokenizer_path> <text1> <text2> ...")
                sys.exit(1)
            model_path = sys.argv[2]
            tokenizer_path = sys.argv[3]
            test_texts = sys.argv[4:] if len(sys.argv) > 4 else ["Hello, this is a test."]
            test_onnx_model_service(model_path, tokenizer_path, test_texts)
        elif sys.argv[1] == "test_st":
            # 使用SentenceTransformers测试原始模型
            # 用法: python convert_to_onnx_dynamic_optimum.py test_st <model_path> <text1> <text2> ...
            model_path = sys.argv[2]
            test_texts = sys.argv[3:] if len(sys.argv) > 3 else ["Hello, this is a test."]
            test_sentence_transformers(model_path, test_texts)
        elif sys.argv[1] == "test_all":
            # 测试所有三种方法并对比结果
            # 用法: python convert_to_onnx_dynamic_optimum.py test_all <onnx_model_path> <tokenizer_path> <original_model_path> <text1> <text2> ...
            if len(sys.argv) < 5:
                print("用法: python convert_to_onnx_dynamic_optimum.py test_all <onnx_model_path> <tokenizer_path> <original_model_path> <text1> <text2> ...")
                sys.exit(1)
            onnx_model_path = sys.argv[2]
            tokenizer_path = sys.argv[3]
            original_model_path = sys.argv[4]
            test_texts = sys.argv[5:] if len(sys.argv) > 5 else ["Hello, this is a test."]
            
            print("=" * 80)
            print("测试所有三种方法并对比结果")
            print("=" * 80)
            
            # 测试1: PyTorch接口
            print("\n" + "=" * 80)
            print("方法1: PyTorch接口 (Optimum)")
            print("=" * 80)
            result1 = test_optimum_onnx_model_pytorch(onnx_model_path, test_texts)
            
            # 测试2: Service方法
            print("\n" + "=" * 80)
            print("方法2: Service方法 (ONNX Runtime直接推理)")
            print("=" * 80)
            result2 = test_onnx_model_service(f"{onnx_model_path}/model.onnx" if not onnx_model_path.endswith('.onnx') else onnx_model_path, 
                                             tokenizer_path, test_texts)
            
            # 测试3: SentenceTransformers
            print("\n" + "=" * 80)
            print("方法3: SentenceTransformers (原始模型)")
            print("=" * 80)
            result3 = test_sentence_transformers(original_model_path, test_texts)
            
            # 总结
            print("\n" + "=" * 80)
            print("测试总结")
            print("=" * 80)
            print(f"方法1 (PyTorch接口): {'成功' if result1 else '失败'}")
            print(f"方法2 (Service方法): {'成功' if result2 else '失败'}")
            print(f"方法3 (SentenceTransformers): {'成功' if result3 else '失败'}")
            
            if result1 and result2 and result3:
                print("\n所有三种方法测试成功！请对比输出向量值，如果完全一致，则证明转换正确。")
            else:
                print("\n部分测试失败，请检查错误信息。")
        else:
            print("未知命令。可用命令: test_pytorch, test_service, test_st, test_all")
    else:
        main()
