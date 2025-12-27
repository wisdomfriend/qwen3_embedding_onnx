#!/usr/bin/env python3
"""
将大型Qwen3-Embedding模型（>2GB）转换为ONNX格式，支持外部数据文件

使用方法:
    python scripts/convert_to_onnx_big_model.py --model_path <模型路径> --output_path <输出路径>
    
示例:
    # 基本用法（自动使用外部数据文件）
    python scripts/convert_to_onnx_big_model.py \\
        --model_path C:\\Users\\62792\\.cache\\huggingface\\hub\\models--Qwen--Qwen3-Embedding-0.6B\\snapshots\\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 \\
        --output_path qwen3-embedding-0.6b.onnx
    
    # 启用FP16量化
    python scripts/convert_to_onnx_big_model.py \\
        --model_path C:\\Users\\62792\\.cache\\huggingface\\hub\\models--Qwen--Qwen3-Embedding-0.6B\\snapshots\\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 \\
        --output_path qwen3-embedding-0.6b.onnx \\
        --quantize fp16
"""
import argparse
import torch
from transformers import AutoTokenizer, AutoModel
import onnx
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional


def quantize_model(model: torch.nn.Module, quantization: str) -> torch.nn.Module:
    """
    量化模型
    
    Args:
        model: PyTorch模型
        quantization: 量化类型 ('fp16', 'int8', 或 None)
    
    Returns:
        量化后的模型
    """
    if quantization == "fp16":
        print("  正在应用FP16量化...")
        model = model.half()
        print("  FP16量化完成")
    elif quantization == "int8":
        print("  警告: INT8量化需要更复杂的实现，当前版本暂不支持")
        print("  建议使用FP16量化或使用专门的量化工具")
        # 这里可以添加INT8量化逻辑
    return model


def convert_to_onnx_big_model(
    model_path: str,
    output_path: str,
    opset_version: int = 13,
    max_length: int = 512,
    quantization: Optional[str] = None,
    size_threshold_mb: float = 2000.0
):
    """
    将大型Qwen3-Embedding模型转换为ONNX格式，支持外部数据文件
    
    Args:
        model_path: 原始模型路径（HuggingFace格式）
        output_path: 输出ONNX文件路径
        opset_version: ONNX opset版本
        max_length: 最大序列长度
        quantization: 量化类型 ('fp16', 'int8', 或 None)
        size_threshold_mb: 文件大小阈值（MB），超过此值自动使用外部数据
    """
    print("=" * 80)
    print(" 开始转换大型Qwen3-Embedding模型为ONNX格式（支持外部数据文件）")
    print("=" * 80)
    
    # 检查模型路径
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型路径不存在: {model_path}")
    
    print(f" 模型路径: {model_path}")
    print(f" 输出路径: {output_path}")
    print(f"  Opset版本: {opset_version}")
    print(f"  最大序列长度: {max_length}")
    print(f"  量化: {quantization or '无'}")
    print(f"  大小阈值: {size_threshold_mb} MB")
    print()
    
    # 1. 加载模型和分词器
    print(" 正在加载模型和分词器...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            fix_mistral_regex=True  # 修复 Mistral tokenizer 的正则表达式问题
        )
        model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        model.eval()
        print(f" 模型加载成功")
        print(f"   词汇表大小: {tokenizer.vocab_size}")
        print(f"   模型类型: {type(model).__name__}")
        
        # 估算模型大小
        total_params = sum(p.numel() for p in model.parameters())
        total_size_mb = total_params * 4 / (1024 * 1024)  # 假设FP32
        print(f"   参数量: {total_params:,}")
        print(f"   估算大小 (FP32): {total_size_mb:.2f} MB")
        
    except Exception as e:
        print(f" 模型加载失败: {e}")
        raise
    
    # 2. 应用量化（如果指定）
    if quantization:
        model = quantize_model(model, quantization)
        if quantization == "fp16":
            total_size_mb = total_params * 2 / (1024 * 1024)  # FP16
            print(f"   估算大小 (FP16): {total_size_mb:.2f} MB")
    
    # 3. 构造示例输入
    print("\n 构造示例输入...")
    text = "这是一个用于导出ONNX的示例句子。"
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding="max_length",
        max_length=max_length,
        truncation=True
    )
    
    # 检查模型是否需要 position_ids（Qwen3-Embedding 可能需要）
    # 先进行一次前向传播来检查模型签名
    model_inputs = list(inputs.keys())
    try:
        with torch.no_grad():
            test_output = model(**inputs)
        # 如果模型需要 position_ids，会在 forward 中自动处理或报错
        # 这里我们主动添加 position_ids 以确保兼容性
        if 'position_ids' not in inputs:
            batch_size, seq_length = inputs['input_ids'].shape
            position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
            inputs['position_ids'] = position_ids
            print(f"   已添加 position_ids: {inputs['position_ids'].shape}")
    except Exception as e:
        # 如果报错提示需要 position_ids，则添加
        if 'position_ids' in str(e):
            batch_size, seq_length = inputs['input_ids'].shape
            position_ids = torch.arange(seq_length, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
            inputs['position_ids'] = position_ids
            print(f"   根据错误提示添加 position_ids: {inputs['position_ids'].shape}")
        else:
            raise
    
    # 如果使用FP16，输入也需要转换为FP16（但 position_ids 保持 int64）
    if quantization == "fp16":
        inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}
    
    print(f" 示例输入构造完成")
    print(f"   Input IDs shape: {inputs['input_ids'].shape}")
    print(f"   Attention Mask shape: {inputs['attention_mask'].shape}")
    if 'position_ids' in inputs:
        print(f"   Position IDs shape: {inputs['position_ids'].shape}")
    
    # 4. 导出为ONNX（先导出到临时文件）
    print("\n 正在导出为ONNX格式...")
    temp_onnx_path = None
    try:
        # 创建临时文件
        temp_dir = tempfile.mkdtemp()
        temp_onnx_path = os.path.join(temp_dir, "temp_model.onnx")
        
        print("  步骤1: 导出为标准ONNX格式...")
        
        # 准备导出参数
        # Qwen3-Embedding 可能需要 position_ids
        export_inputs = (inputs["input_ids"], inputs["attention_mask"])
        input_names = ["input_ids", "attention_mask"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "sequence"},
            "attention_mask": {0: "batch_size", 1: "sequence"},
        }
        
        # 如果模型需要 position_ids，添加到导出参数中
        if 'position_ids' in inputs:
            export_inputs = (inputs["input_ids"], inputs["attention_mask"], inputs["position_ids"])
            input_names.append("position_ids")
            dynamic_axes["position_ids"] = {0: "batch_size", 1: "sequence"}
            print(f"   包含 position_ids 输入")
        
        # Qwen3-Embedding 的输出可能是 pooler_output 或只有 last_hidden_state
        # 先尝试获取模型输出来确定输出名称
        with torch.no_grad():
            test_output = model(**inputs)
        
        output_names = []
        if hasattr(test_output, 'pooler_output') and test_output.pooler_output is not None:
            output_names = ["last_hidden_state", "pooler_output"]
            dynamic_axes["last_hidden_state"] = {0: "batch_size", 1: "sequence"}
            dynamic_axes["pooler_output"] = {0: "batch_size"}
            print(f"   输出: last_hidden_state, pooler_output")
        else:
            output_names = ["last_hidden_state"]
            dynamic_axes["last_hidden_state"] = {0: "batch_size", 1: "sequence"}
            print(f"   输出: last_hidden_state (仅)")
        
        torch.onnx.export(
            model,
            export_inputs,
            temp_onnx_path,
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic_axes,
            opset_version=opset_version,
            do_constant_folding=True,
            verbose=False
        )
        print("  标准ONNX导出成功!")
        
        # 检查临时文件大小
        temp_size_mb = os.path.getsize(temp_onnx_path) / (1024 * 1024)
        print(f"  临时文件大小: {temp_size_mb:.2f} MB")
        
        # 5. 转换为外部数据格式（按张量拆分）
        print("\n  步骤2: 转换为外部数据格式（按张量拆分）...")
        
        # 加载ONNX模型
        onnx_model = onnx.load(temp_onnx_path)
        
        # 准备输出目录
        output_dir = os.path.dirname(output_path) or "."
        output_name = os.path.basename(output_path).replace(".onnx", "")
        
        # 确保输出目录存在
        os.makedirs(output_dir, exist_ok=True)
        
        # 使用onnx.save_model保存为外部数据格式
        # all_tensors_to_one_file=False 表示按张量拆分多个文件
        onnx.save_model(
            onnx_model,
            output_path,
            save_as_external_data=True,
            all_tensors_to_one_file=False,  # 按张量拆分
            size_threshold=1024,  # 超过1KB的张量保存到外部文件
            convert_attribute=False
        )
        
        print("  外部数据格式转换成功!")
        
        # 统计生成的文件
        output_dir_path = Path(output_dir)
        onnx_data_files = list(output_dir_path.glob(f"{output_name}*.onnx_data"))
        print(f"  生成的外部数据文件数量: {len(onnx_data_files)}")
        
        # 显示文件大小信息
        main_file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"  主文件 (.onnx) 大小: {main_file_size:.2f} MB")
        
        total_data_size = sum(f.stat().st_size for f in onnx_data_files) / (1024 * 1024)
        print(f"  外部数据文件总大小: {total_data_size:.2f} MB")
        print(f"  总大小: {main_file_size + total_data_size:.2f} MB")
        
    except Exception as e:
        print(f" ONNX导出失败: {e}")
        import traceback
        traceback.print_exc()
        raise
    finally:
        # 清理临时文件
        if temp_onnx_path and os.path.exists(temp_onnx_path):
            try:
                os.remove(temp_onnx_path)
                os.rmdir(os.path.dirname(temp_onnx_path))
            except:
                pass
    
    # 6. 验证ONNX模型
    print("\n 验证ONNX模型...")
    try:
        # 注意: onnx.load 会自动加载外部数据文件
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print(f" ONNX模型验证通过")
        
        # 显示模型信息
        print("\n 模型信息:")
        for input_tensor in onnx_model.graph.input:
            name = input_tensor.name
            shape = [
                dim.dim_value if dim.HasField('dim_value') else "?"
                for dim in input_tensor.type.tensor_type.shape.dim
            ]
            print(f"   输入: {name}, shape: {shape}")
        
        for output_tensor in onnx_model.graph.output:
            name = output_tensor.name
            shape = [
                dim.dim_value if dim.HasField('dim_value') else "?"
                for dim in output_tensor.type.tensor_type.shape.dim
            ]
            print(f"   输出: {name}, shape: {shape}")
        
    except Exception as e:
        print(f"  ONNX模型验证失败: {e}")
        print("   但文件已生成，请手动检查")
        import traceback
        traceback.print_exc()
    
    # 7. 列出所有生成的文件
    print("\n 生成的文件列表:")
    output_dir_path = Path(os.path.dirname(output_path) or ".")
    output_name = os.path.basename(output_path).replace(".onnx", "")
    
    # 主文件
    if os.path.exists(output_path):
        size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"   {os.path.basename(output_path)} ({size:.2f} MB)")
    
    # 外部数据文件
    onnx_data_files = sorted(output_dir_path.glob(f"{output_name}*.onnx_data"))
    for data_file in onnx_data_files:
        size = data_file.stat().st_size / (1024 * 1024)
        print(f"   {data_file.name} ({size:.2f} MB)")
    
    print("\n" + "=" * 80)
    print(" 转换完成!")
    print(f" ONNX文件保存在: {os.path.abspath(output_path)}")
    print("\n 重要提示:")
    print("   1. 请确保所有 .onnx_data 文件与 .onnx 文件在同一目录")
    print("   2. 移动或部署模型时，必须同时复制所有文件")
    print("   3. ONNX Runtime 会自动加载外部数据文件，无需额外配置")
    print("   4. Tokenizer文件需要单独配置")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="将大型Qwen3-Embedding模型（>2GB）转换为ONNX格式，支持外部数据文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法（自动使用外部数据文件）
  python scripts/convert_to_onnx_big_model.py \\
      --model_path C:\\Users\\62792\\.cache\\huggingface\\hub\\models--Qwen--Qwen3-Embedding-0.6B\\snapshots\\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 \\
      --output_path qwen3-embedding-0.6b.onnx
  
  # 启用FP16量化（减小模型大小）
  python scripts/convert_to_onnx_big_model.py \\
      --model_path C:\\Users\\62792\\.cache\\huggingface\\hub\\models--Qwen--Qwen3-Embedding-0.6B\\snapshots\\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 \\
      --output_path qwen3-embedding-0.6b.onnx \\
      --quantize fp16
  
  # 指定所有参数
  python scripts/convert_to_onnx_big_model.py \\
      --model_path C:\\Users\\62792\\.cache\\huggingface\\hub\\models--Qwen--Qwen3-Embedding-0.6B\\snapshots\\c54f2e6e80b2d7b7de06f51cec4959f6b3e03418 \\
      --output_path qwen3-embedding-0.6b.onnx \\
      --opset_version 13 \\
      --max_length 512 \\
      --quantize fp16
        """
    )
    
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="原始模型路径（HuggingFace格式）"
    )
    
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="输出ONNX文件路径"
    )
    
    parser.add_argument(
        "--opset_version",
        type=int,
        default=13,
        help="ONNX opset版本（默认: 13）"
    )
    
    parser.add_argument(
        "--max_length",
        type=int,
        default=512,
        help="最大序列长度（默认: 512）"
    )
    
    parser.add_argument(
        "--quantize",
        type=str,
        default=None,
        choices=["fp16", "int8"],
        help="量化类型: fp16 (半精度) 或 int8 (8位整数，当前版本暂不支持)"
    )
    
    parser.add_argument(
        "--size_threshold_mb",
        type=float,
        default=2000.0,
        help="文件大小阈值（MB），超过此值自动使用外部数据（默认: 2000.0）"
    )
    
    args = parser.parse_args()
    
    try:
        convert_to_onnx_big_model(
            model_path=args.model_path,
            output_path=args.output_path,
            opset_version=args.opset_version,
            max_length=args.max_length,
            quantization=args.quantize,
            size_threshold_mb=args.size_threshold_mb
        )
    except Exception as e:
        print(f"\n 转换失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

