# Qwen3 Embedding ONNX FastAPI Service

基于 Qwen3-Embedding 模型构建的高性能文本向量化服务，使用 FastAPI 提供 RESTful 接口，支持 ONNX 模型的转换和推理加速。

![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115.7-green.svg)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.22.0-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

![swagger](images/swagger.png)

## 特性

- **OpenAI 兼容**: 完全兼容 OpenAI Embeddings API 标准接口，可直接替换使用
- **高性能**: 基于 ONNX Runtime，支持 CPU/GPU 加速
- **易于部署**: 提供 Docker 支持，一键部署
- **灵活配置**: 支持环境变量配置，适应不同场景
- **批量处理**: 支持单文本和批量文本处理
- **模型转换**: 提供多种工具将 HuggingFace 模型转换为 ONNX 格式（Optimum、PyTorch 导出）
- **完整文档**: 详细的 API 文档和使用指南

## 项目结构

```
qwen3_embedding_onnx/
├── app/                    # 应用主目录
│   ├── api/               # API路由
│   │   ├── endpoints/    # API端点
│   │   │   ├── embeddings.py  # Embedding端点
│   │   │   └── health.py      # 健康检查端点
│   │   └── routes.py      # 路由注册
│   ├── core/              # 核心模块
│   │   ├── config.py      # 配置管理
│   │   ├── exceptions.py  # 异常处理
│   │   ├── lifespan.py    # 生命周期管理
│   │   ├── logging_config.py  # 日志配置
│   │   └── middleware.py  # 中间件
│   ├── models/            # 数据模型
│   │   └── schemas.py     # Pydantic模型
│   ├── services/          # 业务逻辑
│   │   └── embedding_service.py  # Embedding服务
│   ├── utils/             # 工具函数
│   │   └── token_utils.py # Token处理工具
│   └── main.py            # FastAPI应用入口
├── scripts/               # 脚本目录
│   ├── convert_to_onnx_big_model.py  # 大型模型转换脚本（支持外部数据文件）
│   └── convert_to_onnx_dynamic_optimum.py  # Optimum转换脚本
├── docs/                  # 文档目录
│   ├── ONNX转换方法详解.md
│   ├── ONNX转换方法通俗解释.md
│   ├── Qwen3模型介绍.md
│   └── Docker部署说明.md
├── logs/                  # 日志目录
├── Dockerfile             # Docker镜像构建文件
├── docker-compose.yml     # Docker Compose配置
├── requirements.txt       # Python依赖
├── run.py                 # 启动脚本
└── README.md              # 项目文档
```

## 快速开始

### 1. 环境要求

- Python 3.11+
- ONNX Runtime 1.22.0+
- 模型文件（ONNX格式）和 Tokenizer 文件

### 2. 安装依赖

```bash
# 创建虚拟环境（推荐）
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 安装依赖
pip install -r requirements.txt
```

### 3. 模型准备

#### 方式一：使用已有ONNX模型

如果你已经有ONNX模型文件，只需确保：
- ONNX模型文件：`model.onnx`
- Tokenizer目录：包含 `tokenizer.json`, `tokenizer_config.json` 等文件

#### 方式二：从HuggingFace模型转换

使用提供的转换脚本将HuggingFace模型转换为ONNX格式：

**方法1：使用 Optimum（推荐）**

```bash
python scripts/convert_to_onnx_dynamic_optimum.py
```

或者使用 Python 函数：

```python
from scripts.convert_to_onnx_dynamic_optimum import convert_qwen3_to_onnx_optimum

# 执行转换
convert_qwen3_to_onnx_optimum()
```

**方法2：使用 PyTorch 导出（支持大型模型）**

对于大于2GB的模型，使用 `convert_to_onnx_big_model.py` 脚本，支持外部数据文件：

```bash
python scripts/convert_to_onnx_big_model.py \
    --model_path /path/to/Qwen3-Embedding-0.6B \
    --output_path qwen3-embedding-0.6b.onnx \
    --opset_version 13 \
    --max_length 512 \
    --quantize fp16  # 可选：FP16量化
```

**参数说明：**
- `--model_path`: HuggingFace模型路径
- `--output_path`: 输出的ONNX文件路径
- `--opset_version`: ONNX opset版本（默认: 13）
- `--max_length`: 最大序列长度（默认: 512）
- `--quantize`: 量化类型，可选 `fp16` 或 `int8`（默认: 无量化）

**转换完成后：**
- ONNX文件：`qwen3-embedding-0.6b.onnx` 或 `qwen3_embedding_optimum/model.onnx`
- Tokenizer文件：保留原始模型目录中的tokenizer相关文件

### 4. 配置环境变量

```bash
# 模型配置
MODEL_NAME=qwen3-embedding-0.6b
MODEL_PATH=/path/to/model.onnx
TOKENIZER_PATH=/path/to/tokenizer

# 服务配置
HOST=0.0.0.0
PORT=8080
LOG_LEVEL=INFO

# 批量处理配置
MAX_BATCH_SIZE=8
MAX_BATCH_SIZE_ALL=256
MAX_INPUT_LENGTH=1024

# 执行器配置
EXECUTOR_MAX_WORKERS=2
TOKENIZER_EXECUTOR_WORKERS=4

# ONNX Runtime配置
ONNX_INTER_OP_NUM_THREADS=1
ONNX_LOG_SEVERITY_LEVEL=3

# Embedding归一化（默认True，用于余弦相似度计算）
NORMALIZE_EMBEDDINGS=true
```

### 5. 启动服务

#### 开发环境（使用 uvicorn）

```bash
python run.py
```

或者直接使用 uvicorn：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```

#### 生产环境（使用 gunicorn）

```bash
gunicorn -w 4 -k uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8080 \
    --timeout 300 \
    app.main:app
```

### 6. 测试服务

```bash
# 访问Swagger文档
http://localhost:8080/docs

# 健康检查
curl http://localhost:8080/health
```

## Docker 部署

### 1. 准备模型文件

确保模型文件在 `./models` 目录下：

```
models/
├── model.onnx          # ONNX 模型文件
└── tokenizer/          # Tokenizer 目录
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── ...
```

### 2. 使用 Docker Compose（推荐）

```bash
# 启动服务
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止服务
docker-compose down
```

### 3. 使用 Docker 命令

```bash
# 构建镜像
docker build -t qwen3-embedding:latest .

# 运行容器
docker run -d \
    --name qwen3-embedding-service \
    -p 8080:8080 \
    -v $(pwd)/models:/app/models:ro \
    -v $(pwd)/logs:/app/logs \
    -e MODEL_PATH=/app/models/model.onnx \
    -e TOKENIZER_PATH=/app/models/tokenizer \
    qwen3-embedding:latest

# 查看日志
docker logs -f qwen3-embedding-service
```

### 4. 更多信息

详细 Docker 部署说明请参考 [Docker部署说明](docs/Docker部署说明.md)

## OpenAI 兼容性

本项目完全兼容 **OpenAI Embeddings API** 标准接口，可以直接替换 OpenAI 的嵌入服务使用。

### OpenAI 官方文档

OpenAI Embeddings API 的官方文档地址：
- **英文文档**: https://platform.openai.com/docs/api-reference/embeddings
- **API 参考**: https://platform.openai.com/docs/api-reference/embeddings/create

### 兼容性说明

本项目实现了与 OpenAI 完全兼容的接口规范：

| 特性 | OpenAI 标准 | 本项目支持 | 说明 |
|------|------------|-----------|------|
| 接口路径 | `POST /v1/embeddings` | ✅ | 完全兼容 |
| 请求参数 `input` | `string` 或 `array of strings` | ✅ | 支持单个文本或文本数组 |
| 请求参数 `model` | `string` | ✅ | 模型标识符 |
| 请求参数 `encoding_format` | `"float"` 或 `"base64"` | ✅ | 支持 `base64` 格式（默认返回 `float` 数组） |
| 请求参数 `dimensions` | `integer` | ✅ | 兼容 OpenAI API，但 Qwen3 模型不支持动态维度调整 |
| 请求参数 `user` | `string` | ✅ | 用户标识符，用于监控和检测滥用 |
| 响应格式 `object` | `"list"` | ✅ | 完全兼容 |
| 响应格式 `data` | `array of embedding objects` | ✅ | 完全兼容 |
| 响应格式 `usage` | `prompt_tokens`, `total_tokens` | ✅ | 完全兼容 |

### 使用方式

你可以像使用 OpenAI API 一样使用本服务，只需将 API 地址替换为本服务的地址：

**OpenAI 方式：**
```python
import openai

openai.api_base = "http://localhost:8080"  # 替换为你的服务地址
openai.api_key = "not-needed"  # 本服务不需要 API Key

response = openai.Embedding.create(
    input="这是一个测试文本",
    model="qwen3-embedding-0.6b"
)
embedding = response['data'][0]['embedding']
```

**直接 HTTP 请求：**
```python
import requests

response = requests.post(
    "http://localhost:8080/v1/embeddings",
    json={
        "input": "这是一个测试文本",
        "model": "qwen3-embedding-0.6b"
    }
)
result = response.json()
embedding = result["data"][0]["embedding"]
```

### 与 OpenAI 的差异

1. **模型名称**: 使用 `qwen3-embedding-0.6b` 替代 OpenAI 的模型名称
2. **无需 API Key**: 本服务不需要认证，可直接使用
3. **维度限制**: `dimensions` 参数仅用于兼容 OpenAI API，Qwen3 模型不支持动态维度调整，将使用模型默认维度（1024）
4. **中文优化**: 使用 Qwen3 模型，对中文文本有更好的支持

## API 文档

### 1. 健康检查

```bash
GET /health
```

响应示例：
```json
{
  "status": "healthy",
  "model": "qwen3-embedding-0.6b",
  "providers": ["CPUExecutionProvider"],
  "environment": "production"
}
```

### 2. 创建 Embeddings（兼容 OpenAI API）

```bash
POST /v1/embeddings
```

**请求参数：**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `input` | `string` 或 `array of strings` | 是 | 要嵌入的输入文本。可以是单个字符串或字符串数组（批量处理） |
| `model` | `string` | 否 | 模型标识符，默认为 `"qwen3-embedding-0.6b"` |
| `encoding_format` | `string` | 否 | 返回嵌入的格式。可选值：`"float"`（默认，返回 float 数组）或 `"base64"` |
| `dimensions` | `integer` | 否 | 结果嵌入的维度数。注意：Qwen3 模型不支持动态维度调整，此参数仅用于兼容 OpenAI API，实际将使用模型默认维度（1024） |
| `user` | `string` | 否 | 表示终端用户的唯一标识符，用于监控和检测滥用 |

**请求示例：**

单个文本：
```json
{
  "input": "这是一个测试文本",
  "model": "qwen3-embedding-0.6b",
  "encoding_format": null
}
```

批量文本：
```json
{
  "input": [
    "文本1",
    "文本2",
    "文本3"
  ],
  "model": "qwen3-embedding-0.6b"
}
```

Base64 编码格式：
```json
{
  "input": "这是一个测试文本",
  "model": "qwen3-embedding-0.6b",
  "encoding_format": "base64"
}
```

**响应格式：**

| 字段 | 类型 | 说明 |
|------|------|------|
| `object` | `string` | 固定值 `"list"` |
| `data` | `array` | 嵌入数据数组 |
| `data[].object` | `string` | 固定值 `"embedding"` |
| `data[].index` | `integer` | 嵌入在数组中的索引 |
| `data[].embedding` | `array` 或 `string` | 嵌入向量（float 数组或 base64 编码字符串） |
| `model` | `string` | 使用的模型标识符 |
| `usage.prompt_tokens` | `integer` | 输入的 token 数量 |
| `usage.total_tokens` | `integer` | 总 token 数量 |

**响应示例：**

```json
{
  "object": "list",
  "data": [
    {
      "object": "embedding",
      "index": 0,
      "embedding": [0.1, 0.2, 0.3, ...]
    }
  ],
  "model": "qwen3-embedding-0.6b",
  "usage": {
    "prompt_tokens": 10,
    "total_tokens": 10
  }
}
```

## 使用示例

### Python 示例

```python
import requests

# 单个文本
response = requests.post(
    "http://localhost:8080/v1/embeddings",
    json={
        "input": "这是一个测试文本",
        "model": "qwen3-embedding-0.6b"
    }
)
result = response.json()
embedding = result["data"][0]["embedding"]

# 批量文本
response = requests.post(
    "http://localhost:8080/v1/embeddings",
    json={
        "input": ["文本1", "文本2", "文本3"],
        "model": "qwen3-embedding-0.6b"
    }
)
result = response.json()
embeddings = [item["embedding"] for item in result["data"]]
```

### JavaScript 示例

```javascript
// 使用fetch API
async function getEmbedding(text) {
    const response = await fetch('http://localhost:8080/v1/embeddings', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            input: text,
            model: 'qwen3-embedding-0.6b'
        })
    });
    
    const result = await response.json();
    return result.data[0].embedding;
}
```

## 配置说明

### 环境变量

| 变量名 | 说明 | 默认值 |
|--------|------|--------|
| `MODEL_NAME` | 模型名称 | `qwen3-embedding-0.6b` |
| `MODEL_PATH` | ONNX模型文件路径 | - |
| `TOKENIZER_PATH` | Tokenizer目录路径 | - |
| `HOST` | 服务监听地址 | `0.0.0.0` |
| `PORT` | 服务端口 | `8080` |
| `MAX_BATCH_SIZE` | 单次处理最大批量大小 | `8` |
| `MAX_BATCH_SIZE_ALL` | 总最大批量大小 | `256` |
| `MAX_INPUT_LENGTH` | 最大序列长度 | `1024` |
| `EXECUTOR_MAX_WORKERS` | 执行器最大工作线程数 | `2` |
| `TOKENIZER_EXECUTOR_WORKERS` | Tokenizer执行器工作线程数 | `4` |
| `ONNX_INTER_OP_NUM_THREADS` | ONNX Runtime内部操作线程数 | `1` |
| `ONNX_LOG_SEVERITY_LEVEL` | ONNX Runtime日志级别 | `3` |
| `NORMALIZE_EMBEDDINGS` | 是否归一化Embedding向量 | `true` |
| `LOG_LEVEL` | 日志级别 | `INFO` |

## 性能优化

### GPU 加速

如果系统支持 GPU，ONNX Runtime 会自动使用 GPU 加速：

- **CUDA**: 自动检测并使用 `CUDAExecutionProvider`
- **ROCM**: 自动检测并使用 `ROCMExecutionProvider`

### 批量处理优化

- 单次请求批量大小建议不超过 `MAX_BATCH_SIZE`（默认8）
- 超过限制的请求会自动拆分为多个子批次处理
- 总批量大小限制为 `MAX_BATCH_SIZE_ALL`（默认256）

### 线程配置

- `EXECUTOR_MAX_WORKERS`: 控制模型推理的并发线程数（建议根据CPU核心数调整）
- `TOKENIZER_EXECUTOR_WORKERS`: 控制Tokenizer处理的并发线程数
- `ONNX_INTER_OP_NUM_THREADS`: 控制ONNX Runtime内部操作的线程数

## ONNX 模型转换

本项目支持多种 ONNX 模型转换方法，详细说明请参考：

- [ONNX转换方法详解](docs/ONNX转换方法详解.md) - 详细的技术文档
- [ONNX转换方法通俗解释](docs/ONNX转换方法通俗解释.md) - 通俗易懂的解释

### 转换方法对比

| 方法 | 优点 | 适用场景 |
|------|------|----------|
| **Optimum 转换** | 简单易用，自动优化 | 标准 HuggingFace 模型 |
| **PyTorch 导出** | 灵活控制，支持大型模型 | 需要自定义导出参数或模型>2GB |
| **大型模型脚本** | 支持外部数据文件，FP16量化 | 模型文件>2GB的情况 |

**推荐：对于 Qwen3-Embedding 模型，优先使用 Optimum 转换方法**

## 故障排除

### 常见问题

1. **模型加载失败**
   - 检查模型文件路径是否正确
   - 确认 tokenizer 目录存在且包含必要文件
   - 查看日志获取详细错误信息

2. **GPU 不可用**
   - 确认 GPU 驱动正确安装
   - 确认已安装 `onnxruntime-gpu` 或 `optimum[onnxruntime-gpu]`
   - 查看日志中的 providers 信息

3. **内存不足**
   - 减小 `MAX_BATCH_SIZE` 配置
   - 减少 `EXECUTOR_MAX_WORKERS` 数量
   - 考虑使用 FP16 量化模型

4. **转换失败**
   - 确认 transformers 版本 >= 4.52.4
   - 确认 ONNX 版本 >= 1.18.0
   - 查看转换脚本的详细错误信息

## 许可证

本项目基于 MIT 许可证开源。详见 [LICENSE](LICENSE) 文件。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进这个项目。

## 参考资源

- [Qwen3-Embedding Model](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)
- [Qwen 官网](https://qwen-3.com)
- [ONNX Runtime](https://onnxruntime.ai/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Optimum](https://huggingface.co/docs/optimum)

## 致谢

- 感谢 [Qwen Team](https://github.com/QwenLM) 提供优秀的 Qwen3-Embedding 模型
- 感谢 [Hugging Face](https://huggingface.co/) 提供 Optimum 工具
- 感谢 [ONNX Runtime](https://onnxruntime.ai/) 提供高性能推理引擎
